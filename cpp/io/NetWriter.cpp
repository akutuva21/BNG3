#include "io/NetWriter.hpp"
#include "ast/ExpressionBuiltins.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "core/List.hpp"
#include "core/PatternMatching.hpp"
#include "core/Ullmann.hpp"
#include "parser/ParseBngl.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "compile/RuleUnitConversion.hpp"
#include "compile/UnitAnalysis.hpp"
#include "compile/energy/BarrierCompiler.hpp"
#include "compile/energy/BarrierTable.hpp"
#include "compile/energy/DrivenEnergy.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "ast/BarrierPattern.hpp"
#include "engine/ObservableProjection.hpp"

namespace bng::io {

namespace {

// BNG built-in rate law functions — written directly in reactions, not as _rateLaw params
const std::unordered_set<std::string> builtinRateLawFunctions = {
    "Sat", "sat", "MM", "mm", "Hill", "hill", "Arrhenius", "arrhenius",
    "Hybrid", "hybrid"
};

// Canonical (Perl-compatible) casing for built-in rate law functions
const std::unordered_map<std::string, std::string> builtinCanonicalName = {
    {"sat", "Sat"}, {"Sat", "Sat"},
    {"mm", "MM"}, {"MM", "MM"},
    {"hill", "Hill"}, {"Hill", "Hill"},
    {"arrhenius", "Arrhenius"}, {"Arrhenius", "Arrhenius"},
    {"hybrid", "Hybrid"}, {"Hybrid", "Hybrid"},
};

bool hasTotalRateModifier(const ast::Model& model, const std::string& origin) {
    // The decision belongs to the shared capability owner, which also
    // resolves the reverse direction of a rule.  A consumer that re-derives
    // the decision from the rule name alone cannot see that direction, and
    // then writes a rate for a reaction the engine executes as a total rate.
    return bng::compile::isTotalRateReaction(model, origin);
}

double evaluateExpressionWithBuiltins(
    const ast::Expression& expr,
    const std::function<double(const std::string&)>& resolve) {
    return expr.evaluate(
        [&](const std::string& ident) -> double {
            try {
                return resolve(ident);
            } catch (...) {
                if (ident == "_pi" || ident == "pi" || ident == "_PI") {
                    return std::acos(-1.0);
                }
                if (ident == "_e" || ident == "e") {
                    return std::exp(1.0);
                }
                throw;
            }
        },
        0.0);
}

double evaluateExpressionString(const std::string& expr,
                                const std::function<double(const std::string&)>& resolve) {
    const auto parsed = bng::parser::parseExpression(expr);
    return evaluateExpressionWithBuiltins(parsed, resolve);
}

struct ScopedRateValue {
  std::optional<std::string> scope;
  std::optional<ast::Expression> expression;
  double number = 0.0;
};

using ScopedRateCounts = std::unordered_map<std::string, double>;

bool isScopedRateClockName(const std::string &name) {
  return name == "time" || name == "t";
}

std::optional<double> scopedRateBuiltinConstant(const std::string &name) {
  if (name == "_pi" || name == "pi") return std::acos(-1.0);
  if (name == "_e" || name == "e") return std::exp(1.0);
  return std::nullopt;
}

bool isScopedLocalScopeName(const std::string &name,
                            const ScopedRateCounts &localCounts) {
  const auto prefix = name + "::";
  return std::any_of(localCounts.begin(), localCounts.end(),
                     [&](const auto &item) {
                       return item.first.rfind(prefix, 0) == 0;
                     });
}

double evaluateScopedRateExpression(
    const ast::Expression &expression, const ast::Model &model,
    const ScopedRateCounts &localCounts,
    const std::unordered_map<std::string, ScopedRateValue> &environment,
    std::unordered_set<std::string> &activeFunctions);

double evaluateScopedRateIdentifier(
    const std::string &name, const ast::Model &model,
    const ScopedRateCounts &localCounts,
    const std::unordered_map<std::string, ScopedRateValue> &environment,
    std::unordered_set<std::string> &activeFunctions) {
  const auto local = environment.find(name);
  if (local != environment.end()) {
    if (local->second.scope.has_value()) {
      throw std::runtime_error("local scope '" + *local->second.scope +
                               "' used as a numeric value");
    }
    if (local->second.expression.has_value()) {
      return evaluateScopedRateExpression(*local->second.expression, model,
                                          localCounts, environment,
                                          activeFunctions);
    }
    return local->second.number;
  }
  const auto &parameters = model.getParameters();
  if (parameters.contains(name)) {
    if (parameters.isTimeDependent(name)) {
      throw std::runtime_error("time-dependent parameter '" + name +
                               "' cannot be folded in a local rate");
    }
    return parameters.evaluate(name);
  }
  if (isScopedRateClockName(name)) {
    throw std::runtime_error(
        "time-dependent local rate is not constant in a finite network");
  }
  if (const auto constant = scopedRateBuiltinConstant(name)) return *constant;
  return parameters.evaluate(name);
}

double evaluateScopedRateExpression(
    const ast::Expression &expression, const ast::Model &model,
    const ScopedRateCounts &localCounts,
    const std::unordered_map<std::string, ScopedRateValue> &environment,
    std::unordered_set<std::string> &activeFunctions) {
  using Kind = ast::ExpressionKind;
  switch (expression.kind()) {
  case Kind::Number:
    return expression.numberValue();
  case Kind::Identifier:
    return evaluateScopedRateIdentifier(expression.name(), model, localCounts,
                                         environment, activeFunctions);
  case Kind::Unary: {
    if (expression.args().size() != 1) {
      throw std::runtime_error("malformed unary expression in local rate");
    }
    const double value =
        evaluateScopedRateExpression(expression.args().front(), model,
                                     localCounts, environment, activeFunctions);
    if (expression.name() == "+")
      return value;
    if (expression.name() == "-")
      return -value;
    if (expression.name() == "!" || expression.name() == "~")
      return (std::isnan(value) || value == 0.0) ? 1.0 : 0.0;
    throw std::runtime_error("unsupported unary operator '" +
                             expression.name() + "'");
  }
  case Kind::Binary: {
    if (expression.args().size() != 2) {
      throw std::runtime_error("malformed binary expression in local rate");
    }
    const auto isTruthy = [](double v) { return !std::isnan(v) && v != 0.0; };
    const auto &op = expression.name();
    const double lhs = evaluateScopedRateExpression(
        expression.args()[0], model, localCounts, environment, activeFunctions);
    if (op == "&&") {
      if (!isTruthy(lhs))
        return 0.0;
      const double rhs = evaluateScopedRateExpression(
          expression.args()[1], model, localCounts, environment,
          activeFunctions);
      return isTruthy(rhs) ? 1.0 : 0.0;
    }
    if (op == "||") {
      if (isTruthy(lhs))
        return 1.0;
      const double rhs = evaluateScopedRateExpression(
          expression.args()[1], model, localCounts, environment,
          activeFunctions);
      return isTruthy(rhs) ? 1.0 : 0.0;
    }
    const double rhs = evaluateScopedRateExpression(
        expression.args()[1], model, localCounts, environment, activeFunctions);
    if (op == "+")
      return lhs + rhs;
    if (op == "-")
      return lhs - rhs;
    if (op == "*")
      return lhs * rhs;
    if (op == "/")
      return lhs / rhs;
    if (op == "%")
      return std::fmod(lhs, rhs);
    if (op == "^" || op == "**")
      return std::pow(lhs, rhs);
    if (op == "<")
      return lhs < rhs ? 1.0 : 0.0;
    if (op == "<=")
      return lhs <= rhs ? 1.0 : 0.0;
    if (op == ">")
      return lhs > rhs ? 1.0 : 0.0;
    if (op == ">=")
      return lhs >= rhs ? 1.0 : 0.0;
    if (op == "==")
      return lhs == rhs ? 1.0 : 0.0;
    if (op == "!=" || op == "~=")
      return lhs != rhs ? 1.0 : 0.0;
    if (op == "&&")
      return (isTruthy(lhs) && isTruthy(rhs)) ? 1.0 : 0.0;
    if (op == "||")
      return (isTruthy(lhs) || isTruthy(rhs)) ? 1.0 : 0.0;
    if (op == "^^")
      return isTruthy(lhs) != isTruthy(rhs) ? 1.0 : 0.0;
    throw std::runtime_error("unsupported binary operator '" + op + "'");
  }
  case Kind::ObservableRef: {
    const auto function =
        std::find_if(model.getFunctions().begin(), model.getFunctions().end(),
                     [&](const auto &candidate) {
                       return candidate.getName() == expression.name();
                     });
    if (function != model.getFunctions().end()) {
      return evaluateScopedRateExpression(
          ast::Expression::function(expression.name(), expression.args()),
          model, localCounts, environment, activeFunctions);
    }
    if (expression.args().size() != 1 ||
        expression.args().front().kind() != Kind::Identifier) {
      throw std::runtime_error("finite-network local observable '" +
                               expression.name() +
                               "' must have one named scope argument");
    }
    const auto &actual = expression.args().front().name();
    const auto bound = environment.find(actual);
    const std::string scopeName =
        bound != environment.end() && bound->second.scope.has_value()
            ? *bound->second.scope
            : actual;
    const auto count = localCounts.find(scopeName + "::" + expression.name());
    if (count == localCounts.end()) {
      throw std::runtime_error("missing scoped count for '" +
                               expression.name() + "(" + scopeName + ")'");
    }
    return count->second;
  }
  case Kind::Function: {
    const auto &name = expression.name();
    const auto &args = expression.args();
    const auto lowerName = [&]() {
      std::string lower = name;
      std::transform(
          lower.begin(), lower.end(), lower.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return lower;
    }();

    if (lowerName == "functionproduct") {
      if (args.size() != 2)
        throw std::runtime_error("FunctionProduct expects two arguments");
      return evaluateScopedRateExpression(args[0], model, localCounts,
                                          environment, activeFunctions) *
             evaluateScopedRateExpression(args[1], model, localCounts,
                                          environment, activeFunctions);
    }

    const auto function = std::find_if(
        model.getFunctions().begin(), model.getFunctions().end(),
        [&](const auto &candidate) { return candidate.getName() == name; });
    if (function != model.getFunctions().end()) {
      if (function->getArgs().size() != args.size()) {
        throw std::runtime_error("function '" + name +
                                 "' has incompatible arity");
      }
      if (!activeFunctions.insert(name).second) {
        throw std::runtime_error("recursive local function cycle at '" + name +
                                 "'");
      }
      std::unordered_map<std::string, ScopedRateValue> nestedEnvironment;
      for (std::size_t index = 0; index < args.size(); ++index) {
        ScopedRateValue value;
        if (args[index].kind() == Kind::Identifier) {
          const auto bound = environment.find(args[index].name());
          if (bound != environment.end()) {
            value = bound->second;
          } else {
            if (isScopedLocalScopeName(args[index].name(), localCounts))
              value.scope = args[index].name();
            else
              value.number = evaluateScopedRateIdentifier(
                  args[index].name(), model, localCounts, environment,
                  activeFunctions);
          }
        } else {
          value.number = evaluateScopedRateExpression(
              args[index], model, localCounts, environment, activeFunctions);
        }
        nestedEnvironment[function->getArgs()[index]] = std::move(value);
      }
      try {
        const double value = evaluateScopedRateExpression(
            function->getExpression(), model, localCounts, nestedEnvironment,
            activeFunctions);
        activeFunctions.erase(name);
        return value;
      } catch (...) {
        activeFunctions.erase(name);
        throw;
      }
    }

    const auto eval = [&](std::size_t index) {
      return evaluateScopedRateExpression(args.at(index), model, localCounts,
                                          environment, activeFunctions);
    };
    if (lowerName == "if") {
      if (args.size() != 3)
        throw std::runtime_error("if expects three arguments");
      const double cond = eval(0);
      return (!std::isnan(cond) && cond != 0.0) ? eval(1) : eval(2);
    }
    if (lowerName == "exp" && args.size() == 1)
      return std::exp(eval(0));
    if (lowerName == "ln" && args.size() == 1)
      return std::log(eval(0));
    if (lowerName == "log10" && args.size() == 1)
      return std::log10(eval(0));
    if (lowerName == "log2" && args.size() == 1)
      return std::log2(eval(0));
    if (lowerName == "sqrt" && args.size() == 1)
      return std::sqrt(eval(0));
    if (lowerName == "abs" && args.size() == 1)
      return std::abs(eval(0));
    if (lowerName == "sin" && args.size() == 1)
      return std::sin(eval(0));
    if (lowerName == "cos" && args.size() == 1)
      return std::cos(eval(0));
    if (lowerName == "tan" && args.size() == 1)
      return std::tan(eval(0));
    if (lowerName == "asin" && args.size() == 1)
      return std::asin(eval(0));
    if (lowerName == "acos" && args.size() == 1)
      return std::acos(eval(0));
    if (lowerName == "atan" && args.size() == 1)
      return std::atan(eval(0));
    if (lowerName == "sinh" && args.size() == 1)
      return std::sinh(eval(0));
    if (lowerName == "cosh" && args.size() == 1)
      return std::cosh(eval(0));
    if (lowerName == "tanh" && args.size() == 1)
      return std::tanh(eval(0));
    if (lowerName == "asinh" && args.size() == 1)
      return std::asinh(eval(0));
    if (lowerName == "acosh" && args.size() == 1)
      return std::acosh(eval(0));
    if (lowerName == "atanh" && args.size() == 1)
      return std::atanh(eval(0));
    if (lowerName == "rint" && args.size() == 1)
      return std::floor(eval(0) + 0.5);
    if (lowerName == "floor" && args.size() == 1)
      return std::floor(eval(0));
    if (lowerName == "ceil" && args.size() == 1)
      return std::ceil(eval(0));
    if (lowerName == "sign" && args.size() == 1) {
      const double v = eval(0);
      if (std::isnan(v)) return v;
      return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    }
    if (lowerName == "min" && !args.empty()) {
      double value = eval(0);
      for (std::size_t index = 1; index < args.size(); ++index) {
        const double next = eval(index);
        value = (std::isnan(value) || std::isnan(next))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::min(value, next);
      }
      return value;
    }
    if (lowerName == "max" && !args.empty()) {
      double value = eval(0);
      for (std::size_t index = 1; index < args.size(); ++index) {
        const double next = eval(index);
        value = (std::isnan(value) || std::isnan(next))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::max(value, next);
      }
      return value;
    }
    if (lowerName == "sum") {
      double total = 0.0;
      for (std::size_t index = 0; index < args.size(); ++index) total += eval(index);
      return total;
    }
    if (lowerName == "avg" && !args.empty()) {
      std::vector<double> vals;
      vals.reserve(args.size());
      double total = 0.0;
      for (std::size_t index = 0; index < args.size(); ++index) {
        const double v = eval(index);
        vals.push_back(v);
        total += v;
      }
      if (std::isfinite(total)) {
        return total / static_cast<double>(args.size());
      }
      const double n = static_cast<double>(vals.size());
      double scaled = 0.0;
      for (double v : vals) scaled += v / n;
      return scaled;
    }
    if (lowerName == "quotient" && args.size() == 2)
      return ast::builtins::evaluateQuotient(eval(0), eval(1));
    if (lowerName == "rem" && args.size() == 2)
      return ast::builtins::evaluateRemainder(eval(0), eval(1));
    if (lowerName == "piecewise_undefined" && args.empty())
      throw std::runtime_error(ast::builtins::kPiecewiseUndefinedMessage);
    if (lowerName == "mratio" && args.size() == 3)
      return ast::builtins::evaluateMratio(eval(0), eval(1), eval(2));
    if (lowerName == "sat" && args.size() == 3)
      return ast::builtins::evaluateSaturation(eval(0), eval(1), eval(2));
    if (lowerName == "mm") {
      if (args.size() == 4)
        return ast::builtins::evaluateMichaelisMenten4(
            eval(0), eval(1), eval(2), eval(3));
      if (args.size() == 3)
        return ast::builtins::evaluateSaturation(eval(0), eval(1), eval(2));
    }
    if (lowerName == "hill" && args.size() == 4)
      return ast::builtins::evaluateHillRate(eval(0), eval(1), eval(2), eval(3));
    throw std::runtime_error("unsupported function '" + name +
                             "' in a local finite-network rate");
  }
  case Kind::TableFunction:
    throw std::runtime_error("time-table functions are not supported in a "
                             "local finite-network rate");
  }
  throw std::runtime_error(
      "unsupported expression in a local finite-network rate");
}

bool isModelObservable(const ast::Model &model, const std::string &name) {
  return std::any_of(model.getObservables().begin(),
                     model.getObservables().end(),
                     [&](const auto &obs) { return obs.getName() == name; });
}

bool scopedRateExpressionIsDynamic(
    const ast::Expression &expression, const ast::Model &model,
    std::unordered_set<std::string> &activeFunctions,
    std::unordered_set<std::string> boundNames = {},
    const std::unordered_map<std::string, ScopedRateValue> *environment =
        nullptr) {
  using Kind = ast::ExpressionKind;
  if (expression.kind() == Kind::Identifier) {
    if (isScopedRateClockName(expression.name())) return true;
    if (boundNames.find(expression.name()) == boundNames.end()) {
      if (environment != nullptr) {
        const auto local = environment->find(expression.name());
        if (local != environment->end()) {
          if (local->second.expression.has_value()) {
            std::unordered_set<std::string> expressionFunctions;
            return scopedRateExpressionIsDynamic(*local->second.expression,
                                                 model, expressionFunctions);
          }
          return false;
        }
      }
      if (model.getParameters().contains(expression.name()) &&
          model.getParameters().isTimeDependent(expression.name())) {
        return true;
      }
      if (isModelObservable(model, expression.name())) {
        return true;
      }
    }
  }
  if ((expression.kind() == Kind::Function ||
       expression.kind() == Kind::ObservableRef) &&
      (expression.name() == "time" || expression.name() == "t")) {
    return true;
  }
  if (expression.kind() == Kind::ObservableRef && expression.args().empty() &&
      boundNames.find(expression.name()) == boundNames.end() &&
      isModelObservable(model, expression.name())) {
    return true;
  }

  if (expression.kind() == Kind::Function ||
      expression.kind() == Kind::ObservableRef) {
    const auto function =
        std::find_if(model.getFunctions().begin(), model.getFunctions().end(),
                     [&](const auto &candidate) {
                       return candidate.getName() == expression.name();
                     });
    if (function != model.getFunctions().end() &&
        activeFunctions.insert(function->getName()).second) {
      auto functionBoundNames = boundNames;
      functionBoundNames.insert(function->getArgs().begin(),
                                function->getArgs().end());
      const bool functionIsDynamic = scopedRateExpressionIsDynamic(
          function->getExpression(), model, activeFunctions,
          std::move(functionBoundNames), environment);
      activeFunctions.erase(function->getName());
      if (functionIsDynamic)
        return true;
    }
  }
  for (const auto &argument : expression.args()) {
    if (scopedRateExpressionIsDynamic(argument, model, activeFunctions,
                                      boundNames, environment))
      return true;
  }
  return false;
}

ast::Expression lowerScopedTimeRateExpression(
    const ast::Expression &expression, const ast::Model &model,
    const ScopedRateCounts &localCounts,
    const std::unordered_map<std::string, ScopedRateValue> &environment,
    std::unordered_set<std::string> &activeFunctions,
    bool foldStatic = true,
    bool specializeStaticConditionals = false) {
  std::unordered_set<std::string> dynamicFunctions;
  if (foldStatic &&
      !scopedRateExpressionIsDynamic(expression, model, dynamicFunctions, {},
                                     &environment)) {
    return ast::Expression::number(evaluateScopedRateExpression(
        expression, model, localCounts, environment, activeFunctions));
  }

  using Kind = ast::ExpressionKind;
  switch (expression.kind()) {
  case Kind::Number:
    return expression;
  case Kind::Identifier: {
    const auto local = environment.find(expression.name());
    if (local != environment.end()) {
      if (local->second.scope.has_value()) {
        throw std::runtime_error("local scope '" + *local->second.scope +
                                 "' used as a numeric value");
      }
      if (local->second.expression.has_value())
        return *local->second.expression;
      return ast::Expression::number(local->second.number);
    }
    std::unordered_set<std::string> identifierDynamicFunctions;
    if (scopedRateExpressionIsDynamic(expression, model,
                                      identifierDynamicFunctions, {},
                                      &environment)) {
      return expression;
    }
    return ast::Expression::number(
        evaluateScopedRateIdentifier(expression.name(), model, localCounts,
                                     environment, activeFunctions));
  }
  case Kind::Unary:
    if (expression.args().size() != 1)
      throw std::runtime_error("malformed unary expression in local rate");
    return ast::Expression::unary(
        expression.name(),
        lowerScopedTimeRateExpression(expression.args().front(), model,
                                      localCounts, environment, activeFunctions,
                                      foldStatic, specializeStaticConditionals));
  case Kind::Binary:
    if (expression.args().size() != 2)
      throw std::runtime_error("malformed binary expression in local rate");
    return ast::Expression::binary(
        expression.name(),
        lowerScopedTimeRateExpression(expression.args()[0], model,
                                      localCounts, environment, activeFunctions,
                                      foldStatic, specializeStaticConditionals),
        lowerScopedTimeRateExpression(expression.args()[1], model,
                                      localCounts, environment, activeFunctions,
                                      foldStatic, specializeStaticConditionals));
  case Kind::ObservableRef: {
    const auto function =
        std::find_if(model.getFunctions().begin(), model.getFunctions().end(),
                     [&](const auto &candidate) {
                       return candidate.getName() == expression.name();
                     });
    if (function != model.getFunctions().end()) {
      return lowerScopedTimeRateExpression(
          ast::Expression::function(expression.name(), expression.args()),
          model, localCounts, environment, activeFunctions, foldStatic,
          specializeStaticConditionals);
    }
    if (expression.args().empty() &&
        isModelObservable(model, expression.name())) {
      return ast::Expression::identifier(expression.name());
    }
    if (expression.args().size() != 1 ||
        expression.args().front().kind() != Kind::Identifier) {
      throw std::runtime_error("finite-network local observable '" +
                               expression.name() +
                               "' must have one named scope argument");
    }
    const auto &actual = expression.args().front().name();
    const auto bound = environment.find(actual);
    const std::string scopeName =
        bound != environment.end() && bound->second.scope.has_value()
            ? *bound->second.scope
            : actual;
    const auto count = localCounts.find(scopeName + "::" + expression.name());
    if (count == localCounts.end()) {
      throw std::runtime_error("missing scoped count for '" +
                               expression.name() + "(" + scopeName + ")'");
    }
    return ast::Expression::number(count->second);
  }
  case Kind::Function: {
    const auto &name = expression.name();
    const auto &arguments = expression.args();
    const auto lowerName = [&]() {
      std::string lower = name;
      std::transform(
          lower.begin(), lower.end(), lower.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return lower;
    }();

    const auto function =
        std::find_if(model.getFunctions().begin(), model.getFunctions().end(),
                     [&](const auto &candidate) {
                       return candidate.getName() == name;
                     });
    if (function != model.getFunctions().end()) {
      if (function->getArgs().size() != arguments.size()) {
        throw std::runtime_error("function '" + name +
                                 "' has incompatible arity");
      }
      if (!activeFunctions.insert(name).second) {
        throw std::runtime_error("recursive local function cycle at '" + name +
                                 "'");
      }
      std::unordered_map<std::string, ScopedRateValue> nestedEnvironment;
      for (std::size_t index = 0; index < arguments.size(); ++index) {
        ScopedRateValue value;
        if (arguments[index].kind() == Kind::Identifier) {
          if (const auto bound = environment.find(arguments[index].name());
              bound != environment.end()) {
            value = bound->second;
          } else if (isScopedLocalScopeName(arguments[index].name(),
                                            localCounts)) {
            value.scope = arguments[index].name();
          } else {
            auto loweredArgument = lowerScopedTimeRateExpression(
                arguments[index], model, localCounts, environment,
                activeFunctions, false, specializeStaticConditionals);
            if (loweredArgument.kind() == Kind::Number)
              value.number = loweredArgument.numberValue();
            else
              value.expression = std::move(loweredArgument);
          }
        } else {
          value.expression = lowerScopedTimeRateExpression(
              arguments[index], model, localCounts, environment,
              activeFunctions, foldStatic, specializeStaticConditionals);
        }
        nestedEnvironment[function->getArgs()[index]] = std::move(value);
      }
      try {
        auto lowered = lowerScopedTimeRateExpression(
            function->getExpression(), model, localCounts, nestedEnvironment,
            activeFunctions, foldStatic, specializeStaticConditionals);
        activeFunctions.erase(name);
        return lowered;
      } catch (...) {
        activeFunctions.erase(name);
        throw;
      }
    }

    if (lowerName == "if") {
      if (arguments.size() != 3)
        throw std::runtime_error("if expects three arguments");
      auto loweredCondition = lowerScopedTimeRateExpression(
          arguments[0], model, localCounts, environment, activeFunctions,
          specializeStaticConditionals, specializeStaticConditionals);
      if (specializeStaticConditionals &&
          loweredCondition.kind() != Kind::Number) {
        std::unordered_set<std::string> conditionDynamicFunctions;
        if (!scopedRateExpressionIsDynamic(loweredCondition, model,
                                           conditionDynamicFunctions, {},
                                           &environment)) {
          loweredCondition = ast::Expression::number(
              evaluateScopedRateExpression(loweredCondition, model,
                                            localCounts, environment,
                                            activeFunctions));
        }
      }
      auto loweredTrue = lowerScopedTimeRateExpression(
          arguments[1], model, localCounts, environment, activeFunctions,
          true, specializeStaticConditionals);
      auto loweredFalse = lowerScopedTimeRateExpression(
          arguments[2], model, localCounts, environment, activeFunctions,
          true, specializeStaticConditionals);
      if (specializeStaticConditionals &&
          loweredCondition.kind() == Kind::Number) {
        return (!std::isnan(loweredCondition.numberValue()) &&
                loweredCondition.numberValue() != 0.0)
                   ? loweredTrue
                   : loweredFalse;
      }
      std::vector<ast::Expression> loweredArguments;
      loweredArguments.reserve(arguments.size());
      loweredArguments.push_back(std::move(loweredCondition));
      loweredArguments.push_back(std::move(loweredTrue));
      loweredArguments.push_back(std::move(loweredFalse));
      return ast::Expression::function(name, std::move(loweredArguments));
    }
    if ((lowerName == "time" || lowerName == "t") && arguments.empty())
      return ast::Expression::function(name, {});

    static const std::unordered_set<std::string> dynamicMathBuiltins = {
        "exp", "ln", "log10", "log2", "sqrt", "abs", "sin", "cos",
        "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
        "asinh", "acosh", "atanh", "rint", "floor", "ceil", "sign",
        "min", "max", "sum", "avg"};
    if (dynamicMathBuiltins.count(lowerName) == 0) {
      throw std::runtime_error("unsupported function '" + name +
                               "' in a local finite-network rate");
    }
    std::vector<ast::Expression> loweredArguments;
    loweredArguments.reserve(arguments.size());
    for (const auto &argument : arguments) {
      loweredArguments.push_back(lowerScopedTimeRateExpression(
          argument, model, localCounts, environment, activeFunctions,
          foldStatic, specializeStaticConditionals));
    }
    return ast::Expression::function(name, std::move(loweredArguments));
  }
  case Kind::TableFunction:
    throw std::runtime_error("time-table functions are not supported in a "
                             "local finite-network rate");
  }
  throw std::runtime_error(
      "unsupported expression in a local finite-network rate");
}

bool containsFunctionProduct(const ast::Expression &expression,
                             const ast::Model &model,
                             std::unordered_set<std::string> &activeFunctions) {
  if (expression.kind() == ast::ExpressionKind::Function ||
      expression.kind() == ast::ExpressionKind::ObservableRef) {
    std::string lower = expression.name();
    std::transform(
        lower.begin(), lower.end(), lower.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (expression.kind() == ast::ExpressionKind::Function &&
        lower == "functionproduct")
      return true;
    const auto function =
        std::find_if(model.getFunctions().begin(), model.getFunctions().end(),
                     [&](const auto &candidate) {
                       return candidate.getName() == expression.name();
                     });
    if (function != model.getFunctions().end() &&
        activeFunctions.insert(function->getName()).second) {
      const bool found = containsFunctionProduct(function->getExpression(),
                                                 model, activeFunctions);
      activeFunctions.erase(function->getName());
      if (found)
        return true;
    }
  }
  for (const auto &arg : expression.args()) {
    if (containsFunctionProduct(arg, model, activeFunctions))
      return true;
  }
  return false;
}

std::string formatSpecies(const ast::Species& species) {
    // The BNG2-canonical species identity is shared with the public network
    // API so that both name the same species the same way.
    return species.canonicalName();
}

std::string formatFactor(double factor) {
    if (factor == 0.0 ||
        (std::abs(factor) >= 0.5 && std::abs(factor) < 1e15 &&
         std::abs(factor - std::round(factor)) < 1e-9)) {
        return std::to_string(static_cast<long long>(std::llround(factor)));
    }
    std::ostringstream out;
    out << std::setprecision(17) << factor;
    return out.str();
}

std::string compactExpression(std::string text) {
    // Remove whitespace outside single- or double-quoted string literals (e.g., tfun paths)
    std::string compacted;
    compacted.reserve(text.size());
    char quote = '\0';
    for (const char ch : text) {
        if (quote != '\0') {
            compacted.push_back(ch);
            if (ch == quote) quote = '\0';
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            compacted.push_back(ch);
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
            compacted.push_back(ch);
        }
    }
    text = std::move(compacted);
    // Strip redundant outer parentheses: "(expr)" → "expr" if the parens are matched
    while (text.size() >= 2 && text.front() == '(' && text.back() == ')') {
        int depth = 0;
        bool outermost = true;
        char parenQuote = '\0';
        for (std::size_t i = 0; i < text.size() - 1; ++i) {
            const char ch = text[i];
            if (parenQuote != '\0') {
                if (ch == parenQuote) parenQuote = '\0';
                continue;
            }
            if (ch == '\'' || ch == '"') {
                parenQuote = ch;
                continue;
            }
            if (ch == '(') ++depth;
            else if (ch == ')') {
                --depth;
                if (depth == 0 && i < text.size() - 1) {
                    outermost = false;
                    break;
                }
            }
        }
        if (outermost) {
            text = text.substr(1, text.size() - 2);
        } else {
            break;
        }
    }
    return text;
}

std::string formatSpeciesAmount(const ast::Species& species,
                                const ast::Model& model,
                                const compile::CompiledModel& compiledModel) {
    const auto speciesLabel = species.getSpeciesGraph().canonicalLabel();
    for (std::size_t i = 0; i < model.getSeedSpecies().size(); ++i) {
        const auto& seed = model.getSeedSpecies()[i];
        if (std::abs(species.getAmount()) > 1e-12 &&
            seed.getCanonicalLabel() == speciesLabel &&
            seed.isConstant() == species.isConstant() &&
            seed.getCompartment() == species.getCompartment() &&
            species.getSpeciesGraph().graphIsomorphicTo(seed.getGraph())) {
            try {
                const double initialAmount = engine::NetworkGenerator::normalizeSeedAmount(
                    compiledModel, compiledModel.seeds().at(i));
                if (species.getAmount() == initialAmount) {
                    // Keep the source expression only while the live network
                    // still has that seed's initial amount.
                    return seed.getAmount().toString();
                }
            } catch (const std::exception&) {
                // Dynamic or otherwise unnormalizable seeds are emitted from
                // the current network state below.
            }
        }
    }

    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << species.getAmount();
    return out.str();
}

// Check if a self-mapping of a pattern is an exact automorphism:
// wildcards ('?') only match wildcards, and bond degrees / compartments match.
bool mapIsExactAutomorphism(const BNGcore::PatternGraph& pattern, const BNGcore::Map& map) {
    for (auto nodeIter = pattern.begin(); nodeIter != pattern.end(); ++nodeIter) {
        auto* target = map.mapf(*nodeIter);
        if (target == nullptr) {
            return false;
        }
        if (!((*nodeIter)->get_type() == target->get_type())) {
            return false;
        }
        if ((*nodeIter)->get_state().get_BNG2_string() != target->get_state().get_BNG2_string()) {
            return false;
        }
        if ((*nodeIter)->in_degree() != target->in_degree()) {
            return false;
        }
        if ((*nodeIter)->get_compartment() != target->get_compartment()) {
            return false;
        }
    }
    return true;
}

std::size_t countPatternAutomorphisms(const BNGcore::PatternGraph& pattern) {
    BNGcore::UllmannSGIso matcher(pattern, pattern);
    BNGcore::List<BNGcore::Map> maps;
    matcher.find_maps(maps);
    std::size_t aut = 0;
    for (auto mapIter = maps.begin(); mapIter != maps.end(); ++mapIter) {
        if (mapIsExactAutomorphism(pattern, *mapIter)) {
            ++aut;
        }
    }
    return std::max<std::size_t>(1, aut);
}

std::size_t countEnergyPatternMatches(const ast::EnergyPattern& energyPattern,
                                      const ast::Species& species) {
    const auto& pattern = energyPattern.getGraph();
    std::string prefixComp;
    if (!pattern.getCompartment().empty()) {
        bool patternHasMoleculeComp = false;
        for (auto it = pattern.getGraph().begin(); it != pattern.getGraph().end(); ++it) {
            if (!(*it)->get_compartment().empty()) {
                patternHasMoleculeComp = true;
                break;
            }
        }
        if (pattern.isCompartmentPrefix() || !patternHasMoleculeComp) {
            prefixComp = pattern.getCompartment();
        }
    }
    if (prefixComp.empty()) {
        const std::string& raw = energyPattern.getPattern();
        std::size_t start = 0;
        while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start])) != 0) {
            ++start;
        }
        if (start < raw.size() && raw[start] == '@') {
            const auto colon = raw.find(':', start + 1);
            if (colon != std::string::npos && colon > start + 1) {
                prefixComp = raw.substr(start + 1, colon - start - 1);
            }
        }
    }
    if (!prefixComp.empty() && species.getCompartment() != prefixComp) {
        return 0;
    }
    const std::size_t count =
        bng::core::countPatternMatches(pattern.getGraph(), species.getSpeciesGraph().getGraph());
    if (count == 0) {
        return 0;
    }
    // Divide by pattern automorphism group size |Aut(P)| so symmetric energy
    // patterns (e.g., A(b!1).A(b!1), R(s!+,s!+)) are counted once per unique match.
    const std::size_t aut = countPatternAutomorphisms(pattern.getGraph());
    return count / aut;
}

// Render an AST expression for .net output without invalid `--x`, bare `(-k ^ 2)`,
// or spurious empty `()` on zero-argument observables.
std::string formatNetExpression(const ast::Expression& expr, const ast::Model& model) {
    using Kind = ast::ExpressionKind;
    const double timeScale =
        (compile::unitMode(model) != compile::UnitMode::Off)
            ? compile::timeUnitToSeconds(model)
            : 1.0;
    const bool scaleClockTime = std::abs(timeScale - 1.0) > 1e-12;
    auto isShadowedT = [&]() -> bool {
        if (model.getParameters().contains("t")) return true;
        for (const auto& obs : model.getObservables()) {
            if (obs.getName() == "t") return true;
        }
        for (const auto& fn : model.getFunctions()) {
            if (fn.getName() == "t") return true;
        }
        return false;
    };
    auto formatScaledTime = [&]() -> std::string {
        std::ostringstream out;
        out << "(time / " << std::setprecision(std::numeric_limits<double>::max_digits10)
            << timeScale << ")";
        return out.str();
    };
    auto joinArgs = [&](const std::vector<ast::Expression>& args) {
        std::ostringstream out;
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i > 0) out << ", ";
            out << formatNetExpression(args[i], model);
        }
        return out.str();
    };
    switch (expr.kind()) {
    case Kind::Number: {
        std::ostringstream out;
        out << std::setprecision(std::numeric_limits<double>::max_digits10)
            << expr.numberValue();
        return out.str();
    }
    case Kind::Identifier:
        if (scaleClockTime &&
            (expr.name() == "time" || (expr.name() == "t" && !isShadowedT()))) {
            return formatScaledTime();
        }
        return expr.name();
    case Kind::Unary: {
        const auto& child = expr.args().front();
        const std::string rendered = formatNetExpression(child, model);
        const bool needsParens =
            child.kind() == Kind::Unary ||
            ((expr.name() == "-" || expr.name() == "+") &&
             child.kind() == Kind::Number &&
             (child.numberValue() < 0.0 || std::signbit(child.numberValue())));
        return needsParens ? (expr.name() + "(" + rendered + ")")
                           : (expr.name() + rendered);
    }
    case Kind::Binary: {
        std::string lhs = formatNetExpression(expr.args()[0], model);
        const std::string rhs = formatNetExpression(expr.args()[1], model);
        const auto& op = expr.name();
        if ((op == "^" || op == "**") &&
            (expr.args()[0].kind() == Kind::Unary ||
             (expr.args()[0].kind() == Kind::Number &&
              (expr.args()[0].numberValue() < 0.0 ||
               std::signbit(expr.args()[0].numberValue()))))) {
            lhs = "(" + lhs + ")";
        }
        return "(" + lhs + " " + op + " " + rhs + ")";
    }
    case Kind::Function: {
        if (scaleClockTime && expr.args().empty() &&
            (expr.name() == "time" || (expr.name() == "t" && !isShadowedT()))) {
            return formatScaledTime();
        }
        const auto canonIt = builtinCanonicalName.find(expr.name());
        const std::string name =
            canonIt != builtinCanonicalName.end() ? canonIt->second : expr.name();
        return name + "(" + joinArgs(expr.args()) + ")";
    }
    case Kind::ObservableRef: {
        if (expr.args().empty()) {
            return expr.name() + "()";
        }
        return expr.name() + "(" + joinArgs(expr.args()) + ")";
    }
    case Kind::TableFunction: {
        std::ostringstream out;
        out << "tfun(";
        if (!expr.tableFilePath().empty()) {
            const char quote =
                (expr.tableFilePath().find('\'') == std::string::npos) ? '\'' : '"';
            out << quote << expr.tableFilePath() << quote;
        } else {
            const auto writeValues = [&](const std::vector<double>& values) {
                out << '[';
                for (std::size_t i = 0; i < values.size(); ++i) {
                    if (i > 0) out << ", ";
                    out << std::setprecision(17) << values[i];
                }
                out << ']';
            };
            writeValues(expr.tableXValues());
            out << ", ";
            writeValues(expr.tableYValues());
        }
        if (!expr.args().empty()) {
            out << ", " << formatNetExpression(expr.args().front(), model);
        }
        if (expr.tableMethod() != "linear") {
            out << ", method=>\"" << expr.tableMethod() << "\"";
        }
        out << ')';
        return out.str();
    }
    }
    return expr.toBnglString();
}

struct ArrheniusInfo {
    std::string phiArg;
    std::string eaArg;
    std::optional<ast::Expression> prefactorExpr;
    std::optional<ast::Expression> phiExpr;
    std::optional<ast::Expression> eaExpr;
};

bool containsArrheniusCall(const ast::Expression& expr) {
    if (expr.kind() == ast::ExpressionKind::Function) {
        std::string lo = expr.name();
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (lo == "arrhenius" && expr.args().size() >= 2) {
            return true;
        }
    }
    for (const auto& child : expr.args()) {
        if (containsArrheniusCall(child)) return true;
    }
    return false;
}

std::optional<ArrheniusInfo> extractArrheniusFromAst(const ast::Expression& expr) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Function: {
        std::string lo = expr.name();
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (lo == "arrhenius" && expr.args().size() == 2) {
            return ArrheniusInfo{
                compactExpression(expr.args()[0].toBnglString()),
                compactExpression(expr.args()[1].toBnglString()),
                std::nullopt,
                expr.args()[0],
                expr.args()[1]};
        }
        return std::nullopt;
    }
    case Kind::Unary: {
        if (expr.args().size() != 1) return std::nullopt;
        if (expr.name() != "+" && expr.name() != "-") return std::nullopt;
        auto inner = extractArrheniusFromAst(expr.args().front());
        if (!inner.has_value()) return std::nullopt;
        if (expr.name() == "-") {
            inner->prefactorExpr = inner->prefactorExpr.has_value()
                ? ast::Expression::unary("-", *inner->prefactorExpr)
                : ast::Expression::number(-1.0);
        }
        return inner;
    }
    case Kind::Binary: {
        if (expr.args().size() != 2) return std::nullopt;
        const auto& op = expr.name();
        const auto& lhs = expr.args()[0];
        const auto& rhs = expr.args()[1];
        if (op == "*") {
            const bool lhsHas = containsArrheniusCall(lhs);
            const bool rhsHas = containsArrheniusCall(rhs);
            if (lhsHas && !rhsHas) {
                auto inner = extractArrheniusFromAst(lhs);
                if (!inner.has_value()) return std::nullopt;
                inner->prefactorExpr = inner->prefactorExpr.has_value()
                    ? ast::Expression::binary("*", *inner->prefactorExpr, rhs)
                    : rhs;
                return inner;
            }
            if (rhsHas && !lhsHas) {
                auto inner = extractArrheniusFromAst(rhs);
                if (!inner.has_value()) return std::nullopt;
                inner->prefactorExpr = inner->prefactorExpr.has_value()
                    ? ast::Expression::binary("*", lhs, *inner->prefactorExpr)
                    : lhs;
                return inner;
            }
            return std::nullopt;
        }
        if (op == "/") {
            if (containsArrheniusCall(lhs) && !containsArrheniusCall(rhs)) {
                auto inner = extractArrheniusFromAst(lhs);
                if (!inner.has_value()) return std::nullopt;
                const ast::Expression num = inner->prefactorExpr.has_value()
                    ? *inner->prefactorExpr
                    : ast::Expression::number(1.0);
                inner->prefactorExpr = ast::Expression::binary("/", num, rhs);
                return inner;
            }
            return std::nullopt;
        }
        return std::nullopt;
    }
    default:
        return std::nullopt;
    }
}

std::optional<ArrheniusInfo> parseArrhenius(const std::string& rateLaw) {
    // Parse "Arrhenius(phi, Ea)" allowing balanced parentheses inside arguments,
    // e.g. "Arrhenius(phi, (Ea0_SA / RT))". Also handles multiplicative/divisive
    // prefactors like "(0.5 * Arrhenius(phi, Ea0))".
    std::string s = rateLaw;
    auto startPos = s.find_first_not_of(" \t");
    if (startPos == std::string::npos) return std::nullopt;
    s = s.substr(startPos);
    auto endPos = s.find_last_not_of(" \t");
    if (endPos != std::string::npos) s = s.substr(0, endPos + 1);

    std::string lower = s;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower.rfind("arrhenius(", 0) == 0 || lower.rfind("arrhenius (", 0) == 0) {
        auto openParen = s.find('(');
        if (openParen != std::string::npos && s.back() == ')') {
            std::string inner = s.substr(openParen + 1, s.size() - openParen - 2);
            int depth = 0;
            std::size_t commaPos = std::string::npos;
            for (std::size_t i = 0; i < inner.size(); ++i) {
                if (inner[i] == '(') ++depth;
                else if (inner[i] == ')') --depth;
                else if (inner[i] == ',' && depth == 0) {
                    commaPos = i;
                    break;
                }
            }
            if (commaPos != std::string::npos) {
                std::string arg1 = inner.substr(0, commaPos);
                std::string arg2 = inner.substr(commaPos + 1);
                return ArrheniusInfo{compactExpression(arg1), compactExpression(arg2),
                                     std::nullopt, std::nullopt, std::nullopt};
            }
        }
    }

    if (lower.find("arrhenius") == std::string::npos) {
        return std::nullopt;
    }
    try {
        const auto parsed = bng::parser::parseExpression(s);
        return extractArrheniusFromAst(parsed);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<std::string> unitConversionExpression(const ast::Rxn& reaction, const ast::Model& model, const engine::GeneratedNetwork& network) {
    if (reaction.getReactants().size() <= 1) {
        return std::nullopt;
    }

    const auto npqFound = model.getOptions().find("NumberPerQuantityUnit");
    if (npqFound == model.getOptions().end()) {
        return std::nullopt;
    }

    std::string compartmentName;
    for (const auto reactantIndex : reaction.getReactants()) {
        const auto& compartment = network.species.get(reactantIndex).getCompartment();
        if (!compartment.empty()) {
            compartmentName = compartment;
            break;
        }
    }
    if (compartmentName.empty()) {
        return std::nullopt;
    }

    for (const auto& compartment : model.getCompartments()) {
        if (compartment.getName() == compartmentName) {
            std::string sizeText;
            for (const auto& parameter : model.getParameters().all()) {
                if (std::abs(parameter.getValue() - compartment.getVolume()) < 1e-18) {
                    sizeText = parameter.getName();
                    break;
                }
            }
            if (sizeText.empty()) {
                std::ostringstream out;
                out << std::setprecision(12) << compartment.getVolume();
                sizeText = compactExpression(out.str());
            }
            return "1/(" + npqFound->second + "*" + sizeText + ")";
        }
    }
    return std::nullopt;
}

std::optional<units::Unit> annotatedRateUnit(const ast::Rxn& reaction,
                                             const ast::Model& model) {
    const auto analysis = compile::analyzeUnits(model);
    if (reaction.getRateExpression().has_value()) {
        const auto inferred = analysis.inferredExpressions.find(
            reaction.getRateExpression()->toString());
        if (inferred != analysis.inferredExpressions.end()) return inferred->second;
        if (const auto direct = compile::inferExpressionUnit(model, *reaction.getRateExpression())) {
            return direct;
        }
    }
    auto rateName = compactExpression(reaction.getRateLaw());
    if (model.getParameters().contains(rateName)) {
        const auto& parameter = model.getParameters().get(rateName);
        if (parameter.hasUnit()) return parameter.getUnit();
    }

    const auto inferred = analysis.inferredParameters.find(rateName);
    if (inferred != analysis.inferredParameters.end()) return inferred->second;
    if (!rateName.empty()) {
        try {
            const auto parsedExpr = bng::parser::parseExpression(reaction.getRateLaw());
            if (const auto direct = compile::inferExpressionUnit(model, parsedExpr)) {
                const auto& d = direct->dimension;
                // For string-only imported rates (e.g. SBML kinetic laws), avoid
                // re-inferring volumetric (length != 0) rate units from parameters
                // whose compartment/Avogadro scaling is already baked into the law.
                if (d.length == 0 && (d.substance != 0 || d.time != 0)) {
                    return direct;
                }
            }
        } catch (...) {
        }
    }
    return std::nullopt;
}

units::ConversionContext unitConversionContext(const ast::Rxn& reaction,
                                                const ast::Model& model,
                                                const engine::GeneratedNetwork& network,
                                                const units::Unit* rateUnit = nullptr) {
    units::ConversionContext context;
    {
        std::string npqError;
        const auto npq = compile::resolveNumberPerQuantityUnit(model, &npqError);
        if (npq.has_value()) {
            context.numberPerQuantityUnit = *npq;
        } else if (!npqError.empty()) {
            throw std::runtime_error(npqError + " for unit-aware rate conversion");
        }
    }

    std::string compartmentName;
    const auto findCompartment = [&](const std::vector<std::size_t>& species) {
        for (const auto index : species) {
            const auto& compartment = network.species.get(index).getCompartment();
            if (!compartment.empty()) {
                if (compartmentName.empty()) compartmentName = compartment;
                else if (compartmentName != compartment) {
                    throw std::runtime_error(
                        "unit-aware reaction rate spans multiple compartments");
                }
            }
        }
    };
    findCompartment(reaction.getReactants());
    if (compartmentName.empty()) findCompartment(reaction.getProducts());

    const ast::Compartment* selected = nullptr;
    for (const auto& compartment : model.getCompartments()) {
        if (compartment.getName() == compartmentName) {
            selected = &compartment;
            break;
        }
    }
    if (selected == nullptr) {
        throw std::runtime_error(
            "unit-aware concentration rate requires a declared compartment");
    }
    if (rateUnit != nullptr && rateUnit->dimension.length != 0) {
        const std::size_t mol = reaction.getReactants().size();
        const int expectedDim = (mol == 0)
            ? -rateUnit->dimension.length
            : (mol > 1 ? rateUnit->dimension.length / static_cast<int>(mol - 1) : 0);
        if (expectedDim == 3 && selected->getDimension() != 3) {
            throw std::runtime_error(
                "unit-aware concentration rates require a three-dimensional compartment");
        }
        if (expectedDim > 0 && selected->getDimension() != expectedDim) {
            throw std::runtime_error(
                "unit-aware rate spatial dimension does not match compartment '" +
                selected->getName() + "' dimension");
        }
    }

    std::optional<units::Unit> volumeUnit;
    if (selected->hasUnit()) {
        volumeUnit = selected->getUnit();
    } else {
        std::string defaultRole = "volumeUnits";
        if (selected->getDimension() == 2 &&
            model.getUnitDefaults().count("areaUnits") != 0) {
            defaultRole = "areaUnits";
        } else if (selected->getDimension() == 1 &&
                   model.getUnitDefaults().count("lengthUnits") != 0) {
            defaultRole = "lengthUnits";
        }
        const auto defaultVolume = model.getUnitDefaults().find(defaultRole);
        if (defaultVolume != model.getUnitDefaults().end()) {
            const auto parsed = model.getUnitSystem().parse(defaultVolume->second);
            if (!parsed) throw std::runtime_error(
                "invalid " + defaultRole + " default: " + parsed.error);
            volumeUnit = *parsed.unit;
        }
    }
    if (!volumeUnit.has_value()) {
        throw std::runtime_error(
            "unit-aware concentration rate requires a compartment volume unit");
    }
    context.compartmentVolume = selected->getVolume();
    context.volumeUnit = *volumeUnit;
    return context;
}

// Perl-faithful unit conversion factor (Rxn.pm:100-197).
// For bimolecular+ reactions: divide by remaining compartment sizes after anchor.
// For zero-order synthesis: multiply by product compartment size.
std::optional<double> unitConversionFactor(const ast::Rxn& reaction, const ast::Model& model, const engine::GeneratedNetwork& network) {
    // NET reaction rate strings already include this conversion. Imported
    // networks must keep the serialized rate as-is across simulation and
    // subsequent writers, even when the caller supplies compartment context.
    if (network.ratesIncludeUnitConversion) return std::nullopt;

    if (compile::unitMode(model) != compile::UnitMode::Off) {
        if (const auto rateUnit = annotatedRateUnit(reaction, model)) {
            if (rateUnit->dimension.length == 0) {
                // Reject physically inconsistent compartments (e.g. a 1D/2D compartment
                // given a 3D volumetric unit like [fL]) even on 1st-order [s^-1] rates.
                for (const auto index : reaction.getReactants()) {
                    const auto& compName = network.species.get(index).getCompartment();
                    if (compName.empty()) continue;
                    for (const auto& compartment : model.getCompartments()) {
                        if (compartment.getName() == compName && compartment.getDimension() != 3) {
                            const bool has3DUnit = compartment.hasUnit()
                                ? (compartment.getUnit()->dimension.length == 3)
                                : (model.getUnitDefaults().count("volumeUnits") != 0 &&
                                   !(compartment.getDimension() == 2 && model.getUnitDefaults().count("areaUnits") != 0) &&
                                   !(compartment.getDimension() == 1 && model.getUnitDefaults().count("lengthUnits") != 0));
                            if (has3DUnit) {
                                throw std::runtime_error(
                                    "unit-aware concentration rates require a three-dimensional compartment");
                            }
                        }
                    }
                }
                units::ConversionContext context;
                {
                    std::string npqError;
                    const auto npq = compile::resolveNumberPerQuantityUnit(model, &npqError);
                    if (npq.has_value()) {
                        context.numberPerQuantityUnit = *npq;
                    } else if (!npqError.empty()) {
                        throw std::runtime_error(npqError + " for unit-aware rate conversion");
                    }
                }
                const auto converted = units::stochasticRateFactor(
                    *rateUnit, reaction.getReactants().size(), context);
                if (!converted) {
                    throw std::runtime_error(
                        "unit-aware rate conversion failed for '" + reaction.getRateLaw() + "': " +
                        converted.error);
                }
                return converted.factor;
            }
            const auto context = unitConversionContext(reaction, model, network, &(*rateUnit));
            const auto converted = units::stochasticRateFactor(
                *rateUnit, reaction.getReactants().size(), context);
            if (!converted) {
                throw std::runtime_error(
                    "unit-aware rate conversion failed for '" + reaction.getRateLaw() + "': " +
                    converted.error);
            }
            return converted.factor;
        }
    }

    if (model.getCompartments().empty()) return std::nullopt;

    // Build compartment dimension and size lookups
    std::unordered_map<std::string, int> compDim;
    std::unordered_map<std::string, double> compSize;
    for (const auto& c : model.getCompartments()) {
        compDim[c.getName()] = c.getDimension();
        compSize[c.getName()] = c.getVolume();
    }

    std::string npqError;
    const std::optional<double> npq = compile::resolveNumberPerQuantityUnit(model, &npqError);
    if (!npq.has_value() && !npqError.empty()) {
        throw std::runtime_error(npqError);
    }

    if (!reaction.getReactants().empty()) {
        // Order >= 1: collect reactant compartment geometry in reactant order
        // and defer to the shared helper, which anchors the first surface, else
        // the first volume, else the first reactant of any other dimension and
        // divides by the sizes of the rest.  Sizes carry the NumberPerQuantity
        // bridge here because the helper is a pure geometry function.
        std::vector<compile::ReactantCompartment> reactants;
        for (const auto idx : reaction.getReactants()) {
            const auto& comp = network.species.get(idx).getCompartment();
            if (comp.empty()) continue;
            auto dimIt = compDim.find(comp);
            if (dimIt == compDim.end()) continue;
            double size = compSize[comp];
            if (npq) size *= *npq;
            reactants.push_back({dimIt->second, size});
        }
        return compile::reactantUnitConversionFactor(reactants);
    } else if (!reaction.getProducts().empty()) {
        // Zero-order synthesis: multiply by product compartment size only when
        // all products share the same declared compartment (matching BNG2 Rxn.pm:200-217).
        std::string prodComp;
        for (const auto idx : reaction.getProducts()) {
            const auto& comp = network.species.get(idx).getCompartment();
            if (comp.empty()) {
                return std::nullopt;
            }
            if (prodComp.empty()) {
                prodComp = comp;
            } else if (prodComp != comp) {
                return std::nullopt;
            }
        }
        if (prodComp.empty()) return std::nullopt;
        auto sizeIt = compSize.find(prodComp);
        if (sizeIt == compSize.end()) return std::nullopt;
        return sizeIt->second;
    }
    return std::nullopt;
}

std::string formatDoubleScientific(double value) {
    std::ostringstream out;
    out << std::setprecision(8) << std::scientific << value;
    auto text = out.str();
    std::replace(text.begin(), text.end(), 'E', 'e');
    return text;
}

ast::Expression substituteRuleExprParams(
    const ast::Expression& expr,
    const std::unordered_map<std::string, ast::Expression>& subs,
    int depth) {
    if (depth > 64) return expr;
    switch (expr.kind()) {
    case ast::ExpressionKind::Number:
        return expr;
    case ast::ExpressionKind::Identifier: {
        const auto it = subs.find(expr.name());
        return it != subs.end() ? it->second : expr;
    }
    case ast::ExpressionKind::Unary:
        return ast::Expression::unary(
            expr.name(), substituteRuleExprParams(expr.args().front(), subs, depth + 1));
    case ast::ExpressionKind::Binary:
        return ast::Expression::binary(
            expr.name(),
            substituteRuleExprParams(expr.args()[0], subs, depth + 1),
            substituteRuleExprParams(expr.args()[1], subs, depth + 1));
    case ast::ExpressionKind::Function:
    case ast::ExpressionKind::ObservableRef: {
        std::vector<ast::Expression> newArgs;
        newArgs.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            newArgs.push_back(substituteRuleExprParams(arg, subs, depth + 1));
        }
        return expr.kind() == ast::ExpressionKind::Function
            ? ast::Expression::function(expr.name(), std::move(newArgs))
            : ast::Expression::observableRef(expr.name(), std::move(newArgs));
    }
    case ast::ExpressionKind::TableFunction: {
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            substituteRuleExprParams(expr.args().front(), subs, depth + 1),
            expr.tableMethod());
    }
    }
    return expr;
}

ast::Expression expandParameterizedModelFunctions(
    const ast::Expression& expr,
    const std::vector<ast::Function>& functions,
    int depth,
    bool expandZeroArg = false) {
    if (depth > 32) return expr;
    switch (expr.kind()) {
    case ast::ExpressionKind::Number:
        return expr;
    case ast::ExpressionKind::Identifier:
        if (expandZeroArg) {
            for (const auto& fn : functions) {
                if (fn.getArgs().empty() && fn.getName() == expr.name()) {
                    return expandParameterizedModelFunctions(
                        fn.getExpression(), functions, depth + 1, expandZeroArg);
                }
            }
        }
        return expr;
    case ast::ExpressionKind::Unary:
        return ast::Expression::unary(
            expr.name(),
            expandParameterizedModelFunctions(
                expr.args().front(), functions, depth + 1, expandZeroArg));
    case ast::ExpressionKind::Binary:
        return ast::Expression::binary(
            expr.name(),
            expandParameterizedModelFunctions(
                expr.args()[0], functions, depth + 1, expandZeroArg),
            expandParameterizedModelFunctions(
                expr.args()[1], functions, depth + 1, expandZeroArg));
    case ast::ExpressionKind::Function:
    case ast::ExpressionKind::ObservableRef: {
        std::vector<ast::Expression> newArgs;
        newArgs.reserve(expr.args().size());
        for (const auto& arg : expr.args()) {
            newArgs.push_back(expandParameterizedModelFunctions(
                arg, functions, depth + 1, expandZeroArg));
        }
        if (!newArgs.empty() || expandZeroArg) {
            for (const auto& fn : functions) {
                if (fn.getName() == expr.name() &&
                    fn.getArgs().size() == newArgs.size()) {
                    std::unordered_map<std::string, ast::Expression> subs;
                    for (std::size_t i = 0; i < newArgs.size(); ++i) {
                        subs.emplace(fn.getArgs()[i], newArgs[i]);
                    }
                    return expandParameterizedModelFunctions(
                        substituteRuleExprParams(fn.getExpression(), subs, 0),
                        functions, depth + 1, expandZeroArg);
                }
            }
        }
        return expr.kind() == ast::ExpressionKind::Function
            ? ast::Expression::function(expr.name(), std::move(newArgs))
            : ast::Expression::observableRef(expr.name(), std::move(newArgs));
    }
    case ast::ExpressionKind::TableFunction: {
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            expandParameterizedModelFunctions(
                expr.args().front(), functions, depth + 1, expandZeroArg),
            expr.tableMethod());
    }
    }
    return expr;
}

bool containsImplicitSaturatingMacroForArity(
    const ast::Expression& expr, std::size_t reactantCount) {
    if (expr.kind() == ast::ExpressionKind::Function ||
        expr.kind() == ast::ExpressionKind::ObservableRef) {
        const std::string lower = detail::toLowerAscii(expr.name());
        const std::size_t nargs = expr.args().size();
        if (lower == "sat") {
            if (nargs == 1 ||
                (reactantCount > 0 &&
                 (nargs == 2 || (nargs >= 4 && nargs <= reactantCount + 1)))) {
                return true;
            }
        } else if (lower == "mm") {
            if (nargs == 2 && reactantCount > 0) return true;
        } else if (lower == "hill") {
            if ((nargs == 2 || nargs == 3) && reactantCount > 0) return true;
        }
    }
    for (const auto& child : expr.args()) {
        if (containsImplicitSaturatingMacroForArity(child, reactantCount)) {
            return true;
        }
    }
    return false;
}

ast::Expression expandForArrhenius(
    const ast::Expression& expr, const ast::Model& model) {
    return ast::partialEvaluate(
        expandParameterizedModelFunctions(expr, model.getFunctions(), 0, true),
        model.getFunctions());
}

bool containsExpandedArrhenius(
    const ast::Expression& expr, const ast::Model& model) {
    if (containsArrheniusCall(expr)) return true;
    return containsArrheniusCall(expandForArrhenius(expr, model));
}

ast::Expression rewriteArrheniusCalls(
    const ast::Expression& expr,
    const std::function<ast::Expression(const ast::Expression&, const ast::Expression&)>& lowerCall) {
    using Kind = ast::ExpressionKind;
    if (expr.kind() == Kind::Function) {
        std::string lo = expr.name();
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (lo == "arrhenius" && expr.args().size() == 2) {
            return lowerCall(
                rewriteArrheniusCalls(expr.args()[0], lowerCall),
                rewriteArrheniusCalls(expr.args()[1], lowerCall));
        }
    }
    if (expr.args().empty()) return expr;
    std::vector<ast::Expression> newArgs;
    newArgs.reserve(expr.args().size());
    for (const auto& arg : expr.args()) {
        newArgs.push_back(rewriteArrheniusCalls(arg, lowerCall));
    }
    switch (expr.kind()) {
    case Kind::Unary:
        return ast::Expression::unary(expr.name(), std::move(newArgs[0]));
    case Kind::Binary:
        return ast::Expression::binary(expr.name(), std::move(newArgs[0]), std::move(newArgs[1]));
    case Kind::Function:
        return ast::Expression::function(expr.name(), std::move(newArgs));
    case Kind::ObservableRef:
        return ast::Expression::observableRef(expr.name(), std::move(newArgs));
    case Kind::TableFunction:
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            std::move(newArgs[0]), expr.tableMethod());
    default:
        return expr;
    }
}

std::optional<ArrheniusInfo> extractExpandedArrhenius(
    const ast::Expression& expr, const ast::Model& model) {
    if (auto direct = extractArrheniusFromAst(expr); direct.has_value()) {
        return direct;
    }
    const auto expanded = expandForArrhenius(expr, model);
    return extractArrheniusFromAst(expanded);
}

std::optional<ast::Expression> dynamicCompartmentConversionImpl(
    const ast::Rxn& reaction,
    const ast::Model& model,
    const engine::GeneratedNetwork& network);

bool expressionHasDynamicDependency(
    const ast::Expression& expr,
    const ast::Model& model,
    const std::unordered_set<std::string>& eventTargets,
    std::unordered_set<std::string>& visited) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return false;
    case Kind::Identifier: {
        const auto& dep = expr.name();
        if (dep == "time" || dep == "TIME") return true;
        if (eventTargets.count(dep) != 0) return true;
        for (const auto& obs : model.getObservables()) {
            if (obs.getName() == dep) return true;
        }
        if (model.getParameters().contains(dep)) {
            if (visited.insert("p:" + dep).second) {
                return expressionHasDynamicDependency(
                    model.getParameters().get(dep).getExpression(),
                    model, eventTargets, visited);
            }
            return false;
        }
        for (const auto& fn : model.getFunctions()) {
            if (fn.getName() == dep && fn.getArgs().empty()) {
                if (visited.insert("f:" + dep).second) {
                    return expressionHasDynamicDependency(
                        fn.getExpression(), model, eventTargets, visited);
                }
                return false;
            }
        }
        for (const auto& comp : model.getCompartments()) {
            if (comp.getName() == dep) {
                if (comp.isVolumeTimeDependent()) return true;
                if (comp.getVolumeExpression().has_value() &&
                    visited.insert("c:" + dep).second) {
                    return expressionHasDynamicDependency(
                        *comp.getVolumeExpression(), model, eventTargets, visited);
                }
            }
        }
        return false;
    }
    case Kind::ObservableRef:
        for (const auto& obs : model.getObservables()) {
            if (obs.getName() == expr.name()) return true;
        }
        [[fallthrough]];
    case Kind::Function: {
        for (const auto& fn : model.getFunctions()) {
            if (fn.getName() == expr.name() &&
                fn.getArgs().size() == expr.args().size()) {
                if (visited.insert("f:" + expr.name() + "/" + std::to_string(expr.args().size())).second) {
                    if (expressionHasDynamicDependency(
                            fn.getExpression(), model, eventTargets, visited)) {
                        return true;
                    }
                }
                break;
            }
        }
        for (const auto& arg : expr.args()) {
            if (expressionHasDynamicDependency(arg, model, eventTargets, visited)) {
                return true;
            }
        }
        return false;
    }
    case Kind::Unary:
    case Kind::Binary:
    case Kind::TableFunction:
        for (const auto& child : expr.args()) {
            if (expressionHasDynamicDependency(child, model, eventTargets, visited)) {
                return true;
            }
        }
        return false;
    }
    return false;
}

std::string trimAndStripNetActionQuotes(const std::string& raw) {
    std::size_t start = 0;
    std::size_t end = raw.size();
    while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
    std::string out = raw.substr(start, end - start);
    if (out.size() >= 2 &&
        ((out.front() == '"' && out.back() == '"') ||
         (out.front() == '\'' && out.back() == '\''))) {
        out = out.substr(1, out.size() - 2);
        std::size_t s2 = 0;
        std::size_t e2 = out.size();
        while (s2 < e2 && std::isspace(static_cast<unsigned char>(out[s2]))) ++s2;
        while (e2 > s2 && std::isspace(static_cast<unsigned char>(out[e2 - 1]))) --e2;
        out = out.substr(s2, e2 - s2);
    }
    return out;
}

void collectActionPhaseMutationTargets(
    const ast::Model& model,
    std::unordered_set<std::string>& setVolumeTargets,
    std::unordered_set<std::string>& setParameterTargets) {
    bool sawSimulate = false;
    std::unordered_set<std::string> anyPriorSetParameterTargets;
    std::unordered_set<std::string> pendingVolumeTargets;
    std::unordered_set<std::string> pendingParameterTargets;
    for (const auto& action : model.getActions()) {
        if (action.name == "simulate" || action.name == "simulate_ode" ||
            action.name == "simulate_ssa" || action.name == "simulate_pla" ||
            action.name == "simulate_nf" || action.name == "simulate_rm") {
            if (sawSimulate) {
                const auto contIt = action.arguments.find("continue");
                bool isContinue = false;
                if (contIt != action.arguments.end()) {
                    std::string v = trimAndStripNetActionQuotes(contIt->second);
                    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
                        return static_cast<char>(std::tolower(c));
                    });
                    isContinue = (v == "1" || v == "true");
                }
                if (isContinue) {
                    setVolumeTargets.insert(
                        pendingVolumeTargets.begin(), pendingVolumeTargets.end());
                    setParameterTargets.insert(
                        pendingParameterTargets.begin(), pendingParameterTargets.end());
                }
            }
            pendingVolumeTargets.clear();
            pendingParameterTargets.clear();
            sawSimulate = true;
            continue;
        }
        if (action.name == "setparameter") {
            const auto tIt = action.arguments.find("target");
            if (tIt == action.arguments.end()) continue;
            const std::string target = trimAndStripNetActionQuotes(tIt->second);
            if (target.empty()) continue;
            anyPriorSetParameterTargets.insert(target);
            if (sawSimulate) {
                pendingParameterTargets.insert(target);
            }
            continue;
        }
        if (!sawSimulate) continue;
        if (action.name == "resetparameters") {
            pendingParameterTargets.insert(
                anyPriorSetParameterTargets.begin(), anyPriorSetParameterTargets.end());
        } else if (action.name == "setvolume") {
            const auto tIt = action.arguments.find("target");
            if (tIt == action.arguments.end()) continue;
            const std::string target = trimAndStripNetActionQuotes(tIt->second);
            if (!target.empty()) {
                pendingVolumeTargets.insert(target);
            }
        }
    }
}

bool compartmentIsDynamic(
    const ast::Compartment& comp,
    const ast::Model& model,
    bool includeActionPhaseMutations = false) {
    if (comp.isVolumeTimeDependent()) return true;
    std::unordered_set<std::string> setVolTargets;
    std::unordered_set<std::string> eventTargets;
    if (includeActionPhaseMutations) {
        collectActionPhaseMutationTargets(model, setVolTargets, eventTargets);
        if (setVolTargets.count(comp.getName()) != 0) return true;
    }
    if (!comp.getVolumeExpression().has_value()) return false;
    for (const auto& ev : model.getEvents()) {
        for (const auto& asgn : ev.assignments) {
            eventTargets.insert(asgn.target);
        }
    }
    std::unordered_set<std::string> visited;
    visited.insert("c:" + comp.getName());
    return expressionHasDynamicDependency(*comp.getVolumeExpression(), model, eventTargets, visited);
}

std::optional<ast::Expression> dynamicCompartmentConversionImpl(
    const ast::Rxn& reaction,
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    bool includeActionPhaseMutations = false) {
    if (network.ratesIncludeUnitConversion || model.getCompartments().empty()) {
        return std::nullopt;
    }
    if (compile::unitMode(model) != compile::UnitMode::Off) {
        if (const auto rateUnit = annotatedRateUnit(reaction, model)) {
            if (rateUnit->dimension.length == 0) return std::nullopt;
        }
    }

    std::unordered_set<std::string> setVolTargets;
    std::unordered_set<std::string> unusedParamTargets;
    if (includeActionPhaseMutations) {
        collectActionPhaseMutationTargets(model, setVolTargets, unusedParamTargets);
    }

    std::unordered_map<std::string, const ast::Compartment*> compsByName;
    for (const auto& comp : model.getCompartments()) {
        compsByName.emplace(comp.getName(), &comp);
    }
    std::string npqError;
    const std::optional<double> npq = compile::resolveNumberPerQuantityUnit(model, &npqError);

    const auto compartmentSizeExpr = [&](const ast::Compartment& comp, bool applyNpq) -> ast::Expression {
        const bool directSetVol = setVolTargets.count(comp.getName()) != 0;
        ast::Expression expr = directSetVol
            ? ast::Expression::identifier(comp.getName())
            : (comp.getVolumeExpression().has_value()
                   ? *comp.getVolumeExpression()
                   : ast::Expression::number(comp.getVolume()));
        if (applyNpq && npq.has_value()) {
            expr = ast::Expression::binary("*", ast::Expression::number(*npq), std::move(expr));
        }
        return expr;
    };

    if (!reaction.getReactants().empty()) {
        std::vector<const ast::Compartment*> surfaces;
        std::vector<const ast::Compartment*> volumes;
        std::vector<const ast::Compartment*> others;
        for (const auto idx : reaction.getReactants()) {
            const auto& compName = network.species.get(idx).getCompartment();
            if (compName.empty()) continue;
            const auto it = compsByName.find(compName);
            if (it == compsByName.end()) continue;
            const auto* comp = it->second;
            if (comp->getDimension() == 2) surfaces.push_back(comp);
            else if (comp->getDimension() == 3) volumes.push_back(comp);
            else others.push_back(comp);
        }
        if (!surfaces.empty()) surfaces.erase(surfaces.begin());
        else if (!volumes.empty()) volumes.erase(volumes.begin());
        else if (!others.empty()) others.erase(others.begin());

        std::vector<const ast::Compartment*> remaining;
        remaining.reserve(surfaces.size() + volumes.size() + others.size());
        remaining.insert(remaining.end(), surfaces.begin(), surfaces.end());
        remaining.insert(remaining.end(), volumes.begin(), volumes.end());
        remaining.insert(remaining.end(), others.begin(), others.end());
        if (remaining.empty()) return std::nullopt;

        const bool anyDyn = std::any_of(
            remaining.begin(), remaining.end(),
            [&](const ast::Compartment* comp) {
                return compartmentIsDynamic(*comp, model, includeActionPhaseMutations);
            });
        if (!anyDyn) return std::nullopt;

        ast::Expression denom = compartmentSizeExpr(*remaining.front(), true);
        for (std::size_t i = 1; i < remaining.size(); ++i) {
            denom = ast::Expression::binary(
                "*", std::move(denom), compartmentSizeExpr(*remaining[i], true));
        }
        ast::Expression dynExpr = ast::Expression::binary(
            "/", ast::Expression::number(1.0), std::move(denom));
        if (compile::unitMode(model) != compile::UnitMode::Off) {
            if (const auto staticFactor = unitConversionFactor(reaction, model, network)) {
                double staticRemainingProd = 1.0;
                for (const auto* comp : remaining) {
                    staticRemainingProd *= comp->getVolume() * (npq ? *npq : 1.0);
                }
                const double bridgeFactor = (*staticFactor) * staticRemainingProd;
                if (std::isfinite(bridgeFactor) && std::abs(bridgeFactor - 1.0) >= 1e-12) {
                    dynExpr = ast::Expression::binary(
                        "*", ast::Expression::number(bridgeFactor), std::move(dynExpr));
                }
            }
        }
        return dynExpr;
    }

    if (!reaction.getProducts().empty()) {
        std::string prodComp;
        for (const auto idx : reaction.getProducts()) {
            const auto& compName = network.species.get(idx).getCompartment();
            if (compName.empty()) return std::nullopt;
            if (prodComp.empty()) prodComp = compName;
            else if (prodComp != compName) return std::nullopt;
        }
        const auto it = compsByName.find(prodComp);
        if (it == compsByName.end() ||
            !compartmentIsDynamic(*it->second, model, includeActionPhaseMutations)) {
            return std::nullopt;
        }
        ast::Expression dynExpr = compartmentSizeExpr(*it->second, false);
        if (compile::unitMode(model) != compile::UnitMode::Off) {
            if (const auto staticFactor = unitConversionFactor(reaction, model, network)) {
                const double staticVol = it->second->getVolume();
                if (staticVol > 0.0) {
                    const double bridgeFactor = (*staticFactor) / staticVol;
                    if (std::isfinite(bridgeFactor) && std::abs(bridgeFactor - 1.0) >= 1e-12) {
                        dynExpr = ast::Expression::binary(
                            "*", ast::Expression::number(bridgeFactor), std::move(dynExpr));
                    }
                }
            }
        }
        return dynExpr;
    }
    return std::nullopt;
}

} // namespace

bool NetWriter::isDynamicCompartment(
    const ast::Compartment& compartment,
    const ast::Model& model,
    bool includeActionPhaseMutations) {
    return compartmentIsDynamic(compartment, model, includeActionPhaseMutations);
}

std::optional<ast::Expression> NetWriter::dynamicUnitConversionExpression(
    const ast::Rxn& reaction,
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    bool includeActionPhaseMutations) {
    return dynamicCompartmentConversionImpl(reaction, model, network, includeActionPhaseMutations);
}

std::optional<double> NetWriter::computeUnitConversionFactor(
    const ast::Rxn& reaction,
    const ast::Model& model,
    const engine::GeneratedNetwork& network) {
    return unitConversionFactor(reaction, model, network);
}

std::unordered_map<std::string, DerivedRateInfo> NetWriter::buildDerivedRateParams(
    const ast::Model& model,
    const engine::GeneratedNetwork& network) {
    std::unordered_map<std::string, DerivedRateInfo> derived;
    int rateLawCounter = 1;
    const compile::CompiledModel compiledModel(model);
    const engine::ObservableProjection observableProjection(compiledModel);
    auto evaluateObservableCountOnSpecies = [&](const std::string& obsName,
                                                std::size_t speciesIdx) -> std::size_t {
        if (speciesIdx >= network.species.size()) return 0;
        const auto& sp = network.species.get(speciesIdx);
        for (std::size_t obsIdx = 0; obsIdx < observableProjection.size(); ++obsIdx) {
            if (observableProjection.name(obsIdx) == obsName) {
                const int w = observableProjection.weight(
                    obsIdx, sp.getSpeciesGraph().getGraph(), sp.getCompartment());
                return w > 0 ? static_cast<std::size_t>(w) : 0;
            }
        }
        return 0;
    };

    // Helper: Check if expression is a bare identifier (parameter or function name,
    // NOT a bare numeric literal like 0.01 which BNG2 .net requires wrapped in a rateLaw parameter).
    auto isSimpleExpression = [&](const std::string& expr) -> bool {
        const auto first = expr.find_first_not_of(" \t");
        if (first == std::string::npos) return false;
        const auto last = expr.find_last_not_of(" \t");
        const std::string trimmed = expr.substr(first, last - first + 1);
        if (trimmed.empty()) return false;
        const unsigned char lead = static_cast<unsigned char>(trimmed.front());
        if (std::isalpha(lead) == 0 && lead != '_') return false;
        return std::all_of(trimmed.begin(), trimmed.end(),
            [](unsigned char c) { return std::isalnum(c) != 0 || c == '_'; });
    };

    // Helper: Check if expression references observables via exact AST symbol matching
    std::unordered_set<std::string> observableNameSet;
    for (const auto& obs : model.getObservables()) {
        observableNameSet.insert(obs.getName());
    }
    auto referencesObservablesAst = [&](const ast::Expression& expressionTree) -> bool {
        std::function<bool(const ast::Expression&)> visit = [&](
            const ast::Expression& current) {
            if ((current.kind() == ast::ExpressionKind::Identifier ||
                 current.kind() == ast::ExpressionKind::Function ||
                 current.kind() == ast::ExpressionKind::ObservableRef) &&
                observableNameSet.count(current.name()) > 0 &&
                !model.getParameters().contains(current.name())) {
                return true;
            }
            for (const auto& child : current.args()) {
                if (visit(child)) return true;
            }
            return false;
        };
        return visit(expressionTree);
    };

    auto referencesModelFunction = [&](const ast::Expression& expression) {
        std::function<bool(const ast::Expression&)> visit = [&](
            const ast::Expression& current) {
            if (current.kind() == ast::ExpressionKind::Function ||
                current.kind() == ast::ExpressionKind::ObservableRef ||
                (current.kind() == ast::ExpressionKind::Identifier &&
                 !model.getParameters().contains(current.name()))) {
                for (const auto& function : model.getFunctions()) {
                    if (function.getName() == current.name() &&
                        (current.kind() != ast::ExpressionKind::Identifier ||
                         function.getArgs().empty())) {
                        return true;
                    }
                }
            }
            for (const auto& child : current.args()) {
                if (visit(child)) return true;
            }
            return false;
        };
        return visit(expression);
    };

    // A rate law that reads the simulation clock (directly or via a
    // time-dependent parameter) is dynamic even when it names neither an
    // observable nor a model function: the parameter-only resolver used to fold
    // it cannot evaluate the clock, so folding `k*p_dyn` would silently emit
    // 0 / t=0 for the whole run.
    auto referencesSimulationTime = [&](const ast::Expression& expression) {
        std::function<bool(const ast::Expression&)> visit = [&](
            const ast::Expression& current) {
            if ((current.kind() == ast::ExpressionKind::Identifier ||
                 current.kind() == ast::ExpressionKind::Function) &&
                (current.name() == "time" ||
                 (current.name() == "t" &&
                  ((current.kind() == ast::ExpressionKind::Function &&
                    current.args().empty()) ||
                   !model.getParameters().contains("t"))))) {
                return true;
            }
            if (current.kind() == ast::ExpressionKind::Identifier &&
                model.getParameters().contains(current.name()) &&
                model.getParameters().isTimeDependent(current.name())) {
                return true;
            }
            for (const auto& child : current.args()) {
                if (visit(child)) return true;
            }
            return false;
        };
        return visit(expression);
    };

    auto isDynamicRateExpression = [&](const std::string& /*expression*/,
                                       const ast::Expression& expressionTree) {
        return referencesSimulationTime(expressionTree) ||
               referencesObservablesAst(expressionTree) ||
               referencesModelFunction(expressionTree);
    };

    const auto expandParameterizedFunctions = [&](const ast::Expression& expr, int depth) {
        return expandParameterizedModelFunctions(expr, model.getFunctions(), depth);
    };

    // Process rules in BNGL order to match Perl output
    std::size_t sourceRuleIndex = 0;
    for (const auto& rule : model.getReactionRules()) {
        ++sourceRuleIndex;
        const std::string ruleName = rule.getRuleName();

        // Skip if already processed
        if (derived.find(ruleName) != derived.end()) {
            continue;
        }

        // Get forward rate expression
        if (rule.getRates().empty()) {
            continue;
        }

        const auto& sourceRateExprObj = rule.getRates()[0];
        const auto rateExprObj =
            ast::partialEvaluate(sourceRateExprObj, model.getFunctions());
        const std::string rateExpr = rateExprObj.toBnglString();
        const bool sourceRateIsModelFunction =
            (sourceRateExprObj.kind() == ast::ExpressionKind::Function ||
             sourceRateExprObj.kind() == ast::ExpressionKind::ObservableRef ||
             (sourceRateExprObj.kind() == ast::ExpressionKind::Identifier &&
              !model.getParameters().contains(sourceRateExprObj.name()))) &&
            std::any_of(model.getFunctions().begin(), model.getFunctions().end(),
                        [&](const auto& function) {
                            return function.getName() == sourceRateExprObj.name() &&
                                   (sourceRateExprObj.kind() != ast::ExpressionKind::Identifier ||
                                    function.getArgs().empty());
                        });
        // Keep the top-level model-function identity for writer routing even
        // when partial evaluation reduces its body to a constant.  In
        // particular, the model-function branch must still derive a complex
        // reverse rate for reversible rules.
        const auto& functionRateExprObj =
            sourceRateIsModelFunction ? sourceRateExprObj : rateExprObj;

    const auto hasLocalRateContext = [&](const std::string &directionName) {
      return std::any_of(
          network.reactions.all().begin(), network.reactions.all().end(),
          [&](const auto &reaction) {
            return reaction.getOriginRuleName() == directionName &&
                   reaction.getRateLaw().find("|local:") != std::string::npos;
          });
    };
    const auto localScopeArgument = [&](const std::string &directionName,
                                        const ast::Expression &expression)
        -> std::optional<std::string> {
      if (!hasLocalRateContext(directionName)) return std::nullopt;
      std::optional<std::string> scopeName;
      std::function<void(const ast::Expression &)> visit =
          [&](const ast::Expression &current) {
        if (scopeName.has_value()) return;
        if (current.kind() == ast::ExpressionKind::Function ||
            current.kind() == ast::ExpressionKind::ObservableRef) {
          const auto function = std::find_if(
              compiledModel.functions().begin(), compiledModel.functions().end(),
              [&](const auto &candidate) {
                return candidate.name == current.name();
              });
          if (function != compiledModel.functions().end() &&
              function->argumentKinds.size() == current.args().size()) {
            for (std::size_t index = 0; index < function->argumentKinds.size();
                 ++index) {
              if (function->argumentKinds[index] ==
                      compile::FunctionArgumentKind::LocalScope &&
                  current.args()[index].kind() == ast::ExpressionKind::Identifier) {
                scopeName = current.args()[index].name();
                return;
              }
            }
          }
          if (current.kind() == ast::ExpressionKind::ObservableRef &&
              current.args().size() == 1 &&
              current.args().front().kind() == ast::ExpressionKind::Identifier) {
            const auto observable = std::find_if(
                model.getObservables().begin(), model.getObservables().end(),
                [&](const auto &candidate) {
                  return candidate.getName() == current.name();
                });
            if (observable != model.getObservables().end()) {
              scopeName = current.args().front().name();
              return;
            }
          }
        }
        for (const auto &argument : current.args()) visit(argument);
      };
      visit(expression);
      return scopeName;
    };
    const auto hasScopedFunctionContext = [&](const std::string &directionName,
                                              const ast::Expression &expression) {
      return localScopeArgument(directionName, expression).has_value();
    };
    auto maybeDeriveReverseRate = [&]() {
        if (!rule.isBidirectional() || rule.getRates().size() <= 1) return;
        const std::string reverseRuleName = "_reverse__" + ruleName;
        if (derived.find(reverseRuleName) != derived.end()) return;
        const auto& rawReverseRate = rule.getRates()[1];
        if (containsExpandedArrhenius(rawReverseRate, model)) {
            return;
        }
        const auto reverseRateExprObj = ast::partialEvaluate(
            expandParameterizedFunctions(rawReverseRate, 0),
            model.getFunctions());
        if (reverseRateExprObj.kind() == ast::ExpressionKind::Function &&
            builtinRateLawFunctions.count(reverseRateExprObj.name()) > 0) {
            return;
        }
        if (containsImplicitSaturatingMacroForArity(
                reverseRateExprObj, rule.getProductPatterns().size())) {
            return;
        }
        bool reverseIsDirectModelFunction = false;
        if ((rawReverseRate.kind() == ast::ExpressionKind::Function ||
             rawReverseRate.kind() == ast::ExpressionKind::ObservableRef ||
             rawReverseRate.kind() == ast::ExpressionKind::Identifier) &&
            rawReverseRate.args().empty()) {
            for (const auto& function : model.getFunctions()) {
                if (function.getName() == rawReverseRate.name() &&
                    function.getArgs().empty()) {
                    reverseIsDirectModelFunction = true;
                    break;
                }
            }
        }
        const std::string reverseRateExpr = reverseRateExprObj.toBnglString();
        if (!reverseIsDirectModelFunction && !isSimpleExpression(reverseRateExpr)) {
            const bool reverseAsFunction = isDynamicRateExpression(
                reverseRateExpr, reverseRateExprObj);
            const std::string reverseParamName =
                (reverseAsFunction ? "_rateLaw" : "rateLaw") +
                std::to_string(rateLawCounter++);
            derived.emplace(
                reverseRuleName,
                DerivedRateInfo {
                    reverseParamName,
                    reverseRateExpr,
                    reverseRateExprObj,
                    true,  // reverseDirection
                    reverseAsFunction
                });
        }
    };

    std::unordered_set<std::string> functionScan;
    const std::string reverseRuleName = "_reverse__" + ruleName;
    const bool hasForwardScopedFunction = hasScopedFunctionContext(ruleName, rateExprObj);
    const bool hasReverseScopedFunction = rule.getRates().size() > 1 &&
        hasScopedFunctionContext(reverseRuleName, rule.getRates()[1]);
    if (containsFunctionProduct(rateExprObj, model, functionScan) ||
        hasForwardScopedFunction || hasReverseScopedFunction) {
      const auto buildPerReactionRateInfo =
          [&](const std::string &directionName,
              const ast::Expression &expression) {
            DerivedRateInfo info;
            info.paramName = directionName + "_local";
            if (hasScopedFunctionContext(directionName, expression)) {
              info.paramName = (directionName == ruleName ? "__R" : "__reverse__R") +
                  std::to_string(sourceRuleIndex) + "_local";
            }
            info.expression = "0";
            info.exprTree = ast::Expression::number(0.0);
            info.isPerReactionLocalFunction = true;
            std::size_t sequence = 1;

            for (std::size_t rxnIndex = 0;
                 rxnIndex < network.reactions.all().size(); ++rxnIndex) {
              const auto &reaction = network.reactions.all()[rxnIndex];
              if (reaction.getOriginRuleName() != directionName)
                continue;

              ScopedRateCounts localCounts;
              const auto localPos = reaction.getRateLaw().find("|local:");
              if (localPos != std::string::npos) {
                std::istringstream tokens(
                    reaction.getRateLaw().substr(localPos + 7));
                std::string token;
                while (std::getline(tokens, token, ';')) {
                  if (token.empty())
                    continue;
                  if (token.rfind("|local:", 0) == 0) {
                    token.erase(0, std::string("|local:").size());
                  }
                  const auto equalPos = token.find('=');
                  const auto scopePos = token.find("::");
                  if (equalPos == std::string::npos ||
                      (scopePos != std::string::npos && scopePos > equalPos)) {
                    throw std::runtime_error(
                        "malformed local-rate fingerprint in rule '" +
                        directionName + "'");
                  }
                  std::size_t countEnd = 0;
                  const double count =
                      std::stod(token.substr(equalPos + 1), &countEnd);
                  if (countEnd != token.size() - equalPos - 1) {
                    throw std::runtime_error(
                        "non-numeric local-rate fingerprint in rule '" +
                        directionName + "'");
                  }
                  std::string countName = token.substr(0, equalPos);
                  if (scopePos == std::string::npos) {
                    // The compiled fingerprint omits the scope for a simple
                    // one-scope function; bind it to the actual call argument.
                    const auto scopeName =
                        localScopeArgument(directionName, expression);
                    if (!scopeName.has_value()) {
                      throw std::runtime_error(
                          "missing scope in local-rate fingerprint in rule '" +
                          directionName + "'");
                    }
                    countName = *scopeName + "::" + countName;
                  }
                  localCounts[countName] = count;
                }
              }

              const std::string paramName =
                  info.paramName + std::to_string(sequence++);
              std::unordered_set<std::string> dynamicFunctions;
              if (scopedRateExpressionIsDynamic(expression, model,
                                                dynamicFunctions)) {
                std::unordered_set<std::string> activeFunctions;
                auto rateExpression = lowerScopedTimeRateExpression(
                    expression, model, localCounts, {}, activeFunctions);
                info.perReactionRateFunctions[rxnIndex] =
                    {paramName, std::move(rateExpression)};

                std::unordered_set<std::string> runtimeFunctions;
                const auto runtimeExpression = lowerScopedTimeRateExpression(
                    expression, model, localCounts, {}, runtimeFunctions,
                    true, true);
                if (runtimeExpression.kind() == ast::ExpressionKind::Number) {
                  info.perReactionRuntimeRateConstants[rxnIndex] =
                      runtimeExpression.numberValue();
                } else {
                  std::unordered_set<std::string> runtimeDynamicFunctions;
                  if (!scopedRateExpressionIsDynamic(
                          runtimeExpression, model, runtimeDynamicFunctions)) {
                    std::unordered_set<std::string> foldFunctions;
                    info.perReactionRuntimeRateConstants[rxnIndex] =
                        evaluateScopedRateExpression(
                            runtimeExpression, model, localCounts, {},
                            foldFunctions);
                  }
                }
              } else {
                std::unordered_set<std::string> activeFunctions;
                const double rateValue = evaluateScopedRateExpression(
                    expression, model, localCounts, {}, activeFunctions);
                info.perReactionRates[rxnIndex] = {paramName, rateValue};
              }
            }
            return info;
          };

      functionScan.clear();
      if (hasForwardScopedFunction ||
          containsFunctionProduct(rateExprObj, model, functionScan)) {
        derived[ruleName] = buildPerReactionRateInfo(ruleName, rateExprObj);
      }
      if (rule.isBidirectional()) {
        const auto reverseRate = ast::partialEvaluate(
            rule.getRates().size() > 1 ? rule.getRates()[1] : rateExprObj,
            model.getFunctions());
        functionScan.clear();
        if (hasReverseScopedFunction ||
            containsFunctionProduct(reverseRate, model, functionScan)) {
          derived[reverseRuleName] =
              buildPerReactionRateInfo(reverseRuleName, reverseRate);
        }
      }
      if (derived.find(ruleName) != derived.end()) {
        maybeDeriveReverseRate();
        continue;
      }
    }

    // Skip built-in BNG rate law functions (Sat, MM, Hill, Arrhenius, etc.)
    // These are written directly in the reaction rate field or handled by the
    // Arrhenius energy-pattern pass below, while still deriving any compound
    // reverse rate expression on bidirectional rules.
    if ((rateExprObj.kind() == ast::ExpressionKind::Function &&
         builtinRateLawFunctions.count(rateExprObj.name()) > 0) ||
        containsExpandedArrhenius(sourceRateExprObj, model)) {
            maybeDeriveReverseRate();
            continue;
        }

        // Handle model-defined functions (kPlus, kMinus, func, etc.)
        // Parser may store them as Function, ObservableRef, or bare Identifier (0-arg)
        if (functionRateExprObj.kind() == ast::ExpressionKind::Function ||
            functionRateExprObj.kind() == ast::ExpressionKind::ObservableRef ||
            (functionRateExprObj.kind() == ast::ExpressionKind::Identifier &&
             !model.getParameters().contains(functionRateExprObj.name()))) {
            bool isModelFunction = false;
            bool hasLocalArgs = !functionRateExprObj.args().empty();
            const auto& exprName = functionRateExprObj.name();
            const ast::Function* matchedFunc = nullptr;
            for (const auto& func : model.getFunctions()) {
                if (func.getName() == exprName) {
                    isModelFunction = true;
                    matchedFunc = &func;
                    break;
                }
            }
            const bool hasLocalScopeArgs = [&] {
                const auto typedFunction = std::find_if(
                    compiledModel.functions().begin(),
                    compiledModel.functions().end(),
                    [&](const auto& function) { return function.name == exprName; });
                return typedFunction != compiledModel.functions().end() &&
                       std::find(typedFunction->argumentKinds.begin(),
                                 typedFunction->argumentKinds.end(),
                                 compile::FunctionArgumentKind::LocalScope) !=
                           typedFunction->argumentKinds.end();
            }();
            if (isModelFunction && hasLocalArgs && (rule.hasScopePrefix() ||
                !model.getEnergyPatterns().empty() || hasLocalRateContext(ruleName) ||
                hasLocalRateContext(reverseRuleName))) {
                // Per-species numeric evaluation for:
                // 1. Scope prefix (%x::) models like localfunc
                // 2. Models with energy patterns (like isingspin_localfcn) where
                //    local functions reference per-species observables
                // 3. Molecule-tag (%x) scopes with local fingerprints (ft_local_functions)
                // Perl creates per-species derived parameters: rateLaw{N}_{M} or Rule1_local{M}
                const bool moleculeTagLocal =
                    !rule.hasScopePrefix() && model.getEnergyPatterns().empty();

                // Extract rule index (1-based)
                int ruleIndex = 0;
                for (const auto& r : model.getReactionRules()) {
                    ++ruleIndex;
                    if (r.getRuleName() == ruleName) break;
                }
                // Molecule-tag scopes use Perl's __R{N}_local convention (the
                // same name the symbolic fallback below uses for seq 1), so
                // the first context keeps its parameter name.
                std::string baseParamName = rule.hasScopePrefix()
                    ? "rateLaw" + std::to_string(ruleIndex)
                    : (moleculeTagLocal ? "__R" + std::to_string(ruleIndex) + "_local"
                                        : ruleName + "_local");

                // Get function body and formal args
                const auto& formalArgs = matchedFunc->getArgs();
                const auto& funcExpr = matchedFunc->getExpression();

                auto collectReferencedObs = [&](const ast::Expression& bodyExpr,
                                              const std::vector<std::string>& argList) {
                    std::unordered_set<std::string> locals(argList.begin(), argList.end());
                    std::vector<std::string> out;
                    std::unordered_set<std::string> seen;
                    std::function<void(const ast::Expression&)> walk = [&](const ast::Expression& node) {
                        if ((node.kind() == ast::ExpressionKind::Identifier ||
                             node.kind() == ast::ExpressionKind::Function ||
                             node.kind() == ast::ExpressionKind::ObservableRef) &&
                            observableNameSet.count(node.name()) > 0 &&
                            locals.count(node.name()) == 0 &&
                            !model.getParameters().contains(node.name()) &&
                            seen.insert(node.name()).second) {
                            out.push_back(node.name());
                        }
                        for (const auto& child : node.args()) walk(child);
                    };
                    walk(bodyExpr);
                    return out;
                };
                auto replaceScopedObsCall = [](std::string& body,
                                               const std::string& obsName,
                                               const std::string& farg,
                                               const std::string& replacement) {
                    const std::string pat = obsName + "(" + farg + ")";
                    const auto isIdent = [](unsigned char c) {
                        return std::isalnum(c) != 0 || c == '_';
                    };
                    std::string::size_type pos = 0;
                    while ((pos = body.find(pat, pos)) != std::string::npos) {
                        const bool leftOk = (pos == 0) || !isIdent(static_cast<unsigned char>(body[pos - 1]));
                        if (leftOk) {
                            body.replace(pos, pat.length(), replacement);
                            pos += replacement.length();
                        } else {
                            pos += pat.length();
                        }
                    }
                };

                // Find ALL observables referenced in function body
                std::vector<std::string> localObsNames = collectReferencedObs(funcExpr, formalArgs);

                // Compute per-reaction observable values and create rate params.
                // For scope-prefix rules, the rate law may contain "|local:obs=count;..."
                // encoding per-molecule observable counts from constrained matching.
                // Check if any reaction from this rule has |local: suffix
                bool hasLocalSuffix = false;
                for (const auto& rxn : network.reactions.all()) {
                    if (rxn.getOriginRuleName() == ruleName &&
                        rxn.getRateLaw().find("|local:") != std::string::npos) {
                        hasLocalSuffix = true;
                        break;
                    }
                }
                DerivedRateInfo info;
                info.paramName = baseParamName;
                info.isLocalFunction = true;
                info.isPerReactionArrhenius = hasLocalSuffix; // per-reaction indexing when local contexts differ

                int seqNum = 1;
                std::size_t rxnIdx = 0;
                // Track (speciesIdx, localSuffix) → paramName to merge reactions with same context
                std::map<std::pair<std::size_t, std::string>, std::pair<std::string, double>> contextToRate;
                for (const auto& rxn : network.reactions.all()) {
                    if (rxn.getOriginRuleName() != ruleName) { ++rxnIdx; continue; }
                    if (rxn.getReactants().empty()) { ++rxnIdx; continue; }
                    std::size_t speciesIdx = rxn.getReactants()[0];

                    // Extract |local: suffix from rate law if present
                    const auto& rl = rxn.getRateLaw();
                    std::string localSuffix;
                    auto localPos = rl.find("|local:");
                    if (localPos != std::string::npos) {
                        localSuffix = rl.substr(localPos + 7); // after "|local:"
                    }

                    // Check if we already computed for this (species, localContext)
                    auto contextKey = std::make_pair(speciesIdx, localSuffix);
                    auto ctxIt = contextToRate.find(contextKey);
                    if (ctxIt != contextToRate.end()) {
                        // Reuse existing rate param for this context
                        if (hasLocalSuffix) {
                            info.perReactionRates[rxnIdx] = ctxIt->second;
                        }
                        ++rxnIdx;
                        continue;
                    }

                    // For non-local-suffix rules (energy patterns), skip species already done
                    if (!hasLocalSuffix) {
                        if (info.perSpeciesRates.find(speciesIdx) != info.perSpeciesRates.end()) {
                            ++rxnIdx;
                            continue;
                        }
                    }

                    // Build expression with observable values substituted
                    std::string funcBody = funcExpr.toBnglString();
                    if (!localSuffix.empty()) {
                        // Parse observable counts from the |local: suffix
                        // Format: "obsName1=count1;obsName2=count2;..."
                        std::istringstream ss(localSuffix);
                        std::string token;
                        while (std::getline(ss, token, ';')) {
                            if (token.empty()) continue;
                            auto eqPos = token.find('=');
                            if (eqPos == std::string::npos) continue;
                            std::string obsName = token.substr(0, eqPos);
                            std::string countStr = token.substr(eqPos + 1);
                            // Substitute this observable in the function body
                            for (const auto& farg : formalArgs) {
                                replaceScopedObsCall(funcBody, obsName, farg, countStr);
                            }
                        }
                    } else {
                        // No local suffix — use species-level observable counts
                        // respecting Species vs Molecules semantics and quantifiers.
                        for (const auto& localObsName : localObsNames) {
                            const std::size_t obsCount =
                                evaluateObservableCountOnSpecies(localObsName, speciesIdx);
                            for (const auto& farg : formalArgs) {
                                replaceScopedObsCall(funcBody, localObsName, farg, std::to_string(obsCount));
                            }
                        }
                    }

                    // Evaluate the expression
                    double rateValue = 0.0;
                    try {
                        rateValue = evaluateExpressionString(funcBody,
                            [&](const std::string& name) -> double {
                                if (model.getParameters().contains(name))
                                    return model.getParameters().evaluate(name, 0.0);
                                return 0.0;
                            });
                    } catch (...) {}

                    std::string paramName = baseParamName + std::to_string(seqNum);
                    if (hasLocalSuffix) {
                        info.perReactionRates[rxnIdx] = {paramName, rateValue};
                    }
                    info.perSpeciesRates[speciesIdx] = {paramName, rateValue};
                    contextToRate[contextKey] = {paramName, rateValue};
                    ++seqNum;
                    ++rxnIdx;
                }

                // Use the first rate as the default expression
                info.expression = "0";
                info.exprTree = ast::Expression::number(0);

                // Also process reverse rule if bidirectional with local function rates
                if (rule.getRates().size() > 1) {
                const std::string revRuleName = "_reverse__" + ruleName;
                if (derived.find(revRuleName) == derived.end()) {
                    const auto reverseRateExprObj = ast::partialEvaluate(
                        rule.getRates()[1], model.getFunctions());
                    const ast::Function* reverseMatchedFunc = nullptr;
                    if (reverseRateExprObj.kind() == ast::ExpressionKind::Function ||
                        reverseRateExprObj.kind() == ast::ExpressionKind::ObservableRef) {
                        for (const auto& func : model.getFunctions()) {
                            if (func.getName() == reverseRateExprObj.name()) {
                                reverseMatchedFunc = &func;
                                break;
                            }
                        }
                    }
                    if (reverseMatchedFunc != nullptr) {
                        const auto& revFormalArgs = reverseMatchedFunc->getArgs();
                        const auto& revFuncExpr = reverseMatchedFunc->getExpression();
                        std::vector<std::string> revObsNames = collectReferencedObs(revFuncExpr, revFormalArgs);
                        DerivedRateInfo revInfo;
                        // Molecule-tag scopes use Perl's __reverse__R{N}_local
                        // convention; other paths keep their existing names.
                        std::string revBaseParam = moleculeTagLocal
                            ? "__reverse__R" + std::to_string(ruleIndex) + "_local"
                            : revRuleName.substr(std::string("_reverse__").size()) + "r_local";
                        revInfo.paramName = revBaseParam;
                        revInfo.isLocalFunction = true;
                        bool revHasLocalSuffix = false;
                        for (const auto& rxn : network.reactions.all()) {
                            if (rxn.getOriginRuleName() == revRuleName &&
                                rxn.getRateLaw().find("|local:") != std::string::npos) {
                                revHasLocalSuffix = true;
                                break;
                            }
                        }
                        revInfo.isPerReactionArrhenius = revHasLocalSuffix;
                        int revSeqNum = 1;
                        std::size_t revRxnIdx = 0;
                        std::map<std::pair<std::size_t, std::string>, std::pair<std::string, double>> revContextToRate;
                        for (const auto& rxn : network.reactions.all()) {
                            if (rxn.getOriginRuleName() != revRuleName) { ++revRxnIdx; continue; }
                            if (rxn.getReactants().empty()) { ++revRxnIdx; continue; }
                            std::size_t speciesIdx = rxn.getReactants()[0];

                            const auto& rl = rxn.getRateLaw();
                            std::string localSuffix;
                            auto localPos = rl.find("|local:");
                            if (localPos != std::string::npos) {
                                localSuffix = rl.substr(localPos + 7);
                            }

                            auto contextKey = std::make_pair(speciesIdx, localSuffix);
                            auto ctxIt = revContextToRate.find(contextKey);
                            if (ctxIt != revContextToRate.end()) {
                                if (revHasLocalSuffix) {
                                    revInfo.perReactionRates[revRxnIdx] = ctxIt->second;
                                }
                                ++revRxnIdx;
                                continue;
                            }

                            if (!revHasLocalSuffix) {
                                if (revInfo.perSpeciesRates.find(speciesIdx) != revInfo.perSpeciesRates.end()) {
                                    ++revRxnIdx;
                                    continue;
                                }
                            }

                            std::string funcBody = revFuncExpr.toBnglString();
                            if (!localSuffix.empty()) {
                                std::istringstream ss(localSuffix);
                                std::string token;
                                while (std::getline(ss, token, ';')) {
                                    if (token.empty()) continue;
                                    auto eqPos = token.find('=');
                                    if (eqPos == std::string::npos) continue;
                                    std::string obsName = token.substr(0, eqPos);
                                    std::string countStr = token.substr(eqPos + 1);
                                    for (const auto& farg : revFormalArgs) {
                                        replaceScopedObsCall(funcBody, obsName, farg, countStr);
                                    }
                                }
                            } else {
                                for (const auto& obsName : revObsNames) {
                                    const std::size_t obsCount =
                                        evaluateObservableCountOnSpecies(obsName, speciesIdx);
                                    for (const auto& farg : revFormalArgs) {
                                        replaceScopedObsCall(funcBody, obsName, farg, std::to_string(obsCount));
                                    }
                                }
                            }
                            double rateValue = 0.0;
                            try {
                                rateValue = evaluateExpressionString(funcBody,
                                    [&](const std::string& name) -> double {
                                        if (model.getParameters().contains(name))
                                            return model.getParameters().evaluate(name, 0.0);
                                        return 0.0;
                                    });
                            } catch (...) {}
                            std::string paramName = revBaseParam + std::to_string(revSeqNum);
                            if (revHasLocalSuffix) {
                                revInfo.perReactionRates[revRxnIdx] = {paramName, rateValue};
                            }
                            revInfo.perSpeciesRates[speciesIdx] = {paramName, rateValue};
                            revContextToRate[contextKey] = {paramName, rateValue};
                            ++revSeqNum;
                            ++revRxnIdx;
                        }
                        revInfo.expression = "0";
                        revInfo.exprTree = ast::Expression::number(0);
                        derived.emplace(revRuleName, std::move(revInfo));
                    }
                }
                }

                derived.emplace(ruleName, std::move(info));
                continue;
            }
            // Local-scope function with %x molecule tags but no scope
            // prefix/energy patterns: write the symbolic local expression
            // (Perl convention __R{N}_local{M}). Numeric argument functions
            // remain function calls so their actual arguments are preserved.
            if (isModelFunction && hasLocalArgs && hasLocalScopeArgs) {
                int ruleIndex = 0;
                for (const auto& r : model.getReactionRules()) {
                    ++ruleIndex;
                    if (r.getRuleName() == ruleName) break;
                }
                std::string localParamName = "__R" + std::to_string(ruleIndex) + "_local1";
                std::string funcBody;
                if (matchedFunc != nullptr) {
                    funcBody = matchedFunc->getExpression().toBnglString();
                    const auto& fArgs = matchedFunc->getArgs();
                    for (const auto& obs : model.getObservables()) {
                        for (const auto& farg : fArgs) {
                            std::string pat = obs.getName() + "(" + farg + ")";
                            std::string::size_type pos = 0;
                            while ((pos = funcBody.find(pat, pos)) != std::string::npos) {
                                funcBody.replace(pos, pat.length(), "0");
                            }
                        }
                    }
                } else {
                    funcBody = "0";
                }
                derived.emplace(ruleName, DerivedRateInfo {
                    localParamName, funcBody, ast::Expression::number(0), false, false
                });
                maybeDeriveReverseRate();
                continue;
            }
            if (isModelFunction && functionRateExprObj.args().empty()) {
                // Only bare no-arg model functions can be referenced directly
                // in begin reactions; argument-bearing calls fall through to
                // derived _rateLaw synthesis. A forward function rate can still
                // be reversible; derive any compound reverse rate here.
                maybeDeriveReverseRate();
                continue;
            }
        }

        // Skip forward derivation if rate expression is a simple identifier
        // (parameter or function name), while still deriving complex reverse rates.
        const auto expandedRateExprObj = ast::partialEvaluate(
            expandParameterizedFunctions(rateExprObj, 0), model.getFunctions());
        const std::string expandedRateExpr = expandedRateExprObj.toBnglString();
        if (isSimpleExpression(expandedRateExpr) ||
            containsImplicitSaturatingMacroForArity(
                expandedRateExprObj, rule.getReactantPatterns().size())) {
            maybeDeriveReverseRate();
            continue;
        }

        // Complex expression - create rateLaw entry
        // Perl convention: _rateLaw (underscore) for functions referencing observables,
        // rateLaw (no underscore) for pure constant expressions.
        bool asFunction = isDynamicRateExpression(expandedRateExpr, expandedRateExprObj);
        std::string paramName = (asFunction ? "_rateLaw" : "rateLaw") + std::to_string(rateLawCounter++);

        derived.emplace(
            ruleName,
            DerivedRateInfo {
                paramName,
                expandedRateExpr,
                expandedRateExprObj,  // Store actual expression for evaluation
                false,  // reverseDirection
                asFunction
            });

        // Handle bidirectional rules (reverse rate)
        maybeDeriveReverseRate();
    }

    // Handle Arrhenius expressions with per-reaction energy-dependent rates.
    // Each reaction gets a unique rate parameter (or dynamic function when
    // depending on time/observables/functions) based on its energy delta.
    {
        std::unordered_set<std::string> modelObservableNames;
        for (const auto& obs : model.getObservables()) {
            modelObservableNames.insert(obs.getName());
        }
        std::function<bool(const ast::Expression&)> hasObservableAstRef;
        hasObservableAstRef = [&](const ast::Expression& expr) -> bool {
            if ((expr.kind() == ast::ExpressionKind::Identifier ||
                 expr.kind() == ast::ExpressionKind::Function ||
                 expr.kind() == ast::ExpressionKind::ObservableRef) &&
                modelObservableNames.count(expr.name()) > 0 &&
                !model.getParameters().contains(expr.name())) {
                return true;
            }
            for (const auto& child : expr.args()) {
                if (hasObservableAstRef(child)) return true;
            }
            return false;
        };
        auto hasRuntimeDeps = [&](const ast::Expression& expr) -> bool {
            return referencesSimulationTime(expr) ||
                   hasObservableAstRef(expr) ||
                   referencesModelFunction(expr);
        };

        // Enforce the general-energy gate when driven_by() is attached to an
        // Arrhenius rule (even if it generated zero reactions). Per the
        // issue-154 contract, driven_by() on non-Arrhenius rules records
        // reservoir work without altering mass-action kinetics.
        for (const auto& rule : model.getReactionRules()) {
            if (!rule.hasDrivingWork()) continue;
            const bool ruleHasArrhenius = std::any_of(
                rule.getRates().begin(), rule.getRates().end(),
                [&](const ast::Expression& rate) {
                    return containsExpandedArrhenius(rate, model) ||
                           parseArrhenius(rate.toBnglString()).has_value();
                });
            if (ruleHasArrhenius && !compile::energy::generalEnergyEnabled()) {
                throw std::runtime_error(
                    std::string("rule '") + rule.getRuleName() +
                    "' uses driven_by() but " +
                    compile::energy::generalEnergyGateName() + " is not set");
            }
        }

        // Group rules that use Arrhenius rate laws
        std::unordered_set<std::string> arrheniusRules;
        for (const auto& reaction : network.reactions.all()) {
            if (reaction.getOriginRuleName().empty()) continue;
            if (derived.find(reaction.getOriginRuleName()) != derived.end()) continue;
            bool hasArrhenius =
                (reaction.getRateExpression().has_value() &&
                 containsExpandedArrhenius(*reaction.getRateExpression(), model)) ||
                parseArrhenius(reaction.getRateLaw()).has_value();
            if (!hasArrhenius && !reaction.getRateExpression().has_value()) {
                for (const auto& fn : model.getFunctions()) {
                    if (fn.getArgs().empty() && fn.getName() == reaction.getRateLaw()) {
                        hasArrhenius = containsExpandedArrhenius(fn.getExpression(), model);
                        break;
                    }
                }
            }
            if (!hasArrhenius) {
                std::string loLaw = reaction.getRateLaw();
                std::transform(loLaw.begin(), loLaw.end(), loLaw.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if (loLaw.find("arrhenius") != std::string::npos) {
                    try {
                        hasArrhenius = containsExpandedArrhenius(
                            bng::parser::parseExpression(reaction.getRateLaw()), model);
                    } catch (...) {}
                }
            }
            if (hasArrhenius) {
                arrheniusRules.insert(reaction.getOriginRuleName());
            }
        }

        auto paramResolver = [&](const std::string& name) -> double {
            return model.getParameters().evaluate(name);
        };

        // Barrier table for this model, keyed by reaction center. Built once
        // because every Arrhenius rule consults it.
        compile::energy::BarrierTable barrierTable;
        if (!model.getBarrierPatterns().empty()) {
            if (!compile::energy::generalEnergyEnabled()) {
                throw std::runtime_error(
                    std::string("model uses barrier patterns but ") +
                    compile::energy::generalEnergyGateName() + " is not set");
            }
            std::vector<std::string> barrierDiagnostics;
            const bool built = compile::energy::buildBarrierTable(
                model,
                [&](const ast::BarrierPattern& barrier, double& value,
                    std::string& diagnostic) {
                    const auto expandedBarrier = ast::partialEvaluate(
                        barrier.expression(), model.getFunctions());
                    if (hasRuntimeDeps(expandedBarrier)) {
                        value = 0.0;
                        return true;
                    }
                    try {
                        value = expandedBarrier.evaluate(paramResolver, 0.0);
                    } catch (...) {
                        diagnostic = "transition-state energy is not statically evaluable";
                        return false;
                    }
                    return true;
                },
                barrierTable, barrierDiagnostics);
            if (!built) {
                std::string joined;
                for (const auto& diagnostic : barrierDiagnostics) {
                    joined += (joined.empty() ? "" : "; ") + diagnostic;
                }
                throw std::runtime_error("cannot lower barrier patterns: " + joined);
            }
        }

        for (const auto& ruleName : arrheniusRules) {
            const bool reverseDirection = ruleName.rfind("_reverse__", 0) == 0;
            const std::string ruleBase = reverseDirection
                ? ruleName.substr(std::string("_reverse__").size())
                : ruleName;
            // Perl naming: Rule1Rate_N for forward, Rule1rRate_N for reverse
            // Our rule names are like R1 or _reverse__R1
            const std::string paramPrefix = reverseDirection
                ? ruleBase + "rRate_"
                : ruleBase + "Rate_";

            // Compute per-reaction rates, caching by energy delta fingerprint
            std::unordered_map<std::string, std::pair<std::string, double>> fingerprintToParam;
            std::unordered_map<std::string, std::pair<std::string, ast::Expression>> fingerprintToStaticExpr;
            std::unordered_map<std::string, std::pair<std::string, ast::Expression>> fingerprintToDynamicParam;
            std::size_t nextParamIndex = 1;

            // Locate the originating AST rule so its driven_by() annotation
            // and reaction center are available. A reverse-direction origin
            // name refers to the same AST rule.
            const ast::ReactionRule* originRule = nullptr;
            for (const auto& candidate : model.getReactionRules()) {
                if (candidate.getRuleName() == ruleBase) {
                    originRule = &candidate;
                    break;
                }
            }

            double drivingWork = 0.0;
            bool drivingWorkDynamic = false;
            std::optional<ast::Expression> dynamicWorkExpr;
            std::optional<ast::Expression> staticWorkExpr;
            if (originRule != nullptr && originRule->hasDrivingWork()) {
                if (!compile::energy::generalEnergyEnabled()) {
                    throw std::runtime_error(
                        std::string("rule '") + ruleBase +
                        "' uses driven_by() but " +
                        compile::energy::generalEnergyGateName() + " is not set");
                }
                const auto workExpr = ast::partialEvaluate(
                    originRule->drivingWorkExpression(), model.getFunctions());
                if (hasRuntimeDeps(workExpr)) {
                    drivingWorkDynamic = true;
                    dynamicWorkExpr = reverseDirection
                        ? ast::Expression::unary("-", workExpr)
                        : workExpr;
                } else {
                    try {
                        drivingWork = evaluateExpressionWithBuiltins(workExpr, paramResolver);
                    } catch (...) {
                        throw std::runtime_error(
                            std::string("rule '") + ruleBase +
                            "' has a driven_by() work expression that is not statically evaluable");
                    }
                    if (!std::isfinite(drivingWork)) {
                        throw std::runtime_error(
                            std::string("rule '") + ruleBase +
                            "' has a non-finite driven_by() work expression");
                    }
                    staticWorkExpr = reverseDirection
                        ? ast::Expression::unary("-", workExpr)
                        : workExpr;
                }
            }

            // A barrier is direction-independent: the same transition state is
            // crossed either way, so no sign flip applies to it.
            double barrier = 0.0;
            bool barrierDynamic = false;
            std::optional<ast::Expression> dynamicBarrierExpr;
            std::optional<ast::Expression> staticBarrierExpr;
            if (!model.getBarrierPatterns().empty() && originRule != nullptr) {
                compile::energy::ReactionCenterKey center;
                std::string centerDiagnostic;
                if (compile::energy::compileBarrierCenter(
                        *originRule, center, centerDiagnostic)) {
                    for (const auto& bp : model.getBarrierPatterns()) {
                        if (!bp.hasExpression()) continue;
                        compile::energy::ReactionCenterKey bpKey;
                        std::string bpDiag;
                        if (compile::energy::compileBarrierCenter(
                                bp.transition(), bpKey, bpDiag) &&
                            bpKey == center) {
                            const auto expandedBp = ast::partialEvaluate(
                                bp.expression(), model.getFunctions());
                            if (hasRuntimeDeps(expandedBp)) {
                                barrierDynamic = true;
                                dynamicBarrierExpr = dynamicBarrierExpr.has_value()
                                    ? ast::Expression::binary("+", *dynamicBarrierExpr, expandedBp)
                                    : expandedBp;
                            } else {
                                staticBarrierExpr = staticBarrierExpr.has_value()
                                    ? ast::Expression::binary("+", *staticBarrierExpr, expandedBp)
                                    : expandedBp;
                            }
                        }
                    }
                    if (!barrierDynamic && !barrierTable.empty()) {
                        barrier = barrierTable.lookup(center);
                    } else if (barrierDynamic) {
                        for (const auto& bp : model.getBarrierPatterns()) {
                            if (!bp.hasExpression()) continue;
                            compile::energy::ReactionCenterKey bpKey;
                            std::string bpDiag;
                            if (compile::energy::compileBarrierCenter(
                                    bp.transition(), bpKey, bpDiag) &&
                                bpKey == center) {
                                const auto expandedBp = ast::partialEvaluate(
                                    bp.expression(), model.getFunctions());
                                if (!hasRuntimeDeps(expandedBp)) {
                                    const double val = evaluateExpressionWithBuiltins(expandedBp, paramResolver);
                                    barrier += val;
                                }
                            }
                        }
                    }
                }
            }

            DerivedRateInfo info;
            info.paramName = "__" + ruleName + "_local1"; // fallback name (unused with per-reaction)
            info.expression = {};
            info.exprTree = ast::Expression::number(0.0);
            info.reverseDirection = reverseDirection;
            info.isPerReactionArrhenius = true;

            for (std::size_t rxnIdx = 0; rxnIdx < network.reactions.all().size(); ++rxnIdx) {
                const auto& reaction = network.reactions.all()[rxnIdx];
                if (reaction.getOriginRuleName() != ruleName) continue;

                std::optional<ArrheniusInfo> arrhenius;
                if (reaction.getRateExpression().has_value()) {
                    arrhenius = extractExpandedArrhenius(*reaction.getRateExpression(), model);
                }
                if (!arrhenius.has_value()) {
                    arrhenius = parseArrhenius(reaction.getRateLaw());
                }
                if (!arrhenius.has_value() && !reaction.getRateExpression().has_value()) {
                    for (const auto& fn : model.getFunctions()) {
                        if (fn.getArgs().empty() && fn.getName() == reaction.getRateLaw()) {
                            arrhenius = extractExpandedArrhenius(fn.getExpression(), model);
                            break;
                        }
                    }
                }
                std::optional<ast::Expression> compoundArrheniusExpr;
                if (!arrhenius.has_value()) {
                    auto tryCompound = [&](const ast::Expression& candidate) {
                        const auto expanded = expandForArrhenius(candidate, model);
                        if (containsArrheniusCall(expanded)) {
                            compoundArrheniusExpr = expanded;
                        }
                    };
                    if (reaction.getRateExpression().has_value()) {
                        tryCompound(*reaction.getRateExpression());
                    }
                    if (!compoundArrheniusExpr.has_value()) {
                        for (const auto& fn : model.getFunctions()) {
                            if (fn.getArgs().empty() && fn.getName() == reaction.getRateLaw()) {
                                tryCompound(fn.getExpression());
                                break;
                            }
                        }
                    }
                    if (!compoundArrheniusExpr.has_value()) {
                        try {
                            tryCompound(bng::parser::parseExpression(reaction.getRateLaw()));
                        } catch (...) {}
                    }
                    if (!compoundArrheniusExpr.has_value() && originRule != nullptr &&
                        !originRule->getRates().empty()) {
                        const bool hasExplicitReverseRate =
                            reverseDirection && originRule->getRates().size() > 1;
                        const ast::Expression& origRate = hasExplicitReverseRate
                            ? originRule->getRates()[1]
                            : originRule->getRates()[0];
                        tryCompound(origRate);
                    }
                    if (!compoundArrheniusExpr.has_value()) continue;
                }

                // Compute energy delta fingerprint for this specific reaction
                std::string deltaFingerprint;
                double deltaG = 0.0;
                std::optional<ast::Expression> dynamicDeltaGExpr;
                std::optional<ast::Expression> staticDeltaGExpr;
                for (const auto& energyPattern : model.getEnergyPatterns()) {
                    long long delta = 0;
                    for (const auto reactantIndex : reaction.getReactants()) {
                        delta -= static_cast<long long>(countEnergyPatternMatches(energyPattern, network.species.get(reactantIndex)));
                    }
                    for (const auto productIndex : reaction.getProducts()) {
                        delta += static_cast<long long>(countEnergyPatternMatches(energyPattern, network.species.get(productIndex)));
                    }
                    deltaFingerprint += std::to_string(delta) + ",";
                    if (delta != 0) {
                        const auto epExpr = ast::partialEvaluate(
                            energyPattern.getExpression(), model.getFunctions());
                        ast::Expression deltaTerm = (delta == 1)
                            ? epExpr
                            : (delta == -1
                                ? ast::Expression::unary("-", epExpr)
                                : ast::Expression::binary(
                                      "*", ast::Expression::number(static_cast<double>(delta)), epExpr));
                        if (hasRuntimeDeps(epExpr)) {
                            dynamicDeltaGExpr = dynamicDeltaGExpr.has_value()
                                ? ast::Expression::binary("+", *dynamicDeltaGExpr, std::move(deltaTerm))
                                : std::move(deltaTerm);
                        } else {
                            double gf = 0.0;
                            try {
                                gf = evaluateExpressionWithBuiltins(epExpr, paramResolver);
                            } catch (const std::exception& e) {
                                throw std::runtime_error(
                                    "Cannot statically evaluate energy pattern expression '" +
                                    energyPattern.getExpression().toString() + "': " + e.what());
                            }
                            if (!std::isfinite(gf)) {
                                throw std::runtime_error(
                                    "Energy pattern expression '" +
                                    energyPattern.getExpression().toString() + "' evaluated to non-finite value");
                            }
                            deltaG += delta * gf;
                            staticDeltaGExpr = staticDeltaGExpr.has_value()
                                ? ast::Expression::binary("+", *staticDeltaGExpr, std::move(deltaTerm))
                                : std::move(deltaTerm);
                        }
                    }
                }

                if (!arrhenius.has_value()) {
                    bool rateAlreadyDirectionSpecific = false;
                    if (originRule != nullptr && reverseDirection &&
                        originRule->getRates().size() > 1) {
                        const bool identicalDuplicate =
                            originRule->getRates()[0].toBnglString() ==
                            originRule->getRates()[1].toBnglString();
                        if (!identicalDuplicate) {
                            rateAlreadyDirectionSpecific = true;
                        }
                    }
                    std::optional<ast::Expression> effectiveDgExpr = staticDeltaGExpr;
                    if (dynamicDeltaGExpr.has_value()) {
                        effectiveDgExpr = effectiveDgExpr.has_value()
                            ? ast::Expression::binary("+", *effectiveDgExpr, *dynamicDeltaGExpr)
                            : *dynamicDeltaGExpr;
                    }
                    if (drivingWorkDynamic && dynamicWorkExpr.has_value()) {
                        effectiveDgExpr = effectiveDgExpr.has_value()
                            ? ast::Expression::binary("-", *effectiveDgExpr, *dynamicWorkExpr)
                            : ast::Expression::unary("-", *dynamicWorkExpr);
                    } else if (staticWorkExpr.has_value()) {
                        effectiveDgExpr = effectiveDgExpr.has_value()
                            ? ast::Expression::binary("-", *effectiveDgExpr, *staticWorkExpr)
                            : ast::Expression::unary("-", *staticWorkExpr);
                    } else if (drivingWork != 0.0) {
                        const double directedW = reverseDirection ? -drivingWork : drivingWork;
                        effectiveDgExpr = effectiveDgExpr.has_value()
                            ? ast::Expression::binary(
                                  "-", *effectiveDgExpr, ast::Expression::number(directedW))
                            : ast::Expression::number(-directedW);
                    }
                    std::optional<ast::Expression> combinedBarrierExpr;
                    if (barrierDynamic && dynamicBarrierExpr.has_value()) {
                        combinedBarrierExpr = (barrier == 0.0)
                            ? *dynamicBarrierExpr
                            : ast::Expression::binary(
                                  "+", ast::Expression::number(barrier), *dynamicBarrierExpr);
                    } else if (staticBarrierExpr.has_value()) {
                        combinedBarrierExpr = *staticBarrierExpr;
                    } else if (barrier != 0.0) {
                        combinedBarrierExpr = ast::Expression::number(barrier);
                    }

                    const auto loweredExpr = rewriteArrheniusCalls(
                        *compoundArrheniusExpr,
                        [&](const ast::Expression& phiArg,
                            const ast::Expression& eaArg) -> ast::Expression {
                            const ast::Expression phiDir =
                                (reverseDirection && !rateAlreadyDirectionSpecific)
                                    ? ast::Expression::binary(
                                          "-", ast::Expression::number(1.0), phiArg)
                                    : phiArg;
                            ast::Expression exponent = eaArg;
                            if (combinedBarrierExpr.has_value()) {
                                exponent = ast::Expression::binary(
                                    "+", std::move(exponent), *combinedBarrierExpr);
                            }
                            if (effectiveDgExpr.has_value()) {
                                exponent = ast::Expression::binary(
                                    "+", std::move(exponent),
                                    ast::Expression::binary("*", phiDir, *effectiveDgExpr));
                            }
                            return ast::Expression::function(
                                "exp", {ast::Expression::unary("-", std::move(exponent))});
                        });

                    const bool compoundDynamic =
                        barrierDynamic || drivingWorkDynamic ||
                        dynamicDeltaGExpr.has_value() || hasRuntimeDeps(loweredExpr);
                    if (compoundDynamic) {
                        const std::string dynKey =
                            deltaFingerprint + "|" + loweredExpr.toBnglString();
                        auto dynIt = fingerprintToDynamicParam.find(dynKey);
                        if (dynIt != fingerprintToDynamicParam.end()) {
                            info.perReactionRateFunctions.emplace(rxnIdx, dynIt->second);
                        } else {
                            const std::string paramName =
                                paramPrefix + std::to_string(nextParamIndex++);
                            auto fnPair = std::make_pair(paramName, loweredExpr);
                            fingerprintToDynamicParam.emplace(dynKey, fnPair);
                            info.perReactionRateFunctions.emplace(rxnIdx, std::move(fnPair));
                        }
                        continue;
                    }

                    const std::string staticKey =
                        deltaFingerprint + "|" + loweredExpr.toBnglString();
                    auto fpIt = fingerprintToParam.find(staticKey);
                    if (fpIt != fingerprintToParam.end()) {
                        info.perReactionRates[rxnIdx] = fpIt->second;
                        auto exprIt = fingerprintToStaticExpr.find(staticKey);
                        if (exprIt != fingerprintToStaticExpr.end()) {
                            info.perReactionRateExpressions.emplace(rxnIdx, exprIt->second);
                        }
                    } else {
                        double rate = 0.0;
                        try {
                            rate = evaluateExpressionWithBuiltins(loweredExpr, paramResolver);
                        } catch (const std::exception& e) {
                            throw std::runtime_error(
                                "Cannot statically evaluate Arrhenius rate law '" +
                                reaction.getRateLaw() + "': " + e.what());
                        }
                        if (!std::isfinite(rate)) {
                            throw std::runtime_error(
                                "Arrhenius rate law '" + reaction.getRateLaw() +
                                "' evaluated to non-finite value");
                        }
                        const std::string paramName =
                            paramPrefix + std::to_string(nextParamIndex++);
                        auto paramPair = std::make_pair(paramName, rate);
                        auto exprPair = std::make_pair(paramName, loweredExpr);
                        fingerprintToParam[staticKey] = paramPair;
                        fingerprintToStaticExpr.emplace(staticKey, exprPair);
                        info.perReactionRates[rxnIdx] = paramPair;
                        info.perReactionRateExpressions.emplace(rxnIdx, std::move(exprPair));
                    }
                    continue;
                }

                // Extract phi, ea, and optional multiplicative prefactor
                std::optional<ast::Expression> prefactorExpr = arrhenius->prefactorExpr;
                ast::Expression rawPhiExpr = arrhenius->phiExpr.has_value()
                    ? *arrhenius->phiExpr
                    : bng::parser::parseExpression(arrhenius->phiArg);
                ast::Expression rawEaExpr = arrhenius->eaExpr.has_value()
                    ? *arrhenius->eaExpr
                    : bng::parser::parseExpression(arrhenius->eaArg);

                bool rateAlreadyDirectionSpecific = false;
                if (originRule != nullptr && !originRule->getRates().empty()) {
                    const bool hasExplicitReverseRate =
                        reverseDirection && originRule->getRates().size() > 1;
                    const ast::Expression& origRate = hasExplicitReverseRate
                        ? originRule->getRates()[1]
                        : originRule->getRates()[0];
                    if (const auto origArr = extractExpandedArrhenius(origRate, model); origArr.has_value()) {
                        if (origArr->phiExpr.has_value()) rawPhiExpr = *origArr->phiExpr;
                        if (origArr->eaExpr.has_value()) rawEaExpr = *origArr->eaExpr;
                        if (!prefactorExpr.has_value() && origArr->prefactorExpr.has_value()) {
                            prefactorExpr = origArr->prefactorExpr;
                        }
                        if (hasExplicitReverseRate) {
                            const bool identicalDuplicate =
                                originRule->getRates()[0].toBnglString() ==
                                originRule->getRates()[1].toBnglString();
                            if (!identicalDuplicate) {
                                rateAlreadyDirectionSpecific = true;
                            }
                        }
                    }
                }

                const ast::Expression phiBaseExpr =
                    ast::partialEvaluate(rawPhiExpr, model.getFunctions());
                const ast::Expression phiDirExpr =
                    (reverseDirection && !rateAlreadyDirectionSpecific)
                        ? ast::Expression::binary("-", ast::Expression::number(1.0), phiBaseExpr)
                        : phiBaseExpr;
                const ast::Expression eaExpr =
                    ast::partialEvaluate(rawEaExpr, model.getFunctions());
                std::optional<ast::Expression> evalPrefactorExpr;
                if (prefactorExpr.has_value()) {
                    evalPrefactorExpr = ast::partialEvaluate(*prefactorExpr, model.getFunctions());
                }

                const bool phiDynamic = hasRuntimeDeps(phiDirExpr);
                const bool eaDynamic = hasRuntimeDeps(eaExpr);
                const bool prefactorDynamic =
                    evalPrefactorExpr.has_value() && hasRuntimeDeps(*evalPrefactorExpr);
                const bool anyDynamic =
                    barrierDynamic || drivingWorkDynamic ||
                    dynamicDeltaGExpr.has_value() ||
                    phiDynamic || eaDynamic || prefactorDynamic;

                if (anyDynamic) {
                    auto resolveStaticOrKeep = [&](const ast::Expression& expr, bool isDyn,
                                                   const char* label) -> ast::Expression {
                        if (isDyn) return expr;
                        double v = 0.0;
                        try {
                            v = evaluateExpressionWithBuiltins(expr, paramResolver);
                        } catch (const std::exception& e) {
                            throw std::runtime_error(
                                std::string("Cannot statically evaluate ") + label + " '" +
                                reaction.getRateLaw() + "': " + e.what());
                        }
                        if (!std::isfinite(v)) {
                            throw std::runtime_error(
                                std::string(label) + " in '" + reaction.getRateLaw() +
                                "' evaluated to non-finite value");
                        }
                        return expr;
                    };

                    const ast::Expression phiNode = resolveStaticOrKeep(
                        phiDirExpr, phiDynamic, "Arrhenius phi");
                    const ast::Expression eaNode = resolveStaticOrKeep(
                        eaExpr, eaDynamic, "Arrhenius Ea");

                    std::optional<ast::Expression> effectiveDg;
                    if (dynamicDeltaGExpr.has_value()) {
                        effectiveDg = (deltaG == 0.0)
                            ? *dynamicDeltaGExpr
                            : ast::Expression::binary(
                                  "+", ast::Expression::number(deltaG), *dynamicDeltaGExpr);
                    } else if (deltaG != 0.0) {
                        effectiveDg = ast::Expression::number(deltaG);
                    }
                    if (drivingWorkDynamic && dynamicWorkExpr.has_value()) {
                        effectiveDg = effectiveDg.has_value()
                            ? ast::Expression::binary("-", *effectiveDg, *dynamicWorkExpr)
                            : ast::Expression::unary("-", *dynamicWorkExpr);
                    } else if (drivingWork != 0.0) {
                        const double directedW = reverseDirection ? -drivingWork : drivingWork;
                        effectiveDg = effectiveDg.has_value()
                            ? ast::Expression::binary(
                                  "-", *effectiveDg, ast::Expression::number(directedW))
                            : ast::Expression::number(-directedW);
                    }

                    ast::Expression exponent = eaNode;
                    if (barrierDynamic && dynamicBarrierExpr.has_value()) {
                        ast::Expression bNode = (barrier == 0.0)
                            ? *dynamicBarrierExpr
                            : ast::Expression::binary(
                                  "+", ast::Expression::number(barrier), *dynamicBarrierExpr);
                        exponent = ast::Expression::binary("+", std::move(exponent), std::move(bNode));
                    } else if (barrier != 0.0) {
                        exponent = ast::Expression::binary(
                            "+", std::move(exponent), ast::Expression::number(barrier));
                    }
                    if (effectiveDg.has_value()) {
                        exponent = ast::Expression::binary(
                            "+", std::move(exponent),
                            ast::Expression::binary("*", phiNode, *effectiveDg));
                    }
                    ast::Expression rateExpr = ast::Expression::function(
                        "exp", {ast::Expression::unary("-", std::move(exponent))});
                    if (evalPrefactorExpr.has_value()) {
                        const ast::Expression prefNode = resolveStaticOrKeep(
                            *evalPrefactorExpr, prefactorDynamic, "Arrhenius prefactor");
                        rateExpr = ast::Expression::binary("*", prefNode, std::move(rateExpr));
                    }

                    const std::string dynKey = deltaFingerprint + "|" + rateExpr.toBnglString();
                    auto dynIt = fingerprintToDynamicParam.find(dynKey);
                    if (dynIt != fingerprintToDynamicParam.end()) {
                        info.perReactionRateFunctions.emplace(rxnIdx, dynIt->second);
                    } else {
                        const std::string paramName = paramPrefix + std::to_string(nextParamIndex++);
                        auto fnPair = std::make_pair(paramName, std::move(rateExpr));
                        fingerprintToDynamicParam.emplace(dynKey, fnPair);
                        info.perReactionRateFunctions.emplace(rxnIdx, std::move(fnPair));
                    }
                    continue;
                }

                const std::string staticKey = evalPrefactorExpr.has_value()
                    ? (deltaFingerprint + "|" + evalPrefactorExpr->toBnglString())
                    : deltaFingerprint;
                auto fpIt = fingerprintToParam.find(staticKey);
                if (fpIt != fingerprintToParam.end()) {
                    info.perReactionRates[rxnIdx] = fpIt->second;
                    auto exprIt = fingerprintToStaticExpr.find(staticKey);
                    if (exprIt != fingerprintToStaticExpr.end()) {
                        info.perReactionRateExpressions.emplace(rxnIdx, exprIt->second);
                    }
                } else {
                    double prefactorVal = 1.0;
                    if (evalPrefactorExpr.has_value()) {
                        try {
                            prefactorVal = evaluateExpressionWithBuiltins(
                                *evalPrefactorExpr, paramResolver);
                        } catch (const std::exception& e) {
                            throw std::runtime_error(
                                "Cannot statically evaluate Arrhenius rate law '" +
                                reaction.getRateLaw() + "': " + e.what());
                        }
                        if (!std::isfinite(prefactorVal)) {
                            throw std::runtime_error(
                                "Arrhenius rate law '" + reaction.getRateLaw() +
                                "' evaluated to non-finite prefactor");
                        }
                    }
                    double phi = 0.0;
                    double eact0 = 0.0;
                    try {
                        phi = evaluateExpressionWithBuiltins(phiDirExpr, paramResolver);
                        eact0 = evaluateExpressionWithBuiltins(eaExpr, paramResolver);
                    } catch (const std::exception& e) {
                        throw std::runtime_error(
                            "Cannot statically evaluate Arrhenius rate law '" +
                            reaction.getRateLaw() + "': " + e.what());
                    }
                    if (!std::isfinite(phi) || !std::isfinite(eact0)) {
                        throw std::runtime_error(
                            "Arrhenius rate law '" + reaction.getRateLaw() +
                            "' evaluated to non-finite parameters");
                    }
                    double rate = prefactorVal * compile::energy::networkArrheniusRate(
                        eact0, barrier, deltaG, drivingWork, phi, reverseDirection);

                    std::optional<ast::Expression> symEffectiveDg = staticDeltaGExpr;
                    if (staticWorkExpr.has_value()) {
                        symEffectiveDg = symEffectiveDg.has_value()
                            ? ast::Expression::binary("-", *symEffectiveDg, *staticWorkExpr)
                            : ast::Expression::unary("-", *staticWorkExpr);
                    }
                    ast::Expression symExponent = eaExpr;
                    if (staticBarrierExpr.has_value()) {
                        symExponent = ast::Expression::binary(
                            "+", std::move(symExponent), *staticBarrierExpr);
                    }
                    if (symEffectiveDg.has_value()) {
                        symExponent = ast::Expression::binary(
                            "+", std::move(symExponent),
                            ast::Expression::binary("*", phiDirExpr, *symEffectiveDg));
                    }
                    ast::Expression symRateExpr = ast::Expression::function(
                        "exp", {ast::Expression::unary("-", std::move(symExponent))});
                    if (evalPrefactorExpr.has_value()) {
                        symRateExpr = ast::Expression::binary(
                            "*", *evalPrefactorExpr, std::move(symRateExpr));
                    }

                    std::string paramName = paramPrefix + std::to_string(nextParamIndex++);
                    auto paramPair = std::make_pair(paramName, rate);
                    auto exprPair = std::make_pair(paramName, std::move(symRateExpr));
                    fingerprintToParam[staticKey] = paramPair;
                    fingerprintToStaticExpr.emplace(staticKey, exprPair);
                    info.perReactionRates[rxnIdx] = paramPair;
                    info.perReactionRateExpressions.emplace(rxnIdx, std::move(exprPair));
                }
            }

            derived.emplace(ruleName, std::move(info));
        }
    }

    return derived;
}

void NetWriter::write(const std::filesystem::path& outputPath, ast::Model& model, const engine::GeneratedNetwork& network) {
    write(outputPath, model, network, NetWriterOptions{});
}

void NetWriter::write(const std::filesystem::path& outputPath, ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& writerOpts) {
#ifdef BNG3_HOSTED_PROFILE
    (void)outputPath;
    (void)model;
    (void)network;
    (void)writerOpts;
    throw std::runtime_error("HOST_FS_UNSUPPORTED: NetWriter::write(path) is disabled in hosted profile; use writeToString()");
#else
    const std::string content = writeToString(model, network, writerOpts);
    std::ofstream out(outputPath);
    if (!out) {
        throw std::runtime_error("Could not open output file: " + outputPath.string());
    }
    out << content;
#endif
}

void NetWriter::write(std::ostream& out, ast::Model& model, const engine::GeneratedNetwork& network) {
    write(out, model, network, NetWriterOptions{});
}

std::string NetWriter::writeToString(ast::Model& model, const engine::GeneratedNetwork& network) {
    return writeToString(model, network, NetWriterOptions{});
}

std::string NetWriter::writeToString(ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& writerOpts) {
    std::ostringstream out;
    write(out, model, network, writerOpts);
    return out.str();
}

void NetWriter::write(std::ostream& out, ast::Model& model, const engine::GeneratedNetwork& network, const NetWriterOptions& writerOpts) {
    compile::requireNoNativeEvents(model, "NET export");
    const compile::CompiledModel compiledModel(model);
    const engine::ObservableProjection projection(compiledModel);

    out << "# Created by bng_cpp\n";
    if (!model.getVersion().empty()) {
        out << "version(\"" << model.getVersion() << "\")\n";
    }
    for (const auto& [key, value] : model.getOptions()) {
        if (key == "BNG3AbsoluteFluxRules") continue;
        out << "setOption(\"" << key << "\",\"" << value << "\")\n";
    }
    const auto absoluteFluxRules = compile::absoluteFluxRuleNames(model);
    if (!absoluteFluxRules.empty()) {
        out << "setOption(\"BNG3AbsoluteFluxRules\",\""
            << absoluteFluxRules << "\")\n";
    }
    std::string absoluteFluxReactionIndices;
    for (std::size_t index = 0; index < network.reactions.size(); ++index) {
        if (!compile::isAbsoluteFluxReaction(model,
                                             network.reactions.all()[index])) {
            continue;
        }
        if (!absoluteFluxReactionIndices.empty()) absoluteFluxReactionIndices += ',';
        absoluteFluxReactionIndices += std::to_string(index + 1);
    }
    if (!absoluteFluxReactionIndices.empty()) {
        out << "setOption(\"BNG3AbsoluteFluxReactionIndices\",\""
            << absoluteFluxReactionIndices << "\")\n";
    }

    const auto derivedRateParams = NetWriter::buildDerivedRateParams(model, network);

    std::unordered_map<std::string, std::string> delayParameterByExpression;
    std::vector<std::pair<std::string, ast::Expression>> delayParameters;
    std::unordered_set<std::string> occupiedParameterNames;
    for (const auto& parameter : model.getParameters().all()) {
        occupiedParameterNames.insert(parameter.getName());
    }
    for (const auto& [ruleName, info] : derivedRateParams) {
        (void)ruleName;
        if (!info.paramName.empty()) occupiedParameterNames.insert(info.paramName);
        for (const auto& [index, value] : info.perSpeciesRates) {
            (void)index;
            occupiedParameterNames.insert(value.first);
        }
        for (const auto& [index, value] : info.perReactionRates) {
            (void)index;
            occupiedParameterNames.insert(value.first);
        }
    }
    std::size_t delayParameterIndex = 1;
    for (const auto& reaction : network.reactions.all()) {
        if (!reaction.getDelayExpression()) continue;
        const auto& expression = *reaction.getDelayExpression();
        (void)engine::delayedTime(expression, model);
        if (expression.kind() == ast::ExpressionKind::Number ||
            expression.kind() == ast::ExpressionKind::Identifier) continue;
        const auto key = expression.toBnglString();
        if (delayParameterByExpression.count(key) != 0) continue;
        std::string name;
        do {
            name = "__delay_" + std::to_string(delayParameterIndex++);
        } while (occupiedParameterNames.count(name) != 0);
        occupiedParameterNames.insert(name);
        delayParameterByExpression.emplace(key, name);
        delayParameters.emplace_back(name, expression);
    }

    // Add derived rate parameters to the model so they can be used by OdeIntegrator
    // We evaluate the expression strings numerically using a simple evaluator
    // Format: exp(-(Ea0_S_kinase+(phi*(Gf_S_kinase/RT))))
    // We manually parse and evaluate these
    auto paramResolver = [&](const std::string& name) -> double {
        return model.getParameters().evaluate(name);
    };

    for (const auto& [ruleName, info] : derivedRateParams) {
        if (info.isPerReactionLocalFunction) {
            for (const auto &[rxnIdx, paramPair] : info.perReactionRates) {
                model.getParameters().add(ast::Parameter(
                    paramPair.first, ast::Expression::number(paramPair.second)));
            }
    } else if (info.isLocalFunction) {
            // Register per-species rate params
            for (const auto& [specIdx, paramPair] : info.perSpeciesRates) {
                model.getParameters().add(ast::Parameter(paramPair.first, ast::Expression::number(paramPair.second)));
            }
        } else if (info.isPerReactionArrhenius) {
            for (const auto& [rxnIdx, paramPair] : info.perReactionRates) {
                const auto symIt = info.perReactionRateExpressions.find(rxnIdx);
                if (symIt != info.perReactionRateExpressions.end()) {
                    ast::Parameter param(paramPair.first, symIt->second.second);
                    param.setValue(paramPair.second);
                    model.getParameters().add(std::move(param));
                } else {
                    model.getParameters().add(ast::Parameter(paramPair.first, ast::Expression::number(paramPair.second)));
                }
            }
        } else {
            try {
                double value = evaluateExpressionString(info.expression, paramResolver);
                model.getParameters().add(ast::Parameter(info.paramName, ast::Expression::number(value)));
            } catch (const std::exception& e) {
                // If evaluation fails, skip - will error later if used
            }
        }
    }

    // Build set of derived parameter names to skip when writing base parameters
    std::unordered_set<std::string> derivedParamNames;
    for (const auto& [ruleName, info] : derivedRateParams) {
    if (info.isPerReactionLocalFunction) {
      for (const auto &[rxnIdx, paramPair] : info.perReactionRates) {
        derivedParamNames.insert(paramPair.first);
      }
      for (const auto &[rxnIdx, functionPair] : info.perReactionRateFunctions) {
        derivedParamNames.insert(functionPair.first);
      }
    } else if (info.isLocalFunction) {
            for (const auto& [specIdx, paramPair] : info.perSpeciesRates) {
                derivedParamNames.insert(paramPair.first);
            }
        } else if (info.isPerReactionArrhenius) {
            for (const auto& [rxnIdx, paramPair] : info.perReactionRates) {
                derivedParamNames.insert(paramPair.first);
            }
        } else {
            derivedParamNames.insert(info.paramName);
        }
    }

    std::map<std::size_t, std::pair<std::string, ast::Expression>> dynamicCompRateFunctions;
    {
        std::unordered_set<std::string> occupiedFuncNames = occupiedParameterNames;
        for (const auto& func : model.getFunctions()) {
            occupiedFuncNames.insert(func.getName());
        }
        for (const auto& obs : model.getObservables()) {
            occupiedFuncNames.insert(obs.getName());
        }
        for (const auto& [ruleName, info] : derivedRateParams) {
            if (info.asFunction) occupiedFuncNames.insert(info.paramName);
            for (const auto& [idx, fp] : info.perReactionRateFunctions) {
                (void)idx;
                occupiedFuncNames.insert(fp.first);
            }
        }
        std::size_t compFuncCounter = 0;
        for (std::size_t rxnIdx = 0; rxnIdx < network.reactions.size(); ++rxnIdx) {
            const auto& reaction = network.reactions.all()[rxnIdx];
            const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, reaction);
            const bool totalRate =
                hasTotalRateModifier(model, reaction.getOriginRuleName()) ||
                absoluteFlux;
            if (totalRate || absoluteFlux) continue;
            const auto dynUnit = dynamicUnitConversionExpression(reaction, model, network);
            if (!dynUnit.has_value()) continue;

            std::optional<ast::Expression> baseRateExpr;
            double combinedFactor = totalRate ? 1.0 : reaction.getFactor();
            const auto derivedFound = derivedRateParams.find(reaction.getOriginRuleName());
            if (derivedFound != derivedRateParams.end() &&
                derivedFound->second.isPerReactionLocalFunction) {
                const auto functionIt = derivedFound->second.perReactionRateFunctions.find(rxnIdx);
                const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
                const std::string rateParamName =
                    functionIt != derivedFound->second.perReactionRateFunctions.end()
                        ? functionIt->second.first
                        : (rxnIt != derivedFound->second.perReactionRates.end()
                               ? rxnIt->second.first
                               : derivedFound->second.paramName);
                baseRateExpr = functionIt != derivedFound->second.perReactionRateFunctions.end()
                    ? ast::Expression::function(rateParamName, {})
                    : ast::Expression::identifier(rateParamName);
            } else if (derivedFound != derivedRateParams.end() &&
                       derivedFound->second.isPerReactionArrhenius) {
                const auto functionIt = derivedFound->second.perReactionRateFunctions.find(rxnIdx);
                const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
                const std::string rateParamName =
                    functionIt != derivedFound->second.perReactionRateFunctions.end()
                        ? functionIt->second.first
                        : (rxnIt != derivedFound->second.perReactionRates.end()
                               ? rxnIt->second.first
                               : derivedFound->second.paramName);
                baseRateExpr = functionIt != derivedFound->second.perReactionRateFunctions.end()
                    ? ast::Expression::function(rateParamName, {})
                    : ast::Expression::identifier(rateParamName);
            } else if (derivedFound != derivedRateParams.end() &&
                       derivedFound->second.isLocalFunction) {
                std::string rateParamName = derivedFound->second.paramName + "_1";
                const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
                if (rxnIt != derivedFound->second.perReactionRates.end()) {
                    rateParamName = rxnIt->second.first;
                } else if (!reaction.getReactants().empty()) {
                    const auto specIt = derivedFound->second.perSpeciesRates.find(reaction.getReactants()[0]);
                    if (specIt != derivedFound->second.perSpeciesRates.end()) {
                        rateParamName = specIt->second.first;
                    }
                }
                baseRateExpr = ast::Expression::identifier(rateParamName);
            } else if (derivedFound != derivedRateParams.end()) {
                baseRateExpr = derivedFound->second.asFunction
                    ? ast::Expression::function(derivedFound->second.paramName, {})
                    : ast::Expression::identifier(derivedFound->second.paramName);
            } else {
                const auto& rateExpr = reaction.getRateExpression();
                if (rateExpr.has_value()) {
                    if (rateExpr->kind() == ast::ExpressionKind::Function &&
                        builtinRateLawFunctions.count(rateExpr->name()) > 0) {
                        throw std::runtime_error(
                            "NET export cannot represent saturating macro rate law '" +
                            reaction.getRateLaw() + "' with dynamic compartment unit conversion");
                    }
                    const auto expandedRate = ast::partialEvaluate(
                        expandParameterizedModelFunctions(*rateExpr, model.getFunctions(), 0),
                        model.getFunctions());
                    if (containsImplicitSaturatingMacroForArity(
                            expandedRate, reaction.getReactants().size())) {
                        throw std::runtime_error(
                            "NET export cannot represent implicit saturating macro rate law '" +
                            reaction.getRateLaw() + "' with dynamic compartment unit conversion");
                    }
                    baseRateExpr = *rateExpr;
                } else {
                    std::string cleanRate = reaction.getRateLaw();
                    if (cleanRate.find("|local:") != std::string::npos) {
                        throw std::runtime_error(
                            "NET export cannot represent local functional rate law '" +
                            reaction.getRateLaw() + "' with dynamic compartment unit conversion");
                    }
                    double leadingFactor = 1.0;
                    baseRateExpr = detail::parseRateLawExpression(cleanRate, leadingFactor);
                    combinedFactor *= leadingFactor;
                }
            }
            if (!baseRateExpr.has_value()) {
                throw std::runtime_error(
                    "NET export could not construct rate expression for dynamic compartment conversion");
            }
            ast::Expression combinedExpr = *baseRateExpr;
            if (std::abs(combinedFactor - 1.0) >= 1e-9) {
                combinedExpr = ast::Expression::binary(
                    "*", ast::Expression::number(combinedFactor), std::move(combinedExpr));
            }
            combinedExpr = ast::Expression::binary(
                "*", *dynUnit, std::move(combinedExpr));
            std::string funcName;
            do {
                funcName = "__comp_rate_" + std::to_string(compFuncCounter++);
            } while (occupiedFuncNames.count(funcName) != 0);
            occupiedFuncNames.insert(funcName);
            dynamicCompRateFunctions.emplace(
                rxnIdx, std::make_pair(std::move(funcName), std::move(combinedExpr)));
        }
    }

    out << "begin parameters\n";
    std::size_t parameterIndex = 1;
    const auto parameterCommentSuffix = [&](const std::string& name) {
        const auto* comment = model.findParameterComment(name);
        return comment == nullptr ? std::string() : "  " + *comment;
    };
    for (const auto& parameter : model.getParameters().all()) {
        // Skip derived parameters - they'll be written later with symbolic expressions
        if (derivedParamNames.count(parameter.getName()) > 0) {
            continue;
        }
        const bool isTimeDep = model.getParameters().isTimeDependent(parameter.getName());
        if (!writerOpts.evaluateExpressions || isTimeDep) {
            out << "    " << parameterIndex++ << " " << parameter.getName() << " "
                << formatNetExpression(parameter.getExpression(), model)
                << parameterCommentSuffix(parameter.getName()) << '\n';
        } else {
            std::ostringstream valStr;
            valStr << std::setprecision(std::numeric_limits<double>::max_digits10) << parameter.getValue();
            out << "    " << parameterIndex++ << " " << parameter.getName() << " "
                << valStr.str() << parameterCommentSuffix(parameter.getName()) << '\n';
        }
    }
    for (const auto& [name, expression] : delayParameters) {
        out << "    " << parameterIndex++ << " " << name << " ";
        if (writerOpts.evaluateExpressions) {
            const auto value = engine::delayedTime(expression, model);
            out << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        } else {
            out << expression.toBnglString();
        }
        out << "\n";
    }
    // Seed species initial amounts are written directly in species section
    // using parameter names (e.g., Ga_0) - no _InitialConc parameters needed
    // Write derived rate parameters (only non-function ones) with evaluated numeric values
    // Perl writes the evaluated numeric value for ConstantExpression derived params.
    auto formatDerivedParam = [&](const DerivedRateInfo& info) -> std::string {
        // Local function params (__R{N}_local{M}): write expression string (Perl convention)
        if (info.paramName.find("__R") == 0 && info.paramName.find("_local") != std::string::npos) {
            return compactExpression(info.expression);
        }
        // Regular derived params: write evaluated numeric value
        try {
            double val = info.exprTree.evaluate(
                [&](const std::string& name) -> double {
                    if (model.getParameters().contains(name)) {
                        return model.getParameters().evaluate(name, 0.0);
                    }
                    return 0.0;
                });
            std::ostringstream voss;
            voss << std::setprecision(std::numeric_limits<double>::max_digits10) << val;
            return voss.str();
        } catch (...) {
            return compactExpression(info.expression);
        }
    };
    for (const auto& rule : model.getReactionRules()) {
        // Write forward rule derived params
        const auto found = derivedRateParams.find(rule.getRuleName());
        if (found != derivedRateParams.end() && !found->second.asFunction) {
            if (found->second.isPerReactionArrhenius) {
                // Write per-reaction Arrhenius params interleaved: forward param, then
                // matching reverse param (Perl writes them in order of first encounter)
            } else if (found->second.isPerReactionLocalFunction) {
        // Per-reaction FunctionProduct params are written in reaction order
        // below.
      } else if (found->second.isLocalFunction) {
                std::vector<std::pair<std::size_t, std::pair<std::string, double>>> sorted;
                for (const auto& [specIdx, paramPair] : found->second.perSpeciesRates) {
                    sorted.emplace_back(specIdx, paramPair);
                }
                std::sort(sorted.begin(), sorted.end());
                for (const auto& [specIdx, paramPair] : sorted) {
                    std::ostringstream voss;
                    voss << std::setprecision(std::numeric_limits<double>::max_digits10) << paramPair.second;
                    out << "    " << parameterIndex++ << " " << paramPair.first << " "
                        << voss.str() << '\n';
                }
            } else {
                out << "    " << parameterIndex++ << " " << found->second.paramName << " "
                    << formatDerivedParam(found->second) << '\n';
            }
        }
        // Write reverse rule derived params
        const auto reverseFound = derivedRateParams.find("_reverse__" + rule.getRuleName());
        if (reverseFound != derivedRateParams.end() && !reverseFound->second.asFunction) {
            if (reverseFound->second.isPerReactionArrhenius ||
          reverseFound->second.isPerReactionLocalFunction) {
                // Handled below with forward params
            } else {
                out << "    " << parameterIndex++ << " " << reverseFound->second.paramName << " "
                    << formatDerivedParam(reverseFound->second) << '\n';
            }
        }
        // Write per-reaction Arrhenius params (forward + reverse interleaved by reaction order)
        if ((found != derivedRateParams.end() &&
         (found->second.isPerReactionArrhenius ||
          found->second.isPerReactionLocalFunction)) ||
            (reverseFound != derivedRateParams.end() &&
         (reverseFound->second.isPerReactionArrhenius ||
          reverseFound->second.isPerReactionLocalFunction))) {
            // Collect all unique params from both forward and reverse, ordered by reaction index
            std::set<std::string> writtenParams;
            std::vector<std::pair<std::size_t, std::pair<std::string, double>>> allParams;
            std::unordered_map<std::string, ast::Expression> arrheniusExprByName;
            if (found != derivedRateParams.end()) {
                for (const auto& [rxnIdx, pp] : found->second.perReactionRates) {
                    allParams.emplace_back(rxnIdx, pp);
                }
                for (const auto& [rxnIdx, ep] : found->second.perReactionRateExpressions) {
                    (void)rxnIdx;
                    arrheniusExprByName.emplace(ep.first, ep.second);
                }
            }
            if (reverseFound != derivedRateParams.end()) {
                for (const auto& [rxnIdx, pp] : reverseFound->second.perReactionRates) {
                    allParams.emplace_back(rxnIdx, pp);
                }
                for (const auto& [rxnIdx, ep] : reverseFound->second.perReactionRateExpressions) {
                    (void)rxnIdx;
                    arrheniusExprByName.emplace(ep.first, ep.second);
                }
            }
            std::sort(allParams.begin(), allParams.end());
            for (const auto& [rxnIdx, pp] : allParams) {
                if (writtenParams.insert(pp.first).second) {
                    const auto exprIt = arrheniusExprByName.find(pp.first);
                    if (!writerOpts.evaluateExpressions && exprIt != arrheniusExprByName.end()) {
                        out << "    " << parameterIndex++ << " " << pp.first << " "
                            << compactExpression(formatNetExpression(exprIt->second, model))
                            << "  # ConstantExpression\n";
                    } else {
                        std::ostringstream voss;
                        voss << std::setprecision(std::numeric_limits<double>::max_digits10) << pp.second;
                        out << "    " << parameterIndex++ << " " << pp.first << " "
                            << voss.str() << "  # ConstantExpression\n";
                    }
                }
            }
        }
    }
    out << "end parameters\n";

    if (!model.getCompartments().empty()) {
        out << "begin compartments\n";
        for (const auto& comp : model.getCompartments()) {
            out << "    " << comp.getName() << " " << comp.getDimension() << " ";
            if (!writerOpts.evaluateExpressions && comp.getVolumeExpression().has_value() &&
                !isDynamicCompartment(comp, model)) {
                out << formatNetExpression(*comp.getVolumeExpression(), model);
            } else {
                out << std::setprecision(std::numeric_limits<double>::max_digits10)
                    << comp.getVolume();
            }
            if (!comp.getParent().empty()) {
                out << " " << comp.getParent();
            }
            out << '\n';
        }
        out << "end compartments\n";
    }

    // Write functions section: model-level named functions + derived rate laws
    bool hasDerivedFunctions = !dynamicCompRateFunctions.empty();
    for (const auto& [ruleName, info] : derivedRateParams) {
        if (info.asFunction || !info.perReactionRateFunctions.empty()) {
            hasDerivedFunctions = true;
            break;
        }
    }
    bool hasModelFunctions = !model.getFunctions().empty();
    if (hasModelFunctions || hasDerivedFunctions) {
        out << "begin functions\n";
        std::size_t functionIndex = 1;
        // Write model-level named functions in dependency order so a function
        // referenced as a tfun index (or called by another function) is emitted
        // before the function that reads it (BNG2 issue #366).
        const auto& modelFunctions = model.getFunctions();
        std::unordered_map<std::string, std::size_t> funcIndexByName;
        for (std::size_t fi = 0; fi < modelFunctions.size(); ++fi) {
            funcIndexByName.emplace(modelFunctions[fi].getName(), fi);
        }
        std::vector<std::size_t> orderedFunctions;
        orderedFunctions.reserve(modelFunctions.size());
        std::vector<std::uint8_t> funcVisitState(modelFunctions.size(), 0);  // 0=unvisited, 1=visiting, 2=done
        auto collectReferencedFunctionIndices =
            [&](const auto& self, const ast::Expression& expr, std::vector<std::size_t>& deps) -> void {
                if (expr.kind() == ast::ExpressionKind::Identifier ||
                    expr.kind() == ast::ExpressionKind::Function ||
                    expr.kind() == ast::ExpressionKind::ObservableRef) {
                    const auto it = funcIndexByName.find(expr.name());
                    if (it != funcIndexByName.end()) {
                        deps.push_back(it->second);
                    }
                }
                for (const auto& arg : expr.args()) {
                    self(self, arg, deps);
                }
            };
        auto emitTopo = [&](const auto& self, std::size_t fi) -> void {
            if (funcVisitState[fi] != 0) return;
            funcVisitState[fi] = 1;
            std::vector<std::size_t> deps;
            collectReferencedFunctionIndices(
                collectReferencedFunctionIndices, modelFunctions[fi].getExpression(), deps);
            for (const std::size_t depIdx : deps) {
                if (depIdx != fi && funcVisitState[depIdx] == 0) {
                    self(self, depIdx);
                }
            }
            funcVisitState[fi] = 2;
            orderedFunctions.push_back(fi);
        };
        for (std::size_t fi = 0; fi < modelFunctions.size(); ++fi) {
            emitTopo(emitTopo, fi);
        }
        for (const std::size_t fi : orderedFunctions) {
            const auto& func = modelFunctions[fi];
            out << "    " << functionIndex++ << " " << func.getName() << "(";
            const auto& args = func.getArgs();
            for (std::size_t i = 0; i < args.size(); ++i) {
                if (i > 0) out << ",";
                out << args[i];
            }
            out << ") " << formatNetExpression(
                ast::partialEvaluate(func.getExpression(), model.getFunctions()), model) << '\n';
        }
        // Write derived rate law functions
        for (const auto& rule : model.getReactionRules()) {
            const auto found = derivedRateParams.find(rule.getRuleName());
            if (found != derivedRateParams.end() && found->second.asFunction) {
                out << "    " << functionIndex++ << " " << found->second.paramName << "() "
                    << compactExpression(formatNetExpression(found->second.exprTree, model)) << '\n';
            }
            if (found != derivedRateParams.end()) {
                std::vector<std::pair<std::size_t,
                                      std::pair<std::string, ast::Expression>>>
                    localFunctions(found->second.perReactionRateFunctions.begin(),
                                   found->second.perReactionRateFunctions.end());
                std::sort(localFunctions.begin(), localFunctions.end(),
                          [](const auto &left, const auto &right) {
                            return left.first < right.first;
                          });
                for (const auto &[rxnIdx, functionPair] : localFunctions) {
                    out << "    " << functionIndex++ << " " << functionPair.first
                        << "() " << formatNetExpression(functionPair.second, model) << '\n';
                }
            }
            const auto reverseFound = derivedRateParams.find("_reverse__" + rule.getRuleName());
            if (reverseFound != derivedRateParams.end() && reverseFound->second.asFunction) {
                out << "    " << functionIndex++ << " " << reverseFound->second.paramName << "() "
                    << compactExpression(formatNetExpression(reverseFound->second.exprTree, model)) << '\n';
            }
            if (reverseFound != derivedRateParams.end()) {
                std::vector<std::pair<std::size_t,
                                      std::pair<std::string, ast::Expression>>>
                    localFunctions(
                        reverseFound->second.perReactionRateFunctions.begin(),
                        reverseFound->second.perReactionRateFunctions.end());
                std::sort(localFunctions.begin(), localFunctions.end(),
                          [](const auto &left, const auto &right) {
                            return left.first < right.first;
                          });
                for (const auto &[rxnIdx, functionPair] : localFunctions) {
                    out << "    " << functionIndex++ << " " << functionPair.first
                        << "() " << formatNetExpression(functionPair.second, model) << '\n';
                }
            }
        }
        for (const auto& [rxnIdx, functionPair] : dynamicCompRateFunctions) {
            (void)rxnIdx;
            out << "    " << functionIndex++ << " " << functionPair.first
                << "() " << formatNetExpression(functionPair.second, model) << '\n';
        }
        out << "end functions\n";
    }

    out << "begin species\n";
    for (const auto& species : network.species.all()) {
        out << "    " << (species.getIndex() + 1) << " " << formatSpecies(species) << " "
            << formatSpeciesAmount(species, model, compiledModel) << '\n';
    }
    out << "end species\n";

    out << "begin reactions\n";
    std::size_t reactionIndex = 1;
    for (const auto& reaction : network.reactions.all()) {
        const auto writeDelayMetadata = [&]() {
            if (!reaction.getDelayExpression()) return;
            const auto& delay = *reaction.getDelayExpression();
            std::string expression = delay.toBnglString();
            if (delay.kind() != ast::ExpressionKind::Identifier) {
                const auto found = delayParameterByExpression.find(expression);
                if (found != delayParameterByExpression.end()) expression = found->second;
            }
            expression.erase(std::remove_if(expression.begin(), expression.end(),
                [](unsigned char c) { return std::isspace(c) != 0; }), expression.end());
            out << " delay=" << expression;
            if (reaction.isNonConsuming()) out << " NonConsuming";
        };
        const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, reaction);
        const bool totalRate =
            hasTotalRateModifier(model, reaction.getOriginRuleName()) ||
            absoluteFlux;
        const bool suppressUnitConv = totalRate || absoluteFlux;
        // Perl BNG2 (Rxn.pm::stringID) sorts reactant/product indices for
        // Ele and Function rate laws, but preserves match order for the
        // saturating builtins (MM/Sat/Hill/Arrhenius).
        const bool isElementary = [&]() {
            const auto derivedFound = derivedRateParams.find(reaction.getOriginRuleName());
            if (derivedFound != derivedRateParams.end()) {
                // Derived _rateLaw() functions are Perl "Function" type and
                // sort like Ele; only the saturating builtins keep order,
                // and those never take the derived-function path.
                return true;
            }
            const auto& rateExpr = reaction.getRateExpression();
            if (rateExpr.has_value()) {
                const auto kind = rateExpr->kind();
                if (kind == ast::ExpressionKind::Function &&
                    builtinRateLawFunctions.count(rateExpr->name()) > 0) {
                    return false;
                }
                const auto expandedRate = ast::partialEvaluate(
                    expandParameterizedModelFunctions(*rateExpr, model.getFunctions(), 0),
                    model.getFunctions());
                if (containsImplicitSaturatingMacroForArity(
                        expandedRate, reaction.getReactants().size())) {
                    return false;
                }
                if (kind == ast::ExpressionKind::Function) {
                    return true;
                }
                if (kind == ast::ExpressionKind::ObservableRef) return false;
            }
            // Check if rate law string is a simple identifier (no operators)
            const auto& rl = reaction.getRateLaw();
            return std::all_of(rl.begin(), rl.end(),
                [](unsigned char c) { return std::isalnum(c) != 0 || c == '_' || c == '.'; });
        }();

        auto reactants = reaction.getReactants();
        auto products = reaction.getProducts();
        if (isElementary) {
            std::sort(reactants.begin(), reactants.end());
            std::sort(products.begin(), products.end());
        }

        out << "    " << reactionIndex++ << " ";
        if (reactants.empty()) {
            out << "0";  // Null reactant (synthesis rule)
        } else {
            for (std::size_t i = 0; i < reactants.size(); ++i) {
                if (i != 0) {
                    out << ",";
                }
                out << (reactants[i] + 1);
            }
        }
        out << " ";
        if (products.empty()) {
            out << "0";
        } else {
            for (std::size_t i = 0; i < products.size(); ++i) {
                if (i != 0) {
                    out << ",";
                }
                out << (products[i] + 1);
            }
        }
        out << " ";
        const std::size_t rxnIdx = reactionIndex - 2; // reactionIndex was incremented above
        const auto dynCompIt = dynamicCompRateFunctions.find(rxnIdx);
        const auto derivedFound = derivedRateParams.find(reaction.getOriginRuleName());
    if (dynCompIt != dynamicCompRateFunctions.end()) {
        out << dynCompIt->second.first;
        writeDelayMetadata();
        if (const auto comment = reaction.getOriginRuleComment(); !comment.empty()) {
            out << " #" << comment;
        }
    } else if (derivedFound != derivedRateParams.end() &&
        derivedFound->second.isPerReactionLocalFunction) {
      const auto functionIt =
          derivedFound->second.perReactionRateFunctions.find(rxnIdx);
      const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
      const std::string rateParamName =
          functionIt != derivedFound->second.perReactionRateFunctions.end()
              ? functionIt->second.first
              : (rxnIt != derivedFound->second.perReactionRates.end()
                     ? rxnIt->second.first
                     : derivedFound->second.paramName);
      const auto unitFactor = unitConversionFactor(reaction, model, network);
      const auto unitExpr = unitConversionExpression(reaction, model, network);
      double combinedFactor = totalRate ? 1.0 : reaction.getFactor();
      if (!suppressUnitConv && unitFactor.has_value())
        combinedFactor *= *unitFactor;
      if (std::abs(combinedFactor - 1.0) >= 1e-9) {
        out << formatDoubleScientific(combinedFactor) << "*";
      }
      out << rateParamName;
      const bool isReverse =
          reaction.getOriginRuleName().rfind("_reverse__", 0) == 0;
      const std::string ruleComment =
          isReverse ? reaction.getOriginRuleName().substr(
                          std::string("_reverse__").size()) +
                          "r"
                    : reaction.getOriginRuleName();
      writeDelayMetadata();
      out << " #" << ruleComment;
      if (!suppressUnitConv && unitExpr.has_value()) {
        out << " unit_conversion=" << *unitExpr;
      }
    } else if (derivedFound != derivedRateParams.end() && derivedFound->second.isPerReactionArrhenius) {
            // Per-reaction energy-pattern Arrhenius rate
            const auto functionIt = derivedFound->second.perReactionRateFunctions.find(rxnIdx);
            const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
            std::string rateParamName = functionIt != derivedFound->second.perReactionRateFunctions.end()
                ? functionIt->second.first
                : (rxnIt != derivedFound->second.perReactionRates.end()
                    ? rxnIt->second.first : derivedFound->second.paramName);
            // Apply unit conversion for bimolecular+ reactions in compartments
            // Perl convention: combine stat factor with unit conversion into one coefficient
            const auto unitFactor = unitConversionFactor(reaction, model, network);
            const auto unitExpr = unitConversionExpression(reaction, model, network);
            double combinedFactor = totalRate ? 1.0 : reaction.getFactor();
            if (!suppressUnitConv && unitFactor.has_value()) combinedFactor *= *unitFactor;
            if (std::abs(combinedFactor - 1.0) >= 1e-9) {
                out << formatDoubleScientific(combinedFactor) << "*";
            }
            out << rateParamName;
            // Perl uses #Rule1 / #Rule1r for forward/reverse
            const bool isReverse = reaction.getOriginRuleName().rfind("_reverse__", 0) == 0;
            std::string ruleComment = isReverse
                ? reaction.getOriginRuleName().substr(std::string("_reverse__").size()) + "r"
                : reaction.getOriginRuleName();
            writeDelayMetadata();
            out << " #" << ruleComment;
            if (!suppressUnitConv && unitExpr.has_value()) {
                out << " unit_conversion=" << *unitExpr;
            }
        } else if (derivedFound != derivedRateParams.end() && derivedFound->second.isLocalFunction) {
            // Per-reaction local function rate when local contexts differ
            // (perReactionRates keyed by reaction index), else per-species.
            std::string rateParamName = derivedFound->second.paramName + "_1"; // fallback
            const auto rxnIt = derivedFound->second.perReactionRates.find(rxnIdx);
            if (rxnIt != derivedFound->second.perReactionRates.end()) {
                rateParamName = rxnIt->second.first;
            } else if (!reactants.empty()) {
                const auto specIt = derivedFound->second.perSpeciesRates.find(reactants[0]);
                if (specIt != derivedFound->second.perSpeciesRates.end()) {
                    rateParamName = specIt->second.first;
                }
            }
            if (!totalRate && std::abs(reaction.getFactor() - 1.0) >= 1e-9) {
                out << formatFactor(reaction.getFactor()) << "*";
            }
            out << rateParamName;
            // Perl writes rule name comment like #Rule1
            writeDelayMetadata();
            out << " #" << reaction.getOriginRuleName();
        } else if (derivedFound != derivedRateParams.end()) {
            const auto unitFactor = unitConversionFactor(reaction, model, network);
            const auto unitExpr = unitConversionExpression(reaction, model, network);
            double combinedFactor = totalRate ? 1.0 : reaction.getFactor();
            if (!suppressUnitConv && unitFactor.has_value()) {
                combinedFactor *= *unitFactor;
            }
            if (std::abs(combinedFactor - 1.0) >= 1e-9) {
                out << formatFactor(combinedFactor) << "*";
            }
            out << derivedFound->second.paramName;
            writeDelayMetadata();
            out << " #";
            const auto& originNames = reaction.getOriginRuleNames();
            if (!originNames.empty()) {
                for (std::size_t i = 0; i < originNames.size(); ++i) {
                    if (i != 0) out << ",";
                    out << (originNames[i].rfind("_", 0) == 0 ? originNames[i] : "_" + originNames[i]);
                }
            } else {
                out << (reaction.getOriginRuleName().rfind("_", 0) == 0 ? reaction.getOriginRuleName() : "_" + reaction.getOriginRuleName());
            }
            if (!suppressUnitConv && unitExpr.has_value()) {
                out << " unit_conversion=" << *unitExpr;
            }
        } else {
            // Compartment volume conversion factor (Perl convention):
            // Bimolecular+: divide by remaining compartment sizes
            // Zero-order synthesis: multiply by product compartment size
            // Pre-multiply with stat factor for cleaner output (Perl convention)
            // TotalRate takes neither symmetry factor nor compartment 1/V in BNG3
            // (matching OdeIntegrator, NFnext, NFcore, and Atomizer TotalRate fluxes).
            const auto convFactor = unitConversionFactor(reaction, model, network);
            double combinedFactor = totalRate ? 1.0 : reaction.getFactor();
            if (!suppressUnitConv && convFactor.has_value()) combinedFactor *= *convFactor;
            if (std::abs(combinedFactor - 1.0) >= 1e-9) {
                out << formatFactor(combinedFactor) << "*";
            }
            // Skip the legacy zero-order code and the separate stat factor write
            if (false && reactants.empty() && !products.empty() && !model.getCompartments().empty()) {
                std::string productCompartment;
                for (const auto prodIdx : products) {
                    const auto& comp = network.species.get(prodIdx).getCompartment();
                    if (!comp.empty()) {
                        productCompartment = comp;
                        break;
                    }
                }
                if (!productCompartment.empty()) {
                    for (const auto& compartment : model.getCompartments()) {
                        if (compartment.getName() == productCompartment) {
                            // Find parameter name for compartment volume
                            std::string volName;
                            for (const auto& parameter : model.getParameters().all()) {
                                if (std::abs(parameter.getValue() - compartment.getVolume()) < 1e-18) {
                                    volName = parameter.getName();
                                    break;
                                }
                            }
                            if (!volName.empty()) {
                                out << volName << "*";
                            } else {
                                out << compartment.getVolume() << "*";
                            }
                            break;
                        }
                    }
                }
            }
            // Stat factor already included in combinedFactor above — don't write separately
            // Check if the authored rule rate is a parameterless model function
            // call that NetworkGenerator partially evaluated onto the reaction
            // (possibly into a top-level builtin like if(...)/max(...)).
            // Emit the model function symbol name instead of an inline expression
            // so begin reactions stays valid BNG2 .net syntax.
            std::string directModelFunctionName;
            const std::string& origin = reaction.getOriginRuleName();
            if (!origin.empty()) {
                const bool isRev = origin.rfind("_reverse__", 0) == 0;
                const std::string baseOrigin = isRev
                    ? origin.substr(std::string("_reverse__").size())
                    : origin;
                for (const auto& rule : model.getReactionRules()) {
                    if (rule.getRuleName() != baseOrigin) continue;
                    const std::size_t rateIdx = isRev ? 1u : 0u;
                    if (rateIdx < rule.getRates().size()) {
                        const auto& origRate = rule.getRates()[rateIdx];
                        if ((origRate.kind() == ast::ExpressionKind::Function ||
                             origRate.kind() == ast::ExpressionKind::ObservableRef ||
                             origRate.kind() == ast::ExpressionKind::Identifier) &&
                            origRate.args().empty()) {
                            for (const auto& func : model.getFunctions()) {
                                if (func.getName() == origRate.name() &&
                                    func.getArgs().empty()) {
                                    directModelFunctionName = func.getName();
                                    break;
                                }
                            }
                        }
                    }
                    break;
                }
            }
            // Check if the rate is a built-in BNG function call (Sat, MM, Hill, etc.)
            // If so, write as "FunctionName arg1 arg2" (space-separated, Perl format)
            const auto& rateExpr = reaction.getRateExpression();
            if (!directModelFunctionName.empty()) {
                out << directModelFunctionName;
            } else if (rateExpr.has_value() &&
                rateExpr->kind() == ast::ExpressionKind::Function &&
                builtinRateLawFunctions.count(rateExpr->name()) > 0) {
                const auto canonIt = builtinCanonicalName.find(rateExpr->name());
                out << (canonIt != builtinCanonicalName.end() ? canonIt->second : rateExpr->name());
                for (const auto& arg : rateExpr->args()) {
                    const std::string rendered = formatNetExpression(arg, model);
                    std::string compacted;
                    compacted.reserve(rendered.size());
                    bool inQuote = false;
                    char quoteChar = '\0';
                    for (char ch : rendered) {
                        if (!inQuote && (ch == '"' || ch == '\'')) {
                            inQuote = true;
                            quoteChar = ch;
                            compacted.push_back(ch);
                        } else if (inQuote) {
                            compacted.push_back(ch);
                            if (ch == quoteChar) inQuote = false;
                        } else if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
                            compacted.push_back(ch);
                        }
                    }
                    out << " " << compacted;
                }
            } else if (rateExpr.has_value() &&
                       (rateExpr->kind() == ast::ExpressionKind::Function ||
                        rateExpr->kind() == ast::ExpressionKind::ObservableRef)) {
                // Model-defined or built-in function — write with original casing
                const auto& exprName = rateExpr->name();
                std::string canonName = exprName;
                // Check model functions first
                for (const auto& func : model.getFunctions()) {
                    if (func.getName() == exprName) {
                        canonName = func.getName();
                        break;
                    }
                }
                out << canonName;
                // Write arguments with standard function-call syntax `f(a,b)`
                // without whitespace (BNG2 .net splits reaction columns on spaces).
                // Zero-argument function rate laws stay bare `kPlus` (Perl .net format).
                if (!rateExpr->args().empty()) {
                    out << "(";
                    for (std::size_t i = 0; i < rateExpr->args().size(); ++i) {
                        if (i != 0) out << ",";
                        out << compactExpression(formatNetExpression(rateExpr->args()[i], model));
                    }
                    out << ")";
                }
            } else if (rateExpr.has_value()) {
                {
                    const auto expandedRate = ast::partialEvaluate(
                        expandParameterizedModelFunctions(*rateExpr, model.getFunctions(), 0),
                        model.getFunctions());
                    const ast::Expression& emittedExpr =
                        containsImplicitSaturatingMacroForArity(
                            expandedRate, reaction.getReactants().size())
                            ? expandedRate
                            : *rateExpr;
                    const bool needsParens =
                        std::abs(combinedFactor - 1.0) >= 1e-9 &&
                        (emittedExpr.kind() == ast::ExpressionKind::Binary ||
                         emittedExpr.kind() == ast::ExpressionKind::Unary);
                    if (needsParens) out << "(";
                    out << compactExpression(formatNetExpression(emittedExpr, model));
                    if (needsParens) out << ")";
                }
            } else {
                out << reaction.getRateLaw();
            }
            writeDelayMetadata();
            // Append rule name comment for non-derived reactions
            if (const auto comment = reaction.getOriginRuleComment(); !comment.empty()) {
                out << " #" << comment;
            }
        }
        out << '\n';
    }
    out << "end reactions\n";

    out << "begin groups\n";
    bool anyStructuralObservable = false;
    for (std::size_t observableIndex = 0; observableIndex < projection.size();
         ++observableIndex) {
        if (!model.getObservables().at(observableIndex).getIndexedSpeciesWeights().has_value()) {
            anyStructuralObservable = true;
            break;
        }
    }
    const auto projectedGroups = anyStructuralObservable
        ? projection.project(network)
        : std::vector<engine::ObservableProjection::Group>{};
    std::size_t groupIndex = 1;
    for (std::size_t observableIndex = 0; observableIndex < projection.size();
         ++observableIndex) {
        const auto& sourceObservable = model.getObservables().at(observableIndex);
        const auto& indexedWeights = sourceObservable.getIndexedSpeciesWeights();
        out << "    " << groupIndex++ << " " << projection.name(observableIndex) << " ";
        bool firstEntry = true;
        if (indexedWeights.has_value()) {
            std::vector<int> directWeights(network.species.size(), 0);
            for (const auto& [speciesIndex, weight] : *indexedWeights) {
                if (speciesIndex >= network.species.size()) {
                    throw std::runtime_error(
                        "Indexed observable '" + sourceObservable.getName() +
                        "' references species index " + std::to_string(speciesIndex) +
                        " outside the network being written");
                }
                if (!std::isfinite(weight) || weight < 0.0 ||
                    std::floor(weight) != weight ||
                    weight > static_cast<double>(std::numeric_limits<int>::max())) {
                    throw std::runtime_error(
                        "Indexed observable '" + sourceObservable.getName() +
                        "' has a NET weight that is not a nonnegative integer");
                }
                const auto integerWeight = static_cast<int>(weight);
                if (integerWeight > std::numeric_limits<int>::max() -
                                        directWeights[speciesIndex]) {
                    throw std::runtime_error(
                        "Indexed observable '" + sourceObservable.getName() +
                        "' has a combined NET weight outside the supported range");
                }
                directWeights[speciesIndex] += integerWeight;
            }
            for (std::size_t speciesIndex = 0; speciesIndex < network.species.size();
                 ++speciesIndex) {
                const int weight = directWeights[speciesIndex];
                if (weight == 0) continue;
                if (!firstEntry) out << ",";
                if (weight > 1) out << weight << "*";
                out << (speciesIndex + 1);
                firstEntry = false;
            }
        } else {
            for (const auto& [speciesIndex, weight] : projectedGroups[observableIndex].entries) {
                if (weight == 0) continue;
                if (!firstEntry) out << ",";
                if (weight > 1) out << weight << "*";
                out << (speciesIndex + 1);
                firstEntry = false;
            }
        }
        out << '\n';
    }
    out << "end groups\n";
}

namespace detail {

namespace {

ast::Expression substituteExprArgs(
    const ast::Expression& expr,
    const std::unordered_map<std::string, ast::Expression>& argMap) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return expr;
    case Kind::TableFunction:
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            substituteExprArgs(expr.args().front(), argMap),
            expr.tableMethod());
    case Kind::Identifier: {
        if (auto it = argMap.find(expr.name()); it != argMap.end()) {
            return it->second;
        }
        return expr;
    }
    case Kind::Unary:
        return ast::Expression::unary(
            expr.name(), substituteExprArgs(expr.args().front(), argMap));
    case Kind::Binary:
        return ast::Expression::binary(
            expr.name(),
            substituteExprArgs(expr.args()[0], argMap),
            substituteExprArgs(expr.args()[1], argMap));
    case Kind::Function:
    case Kind::ObservableRef: {
        if (expr.args().empty()) {
            if (auto it = argMap.find(expr.name()); it != argMap.end()) {
                return it->second;
            }
        }
        std::vector<ast::Expression> args;
        args.reserve(expr.args().size());
        for (const auto& a : expr.args()) {
            args.push_back(substituteExprArgs(a, argMap));
        }
        return expr.kind() == Kind::Function
            ? ast::Expression::function(expr.name(), std::move(args))
            : ast::Expression::observableRef(expr.name(), std::move(args));
    }
    }
    return expr;
}

ast::Expression makeSpeciesRef(std::size_t idx) {
    return ast::Expression::identifier("__bng_sp_" + std::to_string(idx));
}

ast::Expression multiplyByReactants(
    ast::Expression expr, const std::vector<std::size_t>& reactants) {
    for (const auto idx : reactants) {
        expr = ast::Expression::binary("*", std::move(expr), makeSpeciesRef(idx));
    }
    return expr;
}

bool isImplicitSaturatingMacro(
    const ast::Expression& expr, const std::vector<std::size_t>& reactants) {
    if (expr.kind() != ast::ExpressionKind::Function || expr.args().empty()) {
        return false;
    }
    const std::string lower = toLowerAscii(expr.name());
    const std::size_t nargs = expr.args().size();
    if (lower == "sat") {
        return nargs == 1 ||
               (!reactants.empty() &&
                (nargs == 2 || (nargs >= 4 && nargs <= reactants.size() + 1)));
    }
    if (lower == "mm") {
        return nargs == 2 && !reactants.empty();
    }
    if (lower == "hill") {
        return (nargs == 2 || nargs == 3) && !reactants.empty();
    }
    return false;
}

bool containsImplicitSaturatingMacro(
    const ast::Expression& expr, const std::vector<std::size_t>& reactants) {
    if (isImplicitSaturatingMacro(expr, reactants)) return true;
    for (const auto& child : expr.args()) {
        if (containsImplicitSaturatingMacro(child, reactants)) return true;
    }
    return false;
}

std::optional<ast::Expression> expandSingleSaturatingMacro(
    const ast::Expression& macroExpr,
    const std::vector<std::size_t>& reactants,
    bool allowExplicitSubstrateTopLevel,
    bool& consumedReactants) {
    if (macroExpr.kind() != ast::ExpressionKind::Function || macroExpr.args().empty()) {
        return std::nullopt;
    }
    const std::string lower = toLowerAscii(macroExpr.name());
    const auto& args = macroExpr.args();
    if (lower == "sat") {
        if (args.size() == 1) {
            consumedReactants = true;
            return args[0];
        }
        if (!reactants.empty() &&
            (allowExplicitSubstrateTopLevel || args.size() <= reactants.size() + 1)) {
            consumedReactants = true;
            const std::size_t nDenom = std::min(args.size() - 1, reactants.size());
            ast::Expression res = ast::Expression::function(
                "Sat", {args[0], args[1], makeSpeciesRef(reactants[0])});
            for (std::size_t ri = 1; ri < nDenom; ++ri) {
                auto denom = ast::Expression::binary("+", args[ri + 1], makeSpeciesRef(reactants[ri]));
                res = ast::Expression::binary(
                    "*", std::move(res),
                    ast::Expression::binary("/", makeSpeciesRef(reactants[ri]), std::move(denom)));
            }
            for (std::size_t ri = nDenom; ri < reactants.size(); ++ri) {
                res = ast::Expression::binary("*", std::move(res), makeSpeciesRef(reactants[ri]));
            }
            return res;
        }
        return std::nullopt;
    }
    if (lower == "mm" && args.size() >= 2 &&
        (!reactants.empty() || (allowExplicitSubstrateTopLevel && args.size() >= 3))) {
        if (!allowExplicitSubstrateTopLevel && args.size() >= 3) {
            return std::nullopt;
        }
        consumedReactants = true;
        if (args.size() >= 4) {
            return ast::Expression::function(
                "MM", {args[0], args[1], args[2], args[3]});
        }
        if (args.size() >= 3) {
            return ast::Expression::function("Sat", {args[0], args[1], args[2]});
        }
        if (reactants.size() >= 2) {
            ast::Expression etExpr = makeSpeciesRef(reactants[1]);
            for (std::size_t ri = 2; ri < reactants.size(); ++ri) {
                etExpr = ast::Expression::binary("+", std::move(etExpr), makeSpeciesRef(reactants[ri]));
            }
            return ast::Expression::function(
                "MM", {args[0], args[1], makeSpeciesRef(reactants[0]), std::move(etExpr)});
        }
        return ast::Expression::function("Sat", {args[0], args[1], makeSpeciesRef(reactants[0])});
    }
    if (lower == "hill" && args.size() >= 2 &&
        (!reactants.empty() || (allowExplicitSubstrateTopLevel && args.size() >= 4))) {
        if (!allowExplicitSubstrateTopLevel && args.size() >= 4) {
            return std::nullopt;
        }
        consumedReactants = true;
        const bool explicitSubstrate = (args.size() >= 4);
        const auto nExpr = (args.size() >= 3) ? args[2] : ast::Expression::number(1.0);
        const auto sExpr = explicitSubstrate ? args[3] : makeSpeciesRef(reactants[0]);
        auto rawHill = ast::Expression::function(
            "Hill", {args[0], args[1], nExpr, sExpr});
        ast::Expression res = ast::Expression::function(
            "if", {ast::Expression::binary(">", sExpr, ast::Expression::number(0.0)),
                   std::move(rawHill),
                   ast::Expression::number(0.0)});
        if (!explicitSubstrate) {
            for (std::size_t ri = 1; ri < reactants.size(); ++ri) {
                res = ast::Expression::binary("*", std::move(res), makeSpeciesRef(reactants[ri]));
            }
        }
        return res;
    }
    return std::nullopt;
}

ast::Expression lowerCompoundSaturatingMacros(
    const ast::Expression& expr,
    const std::vector<std::size_t>& reactants,
    bool& consumedReactants) {
    using Kind = ast::ExpressionKind;
    if (!containsImplicitSaturatingMacro(expr, reactants)) {
        consumedReactants = false;
        return expr;
    }
    if (isImplicitSaturatingMacro(expr, reactants)) {
        auto expanded = expandSingleSaturatingMacro(expr, reactants, false, consumedReactants);
        if (expanded.has_value()) return *expanded;
    }
    if (expr.kind() == Kind::Unary && (expr.name() == "-" || expr.name() == "+")) {
        return ast::Expression::unary(
            expr.name(),
            lowerCompoundSaturatingMacros(expr.args().front(), reactants, consumedReactants));
    }
    if (expr.kind() == Kind::Binary && expr.args().size() == 2) {
        const auto& op = expr.name();
        const auto& lhs = expr.args()[0];
        const auto& rhs = expr.args()[1];
        const bool lhsMacro = containsImplicitSaturatingMacro(lhs, reactants);
        const bool rhsMacro = containsImplicitSaturatingMacro(rhs, reactants);
        if (op == "*") {
            if (lhsMacro && !rhsMacro) {
                return ast::Expression::binary(
                    "*", lowerCompoundSaturatingMacros(lhs, reactants, consumedReactants), rhs);
            }
            if (rhsMacro && !lhsMacro) {
                return ast::Expression::binary(
                    "*", lhs, lowerCompoundSaturatingMacros(rhs, reactants, consumedReactants));
            }
            throw std::runtime_error(
                "Unsupported product of multiple implicit-reactant Sat/MM/Hill expressions");
        }
        if (op == "/") {
            if (lhsMacro && !rhsMacro) {
                return ast::Expression::binary(
                    "/", lowerCompoundSaturatingMacros(lhs, reactants, consumedReactants), rhs);
            }
            throw std::runtime_error(
                "Unsupported implicit-reactant Sat/MM/Hill expression in divisor");
        }
        if (op == "+" || op == "-") {
            bool lhsConsumed = false;
            bool rhsConsumed = false;
            ast::Expression loweredLhs = lhsMacro
                ? lowerCompoundSaturatingMacros(lhs, reactants, lhsConsumed)
                : lhs;
            ast::Expression loweredRhs = rhsMacro
                ? lowerCompoundSaturatingMacros(rhs, reactants, rhsConsumed)
                : rhs;
            if (!lhsConsumed) loweredLhs = multiplyByReactants(std::move(loweredLhs), reactants);
            if (!rhsConsumed) loweredRhs = multiplyByReactants(std::move(loweredRhs), reactants);
            consumedReactants = true;
            return ast::Expression::binary(op, std::move(loweredLhs), std::move(loweredRhs));
        }
    }
    if (expr.kind() == Kind::Function && expr.name() == "if" && expr.args().size() == 3) {
        if (!containsImplicitSaturatingMacro(expr.args()[0], reactants)) {
            bool tConsumed = false;
            bool fConsumed = false;
            ast::Expression tBranch = lowerCompoundSaturatingMacros(
                expr.args()[1], reactants, tConsumed);
            ast::Expression fBranch = lowerCompoundSaturatingMacros(
                expr.args()[2], reactants, fConsumed);
            if (!tConsumed) tBranch = multiplyByReactants(std::move(tBranch), reactants);
            if (!fConsumed) fBranch = multiplyByReactants(std::move(fBranch), reactants);
            consumedReactants = true;
            return ast::Expression::function(
                "if", {expr.args()[0], std::move(tBranch), std::move(fBranch)});
        }
    }
    throw std::runtime_error(
        "Unsupported compound rate expression containing implicit-reactant Sat/MM/Hill");
}

bool expressionUsesUnsupportedParticleRateFeatureImpl(
    const ast::Expression& expr,
    const ast::Model& model,
    std::unordered_set<std::string>& visitedParams) {
    using Kind = ast::ExpressionKind;
    if (expr.kind() == Kind::TableFunction) return true;
    if (expr.kind() == Kind::Identifier || expr.kind() == Kind::Function ||
        expr.kind() == Kind::ObservableRef) {
        const auto& name = expr.name();
        const std::string lower = toLowerAscii(name);
        if (expr.kind() == Kind::Function &&
            (lower == "sat" || lower == "mm" || lower == "hill" ||
             lower == "arrhenius" || lower == "delay" || lower == "mratio")) {
            return true;
        }
        if ((name == "time" || (name == "t" && !model.getParameters().contains("t"))) &&
            expr.args().empty()) {
            return true;
        }
        if (expr.args().empty() && model.getParameters().contains(name)) {
            if (model.getParameters().isTimeDependent(name)) return true;
            if (visitedParams.insert(name).second) {
                const auto& param = model.getParameters().get(name);
                if (expressionUsesUnsupportedParticleRateFeatureImpl(
                        param.getExpression(), model, visitedParams)) {
                    return true;
                }
                const auto expandedParam = ast::partialEvaluate(
                    param.getExpression(), model.getFunctions());
                if (expressionUsesUnsupportedParticleRateFeatureImpl(
                        expandedParam, model, visitedParams)) {
                    return true;
                }
            }
        } else if (!model.getParameters().contains(name)) {
            for (const auto& obs : model.getObservables()) {
                if (obs.getName() == name) return true;
            }
        }
    }
    for (const auto& child : expr.args()) {
        if (expressionUsesUnsupportedParticleRateFeatureImpl(child, model, visitedParams)) {
            return true;
        }
    }
    return false;
}

bool expressionUsesUnsupportedParticleRateFeature(
    const ast::Expression& expr, const ast::Model& model) {
    std::unordered_set<std::string> visitedParams;
    return expressionUsesUnsupportedParticleRateFeatureImpl(expr, model, visitedParams);
}

} // namespace

std::string toLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

ast::Expression inlineModelFunctions(
    const ast::Expression& expr,
    const std::vector<ast::Function>& functions,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    int depth) {
    if (depth >= 32) return expr;
    auto findFn = [&](const std::string& name, std::size_t arity) -> const ast::Function* {
        for (const auto& fn : functions) {
            if (fn.getName() == name && fn.getArgs().size() == arity) {
                return &fn;
            }
        }
        return nullptr;
    };
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return expr;
    case Kind::TableFunction:
        if (expr.args().empty()) return expr;
        return ast::Expression::tableFunction(
            expr.tableXValues(), expr.tableYValues(), expr.tableFilePath(),
            inlineModelFunctions(expr.args().front(), functions, paramIndex, obsIndex, depth),
            expr.tableMethod());
    case Kind::Identifier: {
        if (paramIndex.find(expr.name()) == paramIndex.end() &&
            obsIndex.find(expr.name()) == obsIndex.end()) {
            if (const auto* fn = findFn(expr.name(), 0)) {
                return inlineModelFunctions(fn->getExpression(), functions, paramIndex, obsIndex, depth + 1);
            }
        }
        return expr;
    }
    case Kind::Unary:
        return ast::Expression::unary(
            expr.name(),
            inlineModelFunctions(expr.args().front(), functions, paramIndex, obsIndex, depth));
    case Kind::Binary:
        return ast::Expression::binary(
            expr.name(),
            inlineModelFunctions(expr.args()[0], functions, paramIndex, obsIndex, depth),
            inlineModelFunctions(expr.args()[1], functions, paramIndex, obsIndex, depth));
    case Kind::Function:
    case Kind::ObservableRef: {
        std::vector<ast::Expression> inlinedArgs;
        inlinedArgs.reserve(expr.args().size());
        for (const auto& a : expr.args()) {
            inlinedArgs.push_back(inlineModelFunctions(a, functions, paramIndex, obsIndex, depth));
        }
        const bool shadowedBySymbol =
            inlinedArgs.empty() &&
            (obsIndex.find(expr.name()) != obsIndex.end() ||
             paramIndex.find(expr.name()) != paramIndex.end());
        if (!shadowedBySymbol) {
            if (const auto* fn = findFn(expr.name(), inlinedArgs.size())) {
                std::unordered_map<std::string, ast::Expression> argMap;
                for (std::size_t i = 0; i < fn->getArgs().size(); ++i) {
                    argMap.emplace(fn->getArgs()[i], inlinedArgs[i]);
                }
                const auto body = substituteExprArgs(fn->getExpression(), argMap);
                return inlineModelFunctions(body, functions, paramIndex, obsIndex, depth + 1);
            }
        }
        return expr.kind() == Kind::Function
            ? ast::Expression::function(expr.name(), std::move(inlinedArgs))
            : ast::Expression::observableRef(expr.name(), std::move(inlinedArgs));
    }
    }
    return expr;
}

std::optional<ast::Expression> parseRateLawExpression(
    const std::string& rawRate, double& leadingFactor) {
    leadingFactor = 1.0;
    auto first = rawRate.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return std::nullopt;
    auto last = rawRate.find_last_not_of(" \t\r\n");
    std::string trimmed = rawRate.substr(first, last - first + 1);

    // Strip optional leading numeric multipliers before space-separated special
    // rate laws (e.g. "0.125*Sat k1 k2", "0.25*MM kcat Km", "0.5*Hill V Kh n").
    {
        std::string work = trimmed;
        double accum = 1.0;
        bool parsedAny = false;
        while (true) {
            char* endPtr = nullptr;
            const double val = std::strtod(work.c_str(), &endPtr);
            if (endPtr == work.c_str() || !std::isfinite(val)) break;
            const char* p = endPtr;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '*') break;
            ++p;
            while (*p == ' ' || *p == '\t') ++p;
            accum *= val;
            parsedAny = true;
            work = std::string(p);
        }
        if (parsedAny) {
            const std::string wLower = toLowerAscii(work);
            for (const char* kw : {"sat", "mm", "hill"}) {
                const std::size_t kwLen = std::char_traits<char>::length(kw);
                if (wLower.rfind(kw, 0) == 0 && work.size() > kwLen &&
                    (std::isspace(static_cast<unsigned char>(work[kwLen])) != 0 ||
                     work[kwLen] == '(')) {
                    leadingFactor = accum;
                    trimmed = std::move(work);
                    break;
                }
            }
        }
    }

    // Support .net space-separated special rate laws: "Sat k1 k2", "MM kcat Km", "Hill Vmax Kh n"
    // Split arguments on whitespace only at parenthesis depth 0 so compound arguments
    // like "Sat k1 (K1 + K2)" or "Sat (k1 + k2) K1" stay intact.
    std::string lower = toLowerAscii(trimmed);
    for (const char* kw : {"sat", "mm", "hill"}) {
        const std::size_t kwLen = std::char_traits<char>::length(kw);
        if (lower.rfind(kw, 0) == 0 && trimmed.size() > kwLen &&
            std::isspace(static_cast<unsigned char>(trimmed[kwLen])) != 0) {
            const std::string rest = trimmed.substr(kwLen);
            std::vector<std::string> toks;
            std::size_t pos = 0;
            const std::size_t n = rest.size();
            while (pos < n) {
                while (pos < n && std::isspace(static_cast<unsigned char>(rest[pos])) != 0) {
                    ++pos;
                }
                if (pos >= n) break;
                const std::size_t start = pos;
                int depth = 0;
                bool inQuote = false;
                char quoteChar = '\0';
                while (pos < n) {
                    const char ch = rest[pos];
                    if (!inQuote && (ch == '"' || ch == '\'')) {
                        inQuote = true;
                        quoteChar = ch;
                    } else if (inQuote) {
                        if (ch == quoteChar) inQuote = false;
                    } else if (ch == '(') {
                        ++depth;
                    } else if (ch == ')') {
                        if (depth > 0) --depth;
                    } else if (depth == 0 && std::isspace(static_cast<unsigned char>(ch)) != 0) {
                        break;
                    }
                    ++pos;
                }
                toks.push_back(rest.substr(start, pos - start));
            }
            const bool alreadyParenthesizedCall =
                toks.size() == 1 && !toks.front().empty() &&
                toks.front().front() == '(' && toks.front().back() == ')';
            if (!toks.empty() && !alreadyParenthesizedCall) {
                std::ostringstream norm;
                norm << trimmed.substr(0, kwLen) << "(";
                for (std::size_t i = 0; i < toks.size(); ++i) {
                    if (i > 0) norm << ", ";
                    norm << toks[i];
                }
                norm << ")";
                trimmed = norm.str();
            }
            break;
        }
    }

    try {
        return bng::parser::parseExpression(trimmed);
    } catch (...) {
        return std::nullopt;
    }
}

ast::Expression expandTopLevelRateExpression(
    const ast::Expression& rawExpr,
    const ast::Rxn& rxn,
    const std::vector<ast::Function>& functions,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    bool& consumedReactants) {
    consumedReactants = false;
    bool isDirectTopLevelMacro = false;
    if (rawExpr.kind() == ast::ExpressionKind::Function && !rawExpr.args().empty()) {
        const std::string lower = toLowerAscii(rawExpr.name());
        isDirectTopLevelMacro = (lower == "sat" || lower == "mm" || lower == "hill");
    }
    const ast::Expression inlined = inlineModelFunctions(
        rawExpr, functions, paramIndex, obsIndex);
    if (isDirectTopLevelMacro) {
        if (auto topExpanded = expandSingleSaturatingMacro(
                inlined, rxn.getReactants(), true, consumedReactants);
            topExpanded.has_value()) {
            return *topExpanded;
        }
    }
    return lowerCompoundSaturatingMacros(inlined, rxn.getReactants(), consumedReactants);
}

ParticleReactionSpec lowerParticleReaction(
    const ast::Rxn& rxn,
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    std::optional<double> unitFactor,
    const std::string& formatName) {
    const bool absoluteFlux = compile::isAbsoluteFluxReaction(model, rxn);
    const bool totalRate =
        compile::isTotalRateReaction(model, rxn.getOriginRuleName()) ||
        absoluteFlux;
    if (totalRate) {
        throw std::runtime_error(
            formatName + " export does not support TotalRate or absolute-flux reactions");
    }

    const std::string& rateLaw = rxn.getRateLaw();
    if (rateLaw.find("|local:") != std::string::npos) {
        throw std::runtime_error(
            formatName + " export does not support local functional rate laws");
    }

    if (NetWriter::dynamicUnitConversionExpression(rxn, model, network).has_value()) {
        throw std::runtime_error(
            formatName + " export does not support dynamic compartment volumes");
    }

    double statFactor = rxn.getFactor();
    if (unitFactor.has_value()) {
        statFactor *= *unitFactor;
    }

    ParticleReactionSpec spec;
    for (const auto idx : rxn.getReactants()) {
        const auto& sp = network.species.get(idx);
        if (sp.isConstant()) {
            statFactor *= sp.getAmount();
        } else {
            spec.reactants.push_back(idx);
        }
    }
    for (const auto idx : rxn.getProducts()) {
        if (!network.species.get(idx).isConstant()) {
            spec.products.push_back(idx);
        }
    }
    if (spec.reactants.empty() && spec.products.empty()) {
        spec.skip = true;
        return spec;
    }

    std::optional<ast::Expression> rateExpr = rxn.getRateExpression();
    if (!rateExpr.has_value()) {
        try {
            rateExpr = bng::parser::parseExpression(rateLaw);
        } catch (...) {
            throw std::runtime_error(
                formatName + " export could not parse reaction rate expression '" + rateLaw + "'");
        }
    }
    if (expressionUsesUnsupportedParticleRateFeature(*rateExpr, model)) {
        throw std::runtime_error(
            formatName + " export does not support non-constant, observable-dependent, "
            "or special functional rate law '" + rateLaw + "'");
    }

    const ast::Expression expanded = ast::partialEvaluate(*rateExpr, model.getFunctions());
    if (expressionUsesUnsupportedParticleRateFeature(expanded, model)) {
        throw std::runtime_error(
            formatName + " export does not support non-constant or observable-dependent rate law '" +
            rateLaw + "'");
    }
    double rateVal = 0.0;
    try {
        rateVal = expanded.evaluate([&](const std::string& name) {
            return model.getParameters().evaluate(name);
        }, 0.0);
    } catch (const std::exception& err) {
        throw std::runtime_error(
            formatName + " export cannot statically evaluate rate law '" + rateLaw +
            "': " + err.what());
    }
    if (!std::isfinite(rateVal)) {
        throw std::runtime_error(
            formatName + " export encountered non-finite rate law '" + rateLaw + "'");
    }

    // Preserve bare parameter identifier when unscaled (e.g. "k_tr")
    const bool isBareParam =
        rateExpr->kind() == ast::ExpressionKind::Identifier &&
        model.getParameters().contains(rateExpr->name());
    if (isBareParam && std::abs(statFactor - 1.0) <= 1e-12) {
        spec.rateText = rateExpr->name();
    } else {
        std::ostringstream oss;
        oss << std::setprecision(15) << (statFactor * rateVal);
        spec.rateText = oss.str();
    }
    return spec;
}

namespace {

bool isZeroNumber(const ast::Expression& expr) {
    return expr.kind() == ast::ExpressionKind::Number && expr.numberValue() == 0.0;
}

bool isOneNumber(const ast::Expression& expr) {
    return expr.kind() == ast::ExpressionKind::Number && expr.numberValue() == 1.0;
}

ast::Expression makeNeg(ast::Expression e) {
    if (isZeroNumber(e)) return ast::Expression::number(0.0);
    if (e.kind() == ast::ExpressionKind::Number) {
        return ast::Expression::number(-e.numberValue());
    }
    return ast::Expression::unary("-", std::move(e));
}

ast::Expression makeAdd(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a)) return b;
    if (isZeroNumber(b)) return a;
    return ast::Expression::binary("+", std::move(a), std::move(b));
}

ast::Expression makeSub(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(b)) return a;
    if (isZeroNumber(a)) return makeNeg(std::move(b));
    return ast::Expression::binary("-", std::move(a), std::move(b));
}

ast::Expression makeMul(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a) || isZeroNumber(b)) return ast::Expression::number(0.0);
    if (isOneNumber(a)) return b;
    if (isOneNumber(b)) return a;
    return ast::Expression::binary("*", std::move(a), std::move(b));
}

ast::Expression makeDiv(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a)) return ast::Expression::number(0.0);
    if (isOneNumber(b)) return a;
    return ast::Expression::binary("/", std::move(a), std::move(b));
}

std::optional<AffineTimeCounter> extractAffineTimeRec(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_set<std::string>& timeDependentParams) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
    case Kind::Identifier: {
        const auto& name = expr.name();
        if (name == "time" || name == "t") {
            return AffineTimeCounter{
                ast::Expression::number(1.0), ast::Expression::number(0.0), true};
        }
        if (name.rfind("__bng_sp_", 0) == 0 || obsIndex.count(name) != 0) {
            return std::nullopt;
        }
        if (paramIndex.count(name) != 0) {
            if (timeDependentParams.count(name) != 0) {
                return std::nullopt;
            }
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        if (name == "_pi" || name == "pi" || name == "_PI" || name == "_e" || name == "e") {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Unary: {
        if (expr.args().size() != 1) return std::nullopt;
        auto sub = extractAffineTimeRec(
            expr.args().front(), paramIndex, obsIndex, timeDependentParams);
        if (!sub) return std::nullopt;
        if (expr.name() == "+") return sub;
        if (expr.name() == "-") {
            return AffineTimeCounter{
                makeNeg(std::move(sub->slope)),
                makeNeg(std::move(sub->offset)),
                sub->hasTime};
        }
        if (!sub->hasTime) {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Binary: {
        if (expr.args().size() != 2) return std::nullopt;
        auto lhs = extractAffineTimeRec(
            expr.args()[0], paramIndex, obsIndex, timeDependentParams);
        auto rhs = extractAffineTimeRec(
            expr.args()[1], paramIndex, obsIndex, timeDependentParams);
        if (!lhs || !rhs) return std::nullopt;
        const auto& op = expr.name();
        if (op == "+") {
            return AffineTimeCounter{
                makeAdd(std::move(lhs->slope), std::move(rhs->slope)),
                makeAdd(std::move(lhs->offset), std::move(rhs->offset)),
                lhs->hasTime || rhs->hasTime};
        }
        if (op == "-") {
            return AffineTimeCounter{
                makeSub(std::move(lhs->slope), std::move(rhs->slope)),
                makeSub(std::move(lhs->offset), std::move(rhs->offset)),
                lhs->hasTime || rhs->hasTime};
        }
        if (op == "*") {
            if (!lhs->hasTime) {
                return AffineTimeCounter{
                    makeMul(lhs->offset, std::move(rhs->slope)),
                    makeMul(lhs->offset, std::move(rhs->offset)),
                    rhs->hasTime};
            }
            if (!rhs->hasTime) {
                return AffineTimeCounter{
                    makeMul(std::move(lhs->slope), rhs->offset),
                    makeMul(std::move(lhs->offset), rhs->offset),
                    lhs->hasTime};
            }
            return std::nullopt;
        }
        if (op == "/") {
            if (!rhs->hasTime) {
                return AffineTimeCounter{
                    makeDiv(std::move(lhs->slope), rhs->offset),
                    makeDiv(std::move(lhs->offset), rhs->offset),
                    lhs->hasTime};
            }
            return std::nullopt;
        }
        if (!lhs->hasTime && !rhs->hasTime) {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (name == "time" || name == "t") {
                return AffineTimeCounter{
                    ast::Expression::number(1.0), ast::Expression::number(0.0), true};
            }
            if (obsIndex.count(name) != 0) {
                return std::nullopt;
            }
            if (paramIndex.count(name) != 0) {
                if (timeDependentParams.count(name) != 0) {
                    return std::nullopt;
                }
                return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
            }
            if (name == "_pi" || name == "pi" || name == "_PI" || name == "_e" || name == "e") {
                return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
            }
            return std::nullopt;
        }
        for (const auto& arg : expr.args()) {
            auto sub = extractAffineTimeRec(arg, paramIndex, obsIndex, timeDependentParams);
            if (!sub || sub->hasTime) {
                return std::nullopt;
            }
        }
        return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
    }
    case Kind::TableFunction:
        return std::nullopt;
    }
    return std::nullopt;
}

} // namespace

std::optional<AffineTimeCounter> tryExtractAffineTimeCounter(
    const ast::Expression& counterExpr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_set<std::string>& timeDependentParams) {
    auto res = extractAffineTimeRec(counterExpr, paramIndex, obsIndex, timeDependentParams);
    if (!res || !res->hasTime) {
        return std::nullopt;
    }
    res->slope = ast::partialEvaluate(res->slope);
    res->offset = ast::partialEvaluate(res->offset);
    if (isZeroNumber(res->slope)) {
        return std::nullopt;
    }
    return res;
}

std::vector<double> collectStepJumpKnots(
    const std::vector<double>& xs,
    const std::vector<double>& ys) {
    std::vector<double> jumps;
    for (std::size_t i = 1; i < xs.size() && i < ys.size(); ++i) {
        if (std::isfinite(xs[i]) && ys[i] != ys[i - 1]) {
            jumps.push_back(xs[i]);
        }
    }
    return jumps;
}

} // namespace detail

} // namespace bng::io
