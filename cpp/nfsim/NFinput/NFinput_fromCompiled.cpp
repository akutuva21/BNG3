#include "NFinput_fromCompiled.hh"

#include "compile/CompiledModel.hpp"
#include "compile/UnitAnalysis.hpp"
#include "compile/energy/DrivenEnergy.hpp"
#include "units/Unit.hpp"
#include "compartment_size_expression.hh"
#include "NFcore/NFcore.hh"
#include "NFcore/compartment.hh"
#include "NFcore/energyPattern.hh"
#include "NFinput_energy.hh"
#include "nfsim_pattern_lowering.hh"
#include "NFfunction/NFfunction.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

class TiXmlElement;
bool createLocalFunction(
    std::string name, std::string expression,
    std::vector<std::string>& argNames, std::vector<std::string>& refNames,
    std::vector<std::string>& refTypes, NFcore::System* system,
    std::map<std::string, double>& parameter, TiXmlElement* observables,
    std::map<std::string, int>& allowedStates, bool verbose);
bool createLocalFunctionWithTfunCounter(
    std::string name, std::string expression,
    std::vector<std::string>& argNames, std::vector<std::string>& refNames,
    std::vector<std::string>& refTypes, NFcore::System* system,
    std::map<std::string, double>& parameter, TiXmlElement* observables,
    std::map<std::string, int>& allowedStates, bool verbose,
    const std::string& tfunLocalCounter);

namespace NFinput {
namespace {

std::string lowerCase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool parseIntegerState(const std::string& state, int& value) {
    if (state.empty()) return false;
    std::size_t consumed = 0;
    try {
        const long parsed = std::stol(state, &consumed, 10);
        if (consumed != state.size() || parsed < std::numeric_limits<int>::min() ||
            parsed > std::numeric_limits<int>::max()) return false;
        value = static_cast<int>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}



std::string runtimeComponentName(
    const bng::compile::CompiledModel& model,
    bng::compile::ComponentTypeId id) {
    const auto* type = model.moleculeType(id.moleculeType);
    const auto* component = model.component(id);
    if (type == nullptr || component == nullptr) return {};
    std::size_t total = 0;
    std::size_t ordinal = 0;
    for (std::size_t i = 0; i < type->components.size(); ++i) {
        if (type->components[i].name != component->name) continue;
        ++total;
        if (i <= id.index) ordinal = total;
    }
    if (total <= 1) return component->name;
    return component->name + std::to_string(ordinal);
}

NFcore::Compartment* compiledCompartment(
    const bng::compile::CompiledModel& model,
    const bng::compile::Pattern& pattern,
    const bng::compile::PatternMoleculeDescriptor& molecule,
    NFcore::System& system) {
    std::string name = molecule.compartment.empty() ? pattern.compartment()
                                                     : molecule.compartment;
    if (name.empty() && molecule.compartmentId.has_value()) {
        const auto* declaration = model.compartment(*molecule.compartmentId);
        if (declaration != nullptr) name = declaration->name;
    }
    if (name.empty() && pattern.compartmentId().has_value()) {
        const auto* declaration = model.compartment(*pattern.compartmentId());
        if (declaration != nullptr) name = declaration->name;
    }
    return name.empty() ? nullptr : system.getCompartment(name);
}

bool seedCount(const bng::compile::CompiledModel& model,
               const bng::compile::CompiledSeed& seed,
               const std::map<std::string, double>& overrides,
               int& count, std::string& diagnostic) {
    // Look up compartment-qualified keys before bare sourcePattern so a
    // zeroed species in another compartment does not shadow a seeded compartment.
    auto found = overrides.end();
    std::string compName = seed.compartment;
    if (compName.empty() && seed.compartmentId.has_value()) {
        if (const auto* decl = model.compartment(*seed.compartmentId)) compName = decl->name;
    }
    if (compName.empty() && seed.pattern.compartmentId().has_value()) {
        if (const auto* decl = model.compartment(*seed.pattern.compartmentId())) compName = decl->name;
    }
    if (!compName.empty()) {
        found = overrides.find("@" + compName + ":" + seed.sourcePattern);
        if (found == overrides.end())
            found = overrides.find("@" + compName + "::" + seed.sourcePattern);
    }
    if (found == overrides.end()) {
        found = overrides.find(seed.sourcePattern);
    }
    std::optional<double> amount = found == overrides.end()
                                       ? seed.evaluatedAmount
                                       : std::optional<double>(found->second);
    if (!amount.has_value() || !std::isfinite(*amount) || *amount < 0.0) {
        diagnostic = "seed amount must resolve to a nonnegative number";
        return false;
    }
    if (found == overrides.end() && seed.declaredUnit.has_value()) {
        bng::units::ConversionContext context;
        if (const auto npqu = bng::compile::resolveNumberPerQuantityUnit(model);
            npqu.has_value() && std::isfinite(*npqu) && *npqu > 0.0) {
            context.numberPerQuantityUnit = *npqu;
        }
        const auto& unit = *seed.declaredUnit;
        bng::units::ConversionResult converted;
        if (unit.dimension.length == -3 && unit.dimension.time == 0) {
            std::optional<bng::compile::CompartmentId> compId = seed.compartmentId;
            if (!compId.has_value()) compId = seed.pattern.compartmentId();
            if (!compId.has_value()) {
                for (const auto& molecule : seed.pattern.molecules()) {
                    if (!molecule.compartmentId.has_value()) continue;
                    if (compId.has_value() && *compId != *molecule.compartmentId) {
                        diagnostic = "concentration seed spans multiple compartments";
                        return false;
                    }
                    compId = molecule.compartmentId;
                }
            }
            const auto* comp = compId.has_value() ? model.compartment(*compId) : nullptr;
            if (comp == nullptr || comp->dimension != 3 || comp->volumeTimeDependent ||
                !std::isfinite(comp->volume) || comp->volume <= 0.0 ||
                !comp->declaredUnit.has_value()) {
                diagnostic = "concentration seed requires a positive static declared 3D compartment";
                return false;
            }
            converted = bng::units::concentrationToItemAmount(
                *amount, unit, comp->volume, *comp->declaredUnit, context);
        } else if (unit.dimension.length == 0 && unit.dimension.time == 0 &&
                   unit.dimension.substance == 1) {
            bng::units::Unit item;
            item.name = "item";
            item.dimension.substance = 1;
            item.baseExponents[bng::units::BaseUnit::Item] = 1;
            converted = bng::units::convertValue(*amount, unit, item, context);
        } else {
            diagnostic = "unit-bearing seed species must have amount or concentration units";
            return false;
        }
        if (!converted || !converted.factor.has_value() ||
            !std::isfinite(*converted.factor) || *converted.factor < 0.0) {
            diagnostic = "unit-bearing seed conversion failed: " + converted.error;
            return false;
        }
        amount = *converted.factor;
    }
    const double rounded = std::floor(*amount + 0.5);
    if (rounded > static_cast<double>(std::numeric_limits<int>::max())) {
        diagnostic = "seed amount exceeds NFsim's integer range";
        return false;
    }
    if (std::abs(rounded - *amount) > 1e-9) {
        std::cerr << "Warning: the amount of species " << seed.sourcePattern
                  << " (" << *amount << ") is not a whole number; rounded to "
                  << static_cast<int>(rounded) << ".\n";
    }
    count = static_cast<int>(rounded);
    return true;
}


const char* unaryText(bng::compile::UnaryOp op) {
    using Op = bng::compile::UnaryOp;
    switch (op) {
    case Op::Plus: return "+";
    case Op::Negate: return "-";
    case Op::LogicalNot: return "!";
    case Op::Unknown: return "";
    }
    return "";
}

const char* binaryText(bng::compile::BinaryOp op) {
    using Op = bng::compile::BinaryOp;
    switch (op) {
    case Op::Add: return "+";
    case Op::Subtract: return "-";
    case Op::Multiply: return "*";
    case Op::Divide: return "/";
    case Op::Modulo: return "%";
    case Op::Power: return "^";
    case Op::Less: return "<";
    case Op::LessEqual: return "<=";
    case Op::Greater: return ">";
    case Op::GreaterEqual: return ">=";
    case Op::Equal: return "==";
    case Op::NotEqual: return "!=";
    case Op::LogicalAnd: return "&&";
    case Op::LogicalOr: return "||";
    case Op::LogicalXor: return "^^";
    case Op::Unknown: return "";
    }
    return "";
}

const char* builtinText(bng::compile::BuiltinFunction op) {
    using Fn = bng::compile::BuiltinFunction;
    switch (op) {
    case Fn::Abs: return "abs"; case Fn::Acos: return "acos";
    case Fn::Acosh: return "acosh"; case Fn::Asin: return "asin";
    case Fn::Asinh: return "asinh"; case Fn::Atan: return "atan";
    case Fn::Atanh: return "atanh"; case Fn::Avg: return "avg";
    case Fn::Ceil: return "ceil"; case Fn::Cos: return "cos";
    case Fn::Cosh: return "cosh"; case Fn::E: return "e";
    case Fn::Exp: return "exp"; case Fn::Factorial: return "factorial";
    case Fn::Floor: return "floor";
    case Fn::If: return "if"; case Fn::Ln: return "ln";
    case Fn::Log10: return "log10"; case Fn::Log2: return "log2";
    case Fn::Max: return "max"; case Fn::Min: return "min";
    case Fn::MRatio: return "mratio"; case Fn::Pi: return "pi";
    case Fn::PiecewiseUndefined: return "piecewise_undefined";
    case Fn::Quotient: return "quotient";
    case Fn::Rem: return "rem";
    case Fn::Rint: return "rint"; case Fn::Sign: return "sign"; case Fn::Sin: return "sin";
    case Fn::Sinh: return "sinh"; case Fn::Sqrt: return "sqrt";
    case Fn::Sum: return "sum"; case Fn::Tan: return "tan";
    case Fn::Tanh: return "tanh"; case Fn::Time: return "time";
    case Fn::Delay: return "";
    case Fn::Arrhenius: return "Arrhenius"; case Fn::Saturation: return "Sat";
    case Fn::MichaelisMenten: return "MM"; case Fn::Hill: return "Hill";
    case Fn::FunctionProduct: return "FunctionProduct"; case Fn::Hybrid: return "Hybrid";
    case Fn::TableFunction: return "tfun";
    case Fn::DistribBernoulli: return "distrib_bernoulli";
    case Fn::DistribBinomial: return "distrib_binomial";
    case Fn::DistribCauchy: return "distrib_cauchy";
    case Fn::DistribChisquare: return "distrib_chisquare";
    case Fn::DistribExponential: return "distrib_exponential";
    case Fn::DistribGamma: return "distrib_gamma";
    case Fn::DistribLaplace: return "distrib_laplace";
    case Fn::DistribLognormal: return "distrib_lognormal";
    case Fn::DistribNormal: return "distrib_normal";
    case Fn::DistribPoisson: return "distrib_poisson";
    case Fn::DistribRayleigh: return "distrib_rayleigh";
    case Fn::DistribUniform: return "distrib_uniform";
    case Fn::Unknown: return "";
    }
    return "";
}

std::string expressionText(const bng::compile::CompiledModel& model,
                           const bng::compile::ResolvedExpression& expression,
                           bool& ok,
                           NFcore::System* system = nullptr,
                           bool* usesDelay = nullptr,
                           std::string* delayDiagnostic = nullptr) {
    using Kind = bng::compile::ResolvedExpressionKind;
    if (!ok) return {};
    const auto renderArgs = [&](const auto& args, const std::string& name) {
        std::string result = name + "(";
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i != 0) result += ',';
            result += expressionText(model, args[i], ok, system, usesDelay, delayDiagnostic);
        }
        result += ')';
        return result;
    };
    switch (expression.kind) {
    case Kind::Number: {
        if (!std::isfinite(expression.numberValue)) { ok = false; return {}; }
        if (expression.operation == "_Na") return "_Na";
        std::ostringstream oss;
        oss << std::setprecision(17) << expression.numberValue;
        return oss.str();
    }
    case Kind::ParameterRef: {
        if (!expression.symbol.has_value()) { ok = false; return {}; }
        const auto* p = model.parameter(bng::compile::ParameterId::fromDenseIndex(
            expression.symbol->index));
        if (p == nullptr) { ok = false; return {}; }
        return p->name;
    }
    case Kind::ObservableRef: {
        if (!expression.symbol.has_value()) { ok = false; return {}; }
        const auto* o = model.observable(bng::compile::ObservableId::fromDenseIndex(
            expression.symbol->index));
        if (o == nullptr) { ok = false; return {}; }
        return expression.arguments.empty() ? o->name : renderArgs(expression.arguments, o->name);
    }
    case Kind::FunctionRef: {
        if (!expression.symbol.has_value()) { ok = false; return {}; }
        const auto* f = model.function(bng::compile::FunctionId::fromDenseIndex(
            expression.symbol->index));
        if (f == nullptr) { ok = false; return {}; }
        return expression.arguments.empty() ? f->name + "()" : renderArgs(expression.arguments, f->name);
    }
    case Kind::LocalRef:
        return expression.localName;
    case Kind::ReactantCountRef:
        return "reactant_" + std::to_string(expression.reactantIndex + 1);
    case Kind::TimeRef:
        return "time";
    case Kind::Unary: {
        if (!expression.unaryOp.has_value() || expression.arguments.size() != 1) {
            ok = false; return {};
        }
        const std::string inner = expressionText(model, expression.arguments.front(), ok, system, usesDelay, delayDiagnostic);
        if (*expression.unaryOp == bng::compile::UnaryOp::LogicalNot) {
            return "((" + inner + ") == 0)";
        }
        if (*expression.unaryOp == bng::compile::UnaryOp::Plus) {
            return "(" + inner + ")";
        }
        return "(" + std::string(unaryText(*expression.unaryOp)) + "(" + inner + "))";
    }
    case Kind::Binary:
        if (!expression.binaryOp.has_value() || expression.arguments.size() != 2) {
            ok = false; return {};
        }
        return "(" + expressionText(model, expression.arguments[0], ok, system, usesDelay, delayDiagnostic) + " " +
               binaryText(*expression.binaryOp) + " " +
               expressionText(model, expression.arguments[1], ok, system, usesDelay, delayDiagnostic) + ")";
    case Kind::BuiltinCall:
        if (!expression.builtin.has_value() ||
            *expression.builtin == bng::compile::BuiltinFunction::TableFunction) {
            ok = false; return {};
        }
        if (*expression.builtin == bng::compile::BuiltinFunction::Delay) {
            if (system == nullptr) {
                if (delayDiagnostic != nullptr) {
                    *delayDiagnostic = "delay(expr, tau) is not supported in this context";
                }
                ok = false;
                return {};
            }
            std::string slotName;
            bool isZeroLag = false;
            std::string diag;
            if (!NFinput::registerCompiledDelayCall(model, expression, system, slotName, isZeroLag, diag)) {
                if (delayDiagnostic != nullptr) *delayDiagnostic = diag;
                ok = false;
                return {};
            }
            if (isZeroLag) {
                return "(" + expressionText(model, expression.arguments[0], ok, system, usesDelay, delayDiagnostic) + ")";
            }
            if (usesDelay != nullptr) *usesDelay = true;
            return slotName;
        }
        if (*expression.builtin == bng::compile::BuiltinFunction::E &&
            expression.arguments.empty()) {
            return "_e";
        }
        if (*expression.builtin == bng::compile::BuiltinFunction::Pi &&
            expression.arguments.empty()) {
            return "_pi";
        }
        return renderArgs(expression.arguments, builtinText(*expression.builtin));
    case Kind::TableFunction:
        return "__TFUN_VAL__";
    case Kind::Unresolved:
        ok = false;
        return {};
    }
    ok = false;
    return {};
}

struct ExpressionDependencies {
    std::set<std::string> parameters;
    std::set<std::string> observables;
    std::set<std::string> functions;
    bool usesTime = false;
    bool usesExpressionTime = false;
    bool usesDelay = false;
    bool hasLocal = false;
    bool hasTable = false;
};

void collectDependencies(const bng::compile::CompiledModel& model,
                         const bng::compile::ResolvedExpression& expression,
                         ExpressionDependencies& deps,
                         bool inTableCounter = false) {
    using Kind = bng::compile::ResolvedExpressionKind;
    if (expression.kind == Kind::BuiltinCall && expression.builtin.has_value() &&
        *expression.builtin == bng::compile::BuiltinFunction::Delay) {
        deps.usesDelay = true;
        // For zero-lag delay(expr, 0), the inner expression is lowered inline so
        // its live dependencies still apply; for positive lag, a delay slot is
        // used and live observable updates must not trigger immediate re-eval.
        if (expression.arguments.size() == 2) {
            double lagVal = 0.0;
            std::string ignored;
            if (NFinput::evaluateConstantNonNegativeDelay(
                    model, expression.arguments[1], lagVal, ignored) &&
                lagVal == 0.0) {
                collectDependencies(model, expression.arguments[0], deps, inTableCounter);
            }
        }
        return;
    }
    if (expression.kind == Kind::ParameterRef && expression.symbol.has_value()) {
        if (const auto* p = model.parameter(bng::compile::ParameterId::fromDenseIndex(
                expression.symbol->index))) deps.parameters.insert(p->name);
    } else if (expression.kind == Kind::ObservableRef && expression.symbol.has_value()) {
        if (const auto* o = model.observable(bng::compile::ObservableId::fromDenseIndex(
                expression.symbol->index))) deps.observables.insert(o->name);
    } else if (expression.kind == Kind::FunctionRef && expression.symbol.has_value()) {
        if (const auto* f = model.function(bng::compile::FunctionId::fromDenseIndex(
                expression.symbol->index))) deps.functions.insert(f->name);
    } else if (expression.kind == Kind::ReactantCountRef) {
        deps.functions.insert("reactant_" + std::to_string(expression.reactantIndex + 1));
    } else if (expression.kind == Kind::TimeRef ||
               (expression.kind == Kind::BuiltinCall && expression.builtin.has_value() &&
                *expression.builtin == bng::compile::BuiltinFunction::Time)) {
        deps.usesTime = true;
        if (!inTableCounter) deps.usesExpressionTime = true;
    } else if (expression.kind == Kind::LocalRef) {
        deps.hasLocal = true;
    } else if (expression.kind == Kind::TableFunction) {
        deps.hasTable = true;
    }
    const bool childInTable = inTableCounter || (expression.kind == Kind::TableFunction);
    for (const auto& child : expression.arguments) {
        collectDependencies(model, child, deps, childInTable);
    }
}

std::string replaceCompiledObservableNames(
    const std::string& expression,
    const std::map<std::string, std::string>& replacements) {
    if (replacements.empty()) return expression;
    std::string result;
    result.reserve(expression.size());
    std::size_t index = 0;
    while (index < expression.size()) {
        const unsigned char first = static_cast<unsigned char>(expression[index]);
        if (!std::isalpha(first) && expression[index] != '_') {
            result.push_back(expression[index++]);
            continue;
        }
        const std::size_t start = index++;
        while (index < expression.size()) {
            const unsigned char current = static_cast<unsigned char>(expression[index]);
            if (!std::isalnum(current) && expression[index] != '_') break;
            ++index;
        }
        const std::string token = expression.substr(start, index - start);
        const auto found = replacements.find(token);
        if (found == replacements.end()) {
            result.append(expression, start, index - start);
            continue;
        }
        std::size_t lookahead = index;
        while (lookahead < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[lookahead]))) ++lookahead;
        if (lookahead < expression.size() && expression[lookahead] == '(') {
            std::size_t close = lookahead + 1;
            while (close < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[close]))) ++close;
            if (close < expression.size() && expression[close] == ')') {
                result += found->second;
                result += "()";
                index = close + 1;
                continue;
            }
        }
        result += found->second;
    }
    return result;
}



bool isReactantCountName(const std::string& name) {
    return name.size() == 10 && name.compare(0, 9, "reactant_") == 0 &&
           name.back() >= '1' && name.back() <= '9';
}

void collectTableFunctions(const bng::compile::ResolvedExpression& expression,
                           std::vector<const bng::compile::ResolvedExpression*>& tables) {
    if (expression.kind == bng::compile::ResolvedExpressionKind::TableFunction)
        tables.push_back(&expression);
    for (const auto& child : expression.arguments) collectTableFunctions(child, tables);
}

std::string resolveTfunPath(const std::string& filePath,
                            const std::filesystem::path& sourcePath) {
    const std::filesystem::path path(filePath);
    if (path.is_absolute() || sourcePath.empty()) return path.string();
    return (sourcePath.parent_path() / path).lexically_normal().string();
}

bool configureTableFunction(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& table,
    const std::filesystem::path& sourcePath,
    NFcore::System* system,
    NFcore::GlobalFunction* global,
    NFcore::CompositeFunction* composite,
    NFcore::LocalFunction* local,
    std::string& diagnostic) {
    using Kind = bng::compile::ResolvedExpressionKind;
    if (table.kind != Kind::TableFunction || table.arguments.size() != 1) {
        diagnostic = "malformed TFUN metadata";
        return false;
    }
    const bool fileBacked = !table.tableFile.empty();
    if (!fileBacked && (table.tableX.empty() || table.tableX.size() != table.tableY.size())) {
        diagnostic = "inline TFUN has empty or mismatched data columns";
        return false;
    }
    if (fileBacked && (!table.tableX.empty() || !table.tableY.empty())) {
        diagnostic = "file-backed TFUN cannot also contain inline data";
        return false;
    }
    const auto configureTarget = [&]() {
        try {
            if (global != nullptr) {
                if (fileBacked) global->enableFileDependency(resolveTfunPath(table.tableFile, sourcePath), table.tableMethod);
                else global->enableInlineDependency(table.tableX, table.tableY, table.tableMethod);
                global->setCtrName("__TFUN_VAL__");
            } else if (composite != nullptr) {
                if (fileBacked) composite->enableFileDependency(resolveTfunPath(table.tableFile, sourcePath), table.tableMethod);
                else composite->enableInlineDependency(table.tableX, table.tableY, table.tableMethod);
                composite->setCtrName("__TFUN_VAL__");
            } else if (local != nullptr) {
                if (fileBacked) local->enableFileDependency(resolveTfunPath(table.tableFile, sourcePath), table.tableMethod);
                else local->enableInlineDependency(table.tableX, table.tableY, table.tableMethod);
                local->setCtrName("__TFUN_VAL__");
            } else {
                diagnostic = "TFUN has no target function object";
                return false;
            }
        } catch (const std::exception& error) {
            diagnostic = "could not configure TFUN: " + std::string(error.what());
            return false;
        }
        return true;
    };

    const auto& counter = table.arguments.front();
    const bool counterIsTime =
        counter.kind == Kind::TimeRef ||
        (counter.kind == Kind::BuiltinCall && counter.builtin.has_value() &&
         *counter.builtin == bng::compile::BuiltinFunction::Time &&
         counter.arguments.empty());
    if (counterIsTime) {
        if (!configureTarget()) return false;
        if (global) global->setCounterFromTime(system);
        else if (composite) composite->setCounterFromTime(system);
        else local->setCounterFromTime(system);
        system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/true);
        const auto& tfunXs = global != nullptr
                                 ? global->getTfunXs()
                                 : (composite != nullptr ? composite->getTfunXs()
                                                         : local->getTfunXs());
        const std::string funcName = global != nullptr
                                         ? global->getName()
                                         : (composite != nullptr ? composite->getName()
                                                                 : local->getName());
        system->addTimeTable(funcName, tfunXs, table.tableMethod == "linear");
        return true;
    }
    if (counter.kind == Kind::ParameterRef && counter.symbol.has_value()) {
        const auto* parameter = model.parameter(
            bng::compile::ParameterId::fromDenseIndex(counter.symbol->index));
        if (parameter == nullptr || !configureTarget()) return false;
        if (global) global->setCounterFromParameter(system, parameter->name);
        else if (composite) composite->setCounterFromParameter(system, parameter->name);
        else local->setCounterFromParameter(system, parameter->name);
        return true;
    }
    if (counter.kind == Kind::ObservableRef && counter.symbol.has_value()) {
        const auto* observableDecl = model.observable(
            bng::compile::ObservableId::fromDenseIndex(counter.symbol->index));
        auto* observable = observableDecl == nullptr ? nullptr
                                                     : system->getObservableByName(observableDecl->name);
        if (counter.arguments.empty()) {
            if (observable == nullptr || !configureTarget()) {
                diagnostic = "TFUN observable counter is not registered";
                return false;
            }
            if (global) observable->addReferenceToGlobalFunction(global);
            if (composite) observable->addReferenceToCompositeFunction(composite);
            if (local) local->setCounterFromObservable(observable);
            return true;
        }
        if (counter.arguments.size() == 1 &&
            counter.arguments.front().kind == Kind::LocalRef) {
            if (observable == nullptr || !configureTarget()) {
                diagnostic = "TFUN local observable counter is not registered";
                return false;
            }
            const std::string& argName = counter.arguments.front().localName;
            if (local != nullptr && argName == local->getArgName(0)) {
                if (!local->setCounterFromLocalObservable(observableDecl->name, 0)) {
                    diagnostic = "TFUN local observable counter could not bind to local scope";
                    return false;
                }
                return true;
            }
            if (composite != nullptr) {
                int scopeIdx = -1;
                for (int a = 0; a < composite->getNumOfArgs(); ++a) {
                    if (composite->getArgName(a) == argName) {
                        scopeIdx = a;
                        break;
                    }
                }
                if (scopeIdx < 0) {
                    diagnostic = "TFUN local observable counter argument '" + argName +
                                 "' does not match composite function parameters";
                    return false;
                }
                const std::string wrapperPrefix =
                    "__bng3_local_obs_" + composite->getName() + "_" + observableDecl->name;
                std::string wrapperName;
                for (int fi = 0; fi < composite->getNumOfFunctions(); ++fi) {
                    const std::string candidate = composite->getFunctionName(fi);
                    if (candidate.rfind(wrapperPrefix, 0) == 0 &&
                        system->getLocalFunctionByName(candidate) != nullptr) {
                        wrapperName = candidate;
                        break;
                    }
                }
                if (wrapperName.empty()) {
                    diagnostic = "TFUN local observable wrapper function was not registered on composite '" +
                                 composite->getName() + "'";
                    return false;
                }
                composite->setCounterFromLocalFunction(wrapperName, scopeIdx);
                return true;
            }
        }
        diagnostic = "TFUN local observable counter requires a declared local argument";
        return false;
    }
    if (counter.kind == Kind::FunctionRef && counter.symbol.has_value() &&
        counter.arguments.empty() && composite != nullptr) {
        const auto* functionDecl = model.function(
            bng::compile::FunctionId::fromDenseIndex(counter.symbol->index));
        auto* function = functionDecl == nullptr ? nullptr
                                                 : system->getGlobalFunctionByName(functionDecl->name);
        if (function == nullptr || !configureTarget()) {
            diagnostic = "TFUN function counter is not a registered base global";
            return false;
        }
        composite->addFunctionPointer(function);
        system->addFunctionReference(composite->getName(), functionDecl->name);
        return true;
    }
    diagnostic = "unsupported TFUN counter in compiled expression";
    return false;
}

struct LiveCompiledExprNode {
    bng::compile::ResolvedExpressionKind kind = bng::compile::ResolvedExpressionKind::Unresolved;
    double numberValue = 0.0;
    std::string paramName;
    bng::compile::UnaryOp unaryOp = bng::compile::UnaryOp::Unknown;
    bng::compile::BinaryOp binaryOp = bng::compile::BinaryOp::Unknown;
    bng::compile::BuiltinFunction builtin = bng::compile::BuiltinFunction::Unknown;
    std::vector<std::shared_ptr<LiveCompiledExprNode>> children;

    double eval(const std::map<std::string, double>& params) const {
        using Kind = bng::compile::ResolvedExpressionKind;
        using UOp = bng::compile::UnaryOp;
        using BOp = bng::compile::BinaryOp;
        using Fn = bng::compile::BuiltinFunction;
        const auto isTruthy = [](double v) -> bool {
            return v != 0.0 && !std::isnan(v);
        };
        switch (kind) {
        case Kind::Number:
            return numberValue;
        case Kind::ParameterRef: {
            const auto it = params.find(paramName);
            return it == params.end() ? std::numeric_limits<double>::quiet_NaN() : it->second;
        }
        case Kind::Unary: {
            if (children.size() != 1) return std::numeric_limits<double>::quiet_NaN();
            const double v = children[0]->eval(params);
            switch (unaryOp) {
            case UOp::Plus: return v;
            case UOp::Negate: return -v;
            case UOp::LogicalNot: return isTruthy(v) ? 0.0 : 1.0;
            default: return std::numeric_limits<double>::quiet_NaN();
            }
        }
        case Kind::Binary: {
            if (children.size() != 2) return std::numeric_limits<double>::quiet_NaN();
            const double a = children[0]->eval(params);
            if (binaryOp == BOp::LogicalAnd) {
                if (!isTruthy(a)) return 0.0;
                return isTruthy(children[1]->eval(params)) ? 1.0 : 0.0;
            }
            if (binaryOp == BOp::LogicalOr) {
                if (isTruthy(a)) return 1.0;
                return isTruthy(children[1]->eval(params)) ? 1.0 : 0.0;
            }
            const double b = children[1]->eval(params);
            switch (binaryOp) {
            case BOp::Add: return a + b;
            case BOp::Subtract: return a - b;
            case BOp::Multiply: return a * b;
            case BOp::Divide: return a / b;
            case BOp::Modulo: return b == 0.0 ? std::numeric_limits<double>::quiet_NaN() : std::fmod(a, b);
            case BOp::Power: return std::pow(a, b);
            case BOp::Less: return a < b ? 1.0 : 0.0;
            case BOp::LessEqual: return a <= b ? 1.0 : 0.0;
            case BOp::Greater: return a > b ? 1.0 : 0.0;
            case BOp::GreaterEqual: return a >= b ? 1.0 : 0.0;
            case BOp::Equal: return a == b ? 1.0 : 0.0;
            case BOp::NotEqual: return a != b ? 1.0 : 0.0;
            case BOp::LogicalAnd:
            case BOp::LogicalOr:
                return std::numeric_limits<double>::quiet_NaN();
            case BOp::LogicalXor: return (isTruthy(a) != isTruthy(b)) ? 1.0 : 0.0;
            default: return std::numeric_limits<double>::quiet_NaN();
            }
        }
        case Kind::BuiltinCall: {
            if (builtin == Fn::If) {
                if (children.size() != 3) return std::numeric_limits<double>::quiet_NaN();
                return isTruthy(children[0]->eval(params))
                    ? children[1]->eval(params)
                    : children[2]->eval(params);
            }
            std::vector<double> args;
            args.reserve(children.size());
            for (const auto& c : children) args.push_back(c->eval(params));
            switch (builtin) {
            case Fn::Abs: return args.size() == 1 ? std::fabs(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Acos: return args.size() == 1 ? std::acos(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Acosh: return args.size() == 1 ? std::acosh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Asin: return args.size() == 1 ? std::asin(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Asinh: return args.size() == 1 ? std::asinh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Atan: return args.size() == 1 ? std::atan(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Atanh: return args.size() == 1 ? std::atanh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Ceil: return args.size() == 1 ? std::ceil(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Cos: return args.size() == 1 ? std::cos(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Cosh: return args.size() == 1 ? std::cosh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Exp: return args.size() == 1 ? std::exp(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Factorial: return args.size() == 1 ? bng::compile::evaluateFactorial(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Floor: return args.size() == 1 ? std::floor(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::MRatio:
                return args.size() == 3
                    ? bng::compile::evaluateMratio(args[0], args[1], args[2])
                    : std::numeric_limits<double>::quiet_NaN();
            case Fn::PiecewiseUndefined:
                throw std::runtime_error(bng::compile::piecewiseUndefinedMessage());
            case Fn::Quotient:
                return args.size() == 2
                    ? bng::compile::evaluateQuotient(args[0], args[1])
                    : std::numeric_limits<double>::quiet_NaN();
            case Fn::Rem:
                return args.size() == 2
                    ? bng::compile::evaluateRemainder(args[0], args[1])
                    : std::numeric_limits<double>::quiet_NaN();
            case Fn::Ln: return args.size() == 1 ? std::log(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Log10: return args.size() == 1 ? std::log10(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Log2: return args.size() == 1 ? std::log2(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Rint: return args.size() == 1 ? bng::compile::evaluateRintHalfUp(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Sin: return args.size() == 1 ? std::sin(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Sinh: return args.size() == 1 ? std::sinh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Sqrt: return args.size() == 1 ? std::sqrt(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Tan: return args.size() == 1 ? std::tan(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Tanh: return args.size() == 1 ? std::tanh(args[0]) : std::numeric_limits<double>::quiet_NaN();
            case Fn::Min: {
                if (args.empty()) return std::numeric_limits<double>::quiet_NaN();
                double result = args.front();
                for (double v : args) {
                    if (std::isnan(result) || std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
                    result = std::min(result, v);
                }
                return result;
            }
            case Fn::Max: {
                if (args.empty()) return std::numeric_limits<double>::quiet_NaN();
                double result = args.front();
                for (double v : args) {
                    if (std::isnan(result) || std::isnan(v)) return std::numeric_limits<double>::quiet_NaN();
                    result = std::max(result, v);
                }
                return result;
            }
            case Fn::Sum: {
                double s = 0.0;
                for (double v : args) s += v;
                return s;
            }
            case Fn::Avg: {
                if (args.empty()) return std::numeric_limits<double>::quiet_NaN();
                double s = 0.0;
                for (double v : args) s += v;
                return s / static_cast<double>(args.size());
            }
            case Fn::If:
                return std::numeric_limits<double>::quiet_NaN();
            case Fn::E: return 2.71828182845904523536;
            case Fn::Pi: return 3.14159265358979323846;
            default: return std::numeric_limits<double>::quiet_NaN();
            }
        }
        default:
            return std::numeric_limits<double>::quiet_NaN();
        }
    }
};

std::shared_ptr<LiveCompiledExprNode> buildLiveCompiledNode(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& expr,
    std::unordered_set<std::size_t>& activeFunctions,
    bool& hasParamRef) {
    using Kind = bng::compile::ResolvedExpressionKind;
    auto node = std::make_shared<LiveCompiledExprNode>();
    node->kind = expr.kind;
    switch (expr.kind) {
    case Kind::Number:
        if (!std::isfinite(expr.numberValue)) return nullptr;
        node->numberValue = expr.numberValue;
        return node;
    case Kind::ParameterRef: {
        if (!expr.symbol.has_value()) return nullptr;
        const auto* p = model.parameter(
            bng::compile::ParameterId::fromDenseIndex(expr.symbol->index));
        if (p == nullptr) return nullptr;
        node->paramName = p->name;
        hasParamRef = true;
        return node;
    }
    case Kind::FunctionRef: {
        if (!expr.symbol.has_value() || !expr.arguments.empty()) return nullptr;
        const auto* f = model.function(
            bng::compile::FunctionId::fromDenseIndex(expr.symbol->index));
        if (f == nullptr || !activeFunctions.insert(expr.symbol->index).second) return nullptr;
        auto inner = buildLiveCompiledNode(model, f->expression, activeFunctions, hasParamRef);
        activeFunctions.erase(expr.symbol->index);
        return inner;
    }
    case Kind::Unary:
        if (!expr.unaryOp.has_value() || expr.arguments.size() != 1) return nullptr;
        node->unaryOp = *expr.unaryOp;
        if (auto c = buildLiveCompiledNode(model, expr.arguments[0], activeFunctions, hasParamRef)) {
            node->children.push_back(std::move(c));
            return node;
        }
        return nullptr;
    case Kind::Binary:
        if (!expr.binaryOp.has_value() || expr.arguments.size() != 2) return nullptr;
        node->binaryOp = *expr.binaryOp;
        for (const auto& arg : expr.arguments) {
            auto c = buildLiveCompiledNode(model, arg, activeFunctions, hasParamRef);
            if (!c) return nullptr;
            node->children.push_back(std::move(c));
        }
        return node;
    case Kind::BuiltinCall:
        if (!expr.builtin.has_value()) return nullptr;
        node->builtin = *expr.builtin;
        for (const auto& arg : expr.arguments) {
            auto c = buildLiveCompiledNode(model, arg, activeFunctions, hasParamRef);
            if (!c) return nullptr;
            node->children.push_back(std::move(c));
        }
        return node;
    default:
        return nullptr;
    }
}

} // namespace

bool evaluateConstantNonNegativeDelay(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& tauExpression,
    double& outValue,
    std::string& diagnostic,
    std::unordered_map<std::string, bng::compile::ResolvedExpression>* outHelperFuncs) {
    using Kind = bng::compile::ResolvedExpressionKind;
    using Fn = bng::compile::BuiltinFunction;
    std::unordered_set<std::size_t> activeFunctions;
    std::unordered_map<std::string, bng::compile::ResolvedExpression> helperFuncs;

    const auto checkConst = [&](const auto& self,
                                const bng::compile::ResolvedExpression& expr) -> bool {
        switch (expr.kind) {
        case Kind::Number:
            if (!std::isfinite(expr.numberValue)) {
                diagnostic = "delay duration must be finite and nonnegative";
                return false;
            }
            return true;
        case Kind::ParameterRef:
            if (!expr.symbol.has_value()) {
                diagnostic = "delay duration has unresolved parameter reference";
                return false;
            }
            return true;
        case Kind::ObservableRef:
        case Kind::TimeRef:
        case Kind::LocalRef:
        case Kind::ReactantCountRef:
        case Kind::TableFunction:
            diagnostic = "state- or time-dependent delay duration is not supported by NFsim";
            return false;
        case Kind::FunctionRef: {
            if (!expr.symbol.has_value() || !expr.arguments.empty()) {
                diagnostic = "state- or local-dependent delay duration is not supported by NFsim";
                return false;
            }
            const auto* fn = model.function(
                bng::compile::FunctionId::fromDenseIndex(expr.symbol->index));
            if (fn == nullptr || !activeFunctions.insert(expr.symbol->index).second) {
                diagnostic = "invalid or cyclic function in delay duration";
                return false;
            }
            const bool ok = self(self, fn->expression);
            activeFunctions.erase(expr.symbol->index);
            if (ok) helperFuncs.emplace(fn->name, fn->expression);
            return ok;
        }
        case Kind::Unary:
        case Kind::Binary:
            for (const auto& arg : expr.arguments) {
                if (!self(self, arg)) return false;
            }
            return true;
        case Kind::BuiltinCall:
            if (!expr.builtin.has_value()) {
                diagnostic = "unknown builtin in delay duration";
                return false;
            }
            if (*expr.builtin == Fn::Time || *expr.builtin == Fn::Delay ||
                *expr.builtin == Fn::TableFunction) {
                diagnostic = "state- or time-dependent delay duration is not supported by NFsim";
                return false;
            }
            for (const auto& arg : expr.arguments) {
                if (!self(self, arg)) return false;
            }
            return true;
        case Kind::Unresolved:
            diagnostic = "unresolved symbol in delay duration";
            return false;
        }
        return false;
    };

    if (!checkConst(checkConst, tauExpression)) {
        return false;
    }

    bng::compile::RateEvaluationContext ctx;
    ctx.resolveParameter = [&](std::size_t idx, const std::string& pName) -> double {
        if (const auto* p = model.parameter(bng::compile::ParameterId::fromDenseIndex(idx))) {
            if (p->constantValue.has_value()) return *p->constantValue;
        }
        for (const auto& p : model.parameters()) {
            if (p.name == pName && p.constantValue.has_value()) return *p.constantValue;
        }
        throw std::runtime_error("Unresolved parameter '" + pName + "' in delay duration");
    };
    ctx.resolveFunction = [&](const std::string& fnName, const std::vector<double>&) -> double {
        return helperFuncs.at(fnName).evaluate(ctx);
    };
    ctx.resolveIdentifier = [&](const std::string& id) -> double {
        return ctx.resolveParameter(static_cast<std::size_t>(-1), id);
    };
    double val = 0.0;
    try {
        val = tauExpression.evaluate(ctx);
    } catch (const std::exception& e) {
        diagnostic = e.what();
        return false;
    }
    if (!std::isfinite(val) || val < 0.0) {
        diagnostic = "delay duration must be finite and nonnegative";
        return false;
    }
    if (outHelperFuncs != nullptr) {
        for (const auto& entry : helperFuncs) {
            outHelperFuncs->emplace(entry.first, entry.second);
        }
    }
    outValue = val;
    return true;
}

bool registerCompiledDelayCall(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& delayCall,
    NFcore::System* system,
    std::string& outSlotName,
    bool& outIsZeroLag,
    std::string& diagnostic) {
    using Kind = bng::compile::ResolvedExpressionKind;
    using Fn = bng::compile::BuiltinFunction;
    outIsZeroLag = false;
    if (delayCall.arguments.size() != 2) {
        diagnostic = "delay(expr, tau) expects exactly 2 arguments";
        return false;
    }
    std::unordered_map<std::string, bng::compile::ResolvedExpression> helperFuncs;
    double lag = 0.0;
    if (!evaluateConstantNonNegativeDelay(
            model, delayCall.arguments[1], lag, diagnostic, &helperFuncs)) {
        return false;
    }

    // Validate inner expression has no local refs, reactant counts, tables, time, or nested delays,
    // and collect tracked observables + helper functions.
    std::unordered_map<std::size_t, std::size_t> obsIndexToTracked;
    std::unordered_set<std::size_t> activeFunctions;

    const auto inspectInner = [&](const auto& self,
                                  const bng::compile::ResolvedExpression& expr) -> bool {
        switch (expr.kind) {
        case Kind::Number:
        case Kind::ParameterRef:
            return true;
        case Kind::TimeRef:
            diagnostic = "time inside delay(expr, tau) is not supported by NFsim";
            return false;
        case Kind::LocalRef:
            diagnostic = "local function argument delay(expr, tau) is not supported by NFsim";
            return false;
        case Kind::ReactantCountRef:
        case Kind::TableFunction:
            diagnostic = "unsupported construct inside delay(expr, tau) in NFsim";
            return false;
        case Kind::ObservableRef: {
            if (!expr.symbol.has_value()) {
                diagnostic = "unresolved observable in delay(expr, tau)";
                return false;
            }
            if (!expr.arguments.empty()) {
                diagnostic = "local function argument delay(expr, tau) is not supported by NFsim";
                return false;
            }
            const auto* obs = model.observable(
                bng::compile::ObservableId::fromDenseIndex(expr.symbol->index));
            if (obs == nullptr) {
                diagnostic = "unknown observable in delay(expr, tau)";
                return false;
            }
            if (lag > 0.0 && system != nullptr) {
                const std::size_t trackedIdx = system->trackObservableForDelay(obs->name);
                obsIndexToTracked.emplace(expr.symbol->index, trackedIdx);
            }
            return true;
        }
        case Kind::FunctionRef: {
            if (!expr.symbol.has_value() || !expr.arguments.empty()) {
                diagnostic = "local function argument delay(expr, tau) is not supported by NFsim";
                return false;
            }
            const auto* fn = model.function(
                bng::compile::FunctionId::fromDenseIndex(expr.symbol->index));
            if (fn == nullptr || !activeFunctions.insert(expr.symbol->index).second) {
                diagnostic = "invalid or cyclic function in delay(expr, tau)";
                return false;
            }
            const bool ok = self(self, fn->expression);
            activeFunctions.erase(expr.symbol->index);
            if (ok) helperFuncs.emplace(fn->name, fn->expression);
            return ok;
        }
        case Kind::Unary:
        case Kind::Binary:
            for (const auto& arg : expr.arguments) {
                if (!self(self, arg)) return false;
            }
            return true;
        case Kind::BuiltinCall:
            if (!expr.builtin.has_value()) {
                diagnostic = "unknown builtin in delay(expr, tau)";
                return false;
            }
            if (*expr.builtin == Fn::Time || *expr.builtin == Fn::Delay ||
                *expr.builtin == Fn::TableFunction) {
                diagnostic = "time, nested delay(), or tfun() inside delay(expr, tau) is not supported by NFsim";
                return false;
            }
            for (const auto& arg : expr.arguments) {
                if (!self(self, arg)) return false;
            }
            return true;
        case Kind::Unresolved:
            diagnostic = "unresolved symbol in delay(expr, tau)";
            return false;
        }
        return false;
    };

    if (!inspectInner(inspectInner, delayCall.arguments[0])) {
        return false;
    }

    if (lag == 0.0) {
        outIsZeroLag = true;
        return true;
    }
    if (system == nullptr) {
        diagnostic = "delay(expr, tau) requires an active NFsim System";
        return false;
    }
    outSlotName = system->registerDelaySlot(
        lag, delayCall.arguments[0], std::move(obsIndexToTracked),
        std::move(helperFuncs), delayCall.arguments[1]);
    return true;
}

std::function<double(const std::map<std::string, double>&)>
makeLiveCompiledParamEvaluator(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& expression) {
    std::unordered_set<std::size_t> activeFunctions;
    bool hasParamRef = false;
    auto root = buildLiveCompiledNode(model, expression, activeFunctions, hasParamRef);
    if (!root || !hasParamRef) return {};
    return [root](const std::map<std::string, double>& params) -> double {
        return root->eval(params);
    };
}

std::function<double()>
makeLiveCompiledSystemEvaluator(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& expression,
    NFcore::System* system) {
    if (system == nullptr) return {};
    auto paramEval = makeLiveCompiledParamEvaluator(model, expression);
    if (!paramEval) return {};
    return [system, paramEval = std::move(paramEval)]() -> double {
        return paramEval(system->getParameterMap());
    };
}

bool configureTableFunctionFromCompiled(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& table,
    const std::filesystem::path& sourcePath,
    NFcore::System* system,
    NFcore::GlobalFunction* global,
    NFcore::CompositeFunction* composite,
    NFcore::LocalFunction* local,
    std::string& diagnostic) {
    return configureTableFunction(
        model, table, sourcePath, system, global, composite, local, diagnostic);
}

bool addOptionsFromCompiled(const bng::compile::CompiledModel& model,
                            NFcore::System* system, bool verbose) {
    if (system == nullptr) return false;
    std::string error;
    const auto resolved = bng::compile::resolveNumberPerQuantityUnit(model, &error);
    if (!error.empty()) {
        std::cerr << "[nfsim/compiled] " << error << "\n";
        return false;
    }
    if (!resolved.has_value()) return true;
    system->setNumberPerQuantityUnit(*resolved);
    if (verbose) std::cerr << "[nfsim/compiled] NumberPerQuantityUnit = " << *resolved << "\n";
    return true;
}

bool addParametersFromCompiled(const bng::compile::CompiledModel& model,
                               NFcore::System* system,
                               std::map<std::string, double>& parameters,
                               bool verbose) {
    if (system == nullptr) return false;
    for (const auto& parameter : model.parameters()) {
        if (!parameter.constantValue.has_value() || !std::isfinite(*parameter.constantValue)) {
            std::cerr << "[nfsim/compiled] parameter '" << parameter.name
                      << "' is not compile-time evaluated\n";
            return false;
        }
        parameters[parameter.name] = *parameter.constantValue;
        system->addParameter(parameter.name, *parameter.constantValue);
        if (auto derivedEval = makeLiveCompiledParamEvaluator(model, parameter.expression)) {
            system->addDerivedParameter(parameter.name, std::move(derivedEval));
        }
        if (verbose) std::cerr << "[nfsim/compiled] parameter " << parameter.name
                               << " = " << *parameter.constantValue << "\n";
    }
    return true;
}

bool addCompartmentsFromCompiled(const bng::compile::CompiledModel& model,
                                 NFcore::System* system, bool verbose) {
    if (system == nullptr) return false;
    std::unordered_set<std::string> seen;
    for (const auto& compartment : model.compartments()) {
        if (compartment.name.empty() || !seen.insert(compartment.name).second ||
            system->getCompartment(compartment.name) != nullptr) return false;
        auto* runtimeCompartment = new NFcore::Compartment(
            compartment.name, compartment.dimension, compartment.volume);
        system->addCompartment(runtimeCompartment);
        if (!compartment.volumeParameterName.empty() &&
            (!system->hasParameter(compartment.volumeParameterName) ||
             !system->setCompartmentSizeParameter(
                 compartment.name, compartment.volumeParameterName))) {
            std::cerr << "[nfsim/compiled] compartment '" << compartment.name
                      << "' refers to unknown size parameter '"
                      << compartment.volumeParameterName << "'\n";
            return false;
        }
        if (compartment.volumeExpression.has_value()) {
            runtimeCompartment->setSizeExpression(
                makeCompartmentSizeExpression(*compartment.volumeExpression));
        }
        if (compartment.volumeTimeDependent) {
            // NFsim has no time-dependent volume support; mark the size dynamic
            // so wildcard placement proofs fail closed rather than treating the
            // load-time snapshot as static.
            runtimeCompartment->setSizeDynamic(true);
        }
        if (verbose) std::cerr << "[nfsim/compiled] compartment " << compartment.name << "\n";
    }
    for (const auto& compartment : model.compartments()) {
        if (!compartment.parent.has_value()) continue;
        const auto* parentDecl = model.compartment(*compartment.parent);
        auto* child = system->getCompartment(compartment.name);
        auto* parent = parentDecl == nullptr ? nullptr : system->getCompartment(parentDecl->name);
        if (child == nullptr || parent == nullptr) return false;
        child->setParent(parent);
    }
    for (const auto& compartment : model.compartments()) {
        auto* current = system->getCompartment(compartment.name);
        std::unordered_set<NFcore::Compartment*> visited;
        while (current != nullptr) {
            if (!visited.insert(current).second) {
                std::cerr << "[nfsim/compiled] cyclic compartment parent hierarchy involving '"
                          << current->getId() << "'\n";
                return false;
            }
            current = current->getParent();
        }
    }
    return true;
}

bool addMoleculeTypesFromCompiled(const bng::compile::CompiledModel& model,
                                  NFcore::System* system,
                                  std::map<std::string, int>& allowedStates,
                                  bool verbose) {
    if (system == nullptr) return false;
    try {
        std::vector<const bng::compile::CompiledMoleculeType*> moleculeTypes;
        for (const auto& type : model.moleculeTypes()) moleculeTypes.push_back(&type);
        std::sort(moleculeTypes.begin(), moleculeTypes.end(), [](const auto* a, const auto* b) {
            return a->name < b->name;
        });

        for (const auto* type : moleculeTypes) {
            const auto& typeName = type->name;
            if (typeName.empty()) return false;
            if (lowerCase(typeName) == "null") continue;
            for (int i = 0; i < system->getNumOfMoleculeTypes(); ++i)
                if (system->getMoleculeType(i)->getName() == typeName) return false;
            if (type->population && !type->components.empty()) return false;

            std::vector<std::string> componentNames;
            std::vector<std::string> defaultStates;
            std::vector<std::vector<std::string>> possibleStates;
            std::vector<std::vector<std::string>> equivalentComponents;
            std::vector<bool> integerComponents;
            std::vector<std::size_t> firstSymmetricSites;

            for (const auto& component : type->components) {
                if (component.name.empty()) return false;
                std::string componentName = component.name;
                auto duplicate = std::find(componentNames.begin(), componentNames.end(), componentName);
                if (duplicate != componentNames.end()) {
                    const auto duplicateIndex = static_cast<std::size_t>(std::distance(componentNames.begin(), duplicate));
                    if (std::find(firstSymmetricSites.begin(), firstSymmetricSites.end(), duplicateIndex) == firstSymmetricSites.end())
                        firstSymmetricSites.push_back(duplicateIndex);
                    std::string renamed = componentName + "2";
                    auto equivalent = std::find_if(equivalentComponents.begin(), equivalentComponents.end(),
                        [&](const auto& group) { return !group.empty() && group.front() == componentName + "1"; });
                    if (equivalent != equivalentComponents.end()) {
                        renamed = componentName + std::to_string(equivalent->size() + 1);
                        equivalent->push_back(renamed);
                    } else {
                        equivalentComponents.push_back({componentName + "1", renamed});
                    }
                    componentName = std::move(renamed);
                }
                componentNames.push_back(componentName);

                std::vector<std::string> states;
                bool hasStringState = false, hasIntegerState = false, hasPlusMinusState = false,
                     hasNegativeInteger = false;
                int maximumState = -1;
                for (const auto& state : component.stateNames) {
                    if (state == "?") continue;
                    int integerValue = 0;
                    if (parseIntegerState(state, integerValue)) {
                        hasIntegerState = true;
                        hasNegativeInteger = hasNegativeInteger || integerValue < 0;
                        maximumState = std::max(maximumState, integerValue);
                    } else if (state == "PLUS" || state == "MINUS") {
                        hasPlusMinusState = true;
                    } else {
                        hasStringState = true;
                    }
                }
                bool integerComponent = false;
                if (hasIntegerState && !hasStringState) {
                    if (hasNegativeInteger || maximumState < 0 || maximumState > 10000) return false;
                    integerComponent = true;
                    for (int value = 0; value <= maximumState; ++value) states.push_back(std::to_string(value));
                } else if (hasStringState) {
                    (void)hasPlusMinusState;
                    for (const auto& state : component.stateNames)
                        if (state != "?" && std::find(states.begin(), states.end(), state) == states.end())
                            states.push_back(state);
                }
                integerComponents.push_back(integerComponent);
                defaultStates.push_back(states.empty() ? std::string{} : states.front());
                possibleStates.push_back(std::move(states));
            }

            for (const auto index : firstSymmetricSites) componentNames[index] += "1";
            for (std::size_t i = 0; i < componentNames.size(); ++i)
                for (std::size_t state = 0; state < possibleStates[i].size(); ++state)
                    allowedStates[typeName + "_" + componentNames[i] + "_" + possibleStates[i][state]] = static_cast<int>(state);

            auto* nfType = new NFcore::MoleculeType(typeName, componentNames, defaultStates,
                                                    possibleStates, integerComponents,
                                                    type->population, system);
            nfType->addEquivalentComponents(equivalentComponents);
            if (verbose) std::cerr << "[nfsim/compiled] molecule type " << typeName << "\n";
        }
        return true;
    } catch (const std::exception& error) {
        std::cerr << "[nfsim/compiled] molecule type construction failed: " << error.what() << "\n";
        return false;
    }
}



namespace {

std::pair<std::size_t, std::size_t> countPatternDescriptorAutomorphisms(
    const bng::compile::PatternDescriptor& pattern) {
    const auto& mols = pattern.molecules();
    const std::size_t nMols = mols.size();
    if (nMols == 0) return {0, 0};

    // Build per-(mol, site) bond partner lists from exact bond groups.
    struct SitePos {
        std::size_t mol = 0;
        std::size_t site = 0;
    };
    std::map<std::uint64_t, std::vector<SitePos>> bondGroups;
    for (std::size_t m = 0; m < nMols; ++m) {
        for (std::size_t s = 0; s < mols[m].sites.size(); ++s) {
            const auto& site = mols[m].sites[s];
            if (!site.bondConstraints.empty()) {
                for (const auto& bc : site.bondConstraints) {
                    if (bc.kind == bng::compile::BondConstraintKind::Exact &&
                        bc.group.value != 0) {
                        bondGroups[bc.group.value].push_back({m, s});
                    }
                }
            } else if (site.bondKind == bng::compile::BondConstraintKind::Exact &&
                       site.bondGroup.value != 0) {
                bondGroups[site.bondGroup.value].push_back({m, s});
            }
        }
    }

    std::vector<std::vector<std::vector<SitePos>>> adj(nMols);
    for (std::size_t m = 0; m < nMols; ++m) {
        adj[m].resize(mols[m].sites.size());
    }
    for (const auto& [group, endpoints] : bondGroups) {
        (void)group;
        if (endpoints.size() == 2) {
            adj[endpoints[0].mol][endpoints[0].site].push_back(endpoints[1]);
            adj[endpoints[1].mol][endpoints[1].site].push_back(endpoints[0]);
        }
    }

    auto molCompatible = [&](std::size_t a, std::size_t b) {
        const auto& ma = mols[a];
        const auto& mb = mols[b];
        return ma.moleculeTypeId == mb.moleculeTypeId &&
               ma.moleculeType == mb.moleculeType &&
               ma.compartment == mb.compartment &&
               ma.compartmentId == mb.compartmentId &&
               ma.sites.size() == mb.sites.size();
    };

    auto siteCompatible = [&](std::size_t ma, std::size_t sa,
                              std::size_t mb, std::size_t sb) {
        const auto& a = mols[ma].sites[sa];
        const auto& b = mols[mb].sites[sb];
        if (a.componentName != b.componentName ||
            a.stateConstraint != b.stateConstraint ||
            a.bondKind != b.bondKind ||
            adj[ma][sa].size() != adj[mb][sb].size()) {
            return false;
        }
        return true;
    };

    std::vector<std::size_t> molPerm(nMols, nMols);
    std::vector<bool> molUsed(nMols, false);
    std::vector<std::vector<std::size_t>> sitePerm(nMols);
    std::vector<std::vector<bool>> siteUsed(nMols);
    for (std::size_t m = 0; m < nMols; ++m) {
        sitePerm[m].assign(mols[m].sites.size(), mols[m].sites.size());
        siteUsed[m].assign(mols[m].sites.size(), false);
    }

    std::size_t count = 0;
    std::size_t rootStabCount = 0;

    std::function<void(std::size_t, std::size_t)> searchSites =
        [&](std::size_t m, std::size_t s) {
            while (m < nMols && s >= mols[m].sites.size()) {
                ++m;
                s = 0;
            }
            if (m == nMols) {
                ++count;
                if (molPerm[0] == 0) ++rootStabCount;
                return;
            }
            const std::size_t tm = molPerm[m];
            const std::size_t nSites = mols[m].sites.size();
            for (std::size_t ts = 0; ts < nSites; ++ts) {
                if (siteUsed[tm][ts]) continue;
                if (!siteCompatible(m, s, tm, ts)) continue;

                // Check bonds to already-assigned sites.
                bool bondsOk = true;
                for (const auto& nb : adj[m][s]) {
                    if (nb.mol < m || (nb.mol == m && nb.site < s)) {
                        const std::size_t mappedNbMol = molPerm[nb.mol];
                        const std::size_t mappedNbSite = sitePerm[nb.mol][nb.site];
                        const auto& targetAdj = adj[tm][ts];
                        const bool found = std::any_of(
                            targetAdj.begin(), targetAdj.end(),
                            [&](const SitePos& p) {
                                return p.mol == mappedNbMol && p.site == mappedNbSite;
                            });
                        if (!found) {
                            bondsOk = false;
                            break;
                        }
                    }
                }
                if (!bondsOk) continue;

                siteUsed[tm][ts] = true;
                sitePerm[m][s] = ts;
                searchSites(m, s + 1);
                sitePerm[m][s] = nSites;
                siteUsed[tm][ts] = false;
            }
        };

    std::function<void(std::size_t)> searchMols = [&](std::size_t m) {
        if (m == nMols) {
            searchSites(0, 0);
            return;
        }
        for (std::size_t tm = 0; tm < nMols; ++tm) {
            if (molUsed[tm] || !molCompatible(m, tm)) continue;
            molUsed[tm] = true;
            molPerm[m] = tm;
            searchMols(m + 1);
            molPerm[m] = nMols;
            molUsed[tm] = false;
        }
    };

    searchMols(0);
    return {count, rootStabCount};
}

} // namespace

bool addObservablesFromCompiled(const bng::compile::CompiledModel& model,
                                NFcore::System* system, bool verbose,
                                int& suggestedTraversalLimit) {
    if (system == nullptr) return false;
    const auto readCountUnique = [&model](const std::string& key) -> bool {
        const auto found = model.metadata().options.find(key);
        if (found == model.metadata().options.end()) return false;
        if (found->second == "CountUnique") return true;
        if (found->second == "CountAll") return false;
        throw std::invalid_argument(
            "Unsupported " + key + " option '" + found->second +
            "' (expected 'CountUnique' or 'CountAll')");
    };
    const bool moleculesCountUnique = readCountUnique("MoleculesObservables");
    const bool speciesCountUnique = readCountUnique("SpeciesObservables");

    std::unordered_set<std::string> names;
    for (const auto& observable : model.observables()) {
        if (observable.name.empty() || !names.insert(observable.name).second ||
            observable.terms.empty()) return false;
        if (observable.kind != bng::compile::ObservableKind::Molecules &&
            observable.kind != bng::compile::ObservableKind::Species) return false;
        const bool moleculesObservable =
            observable.kind == bng::compile::ObservableKind::Molecules;
        if (!moleculesObservable) system->setUsingComplex(true);

        std::vector<NFcore::TemplateMolecule*> roots;
        std::vector<std::string> relations;
        std::vector<int> quantities;
        std::vector<int> termGroupIds;
        std::vector<int> templateAutomorphisms;
        std::vector<int> templateRootStabilizerAuts;
        std::vector<NFcore::Compartment*> termSpeciesCompartments;
        for (std::size_t termIdx = 0; termIdx < observable.terms.size(); ++termIdx) {
            const auto& term = observable.terms[termIdx];
            bool hasDisjointSets = false;
            std::string diagnostic;
            NFcore::Compartment* speciesCompartment = nullptr;
            bool applyPrefixToMolecules = true;
            if (term.pattern.compartmentIsPrefix()) {
                std::string prefixCompName = term.pattern.compartment();
                if (prefixCompName.empty() && term.pattern.compartmentId().has_value()) {
                    if (const auto* decl = model.compartment(*term.pattern.compartmentId())) {
                        prefixCompName = decl->name;
                    }
                }
                if (!prefixCompName.empty()) {
                    speciesCompartment = system->getCompartment(prefixCompName);
                    if (speciesCompartment == nullptr) {
                        std::cerr << "[nfsim/compiled] cannot lower observable '"
                                  << observable.name << "': unknown compartment '"
                                  << prefixCompName << "'\n";
                        return false;
                    }
                    if (speciesCompartment->getSpatialDimensions() == 2) {
                        applyPrefixToMolecules = false;
                    }
                }
            }
            int termAut = 1;
            int termRootStabAut = 1;
            if (moleculesObservable && moleculesCountUnique) {
                const auto [aut, rootStabAut] = countPatternDescriptorAutomorphisms(term.pattern);
                if (aut == 0) {
                    throw std::runtime_error(
                        "observable '" + observable.name +
                        "': pattern automorphism count cannot be established for CountUnique");
                }
                termAut = static_cast<int>(aut);
                termRootStabAut = static_cast<int>(rootStabAut > 0 ? rootStabAut : 1);
            }

            std::set<std::pair<std::size_t, std::size_t>> symmetricSites;
            if (moleculesObservable || !term.relation.empty()) {
                for (std::size_t moleculeIndex = 0;
                     moleculeIndex < term.pattern.molecules().size(); ++moleculeIndex) {
                    const auto& molecule = term.pattern.molecules()[moleculeIndex];
                    if (!molecule.moleculeTypeId.has_value()) {
                        diagnostic = "observable molecule has no resolved type";
                        break;
                    }
                    const auto* type = model.moleculeType(*molecule.moleculeTypeId);
                    if (type == nullptr) {
                        diagnostic = "observable molecule refers to an unknown type";
                        break;
                    }
                    for (std::size_t siteIndex = 0; siteIndex < molecule.sites.size();
                         ++siteIndex) {
                        const auto& site = molecule.sites[siteIndex];
                        const auto repeated = std::count_if(
                            type->components.begin(), type->components.end(),
                            [&](const auto& component) {
                                return component.name == site.componentName;
                            });
                        if (repeated > 1)
                            symmetricSites.emplace(moleculeIndex, siteIndex);
                    }
                }
                if (!diagnostic.empty()) {
                    std::cerr << "[nfsim/compiled] cannot lower observable '"
                              << observable.name << "': " << diagnostic << "\n";
                    return false;
                }
            }

            if (moleculesObservable || (!term.relation.empty() && !symmetricSites.empty())) {
                // Expand the full equivalent-site orbit so Molecules observables
                // and quantified Species observables count every distinct
                // symmetric embedding (L2-07-08).
                std::vector<std::vector<NFcore::TemplateMolecule*>> builds;
                std::vector<NFcore2::RuntimeComponentNames> assignments;
                if (!NFcore2::lowerPatternToNFsimPermutations(
                        term.pattern, *system, symmetricSites, builds, assignments,
                        hasDisjointSets, suggestedTraversalLimit, diagnostic,
                        applyPrefixToMolecules) ||
                    builds.empty()) {
                    std::cerr << "[nfsim/compiled] cannot lower observable '"
                              << observable.name << "': " << diagnostic << "\n";
                    return false;
                }
                for (const auto& build : builds) {
                    if (build.empty()) {
                        diagnostic = "observable permutation produced no template";
                        std::cerr << "[nfsim/compiled] cannot lower observable '"
                                  << observable.name << "': " << diagnostic << "\n";
                        return false;
                    }
                    roots.push_back(build.front());
                    relations.push_back(term.relation);
                    quantities.push_back(term.quantity);
                    termGroupIds.push_back(static_cast<int>(termIdx));
                    templateAutomorphisms.push_back(termAut);
                    templateRootStabilizerAuts.push_back(termRootStabAut);
                    termSpeciesCompartments.push_back(speciesCompartment);
                }
            } else {
                std::vector<NFcore::TemplateMolecule*> lowered;
                if (!NFcore2::lowerPatternToNFsim(
                        term.pattern, *system, lowered, hasDisjointSets,
                        suggestedTraversalLimit, diagnostic,
                        applyPrefixToMolecules) || lowered.empty()) {
                    std::cerr << "[nfsim/compiled] cannot lower observable '"
                              << observable.name << "': " << diagnostic << "\n";
                    return false;
                }
                roots.push_back(lowered.front());
                relations.push_back(term.relation);
                quantities.push_back(term.quantity);
                termGroupIds.push_back(static_cast<int>(termIdx));
                templateAutomorphisms.push_back(termAut);
                templateRootStabilizerAuts.push_back(termRootStabAut);
                termSpeciesCompartments.push_back(speciesCompartment);
            }
            if (hasDisjointSets || !term.relation.empty()) system->setUsingComplex(true);
        }

        const bool stoichiometric = std::any_of(
            relations.begin(), relations.end(), [](const auto& value) { return !value.empty(); });
        NFcore::Observable* created = nullptr;
        if (moleculesObservable) {
            if (stoichiometric) {
                created = new NFcore::MoleculesObservable(
                    observable.name, roots, relations, quantities);
            } else {
                created = new NFcore::MoleculesObservable(observable.name, roots);
            }
            created->setTermGroupIds(termGroupIds);
            created->setTermSpeciesCompartments(termSpeciesCompartments);
            if (moleculesCountUnique) {
                created->setCountUnique(true);
                created->setTemplateAutomorphisms(templateAutomorphisms);
                created->setTemplateRootStabilizerAuts(templateRootStabilizerAuts);
            }
            if (created->usesComplexTracking()) {
                system->setUsingComplex(true);
            } else {
                std::unordered_set<NFcore::MoleculeType*> registered;
                for (auto* root : roots) {
                    if (registered.insert(root->getMoleculeType()).second)
                        root->getMoleculeType()->addMolObs(
                            static_cast<NFcore::MoleculesObservable*>(created));
                }
            }
        } else {
            created = new NFcore::SpeciesObservable(
                observable.name, roots, relations, quantities);
            created->setTermGroupIds(termGroupIds);
            created->setTermSpeciesCompartments(termSpeciesCompartments);
            if (speciesCountUnique) {
                created->setCountUnique(true);
            }
        }
        system->addObservableForOutput(created);
        if (verbose)
            std::cerr << "[nfsim/compiled] observable " << observable.name << "\n";
    }
    return true;
}

std::size_t seedBondCount(const bng::compile::PatternSiteDescriptor& site) {
    if (site.bondConstraints.empty()) {
        return site.bondKind == bng::compile::BondConstraintKind::Unbound ? 0 : 1;
    }
    return static_cast<std::size_t>(std::count_if(
        site.bondConstraints.begin(), site.bondConstraints.end(), [](const auto& bond) {
            return bond.kind != bng::compile::BondConstraintKind::Unbound;
        }));
}

bool seedComponentLess(const bng::compile::PatternSiteDescriptor& left,
                       const bng::compile::PatternSiteDescriptor& right) {
    if (left.componentName != right.componentName)
        return left.componentName < right.componentName;
    const auto leftState = left.stateConstraint == "?" ? std::string{} : left.stateConstraint;
    const auto rightState = right.stateConstraint == "?" ? std::string{} : right.stateConstraint;
    if (leftState != rightState) {
        if (leftState.empty() != rightState.empty()) return leftState.empty();
        return leftState < rightState;
    }
    const auto leftBonds = seedBondCount(left);
    const auto rightBonds = seedBondCount(right);
    return leftBonds == rightBonds ? false : leftBonds > rightBonds;
}

bool seedMoleculeLess(const bng::compile::PatternMoleculeDescriptor& left,
                      const bng::compile::PatternMoleculeDescriptor& right) {
    if (left.moleculeType != right.moleculeType)
        return left.moleculeType < right.moleculeType;
    if (left.sites.size() != right.sites.size())
        return left.sites.size() < right.sites.size();
    if (left.compartment.empty() != right.compartment.empty())
        return left.compartment.empty();
    if (left.compartment != right.compartment)
        return left.compartment < right.compartment;
    for (std::size_t index = 0; index < left.sites.size(); ++index) {
        if (seedComponentLess(left.sites[index], right.sites[index])) return true;
        if (seedComponentLess(right.sites[index], left.sites[index])) return false;
    }
    return false;
}

std::vector<bng::compile::PatternMoleculeDescriptor> canonicalSeedMolecules(
    const bng::compile::Pattern& pattern) {
    auto molecules = pattern.molecules();
    for (auto& molecule : molecules) {
        std::stable_sort(molecule.sites.begin(), molecule.sites.end(), seedComponentLess);
    }
    std::stable_sort(molecules.begin(), molecules.end(), seedMoleculeLess);
    return molecules;
}

bool addSpeciesFromCompiledWithOverrides(
    const bng::compile::CompiledModel& model, NFcore::System* system,
    bool verbose, const std::map<std::string, double>& seedAmountOverrides) {
    if (system == nullptr) return false;
    for (const auto& seed : model.seeds()) {
        const auto& pattern = seed.pattern;
        if (!pattern.isResolved() || pattern.molecules().empty()) return false;
        const auto molecules = canonicalSeedMolecules(pattern);

        // `$Null()`/`$Trash()` are fixed degradation seeds in BNGL.  They are
        // represented in the compiled model so source/XML provenance remains
        // intact, but the NFsim runtime intentionally has no corresponding
        // molecule type.  Consume the sentinel before looking up runtime
        // molecule types, matching the legacy AST/XML loaders.
        const bool allDiscard = std::all_of(
            molecules.begin(), molecules.end(),
            [](const auto& molecule) {
                const auto name = lowerCase(molecule.moleculeType);
                return name == "null" || name == "trash";
            });
        if (allDiscard && seed.constant) continue;

        int count = 0;
        std::string diagnostic;
        if (!seedCount(model, seed, seedAmountOverrides, count, diagnostic)) {
            std::cerr << "[nfsim/compiled] cannot materialize seed '"
                      << seed.sourcePattern << "': " << diagnostic << "\n";
            return false;
        }

        bool population = false;
        bool particle = false;
        std::vector<NFcore::MoleculeType*> types;
        std::vector<NFcore::Compartment*> compartments;
        types.reserve(molecules.size());
        compartments.reserve(molecules.size());
        for (const auto& molecule : molecules) {
            if (!molecule.moleculeTypeId.has_value()) return false;
            const auto* declaration = model.moleculeType(*molecule.moleculeTypeId);
            if (declaration == nullptr) return false;
            auto* type = system->getMoleculeTypeByName(declaration->name);
            if (type == nullptr) return false;
            population = population || type->isPopulationType();
            particle = particle || !type->isPopulationType();
            types.push_back(type);
            auto* compartment = compiledCompartment(model, pattern, molecule, *system);
            const bool hasCompartment = !molecule.compartment.empty() ||
                                        molecule.compartmentId.has_value() ||
                                        !pattern.compartment().empty() ||
                                        pattern.compartmentId().has_value();
            if (hasCompartment && compartment == nullptr) return false;
            compartments.push_back(compartment);
        }
        if (population && particle) return false;
        if (population && molecules.size() != 1) return false;

        const int copies = population ? 1 : count;
        std::vector<std::vector<NFcore::Molecule*>> generated(
            molecules.size());
        for (std::size_t moleculeIndex = 0;
             moleculeIndex < molecules.size(); ++moleculeIndex) {
            const auto& molecule = molecules[moleculeIndex];
            generated[moleculeIndex].reserve(static_cast<std::size_t>(copies));
            for (int copy = 0; copy < copies; ++copy) {
                auto* concrete = types[moleculeIndex]->genDefaultMolecule(
                    compartments[moleculeIndex]);
                generated[moleculeIndex].push_back(concrete);
                for (const auto& site : molecule.sites) {
                    if (!site.componentType.has_value()) return false;
                    const auto runtimeName = runtimeComponentName(model, *site.componentType);
                    if (runtimeName.empty()) return false;
                    using StateKind = bng::compile::StateConstraintKind;
                    if (site.stateConstraintResolved.kind == StateKind::Set) {
                        std::cerr << "[nfsim/compiled] seed state-set constraint is not concrete\n";
                        return false;
                    }
                    if (site.stateConstraintResolved.kind == StateKind::Exact) {
                        if (!site.stateConstraintResolved.exact.has_value()) return false;
                        // StateId::index is an offset into the *declaration*
                        // order of component.allowedStates, not an NFsim
                        // state value.  The two agree only when the two
                        // orderings agree, and they do not: an all-integer
                        // component is renumbered to 0..max by
                        // addMoleculeTypesFromCompiled above, exactly as the
                        // XML loader renumbers it (NFinput.cpp:585-591), while
                        // a component whose states are only mentioned from
                        // patterns keeps the order the atomizer discovered
                        // them in.  ANx declares RD(...,m~2) in its species
                        // block before any observable mentions m~0, so '2' is
                        // allowedStates[0] and every seed receptor was created
                        // in NFsim state 0 -- which made `Molecules R0 RD(m~0)`
                        // report the whole seed pool.
                        //
                        // Resolve the StateId back to its name and ask the
                        // molecule type for the value, so the result depends
                        // only on which state was named.  This mirrors the
                        // product path (NFinput_reactions_fromCompiled.cpp:390)
                        // and the XML loader's name-keyed allowedStates lookup
                        // (NFinput.cpp:1001-1009).
                        const auto* stateName =
                            model.stateName(*site.stateConstraintResolved.exact);
                        if (stateName == nullptr) {
                            std::cerr << "[nfsim/compiled] seed '"
                                          << seed.sourcePattern
                                          << "' has an invalid state ID\n";
                            return false;
                        }
                        try {
                            const int componentIndex =
                                types[moleculeIndex]->getCompIndexFromName(runtimeName);
                            concrete->setComponentState(
                                runtimeName,
                                types[moleculeIndex]->getStateValueFromName(
                                    componentIndex, *stateName));
                        } catch (const std::exception& error) {
                            std::cerr << "[nfsim/compiled] seed '"
                                      << seed.sourcePattern << "': "
                                      << error.what() << "\n";
                            return false;
                        }
                    }
                    for (const auto& bond : site.bondConstraints) {
                        if (bond.kind == bng::compile::BondConstraintKind::Any) {
                            std::cerr << "[nfsim/compiled] wildcard seed bond is not concrete\n";
                            return false;
                        }
                    }
                }
            }
        }

        struct Endpoint { std::size_t molecule; std::string component; };
        std::unordered_map<std::size_t, std::vector<Endpoint>> bonds;
        for (std::size_t moleculeIndex = 0;
             moleculeIndex < molecules.size(); ++moleculeIndex) {
            for (const auto& site : molecules[moleculeIndex].sites) {
                if (!site.componentType.has_value()) return false;
                const auto runtimeName = runtimeComponentName(model, *site.componentType);
                const auto collect = [&](const bng::compile::PatternBondDescriptor& bond) {
                    if (bond.kind == bng::compile::BondConstraintKind::Exact &&
                        bond.group.value != 0) {
                        bonds[bond.group.value].push_back({moleculeIndex, runtimeName});
                    }
                };
                if (site.bondConstraints.empty()) {
                    collect({site.bondConstraint, site.bondKind, site.bondGroup});
                } else {
                    if (site.bondConstraints.size() > 1) return false;
                    collect(site.bondConstraints.front());
                }
            }
        }
        for (const auto& [group, endpoints] : bonds) {
            (void)group;
            if (endpoints.size() != 2) return false;
            for (int copy = 0; copy < copies; ++copy) {
                NFcore::Molecule::bind(
                    generated[endpoints[0].molecule][copy], endpoints[0].component,
                    generated[endpoints[1].molecule][copy], endpoints[1].component);
            }
        }

        if (population && !generated.front().front()->setPopulation(count)) return false;
        if (seed.constant) {
            if (molecules.size() != 1 || !bonds.empty()) {
                if (verbose && !bonds.empty()) {
                    std::cerr << "[nfsim/compiled] fixed seed species with bonds is not supported\n";
                }
                return false;
            }
            NFcore::MoleculeType* fixedType = types.front();
            std::vector<int> fixedStates(static_cast<std::size_t>(fixedType->getNumOfComponents()));
            for (int c = 0; c < fixedType->getNumOfComponents(); ++c) {
                fixedStates[static_cast<std::size_t>(c)] = fixedType->getDefaultComponentState(c);
            }
            if (!generated.front().empty()) {
                for (int c = 0; c < fixedType->getNumOfComponents(); ++c) {
                    fixedStates[static_cast<std::size_t>(c)] =
                        generated.front().front()->getComponentState(c);
                }
            } else {
                for (const auto& site : molecules.front().sites) {
                    if (!site.componentType.has_value()) continue;
                    if (site.stateConstraintResolved.kind != bng::compile::StateConstraintKind::Exact ||
                        !site.stateConstraintResolved.exact.has_value()) continue;
                    const auto* stateName = model.stateName(*site.stateConstraintResolved.exact);
                    if (stateName == nullptr) return false;
                    const auto runtimeName = runtimeComponentName(model, *site.componentType);
                    const int compIdx = fixedType->getCompIndexFromName(runtimeName);
                    fixedStates[static_cast<std::size_t>(compIdx)] =
                        fixedType->getStateValueFromName(compIdx, *stateName);
                }
            }
            fixedType->addFixedSpec(count, compartments.front(), fixedStates);
        }
        if (verbose)
            std::cerr << "[nfsim/compiled] seed " << seed.sourcePattern
                      << " count=" << count << "\n";
    }
    return true;
}

bool addSpeciesFromCompiled(const bng::compile::CompiledModel& model,
                            NFcore::System* system, bool verbose) {
    static const std::map<std::string, double> noOverrides;
    return addSpeciesFromCompiledWithOverrides(model, system, verbose, noOverrides);
}


bool addEnergyPatternsFromCompiled(const bng::compile::CompiledModel& model,
                                   NFcore::System* system, bool verbose) {
    if (system == nullptr) return false;

    // Barrier patterns only have meaning through an Arrhenius expansion, which
    // requires energy patterns (Issue #177 contract). Reject the combination
    // explicitly rather than building a system in which barriers bypass the
    // required energy-pattern declaration.
    if (model.barrierPatternCount() != 0 && model.energyFactors().empty()) {
        std::cerr << "[nfsim/compiled] barrier patterns require energy patterns "
                     "and an Arrhenius rate law\n";
        return false;
    }
    if (model.energyFactors().empty()) return true;

    // Canonical BNG3 path: energies arrive evaluated in RT units, matching
    // BNG2 RateLaw::evaluate_local which builds exp(-(Ea0+phi*dG)) with no RT
    // divisor. A model-level /RT is already folded into the evaluated Ea0/dG
    // values, so the effective RT is 1 (no extra scaling). An explicit RT
    // parameter is honored only on the legacy XML path (parseEnergyPatterns);
    // here it is ignored.
    double phi = 0.5;
    constexpr double rt = 1.0;
    for (const auto& parameter : model.parameters()) {
        if (!parameter.constantValue.has_value()) continue;
        if (parameter.name == "phi") phi = *parameter.constantValue;
        else if (parameter.name == "RT" && verbose) {
            std::cerr << "[nfsim/compiled] ignoring explicit RT=" << *parameter.constantValue
                      << " (canonical path uses RT=1; RT is legacy-XML only)\n";
        }
    }
    if (!std::isfinite(phi)) return false;

    auto* energyFunction = new NFcore::EnergyFunction(phi, rt);

    // Mirror NFinput::sitesThatCanBind: collect every (moleculeType, runtimeSite)
    // that appears bound anywhere in the model so energy-pattern expansion can
    // drop redundant "unbound" flags on sites nothing can bind.
    std::set<std::pair<std::string, std::string>> canBind;
    const auto collectBindableSites = [&](const bng::compile::Pattern& pattern) {
        for (const auto& mol : pattern.molecules()) {
            if (!mol.moleculeTypeId.has_value()) continue;
            const auto* td = model.moleculeType(*mol.moleculeTypeId);
            if (td == nullptr) continue;
            for (const auto& site : mol.sites) {
                if (!site.componentType.has_value()) continue;
                auto hasBound = [](const bng::compile::PatternBondDescriptor& bond) {
                    return (bond.kind == bng::compile::BondConstraintKind::Exact &&
                            bond.group.value != 0) ||
                           bond.kind == bng::compile::BondConstraintKind::Bound;
                };
                bool bound = false;
                if (site.bondConstraints.empty()) {
                    bound = hasBound({site.bondConstraint, site.bondKind, site.bondGroup});
                } else {
                    for (const auto& bond : site.bondConstraints) {
                        if (hasBound(bond)) { bound = true; break; }
                    }
                }
                if (bound) {
                    const auto rName = runtimeComponentName(model, *site.componentType);
                    if (!rName.empty()) canBind.emplace(td->name, rName);
                }
            }
        }
    };
    for (const auto& seed : model.seeds()) collectBindableSites(seed.pattern);
    for (const auto& rule : model.rules()) {
        for (const auto& p : rule.reactantPatterns()) collectBindableSites(p);
        for (const auto& p : rule.productPatterns()) collectBindableSites(p);
    }
    for (const auto& obs : model.observables()) {
        for (const auto& term : obs.terms) collectBindableSites(term.pattern);
    }
    for (const auto& ef : model.energyFactors()) collectBindableSites(ef.pattern);
    for (const auto& pm : model.populationMaps()) collectBindableSites(pm.pattern);

    std::set<std::string> ids;
    for (std::size_t patternIndex = 0;
         patternIndex < model.energyFactors().size(); ++patternIndex) {
        const auto& factor = model.energyFactors()[patternIndex];
        NFcore::EnergyPatternInfo info;
        info.id = factor.label.empty() ? "energy_" + std::to_string(patternIndex + 1)
                                      : factor.label;
        if (!ids.insert(info.id).second || !factor.evaluatedValue.has_value() ||
            !std::isfinite(*factor.evaluatedValue)) {
            delete energyFunction;
            return false;
        }
        info.energyValue = *factor.evaluatedValue;
        info.energyEvaluator = makeLiveCompiledParamEvaluator(model, factor.expression);
        if (!factor.pattern.isResolved() || factor.pattern.molecules().empty()) {
            delete energyFunction;
            return false;
        }
        if (!factor.pattern.compartment().empty()) {
            auto* spComp = system->getCompartment(factor.pattern.compartment());
            if (spComp == nullptr) {
                std::cerr << "[nfsim/compiled] energy pattern '" << info.id
                          << "' refers to unknown compartment '"
                          << factor.pattern.compartment() << "'\n";
                delete energyFunction;
                return false;
            }
            info.speciesCompartment = spComp->getId();
        }

        struct SitePosition { int molecule = -1; int component = -1; };
        std::unordered_map<std::size_t, std::vector<SitePosition>> bondEndpoints;
        for (std::size_t moleculeIndex = 0;
             moleculeIndex < factor.pattern.molecules().size(); ++moleculeIndex) {
            const auto& molecule = factor.pattern.molecules()[moleculeIndex];
            if (!molecule.moleculeTypeId.has_value()) { delete energyFunction; return false; }
            const auto* typeDecl = model.moleculeType(*molecule.moleculeTypeId);
            if (typeDecl == nullptr) { delete energyFunction; return false; }
            auto* runtimeType = system->getMoleculeTypeByName(typeDecl->name);
            if (runtimeType == nullptr) { delete energyFunction; return false; }

            NFcore::EpMolecule epMolecule;
            epMolecule.typeName = typeDecl->name;
            epMolecule.xmlId = "m" + std::to_string(moleculeIndex + 1);
            if (!molecule.compartment.empty()) {
                auto* molComp = system->getCompartment(molecule.compartment);
                if (molComp == nullptr) {
                    std::cerr << "[nfsim/compiled] energy pattern '" << info.id
                              << "' refers to unknown compartment '" << molecule.compartment << "'\n";
                    delete energyFunction;
                    return false;
                }
                epMolecule.compartment = molComp->getId();
            }
            for (std::size_t siteIndex = 0; siteIndex < molecule.sites.size(); ++siteIndex) {
                const auto& site = molecule.sites[siteIndex];
                if (!site.componentType.has_value()) { delete energyFunction; return false; }
                const auto runtimeName = runtimeComponentName(model, *site.componentType);
                if (runtimeName.empty()) { delete energyFunction; return false; }
                try { runtimeType->getCompIndexFromName(runtimeName); }
                catch (...) { delete energyFunction; return false; }

                NFcore::EpMolecule::CompInfo component;
                component.name = runtimeName;
                component.isBound = false;
                if (site.stateConstraintResolved.kind ==
                    bng::compile::StateConstraintKind::Exact) {
                    if (!site.stateConstraintResolved.exact.has_value()) {
                        delete energyFunction; return false;
                    }
                    const auto* stateName = model.stateName(*site.stateConstraintResolved.exact);
                    if (stateName == nullptr) { delete energyFunction; return false; }
                    component.stateConstraint = *stateName;
                } else if (site.stateConstraintResolved.kind ==
                           bng::compile::StateConstraintKind::Set) {
                    // NFsim's legacy energy matcher has only one state slot.
                    delete energyFunction;
                    return false;
                }
                epMolecule.components.push_back(std::move(component));
                auto& storedComponent = epMolecule.components.back();

                const auto collect = [&](const bng::compile::PatternBondDescriptor& bond) {
                    if (bond.kind == bng::compile::BondConstraintKind::Exact &&
                        bond.group.value != 0) {
                        bondEndpoints[bond.group.value].push_back(
                            {static_cast<int>(moleculeIndex), static_cast<int>(siteIndex)});
                    } else if (bond.kind == bng::compile::BondConstraintKind::Bound) {
                        storedComponent.isBound = true;
                        storedComponent.isWildcardBound = true;
                    } else if (bond.kind == bng::compile::BondConstraintKind::Unbound) {
                        storedComponent.isUnbound = true;
                    }
                };
                if (site.bondConstraints.empty())
                    collect({site.bondConstraint, site.bondKind, site.bondGroup});
                else
                    for (const auto& bond : site.bondConstraints) collect(bond);
            }
            info.molecules.push_back(std::move(epMolecule));
        }

        for (const auto& [group, endpoints] : bondEndpoints) {
            (void)group;
            if (endpoints.size() != 2) { delete energyFunction; return false; }
            NFcore::EnergyPatternInfo::Bond bond;
            bond.mol1 = endpoints[0].molecule;
            bond.comp1 = endpoints[0].component;
            bond.mol2 = endpoints[1].molecule;
            bond.comp2 = endpoints[1].component;
            info.bonds.push_back(bond);
            auto& first = info.molecules[bond.mol1].components[bond.comp1];
            auto& second = info.molecules[bond.mol2].components[bond.comp2];
            first.isBound = true;
            second.isBound = true;
            first.isWildcardBound = false;
            second.isWildcardBound = false;
            first.isUnbound = false;
            second.isUnbound = false;
            first.bondPartnerId = info.molecules[bond.mol2].xmlId;
            second.bondPartnerId = info.molecules[bond.mol1].xmlId;
        }
        for (auto& epMol : info.molecules) {
            for (auto& epComp : epMol.components) {
                if (epComp.isUnbound &&
                    canBind.count(std::make_pair(epMol.typeName, epComp.name)) == 0) {
                    epComp.isUnbound = false;
                }
            }
        }

        NFinput::addSymmetricExpandedEnergyPattern(energyFunction, info, system);
        if (verbose)
            std::cerr << "[nfsim/compiled] energy pattern " << info.id
                      << " = " << info.energyValue << "\n";
    }
    // Barrier patterns are keyed by reaction center, not by species pattern,
    // so they are installed as a separate table rather than as energy
    // patterns. A barrier whose transition did not lower to a single
    // supported reaction center, or whose energy is not static, fails the
    // whole construction instead of quietly contributing nothing.
    if (model.barrierPatternCount() != 0) {
        if (!bng::compile::energy::generalEnergyEnabled()) {
            std::cerr << "[nfsim/compiled] barrier patterns require "
                      << bng::compile::energy::generalEnergyGateName()
                      << " to be set\n";
            delete energyFunction;
            return false;
        }
        bng::compile::energy::BarrierTable barrierTable;
        std::vector<NFcore::EnergyFunction::BarrierEntry> barrierEntries;
        for (const auto& barrier : model.barrierFactors()) {
            const std::string label =
                barrier.label.empty() ? "barrier_" + std::to_string(barrier.index + 1)
                                      : barrier.label;
            if (!barrier.centerResolved) {
                std::cerr << "[nfsim/compiled] barrier pattern '" << label
                          << "' has no supported reaction center\n";
                delete energyFunction;
                return false;
            }
            if (!barrier.evaluatedValue.has_value()) {
                std::cerr << "[nfsim/compiled] barrier pattern '" << label
                          << "' energy is not statically evaluable\n";
                delete energyFunction;
                return false;
            }
            std::string diagnostic;
            if (!barrierTable.add(barrier.reactionCenter, *barrier.evaluatedValue,
                                  label, diagnostic)) {
                std::cerr << "[nfsim/compiled] " << diagnostic << "\n";
                delete energyFunction;
                return false;
            }
            NFcore::EnergyFunction::BarrierEntry entry;
            entry.key = barrier.reactionCenter;
            entry.label = label;
            entry.staticValue = *barrier.evaluatedValue;
            entry.evaluator = makeLiveCompiledParamEvaluator(model, barrier.expression);
            barrierEntries.push_back(std::move(entry));
            if (verbose) {
                std::cerr << "[nfsim/compiled] barrier pattern " << label << " = "
                          << *barrier.evaluatedValue << " on "
                          << barrier.reactionCenterKey << "\n";
            }
        }
        energyFunction->setBarrierTable(std::move(barrierTable));
        energyFunction->setBarrierEntries(std::move(barrierEntries));
    }

    system->setEnergyFunction(energyFunction);
    return true;
}


bool registerGlobalObservableAlias(
    NFcore::System* system,
    const std::string& ownerName,
    const std::string& observableName,
    std::size_t& aliasIndex,
    std::string& aliasName) {
    aliasName = "__bng3_function_observable_" + ownerName + "_" +
                std::to_string(aliasIndex++);
    std::size_t aliasSuffix = 1;
    while (system->getGlobalFunctionByName(aliasName) != nullptr ||
           system->getCompositeFunctionByName(aliasName) != nullptr ||
           system->getLocalFunctionByName(aliasName) != nullptr) {
        aliasName = "__bng3_function_observable_" + ownerName + "_" +
                    std::to_string(aliasIndex - 1) + "_" +
                    std::to_string(aliasSuffix++);
    }
    std::vector<std::string> references{observableName};
    std::vector<std::string> referenceTypes{"Observable"};
    std::vector<std::string> noParameters;
    auto* alias = new NFcore::GlobalFunction(
        aliasName, observableName, references, referenceTypes, noParameters, system);
    if (!system->addGlobalFunction(alias)) {
        delete alias;
        return false;
    }
    return true;
}

bool registerLocalObservableWrapper(
    NFcore::System* system,
    const std::string& ownerName,
    const std::string& observableName,
    std::map<std::string, double>& legacyParameters,
    std::map<std::string, int>& legacyAllowedStates,
    bool verbose,
    std::string& wrapperName) {
    wrapperName = "__bng3_local_obs_" + ownerName + "_" + observableName;
    std::size_t suffix = 1;
    while (system->getGlobalFunctionByName(wrapperName) != nullptr ||
           system->getCompositeFunctionByName(wrapperName) != nullptr ||
           system->getLocalFunctionByName(wrapperName) != nullptr) {
        wrapperName = "__bng3_local_obs_" + ownerName + "_" + observableName +
                      "_" + std::to_string(suffix++);
    }
    std::vector<std::string> argNames{"__arg"};
    std::vector<std::string> refNames{observableName, "__arg"};
    std::vector<std::string> refTypes{"Observable", "Local"};
    if (observableName.size() < std::string("__arg").size()) {
        std::swap(refNames[0], refNames[1]);
        std::swap(refTypes[0], refTypes[1]);
    }
    return ::createLocalFunction(
               wrapperName, observableName + "(__arg)", argNames, refNames,
               refTypes, system, legacyParameters, nullptr, legacyAllowedStates,
               verbose) &&
           system->getLocalFunctionByName(wrapperName) != nullptr;
}

void collectScopedAndUnscopedObservables(
    const bng::compile::CompiledModel& model,
    const bng::compile::ResolvedExpression& expr,
    const std::vector<std::string>& localArgNames,
    std::set<std::string>& unscopedObs,
    std::set<std::string>& scopedObs,
    bool& invalidObsCall) {
    using Kind = bng::compile::ResolvedExpressionKind;
    if (expr.kind == Kind::ObservableRef && expr.symbol.has_value()) {
        const auto* o = model.observable(
            bng::compile::ObservableId::fromDenseIndex(expr.symbol->index));
        if (o == nullptr) {
            invalidObsCall = true;
            return;
        }
        if (expr.arguments.empty()) {
            unscopedObs.insert(o->name);
        } else if (expr.arguments.size() == 1 &&
                   expr.arguments.front().kind == Kind::LocalRef &&
                   std::find(localArgNames.begin(), localArgNames.end(),
                             expr.arguments.front().localName) != localArgNames.end()) {
            scopedObs.insert(o->name);
        } else {
            invalidObsCall = true;
            return;
        }
    }
    for (const auto& child : expr.arguments) {
        collectScopedAndUnscopedObservables(
            model, child, localArgNames, unscopedObs, scopedObs, invalidObsCall);
    }
}

std::string replaceScopedObservableCalls(
    const std::string& expression,
    const std::map<std::string, std::string>& wrappers,
    const std::vector<std::string>& localArgNames) {
    if (wrappers.empty()) return expression;
    std::string result;
    result.reserve(expression.size());
    std::size_t index = 0;
    while (index < expression.size()) {
        const unsigned char first = static_cast<unsigned char>(expression[index]);
        if (!std::isalpha(first) && expression[index] != '_') {
            result.push_back(expression[index++]);
            continue;
        }
        const std::size_t start = index++;
        while (index < expression.size()) {
            const unsigned char current = static_cast<unsigned char>(expression[index]);
            if (!std::isalnum(current) && expression[index] != '_') break;
            ++index;
        }
        const std::string token = expression.substr(start, index - start);
        const auto found = wrappers.find(token);
        if (found == wrappers.end()) {
            result.append(expression, start, index - start);
            continue;
        }
        std::size_t lookahead = index;
        while (lookahead < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[lookahead]))) ++lookahead;
        if (lookahead < expression.size() && expression[lookahead] == '(') {
            const std::size_t close = expression.find(')', lookahead);
            if (close != std::string::npos && close > lookahead) {
                std::string inside = expression.substr(lookahead + 1, close - lookahead - 1);
                const auto firstNonWs = inside.find_first_not_of(" \t\r\n");
                if (firstNonWs != std::string::npos) {
                    inside.erase(0, firstNonWs);
                    inside.erase(inside.find_last_not_of(" \t\r\n") + 1);
                    if (std::find(localArgNames.begin(), localArgNames.end(), inside) != localArgNames.end()) {
                        result += found->second;
                        result += "(" + inside + ")";
                        index = close + 1;
                        continue;
                    }
                }
            }
        }
        result.append(expression, start, index - start);
    }
    return result;
}

bool addFunctionsFromCompiled(const bng::compile::CompiledModel& model,
                              NFcore::System* system, bool verbose,
                              const std::filesystem::path& sourcePath,
                              std::string* unsupportedReason) {
    if (system == nullptr) return false;
    std::unordered_set<std::string> declared;
    for (const auto& function : model.functions()) {
        // reactant_N() declarations are compiler-visible placeholders for
        // CompositeFunction's per-reaction mapping counts, not user-defined
        // runtime functions.  They must not be registered as globals or
        // composites.
        if (function.arguments.empty() && isReactantCountName(function.name)) continue;
        if (function.name.empty() || !declared.insert(function.name).second ||
            system->getGlobalFunctionByName(function.name) != nullptr ||
            system->getCompositeFunctionByName(function.name) != nullptr ||
            system->getLocalFunctionByName(function.name) != nullptr) {
            std::cerr << "[nfsim/compiled] duplicate or invalid function declaration '"
                      << function.name << "'\n";
            return false;
        }
    }

    std::map<std::string, double> legacyParameters;
    for (const auto& parameter : model.parameters()) {
        if (parameter.constantValue.has_value())
            legacyParameters.emplace(parameter.name, *parameter.constantValue);
    }
    std::map<std::string, int> legacyAllowedStates;

    std::vector<const bng::compile::CompiledFunction*> deferredLocalComposites;
    // Build plain one-argument local functions first. Any function-call
    // dependency (including reactant_N()) or multi-argument local function
    // is built as a local composite after base globals/locals are registered.
    for (const auto& function : model.functions()) {
        if (function.arguments.empty()) continue;
        ExpressionDependencies deps;
        collectDependencies(model, function.expression, deps);
        if (!deps.functions.empty() || function.arguments.size() > 1) {
            deferredLocalComposites.push_back(&function);
            continue;
        }

        std::vector<const bng::compile::ResolvedExpression*> tables;
        collectTableFunctions(function.expression, tables);
        if (tables.size() > 1) return false;
        std::string tfunLocalCounter;
        if (tables.size() == 1 &&
            tables.front()->arguments.size() == 1 &&
            tables.front()->arguments.front().kind == bng::compile::ResolvedExpressionKind::ObservableRef &&
            tables.front()->arguments.front().symbol.has_value() &&
            tables.front()->arguments.front().arguments.size() == 1 &&
            tables.front()->arguments.front().arguments.front().kind == bng::compile::ResolvedExpressionKind::LocalRef &&
            tables.front()->arguments.front().arguments.front().localName == function.arguments.front()) {
            const auto* obsDecl = model.observable(
                bng::compile::ObservableId::fromDenseIndex(
                    tables.front()->arguments.front().symbol->index));
            if (obsDecl == nullptr) return false;
            tfunLocalCounter = obsDecl->name + "(" + function.arguments.front() + ")";
        }

        bool renderOk = true;
        bool localUsesDelay = false;
        std::string delayDiag;
        const auto expression = expressionText(model, function.expression, renderOk,
                                               nullptr, &localUsesDelay, &delayDiag);
        if (!renderOk) {
            if (unsupportedReason != nullptr && !delayDiag.empty()) *unsupportedReason = delayDiag;
            return false;
        }
        std::vector<std::pair<std::string, std::string>> references;
        references.emplace_back(function.arguments.front(), "Local");
        for (const auto& parameter : deps.parameters)
            references.emplace_back(parameter, "Constant");
        for (const auto& observable : deps.observables)
            references.emplace_back(observable, "Observable");
        std::stable_sort(references.begin(), references.end(),
                         [](const auto& lhs, const auto& rhs) {
                             return lhs.first.size() > rhs.first.size();
                         });
        std::vector<std::string> referenceNames, referenceTypes;
        for (const auto& [name, type] : references) {
            referenceNames.push_back(name);
            referenceTypes.push_back(type);
        }
        auto argumentNames = function.arguments;
        if (!::createLocalFunctionWithTfunCounter(
                function.name, expression, argumentNames,
                referenceNames, referenceTypes, system, legacyParameters, nullptr,
                legacyAllowedStates, verbose, tfunLocalCounter)) return false;
        auto* local = system->getLocalFunctionByName(function.name);
        if (local == nullptr) return false;
        if (!tables.empty()) {
            std::string diagnostic;
            if (!configureTableFunction(model, *tables.front(), sourcePath, system,
                                        nullptr, nullptr, local, diagnostic)) {
                std::cerr << "[nfsim/compiled] " << diagnostic << "\n";
                return false;
            }
        }
        if (deps.usesTime && tables.empty()) {
            local->setTimeDependent(true);
            system->setHasTimeDependentFunctions(true);
        } else if (deps.usesExpressionTime) {
            local->setTimeDependent(true);
            system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/false);
        }
        std::vector<std::string> functionsCalled{function.name};
        std::vector<std::string> parameterNames;
        auto* wrapper = new NFcore::CompositeFunction(
            system, function.name,
            function.name + "(" + function.arguments.front() + ")",
            functionsCalled, argumentNames, parameterNames);
        if (!system->addCompositeFunction(wrapper)) { delete wrapper; return false; }
        if (verbose) std::cerr << "[nfsim/compiled] local function " << function.name << "\n";
    }

    struct Pending {
        const bng::compile::CompiledFunction* function = nullptr;
        ExpressionDependencies deps;
        std::string expression;
        std::vector<const bng::compile::ResolvedExpression*> tables;
    };
    std::vector<Pending> pending;
    for (const auto& function : model.functions()) {
        if (!function.arguments.empty() || isReactantCountName(function.name)) continue;
        Pending item;
        item.function = &function;
        collectDependencies(model, function.expression, item.deps);
        bool ok = true;
        std::string delayDiag;
        item.expression = expressionText(model, function.expression, ok, system,
                                         &item.deps.usesDelay, &delayDiag);
        if (!ok) {
            if (unsupportedReason != nullptr && !delayDiag.empty()) *unsupportedReason = delayDiag;
            return false;
        }
        collectTableFunctions(function.expression, item.tables);
        if (item.tables.size() > 1 || item.deps.hasLocal) return false;
        pending.push_back(std::move(item));
    }

    std::unordered_set<std::string> built;
    for (const auto& function : model.functions())
        if (!function.arguments.empty() &&
            system->getCompositeFunctionByName(function.name) != nullptr)
            built.insert(function.name);

    bool progress = true;
    while (!pending.empty() && progress) {
        progress = false;
        for (auto it = pending.begin(); it != pending.end();) {
            const bool functionsReady = std::all_of(
                it->deps.functions.begin(), it->deps.functions.end(),
                [&](const auto& name) {
                    return isReactantCountName(name) || built.count(name) != 0;
                });
            if (!functionsReady) { ++it; continue; }

            std::vector<std::string> parameterNames(
                it->deps.parameters.begin(), it->deps.parameters.end());
            std::vector<std::string> modelFunctions;
            for (const auto& name : it->deps.functions) modelFunctions.push_back(name);
            if (modelFunctions.empty()) {
                std::vector<std::string> refs(
                    it->deps.observables.begin(), it->deps.observables.end());
                std::vector<std::string> refTypes(refs.size(), "Observable");
                auto* global = new NFcore::GlobalFunction(
                    it->function->name, it->expression, refs, refTypes,
                    parameterNames, system);
                if (!it->tables.empty()) {
                    std::string diagnostic;
                    if (!configureTableFunction(model, *it->tables.front(), sourcePath,
                                                system, global, nullptr, nullptr,
                                                diagnostic)) {
                        delete global; return false;
                    }
                }
                if (!system->addGlobalFunction(global)) { delete global; return false; }
                if (it->deps.usesDelay) {
                    global->setUsesExpressionDelay(true);
                }
                if (it->deps.usesTime && it->tables.empty()) {
                    global->setCounterFromTime(system);
                    system->setHasTimeDependentFunctions(true);
                } else if (it->deps.usesExpressionTime) {
                    global->setUsesExpressionTime(true);
                    system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/false);
                }
            } else {
                std::map<std::string, std::string> observableAliases;
                std::size_t aliasIndex = 1;
                for (const auto& observableName : it->deps.observables) {
                    std::string aliasName;
                    if (!registerGlobalObservableAlias(
                            system, it->function->name, observableName, aliasIndex, aliasName)) {
                        return false;
                    }
                    observableAliases.emplace(observableName, std::move(aliasName));
                }

                std::vector<std::string> functionsCalled;
                for (const auto& name : modelFunctions) functionsCalled.push_back(name);
                for (const auto& [observableName, aliasName] : observableAliases) {
                    (void)observableName;
                    functionsCalled.push_back(aliasName);
                }
                const auto compositeExpression = replaceCompiledObservableNames(
                    it->expression, observableAliases);
                std::vector<std::string> arguments;
                auto* composite = new NFcore::CompositeFunction(
                    system, it->function->name, compositeExpression,
                    functionsCalled, arguments, parameterNames);
                if (!it->tables.empty()) {
                    std::string diagnostic;
                    if (!configureTableFunction(model, *it->tables.front(), sourcePath,
                                                system, nullptr, composite, nullptr,
                                                diagnostic)) {
                        delete composite; return false;
                    }
                }
                if (!system->addCompositeFunction(composite)) { delete composite; return false; }
                if (it->deps.usesDelay) {
                    composite->setUsesExpressionDelay(true);
                }
                for (const auto& callee : functionsCalled) {
                    system->addFunctionReference(it->function->name, callee);
                }
                if (it->deps.usesTime && it->tables.empty()) {
                    composite->setCounterFromTime(system);
                    system->setHasTimeDependentFunctions(true);
                } else if (it->deps.usesExpressionTime) {
                    composite->setUsesExpressionTime(true);
                    system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/false);
                }

            }
            if (verbose)
                std::cerr << "[nfsim/compiled] function " << it->function->name
                          << " = " << it->expression << "\n";
            built.insert(it->function->name);
            it = pending.erase(it);
            progress = true;
        }
    }
    if (!pending.empty()) return false;

    // Build nested local composite functions (including those mixing global
    // observables, local observables, and reactant_N() counts) once their
    // dependencies exist.
    bool deferredProgress = true;
    while (!deferredLocalComposites.empty() && deferredProgress) {
        deferredProgress = false;
        for (auto it = deferredLocalComposites.begin(); it != deferredLocalComposites.end();) {
            const auto* function = *it;
            ExpressionDependencies deps;
            collectDependencies(model, function->expression, deps);
            const bool functionsReady = std::all_of(
                deps.functions.begin(), deps.functions.end(),
                [&](const auto& dependency) {
                    return isReactantCountName(dependency) ||
                           system->getLocalFunctionByName(dependency) != nullptr ||
                           system->getGlobalFunctionByName(dependency) != nullptr ||
                           system->getCompositeFunctionByName(dependency) != nullptr;
                });
            if (!functionsReady) {
                ++it;
                continue;
            }

            std::set<std::string> unscopedObs;
            std::set<std::string> scopedObs;
            bool invalidObsCall = false;
            collectScopedAndUnscopedObservables(
                model, function->expression, function->arguments,
                unscopedObs, scopedObs, invalidObsCall);
            std::vector<const bng::compile::ResolvedExpression*> tables;
            collectTableFunctions(function->expression, tables);
            if (tables.size() > 1) {
                std::cerr << "[nfsim/compiled] function '" << function->name
                          << "' uses multiple TFUN calls, which is unsupported\n";
                return false;
            }
            if (!tables.empty()) {
                collectScopedAndUnscopedObservables(
                    model, tables.front()->arguments.front(), function->arguments,
                    unscopedObs, scopedObs, invalidObsCall);
            }
            if (invalidObsCall) {
                std::cerr << "[nfsim/compiled] function '" << function->name
                          << "' has an invalid observable argument call\n";
                return false;
            }

            bool ok = true;
            std::string delayDiag;
            std::string expression = expressionText(model, function->expression, ok,
                                                    nullptr, nullptr, &delayDiag);
            if (!ok) {
                if (unsupportedReason != nullptr && !delayDiag.empty()) {
                    *unsupportedReason = delayDiag;
                }
                return false;
            }

            std::vector<std::string> functionsCalled;
            for (const auto& dependency : deps.functions) {
                if (!isReactantCountName(dependency)) {
                    functionsCalled.push_back(dependency);
                }
            }

            std::map<std::string, std::string> localWrappers;
            for (const auto& obsName : scopedObs) {
                std::string wrapperName;
                if (!registerLocalObservableWrapper(
                        system, function->name, obsName, legacyParameters,
                        legacyAllowedStates, verbose, wrapperName)) {
                    return false;
                }
                localWrappers.emplace(obsName, wrapperName);
                functionsCalled.push_back(std::move(wrapperName));
            }
            expression = replaceScopedObservableCalls(
                expression, localWrappers, function->arguments);

            std::map<std::string, std::string> globalAliases;
            std::size_t aliasIndex = 1;
            for (const auto& obsName : unscopedObs) {
                std::string aliasName;
                if (!registerGlobalObservableAlias(
                        system, function->name, obsName, aliasIndex, aliasName)) {
                    return false;
                }
                globalAliases.emplace(obsName, aliasName);
                functionsCalled.push_back(std::move(aliasName));
            }
            expression = replaceCompiledObservableNames(expression, globalAliases);

            auto argumentNames = function->arguments;
            std::vector<std::string> parameterNames(deps.parameters.begin(), deps.parameters.end());
            auto* composite = new NFcore::CompositeFunction(
                system, function->name, expression, functionsCalled,
                argumentNames, parameterNames);
            if (!tables.empty()) {
                std::string diagnostic;
                if (!configureTableFunction(model, *tables.front(), sourcePath, system,
                                            nullptr, composite, nullptr, diagnostic)) {
                    std::cerr << "[nfsim/compiled] " << diagnostic << "\n";
                    delete composite;
                    return false;
                }
            }
            if (!system->addCompositeFunction(composite)) { delete composite; return false; }
            for (const auto& callee : functionsCalled) {
                system->addFunctionReference(function->name, callee);
            }
            if (deps.usesTime && tables.empty()) {
                composite->setCounterFromTime(system);
                system->setHasTimeDependentFunctions(true);
            } else if (deps.usesExpressionTime) {
                composite->setUsesExpressionTime(true);
                system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/false);
            }
            built.insert(function->name);
            it = deferredLocalComposites.erase(it);
            deferredProgress = true;
        }
    }
    if (!deferredLocalComposites.empty()) return false;

    system->finalizeCompositeFunctions();
    return true;
}

} // namespace NFinput
