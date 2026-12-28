#include "actions/InMemoryActionExecutor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "compile/Capabilities.hpp"
#include "compile/UnitAnalysis.hpp"
#include "engine/PlaSimulator.hpp"
#include "engine/PsaSimulator.hpp"
#include "io/BnglWriter.hpp"
#include "io/ContactMapWriter.hpp"
#include "io/ProcessGraphWriter.hpp"
#include "io/ReactionNetworkGraphWriter.hpp"
#include "io/RegulatoryGraphWriter.hpp"
#include "io/RuleInfluenceGraphWriter.hpp"
#include "parser/ParseBngl.hpp"
#include "parser/antlr_compat.hpp"

namespace bng::actions {

namespace {

void collectTfunFilePresence(const ast::Expression& expr, bool& found) {
    if (found) return;
    if (expr.kind() == ast::ExpressionKind::TableFunction &&
        !expr.tableFilePath().empty()) {
        found = true;
        return;
    }
    if (expr.kind() == ast::ExpressionKind::Function &&
        InMemoryActionExecutor::lowercase(expr.name()) == "tfun") {
        if ((expr.args().size() == 1 &&
             expr.args()[0].kind() == ast::ExpressionKind::Identifier) ||
            (expr.args().size() >= 2 &&
             expr.args()[1].kind() == ast::ExpressionKind::Identifier)) {
            found = true;
            return;
        }
    }
    for (const auto& child : expr.args()) {
        collectTfunFilePresence(child, found);
        if (found) return;
    }
}

bool endsWithCaseInsensitive(const std::string& value, const std::string& suffix) {
    if (value.size() < suffix.size()) return false;
    const auto offset = value.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(value[offset + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

bool supportsRuntimeSafeStepArithmetic(const ast::Expression& expression,
                                       ast::Model& model,
                                       std::size_t& powerOperators) {
    using ast::ExpressionKind;
    switch (expression.kind()) {
    case ExpressionKind::Number:
        return std::isfinite(expression.numberValue());
    case ExpressionKind::Identifier:
        return true;
    case ExpressionKind::Unary:
        return (expression.name() == "+" || expression.name() == "-") &&
            expression.args().size() == 1 &&
            supportsRuntimeSafeStepArithmetic(expression.args().front(), model,
                                              powerOperators);
    case ExpressionKind::Binary: {
        const auto& op = expression.name();
        if (op != "+" && op != "-" && op != "*" && op != "/" && op != "**") {
            return false;
        }
        if (expression.args().size() != 2 ||
            !supportsRuntimeSafeStepArithmetic(expression.args()[0], model,
                                               powerOperators) ||
            !supportsRuntimeSafeStepArithmetic(expression.args()[1], model,
                                               powerOperators)) {
            return false;
        }
        if (op == "**") {
            if (++powerOperators > 1) {
                return false;
            }
            try {
                const double base = expression.args()[0].evaluate(
                    [&](const std::string& name) {
                        return model.getParameters().evaluate(name);
                    });
                if (!std::isfinite(base) || base < 0.0) {
                    return false;
                }
            } catch (const std::exception&) {
                return false;
            }
        }
        return true;
    }
    case ExpressionKind::Function:
    case ExpressionKind::ObservableRef:
    case ExpressionKind::TableFunction:
        return false;
    }
    return false;
}

std::size_t checkedSimulationStepCount(double value, const std::string& source) {
    if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value) {
        throw std::runtime_error(
            "n_steps must be a non-negative integer (value '" + source + "')");
    }
    if (value > static_cast<double>(InMemoryActionExecutor::kMaxSimSteps)) {
        throw std::runtime_error(
            "n_steps exceeds maximum supported step count (" +
            std::to_string(InMemoryActionExecutor::kMaxSimSteps) + "): '" + source + "'");
    }
    return static_cast<std::size_t>(value);
}

std::optional<ast::Expression> tryParseParameterExpression(
    const std::string& text, const ast::Model& model) {
    const std::string raw =
        InMemoryActionExecutor::stripQuotes(InMemoryActionExecutor::trim(text));
    if (raw.empty()) {
        return std::nullopt;
    }
    try {
        auto expr = bng::parser::parseExpression(raw);
        const auto deps = expr.getDependencies();
        if (deps.empty()) {
            return std::nullopt;
        }
        for (const auto& dep : deps) {
            if (!model.getParameters().contains(dep)) {
                return std::nullopt;
            }
        }
        return expr;
    } catch (...) {
        return std::nullopt;
    }
}

struct ParsedTargetSpecies {
    ast::SpeciesGraph graph;
    std::string compartment;
    bool explicitConstant = false;
    std::string cleanPattern;
};

std::optional<ParsedTargetSpecies> tryParseTargetSpeciesGraph(
    const std::string& rawTarget, ast::Model& model) {
    const std::string needle =
        InMemoryActionExecutor::stripQuotes(InMemoryActionExecutor::trim(rawTarget));
    if (needle.empty() || needle.find('(') == std::string::npos) {
        return std::nullopt;
    }
    try {
        bool explicitConstant = false;
        std::string cleanPattern = needle;
        if (!cleanPattern.empty() && cleanPattern.front() == '@') {
            const auto doubleColon = cleanPattern.find("::");
            const auto singleColon = cleanPattern.find(':');
            const auto firstMolToken = cleanPattern.find_first_of(".(", 1);
            if (doubleColon != std::string::npos && doubleColon > 1 &&
                (firstMolToken == std::string::npos || doubleColon < firstMolToken)) {
                if (doubleColon + 2 < cleanPattern.size() &&
                    cleanPattern[doubleColon + 2] == '$') {
                    explicitConstant = true;
                    cleanPattern.erase(doubleColon + 2, 1);
                }
                cleanPattern.replace(doubleColon, 2, ":");
            } else if (singleColon != std::string::npos && singleColon > 1 &&
                       (firstMolToken == std::string::npos || singleColon < firstMolToken)) {
                if (singleColon + 1 < cleanPattern.size() &&
                    cleanPattern[singleColon + 1] == '$') {
                    explicitConstant = true;
                    cleanPattern.erase(singleColon + 1, 1);
                }
            }
        }
        if (!cleanPattern.empty() && cleanPattern.front() == '$') {
            explicitConstant = true;
            cleanPattern.erase(cleanPattern.begin());
        }

        bng::parser::SpeciesPatternParseOptions parseOptions;
        parseOptions.reportSyntaxErrors = false;
        parseOptions.requireFullInput = true;
        auto parsedPattern = bng::parser::parseSpeciesPattern(cleanPattern, model, parseOptions);
        if (!parsedPattern) {
            return std::nullopt;
        }
        auto parsedComp = std::move(parsedPattern->compartment);
        ast::SpeciesGraph targetSg(std::move(parsedPattern->graph), parsedComp);
        std::string targetComp = parsedComp;
        if (targetComp.empty() && !model.getCompartments().empty()) {
            targetComp = targetSg.inferCompartment(model.getCompartments());
        }
        std::string strippedPattern = cleanPattern;
        if (!parsedComp.empty()) {
            const std::string prefix = "@" + parsedComp + ":";
            if (strippedPattern.rfind(prefix, 0) == 0) {
                strippedPattern.erase(0, prefix.size());
            }
        }
        return ParsedTargetSpecies{
            std::move(targetSg), std::move(targetComp), explicitConstant,
            std::move(strippedPattern)};
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<std::size_t> findPreNetworkOverrideIndex(
    const std::vector<PreNetworkSeedOverride>& entries,
    const std::string& target,
    ast::Model& model) {
    const std::string needle =
        InMemoryActionExecutor::stripQuotes(InMemoryActionExecutor::trim(target));
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        std::string fullDouble, fullSingle, plainDouble, plainSingle;
        if (!e.compartment.empty()) {
            fullDouble += "@" + e.compartment + "::";
            fullSingle += "@" + e.compartment + ":";
            plainDouble += "@" + e.compartment + "::";
            plainSingle += "@" + e.compartment + ":";
        }
        if (e.constant) {
            fullDouble += "$";
            fullSingle += "$";
        }
        fullDouble += e.pattern;
        fullSingle += e.pattern;
        plainDouble += e.pattern;
        plainSingle += e.pattern;
        if (needle == e.pattern || needle == fullDouble || needle == fullSingle ||
            needle == plainDouble || needle == plainSingle) {
            return i;
        }
    }
    if (const auto parsedTarget = tryParseTargetSpeciesGraph(needle, model);
        parsedTarget.has_value()) {
        const auto targetCanonical = parsedTarget->graph.toString();
        const auto matchLoop = [&](bool allowUnscopedComp) -> std::optional<std::size_t> {
            for (std::size_t i = 0; i < entries.size(); ++i) {
                const auto& e = entries[i];
                if (!parsedTarget->compartment.empty()) {
                    if (!e.compartment.empty() && e.compartment != parsedTarget->compartment) {
                        continue;
                    }
                } else if (!allowUnscopedComp && !e.compartment.empty()) {
                    continue;
                }
                const std::string entryStr = e.compartment.empty()
                    ? e.pattern
                    : ("@" + e.compartment + ":" + e.pattern);
                if (const auto parsedEntry = tryParseTargetSpeciesGraph(entryStr, model);
                    parsedEntry.has_value()) {
                    if (!parsedTarget->compartment.empty() &&
                        parsedEntry->compartment != parsedTarget->compartment) {
                        continue;
                    }
                    if (parsedEntry->graph.toString() == targetCanonical ||
                        parsedEntry->graph.graphIsomorphicTo(parsedTarget->graph.getGraph())) {
                        return i;
                    }
                }
            }
            return std::nullopt;
        };
        if (const auto idx = matchLoop(false); idx.has_value()) {
            return idx;
        }
        if (parsedTarget->compartment.empty()) {
            if (const auto idx = matchLoop(true); idx.has_value()) {
                return idx;
            }
        }
    }
    return std::nullopt;
}

double normalizedSeedAmount(const compile::CompiledModel& compiled, std::size_t index) {
    if (index >= compiled.seeds().size()) return 0.0;
    return engine::NetworkGenerator::normalizeSeedAmount(compiled, compiled.seeds()[index]);
}

bool modelHasUnitSemantics(const ast::Model& model) {
    if (!model.getUnitDefaults().empty()) return true;
    if (model.getOptions().find("units") != model.getOptions().end()) return true;
    for (const auto& parameter : model.getParameters().all()) {
        if (parameter.hasUnit()) return true;
    }
    for (const auto& compartment : model.getCompartments()) {
        if (compartment.hasUnit()) return true;
    }
    for (const auto& seed : model.getSeedSpecies()) {
        if (seed.hasUnit()) return true;
    }
    for (const auto& definition : model.getUnitSystem().definitions()) {
        if (!definition.builtin) return true;
    }
    return false;
}

bool hasUpcomingNetworkFreeAction(const std::vector<ast::Action>& list, std::size_t startIdx) {
    for (std::size_t idx = startIdx; idx < list.size(); ++idx) {
        const auto name = InMemoryActionExecutor::lowercase(list[idx].name);
        if (name == "simulate_nf" || name == "simulate_rm") {
            return true;
        }
        if (name == "simulate") {
            return InMemoryActionExecutor::isNetworkFreeMethod(
                InMemoryActionExecutor::resolveSimulationMethod(list[idx]));
        }
        if (name == "generate_network" || name == "simulate_ode" ||
            name == "simulate_ssa" || name == "simulate_pla" ||
            name == "simulate_psa" || name == "simulate_ps") {
            return false;
        }
    }
    return false;
}

bool isSimulationActionName(const std::string& actionName) {
    return actionName == "simulate" || actionName == "simulate_ode" ||
           actionName == "simulate_ssa" || actionName == "simulate_pla" ||
           actionName == "simulate_ps" || actionName == "simulate_psa" ||
           actionName == "simulate_nf" || actionName == "simulate_rm";
}

std::size_t countSimulationPhases(const std::vector<ast::Action>& actions) {
    std::size_t count = 0;
    for (const auto& act : actions) {
        if (isSimulationActionName(InMemoryActionExecutor::lowercase(act.name))) {
            ++count;
        }
    }
    return count;
}

std::vector<std::string> collectSpeciesNames(const engine::GeneratedNetwork& network) {
    std::vector<std::string> names;
    names.reserve(network.species.size());
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& sp = network.species.get(i);
        std::string label;
        if (!sp.getCompartment().empty()) {
            label += "@" + sp.getCompartment() + "::";
        }
        if (sp.isConstant()) label += "$";
        label += sp.getSpeciesGraph().toString();
        names.push_back(std::move(label));
    }
    return names;
}

std::vector<std::string> collectObservableNames(const ast::Model& model) {
    std::vector<std::string> names;
    names.reserve(model.getObservables().size());
    for (const auto& obs : model.getObservables()) {
        names.push_back(obs.getName());
    }
    return names;
}

std::vector<std::string> collectZeroArgFunctionNames(const ast::Model& model) {
    std::vector<std::string> names;
    for (const auto& fn : model.getFunctions()) {
        if (fn.getArgs().empty()) {
            names.push_back(fn.getName());
        }
    }
    return names;
}

bool isHostedDisallowedOption(const std::string& optionNameLower) {
    return optionNameLower == "nfsim_exec" ||
           optionNameLower == "output_dir" ||
           optionNameLower == "outdir" ||
           optionNameLower == "bng2_path" ||
           optionNameLower == "input_dir" ||
           optionNameLower == "bngpath";
}

} // namespace

// ============================================================================
// Shared pure helper utilities
// ============================================================================

std::string InMemoryActionExecutor::trim(std::string value) {
    auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char c) {
        return std::isspace(c) != 0;
    });
    auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char c) {
        return std::isspace(c) != 0;
    }).base();
    if (first >= last) {
        return {};
    }
    return std::string(first, last);
}

std::string InMemoryActionExecutor::stripQuotes(const std::string& text) {
    if (text.size() >= 2 &&
        ((text.front() == '"' && text.back() == '"') ||
         (text.front() == '\'' && text.back() == '\''))) {
        return text.substr(1, text.size() - 2);
    }
    return text;
}

std::string InMemoryActionExecutor::lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string InMemoryActionExecutor::formatScalar(double value) {
    std::ostringstream output;
    output << std::setprecision(17) << value;
    return output.str();
}

std::string InMemoryActionExecutor::readArgument(const ast::Action& action,
                                                 const std::string& key,
                                                 const std::string& fallback) {
    const auto found = action.arguments.find(key);
    if (found == action.arguments.end()) {
        return fallback;
    }
    return found->second;
}

bool InMemoryActionExecutor::parseBoolean(const std::string& text, bool defaultValue) {
    const auto value = lowercase(stripQuotes(trim(text)));
    if (value.empty()) {
        return defaultValue;
    }
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        return false;
    }
    throw std::runtime_error("Expected a boolean value, got '" + text + "'");
}

double InMemoryActionExecutor::parseScalarValue(const std::string& text, ast::Model& model) {
    const std::string raw = stripQuotes(trim(text));
    if (raw.empty()) {
        throw std::runtime_error("Unsupported scalar action value: '" + text + "'");
    }

    if (model.getParameters().contains(raw)) {
        if (model.getParameters().expressionIsTimeDependent(
                ast::Expression::identifier(raw))) {
            throw std::runtime_error(
                "Unsupported time-dependent scalar action value: '" + text + "'");
        }
        return model.getParameters().evaluate(raw);
    }

    std::size_t consumed = 0;
    try {
        const double parsed = std::stod(raw, &consumed);
        if (consumed == raw.size()) {
            return parsed;
        }
    } catch (const std::exception&) {
        // Fall through to full expression parsing below.
    }

    std::optional<ast::Expression> parsedExpr;
    try {
        parsedExpr = bng::parser::parseExpression(raw);
    } catch (const std::exception&) {
        // Report contextual scalar error below.
    }
    if (parsedExpr.has_value()) {
        if (model.getParameters().expressionIsTimeDependent(*parsedExpr)) {
            throw std::runtime_error(
                "Unsupported time-dependent scalar action value: '" + text + "'");
        }
        try {
            return parsedExpr->evaluate([&](const std::string& name) {
                return model.getParameters().evaluate(name);
            });
        } catch (const std::exception&) {
            // Report contextual scalar error below.
        }
    }

    throw std::runtime_error("Unsupported scalar action value: '" + text + "'");
}

std::vector<double> InMemoryActionExecutor::parseScalarList(const std::string& text,
                                                            ast::Model& model,
                                                            const std::string& name) {
    std::string value = trim(stripQuotes(text));
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw std::runtime_error(
            name + " must be a comma-separated list enclosed in square brackets");
    }

    value = value.substr(1, value.size() - 2);
    std::vector<double> values;
    std::size_t tokenStart = 0;
    int parentheses = 0;
    int brackets = 0;
    char quote = '\0';

    const auto appendToken = [&](std::size_t tokenEnd) {
        const auto token = trim(value.substr(tokenStart, tokenEnd - tokenStart));
        if (token.empty()) {
            throw std::runtime_error(name + " must not contain empty entries");
        }
        const double parsed = parseScalarValue(token, model);
        if (!std::isfinite(parsed)) {
            throw std::runtime_error(name + " must contain only finite values");
        }
        values.push_back(parsed);
    };

    for (std::size_t i = 0; i < value.size(); ++i) {
        const char current = value[i];
        if (quote != '\0') {
            if (current == quote && (i == 0 || value[i - 1] != '\\')) {
                quote = '\0';
            }
            continue;
        }
        if (current == '\'' || current == '"') {
            quote = current;
        } else if (current == '(') {
            ++parentheses;
        } else if (current == ')') {
            if (--parentheses < 0) {
                throw std::runtime_error(name + " contains unbalanced parentheses");
            }
        } else if (current == '[') {
            ++brackets;
        } else if (current == ']') {
            if (--brackets < 0) {
                throw std::runtime_error(name + " contains unbalanced brackets");
            }
        } else if (current == ',' && parentheses == 0 && brackets == 0) {
            appendToken(i);
            tokenStart = i + 1;
        }
    }

    if (quote != '\0' || parentheses != 0 || brackets != 0) {
        throw std::runtime_error(name + " contains an unbalanced expression");
    }
    if (tokenStart < value.size() || !value.empty()) {
        appendToken(value.size());
    }
    if (values.empty()) {
        throw std::runtime_error(name + " must not be empty");
    }
    return values;
}

std::vector<double> InMemoryActionExecutor::parseSampleTimes(const std::string& text,
                                                             ast::Model& model) {
    std::string value = trim(stripQuotes(text));
    if (value.size() < 2 || value.front() != '[' || value.back() != ']') {
        throw std::runtime_error(
            "sample_times must be a comma-separated list enclosed in square brackets");
    }
    value = value.substr(1, value.size() - 2);
    std::vector<double> times;
    std::size_t start = 0;
    while (start <= value.size()) {
        const auto comma = value.find(',', start);
        const auto token = trim(value.substr(start, comma == std::string::npos
                                                       ? std::string::npos
                                                       : comma - start));
        if (token.empty()) {
            throw std::runtime_error("sample_times must not contain empty entries");
        }
        const double time = parseScalarValue(token, model);
        if (!std::isfinite(time)) {
            throw std::runtime_error("sample_times must contain only finite values");
        }
        times.push_back(time);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (times.empty()) {
        throw std::runtime_error("sample_times must not be empty");
    }
    for (std::size_t i = 1; i < times.size(); ++i) {
        if (times[i] <= times[i - 1]) {
            throw std::runtime_error("sample_times must be strictly increasing");
        }
    }
    return times;
}

std::size_t InMemoryActionExecutor::parseNonNegativeCount(const std::string& text,
                                                          ast::Model& model,
                                                          const std::string& name) {
    const double value = parseScalarValue(text, model);
    const double limit = std::ldexp(1.0, std::numeric_limits<std::size_t>::digits);
    if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value ||
        value >= limit) {
        throw std::runtime_error(name + " must be a non-negative integer");
    }
    return static_cast<std::size_t>(value);
}

std::size_t InMemoryActionExecutor::parseSimulationStepCount(const std::string& text,
                                                             ast::Model& model) {
    const auto expressionSource = stripQuotes(trim(text));
    if (expressionSource.find('^') != std::string::npos) {
        throw std::runtime_error(
            "invalid n_steps '" + text +
            "': Safe-Perl '^' is bitwise XOR; use '**' for exponentiation");
    }

    if (expressionSource.find("**") == std::string::npos) {
        return checkedSimulationStepCount(
            parseScalarValue(expressionSource, model), text);
    }

    ast::Expression expression;
    try {
        expression = parser::parseExpression(expressionSource);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            "invalid n_steps '" + text +
            "': could not be parsed as a Safe-Perl numeric expression: " + error.what());
    }

    std::size_t powerOperators = 0;
    if (!supportsRuntimeSafeStepArithmetic(expression, model, powerOperators)) {
        throw std::runtime_error(
            "invalid n_steps '" + text +
            "': cannot be translated without changing Safe-Perl arithmetic semantics");
    }
    double value = 0.0;
    try {
        value = expression.evaluate([&](const std::string& name) {
            return model.getParameters().evaluate(name);
        });
    } catch (const std::exception& error) {
        throw std::runtime_error(
            "invalid n_steps '" + text + "': could not be evaluated: " + error.what());
    }
    return checkedSimulationStepCount(value, text);
}

std::string InMemoryActionExecutor::resolveSimulationMethod(const ast::Action& action) {
    std::string name = lowercase(action.name);
    if (name == "simulate_ode") {
        return "cvode";
    }
    if (name == "simulate_ssa") {
        return "ssa";
    }
    if (name == "simulate_rm") {
        return "rm";
    }

    std::string method = lowercase(stripQuotes(readArgument(action, "method", "ode")));
    if (method == "ode") {
        return "cvode";
    }
    if (method == "cvode_sparse") {
        return "cvode_sparse";
    }
    if (method == "pla") {
        return "pla";
    }
    if (method == "nf" || method == "nfnext" || method == "nfcore" ||
        method == "rm") {
        return method;
    }
    if (method == "rulemonkey") {
        return "rm";
    }
    if (method == "nfcore2") {
        throw std::runtime_error(
            "simulate: method='nfcore2' is an unpromoted prototype engine; "
            "use method='nfcore' for NFcore or method='nf'/'nfnext' for NFnext");
    }
    if (method == "cvode" || method == "ssa" || method == "euler" ||
        method == "rk4" || method == "psa") {
        return method;
    }
    throw std::runtime_error("simulate: unsupported simulation method: " + method);
}

bool InMemoryActionExecutor::isNetworkFreeMethod(const std::string& method) {
    return method == "nf" || method == "nfnext" || method == "nfcore" ||
           method == "rm";
}

bool InMemoryActionExecutor::isNetworkFreeAction(const ast::Action& action) {
    const auto name = lowercase(action.name);
    if (name == "simulate_nf" || name == "simulate_rm") {
        return true;
    }
    if (name == "simulate") {
        return isNetworkFreeMethod(resolveSimulationMethod(action));
    }
    return false;
}

bool InMemoryActionExecutor::hasFileBackedTfun(const ast::Model& model) {
    bool found = false;
    for (const auto& fn : model.getFunctions()) {
        collectTfunFilePresence(fn.getExpression(), found);
        if (found) return true;
    }
    for (const auto& param : model.getParameters().all()) {
        collectTfunFilePresence(param.getExpression(), found);
        if (found) return true;
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rate : rule.getRates()) {
            collectTfunFilePresence(rate, found);
            if (found) return true;
        }
        if (rule.getDelayExpression().has_value()) {
            collectTfunFilePresence(*rule.getDelayExpression(), found);
            if (found) return true;
        }
    }
    for (const auto& ep : model.getEnergyPatterns()) {
        collectTfunFilePresence(ep.getExpression(), found);
        if (found) return true;
    }
    for (const auto& ev : model.getEvents()) {
        collectTfunFilePresence(ev.trigger, found);
        if (found) return true;
        if (ev.delay.has_value()) {
            collectTfunFilePresence(*ev.delay, found);
            if (found) return true;
        }
        if (ev.priority.has_value()) {
            collectTfunFilePresence(*ev.priority, found);
            if (found) return true;
        }
        for (const auto& assign : ev.assignments) {
            collectTfunFilePresence(assign.value, found);
            if (found) return true;
        }
    }
    return false;
}

std::optional<std::size_t> InMemoryActionExecutor::findSpeciesIndex(
    const engine::GeneratedNetwork& network,
    const std::string& target,
    ast::Model& model) {
    const std::string needle = stripQuotes(trim(target));
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        const auto canonical = species.getSpeciesGraph().toString();
        std::string fullDouble, fullSingle;
        if (!species.getCompartment().empty()) {
            fullDouble += "@" + species.getCompartment() + "::";
            fullSingle += "@" + species.getCompartment() + ":";
        }
        if (species.isConstant()) {
            fullDouble += "$";
            fullSingle += "$";
        }
        fullDouble += canonical;
        fullSingle += canonical;

        if (needle == canonical || needle == fullDouble || needle == fullSingle) {
            return i;
        }
    }
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        if (!species.isConstant()) {
            continue;
        }
        const auto canonical = species.getSpeciesGraph().toString();
        std::string fullDouble, fullSingle;
        if (!species.getCompartment().empty()) {
            fullDouble += "@" + species.getCompartment() + "::";
            fullSingle += "@" + species.getCompartment() + ":";
        }
        fullDouble += canonical;
        fullSingle += canonical;

        if (needle == fullDouble || needle == fullSingle) {
            return i;
        }
    }
    if (needle.find('(') != std::string::npos) {
        try {
            bool explicitConstant = false;
            std::string cleanPattern = needle;
            if (!cleanPattern.empty() && cleanPattern.front() == '@') {
                const auto doubleColon = cleanPattern.find("::");
                const auto singleColon = cleanPattern.find(':');
                const auto firstMolToken = cleanPattern.find_first_of(".(", 1);
                if (doubleColon != std::string::npos && doubleColon > 1 &&
                    (firstMolToken == std::string::npos || doubleColon < firstMolToken)) {
                    if (doubleColon + 2 < cleanPattern.size() &&
                        cleanPattern[doubleColon + 2] == '$') {
                        explicitConstant = true;
                        cleanPattern.erase(doubleColon + 2, 1);
                    }
                    cleanPattern.replace(doubleColon, 2, ":");
                } else if (singleColon != std::string::npos && singleColon > 1 &&
                           (firstMolToken == std::string::npos || singleColon < firstMolToken)) {
                    if (singleColon + 1 < cleanPattern.size() &&
                        cleanPattern[singleColon + 1] == '$') {
                        explicitConstant = true;
                        cleanPattern.erase(singleColon + 1, 1);
                    }
                }
            }
            if (!cleanPattern.empty() && cleanPattern.front() == '$') {
                explicitConstant = true;
                cleanPattern.erase(cleanPattern.begin());
            }

            bng::parser::SpeciesPatternParseOptions parseOptions;
            parseOptions.reportSyntaxErrors = false;
            parseOptions.requireFullInput = true;
            auto parsedPattern = bng::parser::parseSpeciesPattern(cleanPattern, model, parseOptions);
            if (parsedPattern) {
                auto parsedComp = std::move(parsedPattern->compartment);
                ast::SpeciesGraph targetSg(std::move(parsedPattern->graph), parsedComp);
                std::string targetComp = parsedComp;
                if (targetComp.empty() && !model.getCompartments().empty()) {
                    targetComp = targetSg.inferCompartment(model.getCompartments());
                }
                const auto targetCanonical = targetSg.toString();

                const auto matchLoop = [&](bool requireExactConst,
                                           bool allowUnscopedComp) -> std::optional<std::size_t> {
                    for (std::size_t i = 0; i < network.species.size(); ++i) {
                        const auto& sp = network.species.get(i);
                        if (requireExactConst && sp.isConstant() != explicitConstant) {
                            continue;
                        }
                        if (!targetComp.empty()) {
                            if (sp.getCompartment() != targetComp) continue;
                        } else if (!allowUnscopedComp && !sp.getCompartment().empty()) {
                            continue;
                        }
                        if (sp.getSpeciesGraph().toString() == targetCanonical ||
                            sp.getSpeciesGraph().graphIsomorphicTo(targetSg.getGraph())) {
                            return i;
                        }
                    }
                    return std::nullopt;
                };

                if (const auto idx = matchLoop(/*requireExactConst=*/explicitConstant,
                                               /*allowUnscopedComp=*/false);
                    idx.has_value()) {
                    return idx;
                }
                if (targetComp.empty()) {
                    if (const auto idx = matchLoop(/*requireExactConst=*/explicitConstant,
                                                   /*allowUnscopedComp=*/true);
                        idx.has_value()) {
                        return idx;
                    }
                }
            }
        } catch (...) {
            // Fall through to Pass 2 bare-name fallback.
        }
    }
    std::optional<std::size_t> exactZeroComponentMatch;
    std::size_t prefixMatchCount = 0;
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        const auto& species = network.species.get(i);
        const auto canonical = species.getSpeciesGraph().toString();
        if (canonical == needle || canonical == needle + "()") {
            if (exactZeroComponentMatch.has_value()) {
                throw std::runtime_error(
                    "Ambiguous species target '" + needle +
                    "': multiple species match; specify full compartment/state");
            }
            exactZeroComponentMatch = i;
        } else if (canonical.rfind(needle, 0) == 0 &&
                   canonical.size() > needle.size() &&
                   canonical[needle.size()] == '(' &&
                   canonical.find('.') == std::string::npos) {
            ++prefixMatchCount;
        }
    }
    if (exactZeroComponentMatch.has_value()) {
        return exactZeroComponentMatch;
    }
    if (prefixMatchCount > 0) {
        throw std::runtime_error(
            "Component(s) missing from species target '" + needle +
            "'; specify full molecule components and states");
    }
    return std::nullopt;
}

std::vector<double> InMemoryActionExecutor::snapshotConcentrations(
    const engine::GeneratedNetwork& network) {
    std::vector<double> values;
    values.reserve(network.species.size());
    for (const auto& species : network.species.all()) {
        values.push_back(species.getAmount());
    }
    return values;
}

void InMemoryActionExecutor::restoreConcentrations(engine::GeneratedNetwork& network,
                                                   const std::vector<double>& values) {
    const auto count = std::min(network.species.size(), values.size());
    for (std::size_t i = 0; i < count; ++i) {
        network.species.get(i).setAmount(values[i]);
    }
}

// ============================================================================
// InMemoryActionExecutor instance implementation
// ============================================================================

InMemoryActionExecutor::InMemoryActionExecutor(ast::Model& model)
    : model_(model),
      ownedState_(std::make_unique<InMemoryExecutionState>()),
      state_(ownedState_.get()),
      generator_(model_, engine::NetworkGenerator::LazyCompileTag{}) {}

InMemoryActionExecutor::InMemoryActionExecutor(ast::Model& model,
                                               InMemoryExecutionState& externalState)
    : model_(model),
      state_(&externalState),
      generator_(model_, engine::NetworkGenerator::LazyCompileTag{}) {}

void InMemoryActionExecutor::reset() {
    state_->reset();
    generator_ = engine::NetworkGenerator(model_, engine::NetworkGenerator::LazyCompileTag{});
}

void InMemoryActionExecutor::refreshCompiledModel() {
    generator_.markCompiledModelDirty(model_);
}

void InMemoryActionExecutor::resetActiveConcentrationTracking(std::size_t speciesCount) {
    state_->activeConcExpressions.clear();
    state_->activeNumericOverrides.assign(speciesCount, false);
}

void InMemoryActionExecutor::markPostSimulationConcentrations() {
    if (!state_->network.has_value()) {
        return;
    }
    state_->activeConcExpressions.clear();
    state_->activeNumericOverrides.assign(state_->network->species.size(), true);
}

InMemoryConcentrationSnapshot InMemoryActionExecutor::captureConcentrationSnapshot() const {
    InMemoryConcentrationSnapshot snap;
    if (state_->network.has_value()) {
        snap.numeric = snapshotConcentrations(*state_->network);
        snap.symbolic = state_->activeConcExpressions;
        snap.hasNumericOverride = state_->activeNumericOverrides;
        if (snap.hasNumericOverride.size() < snap.numeric.size()) {
            snap.hasNumericOverride.resize(snap.numeric.size(), false);
        }
        const auto session = state_->network->snapshotSimulationSession();
        if (session.initialized) {
            snap.simulationSession = session;
        }
        snap.lastSimulationEndTime = state_->lastSimulationEndTime;
        snap.lastSimulationState = state_->lastSimulationState;
    } else if (!state_->preNetworkOverrides.empty()) {
        snap.preNetworkOverrides = state_->preNetworkOverrides;
        snap.lastSimulationEndTime = state_->lastSimulationEndTime;
        snap.lastSimulationState = state_->lastSimulationState;
    }
    return snap;
}

void InMemoryActionExecutor::refreshModelSeedAmounts(engine::GeneratedNetwork& net) {
    if (!modelHasUnitSemantics(model_)) {
        const auto& seeds = model_.getSeedSpecies();
        const auto paramResolver = [&](const std::string& name) {
            return model_.getParameters().evaluate(name);
        };
        for (std::size_t i = 0; i < net.species.size(); ++i) {
            if (i < seeds.size()) {
                try {
                    net.species.get(i).setAmount(seeds[i].getAmount().evaluate(paramResolver));
                } catch (const std::exception&) {
                    net.species.get(i).setAmount(0.0);
                }
            } else {
                net.species.get(i).setAmount(0.0);
            }
        }
        return;
    }
    const auto& currentModel = generator_.document().model();
    const auto& seeds = currentModel.seeds();
    for (std::size_t i = 0; i < net.species.size(); ++i) {
        if (i < seeds.size()) {
            try {
                net.species.get(i).setAmount(normalizedSeedAmount(currentModel, i));
            } catch (const std::exception&) {
                net.species.get(i).setAmount(0.0);
            }
        } else {
            net.species.get(i).setAmount(0.0);
        }
    }
}

void InMemoryActionExecutor::applyConcentrationSnapshot(
    engine::GeneratedNetwork& net,
    const InMemoryConcentrationSnapshot& snap,
    bool reevaluateSeedsIfNotRegenerated) {
    state_->activeConcExpressions = snap.symbolic;
    state_->activeNumericOverrides = snap.hasNumericOverride;
    if (state_->activeNumericOverrides.size() < net.species.size()) {
        state_->activeNumericOverrides.resize(net.species.size(), false);
    }
    if (reevaluateSeedsIfNotRegenerated) {
        refreshModelSeedAmounts(net);
    }
    for (std::size_t i = 0; i < net.species.size(); ++i) {
        if (const auto sym = snap.symbolic.find(i); sym != snap.symbolic.end()) {
            const double val = sym->second.evaluate(
                [&](const std::string& name) {
                    return model_.getParameters().evaluate(name);
                });
            net.species.get(i).setAmount(val);
        } else if (i < snap.hasNumericOverride.size() &&
                   snap.hasNumericOverride[i] &&
                   i < snap.numeric.size()) {
            net.species.get(i).setAmount(snap.numeric[i]);
        }
    }
}

void InMemoryActionExecutor::ensurePreNetworkOverridesFromModel() {
    if (state_->pendingPreNetworkOverrides || !state_->preNetworkOverrides.empty()) {
        return;
    }
    const bool useUnits = modelHasUnitSemantics(model_);
    const compile::CompiledModel* compiledPtr = useUnits ? &generator_.document().model() : nullptr;
    state_->preNetworkOverrides.reserve(model_.getSeedSpecies().size());
    for (std::size_t i = 0; i < model_.getSeedSpecies().size(); ++i) {
        const auto& seed = model_.getSeedSpecies()[i];
        double amount = 0.0;
        if (compiledPtr != nullptr && i < compiledPtr->seeds().size()) {
            amount = normalizedSeedAmount(*compiledPtr, i);
        } else {
            amount = seed.getAmount().evaluate([&](const std::string& name) {
                return model_.getParameters().evaluate(name);
            });
        }
        state_->preNetworkOverrides.push_back(PreNetworkSeedOverride{
            seed.getPattern(),
            seed.getCompartment(),
            seed.isConstant(),
            amount,
            std::nullopt,
            false});
    }
    state_->pendingPreNetworkOverrides = true;
}

void InMemoryActionExecutor::applyPendingPreNetworkOverridesToNetwork() {
    if (!state_->pendingPreNetworkOverrides || !state_->network.has_value()) {
        return;
    }
    if (state_->activeNumericOverrides.size() < state_->network->species.size()) {
        state_->activeNumericOverrides.resize(state_->network->species.size(), false);
    }
    for (const auto& entry : state_->preNetworkOverrides) {
        if (!entry.modifiedByConcAction) continue;
        std::string lookup = entry.pattern;
        if (!entry.compartment.empty() && lookup.find('@') == std::string::npos) {
            lookup = "@" + entry.compartment + ":" + lookup;
        }
        if (const auto idx = findSpeciesIndex(*state_->network, lookup, model_);
            idx.has_value()) {
            double val = entry.amount;
            if (entry.symbolicAmount.has_value()) {
                val = entry.symbolicAmount->evaluate([&](const std::string& name) {
                    return model_.getParameters().evaluate(name);
                });
                state_->activeConcExpressions[*idx] = *entry.symbolicAmount;
                state_->activeNumericOverrides[*idx] = false;
            } else {
                state_->activeConcExpressions.erase(*idx);
                state_->activeNumericOverrides[*idx] = true;
            }
            state_->network->species.get(*idx).setAmount(val);
        }
    }
    state_->pendingPreNetworkOverrides = false;
    state_->preNetworkOverrides.clear();
}

ast::ParameterList& InMemoryActionExecutor::parameterCandidate() {
    if (!state_->stagedParameters.has_value()) {
        state_->stagedParameters = model_.getParameters();
    }
    return *state_->stagedParameters;
}

void InMemoryActionExecutor::replaceParameterIn(ast::ParameterList& parameters,
                                                ast::Parameter replacement) {
    const auto& name = replacement.getName();
    if (parameters.contains(name) && !replacement.hasUnit()) {
        const auto& previous = parameters.get(name);
        if (previous.hasUnit()) {
            replacement.setUnit(*previous.getUnit(), previous.getUnitName());
        }
    }
    parameters.add(std::move(replacement));
}

void InMemoryActionExecutor::replaceParameter(ast::Parameter replacement) {
    replaceParameterIn(parameterCandidate(), std::move(replacement));
}

void InMemoryActionExecutor::evaluateParametersAndRefresh() {
    if (state_->stagedParameters.has_value()) {
        model_.updateParameters(std::move(*state_->stagedParameters));
        state_->stagedParameters.reset();
    } else {
        model_.updateParameters(model_.getParameters());
    }
    generator_.markCompiledModelDirty(model_);
}

ast::Expression InMemoryActionExecutor::parseSetParameterValue(
    std::optional<std::size_t> actionIndex,
    const std::string& target,
    const std::string& valueText,
    const ast::ParameterList& parameters,
    std::set<std::string>& retainedTargets) {
    if (actionIndex.has_value()) {
        const auto& actions = generator_.document().protocol().actions;
        if (*actionIndex < actions.size() &&
            actions[*actionIndex].setParameterOptions.has_value()) {
            const auto& options = *actions[*actionIndex].setParameterOptions;
            if (options.valueDiagnostic.has_value()) {
                throw std::runtime_error(options.valueDiagnostic->message);
            }
            if (options.staticValue.has_value()) {
                return ast::Expression::number(*options.staticValue);
            }
        }
    }

    const auto trimmedValue = trim(valueText);
    const bool quotedValue = trimmedValue.size() >= 2 &&
                             ((trimmedValue.front() == '"' &&
                               trimmedValue.back() == '"') ||
                              (trimmedValue.front() == '\'' &&
                               trimmedValue.back() == '\''));
    const auto expressionSource = stripQuotes(trimmedValue);
    if (quotedValue) {
        auto expression = parser::parseExpression(expressionSource);
        const auto dependencies = expression.getDependencies();
        if (dependencies.find(target) != dependencies.end()) {
            throw std::runtime_error(
                "setParameter: quoted value cannot reference its own target "
                "parameter '" + target + "' (self-reference)");
        }
        for (const auto& dependency : dependencies) {
            if (parameters.contains(dependency) &&
                parameters.expressionIsTimeDependent(
                    ast::Expression::identifier(dependency))) {
                throw std::runtime_error(
                    "setParameter: quoted value depends on time-dependent "
                    "parameter '" + dependency + "'");
            }
        }
        if (parameters.expressionIsTimeDependent(expression)) {
            throw std::runtime_error(
                "setParameter: quoted value has a time-dependent or unsupported "
                "dynamic dependency");
        }
        if (!dependencies.empty()) {
            retainedTargets.insert(target);
            return expression;
        }
        const double evaluated = expression.evaluate(
            [&parameters](const std::string& name) {
                return parameters.evaluate(name);
            });
        if (!std::isfinite(evaluated)) {
            throw std::runtime_error(
                "setParameter: value evaluated to a non-finite number");
        }
        return ast::Expression::number(evaluated);
    }
    return ast::Expression::number(parseScalarValue(valueText, model_));
}

void InMemoryActionExecutor::setParameterValue(std::optional<std::size_t> actionIndex,
                                               const std::string& target,
                                               const std::string& valueText) {
    auto parameters = model_.getParameters();
    auto retainedTargets = state_->retainedSetParameterTargets;
    retainedTargets.erase(target);
    ast::Parameter replacement(
        target, parseSetParameterValue(
                    actionIndex, target, valueText, parameters, retainedTargets));
    replaceParameterIn(parameters, std::move(replacement));

    for (const auto& retainedTarget : retainedTargets) {
        if (parameters.expressionIsTimeDependent(
                parameters.get(retainedTarget).getExpression())) {
            throw std::runtime_error(
                "setParameter: retained quoted caret expression for parameter '" +
                retainedTarget + "' acquired an unsupported dynamic dependency");
        }
    }
    parameters.evaluateAll();
    std::set<std::string> retainedDependencyClosure;
    const auto collectRetainedDependencies = [&](const auto& self,
                                                 const std::string& name) -> void {
        if (!parameters.contains(name) ||
            !retainedDependencyClosure.insert(name).second) {
            return;
        }
        for (const auto& dependency :
             parameters.get(name).getExpression().getDependencies()) {
            self(self, dependency);
        }
    };
    for (const auto& retainedTarget : retainedTargets) {
        collectRetainedDependencies(collectRetainedDependencies, retainedTarget);
    }
    for (const auto& name : retainedDependencyClosure) {
        if (!std::isfinite(parameters.evaluate(name))) {
            throw std::runtime_error(
                "setParameter: retained parameter dependency '" + name +
                "' evaluated to a non-finite value");
        }
    }
    model_.updateParameters(std::move(parameters));
    state_->retainedSetParameterTargets = std::move(retainedTargets);
    generator_.markCompiledModelDirty(model_);
}

void InMemoryActionExecutor::refreshNetworkForParameterChange(
    bool preserveCurrentAmounts,
    bool writeImplicitNet,
    const InMemoryExecutionOptions& opts) {
    if (!state_->network.has_value()) {
        return;
    }
    if (opts.onRefreshLoadedNet &&
        opts.onRefreshLoadedNet(model_, *state_->network, preserveCurrentAmounts)) {
        if (preserveCurrentAmounts) {
            const auto snap = captureConcentrationSnapshot();
            if (opts.onRefreshLoadedNetSeeds) {
                opts.onRefreshLoadedNetSeeds(model_, *state_->network);
            }
            applyConcentrationSnapshot(*state_->network, snap, /*reevaluateSeedsIfNotRegenerated=*/false);
        }
        return;
    }

    bool pruneZeroRates = false;
    for (const auto& act : model_.getActions()) {
        if (lowercase(act.name) != "generate_network") continue;
        const auto found = act.arguments.find("prune_zero_rates");
        if (found != act.arguments.end()) {
            pruneZeroRates = parseBoolean(found->second);
            break;
        }
    }

    if (pruneZeroRates) {
        engine::NetworkGenerationOptions genOpts;
        genOpts.maxIter = opts.maxIterationsBudget.value_or(100);
        genOpts.maxSpecies = opts.maxSpeciesBudget;
        genOpts.maxReactions = opts.maxReactionsBudget;
        if (preserveCurrentAmounts) {
            const auto snap = captureConcentrationSnapshot();
            const auto savedSession = state_->network->snapshotSimulationSession();
            state_->network = generator_.generateNative(genOpts);
            state_->network->replaceSimulationSession(savedSession);
            applyConcentrationSnapshot(*state_->network, snap, /*reevaluateSeedsIfNotRegenerated=*/false);
        } else {
            state_->network = generator_.generateNative(genOpts);
        }
        if (writeImplicitNet && opts.onWriteNetwork && !model_.getEventFormatVersion()) {
            opts.onWriteNetwork(model_, *state_->network, /*evaluateExpressions=*/true, /*isExplicitGenerate=*/false);
        }
        return;
    }

    if (preserveCurrentAmounts) {
        const auto snap = captureConcentrationSnapshot();
        applyConcentrationSnapshot(*state_->network, snap, /*reevaluateSeedsIfNotRegenerated=*/true);
    } else {
        refreshModelSeedAmounts(*state_->network);
    }
    if (writeImplicitNet && opts.onWriteNetwork && !model_.getEventFormatVersion()) {
        opts.onWriteNetwork(model_, *state_->network, /*evaluateExpressions=*/true, /*isExplicitGenerate=*/false);
    }
}

void InMemoryActionExecutor::ensureNetwork(const InMemoryExecutionOptions& opts) {
    if (!state_->network.has_value()) {
        engine::NetworkGenerationOptions genOpts;
        genOpts.maxIter = 100;
        for (const auto& act : generator_.document().protocol().actions) {
            if (act.generateNetworkOptions.has_value()) {
                const auto& gOpts = *act.generateNetworkOptions;
                if (gOpts.maxIterationsDiagnostic.has_value()) {
                    throw std::runtime_error(gOpts.maxIterationsDiagnostic->message);
                }
                if (gOpts.maxAggregateDiagnostic.has_value()) {
                    throw std::runtime_error(gOpts.maxAggregateDiagnostic->message);
                }
                if (gOpts.maxIterations.has_value()) {
                    genOpts.maxIter = *gOpts.maxIterations;
                }
                if (gOpts.maxAggregate.has_value()) {
                    genOpts.maxAgg = *gOpts.maxAggregate;
                }
                break;
            }
        }
        if (opts.maxIterationsBudget.has_value()) {
            genOpts.maxIter = std::min(genOpts.maxIter, *opts.maxIterationsBudget);
        }
        if (opts.maxAggBudget.has_value()) {
            genOpts.maxAgg = genOpts.maxAgg.has_value()
                ? std::min(*genOpts.maxAgg, *opts.maxAggBudget)
                : *opts.maxAggBudget;
        }
        genOpts.maxSpecies = opts.maxSpeciesBudget;
        genOpts.maxReactions = opts.maxReactionsBudget;
        state_->network = generator_.generateNative(genOpts);
        if (opts.maxSpeciesBudget.has_value() &&
            state_->network->species.size() > *opts.maxSpeciesBudget) {
            throw std::runtime_error(
                "Generated network exceeded max_species budget (" +
                std::to_string(state_->network->species.size()) + " > " +
                std::to_string(*opts.maxSpeciesBudget) + ")");
        }
        if (opts.maxReactionsBudget.has_value() &&
            state_->network->reactions.size() > *opts.maxReactionsBudget) {
            throw std::runtime_error(
                "Generated network exceeded max_reactions budget (" +
                std::to_string(state_->network->reactions.size()) + " > " +
                std::to_string(*opts.maxReactionsBudget) + ")");
        }
        resetActiveConcentrationTracking(state_->network->species.size());
        applyPendingPreNetworkOverridesToNetwork();
        if (opts.onWriteNetwork && !model_.getEventFormatVersion()) {
            opts.onWriteNetwork(model_, *state_->network, /*evaluateExpressions=*/true, /*isExplicitGenerate=*/false);
        }
    }
}

void InMemoryActionExecutor::generateNetwork(const ast::Action& action,
                                             const InMemoryExecutionOptions& opts) {
    const bool overwrite = parseBoolean(readArgument(action, "overwrite", "1"), true);
    if (!overwrite && opts.onCheckExistingNetForGenerate) {
        engine::GeneratedNetwork existingNet;
        if (opts.onCheckExistingNetForGenerate(action, existingNet)) {
            state_->network = std::move(existingNet);
            resetActiveConcentrationTracking(state_->network->species.size());
            state_->lastSimulationState.clear();
            state_->lastSimulationEndTime.reset();
            return;
        }
    }

    const bool evalExpr = parseBoolean(readArgument(action, "evaluate_expressions", "1"), true);

    engine::NetworkGenerationOptions genOpts;
    genOpts.maxIter = 100;
    const auto maxIterText = stripQuotes(trim(readArgument(
        action, "max_iter", readArgument(action, "max_iterations", ""))));
    if (!maxIterText.empty()) {
        genOpts.maxIter = parseBoundedInt<std::size_t>(
            maxIterText, model_, 0, std::numeric_limits<std::size_t>::max(), "max_iter");
    } else {
        for (const auto& act : generator_.document().protocol().actions) {
            if (act.generateNetworkOptions.has_value()) {
                const auto& gOpts = *act.generateNetworkOptions;
                if (gOpts.maxIterationsDiagnostic.has_value()) {
                    throw std::runtime_error(gOpts.maxIterationsDiagnostic->message);
                }
                if (gOpts.maxIterations.has_value()) {
                    genOpts.maxIter = *gOpts.maxIterations;
                    break;
                }
            }
        }
    }
    if (opts.maxIterationsBudget.has_value()) {
        genOpts.maxIter = std::min(genOpts.maxIter, *opts.maxIterationsBudget);
    }

    genOpts.maxAgg = opts.maxAggBudget;
    const auto maxAggText = stripQuotes(trim(readArgument(action, "max_agg", "")));
    if (!maxAggText.empty()) {
        const double maxAggVal = parseScalarValue(maxAggText, model_);
        if (!std::isfinite(maxAggVal) || maxAggVal < 0.0) {
            throw std::runtime_error(
                "generate_network: max_agg must be a finite non-negative number");
        }
        genOpts.maxAgg = genOpts.maxAgg.has_value()
            ? std::min(*genOpts.maxAgg, maxAggVal)
            : maxAggVal;
    }

    genOpts.maxSpecies = opts.maxSpeciesBudget;
    const auto maxSpeciesText = stripQuotes(trim(readArgument(action, "max_species", "")));
    if (!maxSpeciesText.empty()) {
        const auto actionMaxSpecies = parseBoundedInt<std::size_t>(
            maxSpeciesText, model_, 1, std::numeric_limits<std::size_t>::max(), "max_species");
        genOpts.maxSpecies = genOpts.maxSpecies.has_value()
            ? std::min(*genOpts.maxSpecies, actionMaxSpecies)
            : actionMaxSpecies;
    }

    genOpts.maxReactions = opts.maxReactionsBudget;
    const auto maxReactionsText = stripQuotes(trim(readArgument(action, "max_reactions", "")));
    if (!maxReactionsText.empty()) {
        const auto actionMaxReactions = parseBoundedInt<std::size_t>(
            maxReactionsText, model_, 1, std::numeric_limits<std::size_t>::max(), "max_reactions");
        genOpts.maxReactions = genOpts.maxReactions.has_value()
            ? std::min(*genOpts.maxReactions, actionMaxReactions)
            : actionMaxReactions;
    }

    // Preserve amounts if regenerating over an existing network.
    std::optional<InMemoryConcentrationSnapshot> priorSnap;
    const bool hadNetwork = state_->network.has_value();
    if (hadNetwork) {
        priorSnap = captureConcentrationSnapshot();
    }

    state_->network = generator_.generateNative(genOpts);
    if (genOpts.maxSpecies.has_value() &&
        state_->network->species.size() > *genOpts.maxSpecies) {
        throw std::runtime_error(
            "Generated network exceeded max_species budget (" +
            std::to_string(state_->network->species.size()) + " > " +
            std::to_string(*genOpts.maxSpecies) + ")");
    }
    if (genOpts.maxReactions.has_value() &&
        state_->network->reactions.size() > *genOpts.maxReactions) {
        throw std::runtime_error(
            "Generated network exceeded max_reactions budget (" +
            std::to_string(state_->network->reactions.size()) + " > " +
            std::to_string(*genOpts.maxReactions) + ")");
    }

    if (!hadNetwork) {
        resetActiveConcentrationTracking(state_->network->species.size());
        applyPendingPreNetworkOverridesToNetwork();
    } else if (priorSnap.has_value()) {
        applyConcentrationSnapshot(*state_->network, *priorSnap, /*reevaluateSeedsIfNotRegenerated=*/false);
    }

    if (opts.onWriteNetwork && !model_.getEventFormatVersion()) {
        opts.onWriteNetwork(model_, *state_->network, evalExpr, /*isExplicitGenerate=*/true);
    }
}

void InMemoryActionExecutor::applyParameterOverrides(
    const std::map<std::string, double>& overrides) {
    if (overrides.empty()) return;
    for (const auto& [name, value] : overrides) {
        if (!model_.getParameters().contains(name)) {
            throw std::runtime_error("Unknown parameter override: " + name);
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("Non-finite parameter override for '" + name + "'");
        }
    }

    auto parameters = model_.getParameters();
    auto retainedTargets = state_->retainedSetParameterTargets;
    for (const auto& [name, value] : overrides) {
        retainedTargets.erase(name);
        replaceParameterIn(parameters, ast::Parameter(name, ast::Expression::number(value)));
    }

    for (const auto& retainedTarget : retainedTargets) {
        if (parameters.expressionIsTimeDependent(
                parameters.get(retainedTarget).getExpression())) {
            throw std::runtime_error(
                "setParameter: retained quoted caret expression for parameter '" +
                retainedTarget + "' acquired an unsupported dynamic dependency");
        }
    }
    parameters.evaluateAll();
    if (!retainedTargets.empty()) {
        std::set<std::string> retainedDependencyClosure;
        const auto collectRetainedDependencies = [&](const auto& self,
                                                     const std::string& name) -> void {
            if (!parameters.contains(name) ||
                !retainedDependencyClosure.insert(name).second) {
                return;
            }
            for (const auto& dependency :
                 parameters.get(name).getExpression().getDependencies()) {
                self(self, dependency);
            }
        };
        for (const auto& retainedTarget : retainedTargets) {
            collectRetainedDependencies(collectRetainedDependencies, retainedTarget);
        }
        for (const auto& name : retainedDependencyClosure) {
            if (!std::isfinite(parameters.evaluate(name))) {
                throw std::runtime_error(
                    "setParameter: retained parameter dependency '" + name +
                    "' evaluated to a non-finite value");
            }
        }
    }
    model_.updateParameters(std::move(parameters));
    state_->retainedSetParameterTargets = std::move(retainedTargets);
    generator_.markCompiledModelDirty(model_);

    if (state_->network.has_value()) {
        auto savedSession = state_->network->snapshotSimulationSession();
        for (const auto& [name, _] : overrides) {
            savedSession.eventParameterValues.erase(name);
        }
        state_->network->replaceSimulationSession(std::move(savedSession));
        refreshNetworkForParameterChange(/*preserveCurrentAmounts=*/true,
                                         /*writeImplicitNet=*/false, {});
    }
}

void InMemoryActionExecutor::applySpeciesOverrides(
    const std::map<std::string, double>& overrides) {
    if (overrides.empty()) return;
    for (const auto& [target, value] : overrides) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error("Invalid species override for '" + target + "'");
        }
        setConcentration(target, formatScalar(value), /*nextActionIsNetworkFree=*/false);
    }
}

void InMemoryActionExecutor::applyCompartmentOverrides(
    const std::map<std::string, double>& overrides) {
    if (overrides.empty()) return;
    for (const auto& [target, value] : overrides) {
        if (target.empty()) {
            throw std::runtime_error("setVolume requires a 'target' compartment name");
        }
        if (!std::isfinite(value) || value <= 0.0) {
            throw std::runtime_error("setVolume requires a finite positive volume value");
        }
        bool found = false;
        for (auto& comp : model_.getCompartments()) {
            if (comp.getName() == target) {
                comp.setVolume(value);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("setVolume: compartment not found: " + target);
        }
    }
    generator_.markCompiledModelDirty(model_);
    if (state_->network.has_value()) {
        refreshNetworkForParameterChange(/*preserveCurrentAmounts=*/true,
                                         /*writeImplicitNet=*/false, {});
    }
}

void InMemoryActionExecutor::setParameter(const std::string& target,
                                          const std::string& valueText,
                                          std::optional<std::size_t> actionIndex,
                                          bool refreshNet,
                                          const InMemoryExecutionOptions& opts) {
    if (target.empty()) {
        throw std::runtime_error("setParameter requires a target parameter name");
    }
    if (!model_.getParameters().contains(target)) {
        throw std::runtime_error("setParameter: unknown parameter: " + target);
    }
    setParameterValue(actionIndex, target, valueText);
    if (state_->network.has_value()) {
        auto savedSession = state_->network->snapshotSimulationSession();
        savedSession.eventParameterValues.erase(target);
        state_->network->replaceSimulationSession(std::move(savedSession));
    }
    if (refreshNet) {
        refreshNetworkForParameterChange(/*preserveCurrentAmounts=*/true,
                                         /*writeImplicitNet=*/true, opts);
    }
}

void InMemoryActionExecutor::saveParameters(const std::string& label) {
    const std::string effectiveLabel = label.empty() ? std::string("default") : label;
    state_->savedParameters[effectiveLabel] = model_.getParameters().all();
}

void InMemoryActionExecutor::resetParameters(const std::string& label,
                                             bool refreshNet,
                                             const InMemoryExecutionOptions& opts) {
    const std::string effectiveLabel = label.empty() ? std::string("default") : label;
    const auto found = state_->savedParameters.find(effectiveLabel);
    if (found == state_->savedParameters.end()) {
        throw std::runtime_error("resetParameters label not found: " + effectiveLabel);
    }
    for (const auto& param : found->second) {
        replaceParameter(param);
    }
    evaluateParametersAndRefresh();
    if (state_->network.has_value()) {
        auto savedSession = state_->network->snapshotSimulationSession();
        for (const auto& param : found->second) {
            savedSession.eventParameterValues.erase(param.getName());
        }
        state_->network->replaceSimulationSession(std::move(savedSession));
    }
    if (refreshNet) {
        refreshNetworkForParameterChange(/*preserveCurrentAmounts=*/true,
                                         /*writeImplicitNet=*/false, opts);
    }
}

void InMemoryActionExecutor::setConcentration(const std::string& target,
                                              const std::string& valueText,
                                              bool nextActionIsNetworkFree,
                                              std::optional<double> compiledStaticValue,
                                              const char* errorPrefix,
                                              const InMemoryExecutionOptions& opts) {
    if (!state_->network.has_value() && nextActionIsNetworkFree) {
        ensurePreNetworkOverridesFromModel();
    }
    if (!state_->network.has_value() &&
        (state_->pendingPreNetworkOverrides || !state_->preNetworkOverrides.empty())) {
        const auto symbolicExpr = tryParseParameterExpression(valueText, model_);
        const double value = (!symbolicExpr.has_value() && compiledStaticValue.has_value())
            ? *compiledStaticValue
            : parseScalarValue(valueText, model_);
        if (const auto idx = findPreNetworkOverrideIndex(state_->preNetworkOverrides, target, model_);
            idx.has_value()) {
            state_->preNetworkOverrides[*idx].amount = value;
            state_->preNetworkOverrides[*idx].symbolicAmount = symbolicExpr;
            state_->preNetworkOverrides[*idx].modifiedByConcAction = true;
            return;
        }
        // Fall through to network generation if target is not in initial seeds.
    }

    if (!state_->network.has_value()) {
        ensureNetwork(opts);
    }
    const auto found = findSpeciesIndex(*state_->network, target, model_);
    if (!found.has_value()) {
        throw std::runtime_error(std::string(errorPrefix) + stripQuotes(target));
    }
    const auto symbolicExpr = tryParseParameterExpression(valueText, model_);
    const double value = (!symbolicExpr.has_value() && compiledStaticValue.has_value())
        ? *compiledStaticValue
        : parseScalarValue(valueText, model_);
    if (state_->activeNumericOverrides.size() < state_->network->species.size()) {
        state_->activeNumericOverrides.resize(state_->network->species.size(), false);
    }
    state_->network->species.get(*found).setAmount(value);
    if (symbolicExpr.has_value()) {
        state_->activeConcExpressions[*found] = *symbolicExpr;
        state_->activeNumericOverrides[*found] = false;
    } else {
        state_->activeConcExpressions.erase(*found);
        state_->activeNumericOverrides[*found] = true;
    }
}

void InMemoryActionExecutor::addConcentration(const std::string& target,
                                              const std::string& valueText,
                                              bool nextActionIsNetworkFree,
                                              std::optional<double> compiledStaticValue,
                                              const char* errorPrefix,
                                              const InMemoryExecutionOptions& opts) {
    if (!state_->network.has_value() && nextActionIsNetworkFree) {
        ensurePreNetworkOverridesFromModel();
    }
    if (!state_->network.has_value() &&
        (state_->pendingPreNetworkOverrides || !state_->preNetworkOverrides.empty())) {
        const double value = compiledStaticValue.has_value()
            ? *compiledStaticValue
            : parseScalarValue(valueText, model_);
        if (const auto idx = findPreNetworkOverrideIndex(state_->preNetworkOverrides, target, model_);
            idx.has_value()) {
            auto& entry = state_->preNetworkOverrides[*idx];
            if (entry.symbolicAmount.has_value()) {
                entry.amount = entry.symbolicAmount->evaluate([&](const std::string& name) {
                    return model_.getParameters().evaluate(name);
                });
                entry.symbolicAmount.reset();
            }
            entry.amount += value;
            entry.modifiedByConcAction = true;
            return;
        }
    }

    if (!state_->network.has_value()) {
        ensureNetwork(opts);
    }
    const auto found = findSpeciesIndex(*state_->network, target, model_);
    if (!found.has_value()) {
        throw std::runtime_error(std::string(errorPrefix) + stripQuotes(target));
    }
    const double value = compiledStaticValue.has_value()
        ? *compiledStaticValue
        : parseScalarValue(valueText, model_);
    if (state_->activeNumericOverrides.size() < state_->network->species.size()) {
        state_->activeNumericOverrides.resize(state_->network->species.size(), false);
    }
    state_->network->species.get(*found).setAmount(
        state_->network->species.get(*found).getAmount() + value);
    state_->activeConcExpressions.erase(*found);
    state_->activeNumericOverrides[*found] = true;
}

void InMemoryActionExecutor::saveConcentrations(const std::string& label,
                                                const InMemoryExecutionOptions& opts) {
    const std::string effectiveLabel = label.empty() ? std::string("default") : label;
    if (!state_->network.has_value() &&
        (state_->pendingPreNetworkOverrides || !state_->preNetworkOverrides.empty())) {
        state_->savedConcentrations[effectiveLabel] = captureConcentrationSnapshot();
        return;
    }
    ensureNetwork(opts);
    state_->savedConcentrations[effectiveLabel] = captureConcentrationSnapshot();
}

void InMemoryActionExecutor::resetConcentrations(const std::string& label,
                                                 bool throwOnSeedEvalError,
                                                 const InMemoryExecutionOptions& opts) {
    const std::string effectiveLabel = label.empty() ? std::string("default") : label;
    const auto found = state_->savedConcentrations.find(effectiveLabel);
    if (found == state_->savedConcentrations.end() && effectiveLabel != "default") {
        throw std::runtime_error("resetConcentrations label not found: " + effectiveLabel);
    }
    if (!state_->network.has_value() &&
        found != state_->savedConcentrations.end() &&
        !found->second.preNetworkOverrides.empty()) {
        state_->preNetworkOverrides = found->second.preNetworkOverrides;
        state_->pendingPreNetworkOverrides = true;
        state_->lastSimulationEndTime = found->second.lastSimulationEndTime;
        state_->lastSimulationState = found->second.lastSimulationState;
        return;
    }

    ensureNetwork(opts);
    state_->network->resetSimulationSession();
    state_->lastSimulationState.clear();
    state_->lastSimulationEndTime.reset();
    if (found != state_->savedConcentrations.end()) {
        applyConcentrationSnapshot(
            *state_->network, found->second, /*reevaluateSeedsIfNotRegenerated=*/true);
        if (found->second.simulationSession.has_value()) {
            auto restoredSession = *found->second.simulationSession;
            if (restoredSession.state.size() == state_->network->species.size()) {
                for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
                    restoredSession.state[i] = state_->network->species.get(i).getAmount();
                }
                restoredSession.networkAmountVersions.resize(state_->network->species.size());
                for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
                    restoredSession.networkAmountVersions[i] =
                        state_->network->species.get(i).getAmountVersion();
                }
            }
            state_->network->replaceSimulationSession(std::move(restoredSession));
        }
        state_->lastSimulationEndTime = found->second.lastSimulationEndTime;
        state_->lastSimulationState = found->second.lastSimulationState;
    } else {
        resetActiveConcentrationTracking(state_->network->species.size());
        if (opts.onRefreshLoadedNetSeeds &&
            opts.onRefreshLoadedNetSeeds(model_, *state_->network)) {
            return;
        }
        const compile::CompiledModel currentModel(model_);
        for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
            if (i < currentModel.seeds().size()) {
                try {
                    state_->network->species.get(i).setAmount(
                        normalizedSeedAmount(currentModel, i));
                } catch (const std::exception& error) {
                    if (throwOnSeedEvalError) {
                        throw std::runtime_error(
                            "resetConcentrations could not evaluate seed species " +
                            std::to_string(i + 1) + ": " + error.what());
                    }
                    state_->network->species.get(i).setAmount(0.0);
                }
            } else {
                state_->network->species.get(i).setAmount(0.0);
            }
        }
    }
}

void InMemoryActionExecutor::setVolume(const std::string& target,
                                       double value,
                                       bool refreshNet,
                                       const InMemoryExecutionOptions& opts) {
    if (target.empty()) {
        throw std::runtime_error("setVolume requires a 'target' compartment name");
    }
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error("setVolume requires a finite positive volume value");
    }
    bool found = false;
    for (auto& comp : model_.getCompartments()) {
        if (comp.getName() == target) {
            comp.setVolume(value);
            found = true;
            break;
        }
    }
    if (!found) {
        throw std::runtime_error("setVolume: compartment not found: " + target);
    }
    generator_.markCompiledModelDirty(model_);
    if (refreshNet) {
        refreshNetworkForParameterChange(/*preserveCurrentAmounts=*/true,
                                         /*writeImplicitNet=*/true, opts);
    }
}

void InMemoryActionExecutor::setOption(const std::string& optionName,
                                       const std::string& optionValue,
                                       bool failClosedOnHostFs) {
    if (optionName.empty()) {
        throw std::runtime_error("setOption requires an option name");
    }
    if (failClosedOnHostFs && isHostedDisallowedOption(lowercase(optionName))) {
        throw std::runtime_error(
            "HOST_FS_UNSUPPORTED: setOption('" + optionName +
            "') is disabled in hosted mode");
    }
    model_.setOption(optionName, optionValue);
    generator_.markCompiledModelDirty(model_);
}

void InMemoryActionExecutor::setModelName(const std::string& name) {
    if (name.empty()) {
        throw std::runtime_error("setModelName requires a 'value' argument");
    }
    model_.setModelName(name);
}

void InMemoryActionExecutor::setSubstanceUnits(const std::string& value) {
    if (!value.empty()) {
        model_.setSubstanceUnits(value);
        model_.setOption("substanceUnits", value);
        generator_.markCompiledModelDirty(model_);
    }
}

InMemoryPhaseResult InMemoryActionExecutor::runFiniteSimulationAction(
    const ast::Action& actionOrig,
    std::size_t phaseIndex,
    std::size_t actionIndex,
    const compile::ProtocolAction::SimulationOptions* compiledOptions,
    const InMemoryExecutionOptions& execOpts) {

    ast::Action action = actionOrig;
    if (execOpts.onPrepareSimulateAction) {
        execOpts.onPrepareSimulateAction(actionOrig, action);
    } else {
        const auto argfileText = stripQuotes(readArgument(action, "argfile", ""));
        if (!argfileText.empty()) {
            throw std::runtime_error(
                "HOST_FS_UNSUPPORTED: argfile '" + argfileText +
                "' is disabled in hosted mode");
        }
    }

    const auto actionName = lowercase(action.name);
    if (actionName == "simulate" &&
        action.arguments.find("method") == action.arguments.end() &&
        compiledOptions != nullptr &&
        compiledOptions->methodDiagnostic.has_value()) {
        throw std::runtime_error(compiledOptions->methodDiagnostic->message);
    }
    if (actionName == "simulate" &&
        action.arguments.find("n_steps") != action.arguments.end() &&
        action.arguments.find("n_output_steps") != action.arguments.end()) {
        throw std::runtime_error(
            "'n_steps' and 'n_output_steps' are the same thing, cannot define both. "
            "Please only define one ('n_output_steps' is preferred).");
    }

    const auto method = resolveSimulationMethod(action);
    const auto tEnd = stripQuotes(readArgument(action, "t_end", ""));
    const auto nSteps = stripQuotes(
        readArgument(action, "n_steps", stripQuotes(readArgument(action, "n_output_steps", ""))));

    const auto compiledTimeValue = [&](const std::string& argumentName,
                                      const std::string& effectiveValue)
        -> std::optional<double> {
        if (compiledOptions == nullptr) {
            return std::nullopt;
        }
        const auto inlineValue = actionOrig.arguments.find(argumentName);
        if (inlineValue == actionOrig.arguments.end() ||
            stripQuotes(trim(inlineValue->second)) !=
                stripQuotes(trim(effectiveValue))) {
            return std::nullopt;
        }
        const bool isStart = argumentName == "t_start";
        const auto& diagnostic = isStart
            ? compiledOptions->tStartDiagnostic
            : compiledOptions->tEndDiagnostic;
        if (diagnostic.has_value()) {
            throw std::runtime_error(diagnostic->message);
        }
        return isStart ? compiledOptions->tStart : compiledOptions->tEnd;
    };

    const auto sampleTimesText = readArgument(action, "sample_times", "");
    const bool hasSampleTimes = !trim(stripQuotes(sampleTimesText)).empty();
    const bool hasStepCount = !nSteps.empty();
    if (tEnd.empty() && (!hasSampleTimes || hasStepCount)) {
        throw std::runtime_error(
            "simulate requires t_end, or sample_times when n_steps is omitted");
    }
    if (hasStepCount && tEnd.empty()) {
        throw std::runtime_error("simulate requires t_end when n_steps is provided");
    }

    engine::OdeOptions opts;
    if (!tEnd.empty()) {
        const auto compiledValue = compiledTimeValue("t_end", tEnd);
        opts.tEnd = compiledValue.has_value()
            ? *compiledValue
            : parseScalarValue(tEnd, model_);
    }
    if (!nSteps.empty()) {
        const auto inlineSteps = actionOrig.arguments.find("n_steps");
        const bool usesCompiledInlineValue = compiledOptions != nullptr &&
            inlineSteps != actionOrig.arguments.end() &&
            stripQuotes(trim(inlineSteps->second)) == stripQuotes(trim(nSteps));
        const bool finiteOdeOrSsaMethod =
            method == "cvode" || method == "cvode_sparse" || method == "ssa" ||
            method == "euler" || method == "rk4";
        if (!finiteOdeOrSsaMethod) {
            opts.nSteps = parseNonNegativeCount(nSteps, model_, "n_steps");
        } else {
            if (usesCompiledInlineValue &&
                compiledOptions->nStepsDiagnostic.has_value()) {
                throw std::runtime_error(compiledOptions->nStepsDiagnostic->message);
            }
            if (usesCompiledInlineValue && compiledOptions->nSteps.has_value()) {
                opts.nSteps = *compiledOptions->nSteps;
            } else {
                opts.nSteps = parseSimulationStepCount(nSteps, model_);
            }
        }
        if (opts.nSteps == 0) {
            throw std::runtime_error("n_steps must be positive");
        }
    } else if (compiledOptions != nullptr && compiledOptions->nSteps.has_value()) {
        opts.nSteps = *compiledOptions->nSteps;
    }
    if (opts.nSteps > kMaxSimSteps) {
        throw std::runtime_error(
            "n_steps exceeds maximum supported step count (" +
            std::to_string(kMaxSimSteps) + ")");
    }

    const auto tStartText = readArgument(action, "t_start", "");
    if (!tStartText.empty()) {
        const auto compiledValue = compiledTimeValue("t_start", tStartText);
        opts.tStart = compiledValue.has_value()
            ? *compiledValue
            : parseScalarValue(tStartText, model_);
    }

    if (hasSampleTimes && hasStepCount) {
        if (execOpts.onWarning) {
            execOpts.onWarning("WARNING: n_steps and sample_times both defined. n_steps takes precedence.");
        }
    } else if (hasSampleTimes) {
        if (compiledOptions != nullptr &&
            compiledOptions->sampleTimesDiagnostic.has_value()) {
            throw std::runtime_error(compiledOptions->sampleTimesDiagnostic->message);
        }
        opts.sampleTimes = parseSampleTimes(sampleTimesText, model_);
        if (actionName == "simulate" && opts.sampleTimes.size() < 3) {
            throw std::runtime_error(
                "'sample_times' array must contain 3 or more points");
        }
        if (tEnd.empty()) {
            opts.tEnd = opts.sampleTimes.back();
        } else if (opts.sampleTimes.back() > opts.tEnd) {
            throw std::runtime_error("sample_times cannot extend beyond t_end");
        } else if (opts.sampleTimes.back() < opts.tEnd) {
            opts.sampleTimes.push_back(opts.tEnd);
        }
        if (opts.sampleTimes.front() < opts.tStart) {
            throw std::runtime_error("sample_times cannot occur before t_start");
        }
        opts.nSteps = opts.sampleTimes.size() > 1
            ? opts.sampleTimes.size() - 1
            : 1;
    }

    if (method == "cvode") {
        opts.method = "cvode";
    } else if (method == "cvode_sparse") {
        opts.method = "cvode";
        opts.sparse = true;
    } else if (method == "ssa") {
        opts.method = "ssa";
    } else if (method == "euler") {
        opts.method = "euler";
    } else if (method == "rk4") {
        opts.method = "rk4";
    } else if (method == "pla") {
        opts.method = "pla";
    } else if (method == "psa") {
        opts.method = "psa";
    } else {
        throw std::runtime_error(
            "simulate: unsupported finite-network method: " + method);
    }

    const auto printActiveText = lowercase(
        stripQuotes(readArgument(action, "print_n_species_active", "0")));
    const bool printActiveSpecies = printActiveText != "" && printActiveText != "0";
    if (printActiveSpecies && opts.method != "cvode" && opts.method != "euler" &&
        opts.method != "rk4" && opts.method != "ssa") {
        throw std::runtime_error(
            "print_n_species_active is currently supported only for ODE and single-trajectory SSA methods");
    }

    std::optional<unsigned int> explicitSeed;
    {
        const auto seedText = readArgument(action, "seed", "");
        if (!seedText.empty()) {
            opts.seed = parseBoundedInt<unsigned int>(
                seedText, model_, 0u, std::numeric_limits<unsigned int>::max(), "seed");
            explicitSeed = opts.seed;
        }
    }

    {
        constexpr std::size_t kMaxBatchSize = 10000000;
        const auto batchText = stripQuotes(readArgument(action, "batch_size", "0"));
        if (!batchText.empty() && batchText != "0") {
            const auto batchVal = parseBoundedInt<std::size_t>(
                batchText, model_, 0, kMaxBatchSize, "batch_size");
            if (batchVal > 0 && opts.method != "ssa") {
                throw std::runtime_error("batch_size requires method=>'ssa'");
            }
            if (batchVal > 0 && batchVal < 2) {
                throw std::runtime_error(
                    "batch_size must be >= 2 when specified (use 0 or omit for single-trajectory SSA)");
            }
            opts.batchSize = batchVal;
        }
        const auto batchGpuText = lowercase(stripQuotes(readArgument(action, "batch_gpu", "1")));
        opts.batchGpuPreferred = (batchGpuText != "0" && batchGpuText != "false");
        opts.batchGpuBackend = lowercase(stripQuotes(readArgument(action, "batch_gpu_backend", "auto")));
        if (opts.batchGpuBackend != "auto" && opts.batchGpuBackend != "cuda" &&
            opts.batchGpuBackend != "metal" && opts.batchGpuBackend != "none") {
            throw std::runtime_error(
                "batch_gpu_backend must be 'auto', 'cuda', 'metal', or 'none'");
        }
    }
    if (printActiveSpecies && opts.method == "ssa" && opts.batchSize > 0) {
        throw std::runtime_error(
            "print_n_species_active does not support batch SSA");
    }

    // BNG2's Perl action path defaults both CVODE tolerances to 1e-8. Keep
    // that action-level contract here without changing the stricter defaults
    // used by OdeOptions and the direct Python API.
    const auto atolText = readArgument(action, "atol", "");
    if (!atolText.empty()) {
        opts.atol = parseScalarValue(atolText, model_);
    } else if (compiledOptions != nullptr && compiledOptions->atol.has_value()) {
        opts.atol = *compiledOptions->atol;
    } else {
        opts.atol = 1e-8;
    }
    if (const auto decision = bng::compile::positiveToleranceError(opts.atol)) {
        throw std::runtime_error("atol " + *decision);
    }

    const auto rtolText = readArgument(action, "rtol", "");
    if (!rtolText.empty()) {
        opts.rtol = parseScalarValue(rtolText, model_);
    } else if (compiledOptions != nullptr && compiledOptions->rtol.has_value()) {
        opts.rtol = *compiledOptions->rtol;
    }
    if (const auto decision = bng::compile::positiveToleranceError(opts.rtol)) {
        throw std::runtime_error("rtol " + *decision);
    }

    const auto maxStepText = readArgument(action, "max_step", "");
    if (!maxStepText.empty()) {
        opts.maxStep = parseScalarValue(maxStepText, model_);
    } else if (compiledOptions != nullptr && compiledOptions->maxStep.has_value()) {
        opts.maxStep = *compiledOptions->maxStep;
    }
    if (const auto decision = bng::compile::nonNegativeOptionError(opts.maxStep, "max_step")) {
        throw std::runtime_error(*decision);
    }

    const auto steadyStateText = lowercase(stripQuotes(readArgument(action, "steady_state", "0")));
    opts.steadyState = (steadyStateText == "1" || steadyStateText == "true");
    if (compiledOptions != nullptr && compiledOptions->steadyState.has_value()) {
        opts.steadyState = *compiledOptions->steadyState;
    }
    if (opts.steadyState) {
        opts.steadyStateTol = opts.atol;
    }
    const auto steadyStateTolText = readArgument(action, "steady_state_tol", "");
    if (!steadyStateTolText.empty()) {
        opts.steadyStateTol = parseScalarValue(steadyStateTolText, model_);
    } else if (compiledOptions != nullptr && compiledOptions->steadyStateTol.has_value()) {
        opts.steadyStateTol = *compiledOptions->steadyStateTol;
    }
    if (const auto decision = bng::compile::positiveToleranceError(opts.steadyStateTol)) {
        throw std::runtime_error("steady_state_tol " + *decision);
    }

    opts.stopIf = stripQuotes(readArgument(action, "stop_if", ""));
    if (compiledOptions != nullptr && compiledOptions->stopIf.has_value() && opts.stopIf.empty()) {
        opts.stopIf = *compiledOptions->stopIf;
    }

    const auto printCDATText = lowercase(stripQuotes(
        readArgument(action, "print_CDAT", readArgument(action, "print_cdat", "1"))));
    opts.printCDAT = (printCDATText != "0" && printCDATText != "false");
    if (compiledOptions != nullptr && compiledOptions->printConcentrations.has_value()) {
        opts.printCDAT = *compiledOptions->printConcentrations;
    }

    const auto printFunctionsText = lowercase(stripQuotes(readArgument(action, "print_functions", "0")));
    opts.printFunctions = (printFunctionsText == "1" || printFunctionsText == "true");
    if (compiledOptions != nullptr && compiledOptions->printFunctions.has_value()) {
        opts.printFunctions = *compiledOptions->printFunctions;
    }

    const auto binaryOutputText = lowercase(stripQuotes(readArgument(action, "binary_output", "0")));
    opts.binaryOutput = (binaryOutputText == "1" || binaryOutputText == "true");

    const auto continueText = lowercase(stripQuotes(readArgument(action, "continue", "0")));
    bool continueRequested = (continueText == "1" || continueText == "true");
    if (compiledOptions != nullptr && compiledOptions->continueSimulation.has_value()) {
        continueRequested = *compiledOptions->continueSimulation;
    }
    const bool continueSimulation =
        continueRequested && state_->lastSimulationEndTime.has_value();
    opts.continueSimulation = continueSimulation;

    if (continueSimulation && tStartText.empty() && state_->lastSimulationEndTime.has_value()) {
        opts.tStart = *state_->lastSimulationEndTime;
        if (actionName != "simulate" && !tEnd.empty() && !hasSampleTimes &&
            opts.tEnd > 0.0 && opts.tEnd <= *state_->lastSimulationEndTime) {
            opts.tEnd += *state_->lastSimulationEndTime;
        }
    }

    const bool explicitlySetsSaveProgress =
        action.arguments.find("save_progress") != action.arguments.end();
    const bool explicitlySetsPrintNet =
        action.arguments.find("print_net") != action.arguments.end();
    if (explicitlySetsSaveProgress && explicitlySetsPrintNet) {
        throw std::runtime_error(
            "'print_net' and 'save_progress' are the same thing, cannot define both. "
            "Please only define one ('save_progress' is preferred).");
    }

    const auto saveProgressText = lowercase(stripQuotes(readArgument(action, "save_progress", "0")));
    opts.saveProgress = (saveProgressText == "1" || saveProgressText == "true");
    if (compiledOptions != nullptr && compiledOptions->saveProgress.has_value()) {
        opts.saveProgress = *compiledOptions->saveProgress;
    }

    const auto printNetText = lowercase(stripQuotes(readArgument(action, "print_net", "0")));
    opts.printNet = (printNetText == "1" || printNetText == "true");
    if (compiledOptions != nullptr && compiledOptions->printNet.has_value()) {
        opts.printNet = *compiledOptions->printNet;
    }

    const auto printEndText = lowercase(stripQuotes(readArgument(action, "print_end", "0")));
    opts.printEnd = (printEndText == "1" || printEndText == "true");
    if (compiledOptions != nullptr && compiledOptions->printEnd.has_value()) {
        opts.printEnd = *compiledOptions->printEnd;
    } else if (compiledOptions != nullptr && compiledOptions->printOnStop.has_value()) {
        opts.printEnd = *compiledOptions->printOnStop;
    }

    opts.netfile = stripQuotes(readArgument(action, "netfile", ""));
    if (compiledOptions != nullptr && compiledOptions->netfile.has_value() && opts.netfile.empty()) {
        opts.netfile = *compiledOptions->netfile;
    }
    if (!opts.netfile.empty()) {
        if (!endsWithCaseInsensitive(opts.netfile, ".net")) {
            throw std::runtime_error("File " + opts.netfile + " does not have .net suffix");
        }
        if (execOpts.failClosedOnHostFs && !execOpts.onLoadNetfile) {
            throw std::runtime_error(
                "HOST_FS_UNSUPPORTED: netfile '" + opts.netfile + "' is disabled in hosted mode");
        }
    }

    const auto expandMode = stripQuotes(readArgument(action, "expand", "lazy"));
    if (expandMode != "lazy" && expandMode != "layered") {
        throw std::runtime_error("Unrecognized expand method " + expandMode);
    }

    const auto outputStepIntervalText = readArgument(action, "output_step_interval", "");
    if (!outputStepIntervalText.empty()) {
        opts.outputStepInterval = parseNonNegativeCount(
            outputStepIntervalText, model_, "output_step_interval");
    } else if (compiledOptions != nullptr && compiledOptions->outputStepInterval.has_value()) {
        opts.outputStepInterval = *compiledOptions->outputStepInterval;
    }

    if (compiledOptions != nullptr && compiledOptions->maxSimStepsDiagnostic.has_value()) {
        throw std::runtime_error(compiledOptions->maxSimStepsDiagnostic->message);
    }
    const auto maxSimStepsText = readArgument(action, "max_sim_steps", "");
    if (!maxSimStepsText.empty()) {
        opts.maxSimSteps = parseNonNegativeCount(
            maxSimStepsText, model_, "max_sim_steps");
        opts.maxSimStepsSpecified = true;
    } else if (compiledOptions != nullptr && compiledOptions->maxSimSteps.has_value()) {
        opts.maxSimSteps = *compiledOptions->maxSimSteps;
        opts.maxSimStepsSpecified = true;
    }

    const auto maxEventsText = readArgument(
        action, "max_events",
        readArgument(action, "maxEvents", readArgument(action, "max_steps", "")));
    bool actionSpecifiedMaxEvents = false;
    if (!maxEventsText.empty()) {
        const auto maxEventsVal = parseNonNegativeCount(maxEventsText, model_, "max_events");
        actionSpecifiedMaxEvents = true;
        if (!opts.maxSimStepsSpecified || maxEventsVal <= opts.maxSimSteps) {
            opts.maxSimSteps = maxEventsVal;
            opts.maxEventsSpecified = true;
        }
        opts.maxSimStepsSpecified = true;
    }

    const auto recordFiringsText = readArgument(action, "record_firings", "");
    if (!recordFiringsText.empty()) {
        opts.recordFirings = parseBoolean(recordFiringsText);
    } else {
        opts.recordFirings = execOpts.recordFirings;
    }
    const auto maxFiringEventsText = readArgument(action, "max_firing_events", "");
    if (!maxFiringEventsText.empty()) {
        opts.maxFiringEvents = parseNonNegativeCount(
            maxFiringEventsText, model_, "max_firing_events");
    } else {
        opts.maxFiringEvents = execOpts.maxFiringEvents;
    }

    if (compiledOptions != nullptr && compiledOptions->maxNumStepsDiagnostic.has_value()) {
        throw std::runtime_error(compiledOptions->maxNumStepsDiagnostic->message);
    }
    const auto maxNumStepsText = readArgument(action, "max_num_steps", "");
    if (!maxNumStepsText.empty()) {
        opts.maxNumSteps = parseNonNegativeCount(
            maxNumStepsText, model_, "max_num_steps");
    } else if (compiledOptions != nullptr && compiledOptions->maxNumSteps.has_value()) {
        opts.maxNumSteps = *compiledOptions->maxNumSteps;
    }

    const auto sparseText = lowercase(stripQuotes(readArgument(action, "sparse", "0")));
    if (!action.arguments.count("sparse") && method == "cvode_sparse") {
        opts.sparse = true;
    } else if (sparseText == "1" || sparseText == "true") {
        opts.sparse = true;
    }
    if (compiledOptions != nullptr && compiledOptions->sparse.has_value()) {
        opts.sparse = *compiledOptions->sparse;
    }

    const auto evalExprText = lowercase(stripQuotes(readArgument(action, "evaluate_expressions", "1")));
    opts.evaluateExpressions = (evalExprText != "0" && evalExprText != "false");

    if (compiledOptions != nullptr && compiledOptions->checkProductScaleDiagnostic.has_value()) {
        throw std::runtime_error(compiledOptions->checkProductScaleDiagnostic->message);
    }
    bool checkProductScaleSpecified = false;
    const auto checkProdScaleText = readArgument(action, "check_product_scale", "");
    if (!checkProdScaleText.empty()) {
        checkProductScaleSpecified = true;
        opts.checkProductScale = parseScalarValue(checkProdScaleText, model_);
        if (!std::isfinite(opts.checkProductScale) || opts.checkProductScale < 0.0) {
            throw std::runtime_error(
                "check_product_scale must be finite and non-negative");
        }
    } else if (compiledOptions != nullptr && compiledOptions->checkProductScale.has_value()) {
        checkProductScaleSpecified = true;
        opts.checkProductScale = *compiledOptions->checkProductScale;
    }

    if (compiledOptions != nullptr && compiledOptions->poplevelDiagnostic.has_value()) {
        throw std::runtime_error(compiledOptions->poplevelDiagnostic->message);
    }

    const bool isOdeMethod = opts.method == "cvode" || opts.method == "euler" ||
                             opts.method == "rk4";
    if (!isOdeMethod && (opts.maxStep > 0.0 || opts.maxNumSteps > 0 || opts.steadyState || opts.sparse)) {
        throw std::runtime_error(
            "max_step, max_num_steps, steady_state, and sparse require an ODE simulation method");
    }
    if (!isOdeMethod && opts.method != "ssa" && opts.method != "psa" && opts.method != "pla" && !opts.stopIf.empty()) {
        throw std::runtime_error("stop_if requires an ODE, SSA, PSA, or PLA simulation method");
    }
    if (!isOdeMethod && opts.method != "ssa" && opts.method != "psa" && opts.method != "pla" && hasSampleTimes) {
        throw std::runtime_error(
            "sample_times requires an ODE, SSA, PSA, or PLA simulation method");
    }
    if (opts.method != "ssa" && opts.outputStepInterval > 0) {
        throw std::runtime_error(
            "output_step_interval requires an SSA simulation method");
    }
    if (opts.method != "ssa" && opts.method != "psa" &&
        (opts.maxSimSteps > 0 || opts.maxSimStepsSpecified)) {
        throw std::runtime_error(
            actionSpecifiedMaxEvents
                ? "max_events requires an SSA or PSA simulation method"
                : "max_sim_steps requires an SSA or PSA simulation method");
    }
    if (!isOdeMethod && opts.method != "psa" && opts.checkProductScale > 0.0) {
        throw std::runtime_error(
            "check_product_scale requires an ODE or PSA simulation method");
    }
    const auto poplevelCheckText = readArgument(action, "poplevel", "");
    if (!poplevelCheckText.empty() && opts.method != "psa") {
        throw std::runtime_error("poplevel requires a PSA simulation method");
    }

    // Apply execution-level budgets for SSA/PSA (never overriding tighter action caps).
    if (opts.method == "ssa" || opts.method == "psa") {
        if (execOpts.maxEventsBudget.has_value()) {
            if (!opts.maxSimStepsSpecified || *execOpts.maxEventsBudget < opts.maxSimSteps) {
                opts.maxSimSteps = *execOpts.maxEventsBudget;
                opts.maxEventsSpecified = true;
            }
            opts.maxSimStepsSpecified = true;
        }
        if (execOpts.maxSimStepsBudget.has_value()) {
            if (!opts.maxSimStepsSpecified || *execOpts.maxSimStepsBudget < opts.maxSimSteps) {
                opts.maxSimSteps = *execOpts.maxSimStepsBudget;
                if (!actionSpecifiedMaxEvents && !execOpts.maxEventsBudget.has_value()) {
                    opts.maxEventsSpecified = false;
                }
            }
            opts.maxSimStepsSpecified = true;
        }
    }

    if (execOpts.failClosedOnHostFs) {
        if (opts.saveProgress || opts.printNet || opts.binaryOutput) {
            throw std::runtime_error(
                "HOST_FS_UNSUPPORTED: host filesystem I/O options (save_progress, print_net, binary_output) are disabled in hosted mode");
        }
    }

    if (!opts.sampleTimes.empty() && opts.sampleTimes.front() > opts.tStart) {
        opts.sampleTimes.insert(opts.sampleTimes.begin(), opts.tStart);
        opts.nSteps = opts.sampleTimes.size() - 1;
    }

    if (!opts.netfile.empty() && execOpts.onLoadNetfile) {
        execOpts.onLoadNetfile(action, opts.netfile);
    } else {
        ensureNetwork(execOpts);
    }

    if (execOpts.onValidateTfun) {
        execOpts.onValidateTfun(model_);
    } else if (execOpts.failClosedOnHostFs && hasFileBackedTfun(model_)) {
        throw std::runtime_error(
            "HOST_FS_UNSUPPORTED: file-backed tfun() is disabled in hosted mode");
    }

    auto& network = *state_->network;
    const std::string backendArg = stripQuotes(readArgument(action, "backend", ""));

    double poplevel = 0.0;
    const bool pScaleChecker = checkProductScaleSpecified ? (opts.checkProductScale != 0.0) : true;
    if (opts.method == "psa") {
        if (compiledOptions != nullptr && compiledOptions->poplevelDiagnostic.has_value()) {
            throw std::runtime_error(compiledOptions->poplevelDiagnostic->message);
        }
        double defaultPoplevel = 0.0;
        if (compiledOptions != nullptr && compiledOptions->poplevel.has_value()) {
            defaultPoplevel = *compiledOptions->poplevel;
        }
        const auto poplevelText = readArgument(action, "poplevel", formatScalar(defaultPoplevel));
        poplevel = parseScalarValue(poplevelText, model_);
        if (const auto decision = bng::compile::poplevelDecisionError(poplevel)) {
            throw std::runtime_error(*decision);
        }
    }

    engine::OdeResult result;
    bool handledByBackendHook = false;
    if (execOpts.onSimulateBackend) {
        handledByBackendHook = execOpts.onSimulateBackend(
            action, opts, backendArg, result, poplevel, pScaleChecker);
    }
    if (!handledByBackendHook) {
        if (opts.method == "pla") {
            std::string defaultPlaConfig = "fEuler|pre-neg:sb|eps=0.03";
            if (compiledOptions != nullptr && compiledOptions->plaConfig.has_value()) {
                defaultPlaConfig = *compiledOptions->plaConfig;
            }
            const auto plaConfigStr = stripQuotes(readArgument(action, "pla_config", defaultPlaConfig));
            if (execOpts.onSimulatePlaPsa) {
                result = execOpts.onSimulatePlaPsa("pla", opts, plaConfigStr, poplevel, pScaleChecker);
            } else {
                auto plaConfig = engine::PlaConfig::parse(plaConfigStr);
                engine::PlaSimulator simulator(model_, network);
                result = simulator.simulate(opts, plaConfig);
            }
        } else if (opts.method == "psa") {
            if (execOpts.onSimulatePlaPsa) {
                result = execOpts.onSimulatePlaPsa("psa", opts, "", poplevel, pScaleChecker);
            } else {
                engine::PsaSimulator simulator(model_, network);
                result = simulator.simulate(opts, poplevel, pScaleChecker);
            }
        } else {
            engine::OdeIntegrator integrator(model_, network);
            if (execOpts.onPrepareIntegrator) {
                execOpts.onPrepareIntegrator(model_, integrator);
            }
            result = integrator.integrate(opts);
        }
    }

    if (!result.concentrations.empty()) {
        state_->lastSimulationState = result.concentrations.back();
        for (std::size_t i = 0; i < network.species.size() && i < state_->lastSimulationState.size(); ++i) {
            network.species.get(i).setAmount(state_->lastSimulationState[i]);
        }
    }
    state_->lastSimulationEndTime = result.timePoints.empty()
        ? opts.tEnd
        : result.timePoints.back();

    if (opts.method == "pla" || opts.method == "psa") {
        auto session = network.snapshotSimulationSession();
        session.initialized = true;
        if (session.history.empty()) {
            session.startTime = opts.tStart;
            session.initialState = result.concentrations.empty()
                ? std::vector<double>(network.species.size(), 0.0)
                : result.concentrations.front();
        }
        session.currentTime = state_->lastSimulationEndTime.value_or(opts.tEnd);
        if (!state_->lastSimulationState.empty()) {
            session.state = state_->lastSimulationState;
        } else {
            session.state.resize(network.species.size());
            for (std::size_t i = 0; i < network.species.size(); ++i) {
                session.state[i] = network.species.get(i).getAmount();
            }
        }
        session.networkAmountVersions.resize(network.species.size());
        for (std::size_t i = 0; i < network.species.size(); ++i) {
            session.networkAmountVersions[i] = network.species.get(i).getAmountVersion();
        }
        if (session.reactionDelays.size() != network.reactions.size()) {
            session.reactionDelays.assign(network.reactions.size(), 0.0);
        }
        session.ssaHazardInitialized = false;
        session.ssaRemainingHazard = 0.0;
        engine::SimulationSession::HistoryPoint point;
        point.time = session.currentTime;
        point.state = session.state;
        point.derivative.assign(network.species.size(), 0.0);
        for (const auto& parameter : model_.getParameters().all()) {
            try {
                point.parameters[parameter.getName()] =
                    model_.getParameters().evaluate(parameter.getName(), session.currentTime);
            } catch (...) {}
        }
        for (const auto& comp : model_.getCompartments()) {
            double vol = comp.getVolume();
            if (comp.getVolumeExpression().has_value()) {
                try {
                    vol = comp.getVolumeExpression()->evaluate(
                        [&](const std::string& pName) {
                            return model_.getParameters().evaluate(pName, session.currentTime);
                        },
                        session.currentTime);
                } catch (...) {}
            }
            point.parameters[std::string("\x1f__bng3_comp_vol__") + comp.getName()] = vol;
        }
        if (!session.history.empty() &&
            std::abs(session.history.back().time - point.time) <= 1e-14) {
            session.history.back() = std::move(point);
        } else {
            session.history.push_back(std::move(point));
        }
        network.replaceSimulationSession(std::move(session));
    }

    if (execOpts.onSimulationOutput) {
        execOpts.onSimulationOutput(action, opts, result, continueSimulation, printActiveSpecies);
    }

    markPostSimulationConcentrations();

    InMemoryPhaseResult phase;
    phase.phaseIndex = phaseIndex;
    phase.actionIndex = actionIndex;
    phase.actionName = action.name;
    phase.suffix = stripQuotes(trim(readArgument(action, "suffix", "")));
    if (phase.suffix.empty() && compiledOptions != nullptr &&
        compiledOptions->suffix.has_value()) {
        phase.suffix = *compiledOptions->suffix;
    }
    phase.method = opts.method;
    phase.engineCore = (opts.method == "cvode" && opts.sparse)
        ? std::string("cvode_sparse")
        : opts.method;
    phase.solver = phase.engineCore;
    phase.seed = explicitSeed;
    phase.continueSimulation = continueSimulation;
    phase.tStart = opts.tStart;
    phase.tEnd = opts.tEnd;
    phase.odeResult = std::move(result);
    phase.speciesNames = collectSpeciesNames(network);
    phase.observableNames = collectObservableNames(model_);
    phase.functionNames = collectZeroArgFunctionNames(model_);
    return phase;
}

bool InMemoryActionExecutor::hasNetworkConcentrationOverrides() const {
    if (!state_->network.has_value()) return false;
    if (!state_->activeConcExpressions.empty()) return true;
    return std::any_of(state_->activeNumericOverrides.begin(),
                       state_->activeNumericOverrides.end(),
                       [](bool overridden) { return overridden; });
}

std::string InMemoryActionExecutor::exportBngl(bool includeNetwork,
                                               bool evaluateExpressions) const {
    io::BnglWriter::Options opts;
    opts.includeComments = true;
    opts.includeActions = false;
    opts.evaluateExpressions = evaluateExpressions;

    std::string bngl = io::BnglWriter::write(
        model_,
        (includeNetwork && state_->network.has_value()) ? &(*state_->network) : nullptr,
        opts);

    if ((state_->network.has_value() && hasNetworkConcentrationOverrides()) ||
        state_->pendingPreNetworkOverrides) {
        auto formatAmt = [](double amount) {
            std::ostringstream oss;
            if (std::floor(amount) == amount &&
                std::abs(amount) <= 9007199254740992.0) {
                oss << static_cast<long long>(amount);
            } else {
                oss << std::setprecision(17) << amount;
            }
            return oss.str();
        };
        const bool liveUnitsActive =
            compile::unitMode(model_) != compile::UnitMode::Off ||
            !model_.getUnitDefaults().empty();
        std::ostringstream seedBlock;
        seedBlock << "begin seed species\n";
        if (state_->network.has_value() && hasNetworkConcentrationOverrides()) {
            const auto seedCount = model_.getSeedSpecies().size();
            for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
                const auto& sp = state_->network->species.get(i);
                const bool hasExpr = state_->activeConcExpressions.count(i) > 0;
                const bool hasNum = i < state_->activeNumericOverrides.size() &&
                                    state_->activeNumericOverrides[i];
                if (i >= seedCount && sp.getAmount() == 0.0 &&
                    !sp.isConstant() && !hasExpr && !hasNum) {
                    continue;
                }
                seedBlock << "  ";
                if (!sp.getCompartment().empty()) {
                    seedBlock << "@" << sp.getCompartment() << ":";
                }
                if (sp.isConstant()) seedBlock << "$";
                seedBlock << sp.getSpeciesGraph().toString() << " ";
                if (hasExpr && !evaluateExpressions) {
                    seedBlock << state_->activeConcExpressions.at(i).toString();
                } else if (hasExpr || hasNum || i >= seedCount || evaluateExpressions) {
                    seedBlock << formatAmt(sp.getAmount());
                    if (liveUnitsActive) seedBlock << " [item]";
                } else {
                    const auto& origSeed = model_.getSeedSpecies()[i];
                    seedBlock << origSeed.getAmount().toString();
                    if (origSeed.hasUnit()) {
                        seedBlock << " [" << origSeed.getUnitName() << "]";
                    }
                }
                seedBlock << "\n";
            }
        } else if (state_->pendingPreNetworkOverrides) {
            for (const auto& entry : state_->preNetworkOverrides) {
                seedBlock << "  ";
                if (!entry.compartment.empty() &&
                    entry.pattern.find('@') == std::string::npos) {
                    seedBlock << "@" << entry.compartment << ":";
                }
                if (entry.constant) seedBlock << "$";
                seedBlock << entry.pattern << " ";
                if (entry.symbolicAmount.has_value() && !evaluateExpressions) {
                    seedBlock << entry.symbolicAmount->toString();
                } else {
                    seedBlock << formatAmt(entry.amount);
                    if (liveUnitsActive) seedBlock << " [item]";
                }
                seedBlock << "\n";
            }
        }
        seedBlock << "end seed species\n";
        const auto beginPos = bngl.find("begin seed species");
        if (beginPos != std::string::npos) {
            const auto endPos = bngl.find("end seed species", beginPos);
            if (endPos != std::string::npos) {
                auto afterEnd = endPos + std::string("end seed species").size();
                if (afterEnd < bngl.size() && bngl[afterEnd] == '\n') {
                    ++afterEnd;
                }
                bngl.replace(beginPos, afterEnd - beginPos, seedBlock.str());
            }
        }
    }
    return bngl;
}

std::string InMemoryActionExecutor::exportGraph(const std::string& type,
                                                const std::string& format,
                                                const InMemoryExecutionOptions& opts) {
    const auto vizType = lowercase(type);
    const auto outFmt = lowercase(format);
    if (vizType == "contactmap" || vizType == "contact_map") {
        const auto& doc = generator_.document();
        if (!doc.valid()) {
            throw std::runtime_error("cannot build contact map from invalid compiled model");
        }
        auto cm = io::ContactMapWriter::buildContactMap(doc.model());
        if (outFmt == "dot") return io::ContactMapWriter::toDOT(cm);
        return io::ContactMapWriter::toGML(cm);
    }
    if (vizType == "regulatory") {
        ensureNetwork(opts);
        const auto& doc = generator_.document();
        if (!doc.valid()) {
            throw std::runtime_error("cannot build regulatory graph from invalid compiled model");
        }
        auto rg = io::RegulatoryGraphWriter::build(doc.model(), *state_->network);
        return io::RegulatoryGraphWriter::toGML(rg);
    }
    if (vizType == "reaction_network") {
        ensureNetwork(opts);
        auto rxg = io::ReactionNetworkGraphWriter::build(*state_->network);
        return io::ReactionNetworkGraphWriter::toGML(rxg);
    }
    if (vizType == "process") {
        ensureNetwork(opts);
        auto pg = io::ProcessGraphWriter::build(*state_->network);
        return io::ProcessGraphWriter::toGML(pg);
    }
    if (vizType == "rinf" || vizType == "rule_influence") {
        ensureNetwork(opts);
        auto ri = io::RuleInfluenceGraphWriter::build(*state_->network);
        return io::RuleInfluenceGraphWriter::toGML(ri);
    }
    throw std::runtime_error("Unsupported in-memory graph export type: " + type);
}

ActionYield InMemoryActionExecutor::buildNfYield(const ast::Action& action,
                                                 std::size_t phaseIndex,
                                                 std::size_t actionIndex) {
    ActionYield yield;
    yield.status = ActionYieldStatus::YieldNfPhase;
    yield.yieldId = "yield_" + std::to_string(++state_->yieldCounter);
    yield.phaseIndex = phaseIndex;
    yield.actionIndex = actionIndex;
    yield.actionName = action.name;
    yield.targetModule = "bng3_nf";
    yield.bnglSource = exportBngl(/*includeNetwork=*/false, /*evaluateExpressions=*/false);

    for (const auto& param : model_.getParameters().all()) {
        yield.parameterOverrides[param.getName()] = param.getValue();
    }
    for (const auto& comp : model_.getCompartments()) {
        yield.compartmentOverrides[comp.getName()] = comp.getVolume();
    }
    if (state_->network.has_value()) {
        for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
            const auto& sp = state_->network->species.get(i);
            std::string key;
            if (!sp.getCompartment().empty()) {
                key += "@" + sp.getCompartment() + ":";
            }
            if (sp.isConstant()) key += "$";
            key += sp.getSpeciesGraph().toString();
            yield.speciesOverrides[key] = sp.getAmount();
        }
    } else if (state_->pendingPreNetworkOverrides) {
        for (const auto& entry : state_->preNetworkOverrides) {
            std::string key;
            if (!entry.compartment.empty() &&
                entry.pattern.find('@') == std::string::npos) {
                key += "@" + entry.compartment + ":";
            }
            if (entry.constant) key += "$";
            key += entry.pattern;
            yield.speciesOverrides[key] = entry.amount;
        }
    }

    auto& po = yield.phaseOptions;
    po.method = resolveSimulationMethod(action);
    po.engine = lowercase(stripQuotes(trim(readArgument(action, "engine", ""))));
    const bool continueRequested = parseBoolean(readArgument(action, "continue", "0"));
    po.continueSimulation = continueRequested && state_->lastSimulationEndTime.has_value();

    const auto tStartText = stripQuotes(readArgument(action, "t_start", ""));
    po.tStart = tStartText.empty()
        ? (po.continueSimulation ? state_->lastSimulationEndTime.value_or(0.0) : 0.0)
        : parseScalarValue(tStartText, model_);
    const auto tEndText = stripQuotes(readArgument(action, "t_end", ""));
    po.tEnd = tEndText.empty() ? 10.0 : parseScalarValue(tEndText, model_);
    const auto nStepsText = stripQuotes(
        readArgument(action, "n_steps", readArgument(action, "n_output_steps", "20")));
    po.nSteps = parseNonNegativeCount(nStepsText, model_, "n_steps");
    const auto seedText = stripQuotes(readArgument(action, "seed", ""));
    if (!seedText.empty()) {
        po.seed = parseBoundedInt<unsigned int>(
            seedText, model_, 0u, std::numeric_limits<unsigned int>::max(), "seed");
    }
    const auto maxEventsText = stripQuotes(readArgument(
        action, "max_events", readArgument(action, "maxEvents", "")));
    if (!maxEventsText.empty()) {
        po.maxEvents = parseNonNegativeCount(maxEventsText, model_, "max_events");
    }
    const auto maxSimStepsText = stripQuotes(readArgument(action, "max_sim_steps", ""));
    if (!maxSimStepsText.empty()) {
        po.maxSimSteps = parseNonNegativeCount(maxSimStepsText, model_, "max_sim_steps");
    }
    const auto utlText = stripQuotes(readArgument(action, "utl", ""));
    if (!utlText.empty()) {
        po.utl = parseBoundedInt<int>(utlText, model_, 0, std::numeric_limits<int>::max(), "utl");
    }
    const auto gmlText = stripQuotes(readArgument(action, "gml", ""));
    if (!gmlText.empty() && lowercase(gmlText) != "auto" &&
        lowercase(gmlText) != "none" && lowercase(gmlText) != "nolimit") {
        po.gml = parseBoundedInt<int>(gmlText, model_, 0, std::numeric_limits<int>::max(), "gml");
    }
    const auto complexText = readArgument(action, "complex", "");
    if (!complexText.empty()) {
        po.cb = parseBoolean(complexText, true);
    }
    const auto equilText = stripQuotes(readArgument(action, "equil", ""));
    if (!equilText.empty()) {
        po.equil = parseScalarValue(equilText, model_);
    }
    po.suffix = stripQuotes(readArgument(action, "suffix", ""));
    return yield;
}

ActionYield InMemoryActionExecutor::buildInterchangeYield(const ast::Action& action,
                                                          const std::string& format,
                                                          std::size_t phaseIndex,
                                                          std::size_t actionIndex) {
    ActionYield yield;
    yield.status = ActionYieldStatus::YieldInterchangeOp;
    yield.yieldId = "yield_" + std::to_string(++state_->yieldCounter);
    yield.phaseIndex = phaseIndex;
    yield.actionIndex = actionIndex;
    yield.actionName = action.name;
    yield.targetModule = "bng3_interchange";
    yield.bnglSource = exportBngl(/*includeNetwork=*/false, /*evaluateExpressions=*/false);
    yield.format = format;
    for (const auto& param : model_.getParameters().all()) {
        yield.parameterOverrides[param.getName()] = param.getValue();
    }
    for (const auto& comp : model_.getCompartments()) {
        yield.compartmentOverrides[comp.getName()] = comp.getVolume();
    }
    return yield;
}

InMemoryExecutionResult InMemoryActionExecutor::executeActionList(
    const std::vector<ast::Action>& actions,
    std::size_t startLoopIdx,
    std::size_t startCompiledActionIdx,
    bool inProtocol,
    const InMemoryExecutionOptions& opts,
    InMemoryExecutionResult& accum) {

    const auto& protocolActions = generator_.document().protocol().actions;
    std::size_t compiledActionIndex = startCompiledActionIdx;

    for (std::size_t loopIdx = startLoopIdx; loopIdx < actions.size(); ++loopIdx) {
        if (state_->quitRequested || state_->truncated) {
            break;
        }
        const auto& action = actions[loopIdx];
        const auto actionIndex = compiledActionIndex++;
        std::string actionName = lowercase(action.name);
        if (actionName == "simulate_ps") {
            actionName = "simulate_pla";
        }
        if (actionName == "readnetwork" || actionName == "readmodel" || actionName == "readsbml") {
            actionName = "readfile";
        }

        if (opts.onDispatchAction &&
            opts.onDispatchAction(action, loopIdx, actionIndex, inProtocol)) {
            if (isSimulationActionName(actionName)) {
                ++accum.phasesExecuted;
            }
            if (state_->truncated) {
                accum.truncated = true;
                accum.truncationReason = state_->truncationReason;
                accum.lastValidTime = state_->lastValidTime;
                break;
            }
            continue;
        }

        if (actionName == "quit") {
            state_->quitRequested = true;
            break;
        }

        if (actionName == "generate_network") {
            generateNetwork(action, opts);
            continue;
        }

        if (actionName == "setparameter") {
            std::string target = stripQuotes(readArgument(action, "target", ""));
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].setParameterOptions.has_value() &&
                !protocolActions[actionIndex].setParameterOptions->target.empty()) {
                target = protocolActions[actionIndex].setParameterOptions->target;
            }
            const auto valueText = readArgument(action, "value", "");
            if (target.empty() || (inProtocol && trim(valueText).empty())) {
                throw std::runtime_error(
                    "setParameter requires target and value");
            }
            setParameter(target, valueText, actionIndex, /*refreshNet=*/true, opts);
            continue;
        }

        if (actionName == "saveparameters" || actionName == "save_parameters") {
            std::string label = stripQuotes(readArgument(action, "value", "default"));
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].saveParametersOptions.has_value()) {
                label = protocolActions[actionIndex].saveParametersOptions->label;
            }
            saveParameters(label);
            continue;
        }

        if (actionName == "resetparameters" || actionName == "reset_parameters") {
            std::string label = stripQuotes(readArgument(action, "value", "default"));
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].resetParametersOptions.has_value()) {
                label = protocolActions[actionIndex].resetParametersOptions->label;
            }
            resetParameters(label, /*refreshNet=*/true, opts);
            continue;
        }

        if (actionName == "setconcentration") {
            std::string target = readArgument(action, "target", "");
            std::optional<double> staticVal;
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].setConcentrationOptions.has_value()) {
                const auto& opt = *protocolActions[actionIndex].setConcentrationOptions;
                if (!opt.target.empty()) target = opt.target;
                staticVal = opt.staticValue;
            }
            const auto valueText = readArgument(action, "value", "");
            if (inProtocol && (trim(target).empty() || trim(valueText).empty())) {
                throw std::runtime_error("setConcentration in a protocol requires target and value");
            }
            setConcentration(
                target, valueText,
                hasUpcomingNetworkFreeAction(actions, loopIdx + 1),
                staticVal,
                inProtocol
                    ? "Protocol concentration target species not found: "
                    : "setConcentration target species not found: ",
                opts);
            continue;
        }

        if (actionName == "addconcentration" || actionName == "add_concentration") {
            std::string target = readArgument(action, "target", "");
            std::optional<double> staticVal;
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].addConcentrationOptions.has_value()) {
                const auto& opt = *protocolActions[actionIndex].addConcentrationOptions;
                if (!opt.target.empty()) target = opt.target;
                staticVal = opt.staticValue;
            }
            const auto valueText = readArgument(action, "value", "");
            if (inProtocol && (trim(target).empty() || trim(valueText).empty())) {
                throw std::runtime_error("addConcentration in a protocol requires target and value");
            }
            addConcentration(
                target, valueText,
                hasUpcomingNetworkFreeAction(actions, loopIdx + 1),
                staticVal,
                inProtocol
                    ? "Protocol concentration target species not found: "
                    : "addConcentration target species not found: ",
                opts);
            continue;
        }

        if (actionName == "saveconcentrations" || actionName == "save_concentrations") {
            std::string label = stripQuotes(readArgument(action, "value", "default"));
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].saveConcentrationsOptions.has_value()) {
                label = protocolActions[actionIndex].saveConcentrationsOptions->label;
            }
            saveConcentrations(label, opts);
            continue;
        }

        if (actionName == "resetconcentrations" || actionName == "reset_concentrations") {
            std::string label = stripQuotes(readArgument(action, "value", "default"));
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].resetConcentrationsOptions.has_value()) {
                label = protocolActions[actionIndex].resetConcentrationsOptions->label;
            }
            resetConcentrations(label, /*throwOnSeedEvalError=*/inProtocol, opts);
            continue;
        }

        if (actionName == "setvolume") {
            std::string target = stripQuotes(readArgument(action, "target", ""));
            std::optional<double> staticVol;
            if (actionIndex < protocolActions.size() &&
                protocolActions[actionIndex].setVolumeOptions.has_value()) {
                const auto& opt = *protocolActions[actionIndex].setVolumeOptions;
                if (!opt.target.empty()) target = opt.target;
                staticVol = opt.staticVolume;
            }
            const auto valueText = readArgument(action, "value", "");
            double value = 0.0;
            if (!trim(valueText).empty()) {
                value = parseScalarValue(valueText, model_);
            } else if (staticVol.has_value()) {
                value = *staticVol;
            } else {
                throw std::runtime_error("setVolume requires a volume value");
            }
            setVolume(target, value, /*refreshNet=*/true, opts);
            continue;
        }

        if (actionName == "setoption") {
            const auto optionName = stripQuotes(readArgument(
                action, "target", stripQuotes(readArgument(action, "option", ""))));
            const auto optionValue = stripQuotes(readArgument(action, "value", ""));
            setOption(optionName, optionValue, opts.failClosedOnHostFs);
            continue;
        }

        if (actionName == "setmodelname") {
            setModelName(stripQuotes(readArgument(action, "value", "")));
            continue;
        }

        if (actionName == "substanceunits") {
            setSubstanceUnits(stripQuotes(readArgument(
                action, "value", stripQuotes(readArgument(action, "target", "")))));
            continue;
        }

        if (actionName == "simulate_nf" || actionName == "simulate_rm" ||
            (actionName == "simulate" && isNetworkFreeMethod(resolveSimulationMethod(action)))) {
            if (opts.yieldOnNetworkFree) {
                ActionYield y = buildNfYield(action, accum.phasesExecuted, actionIndex);
                state_->pendingYield = y;
                state_->yieldInProtocol = inProtocol;
                state_->yieldLoopIndex = loopIdx;
                state_->yieldCompiledActionIndex = actionIndex;
                state_->yieldPhasesExecuted = accum.phasesExecuted;
                state_->yieldPhasesRequested = accum.phasesRequested;
                state_->yieldAccumulatedPhases = accum.phases;
                state_->yieldAccumulatedFiringLog = accum.firingLog;
                state_->yieldAccumulatedWarnings = accum.warnings;
                accum.yieldStatus = ActionYieldStatus::YieldNfPhase;
                accum.yield = std::move(y);
                return accum;
            }
            throw std::runtime_error(
                "Network-free action '" + action.name + "' requires bng3_nf host module");
        }

        if (actionName == "writesbml" || actionName == "writesbmlmulti") {
            if (opts.yieldOnInterchange) {
                const std::string fmt =
                    (actionName == "writesbmlmulti") ? "sbml_multi" : "sbml";
                ActionYield y = buildInterchangeYield(action, fmt, accum.phasesExecuted, actionIndex);
                state_->pendingYield = y;
                state_->yieldInProtocol = inProtocol;
                state_->yieldLoopIndex = loopIdx;
                state_->yieldCompiledActionIndex = actionIndex;
                state_->yieldPhasesExecuted = accum.phasesExecuted;
                state_->yieldPhasesRequested = accum.phasesRequested;
                state_->yieldAccumulatedPhases = accum.phases;
                state_->yieldAccumulatedFiringLog = accum.firingLog;
                state_->yieldAccumulatedWarnings = accum.warnings;
                accum.yieldStatus = ActionYieldStatus::YieldInterchangeOp;
                accum.yield = std::move(y);
                return accum;
            }
            throw std::runtime_error(
                "Interchange action '" + action.name + "' requires bng3_interchange host module");
        }

        if (actionName == "simulate" || actionName == "simulate_ode" ||
            actionName == "simulate_ssa" || actionName == "simulate_pla" ||
            actionName == "simulate_psa") {
            ast::Action actualAction = action;
            if (actionName == "simulate_pla") {
                actualAction.arguments["method"] = "pla";
            } else if (actionName == "simulate_psa") {
                actualAction.arguments["method"] = "psa";
            }
            if (inProtocol &&
                !state_->lastSimulationState.empty() &&
                state_->lastSimulationEndTime.has_value() &&
                actualAction.arguments.find("continue") == actualAction.arguments.end() &&
                actualAction.arguments.find("t_start") == actualAction.arguments.end()) {
                const auto tEndRaw = stripQuotes(readArgument(actualAction, "t_end", ""));
                std::optional<double> impliedEnd;
                if (!tEndRaw.empty()) {
                    impliedEnd = parseScalarValue(tEndRaw, model_);
                } else {
                    const auto sampleTimesRaw = readArgument(actualAction, "sample_times", "");
                    if (!trim(stripQuotes(sampleTimesRaw)).empty()) {
                        const auto st = parseSampleTimes(sampleTimesRaw, model_);
                        if (!st.empty()) impliedEnd = st.back();
                    }
                }
                if (impliedEnd.has_value() && *impliedEnd > *state_->lastSimulationEndTime) {
                    actualAction.arguments["continue"] = "1";
                }
            }

            const compile::ProtocolAction::SimulationOptions* simOpt =
                (actionIndex < protocolActions.size() &&
                 protocolActions[actionIndex].simulationOptions.has_value())
                    ? &*protocolActions[actionIndex].simulationOptions
                    : nullptr;

            InMemoryExecutionOptions phaseExecOpts = opts;
            phaseExecOpts.onWarning = [&](const std::string& w) {
                accum.warnings.push_back(w);
                if (opts.onWarning) opts.onWarning(w);
            };

            auto phase = runFiniteSimulationAction(
                actualAction, accum.phasesExecuted, actionIndex, simOpt, phaseExecOpts);
            ++accum.phasesExecuted;

            if (!phase.odeResult.firingLog.empty()) {
                accum.firingLog.insert(
                    accum.firingLog.end(),
                    phase.odeResult.firingLog.begin(),
                    phase.odeResult.firingLog.end());
            }

            const bool phaseTruncated =
                phase.odeResult.truncated && phase.odeResult.batchSize == 0;
            const bool phaseStopped = phase.odeResult.stoppedByCondition;
            const std::string phaseReason = phase.odeResult.truncationReason;
            const double phaseLastTime = phase.odeResult.lastValidTime;
            accum.phases.push_back(std::move(phase));

            if (phaseTruncated) {
                accum.truncated = true;
                accum.truncationReason = phaseReason;
                accum.lastValidTime = phaseLastTime;
                state_->truncated = true;
                state_->truncationReason = phaseReason;
                state_->lastValidTime = phaseLastTime;
                accum.warnings.push_back(
                    "Simulation truncated at t=" + formatScalar(phaseLastTime) +
                    " due to " + phaseReason + "; subsequent phases were not started.");
                break;
            }
            if (phaseStopped) {
                accum.stoppedByCondition = true;
                accum.truncationReason = phaseReason;
                accum.lastValidTime = phaseLastTime;
                state_->stoppedByCondition = true;
                state_->truncationReason = phaseReason;
                state_->lastValidTime = phaseLastTime;
            } else {
                accum.lastValidTime = phaseLastTime;
                state_->lastValidTime = phaseLastTime;
            }
            continue;
        }

        if (actionName == "simulate_protocol") {
            const auto& protocol = model_.getSimulationProtocol();
            if (protocol.empty()) {
                throw std::runtime_error(
                    "simulate_protocol requires a non-empty protocol block");
            }
            accum.phasesRequested += countSimulationPhases(protocol);
            executeActionList(
                protocol, 0, model_.getActions().size(), /*inProtocol=*/true, opts, accum);
            if (accum.yieldStatus != ActionYieldStatus::Completed ||
                state_->truncated || state_->quitRequested) {
                return accum;
            }
            continue;
        }

        if (opts.failClosedOnHostFs &&
            (actionName == "readfile" || actionName == "include_model" ||
             actionName == "include_network" || actionName == "readnfspecies" ||
             actionName == "writefile" || actionName == "writenetwork" ||
             actionName == "writenet" || actionName == "writexml" ||
             actionName == "writebngl" || actionName == "writemodel" ||
             actionName == "writemfile" || actionName == "writemfile_all" ||
             actionName == "writecppfile" || actionName == "writecpyfile" ||
             actionName == "writemexfile" || actionName == "writelatex" ||
             actionName == "writelatexfile" || actionName == "writemdl" ||
             actionName == "writessc" || actionName == "writessccfg" ||
             actionName == "generate_hybrid_model")) {
            throw std::runtime_error(
                "HOST_FS_UNSUPPORTED: file-backed action '" + action.name +
                "' is disabled in hosted mode");
        }

        throw std::runtime_error("Unknown or unsupported in-memory action: " + action.name);
    }

    accum.yieldStatus = ActionYieldStatus::Completed;
    return accum;
}

InMemoryExecutionResult InMemoryActionExecutor::executeActions(
    const InMemoryExecutionOptions& opts) {
    state_->quitRequested = false;
    state_->truncated = false;
    state_->stoppedByCondition = false;
    state_->truncationReason.clear();
    state_->lastValidTime.reset();
    state_->pendingYield.reset();

    InMemoryExecutionResult result;
    const std::vector<ast::Action> actions = model_.getActions();
    result.phasesRequested = countSimulationPhases(actions);
    return executeActionList(actions, 0, 0, /*inProtocol=*/false, opts, result);
}

InMemoryExecutionResult InMemoryActionExecutor::executeProtocol(
    const InMemoryExecutionOptions& opts) {
    state_->quitRequested = false;
    state_->truncated = false;
    state_->stoppedByCondition = false;
    state_->truncationReason.clear();
    state_->lastValidTime.reset();
    state_->pendingYield.reset();

    const auto& protocol = model_.getSimulationProtocol();
    if (protocol.empty()) {
        throw std::runtime_error("simulate_protocol requires a non-empty protocol block");
    }
    InMemoryExecutionResult result;
    result.phasesRequested = countSimulationPhases(protocol);
    return executeActionList(
        protocol, 0, model_.getActions().size(), /*inProtocol=*/true, opts, result);
}

InMemoryExecutionResult InMemoryActionExecutor::executeOnePhase(
    const ast::Action& action,
    const InMemoryExecutionOptions& opts) {
    InMemoryExecutionResult result;
    result.phasesRequested = 1;
    const std::vector<ast::Action> single{action};
    return executeActionList(single, 0, 0, /*inProtocol=*/false, opts, result);
}

InMemoryExecutionResult InMemoryActionExecutor::resumeAfterYield(
    const YieldResumeInput& resume,
    const InMemoryExecutionOptions& opts) {
    if (!state_->pendingYield.has_value()) {
        throw std::runtime_error("No pending cross-module ActionYield to resume");
    }
    if (state_->pendingYield->yieldId != resume.yieldId) {
        throw std::runtime_error(
            "Mismatched ActionYield id: expected '" + state_->pendingYield->yieldId +
            "', got '" + resume.yieldId + "'");
    }

    const bool wasNfPhase =
        (state_->pendingYield->status == ActionYieldStatus::YieldNfPhase);
    const bool inProtocol = state_->yieldInProtocol;
    const std::size_t nextLoopIdx = state_->yieldLoopIndex + 1;
    const std::size_t nextCompiledIdx = state_->yieldCompiledActionIndex + 1;

    InMemoryExecutionResult accum;
    accum.phasesExecuted = state_->yieldPhasesExecuted;
    accum.phasesRequested = state_->yieldPhasesRequested;
    accum.phases = std::move(state_->yieldAccumulatedPhases);
    accum.firingLog = std::move(state_->yieldAccumulatedFiringLog);
    accum.warnings = std::move(state_->yieldAccumulatedWarnings);
    state_->pendingYield.reset();

    if (!resume.ok) {
        accum.ok = false;
        accum.errorStage = "yield_resume";
        accum.errorCode = "YIELD_FAILED";
        accum.errorMessage = resume.error.empty() ? "Yielded module failed" : resume.error;
        accum.lastValidTime = resume.lastValidTime;
        state_->truncated = true;
        return accum;
    }

    if (wasNfPhase) {
        ++accum.phasesExecuted;
        if (resume.lastValidTime.has_value()) {
            state_->lastSimulationEndTime = *resume.lastValidTime;
            accum.lastValidTime = *resume.lastValidTime;
            state_->lastValidTime = *resume.lastValidTime;
        }
        if (!resume.finalSpecies.empty() && state_->network.has_value()) {
            for (std::size_t i = 0; i < state_->network->species.size(); ++i) {
                state_->network->species.get(i).setAmount(0.0);
            }
            for (const auto& [name, amount] : resume.finalSpecies) {
                if (const auto idx = findSpeciesIndex(*state_->network, name, model_);
                    idx.has_value()) {
                    state_->network->species.get(*idx).setAmount(amount);
                }
            }
            state_->lastSimulationState = snapshotConcentrations(*state_->network);
            markPostSimulationConcentrations();
        }
    }

    if (resume.truncated) {
        accum.truncated = true;
        accum.truncationReason = resume.truncationReason;
        accum.lastValidTime = resume.lastValidTime;
        state_->truncated = true;
        state_->truncationReason = resume.truncationReason;
        state_->lastValidTime = resume.lastValidTime;
        return accum;
    }

    const auto& actions = inProtocol ? model_.getSimulationProtocol() : model_.getActions();
    return executeActionList(
        actions, nextLoopIdx, nextCompiledIdx, inProtocol, opts, accum);
}

} // namespace bng::actions
