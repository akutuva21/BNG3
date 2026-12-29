#include "SbmlWriter.hpp"

#include "EnergyExportGuard.hpp"

#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "parser/ParseBngl.hpp"
#include "core/Ullmann.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/ObservableProjection.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "io/NetWriter.hpp"
#include "io/TfunReader.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/TotalRate.hpp"
#include "ast/ModelFunctionEvaluator.hpp"
#include "SbmlUnitWriter.hpp"

namespace bng::io {

namespace {

thread_local bool gNextExprExpectsBoolean = false;
thread_local int gCurrentSbmlLevel = 3;
thread_local int gCurrentSbmlVersion = 2;
thread_local std::filesystem::path gCurrentModelSourcePath;
thread_local std::filesystem::path gCurrentTfunBaseDir;

struct ScopedTfunPathContext {
    std::filesystem::path prevSourcePath;
    std::filesystem::path prevBaseDir;
    ScopedTfunPathContext(const std::filesystem::path& sourcePath,
                          const std::filesystem::path& baseDir)
        : prevSourcePath(std::move(gCurrentModelSourcePath)),
          prevBaseDir(std::move(gCurrentTfunBaseDir)) {
        gCurrentModelSourcePath = sourcePath;
        gCurrentTfunBaseDir = baseDir;
    }
    ~ScopedTfunPathContext() {
        gCurrentModelSourcePath = std::move(prevSourcePath);
        gCurrentTfunBaseDir = std::move(prevBaseDir);
    }
};

struct ScopedBooleanMathML {
    bool previous;
    ScopedBooleanMathML() : previous(gNextExprExpectsBoolean) {
        gNextExprExpectsBoolean = true;
    }
    ~ScopedBooleanMathML() {
        gNextExprExpectsBoolean = previous;
    }
};

std::string formatXmlDouble(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0 ? "INF" : "-INF";
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

void emitMathMLNumber(std::ostream& out, double value, const std::string& ind) {
    if (std::isnan(value)) {
        out << ind << "<notanumber/>\n";
        return;
    }
    if (std::isinf(value)) {
        if (value > 0) {
            out << ind << "<infinity/>\n";
        } else {
            out << ind << "<apply>\n"
                << ind << "  <minus/>\n"
                << ind << "  <infinity/>\n"
                << ind << "</apply>\n";
        }
        return;
    }
    out << ind << "<cn> " << std::setprecision(17) << value << " </cn>\n";
}

std::string base64Encode(const std::string& input) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve(((input.size() + 2) / 3) * 4);
    std::size_t index = 0;
    while (index + 2 < input.size()) {
        const auto a = static_cast<unsigned char>(input[index++]);
        const auto b = static_cast<unsigned char>(input[index++]);
        const auto c = static_cast<unsigned char>(input[index++]);
        output.push_back(alphabet[a >> 2]);
        output.push_back(alphabet[((a & 0x03U) << 4) | (b >> 4)]);
        output.push_back(alphabet[((b & 0x0fU) << 2) | (c >> 6)]);
        output.push_back(alphabet[c & 0x3fU]);
    }
    const auto remaining = input.size() - index;
    if (remaining == 1) {
        const auto a = static_cast<unsigned char>(input[index]);
        output.push_back(alphabet[a >> 2]);
        output.push_back(alphabet[(a & 0x03U) << 4]);
        output += "==";
    } else if (remaining == 2) {
        const auto a = static_cast<unsigned char>(input[index++]);
        const auto b = static_cast<unsigned char>(input[index]);
        output.push_back(alphabet[a >> 2]);
        output.push_back(alphabet[((a & 0x03U) << 4) | (b >> 4)]);
        output.push_back(alphabet[(b & 0x0fU) << 2]);
        output.push_back('=');
    }
    return output;
}

bool isInternalFunction(const std::string& name) {
    return name.rfind("__assign_rule__", 0) == 0 ||
           name.rfind("__rate_rule_in_", 0) == 0 ||
           name.rfind("__rate_rule_out_", 0) == 0 ||
           name.rfind("__rate_rule__", 0) == 0 ||
           name.rfind("__rate_rule_pos__", 0) == 0 ||
           name.rfind("__rate_rule_neg__", 0) == 0;
}

bool isInternalPiecewiseDiscontName(const std::string& name) {
    static constexpr std::string_view prefix = "__pw_discont";
    if (name.rfind(prefix, 0) != 0) return false;
    for (std::size_t i = prefix.size(); i < name.size(); ++i) {
        if (name[i] != '_') return false;
    }
    return true;
}

bool isInternalPiecewiseBreakpointName(const std::string& id) {
    static constexpr std::string_view prefix = "__pw_bp_";
    if (id.rfind(prefix, 0) != 0 || id.size() <= prefix.size()) return false;
    const std::string_view rest = std::string_view(id).substr(prefix.size());
    const auto allDigits = [](std::string_view sv) {
        return !sv.empty() && std::all_of(sv.begin(), sv.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        });
    };
    if (allDigits(rest)) return true;
    if (rest.rfind("s_", 0) == 0) {
        const std::string_view tail = rest.substr(2);
        if (tail.size() > 3 &&
            (tail.substr(tail.size() - 3) == "_hi" ||
             tail.substr(tail.size() - 3) == "_lo")) {
            return allDigits(tail.substr(0, tail.size() - 3));
        }
    }
    return false;
}

bool expressionReferencesIdentifier(const ast::Expression& expr, const std::string& name) {
    if ((expr.kind() == ast::ExpressionKind::Identifier ||
         expr.kind() == ast::ExpressionKind::Function ||
         expr.kind() == ast::ExpressionKind::ObservableRef) &&
        expr.name() == name) {
        return true;
    }
    for (const auto& arg : expr.args()) {
        if (expressionReferencesIdentifier(arg, name)) return true;
    }
    return false;
}

bool parameterIsReferencedInModel(const std::string& name, const ast::Model& model) {
    for (const auto& param : model.getParameters().all()) {
        if (param.getName() == name) continue;
        if (expressionReferencesIdentifier(param.getExpression(), name)) return true;
    }
    for (const auto& comp : model.getCompartments()) {
        if (comp.getVolumeExpression().has_value() &&
            expressionReferencesIdentifier(*comp.getVolumeExpression(), name)) {
            return true;
        }
    }
    for (const auto& seed : model.getSeedSpecies()) {
        if (expressionReferencesIdentifier(seed.getAmount(), name)) return true;
    }
    for (const auto& func : model.getFunctions()) {
        if (expressionReferencesIdentifier(func.getExpression(), name)) return true;
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rate : rule.getRates()) {
            if (expressionReferencesIdentifier(rate, name)) return true;
        }
        if (rule.getDelayExpression().has_value() &&
            expressionReferencesIdentifier(*rule.getDelayExpression(), name)) {
            return true;
        }
    }
    for (const auto& event : model.getEvents()) {
        if (expressionReferencesIdentifier(event.trigger, name)) return true;
        if (event.delay.has_value() && expressionReferencesIdentifier(*event.delay, name)) {
            return true;
        }
        if (event.priority.has_value() && expressionReferencesIdentifier(*event.priority, name)) {
            return true;
        }
        for (const auto& assignment : event.assignments) {
            if (expressionReferencesIdentifier(assignment.value, name)) return true;
        }
    }
    return false;
}

// Synthetic piecewise-discontinuity hints emitted by the SBML atomizer only
// assign a constant number to an unreferenced __pw_discont* sink parameter.
// User-authored events (even with a __pw_bp_ prefix) assign observable/model
// state or referenced parameters and must never be dropped.
bool isInternalPiecewiseBreakpointEvent(const ast::Event& event, const ast::Model& model) {
    if (!isInternalPiecewiseBreakpointName(event.id)) return false;
    if (!event.initialValue || !event.persistent || !event.useValuesFromTriggerTime) return false;
    if (event.delay.has_value() || event.priority.has_value()) return false;
    if (event.assignments.size() != 1) return false;
    const auto& assignment = event.assignments.front();
    if (!isInternalPiecewiseDiscontName(assignment.target)) return false;
    if (assignment.value.kind() != ast::ExpressionKind::Number) return false;
    if (!model.getParameters().contains(assignment.target)) return false;
    if (parameterIsReferencedInModel(assignment.target, model)) return false;
    return true;
}

bool isInternalPiecewiseDiscontParameter(const std::string& name, const ast::Model& model) {
    if (!isInternalPiecewiseDiscontName(name)) return false;
    if (parameterIsReferencedInModel(name, model)) return false;
    bool assignedByInternal = false;
    for (const auto& event : model.getEvents()) {
        for (const auto& assignment : event.assignments) {
            if (assignment.target == name) {
                if (isInternalPiecewiseBreakpointEvent(event, model)) {
                    assignedByInternal = true;
                } else {
                    return false;
                }
            }
        }
    }
    return assignedByInternal;
}

struct ActionPhaseAssignment {
    std::string kind;   // "setparameter", "setconcentration", "addconcentration", "setvolume"
    std::string target;
    std::string valueStr;
};

struct ActionPhaseEvent {
    std::string id;
    double triggerTime = 0.0;
    std::vector<ActionPhaseAssignment> assignments;
};

std::string trimAndStripActionQuotes(const std::string& raw) {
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

std::vector<ActionPhaseEvent> collectActionPhaseEvents(
    const ast::Model& model,
    double startTime,
    const ast::ParameterList* initialParameters = nullptr) {
    std::vector<ActionPhaseEvent> events;
    const ast::ParameterList& baselineParams =
        initialParameters ? *initialParameters : model.getParameters();
    const auto formatParamDouble = [](double val) -> std::string {
        std::ostringstream oss;
        oss << std::setprecision(17) << val;
        return oss.str();
    };
    std::unordered_map<std::string, std::string> activeParams;
    std::unordered_map<std::string, double> activeNumericParams;
    for (const auto& param : baselineParams.all()) {
        activeParams[param.getName()] = formatParamDouble(param.getValue());
        activeNumericParams[param.getName()] = param.getValue();
    }
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> savedParamSnapshots;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> savedNumericSnapshots;
    savedParamSnapshots["default"] = activeParams;
    savedNumericSnapshots["default"] = activeNumericParams;

    const auto evalWithActiveParams = [&](const std::string& raw, double& out) -> bool {
        const std::string cleaned = trimAndStripActionQuotes(raw);
        try {
            std::size_t consumed = 0;
            out = std::stod(cleaned, &consumed);
            if (consumed == cleaned.size() && std::isfinite(out)) {
                return true;
            }
        } catch (...) {
        }
        try {
            const auto expr = parser::parseExpression(cleaned);
            const double evaluated = expr.evaluate([&](const std::string& name) {
                if (const auto it = activeNumericParams.find(name);
                    it != activeNumericParams.end()) {
                    return it->second;
                }
                return baselineParams.evaluate(name);
            });
            if (std::isfinite(evaluated)) {
                out = evaluated;
                return true;
            }
        } catch (...) {
        }
        return false;
    };
    double currentTime = startTime;
    bool sawSimulate = false;
    std::vector<ActionPhaseAssignment> pending;
    std::size_t phaseIdx = 0;
    const auto flushPending = [&]() {
        if (!pending.empty() && sawSimulate) {
            ActionPhaseEvent ev;
            ev.id = "__bng_phase_" + std::to_string(++phaseIdx);
            ev.triggerTime = currentTime;
            ev.assignments = std::move(pending);
            pending.clear();
            events.push_back(std::move(ev));
        } else {
            pending.clear();
        }
    };
    const auto readLabel = [](const ast::Action& action) -> std::string {
        const auto it = action.arguments.find("value");
        if (it == action.arguments.end()) return "default";
        const std::string lbl = trimAndStripActionQuotes(it->second);
        return lbl.empty() ? "default" : lbl;
    };
    const auto isContinueSimulate = [](const ast::Action& action) -> bool {
        const auto it = action.arguments.find("continue");
        if (it == action.arguments.end()) return false;
        std::string v = trimAndStripActionQuotes(it->second);
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return v == "1" || v == "true";
    };
    for (const auto& action : model.getActions()) {
        if (action.name == "simulate" || action.name == "simulate_ode" ||
            action.name == "simulate_ssa" || action.name == "simulate_pla" ||
            action.name == "simulate_nf" || action.name == "simulate_rm") {
            if (sawSimulate && !pending.empty()) {
                if (!isContinueSimulate(action)) {
                    throw std::runtime_error(
                        "SBML export cannot represent a non-continuing multi-phase "
                        "simulate protocol (continue=>0 resets simulation time while "
                        "retaining species concentrations); pass continue=>1 or disable "
                        "exportActionPhaseEvents");
                }
                flushPending();
            } else {
                pending.clear();
            }
            sawSimulate = true;
            if (const auto it = action.arguments.find("t_end"); it != action.arguments.end()) {
                double tEnd = currentTime;
                if (evalWithActiveParams(it->second, tEnd)) {
                    currentTime = tEnd;
                }
            }
        } else if (action.name == "saveparameters") {
            const std::string lbl = readLabel(action);
            savedParamSnapshots[lbl] = activeParams;
            savedNumericSnapshots[lbl] = activeNumericParams;
        } else if (action.name == "resetparameters") {
            const std::string lbl = readLabel(action);
            const auto snapIt = savedParamSnapshots.find(lbl);
            if (snapIt != savedParamSnapshots.end()) {
                const auto numIt = savedNumericSnapshots.find(lbl);
                for (const auto& param : baselineParams.all()) {
                    const std::string& pName = param.getName();
                    const auto savedValIt = snapIt->second.find(pName);
                    if (savedValIt == snapIt->second.end()) continue;
                    const auto curIt = activeParams.find(pName);
                    const bool changed = (curIt == activeParams.end() || curIt->second != savedValIt->second);
                    activeParams[pName] = savedValIt->second;
                    if (numIt != savedNumericSnapshots.end()) {
                        if (const auto nv = numIt->second.find(pName); nv != numIt->second.end()) {
                            activeNumericParams[pName] = nv->second;
                        }
                    }
                    if (sawSimulate && changed) {
                        pending.push_back(ActionPhaseAssignment{
                            "setparameter", pName, savedValIt->second});
                    }
                }
            }
        } else if (action.name == "setparameter") {
            const auto tIt = action.arguments.find("target");
            const auto vIt = action.arguments.find("value");
            if (tIt != action.arguments.end() && vIt != action.arguments.end()) {
                const std::string target = trimAndStripActionQuotes(tIt->second);
                const std::string rawVal = trimAndStripActionQuotes(vIt->second);
                double numVal = 0.0;
                if (evalWithActiveParams(rawVal, numVal)) {
                    activeParams[target] = formatParamDouble(numVal);
                    activeNumericParams[target] = numVal;
                } else {
                    activeParams[target] = rawVal;
                }
                if (sawSimulate) {
                    pending.push_back(ActionPhaseAssignment{
                        "setparameter", target, rawVal});
                }
            }
        } else if (sawSimulate &&
                   (action.name == "setconcentration" ||
                    action.name == "addconcentration" || action.name == "setvolume")) {
            const auto tIt = action.arguments.find("target");
            const auto vIt = action.arguments.find("value");
            if (tIt != action.arguments.end() && vIt != action.arguments.end()) {
                pending.push_back(ActionPhaseAssignment{
                    action.name,
                    trimAndStripActionQuotes(tIt->second),
                    trimAndStripActionQuotes(vIt->second)});
            }
        }
    }
    return events;
}

bool tryDescaleSeedConcentration(
    const ast::Model& model,
    const ast::SeedSpecies& seed,
    double evaluatedAmount,
    double& outConc) {
    // Detect Playground atomizer concentration*Na*__compartment_* / *_c_* scaling
    // when native begin-units metadata is absent.
    const auto& expr = seed.getAmount();
    if (expr.kind() != ast::ExpressionKind::Binary || expr.name() != "*") {
        return false;
    }
    std::vector<std::string> factors;
    std::function<void(const ast::Expression&)> collectMulIdents =
        [&](const ast::Expression& node) {
            if (node.kind() == ast::ExpressionKind::Binary && node.name() == "*") {
                for (const auto& ch : node.args()) collectMulIdents(ch);
            } else if (node.kind() == ast::ExpressionKind::Identifier) {
                factors.push_back(node.name());
            }
        };
    collectMulIdents(expr);
    if (factors.empty()) return false;

    double divisor = 1.0;
    bool foundCompartmentScale = false;
    for (const auto& ident : factors) {
        if (ident == "Na" || ident == "NA" || ident == "N_A" ||
            ident == "__Avogadro__" || ident == "N_AVOGADRO" || ident == "Avogadro") {
            if (model.getParameters().contains(ident)) {
                const double v = model.getParameters().evaluate(ident);
                if (std::isfinite(v) && v > 0.0) divisor *= v;
            } else {
                divisor *= 6.02214076e23;
            }
        } else if (ident.rfind("__compartment_", 0) == 0 || ident.rfind("_c_", 0) == 0) {
            if (model.getParameters().contains(ident)) {
                const double v = model.getParameters().evaluate(ident);
                if (std::isfinite(v) && v > 0.0) {
                    divisor *= v;
                    foundCompartmentScale = true;
                }
            }
        } else if (!seed.getCompartment().empty() && ident == seed.getCompartment()) {
            for (const auto& comp : model.getCompartments()) {
                if (comp.getName() == ident && std::isfinite(comp.getVolume()) && comp.getVolume() > 0.0) {
                    divisor *= comp.getVolume();
                    foundCompartmentScale = true;
                }
            }
        }
    }
    if (!foundCompartmentScale || !std::isfinite(divisor) || divisor <= 0.0) {
        return false;
    }
    outConc = evaluatedAmount / divisor;
    return std::isfinite(outConc);
}

std::unordered_set<std::string> collectAlgebraicResidualFunctions(
    const ast::Model& model,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules) {
    std::unordered_set<std::string> residualFns;
    for (const auto& [target, residualText] : algebraicRules) {
        (void)target;
        const auto parsed = parser::parseExpression(residualText);
        if ((parsed.kind() == ast::ExpressionKind::Function ||
             parsed.kind() == ast::ExpressionKind::ObservableRef ||
             parsed.kind() == ast::ExpressionKind::Identifier) &&
            parsed.args().empty() &&
            parsed.name().rfind("__algebraic_residual_", 0) == 0) {
            for (const auto& func : model.getFunctions()) {
                if (func.getName() == parsed.name() && func.getArgs().empty()) {
                    residualFns.insert(func.getName());
                    break;
                }
            }
        }
    }
    return residualFns;
}

bool isDistribFunction(const std::string& name) {
    static constexpr std::string_view functions[] = {
        "distrib_bernoulli", "distrib_binomial", "distrib_cauchy",
        "distrib_chisquare", "distrib_exponential", "distrib_gamma",
        "distrib_laplace", "distrib_lognormal", "distrib_normal",
        "distrib_poisson", "distrib_rayleigh", "distrib_uniform",
    };
    return std::find(std::begin(functions), std::end(functions), name) !=
           std::end(functions);
}

bool expressionUsesDistrib(const ast::Expression& expression) {
    if (expression.kind() == ast::ExpressionKind::Function &&
        isDistribFunction(expression.name())) {
        return true;
    }
    return std::any_of(expression.args().begin(), expression.args().end(),
                       expressionUsesDistrib);
}

bool modelUsesDistrib(const ast::Model& model) {
    for (const auto& parameter : model.getParameters().all()) {
        if (expressionUsesDistrib(parameter.getExpression())) return true;
    }
    for (const auto& compartment : model.getCompartments()) {
        if (compartment.getVolumeExpression() &&
            expressionUsesDistrib(*compartment.getVolumeExpression())) {
            return true;
        }
    }
    for (const auto& function : model.getFunctions()) {
        if (expressionUsesDistrib(function.getExpression())) return true;
    }
    for (const auto& event : model.getEvents()) {
        if (isInternalPiecewiseBreakpointEvent(event, model)) continue;
        if (expressionUsesDistrib(event.trigger) ||
            (event.delay && expressionUsesDistrib(*event.delay)) ||
            (event.priority && expressionUsesDistrib(*event.priority))) {
            return true;
        }
        for (const auto& assignment : event.assignments) {
            if (expressionUsesDistrib(assignment.value)) return true;
        }
    }
    for (const auto& seed : model.getSeedSpecies()) {
        if (expressionUsesDistrib(seed.getAmount())) return true;
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rate : rule.getRates()) {
            if (expressionUsesDistrib(rate)) return true;
        }
        if (rule.getDelayExpression() &&
            expressionUsesDistrib(*rule.getDelayExpression())) {
            return true;
        }
    }
    return false;
}

struct ExportedRateRule {
    std::string target;
    std::size_t state;
    const ast::Function* function;
};

// Use the same recognition for the native SBML rule and for omitting its
// synthetic reaction. A naming prefix alone does not establish a rate rule.
std::optional<ExportedRateRule> exportedRateRule(
    const ast::Model& model, const ast::Rxn& rxn) {
    static constexpr std::string_view prefix = "__rate_rule_";
    const auto& origin = rxn.getOriginRuleName();
    std::string target;
    if (origin.rfind(prefix, 0) == 0 &&
        origin.rfind("__rate_rule__", 0) != 0) {
        target = origin.substr(prefix.size());
    } else {
        const auto& rateLaw = rxn.getRateLaw();
        static constexpr std::string_view functionPrefix = "__rate_rule__";
        if (rateLaw.rfind(functionPrefix, 0) != 0) return std::nullopt;
        target = rateLaw.substr(functionPrefix.size());
        const auto close = target.find('(');
        if (close != std::string::npos) target.resize(close);
    }
    if (target.empty() ||
        (rxn.getProducts().empty() && rxn.getReactants().empty())) {
        return std::nullopt;
    }
    const auto functionName = std::string("__rate_rule__") + target;
    const auto function = std::find_if(
        model.getFunctions().begin(), model.getFunctions().end(),
        [&](const auto& candidate) {
            return candidate.getName() == functionName &&
                   candidate.getArgs().empty();
        });
    if (function == model.getFunctions().end()) return std::nullopt;
    const auto state = rxn.getProducts().empty()
        ? rxn.getReactants().front() : rxn.getProducts().front();
    return ExportedRateRule{std::move(target), state, &*function};
}

// Map each compartment whose size is driven by a lowered SBML rate/algebraic
// rule to the synthetic network species index carrying its changing volume.
std::unordered_map<std::string, std::size_t> rateRuledCompartmentStates(
    const ast::Model& model,
    const engine::GeneratedNetwork* network) {
    std::unordered_map<std::string, std::size_t> result;
    if (network == nullptr) return result;
    std::unordered_set<std::string> compNames;
    for (const auto& comp : model.getCompartments()) {
        compNames.insert(comp.getName());
    }
    if (compNames.empty()) return result;

    static constexpr std::string_view marker = "__rate_rule_state__";
    for (std::size_t i = 0; i < network->species.size(); ++i) {
        const auto speciesStr =
            network->species.get(i).getSpeciesGraph().toString();
        const auto pos = speciesStr.find(marker);
        if (pos == std::string::npos) continue;
        // Require a clean molecule prefix (start of string, "M_", or ':' after "@comp:").
        const bool validPrefix =
            pos == 0 ||
            speciesStr[pos - 1] == ':' ||
            (pos >= 2 && speciesStr[pos - 2] == 'M' && speciesStr[pos - 1] == '_' &&
             (pos == 2 || speciesStr[pos - 3] == ':'));
        if (!validPrefix) continue;
        const auto nameStart = pos + marker.size();
        const auto parenPos = speciesStr.find("()", nameStart);
        if (parenPos == std::string::npos) continue;
        // Ensure this is a single synthetic molecule (no '.' complex separator).
        if (speciesStr.find('.', nameStart) != std::string::npos) continue;
        const auto target = speciesStr.substr(nameStart, parenPos - nameStart);
        if (compNames.count(target) > 0) {
            result.emplace(target, i);
        }
    }
    return result;
}

// The origin rule name of a network reaction is the name of the reaction
// rule it came from.  The reverse direction of a reversible rule carries the
// prefix ``_reverse__`` (or ``__reverse__``), and a rule that the parser
// named with a leading underscore carries the underscore itself.  The
// resolution belongs to the shared capability owner, so the rate-expression
// lookup and the TotalRate lookup cannot resolve the same name differently.
using bng::compile::resolveOriginRule;

bool hasTotalRateModifier(const ast::Model& model, const std::string& origin) {
    // The ``TotalRate`` modifier belongs to the reaction rule, so both
    // directions of a reversible rule carry it.  The reverse direction of a
    // network reaction carries the rule name behind the ``_reverse__``
    // prefix, and looking the origin name up verbatim would miss it.
    return bng::compile::isTotalRateReaction(model, origin);
}

const ast::Expression* rateExpressionForOrigin(
    const ast::Model& model, const std::string& origin) {
    const auto normalized = resolveOriginRule(origin);
    const auto& ruleName = normalized.name;

    for (const auto& rule : model.getReactionRules()) {
        if (rule.getRuleName() != ruleName || rule.getRates().empty()) continue;
        const auto index = normalized.reverse && rule.getRates().size() > 1 ? 1U : 0U;
        return &rule.getRates()[index];
    }
    return nullptr;
}

bool expressionContainsImplicitSaturatingMacro(
    const ast::Expression& expr,
    const ast::Model& model,
    int depth = 0) {
    if (depth > 32) return false;
    if (expr.kind() == ast::ExpressionKind::Function ||
        expr.kind() == ast::ExpressionKind::ObservableRef) {
        const std::string lower = detail::toLowerAscii(expr.name());
        const std::size_t nargs = expr.args().size();
        if ((lower == "sat" && (nargs == 1 || nargs == 2)) ||
            (lower == "mm" && nargs == 2) ||
            (lower == "hill" && (nargs == 2 || nargs == 3))) {
            return true;
        }
        if (expr.args().empty()) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsImplicitSaturatingMacro(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    } else if (expr.kind() == ast::ExpressionKind::Identifier) {
        if (!model.getParameters().contains(expr.name())) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsImplicitSaturatingMacro(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    }
    for (const auto& child : expr.args()) {
        if (expressionContainsImplicitSaturatingMacro(child, model, depth)) {
            return true;
        }
    }
    return false;
}

bool expressionContainsAnySaturatingMacro(
    const ast::Expression& expr,
    const ast::Model& model,
    int depth = 0) {
    if (depth > 32) return false;
    if (expr.kind() == ast::ExpressionKind::Function ||
        expr.kind() == ast::ExpressionKind::ObservableRef) {
        const std::string lower = detail::toLowerAscii(expr.name());
        if (lower == "sat" || lower == "mm" || lower == "hill") {
            return true;
        }
        for (const auto& fn : model.getFunctions()) {
            if (fn.getName() == expr.name() && fn.getArgs().size() == expr.args().size()) {
                if (expressionContainsAnySaturatingMacro(
                        fn.getExpression(), model, depth + 1)) {
                    return true;
                }
            }
        }
    } else if (expr.kind() == ast::ExpressionKind::Identifier) {
        if (!model.getParameters().contains(expr.name())) {
            for (const auto& fn : model.getFunctions()) {
                if (fn.getName() == expr.name() && fn.getArgs().empty()) {
                    if (expressionContainsAnySaturatingMacro(
                            fn.getExpression(), model, depth + 1)) {
                        return true;
                    }
                }
            }
        }
    }
    for (const auto& child : expr.args()) {
        if (expressionContainsAnySaturatingMacro(child, model, depth)) {
            return true;
        }
    }
    return false;
}

// Keep the MM expansion temporaries off the recursive MathML emitter's
// stack. The expanded expression itself requires several levels of recursion.
ast::Expression lowerFourArgumentMM(const ast::Expression& node) {
    const auto& kcat = node.args()[0];
    const auto& Km = node.args()[1];
    const auto& St = node.args()[2];
    const auto& Et = node.args()[3];
    const auto zero = ast::Expression::number(0.0);
    const auto b = ast::Expression::binary(
        "-", ast::Expression::binary("-", St, Km), Et);
    const auto disc = ast::Expression::binary(
        "+",
        ast::Expression::binary("^", b, ast::Expression::number(2.0)),
        ast::Expression::binary(
            "*",
            ast::Expression::binary("*", ast::Expression::number(4.0), St),
            Km));
    const auto q = ast::Expression::function("sqrt", {disc});
    // For Km >= 0, St > 0, Et > 0, the equilibrium bound complex is
    // C = 2*St*Et / (St + Et + Km + sqrt((St - Km - Et)^2 + 4*St*Km)),
    // which avoids cancellation and smoothly reduces to min(St, Et) at Km == 0.
    const auto denomPos = ast::Expression::binary(
        "+",
        ast::Expression::binary(
            "+", ast::Expression::binary("+", St, Et), Km),
        q);
    const auto posKmRate = ast::Expression::binary(
        "/",
        ast::Expression::binary(
            "*",
            ast::Expression::binary(
                "*", ast::Expression::number(2.0),
                ast::Expression::binary("*", kcat, St)),
            Et),
        denomPos);
    const auto qMinusB = ast::Expression::binary("-", q, b);
    const auto S = ast::Expression::function(
        "if",
        {ast::Expression::binary(">=", b, zero),
         ast::Expression::binary("*", ast::Expression::number(0.5),
                                 ast::Expression::binary("+", b, q)),
         ast::Expression::function(
             "if",
             {ast::Expression::binary("!=", qMinusB, zero),
              ast::Expression::binary(
                  "/",
                  ast::Expression::binary(
                      "*",
                      ast::Expression::binary("*", ast::Expression::number(2.0), St),
                      Km),
                  qMinusB),
              zero})});
    const auto kmPlusS = ast::Expression::binary("+", Km, S);
    const auto negKmRate = ast::Expression::function(
        "if",
        {ast::Expression::binary("<", disc, zero),
         zero,
         ast::Expression::function(
             "if",
             {ast::Expression::binary("==", kmPlusS, zero),
              zero,
              ast::Expression::binary(
                  "/",
                  ast::Expression::binary("*", ast::Expression::binary("*", kcat, Et), S),
                  kmPlusS)})});
    return ast::Expression::function(
        "if",
        {ast::Expression::binary(
             "||",
             ast::Expression::binary("<=", St, zero),
             ast::Expression::binary("<=", Et, zero)),
         zero,
         ast::Expression::function(
             "if",
             {ast::Expression::binary(">=", Km, zero),
              posKmRate,
              negKmRate})});
}

}  // namespace

std::string SbmlWriter::escapeXml(const std::string& text) {
    std::string result;
    result.reserve(text.size());
    for (char c : text) {
        switch (c) {
            case '&': result += "&amp;"; break;
            case '<': result += "&lt;"; break;
            case '>': result += "&gt;"; break;
            case '"': result += "&quot;"; break;
            case '\'': result += "&apos;"; break;
            default: result += c; break;
        }
    }
    return result;
}

std::string SbmlWriter::makeValidSBMLId(const std::string& text) {
    std::string result;
    result.reserve(text.size());

    bool firstChar = true;
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            result += c;
            firstChar = false;
        } else if (c == '_') {
            result += '_';
            firstChar = false;
        } else if (!firstChar) {
            result += '_';
        }
    }

    if (!result.empty() && std::isdigit(static_cast<unsigned char>(result[0]))) {
        result = "_" + result;
    }

    return result.empty() ? "species" : result;
}

SbmlWriter::SymbolIds SbmlWriter::computeSymbolIds(
    const ast::Model& model,
    const engine::GeneratedNetwork* network,
    const std::vector<ObservableGroup>& groups,
    const std::unordered_set<std::string>& algebraicResidualFunctions) {
    SymbolIds result;
    std::unordered_set<std::string> used;
    const std::size_t speciesCount =
        network ? network->species.size() : model.getSeedSpecies().size();
    for (std::size_t i = 0; i < speciesCount; ++i) {
        used.insert("S" + std::to_string(i + 1));
    }
    used.insert("time");
    bool hasDefaultCompartment = false;
    for (const auto& compartment : model.getCompartments()) {
        if (makeValidSBMLId(compartment.getName()) == "default") {
            hasDefaultCompartment = true;
            break;
        }
    }
    if (!hasDefaultCompartment) {
        used.insert("default");
    }

    const auto allocate = [&](const std::string& source, const std::string& prefix) {
        const std::string base = makeValidSBMLId(source);
        std::string candidate = base;
        if (used.count(candidate) != 0) {
            candidate = prefix + base;
            std::size_t suffix = 2;
            while (used.count(candidate) != 0) {
                candidate = prefix + base + "_" + std::to_string(suffix++);
            }
        }
        used.insert(candidate);
        return candidate;
    };

    // Compartments share SBML's single model-wide identifier namespace with
    // generated S1..SN species IDs; allocate a collision-free comp_* ID when
    // a compartment name collides (e.g. a compartment named S1).
    for (const auto& compartment : model.getCompartments()) {
        const auto id = allocate(compartment.getName(), "comp_");
        result.compartments.emplace(compartment.getName(), id);
        result.compartments.emplace(makeValidSBMLId(compartment.getName()), id);
    }

    // SBML has one identifier namespace for species and parameters.  Network
    // species are deliberately named S1, S2, ...; preserve parameter names
    // but allocate a stable parameter_* ID when one collides.
    for (const auto& parameter : model.getParameters().all()) {
        if (isInternalPiecewiseDiscontParameter(parameter.getName(), model)) continue;
        const auto id = allocate(parameter.getName(), "param_");
        result.parameters.emplace(parameter.getName(), id);
        result.parameters.emplace(makeValidSBMLId(parameter.getName()), id);
    }
    for (const auto& function : model.getFunctions()) {
        if (!function.getArgs().empty()) {
            result.parameterizedFunctions.emplace(
                function.getName(), function.getArgs().size());
        }
        if (function.getArgs().empty() && !isInternalFunction(function.getName()) &&
            algebraicResidualFunctions.count(function.getName()) == 0 &&
            !expressionContainsImplicitSaturatingMacro(function.getExpression(), model)) {
            const auto id = allocate(function.getName(), "func_");
            result.functions.emplace(function.getName(), id);
            result.functions.emplace(makeValidSBMLId(function.getName()), id);
        }
    }
    for (const auto& group : groups) {
        // Observable-derived parameters share SBML's single model-wide
        // identifier namespace with compartments (including the fallback
        // "default" compartment), parameters, functions, and reactions.
        // Allocate through the unified table so observables cannot collide
        // with "default", disambiguated param_*/func_*/comp_* IDs, or R<n>.
        const auto id = allocate(group.name, "obs_");
        result.observables[group.name] = id;
        result.observables.emplace(makeValidSBMLId(group.name), id);
        if (group.entries.size() == 1 && group.entries.front().second == 1.0) {
            // The observable equals that species' amount, so an event may
            // name the species and a re-imported document keeps the event.
            result.observableSpecies[group.name] =
                "S" + std::to_string(group.entries.front().first + 1);
            result.observableSpecies.emplace(
                makeValidSBMLId(group.name),
                "S" + std::to_string(group.entries.front().first + 1));
        }
    }
    for (const auto& event : model.getEvents()) {
        if (isInternalPiecewiseBreakpointEvent(event, model)) continue;
        const auto id = allocate(event.id, "event_");
        result.events.emplace(event.id, id);
    }
    if (network) {
        // Reaction ids live in the same model-wide SBML namespace as the
        // symbols above. Reserve a collision-free id per network reaction
        // before the writer emits them as R<n>/R<n>_init/R<n>_complete.
        for (std::size_t r = 0; r < network->reactions.size(); ++r) {
            const std::string base = "R" + std::to_string(r + 1);
            std::string id = base;
            std::size_t suffix = 2;
            // Delayed consuming reactions emit <id>_init and <id>_complete,
            // so reserve the whole id family before accepting a base name.
            while (used.count(id) != 0 || used.count(id + "_init") != 0 ||
                   used.count(id + "_complete") != 0) {
                id = "rxn_" + base + "_" + std::to_string(suffix++);
            }
            used.insert(id);
            used.insert(id + "_init");
            used.insert(id + "_complete");
            result.reactions.emplace(r, id);
        }
    }
    return result;
}

std::unordered_set<std::string> SbmlWriter::collectAlgebraicResidualFunctionNames(
    const ast::Model& model,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules) {
    return collectAlgebraicResidualFunctions(model, algebraicRules);
}

std::vector<ast::Expression> SbmlWriter::expandAlgebraicResiduals(
    const ast::Model& model,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules) {
    std::vector<ast::Expression> expanded;
    expanded.reserve(algebraicRules.size());
    if (algebraicRules.empty()) return expanded;
    const ast::ModelFunctionEvaluator evaluator(model);
    for (const auto& [target, residualText] : algebraicRules) {
        (void)target;
        const auto parsed = parser::parseExpression(residualText);
        expanded.push_back(evaluator.expandFunctions(parsed));
    }
    return expanded;
}

std::string SbmlWriter::write(const ast::Model& model, const engine::GeneratedNetwork* network) {
    Options options;
    return write(model, network, options);
}

bool SbmlWriter::hasActionPhaseEvents(const ast::Model& model, const Options& options) {
    if (!options.exportActionPhaseEvents || !options.sourceMetadata.empty()) {
        return false;
    }
    for (const auto& event : model.getEvents()) {
        if (!isInternalPiecewiseBreakpointEvent(event, model)) {
            return false;
        }
    }
    const ast::ParameterList* initParams = options.initialParameters;
    return !collectActionPhaseEvents(model, options.startTime, initParams).empty();
}

std::string SbmlWriter::write(const ast::Model& model, const engine::GeneratedNetwork* network, const Options& options) {
    requireNoEnergySemantics(model, "SBML");
    ScopedTfunPathContext scopedTfunPaths(model.getSourcePath(), options.tfunBaseDir);
    if (!std::isfinite(options.startTime)) {
        throw std::runtime_error("SBML start time must be finite");
    }
    if (options.level < 2 || options.level > 3) {
        throw std::invalid_argument(
            "SBML export requires level 2 or 3 (got level=" +
            std::to_string(options.level) + ")");
    }
    if ((options.level == 2 && (options.version < 1 || options.version > 5)) ||
        (options.level == 3 && (options.version < 1 || options.version > 2))) {
        throw std::invalid_argument(
            "Unsupported SBML Level " + std::to_string(options.level) +
            " Version " + std::to_string(options.version));
    }
    const compile::CompiledModel compiled(model);
    const bool usesDistrib = modelUsesDistrib(model);
    if (usesDistrib && options.level < 3) {
        throw std::invalid_argument(
            "SBML distributions require a Level 3 document");
    }
    std::ostringstream sbml;
    // Preserve enough precision for a numerical round trip. The default
    // stream precision (six digits) changes compartment conversion factors
    // such as 1/0.3 and is visible in small-concentration trajectories.
    sbml << std::setprecision(17);

    // Compute observable groups (needs network for species matching)
    const auto algebraicResidualFunctions =
        collectAlgebraicResidualFunctions(model, options.algebraicRules);
    std::vector<ObservableGroup> groups;
    if (network && options.networksExport) {
        groups = computeObservableGroups(model, *network);
    }
    const auto symbolIds = computeSymbolIds(
        model, network, groups, algebraicResidualFunctions);
    for (auto& group : groups) {
        if (const auto it = symbolIds.observables.find(group.name);
            it != symbolIds.observables.end()) {
            group.sbmlId = it->second;
        }
    }

    // SBML header: current SBML core version by default (L3V2).
    sbml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    sbml << "<!-- Created by BioNetGen C++ -->\n";
    sbml << "<sbml xmlns=\"http://www.sbml.org/sbml/level" << options.level
         << "/version" << options.version
         << (options.level >= 3 ? "/core" : "") << "\" "
         << "level=\"" << options.level << "\" version=\"" << options.version << "\"";
    if (usesDistrib) {
        sbml << " xmlns:distrib=\"http://www.sbml.org/sbml/level3/version1/distrib/version1\""
             << " distrib:required=\"true\"";
    }
    sbml << ">\n";

    sbml << "  <model id=\"" << escapeXml(makeValidSBMLId(model.getModelName())) << "\" name=\""
         << escapeXml(model.getModelName()) << "\""
         << sbml_units::modelAttributes(compiled, options.level) << ">\n";

    if (!options.sourceMetadata.empty()) {
        sbml << writeSourceMetadata(options.sourceMetadata);
    }

    // Unit definitions (Perl: substance = item)
    sbml << sbml_units::writeUnitDefinitions(compiled, options.level);

    // Models carrying opaque SBML sourceMetadata originated from the SBML
    // importer whose scheduled begin-actions lowerings must not be re-exported
    // as synthetic __bng_phase_* events.
    const bool emitActionPhaseEvents =
        options.exportActionPhaseEvents && options.sourceMetadata.empty();

    // Compartments
    sbml << writeCompartments(
        model, network, symbolIds, compiled, options.level, emitActionPhaseEvents);

    // Species
    sbml << writeSpecies(model, network, symbolIds, compiled, options.level);

    const ast::ParameterList* initParams = options.initialParameters;

    // Keep parameters after species and rules before reactions.  This order
    // is accepted by both SBML L2 and L3 and keeps generated documents stable.
    sbml << writeParameters(
        model, groups, symbolIds, compiled, algebraicResidualFunctions,
        emitActionPhaseEvents, initParams);

    ScopedSbmlTarget scopedTarget(options.level, options.version);

    // Assignment, rate, and algebraic rules
    const bool hasDynamicCompartment = std::any_of(
        model.getCompartments().begin(), model.getCompartments().end(),
        [&](const auto& comp) {
            return NetWriter::isDynamicCompartment(comp, model, emitActionPhaseEvents);
        });
    const bool hasTimeDependentParam = std::any_of(
        model.getParameters().all().begin(), model.getParameters().all().end(),
        [&](const auto& param) {
            return !isInternalPiecewiseDiscontParameter(param.getName(), model) &&
                   model.getParameters().isTimeDependent(param.getName());
        });
    if ((network && options.networksExport) || hasDynamicCompartment ||
        hasTimeDependentParam || !options.algebraicRules.empty()) {
        sbml << writeAssignmentRules(
            model, groups, symbolIds, options.networksExport ? network : nullptr,
            options.algebraicRules, algebraicResidualFunctions, emitActionPhaseEvents, initParams);
    }

    // Reactions
    if (network && options.networksExport) {
        sbml << writeReactions(
            *network, model, symbolIds, options.level, options.startTime, emitActionPhaseEvents);
    }

    // Events
    const auto actionPhaseEvents = emitActionPhaseEvents
        ? collectActionPhaseEvents(model, options.startTime, initParams)
        : std::vector<ActionPhaseEvent>{};
    if (model.getEventFormatVersion().has_value() || !actionPhaseEvents.empty()) {
        sbml << writeEvents(
            model, groups, symbolIds, network, options.level, options.startTime,
            emitActionPhaseEvents, initParams);
    }

    sbml << "  </model>\n";
    sbml << "</sbml>\n";

    return sbml.str();
}

SbmlWriter::ScopedSbmlTarget::ScopedSbmlTarget(int level, int version)
    : prevLevel(gCurrentSbmlLevel), prevVersion(gCurrentSbmlVersion) {
    gCurrentSbmlLevel = level;
    gCurrentSbmlVersion = version;
}

SbmlWriter::ScopedSbmlTarget::~ScopedSbmlTarget() {
    gCurrentSbmlLevel = prevLevel;
    gCurrentSbmlVersion = prevVersion;
}

std::string SbmlWriter::writeSourceMetadata(const std::string& payload) {
    std::ostringstream sbml;
    sbml << "    <annotation>\n"
         << "      <bng:sourceMetadata xmlns:bng=\"https://bionetgen.org/sbml\" "
            "encoding=\"base64\" schemaVersion=\"1\">\n"
         << "        " << base64Encode(payload) << "\n"
         << "      </bng:sourceMetadata>\n"
         << "    </annotation>\n";
    return sbml.str();
}

std::string SbmlWriter::writeCompartments(
    const ast::Model& model, const engine::GeneratedNetwork* network,
    const SymbolIds& symbolIds, const compile::CompiledModel& compiled, int level,
    bool exportActionPhaseEvents) {
    std::ostringstream sbml;
    sbml << std::setprecision(17);

    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (const auto it = symbolIds.compartments.find(name);
            it != symbolIds.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };

    bool needsDefault = model.getCompartments().empty();
    if (network) {
        for (std::size_t i = 0; i < network->species.size(); ++i) {
            needsDefault = needsDefault || network->species.get(i).getCompartment().empty();
        }
    } else {
        for (const auto& seed : model.getSeedSpecies()) {
            needsDefault = needsDefault || seed.getCompartment().empty();
        }
    }

    sbml << "    <listOfCompartments>\n";
    bool defaultDeclared = false;
    for (const auto& comp : model.getCompartments()) {
        defaultDeclared = defaultDeclared || compartmentId(comp.getName()) == "default";
    }
    // writeSpecies assigns unlocated species to this unit-volume compartment,
    // including generated species that are absent from the seed list.
    if (needsDefault && !defaultDeclared) {
        sbml << "      <compartment id=\"default\" spatialDimensions=\"3\" size=\"1\" constant=\"true\"/>\n";
    }
    const auto rateRuledComps = rateRuledCompartmentStates(model, network);
    for (const auto& comp : model.getCompartments()) {
        const bool dynamicComp =
            NetWriter::isDynamicCompartment(comp, model, exportActionPhaseEvents) ||
            rateRuledComps.count(comp.getName()) > 0;
        sbml << "      <compartment id=\"" << compartmentId(comp.getName())
             << "\" name=\"" << escapeXml(comp.getName())
             << "\" spatialDimensions=\"" << comp.getDimension()
             << "\" size=\"" << formatXmlDouble(comp.getVolume())
             << "\" constant=\"" << (dynamicComp ? "false" : "true") << "\""
             << sbml_units::attribute(compiled, comp.getUnitName());

        if (!comp.getParent().empty() && level < 3) {
            sbml << " outside=\"" << compartmentId(comp.getParent()) << "\"";
        }

        if (!comp.getParent().empty() && level >= 3) {
            // SBML L3V2 removed the core `outside` attribute. Preserve the
            // hierarchy as explicit writer provenance while keeping the
            // document valid; the current BNG3 compartment model has no
            // SBML comp-package lowering for hierarchical submodels.
            sbml << ">\n"
                 << "        <annotation><bng:outside "
                    "xmlns:bng=\"https://bionetgen.org/sbml\">"
                 << escapeXml(compartmentId(comp.getParent()))
                 << "</bng:outside></annotation>\n"
                 << "      </compartment>\n";
        } else {
            sbml << "/>\n";
        }
    }
    sbml << "    </listOfCompartments>\n";
    return sbml.str();
}

std::string SbmlWriter::writeParameters(
    const ast::Model& model,
    const std::vector<ObservableGroup>& groups,
    const SymbolIds& symbolIds,
    const compile::CompiledModel& compiled,
    const std::unordered_set<std::string>& algebraicResidualFunctions,
    bool exportActionPhaseEvents,
    const ast::ParameterList* initialParameters) {
    std::ostringstream sbml;
    sbml << std::setprecision(17);
    bool hasParameters = !groups.empty();
    if (!hasParameters) {
        for (const auto& param : model.getParameters().all()) {
            if (!isInternalPiecewiseDiscontParameter(param.getName(), model)) {
                hasParameters = true;
                break;
            }
        }
    }
    if (!hasParameters) {
        for (const auto& func : model.getFunctions()) {
            if (func.getArgs().empty() && !isInternalFunction(func.getName()) &&
                algebraicResidualFunctions.count(func.getName()) == 0 &&
                !expressionContainsImplicitSaturatingMacro(func.getExpression(), model)) {
                hasParameters = true;
                break;
            }
        }
    }
    if (!hasParameters) return {};

    sbml << "    <listOfParameters>\n";

    std::unordered_set<std::string> eventParameters;
    for (const auto& event : model.getEvents()) {
        if (isInternalPiecewiseBreakpointEvent(event, model)) continue;
        for (const auto& assignment : event.assignments) {
            eventParameters.insert(assignment.target);
        }
    }
    if (exportActionPhaseEvents) {
        for (const auto& phaseEv : collectActionPhaseEvents(model, 0.0, initialParameters)) {
            for (const auto& assignment : phaseEv.assignments) {
                if (assignment.kind == "setparameter") {
                    eventParameters.insert(assignment.target);
                }
            }
        }
    }
    if (!eventParameters.empty()) {
        const ast::ModelFunctionEvaluator evaluator(model);
        for (const auto& param : model.getParameters().all()) {
            if (isInternalPiecewiseDiscontParameter(param.getName(), model)) continue;
            if (eventParameters.count(param.getName()) != 0) continue;
            const auto dependencies = evaluator.expandFunctions(
                param.getExpression()).getDependencies();
            if (std::any_of(dependencies.begin(), dependencies.end(),
                            [&](const auto& name) {
                                return eventParameters.count(name) != 0;
                            })) {
                throw std::runtime_error(
                    "SBML export cannot preserve the event-dependent parameter '" +
                    param.getName() + "' as a constant");
            }
        }
    }

    // An event or clock expression can update a model parameter, so that
    // parameter cannot be declared constant in the consuming SBML document.
    for (const auto& param : model.getParameters().all()) {
        if (isInternalPiecewiseDiscontParameter(param.getName(), model)) continue;
        const auto idIt = symbolIds.parameters.find(param.getName());
        const auto id = idIt == symbolIds.parameters.end()
            ? makeValidSBMLId(param.getName()) : idIt->second;
        const bool isTimeDependent = model.getParameters().isTimeDependent(param.getName());
        sbml << "      <parameter id=\"" << id
             << "\" name=\"" << escapeXml(param.getName())
             << "\" value=\"" << formatXmlDouble(param.getValue())
             << "\" constant=\""
             << ((eventParameters.count(param.getName()) == 0 && !isTimeDependent)
                     ? "true" : "false")
             << "\""
             << sbml_units::attribute(compiled, param.getUnitName()) << "/>\n";
    }

    // Observables as non-constant parameters (Perl: constant=false)
    for (const auto& group : groups) {
        sbml << "      <parameter id=\"" << group.sbmlId
             << "\" name=\"" << escapeXml(group.name)
             << "\" value=\"0\" constant=\"false\"/>\n";
    }

    // Global functions (no args) as non-constant parameters
    for (const auto& func : model.getFunctions()) {
        if (func.getArgs().empty() && !isInternalFunction(func.getName()) &&
            algebraicResidualFunctions.count(func.getName()) == 0 &&
            !expressionContainsImplicitSaturatingMacro(func.getExpression(), model)) {
            const auto idIt = symbolIds.functions.find(func.getName());
            const auto id = idIt == symbolIds.functions.end()
                ? makeValidSBMLId(func.getName()) : idIt->second;
            sbml << "      <parameter id=\"" << id
                 << "\" name=\"" << escapeXml(func.getName())
                 << "\" value=\"0\" constant=\"false\"/>\n";
        }
    }

    sbml << "    </listOfParameters>\n";
    return sbml.str();
}

std::string SbmlWriter::writeSpecies(
    const ast::Model& model, const engine::GeneratedNetwork* network,
    const SymbolIds& symbolIds, const compile::CompiledModel& compiled, int level) {
    std::ostringstream sbml;
    sbml << std::setprecision(17);
    const std::size_t speciesCount = network ? network->species.size() : model.getSeedSpecies().size();
    if (speciesCount == 0) return {};

    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (name.empty()) return "default";
        if (const auto it = symbolIds.compartments.find(name);
            it != symbolIds.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };

    sbml << "    <listOfSpecies>\n";

    if (network) {
        for (std::size_t i = 0; i < network->species.size(); ++i) {
            const auto& species = network->species.get(i);
            std::string speciesId = "S" + std::to_string(i + 1);
            std::string compId = compartmentId(species.getCompartment());

            double concVal = 0.0;
            bool emitAsConc = false;
            if (!sbml_units::enabled(compiled) &&
                i < model.getSeedSpecies().size() &&
                model.getSeedSpecies()[i].getPattern() == species.getSpeciesGraph().toString()) {
                emitAsConc = tryDescaleSeedConcentration(
                    model, model.getSeedSpecies()[i], species.getAmount(), concVal);
            }

            sbml << "      <species id=\"" << speciesId
                 << "\" name=\"" << escapeXml(species.getSpeciesGraph().toString())
                 << "\" compartment=\"" << compId << "\"";
            if (emitAsConc) {
                sbml << " initialConcentration=\"" << formatXmlDouble(concVal)
                     << "\" hasOnlySubstanceUnits=\"false\"";
            } else {
                sbml << " initialAmount=\"" << formatXmlDouble(species.getAmount())
                     << "\" hasOnlySubstanceUnits=\"true\"";
            }
            // Unit-aware generated networks are lowered to item counts;
            // make that backend basis explicit even when the model
            // default substance unit is mole-based.
            sbml << (sbml_units::enabled(compiled)
                         ? sbml_units::speciesAttribute(compiled, "item", level)
                         : std::string{});

            if (species.isConstant()) {
                sbml << " constant=\"true\" boundaryCondition=\"true\"";
            } else {
                sbml << " constant=\"false\" boundaryCondition=\"false\"";
            }

            sbml << "/>\n";
        }
    } else {
        for (std::size_t i = 0; i < model.getSeedSpecies().size(); ++i) {
            const auto& seed = model.getSeedSpecies()[i];
            std::string speciesId = "S" + std::to_string(i + 1);
            std::string compId = compartmentId(seed.getCompartment());

            auto amountValue = seed.getAmount().evaluate([&](const std::string& name) {
                return model.getParameters().evaluate(name);
            }, 0.0);

            const auto& compiledSeed = compiled.seeds()[i];
            if (sbml_units::enabled(compiled)) {
                amountValue = engine::NetworkGenerator::normalizeSeedAmount(
                    compiled, compiledSeed);
            }

            double concVal = 0.0;
            const bool emitAsConc = !sbml_units::enabled(compiled) &&
                tryDescaleSeedConcentration(model, seed, amountValue, concVal);

            sbml << "      <species id=\"" << speciesId
                 << "\" name=\"" << escapeXml(seed.getPattern())
                 << "\" compartment=\"" << compId << "\"";
            if (emitAsConc) {
                sbml << " initialConcentration=\"" << formatXmlDouble(concVal)
                     << "\" hasOnlySubstanceUnits=\"false\"";
            } else {
                sbml << " initialAmount=\"" << formatXmlDouble(amountValue)
                     << "\" hasOnlySubstanceUnits=\"true\"";
            }
            sbml << (sbml_units::enabled(compiled)
                         ? sbml_units::speciesAttribute(compiled, "item", level)
                         : std::string{});

            if (seed.isConstant()) {
                sbml << " constant=\"true\" boundaryCondition=\"true\"";
            } else {
                sbml << " constant=\"false\" boundaryCondition=\"false\"";
            }

            sbml << "/>\n";
        }
    }

    sbml << "    </listOfSpecies>\n";
    return sbml.str();
}

std::string SbmlWriter::writeAssignmentRules(
    const ast::Model& model,
    const std::vector<ObservableGroup>& groups,
    const SymbolIds& symbolIds,
    const engine::GeneratedNetwork* network,
    const std::vector<std::pair<std::string, std::string>>& algebraicRules,
    const std::unordered_set<std::string>& algebraicResidualFunctions,
    bool exportActionPhaseEvents,
    const ast::ParameterList* initialParameters) {
    std::ostringstream sbml;
    sbml << std::setprecision(17);

    const auto compartmentId = [&](const std::string& name) -> std::string {
        if (const auto it = symbolIds.compartments.find(name);
            it != symbolIds.compartments.end()) {
            return it->second;
        }
        return makeValidSBMLId(name);
    };

    std::unordered_set<std::string> eventAssignedCompartments;
    if (exportActionPhaseEvents) {
        for (const auto& phaseEv : collectActionPhaseEvents(model, 0.0, initialParameters)) {
            for (const auto& assignment : phaseEv.assignments) {
                if (assignment.kind == "setvolume") {
                    eventAssignedCompartments.insert(assignment.target);
                }
            }
        }
    }

    bool hasRules = !groups.empty() || !algebraicRules.empty();
    if (!hasRules) {
        for (const auto& comp : model.getCompartments()) {
            if (NetWriter::isDynamicCompartment(comp, model, exportActionPhaseEvents) &&
                comp.getVolumeExpression().has_value() &&
                eventAssignedCompartments.count(comp.getName()) == 0) {
                hasRules = true;
                break;
            }
        }
    }
    if (!hasRules) {
        for (const auto& param : model.getParameters().all()) {
            if (!isInternalPiecewiseDiscontParameter(param.getName(), model) &&
                model.getParameters().isTimeDependent(param.getName())) {
                hasRules = true;
                break;
            }
        }
    }
    if (!hasRules) {
        for (const auto& func : model.getFunctions()) {
            if (func.getArgs().empty() && !isInternalFunction(func.getName()) &&
                algebraicResidualFunctions.count(func.getName()) == 0 &&
                !expressionContainsImplicitSaturatingMacro(func.getExpression(), model)) {
                hasRules = true;
                break;
            }
        }
    }
    if (!hasRules && network != nullptr) {
        for (const auto& rxn : network->reactions.all()) {
            if (exportedRateRule(model, rxn).has_value()) {
                hasRules = true;
                break;
            }
        }
    }
    const auto rateRuledComps = rateRuledCompartmentStates(model, network);
    if (!hasRules && !rateRuledComps.empty()) {
        hasRules = true;
    }
    if (!hasRules) return {};

    sbml << "    <listOfRules>\n";

    // Time-/state-varying compartment volume assignment rules
    for (const auto& comp : model.getCompartments()) {
        if (NetWriter::isDynamicCompartment(comp, model, exportActionPhaseEvents) &&
            comp.getVolumeExpression().has_value() &&
            eventAssignedCompartments.count(comp.getName()) == 0) {
            sbml << "      <assignmentRule variable=\"" << compartmentId(comp.getName()) << "\">\n";
            sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(*comp.getVolumeExpression(), "          ", symbolIds);
            sbml << "        </math>\n";
            sbml << "      </assignmentRule>\n";
        } else if (const auto stateIt = rateRuledComps.find(comp.getName());
                   stateIt != rateRuledComps.end()) {
            sbml << "      <assignmentRule variable=\"" << compartmentId(comp.getName()) << "\">\n";
            sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << "          <ci> S" << (stateIt->second + 1) << " </ci>\n";
            sbml << "        </math>\n";
            sbml << "      </assignmentRule>\n";
        }
    }

    // Time-dependent parameter assignment rules
    for (const auto& param : model.getParameters().all()) {
        if (isInternalPiecewiseDiscontParameter(param.getName(), model) ||
            !model.getParameters().isTimeDependent(param.getName())) {
            continue;
        }
        const auto idIt = symbolIds.parameters.find(param.getName());
        const auto id = idIt == symbolIds.parameters.end()
            ? makeValidSBMLId(param.getName()) : idIt->second;
        sbml << "      <assignmentRule variable=\"" << id << "\">\n";
        sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        sbml << exprToMathML(param.getExpression(), "          ", symbolIds);
        sbml << "        </math>\n";
        sbml << "      </assignmentRule>\n";
    }

    // Observable assignment rules: each observable = weighted sum of species
    for (const auto& group : groups) {
        sbml << "      <assignmentRule variable=\"" << group.sbmlId << "\">\n";
        sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";

        if (group.entries.empty()) {
            // No matching species - observable = 0
            sbml << "          <cn> 0 </cn>\n";
        } else if (group.entries.size() == 1) {
            // Single species
            const auto& [idx, weight] = group.entries[0];
            if (weight == 1) {
                sbml << "          <ci> S" << (idx + 1) << " </ci>\n";
            } else {
                sbml << "          <apply>\n";
                sbml << "            <times/>\n";
                sbml << "            <cn> " << weight << " </cn>\n";
                sbml << "            <ci> S" << (idx + 1) << " </ci>\n";
                sbml << "          </apply>\n";
            }
        } else {
            // Multiple species - sum them
            sbml << "          <apply>\n";
            sbml << "            <plus/>\n";
            for (const auto& [idx, weight] : group.entries) {
                if (weight == 1) {
                    sbml << "            <ci> S" << (idx + 1) << " </ci>\n";
                } else {
                    sbml << "            <apply>\n";
                    sbml << "              <times/>\n";
                    sbml << "              <cn> " << weight << " </cn>\n";
                    sbml << "              <ci> S" << (idx + 1) << " </ci>\n";
                    sbml << "            </apply>\n";
                }
            }
            sbml << "          </apply>\n";
        }

        sbml << "        </math>\n";
        sbml << "      </assignmentRule>\n";
    }

    // Global function assignment rules (functions with no arguments)
    for (const auto& func : model.getFunctions()) {
        if (!func.getArgs().empty() || isInternalFunction(func.getName()) ||
            algebraicResidualFunctions.count(func.getName()) != 0 ||
            expressionContainsImplicitSaturatingMacro(func.getExpression(), model)) {
            continue;
        }

        const auto idIt = symbolIds.functions.find(func.getName());
        const auto id = idIt == symbolIds.functions.end()
            ? makeValidSBMLId(func.getName()) : idIt->second;
        sbml << "      <assignmentRule variable=\"" << id << "\">\n";
        sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        sbml << exprToMathML(func.getExpression(), "          ", symbolIds);
        sbml << "        </math>\n";
        sbml << "      </assignmentRule>\n";
    }

    // A BNGL rate-rule lowering uses a synthetic zero-reactant reaction so
    // the continuous state can be represented in the reaction-rule grammar.
    // SBML has a native rateRule for this exact construct.  Re-emit it here
    // so readers such as libRoadRunner do not have to evaluate a signed
    // reaction propensity, which they reject even though the differential
    // equation itself is well-defined.
    if (network != nullptr) {
        for (const auto& rxn : network->reactions.all()) {
            const auto rule = exportedRateRule(model, rxn);
            if (!rule) continue;
            const auto state = rule->state;
            sbml << "      <rateRule variable=\"S" << (state + 1) << "\">\n";
            sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(rule->function->getExpression(), "          ", symbolIds);
            sbml << "        </math>\n";
            sbml << "      </rateRule>\n";
        }
    }

    // Preserve SBML algebraic rules (DAE constraints) directly in <listOfRules>.
    // Expand residual helper functions and resolve single-species observables
    // to their species IDs so both independent SBML consumers and BNG3
    // round-trip re-import see the algebraic variables directly.
    if (!algebraicRules.empty()) {
        const ast::ModelFunctionEvaluator evaluator(model);
        for (const auto& [target, residualText] : algebraicRules) {
            (void)target;
            const auto parsed = parser::parseExpression(residualText);
            const auto expanded = evaluator.expandFunctions(parsed);
            sbml << "      <algebraicRule>\n";
            sbml << "        <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(expanded, "          ", symbolIds, /*preferSpecies=*/true);
            sbml << "        </math>\n";
            sbml << "      </algebraicRule>\n";
        }
    }

    sbml << "    </listOfRules>\n";
    return sbml.str();
}

std::string SbmlWriter::writeEvents(
    const ast::Model& model,
    const std::vector<ObservableGroup>& groups,
    const SymbolIds& symbolIds,
    const engine::GeneratedNetwork* network,
    int level,
    double startTime,
    bool exportActionPhaseEvents,
    const ast::ParameterList* initialParameters) {
    const auto& allEvents = model.getEvents();
    std::vector<const ast::Event*> exportedEvents;
    exportedEvents.reserve(allEvents.size());
    for (const auto& event : allEvents) {
        if (!isInternalPiecewiseBreakpointEvent(event, model)) {
            exportedEvents.push_back(&event);
        }
    }
    // Only synthesize SBML events from multi-phase BNGL actions when requested
    // and the model does not already carry explicit SBML events.
    const auto phaseEvents = (exportActionPhaseEvents && exportedEvents.empty())
        ? collectActionPhaseEvents(model, startTime, initialParameters)
        : std::vector<ActionPhaseEvent>{};
    if (exportedEvents.empty() && phaseEvents.empty()) return {};

    // Match the native event runtime: an observable names its single network
    // species; a model parameter keeps its allocated SBML parameter ID.
    const auto symbolForTarget = [&](const std::string& target) -> std::string {
        for (const auto& group : groups) {
            if (group.name != target) continue;
            if (group.entries.size() != 1 || group.entries.front().second != 1.0) {
                throw std::runtime_error(
                    "SBML export cannot preserve an event assignment to the "
                    "aggregate observable '" + target + "'");
            }
            const std::size_t speciesIdx = group.entries.front().first;
            const bool isConstantSpecies = network
                ? (speciesIdx < network->species.size() &&
                   network->species.get(speciesIdx).isConstant())
                : (speciesIdx < model.getSeedSpecies().size() &&
                   model.getSeedSpecies()[speciesIdx].isConstant());
            if (isConstantSpecies) {
                throw std::runtime_error(
                    "SBML export cannot preserve an event assignment to the "
                    "constant species observable '" + target + "'");
            }
            return "S" + std::to_string(speciesIdx + 1);
        }
        if (model.getParameters().contains(target) &&
            !model.getParameters().isTimeDependent(target)) {
            return symbolIds.parameters.at(target);
        }
        throw std::runtime_error(
            "SBML export cannot preserve an event assignment to the unknown "
            "observable '" + target + "'");
    };

    std::unordered_map<std::string, double> observableStartAmounts;
    if (network) {
        for (const auto& group : groups) {
            double total = 0.0;
            for (const auto& [speciesIdx, weight] : group.entries) {
                if (speciesIdx < network->species.size()) {
                    total += static_cast<double>(weight) * network->species.get(speciesIdx).getAmount();
                }
            }
            observableStartAmounts[group.name] = total;
            observableStartAmounts[makeValidSBMLId(group.name)] = total;
        }
    }
    const ast::ModelFunctionEvaluator functionEvaluator(model);
    const auto isTriggerKnownFalseAtStart = [&](const ast::Expression& triggerExpr) -> bool {
        try {
            const ast::Expression expanded = functionEvaluator.expandFunctions(triggerExpr);
            std::function<bool(const ast::Expression&)> hasUnsupportedTriggerNode =
                [&](const ast::Expression& node) -> bool {
                    using Kind = ast::ExpressionKind;
                    if (node.kind() == Kind::TableFunction) return true;
                    if (node.kind() == Kind::ObservableRef && !node.args().empty()) return true;
                    if (node.kind() == Kind::Function) {
                        const std::string lower = detail::toLowerAscii(node.name());
                        if (lower == "delay" || lower == "uniform" || lower == "normal" ||
                            lower == "exponential" || lower == "gamma" || lower == "lognormal" ||
                            lower == "poisson" || lower == "binomial" || lower == "bernoulli" ||
                            lower == "cauchy" || lower == "chisquare" || lower == "laplace" ||
                            lower == "rayleigh" || lower == "uniformrandom") {
                            return true;
                        }
                    }
                    for (const auto& child : node.args()) {
                        if (hasUnsupportedTriggerNode(child)) return true;
                    }
                    return false;
                };
            if (hasUnsupportedTriggerNode(expanded)) return false;

            const double val = expanded.evaluate(
                [&](const std::string& name) -> double {
                    if (model.getParameters().contains(name)) {
                        return model.getParameters().evaluate(name);
                    }
                    if (const auto it = observableStartAmounts.find(name);
                        it != observableStartAmounts.end()) {
                        return it->second;
                    }
                    for (const auto& comp : model.getCompartments()) {
                        if (comp.getName() == name) {
                            return comp.getVolume();
                        }
                    }
                    if (network && name.size() > 1 && name[0] == 'S') {
                        std::size_t pos = 0;
                        const auto idx = std::stoull(name.substr(1), &pos);
                        if (pos == name.size() - 1 && idx >= 1 && idx <= network->species.size()) {
                            return network->species.get(idx - 1).getAmount();
                        }
                    }
                    throw std::runtime_error("unresolved symbol in L2 initial_value trigger check: " + name);
                },
                startTime);
            return std::isfinite(val) && std::abs(val) <= 1e-12;
        } catch (...) {
            return false;
        }
    };

    std::ostringstream sbml;
    sbml << std::setprecision(17);
    sbml << "    <listOfEvents>\n";
    for (const auto* eventPtr : exportedEvents) {
        const auto& event = *eventPtr;
        const auto idIt = symbolIds.events.find(event.id);
        const auto id = idIt == symbolIds.events.end()
            ? makeValidSBMLId(event.id) : idIt->second;
        if (event.priority && level < 3) {
            throw std::runtime_error(
                "SBML export cannot preserve an event priority below Level 3");
        }
        if (!event.persistent && level < 3) {
            throw std::runtime_error(
                "SBML export cannot preserve a non-persistent event trigger below Level 3");
        }
        if (!event.initialValue && level < 3 && !isTriggerKnownFalseAtStart(event.trigger)) {
            throw std::runtime_error(
                "SBML export cannot preserve event trigger initialValue=\"false\" below Level 3");
        }
        const bool emitUseValuesFromTriggerTime =
            level >= 3 || (level == 2 && gCurrentSbmlVersion >= 4);
        if (!event.useValuesFromTriggerTime && !emitUseValuesFromTriggerTime) {
            throw std::runtime_error(
                "SBML export requires Level 2 Version 4 or Level 3 to preserve useValuesFromTriggerTime=\"false\"");
        }
        sbml << "      <event id=\"" << escapeXml(id)
             << "\" name=\"" << escapeXml(event.id) << "\"";
        if (emitUseValuesFromTriggerTime) {
            sbml << " useValuesFromTriggerTime=\""
                 << (event.useValuesFromTriggerTime ? "true" : "false") << "\"";
        }
        sbml << ">\n";
        sbml << "        <trigger";
        if (level >= 3) {
            sbml << " initialValue=\""
                 << (event.initialValue ? "true" : "false")
                 << "\" persistent=\"" << (event.persistent ? "true" : "false")
                 << "\"";
        }
        sbml << ">\n";
        sbml << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        {
            ScopedBooleanMathML booleanTrigger;
            sbml << exprToMathML(event.trigger, "            ", symbolIds, true);
        }
        sbml << "          </math>\n";
        sbml << "        </trigger>\n";
        if (event.delay) {
            sbml << "        <delay>\n";
            sbml << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(*event.delay, "            ", symbolIds, true);
            sbml << "          </math>\n";
            sbml << "        </delay>\n";
        }
        if (event.priority) {
            sbml << "        <priority>\n";
            sbml << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(*event.priority, "            ", symbolIds, true);
            sbml << "          </math>\n";
            sbml << "        </priority>\n";
        }
        if (!event.assignments.empty()) {
            sbml << "        <listOfEventAssignments>\n";
            for (const auto& assignment : event.assignments) {
                sbml << "          <eventAssignment variable=\""
                     << escapeXml(symbolForTarget(assignment.target)) << "\">\n";
                sbml << "            <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
                sbml << exprToMathML(assignment.value, "              ", symbolIds, true);
                sbml << "            </math>\n";
                sbml << "          </eventAssignment>\n";
            }
            sbml << "        </listOfEventAssignments>\n";
        }
        sbml << "      </event>\n";
    }
    const std::function<ast::Expression(
        const ast::Expression&,
        const std::unordered_map<std::string, ast::Expression>&)> substitutePhaseSymbols =
        [&](const ast::Expression& node,
            const std::unordered_map<std::string, ast::Expression>& env) -> ast::Expression {
        if (env.empty()) return node;
        switch (node.kind()) {
            case ast::ExpressionKind::Number:
                return node;
            case ast::ExpressionKind::Identifier: {
                const auto it = env.find(node.name());
                return it != env.end() ? it->second : node;
            }
            case ast::ExpressionKind::Unary:
                return ast::Expression::unary(
                    node.name(), substitutePhaseSymbols(node.args()[0], env));
            case ast::ExpressionKind::Binary:
                return ast::Expression::binary(
                    node.name(),
                    substitutePhaseSymbols(node.args()[0], env),
                    substitutePhaseSymbols(node.args()[1], env));
            case ast::ExpressionKind::Function: {
                std::vector<ast::Expression> newArgs;
                newArgs.reserve(node.args().size());
                for (const auto& arg : node.args()) {
                    newArgs.push_back(substitutePhaseSymbols(arg, env));
                }
                return ast::Expression::function(node.name(), std::move(newArgs));
            }
            case ast::ExpressionKind::ObservableRef: {
                if (node.args().empty()) {
                    const auto it = env.find(node.name());
                    if (it != env.end()) return it->second;
                }
                std::vector<ast::Expression> newArgs;
                newArgs.reserve(node.args().size());
                for (const auto& arg : node.args()) {
                    newArgs.push_back(substitutePhaseSymbols(arg, env));
                }
                return ast::Expression::observableRef(node.name(), std::move(newArgs));
            }
            case ast::ExpressionKind::TableFunction: {
                if (node.args().empty()) return node;
                return ast::Expression::tableFunction(
                    node.tableXValues(), node.tableYValues(), node.tableFilePath(),
                    substitutePhaseSymbols(node.args()[0], env), node.tableMethod());
            }
        }
        return node;
    };
    const auto parsePhaseValueExpr = [](const std::string& valStr) -> ast::Expression {
        try {
            std::size_t consumed = 0;
            const double numVal = std::stod(valStr, &consumed);
            if (consumed == valStr.size() && std::isfinite(numVal)) {
                return ast::Expression::number(numVal);
            }
        } catch (...) {
        }
        try {
            return parser::parseExpression(valStr);
        } catch (...) {
            return ast::Expression::identifier(valStr);
        }
    };
    for (const auto& phaseEv : phaseEvents) {
        struct ResolvedSpeciesRef {
            std::string sbmlId;
            std::optional<std::size_t> speciesIdx;
        };
        const auto resolveSpeciesSbmlRef = [&](const std::string& target) -> ResolvedSpeciesRef {
            const auto matchesComp = [&](const std::string& graphStr, const std::string& comp, const std::string& canon) {
                if (graphStr == target || canon == target) return true;
                if (!comp.empty()) {
                    if ("@" + comp + ":" + graphStr == target) return true;
                    if ("@" + comp + "::" + graphStr == target) return true;
                    if (graphStr + "@" + comp == target) return true;
                }
                return false;
            };
            if (network) {
                for (std::size_t i = 0; i < network->species.size(); ++i) {
                    const auto& sp = network->species.get(i);
                    if (matchesComp(sp.getSpeciesGraph().toString(), sp.getCompartment(), sp.canonicalName())) {
                        return {"S" + std::to_string(i + 1), i};
                    }
                }
            } else {
                for (std::size_t i = 0; i < model.getSeedSpecies().size(); ++i) {
                    const auto& seed = model.getSeedSpecies()[i];
                    if (matchesComp(seed.getPattern(), seed.getCompartment(), seed.getPattern())) {
                        return {"S" + std::to_string(i + 1), i};
                    }
                }
            }
            if (network && target.find('(') != std::string::npos) {
                try {
                    bool explicitConstant = false;
                    std::string cleanPattern = target;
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

                    ast::Model scratchModel;
                    for (const auto& mt : model.getMoleculeTypes()) {
                        scratchModel.addMoleculeType(mt);
                    }
                    for (const auto& comp : model.getCompartments()) {
                        scratchModel.addCompartment(comp);
                    }
                    parser::SpeciesPatternParseOptions parseOpts;
                    parseOpts.treatUnspecifiedBondAsWildcard = false;
                    parseOpts.reportSyntaxErrors = false;
                    parseOpts.requireFullInput = true;
                    if (auto parsed = parser::parseSpeciesPattern(cleanPattern, scratchModel, parseOpts);
                        parsed.has_value()) {
                        std::string targetComp = parsed->compartment;
                        ast::SpeciesGraph targetSg(std::move(parsed->graph), targetComp);
                        if (targetComp.empty() && !model.getCompartments().empty()) {
                            targetComp = targetSg.inferCompartment(model.getCompartments());
                            targetSg.setCompartment(targetComp);
                        }
                        const std::string targetCanon = targetSg.toString();
                        const std::string targetDedup = targetSg.toStringForDedup();
                        const bool hasPerMolComp =
                            targetDedup.find('@', targetComp.empty() ? 0 : targetComp.size() + 3) !=
                            std::string::npos;

                        const auto matchLoop = [&](bool requireExactConst, bool allowUnscopedComp)
                            -> std::optional<std::size_t> {
                            for (std::size_t i = 0; i < network->species.size(); ++i) {
                                const auto& sp = network->species.get(i);
                                if (requireExactConst && sp.isConstant() != explicitConstant) {
                                    continue;
                                }
                                if (!targetComp.empty()) {
                                    if (sp.getCompartment() != targetComp) continue;
                                } else if (!allowUnscopedComp && !sp.getCompartment().empty()) {
                                    continue;
                                }
                                if (sp.getSpeciesGraph().toStringForDedup() == targetDedup) {
                                    return i;
                                }
                                if (!hasPerMolComp &&
                                    sp.getSpeciesGraph().toString() == targetCanon) {
                                    return i;
                                }
                            }
                            return std::nullopt;
                        };
                        if (const auto idx = matchLoop(explicitConstant, false); idx.has_value()) {
                            return {"S" + std::to_string(*idx + 1), *idx};
                        }
                        if (targetComp.empty()) {
                            if (const auto idx = matchLoop(explicitConstant, true); idx.has_value()) {
                                return {"S" + std::to_string(*idx + 1), *idx};
                            }
                        }
                    }
                } catch (...) {
                }
            }
            return {symbolForTarget(target), std::nullopt};
        };
        struct ResolvedPhaseAssignment {
            std::string varId;
            ast::Expression expr;
        };
        std::vector<ResolvedPhaseAssignment> dedupedAssignments;
        std::unordered_map<std::string, std::size_t> assignIndexByVar;
        std::unordered_map<std::string, ast::Expression> phaseSymbolExprs;
        for (const auto& assignment : phaseEv.assignments) {
            std::string varId;
            std::optional<std::size_t> spIdx;
            if (assignment.kind == "setparameter") {
                const auto it = symbolIds.parameters.find(assignment.target);
                if (it == symbolIds.parameters.end()) {
                    // Do not emit an SBML <eventAssignment> referencing an
                    // undeclared parameter (libSBML rule 21211).
                    continue;
                }
                varId = it->second;
            } else if (assignment.kind == "setvolume") {
                const auto it = symbolIds.compartments.find(assignment.target);
                if (it == symbolIds.compartments.end()) {
                    continue;
                }
                varId = it->second;
            } else {
                const auto spRef = resolveSpeciesSbmlRef(assignment.target);
                varId = spRef.sbmlId;
                spIdx = spRef.speciesIdx;
                if (varId.empty()) {
                    continue;
                }
            }
            ast::Expression valExpr = substitutePhaseSymbols(
                parsePhaseValueExpr(assignment.valueStr), phaseSymbolExprs);
            // SBML L3V2 rule 10305 requires unique eventAssignment variables per <event>.
            // Compose sequential mutations to the same target within one phase.
            if (const auto prevIt = assignIndexByVar.find(varId);
                prevIt != assignIndexByVar.end()) {
                if (assignment.kind == "addconcentration") {
                    dedupedAssignments[prevIt->second].expr = ast::Expression::binary(
                        "+", dedupedAssignments[prevIt->second].expr, valExpr);
                } else {
                    dedupedAssignments[prevIt->second].expr = valExpr;
                }
            } else {
                ast::Expression finalExpr = valExpr;
                if (assignment.kind == "addconcentration") {
                    ast::Expression currentRef = spIdx.has_value()
                        ? ast::Expression::identifier("__bng_sp_" + std::to_string(*spIdx))
                        : ast::Expression::identifier(varId);
                    finalExpr = ast::Expression::binary("+", std::move(currentRef), valExpr);
                }
                assignIndexByVar[varId] = dedupedAssignments.size();
                dedupedAssignments.push_back(
                    ResolvedPhaseAssignment{varId, std::move(finalExpr)});
            }
            if (assignment.kind == "setparameter" || assignment.kind == "setvolume") {
                phaseSymbolExprs.insert_or_assign(
                    assignment.target, dedupedAssignments[assignIndexByVar[varId]].expr);
            }
        }
        if (dedupedAssignments.empty()) {
            continue;
        }
        sbml << "      <event id=\"" << escapeXml(phaseEv.id)
             << "\" name=\"" << escapeXml(phaseEv.id) << "\"";
        const bool emitUseValuesFromTriggerTime =
            level >= 3 || (level == 2 && gCurrentSbmlVersion >= 4);
        if (emitUseValuesFromTriggerTime) {
            sbml << " useValuesFromTriggerTime=\"true\"";
        }
        sbml << ">\n";
        sbml << "        <trigger";
        if (level >= 3) {
            sbml << " initialValue=\"true\" persistent=\"true\"";
        }
        sbml << ">\n";
        sbml << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        sbml << "            <apply>\n";
        sbml << "              <geq/>\n";
        sbml << "              <csymbol encoding=\"text\" "
                "definitionURL=\"http://www.sbml.org/sbml/symbols/time\"> time </csymbol>\n";
        sbml << "              <cn> " << formatXmlDouble(phaseEv.triggerTime) << " </cn>\n";
        sbml << "            </apply>\n";
        sbml << "          </math>\n";
        sbml << "        </trigger>\n";
        sbml << "        <listOfEventAssignments>\n";
        for (const auto& resolved : dedupedAssignments) {
            sbml << "          <eventAssignment variable=\"" << escapeXml(resolved.varId) << "\">\n";
            sbml << "            <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
            sbml << exprToMathML(resolved.expr, "              ", symbolIds);
            sbml << "            </math>\n";
            sbml << "          </eventAssignment>\n";
        }
        sbml << "        </listOfEventAssignments>\n";
        sbml << "      </event>\n";
    }
    sbml << "    </listOfEvents>\n";
    return sbml.str();
}

std::string SbmlWriter::writeReactions(
    const engine::GeneratedNetwork& network,
    const ast::Model& model,
    const SymbolIds& symbolIds,
    int level,
    double startTime,
    bool exportActionPhaseEvents) {
    std::ostringstream sbml;
    sbml << std::setprecision(17);
    const auto& reactions = network.reactions.all();
    if (std::all_of(reactions.begin(), reactions.end(), [&](const auto& rxn) {
            return exportedRateRule(model, rxn).has_value();
        })) {
        return {};
    }
    sbml << "    <listOfReactions>\n";

    const auto derivedRateParams = NetWriter::buildDerivedRateParams(model, network);

    for (std::size_t r = 0; r < reactions.size(); ++r) {
        const auto& rxn = reactions[r];
        std::optional<ast::Expression> derivedRateOverride;
        if (!rxn.getOriginRuleName().empty()) {
            const auto dIt = derivedRateParams.find(rxn.getOriginRuleName());
            if (dIt != derivedRateParams.end() &&
                (dIt->second.isPerReactionLocalFunction || dIt->second.isLocalFunction)) {
                const auto fnIt = dIt->second.perReactionRateFunctions.find(r);
                if (fnIt != dIt->second.perReactionRateFunctions.end()) {
                    derivedRateOverride = fnIt->second.second;
                } else {
                    const auto rateIt = dIt->second.perReactionRates.find(r);
                    if (rateIt != dIt->second.perReactionRates.end()) {
                        derivedRateOverride = ast::Expression::number(rateIt->second.second);
                    } else if (!rxn.getReactants().empty()) {
                        const auto spIt = dIt->second.perSpeciesRates.find(rxn.getReactants()[0]);
                        if (spIt != dIt->second.perSpeciesRates.end()) {
                            derivedRateOverride = ast::Expression::number(spIt->second.second);
                        }
                    }
                }
            }
        }
        // SBML forbids reaction participants governed by a rateRule (20610),
        // even when the reaction flux is zero. The rule already owns this state.
        if (exportedRateRule(model, rxn)) continue;
        const double delay = rxn.getDelayExpression()
            ? engine::delayedTime(*rxn.getDelayExpression(), model) : 0.0;
        const bool delayed = delay > 0.0;
        const bool splitConsuming = delayed && !rxn.isNonConsuming();
        for (int part = 0; part < (splitConsuming ? 2 : 1); ++part) {
        const bool completion = splitConsuming && part == 1;
        const bool hasReactants = !completion && !rxn.getReactants().empty();
        const bool hasProducts = (!splitConsuming || completion) && !rxn.getProducts().empty();
        // SBML reactions must have at least one participant. A delayed source
        // needs only its completion reaction; a delayed sink needs only its
        // initiation reaction.
        if (splitConsuming && !hasReactants && !hasProducts) continue;
        const auto allocated = symbolIds.reactions.find(r);
        std::string reactionId = allocated != symbolIds.reactions.end()
            ? allocated->second : "R" + std::to_string(r + 1);
        if (splitConsuming) reactionId += completion ? "_complete" : "_init";

        sbml << "      <reaction id=\"" << reactionId << "\" reversible=\"false\">\n";

        // Reactants
        if (hasReactants) {
            sbml << "        <listOfReactants>\n";
            std::map<std::size_t, std::size_t> reactantStoichiometry;
            for (const auto idx : rxn.getReactants()) {
                ++reactantStoichiometry[idx];
            }
            for (const auto& [idx, stoich] : reactantStoichiometry) {
                sbml << "          <speciesReference species=\"S" << (idx + 1) << "\"";
                if (level >= 3) {
                    sbml << " constant=\"true\"";
                }
                if (stoich != 1) {
                    sbml << " stoichiometry=\"" << stoich << "\"";
                }
                sbml << "/>\n";
            }
            sbml << "        </listOfReactants>\n";
        }

        // Products
        if (hasProducts) {
            sbml << "        <listOfProducts>\n";
            std::map<std::size_t, std::size_t> productStoichiometry;
            for (const auto idx : rxn.getProducts()) {
                ++productStoichiometry[idx];
            }
            for (const auto& [idx, stoich] : productStoichiometry) {
                sbml << "          <speciesReference species=\"S" << (idx + 1) << "\"";
                if (level >= 3) {
                    sbml << " constant=\"true\"";
                }
                if (stoich != 1) {
                    sbml << " stoichiometry=\"" << stoich << "\"";
                }
                sbml << "/>\n";
            }
            sbml << "        </listOfProducts>\n";
        }

        // Completion still depends on the delayed reactants, but does not
        // consume them. SBML requires species in kinetic math to be declared
        // as participants or modifiers (Core validation rule 21121).
        if (completion) {
            std::set<std::size_t> modifiers(rxn.getReactants().begin(), rxn.getReactants().end());
            for (const auto idx : rxn.getProducts()) modifiers.erase(idx);
            if (!modifiers.empty()) {
                sbml << "        <listOfModifiers>\n";
                for (const auto idx : modifiers) {
                    sbml << "          <modifierSpeciesReference species=\"S" << (idx + 1) << "\"/>\n";
                }
                sbml << "        </listOfModifiers>\n";
            }
        }

        // Kinetic law with MathML
        const bool totalRate =
            hasTotalRateModifier(model, rxn.getOriginRuleName());
        bool consumedReactantsInMath = false;
        const std::string kineticMath = (delayed && (completion || rxn.isNonConsuming()))
            ? rateLawToMathML(
                  rxn, model, network, "                  ", symbolIds,
                  derivedRateOverride, &consumedReactantsInMath, exportActionPhaseEvents)
            : rateLawToMathML(
                  rxn, model, network, "            ", symbolIds,
                  derivedRateOverride, &consumedReactantsInMath, exportActionPhaseEvents);
        // Every SBML kinetic law emitted here is a complete extent flux.  For
        // authored finite-network TotalRate, the writer explicitly adds the
        // reactant factors first; after serialization that product is part of
        // the absolute SBML flux too.  Saturating macros (MM/Sat/Hill) also
        // fold reactants directly into their nonlinear flux expression.
        const bool absoluteFlux = totalRate ||
            bng::compile::isAbsoluteFluxReaction(model, rxn) ||
            consumedReactantsInMath;
        if (totalRate || absoluteFlux) {
            sbml << "        <annotation>\n";
            // A single namespace may only contribute one top-level SBML
            // annotation element. The historical bng:totalRate marker already
            // means its SBML kinetic law is a complete flux; emitting both it
            // and bng:absoluteFlux makes otherwise valid documents invalid.
            if (totalRate) {
                sbml << "          <bng:totalRate xmlns:bng=\"https://bionetgen.org/sbml\"/>\n";
            } else if (absoluteFlux) {
                sbml << "          <bng:absoluteFlux xmlns:bng=\"https://bionetgen.org/sbml\"/>\n";
            }
            sbml << "        </annotation>\n";
        }
        sbml << "        <kineticLaw>\n";
        sbml << "          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n";
        if (delayed && (completion || rxn.isNonConsuming())) {
            sbml << "            <piecewise>\n"
                 << "              <piece>\n"
                 << "                <apply>\n"
                 << "                  <csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/delay\"> delay </csymbol>\n"
                 << kineticMath
                 << exprToMathML(*rxn.getDelayExpression(), "                  ", symbolIds)
                 << "                </apply>\n"
                 << "                <apply><geq/>\n"
                 << exprToMathML(ast::Expression::identifier("time"), "              ", symbolIds)
                 << "              <apply><plus/><cn> " << startTime << " </cn>\n"
                 << exprToMathML(*rxn.getDelayExpression(), "                ", symbolIds)
                 << "              </apply>\n"
                 << "                </apply>\n"
                 << "              </piece>\n"
                 << "              <otherwise><cn> 0 </cn></otherwise>\n"
                 << "            </piecewise>\n";
        } else {
            sbml << kineticMath;
        }
        sbml << "          </math>\n";
        sbml << "        </kineticLaw>\n";

        sbml << "      </reaction>\n";
        }
    }

    sbml << "    </listOfReactions>\n";
    return sbml.str();
}

std::vector<SbmlWriter::ObservableGroup> SbmlWriter::computeObservableGroups(
    const ast::Model& model, const engine::GeneratedNetwork& network) {
    std::vector<ObservableGroup> groups;
    const compile::CompiledModel compiled(model);
    const engine::ObservableProjection projection(compiled);
    const auto& observables = model.getObservables();
    groups.reserve(observables.size());

    for (std::size_t observableIndex = 0; observableIndex < observables.size(); ++observableIndex) {
        const auto& observable = observables[observableIndex];
        ObservableGroup group;
        group.name = observable.getName();
        group.type = observable.getType();

        // Initial SBML id; unified collision-free allocation across species,
        // compartments (including "default"), parameters, functions, and
        // observables happens in computeSymbolIds().
        group.sbmlId = makeValidSBMLId(group.name);

        if (const auto& indexedWeights = observable.getIndexedSpeciesWeights();
            indexedWeights.has_value()) {
            for (const auto& [speciesIndex, weight] : *indexedWeights) {
                if (speciesIndex < network.species.size() && weight > 0.0) {
                    group.entries.push_back(
                        {speciesIndex, static_cast<std::size_t>(std::llround(weight))});
                }
            }
        } else {
            for (std::size_t speciesIndex = 0; speciesIndex < network.species.size(); ++speciesIndex) {
                const auto& species = network.species.get(speciesIndex);
                const int weight = projection.weight(
                    observableIndex,
                    species.getSpeciesGraph().getGraph(),
                    species.getCompartment());
                if (weight > 0) {
                    group.entries.push_back({speciesIndex, static_cast<std::size_t>(weight)});
                }
            }
        }

        groups.push_back(std::move(group));
    }

    return groups;
}

std::string SbmlWriter::exprToMathML(
    const ast::Expression& expr,
    const std::string& indent,
    const SymbolIds& symbolIds,
    bool preferSpecies) {
    const bool topExpectBoolean = gNextExprExpectsBoolean;
    gNextExprExpectsBoolean = false;

    const auto isBooleanExpr = [](const ast::Expression& node) -> bool {
        if (node.kind() == ast::ExpressionKind::Unary) {
            return node.name() == "!" || node.name() == "~";
        }
        if (node.kind() == ast::ExpressionKind::Binary) {
            const auto& op = node.name();
            return op == "==" || op == "!=" || op == "~=" ||
                   op == ">" || op == ">=" || op == "<" || op == "<=" ||
                   op == "&&" || op == "||" || op == "^^";
        }
        return false;
    };

    std::function<std::string(const ast::Expression&, const std::string&, bool)> emit;
    emit = [&](const ast::Expression& node,
               const std::string& ind,
               bool expectBoolean) -> std::string {
        const bool nodeIsBoolean = isBooleanExpr(node);
        if (expectBoolean && !nodeIsBoolean) {
            std::ostringstream wrapped;
            wrapped << ind << "<apply>\n"
                    << ind << "  <neq/>\n"
                    << emit(node, ind + "  ", false)
                    << ind << "  <cn> 0 </cn>\n"
                    << ind << "</apply>\n";
            return wrapped.str();
        }
        if (!expectBoolean && nodeIsBoolean) {
            std::ostringstream wrapped;
            wrapped << ind << "<piecewise>\n"
                    << ind << "  <piece>\n"
                    << ind << "    <cn> 1 </cn>\n"
                    << emit(node, ind + "    ", true)
                    << ind << "  </piece>\n"
                    << ind << "  <otherwise>\n"
                    << ind << "    <cn> 0 </cn>\n"
                    << ind << "  </otherwise>\n"
                    << ind << "</piecewise>\n";
            return wrapped.str();
        }

        std::ostringstream out;
        switch (node.kind()) {
        case ast::ExpressionKind::Number:
            emitMathMLNumber(out, node.numberValue(), ind);
            break;

        case ast::ExpressionKind::Identifier: {
            const bool isClockTime =
                node.name() == "time" ||
                ((node.name() == "TIME" || node.name() == "t") &&
                 symbolIds.parameters.count(node.name()) == 0 &&
                 symbolIds.functions.count(node.name()) == 0 &&
                 symbolIds.observables.count(node.name()) == 0 &&
                 symbolIds.compartments.count(node.name()) == 0);
            const auto isSpeciesAmtPlaceholder = [&](const std::string& s) -> bool {
                if (s.size() <= 5 || s[0] != 'S' || s.rfind("_amt") != s.size() - 4) {
                    return false;
                }
                if (symbolIds.parameters.count(s) != 0) return false;
                for (std::size_t k = 1; k + 4 < s.size(); ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(s[k]))) return false;
                }
                return true;
            };
            if (node.name().rfind("__bng_sp_", 0) == 0) {
                const auto spIdx = std::stoull(node.name().substr(9));
                out << ind << "<ci> S" << (spIdx + 1) << " </ci>\n";
            } else if (isSpeciesAmtPlaceholder(node.name())) {
                out << ind << "<ci> " << node.name().substr(0, node.name().size() - 4) << " </ci>\n";
            } else if (isClockTime) {
                out << ind
                    << "<csymbol encoding=\"text\" "
                    << "definitionURL=\"http://www.sbml.org/sbml/symbols/time\">"
                    << " time </csymbol>\n";
            } else {
                std::string id = node.name();
                if (const auto paramIt = symbolIds.parameters.find(node.name());
                    paramIt != symbolIds.parameters.end()) {
                    id = paramIt->second;
                } else if (const auto funcIt = symbolIds.functions.find(node.name());
                           funcIt != symbolIds.functions.end()) {
                    id = funcIt->second;
                } else if (preferSpecies &&
                           symbolIds.observableSpecies.count(node.name()) != 0) {
                    // An observable that covers one species names that
                    // species, so the exported event keeps its meaning and a
                    // re-imported document can execute it.
                    id = symbolIds.observableSpecies.at(node.name());
                } else if (const auto obsIt = symbolIds.observables.find(node.name());
                           obsIt != symbolIds.observables.end()) {
                    id = obsIt->second;
                } else if (const auto compIt = symbolIds.compartments.find(node.name());
                           compIt != symbolIds.compartments.end()) {
                    id = compIt->second;
                }
                out << ind << "<ci> " << escapeXml(id) << " </ci>\n";
            }
            break;
        }

        case ast::ExpressionKind::Unary:
            if (node.name() == "-") {
                out << ind << "<apply>\n";
                out << ind << "  <minus/>\n";
                out << emit(node.args()[0], ind + "  ", false);
                out << ind << "</apply>\n";
            } else if (node.name() == "!" || node.name() == "~") {
                out << ind << "<apply>\n";
                out << ind << "  <not/>\n";
                out << emit(node.args()[0], ind + "  ", true);
                out << ind << "</apply>\n";
            } else {
                out << emit(node.args()[0], ind, false);
            }
            break;

        case ast::ExpressionKind::Binary: {
            const auto& op = node.name();
            if (op == "%") {
                // Lower modulo (fmod semantics, truncating toward zero) using
                // SBML L2-compatible MathML rather than L3-only <rem/>.
                const auto q = ast::Expression::binary("/", node.args()[0], node.args()[1]);
                const auto truncQ = ast::Expression::function(
                    "if",
                    {ast::Expression::binary(">=", q, ast::Expression::number(0.0)),
                     ast::Expression::function("floor", {q}),
                     ast::Expression::function("ceil", {q})});
                const auto lowered = ast::Expression::binary(
                    "-", node.args()[0], ast::Expression::binary("*", node.args()[1], truncQ));
                return emit(lowered, ind, false);
            }
            const bool logicalOp = (op == "&&" || op == "||" || op == "^^");
            out << ind << "<apply>\n";
            if (op == "+") out << ind << "  <plus/>\n";
            else if (op == "-") out << ind << "  <minus/>\n";
            else if (op == "*") out << ind << "  <times/>\n";
            else if (op == "/") out << ind << "  <divide/>\n";
            else if (op == "^" || op == "**") out << ind << "  <power/>\n";
            else if (op == "==") out << ind << "  <eq/>\n";
            else if (op == "!=" || op == "~=") out << ind << "  <neq/>\n";
            else if (op == ">") out << ind << "  <gt/>\n";
            else if (op == ">=") out << ind << "  <geq/>\n";
            else if (op == "<") out << ind << "  <lt/>\n";
            else if (op == "<=") out << ind << "  <leq/>\n";
            else if (op == "&&") out << ind << "  <and/>\n";
            else if (op == "||") out << ind << "  <or/>\n";
            else if (op == "^^") out << ind << "  <xor/>\n";
            else out << ind << "  <times/>\n";

            out << emit(node.args()[0], ind + "  ", logicalOp);
            out << emit(node.args()[1], ind + "  ", logicalOp);
            out << ind << "</apply>\n";
            break;
        }

        case ast::ExpressionKind::Function:
        case ast::ExpressionKind::ObservableRef: {
            const auto& funcName = node.name();
            std::string lowerName = funcName;
            std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            const bool isClockTimeCall =
                node.args().empty() &&
                (funcName == "time" ||
                 ((funcName == "TIME" || funcName == "t") &&
                  symbolIds.parameters.count(funcName) == 0 &&
                  symbolIds.functions.count(funcName) == 0 &&
                  symbolIds.observables.count(funcName) == 0 &&
                  symbolIds.compartments.count(funcName) == 0));
            if (isClockTimeCall) {
                out << ind
                    << "<csymbol encoding=\"text\" "
                    << "definitionURL=\"http://www.sbml.org/sbml/symbols/time\">"
                    << " time </csymbol>\n";
                break;
            }
            if (funcName == "log10" || funcName == "log2") {
                if (node.args().size() != 1) {
                    throw std::invalid_argument(
                        "SBML writer requires " + funcName + " to have 1 argument");
                }
                const int base = (funcName == "log10") ? 10 : 2;
                out << ind << "<apply>\n"
                    << ind << "  <log/>\n"
                    << ind << "  <logbase>\n"
                    << ind << "    <cn type=\"integer\"> " << base << " </cn>\n"
                    << ind << "  </logbase>\n"
                    << emit(node.args()[0], ind + "  ", false)
                    << ind << "</apply>\n";
                break;
            }
            if (funcName == "rint") {
                if (node.args().size() != 1) {
                    throw std::invalid_argument("SBML writer requires rint to have 1 argument");
                }
                const auto lowered = ast::Expression::function(
                    "floor",
                    {ast::Expression::binary("+", node.args()[0], ast::Expression::number(0.5))});
                return emit(lowered, ind, false);
            }
            if (funcName == "sum") {
                if (node.args().empty()) {
                    out << ind << "<cn> 0 </cn>\n";
                } else if (node.args().size() == 1) {
                    out << emit(node.args()[0], ind, false);
                } else {
                    out << ind << "<apply>\n" << ind << "  <plus/>\n";
                    for (const auto& arg : node.args()) {
                        out << emit(arg, ind + "  ", false);
                    }
                    out << ind << "</apply>\n";
                }
                break;
            }
            if (funcName == "avg") {
                if (node.args().empty()) {
                    throw std::invalid_argument("SBML writer requires avg to have at least 1 argument");
                }
                if (node.args().size() == 1) {
                    out << emit(node.args()[0], ind, false);
                } else {
                    out << ind << "<apply>\n"
                        << ind << "  <divide/>\n"
                        << ind << "  <apply>\n"
                        << ind << "    <plus/>\n";
                    for (const auto& arg : node.args()) {
                        out << emit(arg, ind + "    ", false);
                    }
                    out << ind << "  </apply>\n"
                        << ind << "  <cn> " << node.args().size() << " </cn>\n"
                        << ind << "</apply>\n";
                }
                break;
            }
            if (funcName == "sign") {
                if (node.args().size() != 1) {
                    throw std::invalid_argument("SBML writer requires sign to have 1 argument");
                }
                const auto& x = node.args()[0];
                out << ind << "<piecewise>\n"
                    << ind << "  <piece>\n"
                    << ind << "    <cn> 1 </cn>\n"
                    << emit(ast::Expression::binary(">", x, ast::Expression::number(0.0)),
                            ind + "    ", true)
                    << ind << "  </piece>\n"
                    << ind << "  <piece>\n"
                    << ind << "    <cn> -1 </cn>\n"
                    << emit(ast::Expression::binary("<", x, ast::Expression::number(0.0)),
                            ind + "    ", true)
                    << ind << "  </piece>\n"
                    << ind << "  <piece>\n"
                    << ind << "    <cn> 0 </cn>\n"
                    << emit(ast::Expression::binary("==", x, ast::Expression::number(0.0)),
                            ind + "    ", true)
                    << ind << "  </piece>\n"
                    << ind << "  <otherwise>\n"
                    << emit(x, ind + "    ", false)
                    << ind << "  </otherwise>\n"
                    << ind << "</piecewise>\n";
                break;
            }
            if (funcName == "mratio") {
                throw std::invalid_argument(
                    "SBML writer cannot lower BNGL built-in function 'mratio' to standard SBML MathML");
            }
            if ((lowerName == "sat" || lowerName == "mm") && node.args().size() == 3) {
                const auto& vmax = node.args()[0];
                const auto& km = node.args()[1];
                const auto& s = node.args()[2];
                const auto zero = ast::Expression::number(0.0);
                const auto denom = ast::Expression::binary("+", km, s);
                const auto lowered = ast::Expression::function(
                    "if",
                    {ast::Expression::binary(
                         "||",
                         ast::Expression::binary("==", denom, zero),
                         ast::Expression::binary(
                             "&&",
                             ast::Expression::binary(">=", km, zero),
                             ast::Expression::binary("<=", s, zero))),
                     zero,
                     ast::Expression::binary(
                         "/",
                         ast::Expression::binary("*", vmax, s),
                         denom)});
                return emit(lowered, ind, false);
            }
            if (lowerName == "mm" && node.args().size() == 4) {
                const auto lowered = lowerFourArgumentMM(node);
                return emit(lowered, ind, false);
            }
            if (lowerName == "hill" && node.args().size() == 4) {
                const auto& vmax = node.args()[0];
                const auto& kh = node.args()[1];
                const auto& n = node.args()[2];
                const auto& s = node.args()[3];
                const auto zero = ast::Expression::number(0.0);
                const auto one = ast::Expression::number(1.0);
                const auto half = ast::Expression::number(0.5);
                // Overflow-safe log-ratio sigmoid matching evaluateHillRate:
                // u = n * (ln(s) - ln(kh)); u >= 0 -> vmax/(1+exp(-u)), else vmax*exp(u)/(1+exp(u)).
                const auto u = ast::Expression::binary(
                    "*", n,
                    ast::Expression::binary(
                        "-",
                        ast::Expression::function("ln", {s}),
                        ast::Expression::function("ln", {kh})));
                const auto posBranch = ast::Expression::binary(
                    "/", vmax,
                    ast::Expression::binary(
                        "+", one,
                        ast::Expression::function("exp", {ast::Expression::unary("-", u)})));
                const auto expU = ast::Expression::function("exp", {u});
                const auto negBranch = ast::Expression::binary(
                    "*", vmax,
                    ast::Expression::binary(
                        "/", expU, ast::Expression::binary("+", one, expU)));
                const auto logSafe = ast::Expression::function(
                    "if", {ast::Expression::binary(">=", u, zero), posBranch, negBranch});
                const auto khZeroBranch = ast::Expression::function(
                    "if",
                    {ast::Expression::binary(">", n, zero), vmax,
                     ast::Expression::function(
                         "if", {ast::Expression::binary("==", n, zero),
                                ast::Expression::binary("*", half, vmax), zero})});
                const auto sNonPosBranch = ast::Expression::function(
                    "if",
                    {ast::Expression::binary(
                         "&&", ast::Expression::binary(">", kh, zero),
                         ast::Expression::binary("<", n, zero)),
                     vmax,
                     ast::Expression::function(
                         "if",
                         {ast::Expression::binary(
                              "&&", ast::Expression::binary(">", kh, zero),
                              ast::Expression::binary("==", n, zero)),
                          ast::Expression::binary("*", half, vmax), zero})});
                const auto fallbackPow = ast::Expression::binary(
                    "/",
                    ast::Expression::binary("*", vmax, ast::Expression::binary("^", s, n)),
                    ast::Expression::binary(
                        "+", ast::Expression::binary("^", kh, n),
                        ast::Expression::binary("^", s, n)));
                const auto lowered = ast::Expression::function(
                    "if",
                    {ast::Expression::binary("<=", s, zero), sNonPosBranch,
                     ast::Expression::function(
                         "if",
                         {ast::Expression::binary(">", kh, zero), logSafe,
                          ast::Expression::function(
                              "if", {ast::Expression::binary("==", kh, zero),
                                     khZeroBranch, fallbackPow})})});
                return emit(lowered, ind, false);
            }
            if (lowerName == "arrhenius" && node.args().size() == 2) {
                const auto lowered = ast::Expression::function(
                    "exp", {ast::Expression::unary("-", node.args()[1])});
                return emit(lowered, ind, false);
            }
            // Built-in math functions
            if (funcName == "exp" || funcName == "log" || funcName == "ln" ||
                funcName == "sin" || funcName == "cos" || funcName == "tan" ||
                funcName == "asin" || funcName == "acos" || funcName == "atan" ||
                funcName == "sinh" || funcName == "cosh" || funcName == "tanh" ||
                funcName == "asinh" || funcName == "acosh" || funcName == "atanh" ||
                funcName == "abs" || funcName == "sqrt" || funcName == "floor" ||
                funcName == "ceil" || funcName == "ceiling" ||
                funcName == "quotient" || funcName == "rem" ||
                funcName == "factorial" || funcName == "min" || funcName == "max") {
                if (funcName == "min" || funcName == "max") {
                    const auto& args = node.args();
                    if (args.empty()) {
                        out << ind << "<notanumber/>\n";
                    } else {
                        const bool isMin = funcName == "min";
                        const std::function<std::string(std::size_t, std::size_t, const std::string&)>
                            emitExtremum = [&](std::size_t first, std::size_t last,
                                               const std::string& levelIndent) {
                                if (first == last) {
                                    return emit(args[first], levelIndent, false);
                                }
                                std::ostringstream nested;
                                nested << levelIndent << "<piecewise>\n";
                                nested << levelIndent << "  <piece>\n";
                                nested << emitExtremum(first, last - 1, levelIndent + "    ");
                                nested << levelIndent << "    <apply>\n";
                                nested << levelIndent << "      <"
                                       << (isMin ? "lt" : "gt") << "/>\n";
                                nested << emitExtremum(first, last - 1, levelIndent + "      ");
                                nested << emit(args[last], levelIndent + "      ", false);
                                nested << levelIndent << "    </apply>\n";
                                nested << levelIndent << "  </piece>\n";
                                nested << levelIndent << "  <otherwise>\n";
                                nested << emit(args[last], levelIndent + "    ", false);
                                nested << levelIndent << "  </otherwise>\n";
                                nested << levelIndent << "</piecewise>\n";
                                return nested.str();
                            };
                        out << emitExtremum(0, args.size() - 1, ind);
                    }
                    break;
                }
                if (funcName == "quotient" || funcName == "rem") {
                    if (node.args().size() != 2) {
                        throw std::invalid_argument(
                            "SBML writer requires 2 arguments for '" + funcName + "'");
                    }
                    const bool supportsL3V2Ops =
                        gCurrentSbmlLevel > 3 ||
                        (gCurrentSbmlLevel == 3 && gCurrentSbmlVersion >= 2);
                    if (!supportsL3V2Ops) {
                        // <quotient/> and <rem/> were added in SBML L3V2; lower to
                        // truncating division via floor/ceil/if for L2 and L3V1.
                        const auto q = ast::Expression::binary("/", node.args()[0], node.args()[1]);
                        const auto truncQ = ast::Expression::function(
                            "if",
                            {ast::Expression::binary(">=", q, ast::Expression::number(0.0)),
                             ast::Expression::function("floor", {q}),
                             ast::Expression::function("ceil", {q})});
                        if (funcName == "quotient") {
                            return emit(truncQ, ind, false);
                        }
                        const auto lowered = ast::Expression::binary(
                            "-", node.args()[0],
                            ast::Expression::binary("*", node.args()[1], truncQ));
                        return emit(lowered, ind, false);
                    }
                }
                if (funcName == "factorial" && node.args().size() != 1) {
                    throw std::invalid_argument(
                        "SBML writer requires 1 argument for 'factorial'");
                }
                out << ind << "<apply>\n";
                if (funcName == "ln" || funcName == "log") {
                    out << ind << "  <ln/>\n";
                } else if (funcName == "exp") {
                    out << ind << "  <exp/>\n";
                } else if (funcName == "sqrt") {
                    out << ind << "  <root/>\n";
                } else if (funcName == "abs") {
                    out << ind << "  <abs/>\n";
                } else if (funcName == "floor") {
                    out << ind << "  <floor/>\n";
                } else if (funcName == "ceil" || funcName == "ceiling") {
                    out << ind << "  <ceiling/>\n";
                } else if (funcName == "factorial") {
                    out << ind << "  <factorial/>\n";
                } else if (funcName == "quotient") {
                    out << ind << "  <quotient/>\n";
                } else if (funcName == "rem") {
                    out << ind << "  <rem/>\n";
                } else {
                    const auto sbmlFunctionName = [&]() -> const char* {
                        if (funcName == "asin") return "arcsin";
                        if (funcName == "acos") return "arccos";
                        if (funcName == "atan") return "arctan";
                        if (funcName == "asinh") return "arcsinh";
                        if (funcName == "acosh") return "arccosh";
                        if (funcName == "atanh") return "arctanh";
                        return funcName.c_str();
                    }();
                    out << ind << "  <" << sbmlFunctionName << "/>\n";
                }
                for (const auto& arg : node.args()) {
                    out << emit(arg, ind + "  ", false);
                }
                out << ind << "</apply>\n";
            } else if (funcName == "delay" || funcName == "rateOf") {
                // SBML Level 3 Version 2 spells the delay and rateOf csymbols
                // as <csymbol> elements inside <apply> (Core Sec. 3.4.6, "Use
                // of csymbol elements in MathML expressions in SBML").
                // MathML has no <delay/> or <rateOf/> operator, so emitting
                // such an element would produce a document that libSBML
                // rejects.  libSBML 5.21.1 serializes both csymbols in
                // exactly this form.
                const auto declared = symbolIds.parameterizedFunctions.find(funcName);
                if (declared != symbolIds.parameterizedFunctions.end()) {
                    throw std::invalid_argument(
                        "SBML writer cannot write the model function '" + funcName +
                        "' with " + std::to_string(declared->second) +
                        " argument(s): the name collides with the SBML Level 3 "
                        "Version 2 " + funcName + " csymbol");
                }
                const std::size_t expected =
                    funcName == "delay" ? 2U : 1U;
                if (node.args().size() != expected) {
                    throw std::invalid_argument(
                        "SBML writer cannot lower " + funcName + " with " +
                        std::to_string(node.args().size()) +
                        " arguments; SBML Level 3 Version 2 requires " +
                        std::to_string(expected));
                }
                out << ind << "<apply>\n";
                out << ind
                    << "  <csymbol encoding=\"text\" definitionURL=\""
                    << "http://www.sbml.org/sbml/symbols/" << funcName << "\">"
                    << " " << funcName << " </csymbol>\n";
                for (const auto& arg : node.args()) {
                    out << emit(arg, ind + "  ", false);
                }
                out << ind << "</apply>\n";
            } else if (isDistribFunction(funcName)) {
                const auto arity = node.args().size();
                const bool validArity =
                    (funcName == "distrib_uniform" && arity == 2) ||
                    (funcName == "distrib_bernoulli" && arity == 1) ||
                    ((funcName == "distrib_normal" ||
                      funcName == "distrib_binomial" ||
                      funcName == "distrib_gamma" ||
                      funcName == "distrib_lognormal") &&
                     (arity == 2 || arity == 4)) ||
                    ((funcName == "distrib_cauchy" ||
                      funcName == "distrib_laplace") &&
                     (arity == 1 || arity == 2 || arity == 4)) ||
                    ((funcName == "distrib_chisquare" ||
                      funcName == "distrib_exponential" ||
                      funcName == "distrib_poisson" ||
                      funcName == "distrib_rayleigh") &&
                     (arity == 1 || arity == 3));
                if (!validArity) {
                    throw std::invalid_argument(
                        "SBML distrib function '" + funcName +
                        "' has an invalid argument count");
                }
                const auto symbol = funcName.substr(std::string("distrib_").size());
                out << ind << "<apply>\n"
                    << ind << "  <csymbol encoding=\"text\" "
                    << "definitionURL=\"http://www.sbml.org/sbml/symbols/distrib/"
                    << symbol << "\"> " << symbol << " </csymbol>\n";
                for (const auto& arg : node.args()) {
                    out << emit(arg, ind + "  ", false);
                }
                out << ind << "</apply>\n";
            } else if (funcName == "if" && node.args().size() == 3) {
                // Piecewise for if(cond, then, else) with coerced boolean condition
                out << ind << "<piecewise>\n";
                out << ind << "  <piece>\n";
                out << emit(node.args()[1], ind + "    ", false);
                out << emit(node.args()[0], ind + "    ", true);
                out << ind << "  </piece>\n";
                out << ind << "  <otherwise>\n";
                out << emit(node.args()[2], ind + "    ", false);
                out << ind << "  </otherwise>\n";
                out << ind << "</piecewise>\n";
            } else if (!node.args().empty()) {
                if (const auto it = symbolIds.functions.find(funcName);
                    it != symbolIds.functions.end()) {
                    out << ind << "<apply>\n";
                    out << ind << "  <ci> " << escapeXml(it->second) << " </ci>\n";
                    for (const auto& arg : node.args()) {
                        out << emit(arg, ind + "  ", false);
                    }
                    out << ind << "</apply>\n";
                } else {
                    throw std::invalid_argument(
                        "SBML writer cannot lower function '" + funcName + "' with " +
                        std::to_string(node.args().size()) + " argument(s) to SBML MathML");
                }
            } else {
                // Reference to zero-argument model-defined function or observable
                std::string id = funcName;
                if (node.kind() == ast::ExpressionKind::ObservableRef) {
                    if (preferSpecies &&
                        symbolIds.observableSpecies.count(funcName) != 0) {
                        id = symbolIds.observableSpecies.at(funcName);
                    } else if (const auto obsIt = symbolIds.observables.find(funcName);
                        obsIt != symbolIds.observables.end()) {
                        id = obsIt->second;
                    } else if (const auto funcIt = symbolIds.functions.find(funcName);
                               funcIt != symbolIds.functions.end()) {
                        id = funcIt->second;
                    }
                } else if (const auto funcIt = symbolIds.functions.find(funcName);
                           funcIt != symbolIds.functions.end()) {
                    id = funcIt->second;
                } else if (preferSpecies &&
                           symbolIds.observableSpecies.count(funcName) != 0) {
                    id = symbolIds.observableSpecies.at(funcName);
                } else if (const auto obsIt = symbolIds.observables.find(funcName);
                           obsIt != symbolIds.observables.end()) {
                    id = obsIt->second;
                } else if (const auto paramIt = symbolIds.parameters.find(funcName);
                           paramIt != symbolIds.parameters.end()) {
                    id = paramIt->second;
                } else if (const auto compIt = symbolIds.compartments.find(funcName);
                           compIt != symbolIds.compartments.end()) {
                    id = compIt->second;
                }
                out << ind << "<ci> " << escapeXml(id) << " </ci>\n";
            }
            break;
        }

        case ast::ExpressionKind::TableFunction: {
            std::vector<double> loadedX;
            std::vector<double> loadedY;
            if (node.tableXValues().empty() && !node.tableFilePath().empty()) {
#ifdef BNG3_HOSTED_PROFILE
                throw std::runtime_error(
                    "HOST_FS_UNSUPPORTED: file-backed tfun('" + node.tableFilePath() +
                    "') is not supported in hosted profile; inline table values are required");
#else
                const auto table = TfunReader::readForModel(
                    node.tableFilePath(), gCurrentModelSourcePath, gCurrentTfunBaseDir);
                loadedX = table.times;
                loadedY = table.values;
#endif
            }
            const auto& xValues = loadedX.empty() ? node.tableXValues() : loadedX;
            const auto& yValues = loadedY.empty() ? node.tableYValues() : loadedY;
            if (xValues.empty() || xValues.size() != yValues.size()) {
                throw std::invalid_argument(
                    "SBML writer cannot lower an empty or mismatched BNGL table function");
            }
            for (std::size_t index = 0; index < xValues.size(); ++index) {
                if (!std::isfinite(xValues[index]) || !std::isfinite(yValues[index]) ||
                    (index > 0 && xValues[index] < xValues[index - 1])) {
                    throw std::invalid_argument(
                        "SBML writer cannot lower a non-finite or non-monotone BNGL table function");
                }
            }
            if (node.args().size() != 1) {
                throw std::invalid_argument(
                    "SBML writer cannot lower a table function without one counter expression");
            }

            auto emitNumber = [&](double value, const std::string& numberIndent) {
                std::ostringstream number;
                number << numberIndent << "<cn> " << std::setprecision(17)
                       << value << " </cn>\n";
                return number.str();
            };
            const auto& counter = node.args().front();
            if (xValues.size() == 1) {
                out << emitNumber(yValues.front(), ind);
                break;
            }

            auto emitCondition = [&](double upper, const std::string& conditionIndent) {
                std::ostringstream condition;
                condition << conditionIndent << "<apply>\n"
                          << conditionIndent << "  <lt/>\n"
                          << emit(counter, conditionIndent + "  ", false)
                          << emitNumber(upper, conditionIndent + "  ")
                          << conditionIndent << "</apply>\n";
                return condition.str();
            };

            out << ind << "<piecewise>\n";
            {
                const std::string pieceIndent = ind + "  ";
                out << pieceIndent << "<piece>\n";
                const std::string valueIndent = pieceIndent + "  ";
                out << emitNumber(yValues.front(), valueIndent)
                    << emitCondition(xValues.front(), valueIndent)
                    << pieceIndent << "</piece>\n";
            }
            for (std::size_t index = 0; index + 1 < xValues.size(); ++index) {
                if (xValues[index + 1] == xValues[index]) {
                    continue;
                }
                const std::string pieceIndent = ind + "  ";
                out << pieceIndent << "<piece>\n";
                const std::string valueIndent = pieceIndent + "  ";
                if (node.tableMethod() == "step") {
                    out << emitNumber(yValues[index], valueIndent);
                } else {
                    const double denominator = xValues[index + 1] - xValues[index];
                    out << valueIndent << "<apply>\n"
                        << valueIndent << "  <plus/>\n"
                        << emitNumber(yValues[index], valueIndent + "  ")
                        << valueIndent << "  <apply>\n"
                        << valueIndent << "    <times/>\n"
                        << valueIndent << "    <apply>\n"
                        << valueIndent << "      <divide/>\n"
                        << valueIndent << "      <apply>\n"
                        << valueIndent << "        <minus/>\n"
                        << emit(counter, valueIndent + "        ", false)
                        << emitNumber(xValues[index], valueIndent + "        ")
                        << valueIndent << "      </apply>\n"
                        << emitNumber(denominator, valueIndent + "      ")
                        << valueIndent << "    </apply>\n"
                        << valueIndent << "    <apply>\n"
                        << valueIndent << "      <minus/>\n"
                        << emitNumber(yValues[index + 1], valueIndent + "      ")
                        << emitNumber(yValues[index], valueIndent + "      ")
                        << valueIndent << "    </apply>\n"
                        << valueIndent << "  </apply>\n"
                        << valueIndent << "</apply>\n";
                }
                out << emitCondition(xValues[index + 1], valueIndent)
                    << pieceIndent << "</piece>\n";
            }
            out << ind << "  <otherwise>\n"
                << emitNumber(yValues.back(), ind + "    ")
                << ind << "  </otherwise>\n"
                << ind << "</piecewise>\n";
            break;
        }
        }
        return out.str();
    };

    return emit(expr, indent, topExpectBoolean);
}

std::string SbmlWriter::rateLawToMathML(
    const ast::Rxn& rxn,
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::string& indent,
    const SymbolIds& symbolIds,
    const std::optional<ast::Expression>& derivedRateOverride,
    bool* outConsumedReactants,
    bool exportActionPhaseEvents) {
    if (outConsumedReactants != nullptr) {
        *outConsumedReactants = false;
    }
    std::ostringstream out;
    out << std::setprecision(17);

    // Build rate expression: unitFactor * statFactor * rateConstant * reactants.
    // The ODE engine and NetWriter apply compartment conversion to the
    // generated network rate. SBML must carry the same factor or a
    // round-trip changes bimolecular/zero-order kinetics.
    // If the rate law has a functional expression, use that; otherwise parse the rate string

    std::vector<std::string> terms;
    const bool totalRate = hasTotalRateModifier(model, rxn.getOriginRuleName());
    const bool absoluteFlux =
        bng::compile::isAbsoluteFluxReaction(model, rxn);
    const bool suppressUnitConv = totalRate || absoluteFlux;
    const std::optional<ast::Expression> dynUnitExpr =
        !suppressUnitConv
            ? NetWriter::dynamicUnitConversionExpression(
                  rxn, model, network, exportActionPhaseEvents)
            : std::nullopt;
    const std::optional<double> unitFactor = dynUnitExpr.has_value()
        ? std::nullopt
        : NetWriter::computeUnitConversionFactor(rxn, model, network);
    // In BNG3, TotalRate and Atomizer absolute fluxes suppress both the
    // reaction-center symmetry factor and compartment unit conversion
    // (consistent with NetWriter, OdeIntegrator, and test_engine_network_factor_agreement).
    double combinedFactor = suppressUnitConv ? 1.0 : rxn.getFactor();
    if (!suppressUnitConv && unitFactor.has_value()) {
        combinedFactor *= *unitFactor;
    }

    // Handle the rate expression
    const auto& rateExpr = rxn.getRateExpression();
    std::optional<ast::Expression> effectiveRateExpr =
        derivedRateOverride.has_value() ? derivedRateOverride : rateExpr;
    if (!effectiveRateExpr.has_value()) {
        std::string cleanRate = rxn.getRateLaw();
        const auto localPos = cleanRate.find("|local:");
        if (localPos != std::string::npos) {
            cleanRate = cleanRate.substr(0, localPos);
        }
        bool isBareNumeric = false;
        try {
            std::size_t pos = 0;
            (void)std::stod(cleanRate, &pos);
            if (pos == cleanRate.size()) isBareNumeric = true;
        } catch (...) {}
        const bool isKnownBareSymbol =
            symbolIds.parameters.count(cleanRate) != 0 ||
            symbolIds.functions.count(cleanRate) != 0 ||
            model.getParameters().contains(cleanRate);
        if (!isBareNumeric && !isKnownBareSymbol) {
            double leadingFactor = 1.0;
            if (auto parsed = detail::parseRateLawExpression(cleanRate, leadingFactor);
                parsed.has_value()) {
                effectiveRateExpr = std::move(*parsed);
                combinedFactor *= leadingFactor;
            }
        }
    }
    if (!effectiveRateExpr.has_value()) {
        if (const auto* originExpr = rateExpressionForOrigin(model, rxn.getOriginRuleName())) {
            if (expressionContainsAnySaturatingMacro(*originExpr, model)) {
                effectiveRateExpr = *originExpr;
            }
        }
    }

    if (effectiveRateExpr.has_value() &&
        expressionContainsAnySaturatingMacro(*effectiveRateExpr, model)) {
        std::unordered_map<std::string, std::size_t> paramIndex;
        for (std::size_t i = 0; i < model.getParameters().all().size(); ++i) {
            paramIndex.emplace(model.getParameters().all()[i].getName(), i);
        }
        std::unordered_map<std::string, std::size_t> obsIndex;
        for (std::size_t i = 0; i < model.getObservables().size(); ++i) {
            obsIndex.emplace(model.getObservables()[i].getName(), i);
        }
        bool consumedReactants = false;
        const auto lowered = ast::partialEvaluate(
            detail::expandTopLevelRateExpression(
                *effectiveRateExpr, rxn, model.getFunctions(),
                paramIndex, obsIndex, consumedReactants),
            model.getFunctions());
        if (outConsumedReactants != nullptr) {
            *outConsumedReactants = consumedReactants;
        }
        const bool multiplyReactants = !absoluteFlux && !consumedReactants && !rxn.getReactants().empty();
        const bool hasCombinedFactor = std::abs(combinedFactor - 1.0) > 1e-12;
        if (!hasCombinedFactor && !multiplyReactants && !dynUnitExpr.has_value()) {
            out << exprToMathML(lowered, indent, symbolIds);
        } else {
            out << indent << "<apply>\n";
            out << indent << "  <times/>\n";
            if (hasCombinedFactor) {
                out << indent << "  <cn> " << combinedFactor << " </cn>\n";
            }
            if (dynUnitExpr.has_value()) {
                out << exprToMathML(*dynUnitExpr, indent + "  ", symbolIds);
            }
            out << exprToMathML(lowered, indent + "  ", symbolIds);
            if (multiplyReactants) {
                for (const auto idx : rxn.getReactants()) {
                    out << indent << "  <ci> S" << (idx + 1) << " </ci>\n";
                }
            }
            out << indent << "</apply>\n";
        }
        return out.str();
    }

    const auto isClockTime = [&](const std::string& sym) {
        if (sym == "time") return true;
        if (sym == "TIME" || sym == "t") {
            return symbolIds.parameters.count(sym) == 0 &&
                   symbolIds.functions.count(sym) == 0 &&
                   symbolIds.observables.count(sym) == 0 &&
                   symbolIds.compartments.count(sym) == 0;
        }
        return false;
    };

    const bool hasExpressionRate = effectiveRateExpr.has_value() &&
        (effectiveRateExpr->kind() != ast::ExpressionKind::Identifier ||
         isClockTime(effectiveRateExpr->name()) ||
         symbolIds.observables.count(effectiveRateExpr->name()) != 0 ||
         symbolIds.compartments.count(effectiveRateExpr->name()) != 0);

    if (hasExpressionRate) {
        // Functional, clock-time, or compound rate law - emit the expression
        // with reactant multiplication when needed. Model-defined functions and
        // observables are emitted as references by exprToMathML and are declared
        // by assignment rules.
        const bool hasCombinedFactor = std::abs(combinedFactor - 1.0) > 1e-12;
        const bool multiplyReactants = !absoluteFlux && !rxn.getReactants().empty();
        if (!hasCombinedFactor && !dynUnitExpr.has_value() && !multiplyReactants) {
            out << exprToMathML(*effectiveRateExpr, indent, symbolIds);
        } else {
            out << indent << "<apply>\n";
            out << indent << "  <times/>\n";

            if (hasCombinedFactor) {
                emitMathMLNumber(out, combinedFactor, indent + "  ");
            }
            if (dynUnitExpr.has_value()) {
                out << exprToMathML(*dynUnitExpr, indent + "  ", symbolIds);
            }

            out << exprToMathML(*effectiveRateExpr, indent + "  ", symbolIds);

            // TotalRate expressions already contain the complete SBML flux.
            // Ordinary BNGL rate expressions are coefficients and retain the
            // mass-action reactant factors in the SBML kinetic law.
            if (multiplyReactants) {
                for (const auto idx : rxn.getReactants()) {
                    out << indent << "  <ci> S" << (idx + 1) << " </ci>\n";
                }
            }

            out << indent << "</apply>\n";
        }
    } else {
        // Elementary mass-action rate law
        // Try to parse rate as number, or reference parameter
        const std::string& rateLaw = rxn.getRateLaw();

        // Strip any |local: suffix from rate law
        std::string cleanRate = rateLaw;
        auto localPos = cleanRate.find("|local:");
        if (localPos != std::string::npos) {
            cleanRate = cleanRate.substr(0, localPos);
        }

        bool isNumeric = false;
        double rateVal = 0.0;
        try {
            std::size_t pos = 0;
            rateVal = std::stod(cleanRate, &pos);
            if (pos == cleanRate.size()) isNumeric = true;
        } catch (...) {}

        // Count total multiplication terms
        int termCount = 0;
        if (std::abs(combinedFactor - 1.0) > 1e-12) termCount++;
        if (dynUnitExpr.has_value()) termCount++;
        termCount++; // rate constant
        if (!absoluteFlux) {
            termCount += static_cast<int>(rxn.getReactants().size());
        }

        if (termCount <= 1) {
            // Just the rate constant
            if (isNumeric) {
                double combined = combinedFactor * rateVal;
                emitMathMLNumber(out, combined, indent);
            } else if (isClockTime(cleanRate)) {
                out << indent
                    << "<csymbol encoding=\"text\" "
                    << "definitionURL=\"http://www.sbml.org/sbml/symbols/time\">"
                    << " time </csymbol>\n";
            } else {
                std::string id = makeValidSBMLId(cleanRate);
                if (const auto paramIt = symbolIds.parameters.find(cleanRate);
                    paramIt != symbolIds.parameters.end()) {
                    id = paramIt->second;
                } else if (const auto funcIt = symbolIds.functions.find(cleanRate);
                           funcIt != symbolIds.functions.end()) {
                    id = funcIt->second;
                }
                out << indent << "<ci> " << escapeXml(id) << " </ci>\n";
            }
        } else {
            out << indent << "<apply>\n";
            out << indent << "  <times/>\n";

            if (dynUnitExpr.has_value()) {
                out << exprToMathML(*dynUnitExpr, indent + "  ", symbolIds);
            }
            if (isNumeric) {
                double combined = combinedFactor * rateVal;
                out << indent << "  <cn> " << combined << " </cn>\n";
            } else {
                if (std::abs(combinedFactor - 1.0) > 1e-12) {
                    out << indent << "  <cn> " << combinedFactor << " </cn>\n";
                }
                if (isClockTime(cleanRate)) {
                    out << indent
                        << "  <csymbol encoding=\"text\" "
                        << "definitionURL=\"http://www.sbml.org/sbml/symbols/time\">"
                        << " time </csymbol>\n";
                } else {
                    std::string id = makeValidSBMLId(cleanRate);
                    if (const auto paramIt = symbolIds.parameters.find(cleanRate);
                        paramIt != symbolIds.parameters.end()) {
                        id = paramIt->second;
                    } else if (const auto funcIt = symbolIds.functions.find(cleanRate);
                               funcIt != symbolIds.functions.end()) {
                        id = funcIt->second;
                    }
                    out << indent << "  <ci> " << escapeXml(id) << " </ci>\n";
                }
            }

            // Ordinary BNGL rates are coefficients and need their reactant
            // factors. TotalRate laws already contain the complete flux.
            if (!absoluteFlux) {
                for (const auto idx : rxn.getReactants()) {
                    out << indent << "  <ci> S" << (idx + 1) << " </ci>\n";
                }
            }

            out << indent << "</apply>\n";
        }
    }

    return out.str();
}

} // namespace bng::io
