#include "compile/LegacyAstLowering.hpp"
#include "compile/TotalRate.hpp"
#include "compile/UnitAnalysis.hpp"
#include "ast/EventSupport.hpp"
#include "OdeIntegrator.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <mutex>
#include <string>
#ifndef BNG3_HOSTED_PROFILE
#include <future>
#include <thread>
#include "engine/BatchSsa.hpp"
#include "engine/gpu/GpuSsaBackend.hpp"
#endif

#include "ast/ExpressionBuiltins.hpp"
#include "ast/Function.hpp"
#include "ast/ReactionRule.hpp"
#include "DelayedSemanticsGuard.hpp"
#include "compile/CompiledRateLaw.hpp"
#include "compile/energy/BarrierCompiler.hpp"
#include "core/List.hpp"
#include "core/PatternMatching.hpp"
#include "core/Ullmann.hpp"
#include "io/NetWriter.hpp"
#include "parser/ParseBngl.hpp"
#include "parser/antlr_compat.hpp"

// SUNDIALS/CVODE includes (v7.x API)
#include "cvode/cvode.h"
#ifndef BNG3_HOSTED_PROFILE
#include "ida/ida.h"
#endif
#include "nvector/nvector_serial.h"
#include "sundials/sundials_context.h"
#include "sundials/sundials_nonlinearsolver.h"
#include "sundials/sundials_types.h"
#include "sunlinsol/sunlinsol_dense.h"
#include "sunlinsol/sunlinsol_spgmr.h"
#include "sunmatrix/sunmatrix_dense.h"
#include "sunnonlinsol/sunnonlinsol_fixedpoint.h"

namespace bng::engine {

namespace {

bool isResultFunction(const std::string& name) {
    // Internal concentration/rate helper functions are implementation
    // details.  Keep the result payload bounded to user-visible algebraic
    // outputs (including species assignment functions), while still allowing
    // the resolver below to use every zero-argument helper internally.
    return !name.empty() && name.front() != '_' &&
           name.rfind("__assign_rule__", 0) != 0 &&
           name.rfind("__rate_rule_in_", 0) != 0 &&
           name.rfind("__rate_rule_out_", 0) != 0 &&
           name.rfind("__rate_rule__", 0) != 0 &&
           name.rfind("__rate_rule_pos__", 0) != 0 &&
           name.rfind("__rate_rule_neg__", 0) != 0;
}

// Delegate rate string evaluation to shared compile-owned implementation.
double evaluateRateString(const std::string& rateStr,
                          const std::function<double(const std::string&)>& resolve) {
    return bng::compile::evaluateRateString(rateStr, resolve);
}

constexpr const char* kCompartmentVolumePrefix = "\x1f__bng3_comp_vol__";

std::string toLowerAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool containsArrheniusCall(const ast::Expression& expr) {
    if (expr.kind() == ast::ExpressionKind::Function &&
        toLowerAscii(expr.name()) == "arrhenius" &&
        expr.args().size() == 2) {
        return true;
    }
    for (const auto& child : expr.args()) {
        if (containsArrheniusCall(child)) return true;
    }
    return false;
}

struct ExtractedArrhenius {
    ast::Expression phiExpr;
    ast::Expression eaExpr;
    std::optional<ast::Expression> prefactorExpr;
};

std::optional<ExtractedArrhenius> extractArrheniusFromExpr(const ast::Expression& expr) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Function:
        if (toLowerAscii(expr.name()) == "arrhenius" && expr.args().size() == 2) {
            return ExtractedArrhenius{expr.args()[0], expr.args()[1], std::nullopt};
        }
        return std::nullopt;
    case Kind::Unary: {
        if (expr.args().size() != 1) return std::nullopt;
        if (expr.name() != "+" && expr.name() != "-") return std::nullopt;
        auto inner = extractArrheniusFromExpr(expr.args().front());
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
                auto inner = extractArrheniusFromExpr(lhs);
                if (!inner.has_value()) return std::nullopt;
                inner->prefactorExpr = inner->prefactorExpr.has_value()
                    ? ast::Expression::binary("*", *inner->prefactorExpr, rhs)
                    : rhs;
                return inner;
            }
            if (rhsHas && !lhsHas) {
                auto inner = extractArrheniusFromExpr(rhs);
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
                auto inner = extractArrheniusFromExpr(lhs);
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

bool isImplicitSaturatingMacro(
    const ast::Expression& expr, const std::vector<std::size_t>& reactants) {
    if (expr.kind() != ast::ExpressionKind::Function || expr.args().empty()) {
        return false;
    }
    const std::string lower = toLowerAscii(expr.name());
    const std::size_t nargs = expr.args().size();
    if (lower == "sat") {
        return nargs == 1 ||
               (!reactants.empty() && nargs >= 2 && nargs <= reactants.size() + 1);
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

// Checks if 'target' exists in 'text' bounded by non-word characters
// Word characters are defined as alphanumeric or underscore.
bool hasWordBoundaryMatch(std::string_view text, std::string_view target) {
    if (target.empty() || text.length() < target.length()) {
        return false;
    }

    std::size_t pos = 0;
    const std::size_t targetLength = target.length();
    const std::size_t textLength = text.length();
    while ((pos = text.find(target, pos)) != std::string_view::npos) {
        const bool leftBoundary =
            (pos == 0) || (!std::isalnum(static_cast<unsigned char>(text[pos - 1])) && text[pos - 1] != '_');
        if (leftBoundary) {
            const bool rightBoundary =
                (pos + targetLength == textLength) ||
                (!std::isalnum(static_cast<unsigned char>(text[pos + targetLength])) && text[pos + targetLength] != '_');
            if (rightBoundary) return true;
        }
        pos += 1;
    }
    return false;
}

bool hasWordBoundaryMatchCaseInsensitive(std::string_view text, std::string_view target) {
    if (target.empty() || text.length() < target.length()) {
        return false;
    }

    for (std::size_t i = 0; i <= text.length() - target.length(); ++i) {
        bool match = true;
        for (std::size_t j = 0; j < target.length(); ++j) {
            if (std::tolower(static_cast<unsigned char>(text[i + j])) !=
                std::tolower(static_cast<unsigned char>(target[j]))) {
                match = false;
                break;
            }
        }
        if (!match) {
            continue;
        }

        const bool leftBoundary =
            i == 0 || (!std::isalnum(static_cast<unsigned char>(text[i - 1])) && text[i - 1] != '_');
        const bool rightBoundary =
            i + target.length() == text.length() ||
            (!std::isalnum(static_cast<unsigned char>(text[i + target.length()])) &&
             text[i + target.length()] != '_');
        if (leftBoundary && rightBoundary) {
            return true;
        }
    }
    return false;
}

bool isExactPatternAutomorphism(const BNGcore::PatternGraph& pattern,
                                const BNGcore::Map& map) {
    std::unordered_set<const BNGcore::Node*> mappedNodes;
    for (auto node = pattern.begin(); node != pattern.end(); ++node) {
        const auto* mapped = map.mapf(*node);
        if (mapped == nullptr ||
            !((*node)->get_type() == mapped->get_type()) ||
            (*node)->get_state().get_BNG2_string() !=
                mapped->get_state().get_BNG2_string() ||
            (*node)->get_compartment() != mapped->get_compartment() ||
            (*node)->in_degree() != mapped->in_degree() ||
            (*node)->out_degree() != mapped->out_degree() ||
            !mappedNodes.insert(mapped).second) {
            return false;
        }
        std::unordered_map<const BNGcore::Node*, std::size_t> expectedEdges;
        for (auto edge = (*node)->edges_out_begin();
             edge != (*node)->edges_out_end(); ++edge) {
            const auto* mappedTarget = map.mapf(*edge);
            if (mappedTarget == nullptr) return false;
            ++expectedEdges[mappedTarget];
        }
        std::unordered_map<const BNGcore::Node*, std::size_t> actualEdges;
        for (auto edge = mapped->edges_out_begin();
             edge != mapped->edges_out_end(); ++edge) {
            ++actualEdges[*edge];
        }
        if (expectedEdges != actualEdges) return false;
    }
    return mappedNodes.size() == pattern.size();
}

std::size_t countExactPatternAutomorphisms(const BNGcore::PatternGraph& pattern) {
    if (pattern.empty()) return 0;
    BNGcore::UllmannSGIso matcher(pattern, pattern);
    BNGcore::List<BNGcore::Map> maps;
    matcher.find_maps(maps);
    std::size_t count = 0;
    for (auto it = maps.begin(); it != maps.end(); ++it) {
        if (isExactPatternAutomorphism(pattern, *it)) ++count;
    }
    return count;
}

std::size_t countEnergyPatternMatchesForOde(const ast::EnergyPattern& energyPattern,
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
    const std::size_t aut = std::max<std::size_t>(1, countExactPatternAutomorphisms(pattern.getGraph()));
    return count / aut;
}

// Centered Welford online moments with Chan pairwise merge for parallel batch
// aggregation without catastrophic cancellation on large-mean populations.
struct RunningMoments {
    std::size_t count = 0;
    double sum = 0.0;
    double mean = 0.0;
    double centeredSumSquares = 0.0;

    void add(double value) {
        ++count;
        sum += value;
        const double delta = value - mean;
        mean += delta / static_cast<double>(count);
        centeredSumSquares += delta * (value - mean);
    }

    void merge(const RunningMoments& other) {
        if (other.count == 0) return;
        if (count == 0) {
            *this = other;
            return;
        }
        const std::size_t combinedCount = count + other.count;
        const double delta = other.mean - mean;
        const double otherWeight =
            static_cast<double>(other.count) / static_cast<double>(combinedCount);
        centeredSumSquares += other.centeredSumSquares +
            delta * delta * static_cast<double>(count) * otherWeight;
        sum += other.sum;
        mean += delta * otherWeight;
        count = combinedCount;
    }

    double average() const {
        return count > 0 ? (sum / static_cast<double>(count)) : 0.0;
    }

    double standardDeviation() const {
        return count > 0
            ? std::sqrt(std::max(0.0, centeredSumSquares / static_cast<double>(count)))
            : 0.0;
    }
};

} // anonymous namespace


OdeIntegrator::OdeIntegrator(const ast::Model& model, const GeneratedNetwork& network)
    : model_(model), network_(network), functionEvaluator_(model) {
    if (bng::compile::unitMode(model_) != bng::compile::UnitMode::Off) {
        const double scale = bng::compile::timeUnitToSeconds(model_);
        if (std::isfinite(scale) && scale > 0.0) {
            modelTimeScale_ = scale;
        }
    }
    // Check whether 't' is an explicitly declared user symbol (parameter,
    // observable, or function) so simulation time never shadows user 't'.
    tIsUserSymbol_ = model_.getParameters().contains("t");
    if (!tIsUserSymbol_) {
        for (const auto& obs : model_.getObservables()) {
            if (obs.getName() == "t") {
                tIsUserSymbol_ = true;
                break;
            }
        }
    }
    if (!tIsUserSymbol_) {
        for (const auto& fn : model_.getFunctions()) {
            if (fn.getName() == "t") {
                tIsUserSymbol_ = true;
                break;
            }
        }
    }
    for (const auto& reaction : network_.reactions.all()) {
        if (reaction.getDelayExpression()) {
            const double delay = delayedTime(*reaction.getDelayExpression(), model_);
            if (delay > 0.0) historyDelays_.push_back(delay);
        }
    }
    for (const auto& reaction : network_.reactions.all()) {
        if (reaction.getRateExpression()) {
            const auto expanded = functionEvaluator_.expandFunctions(
                *reaction.getRateExpression());
            scanExpressionDelaysAndTfun(expanded, true);
        } else {
            try {
                const auto parsed = parser::parseExpression(reaction.getRateLaw());
                const auto expanded = functionEvaluator_.expandFunctions(parsed);
                scanExpressionDelaysAndTfun(expanded, true);
            } catch (...) {
                if (containsDelayCall(reaction.getRateLaw())) throw;
            }
        }
    }
    for (const auto& function : model_.getFunctions()) {
        if (function.getArgs().empty()) {
            const auto expanded = functionEvaluator_.expandFunctions(
                function.getExpression());
            scanExpressionDelaysAndTfun(expanded, true);
        }
    }
    for (const auto& parameter : model_.getParameters().all()) {
        scanExpressionDelaysAndTfun(parameter.getExpression(), true);
    }
    for (const auto& comp : model_.getCompartments()) {
        if (comp.getVolumeExpression().has_value()) {
            const auto expanded = functionEvaluator_.expandFunctions(*comp.getVolumeExpression());
            scanExpressionDelaysAndTfun(expanded, true);
        }
    }
    ast::validateNativeEventSubset(model_);
    if (model_.getEventFormatVersion()) {
        const compile::CompiledModel compiled(model_);
        if (!compiled.valid()) throw std::runtime_error("bng3_events require a valid compiled semantic model");
        // Populate event-assigned and transitively event-dependent parameter
        // names before lowering event priorities so priorities referencing
        // event-mutated parameters are classified as dynamic instead of frozen.
        for (const auto& event : compiled.events()) {
            for (const auto& assignment : event.assignments) {
                if (model_.getParameters().contains(assignment.target)) {
                    eventAssignedParameterNames_.insert(assignment.target);
                    eventDependentParameterNames_.insert(assignment.target);
                }
            }
        }
        bool addedParameterDependency = true;
        while (addedParameterDependency) {
            addedParameterDependency = false;
            for (const auto& parameter : model_.getParameters().all()) {
                if (eventDependentParameterNames_.find(parameter.getName()) !=
                    eventDependentParameterNames_.end()) {
                    continue;
                }
                ast::Expression expression = parameter.getExpression();
                try {
                    expression = functionEvaluator_.expandFunctions(expression);
                } catch (...) {
                    // The compiled semantic model reports invalid recursive
                    // functions; keep this dependency pass conservative.
                }
                const auto dependencies = expression.getDependencies();
                if (std::any_of(
                        dependencies.begin(), dependencies.end(),
                        [&](const std::string& dependency) {
                            return eventDependentParameterNames_.find(dependency) !=
                                   eventDependentParameterNames_.end();
                        })) {
                    eventDependentParameterNames_.insert(parameter.getName());
                    addedParameterDependency = true;
                }
            }
        }
        std::unordered_set<std::string> observableNames;
        observableNames.reserve(model_.getObservables().size());
        for (const auto& obs : model_.getObservables()) {
            observableNames.insert(obs.getName());
        }
        for (const auto& event : compiled.events()) {
            NativeEvent native;
            native.id = event.id;
            native.trigger = compile::lowerResolvedExpressionToAst(event.trigger, compiled);
            const auto expandedTrigger = functionEvaluator_.expandFunctions(native.trigger);
            scanExpressionDelaysAndTfun(expandedTrigger);
            if (expressionDependsOnClock(expandedTrigger)) {
                hasTimeDependentEventTrigger_ = true;
            }
            native.initialValue = event.initialValue;
            native.persistent = event.persistent;
            native.useValuesFromTriggerTime = event.useValuesFromTriggerTime;
            if (event.delay) {
                native.delay = compile::lowerResolvedExpressionToAst(
                    *event.delay, compiled);
                scanExpressionDelaysAndTfun(
                    functionEvaluator_.expandFunctions(*native.delay));
            }
            if (event.priority) {
                auto priority = compile::lowerResolvedExpressionToAst(
                    *event.priority, compiled);
                const auto expandedPriority = functionEvaluator_.expandFunctions(priority);
                scanExpressionDelaysAndTfun(expandedPriority);
                bool dynamic = false;
                std::function<void(const ast::Expression&)> inspectPriority =
                    [&](const ast::Expression& expression) {
                        if (expression.kind() == ast::ExpressionKind::ObservableRef ||
                            expression.kind() == ast::ExpressionKind::TableFunction) {
                            dynamic = true;
                        }
                        if (expression.kind() == ast::ExpressionKind::Function &&
                            (isClockSymbol(expression.name()) ||
                             expression.name() == "delay" ||
                             expression.name() == "tfun" ||
                             expression.name() == "TFUN")) {
                            dynamic = true;
                        }
                        if (expression.kind() == ast::ExpressionKind::Identifier) {
                            const auto& name = expression.name();
                            if (isClockSymbol(name) ||
                                observableNames.count(name) > 0 ||
                                eventDependentParameterNames_.count(name) > 0 ||
                                (model_.getParameters().contains(name) &&
                                 model_.getParameters().isTimeDependent(name))) {
                                dynamic = true;
                            }
                        }
                        for (const auto& child : expression.args()) {
                            inspectPriority(child);
                        }
                    };
                inspectPriority(expandedPriority);
                if (dynamic) {
                    native.dynamicPriority = std::move(priority);
                } else {
                    const double value = expandedPriority.evaluate([&](const std::string& name) {
                        return model_.getParameters().evaluate(name, 0.0);
                    }, 0.0);
                    if (!std::isfinite(value)) {
                        throw std::runtime_error(
                            "bng3_events priority must be a finite constant");
                    }
                    native.priority = value;
                }
            }
            for (const auto& assignment : event.assignments) {
                auto value = compile::lowerResolvedExpressionToAst(
                    assignment.value, compiled);
                scanExpressionDelaysAndTfun(functionEvaluator_.expandFunctions(value));
                native.assignments.push_back(
                    {assignment.target, std::move(value)});
            }
            nativeEvents_.push_back(std::move(native));
        }
        // The instant at which each event's trigger last rose.  An event
        // that rose at the instant it executes has a trigger that holds
        // conceptually, even where the numerical comparison is an equality.
        triggerRoseAt_.assign(nativeEvents_.size(),
                              -std::numeric_limits<double>::infinity());
        // The events that share one trigger are triggered at the same
        // instant, so they share one root function.  Grouping them keeps the
        // solver's root count small and lets the runtime execute a whole
        // group at once, which is what the specification calls a simultaneous
        // execution.
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            const auto key = nativeEvents_[index].trigger.toString();
            auto group = std::find_if(nativeEventGroups_.begin(), nativeEventGroups_.end(),
                [&](const NativeEventGroup& candidate) {
                    return candidate.trigger.toString() == key;
                });
            if (group == nativeEventGroups_.end()) {
                nativeEventGroups_.push_back({nativeEvents_[index].trigger, {index}});
            } else {
                group->events.push_back(index);
            }
        }
        for (std::size_t group = 0; group < nativeEventGroups_.size(); ++group) {
            for (const auto* conjunct : triggerConjuncts(nativeEventGroups_[group].trigger)) {
                nativeEventRoots_.emplace_back(group, conjunct);
            }
        }
    }
    compile();
    markContinuousSpecies();
    pruneDiscreteEventRoots();
    validateEventTargets();
    validateEventRootSurface();
}

void OdeIntegrator::scanExpressionDelaysAndTfun(const ast::Expression& root,
                                                bool scanClockComparisons) {
    std::function<void(const ast::Expression&)> visit;
    visit = [&](const ast::Expression& expression) {
        // An adaptive solver can step across a pulse without observing either
        // edge. Keep comparison surfaces in the expression tree instead of
        // freezing numeric thresholds when SBML happens to be imported.
        if (scanClockComparisons && expression.kind() == ast::ExpressionKind::Binary &&
            expression.args().size() == 2) {
            const auto& op = expression.name();
            if (op == "<" || op == "<=" || op == ">" || op == ">=" ||
                op == "==" || op == "!=" || op == "~=") {
                const auto exprDependsOnRuntime = [&](const ast::Expression& e) -> bool {
                    if (expressionDependsOnClock(e)) return true;
                    std::function<bool(const ast::Expression&)> hasStateDep;
                    hasStateDep = [&](const ast::Expression& node) -> bool {
                        if (node.kind() == ast::ExpressionKind::Identifier) {
                            const auto& nm = node.name();
                            for (const auto& obs : model_.getObservables()) {
                                if (obs.getName() == nm) return true;
                            }
                            for (const auto& fn : model_.getFunctions()) {
                                if (fn.getName() == nm) return true;
                            }
                            if (nm.rfind("__substrate_", 0) == 0) return true;
                        } else if (node.kind() == ast::ExpressionKind::Function) {
                            const auto& nm = node.name();
                            for (const auto& fn : model_.getFunctions()) {
                                if (fn.getName() == nm) return true;
                            }
                        }
                        for (const auto& ch : node.args()) {
                            if (hasStateDep(ch)) return true;
                        }
                        return false;
                    };
                    return hasStateDep(e);
                };
                const auto pushSurface = [&](const ast::Expression& lhs, const ast::Expression& rhs) {
                    const auto diff = ast::Expression::binary("-", lhs, rhs);
                    if (exprDependsOnRuntime(diff)) {
                        addClockComparisonSurface(diff);
                    }
                };
                const auto& lhs = expression.args()[0];
                const auto& rhs = expression.args()[1];
                const std::string lhsLower = lhs.kind() == ast::ExpressionKind::Function
                    ? toLowerAscii(lhs.name()) : "";
                const std::string rhsLower = rhs.kind() == ast::ExpressionKind::Function
                    ? toLowerAscii(rhs.name()) : "";
                if ((lhsLower == "min" || lhsLower == "max") && !lhs.args().empty()) {
                    for (const auto& arg : lhs.args()) pushSurface(arg, rhs);
                } else if ((rhsLower == "min" || rhsLower == "max") && !rhs.args().empty()) {
                    for (const auto& arg : rhs.args()) pushSurface(lhs, arg);
                } else {
                    pushSurface(lhs, rhs);
                }
            }
        }
        if (expression.kind() == ast::ExpressionKind::TableFunction) {
            if (!expression.tableFilePath().empty() &&
                !tfunRegistry_.has(expression.tableFileKey())) {
#ifdef BNG3_HOSTED_PROFILE
                throw std::runtime_error(
                    "HOST_FS_UNSUPPORTED: file-backed tfun() is disabled in hosted profile");
#else
                std::error_code ec;
                if (std::filesystem::exists(expression.tableFilePath(), ec)) {
                    loadTfun(expression.tableFileKey(),
                             expression.tableFilePath(),
                             expression.tableMethod());
                }
#endif
            }
            bool indexedByTime = expression.args().empty();
            if (!indexedByTime) {
                const auto& counter = expression.args().front();
                if ((counter.kind() == ast::ExpressionKind::Identifier ||
                     (counter.kind() == ast::ExpressionKind::Function &&
                      counter.args().empty())) &&
                    isClockSymbol(counter.name())) {
                    indexedByTime = true;
                }
            }
            if (indexedByTime) {
                if (!expression.tableXValues().empty()) {
                    const auto& xs = expression.tableXValues();
                    tfunInlineStepKnots_.insert(
                        tfunInlineStepKnots_.end(), xs.begin(), xs.end());
                } else if (!expression.tableFilePath().empty()) {
                    timeIndexedTfunKeys_.insert(expression.tableFileKey());
                    timeIndexedTfunKeys_.insert(expression.tableFilePath());
                }
            } else if (!expression.args().empty()) {
                const auto& counter = expression.args().front();
                if (expressionDependsOnClock(counter)) {
                    if (!expression.tableXValues().empty()) {
                        for (double k : expression.tableXValues()) {
                            if (std::isfinite(k)) {
                                addClockComparisonSurface(ast::Expression::binary(
                                    "-", counter, ast::Expression::number(k)));
                            }
                        }
                    } else if (!expression.tableFilePath().empty()) {
                        const auto found = tfunFileStepKnotsByName_.find(expression.tableFileKey());
                        if (found != tfunFileStepKnotsByName_.end()) {
                            for (double k : found->second) {
                                if (std::isfinite(k)) {
                                    addClockComparisonSurface(ast::Expression::binary(
                                        "-", counter, ast::Expression::number(k)));
                                }
                            }
                        } else {
                            clockExprFileTfunSpecs_.push_back(
                                {counter, {}, expression.tableFileKey(),
                                 expression.tableFilePath()});
                        }
                    }
                } else {
                    if (!expression.tableXValues().empty()) {
                        stateTfunStepSpecs_.push_back(
                            {counter, expression.tableXValues(), {}, {}});
                    } else if (!expression.tableFilePath().empty()) {
                        stateTfunStepSpecs_.push_back(
                            {counter, {}, expression.tableFileKey(),
                             expression.tableFilePath()});
                    }
                }
            }
        } else if (expression.kind() == ast::ExpressionKind::Function &&
                   (expression.name() == "tfun" || expression.name() == "TFUN")) {
            if (expression.args().size() == 1 &&
                expression.args()[0].kind() == ast::ExpressionKind::Identifier) {
                timeIndexedTfunKeys_.insert(expression.args()[0].name());
            } else if (expression.args().size() >= 2 &&
                       expression.args()[1].kind() == ast::ExpressionKind::Identifier) {
                const auto& counter = expression.args()[0];
                if ((counter.kind() == ast::ExpressionKind::Identifier ||
                     (counter.kind() == ast::ExpressionKind::Function &&
                      counter.args().empty())) &&
                    isClockSymbol(counter.name())) {
                    timeIndexedTfunKeys_.insert(expression.args()[1].name());
                }
            }
        }
        if (expression.kind() == ast::ExpressionKind::Function &&
            expression.name() == "delay") {
            if (expression.args().size() != 2) {
                throw std::runtime_error("delay(expr, tau) expects two arguments");
            }
            const auto duration = functionEvaluator_.expandFunctions(
                expression.args()[1]);
            std::function<bool(const ast::Expression&)> isStaticDuration;
            isStaticDuration = [&](const ast::Expression& term) {
                if (term.kind() == ast::ExpressionKind::Identifier) {
                    if (isClockSymbol(term.name())) return false;
                    if (!model_.getParameters().contains(term.name())) {
                        return false;
                    }
                    try {
                        return !model_.getParameters().isTimeDependent(term.name());
                    } catch (...) {
                        return false;
                    }
                }
                if (term.kind() == ast::ExpressionKind::ObservableRef ||
                    term.kind() == ast::ExpressionKind::TableFunction) {
                    return false;
                }
                if (term.kind() == ast::ExpressionKind::Function &&
                    (isClockSymbol(term.name()) ||
                     term.name() == "tfun")) {
                    return false;
                }
                for (const auto& child : term.args()) {
                    if (!isStaticDuration(child)) return false;
                }
                return true;
            };
            if (!isStaticDuration(duration)) {
                hasDynamicExpressionDelay_ = true;
                hasPositiveExpressionDelay_ = true;
                for (const auto& child : expression.args()) visit(child);
                return;
            }
            const double delay = delayedTime(duration, model_);
            if (!std::isfinite(delay) || delay < 0.0) {
                throw std::runtime_error(
                    "delay duration must be finite and nonnegative");
            }
            if (delay > 0.0) {
                historyDelays_.push_back(delay);
                hasPositiveExpressionDelay_ = true;
            }
        }
        for (const auto& child : expression.args()) visit(child);
    };
    visit(root);
}

bool OdeIntegrator::expressionDependsOnClock(const ast::Expression& expression) const {
    std::function<bool(const ast::Expression&)> walk = [&](const ast::Expression& node) -> bool {
        switch (node.kind()) {
        case ast::ExpressionKind::Identifier: {
            const auto& name = node.name();
            if (model_.getParameters().contains(name)) {
                return model_.getParameters().isTimeDependent(name);
            }
            return isClockSymbol(name);
        }
        case ast::ExpressionKind::Function: {
            const auto& name = node.name();
            if (isClockSymbol(name) || name == "delay") {
                return true;
            }
            if ((name == "tfun" || name == "TFUN") && node.args().size() == 1) {
                return true;
            }
            for (const auto& child : node.args()) {
                if (walk(child)) return true;
            }
            return false;
        }
        case ast::ExpressionKind::TableFunction:
            if (node.args().empty()) return true;
            return walk(node.args().front());
        case ast::ExpressionKind::Unary:
        case ast::ExpressionKind::Binary:
        case ast::ExpressionKind::ObservableRef:
            for (const auto& child : node.args()) {
                if (walk(child)) return true;
            }
            return false;
        case ast::ExpressionKind::Number:
            return false;
        }
        return false;
    };
    return walk(expression);
}

void OdeIntegrator::buildStateTfunKnotRoots() {
    stateTfunKnotRoots_.clear();
    stateTfunSortedKnots_.clear();
    if (stateTfunStepSpecs_.empty()) return;

    std::unordered_map<std::string, std::size_t> counterToGroup;
    for (const auto& spec : stateTfunStepSpecs_) {
        std::vector<double> knots;
        if (!spec.inlineKnots.empty()) {
            knots = spec.inlineKnots;
        } else {
            auto it = tfunFileStepKnotsByName_.find(spec.tableKey);
            if (it == tfunFileStepKnotsByName_.end()) {
                it = tfunFileStepKnotsByName_.find(spec.tablePath);
            }
            if (it != tfunFileStepKnotsByName_.end()) {
                knots = it->second;
            }
        }
        if (knots.empty()) continue;
        const std::string key = spec.counter.toString();
        auto [it, inserted] = counterToGroup.emplace(key, stateTfunSortedKnots_.size());
        if (inserted) {
            stateTfunSortedKnots_.push_back({spec.counter, {}});
        }
        auto& dst = stateTfunSortedKnots_[it->second].knots;
        for (double x : knots) {
            if (std::isfinite(x)) dst.push_back(x);
        }
    }

    for (auto& group : stateTfunSortedKnots_) {
        std::sort(group.knots.begin(), group.knots.end());
        std::vector<double> uniqueKnots;
        uniqueKnots.reserve(group.knots.size());
        for (double x : group.knots) {
            if (uniqueKnots.empty() ||
                std::abs(x - uniqueKnots.back()) >
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(x))) {
                uniqueKnots.push_back(x);
            }
        }
        group.knots = std::move(uniqueKnots);
        for (double x : group.knots) {
            stateTfunKnotRoots_.push_back({group.counter, x});
        }
    }
}

double OdeIntegrator::capTargetForStateTfun(
    double t, double target,
    const std::vector<double>& state,
    const std::vector<double>& derivatives,
    bool justHitRoot,
    bool& atKnot) const {
    atKnot = false;
    if (stateTfunSortedKnots_.empty() || target <= t) return target;
    double capped = target;
    for (const auto& group : stateTfunSortedKnots_) {
        if (group.knots.empty()) continue;
        const double c = evaluateExpressionWithHistory(group.counter, t, state.data());
        const double dc = eventSideDerivative(group.counter, t, state.data(), derivatives);
        if (!std::isfinite(c) || !std::isfinite(dc) || std::abs(dc) <= 1e-15) {
            continue;
        }
        const double knotTol = 1e-9 * std::max(1.0, std::abs(c));
        bool currentlyAtKnot = false;
        for (double k : group.knots) {
            if (std::abs(c - k) <= knotTol) {
                currentlyAtKnot = true;
                atKnot = true;
                break;
            }
        }
        if (dc > 0.0) {
            auto it = std::upper_bound(
                group.knots.begin(), group.knots.end(), c + knotTol);
            if (it != group.knots.end()) {
                const double dtNear = (*it - c) / dc;
                if (currentlyAtKnot || justHitRoot) {
                    if (dtNear > 0.0) {
                        capped = std::min(capped, t + 0.5 * dtNear);
                    }
                } else {
                    auto nextIt = std::next(it);
                    if (nextIt != group.knots.end()) {
                        const double dtNext = (*nextIt - *it) / dc;
                        if (dtNear + 0.5 * dtNext > 0.0) {
                            capped = std::min(capped, t + dtNear + 0.5 * dtNext);
                        }
                    }
                }
            }
        } else {
            auto it = std::lower_bound(
                group.knots.begin(), group.knots.end(), c - knotTol);
            if (it != group.knots.begin()) {
                --it;
                const double dtNear = (c - *it) / (-dc);
                if (currentlyAtKnot || justHitRoot) {
                    if (dtNear > 0.0) {
                        capped = std::min(capped, t + 0.5 * dtNear);
                    }
                } else if (it != group.knots.begin()) {
                    auto prevIt = std::prev(it);
                    const double dtNext = (*it - *prevIt) / (-dc);
                    if (dtNear + 0.5 * dtNext > 0.0) {
                        capped = std::min(capped, t + dtNear + 0.5 * dtNext);
                    }
                }
            }
        }
    }
    return capped;
}

double OdeIntegrator::capTargetForStateTfunExplicit(
    double t, double target,
    const std::vector<double>& state,
    const std::vector<double>& derivatives,
    bool& hitStateTfunKnot) const {
    hitStateTfunKnot = false;
    if (stateTfunSortedKnots_.empty() || target <= t) return target;
    double capped = target;
    const double minDtTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(t), std::abs(target));
    for (const auto& group : stateTfunSortedKnots_) {
        if (group.knots.empty()) continue;
        const double c = evaluateExpressionWithHistory(group.counter, t, state.data());
        const double dc = eventSideDerivative(group.counter, t, state.data(), derivatives);
        if (!std::isfinite(c) || !std::isfinite(dc) || std::abs(dc) <= 1e-15) {
            continue;
        }
        const double knotTol = 1e-9 * std::max(1.0, std::abs(c));
        if (dc > 0.0) {
            auto it = std::upper_bound(
                group.knots.begin(), group.knots.end(), c + knotTol);
            if (it != group.knots.end()) {
                const double dtHit = (*it - c) / dc;
                if (dtHit > minDtTol && t + dtHit <= capped + minDtTol) {
                    if (t + dtHit < capped) capped = t + dtHit;
                    hitStateTfunKnot = true;
                }
            }
        } else {
            auto it = std::lower_bound(
                group.knots.begin(), group.knots.end(), c - knotTol);
            if (it != group.knots.begin()) {
                --it;
                const double dtHit = (c - *it) / (-dc);
                if (dtHit > minDtTol && t + dtHit <= capped + minDtTol) {
                    if (t + dtHit < capped) capped = t + dtHit;
                    hitStateTfunKnot = true;
                }
            }
        }
    }
    return capped;
}

void OdeIntegrator::setAlgebraicRules(
    const std::vector<std::pair<std::string, std::string>>& rules) {
    algebraicSpeciesIndices_.clear();
    algebraicResiduals_.clear();
    algebraicRulesDependOnTime_ = false;
    ++algebraicRuleGeneration_;
    std::unordered_set<std::size_t> assigned;
    for (const auto& [observableName, residualText] : rules) {
        const auto observable = observableIndex_.find(observableName);
        if (observable == observableIndex_.end()) {
            throw std::runtime_error(
                "DAE algebraic target is not a compiled observable: " + observableName);
        }
        const auto& entries = compiledGroups_.at(observable->second).entries;
        if (entries.size() != 1 || std::abs(entries.front().second - 1.0) > 1e-12 ||
            fixedSpecies_.at(entries.front().first)) {
            throw std::runtime_error(
                "DAE algebraic target must identify one nonconstant species: " +
                observableName);
        }
        if (!assigned.insert(entries.front().first).second) {
            throw std::runtime_error(
                "DAE algebraic rules assign the same species more than once");
        }
        auto parsedResidual = parser::parseExpression(residualText);
        const auto expandedResidual = functionEvaluator_.expandFunctions(parsedResidual);
        scanExpressionDelaysAndTfun(expandedResidual, true);
        if (expressionDependsOnClock(expandedResidual)) {
            algebraicRulesDependOnTime_ = true;
        }
        algebraicSpeciesIndices_.push_back(entries.front().first);
        algebraicResiduals_.push_back(std::move(parsedResidual));
    }
    if (algebraicSpeciesIndices_.size() > nSpecies_) {
        throw std::runtime_error("DAE has more algebraic rules than state variables");
    }
    nativeEventRoots_.clear();
    for (std::size_t group = 0; group < nativeEventGroups_.size(); ++group) {
        for (const auto* conjunct : triggerConjuncts(nativeEventGroups_[group].trigger)) {
            nativeEventRoots_.emplace_back(group, conjunct);
        }
    }
    markContinuousSpecies();
    pruneDiscreteEventRoots();
    validateEventRootSurface();
}

int OdeIntegrator::idaResidual(double time, const double* scaledState,
                               const double* scaledDerivative,
                               double* residual) const {
    try {
        std::vector<double> physicalState(nSpecies_);
        std::vector<double> scaledRhs(nSpecies_);
        cvodeDerivs(time, scaledState, scaledRhs.data());
        std::vector<bool> algebraic(nSpecies_, false);
        for (std::size_t i = 0; i < algebraicSpeciesIndices_.size(); ++i) {
            algebraic[algebraicSpeciesIndices_[i]] = true;
        }
        const bool hasScale = (cvodeStateScale_.size() == nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            physicalState[i] = hasScale ? (scaledState[i] * cvodeStateScale_[i]) : scaledState[i];
            residual[i] = algebraic[i]
                ? scaledDerivative[i]
                : scaledDerivative[i] - scaledRhs[i];
        }
        for (std::size_t i = 0; i < algebraicSpeciesIndices_.size(); ++i) {
            residual[algebraicSpeciesIndices_[i]] = evaluateExpressionWithHistory(
                algebraicResiduals_[i], time, physicalState.data());
        }
        return 0;
    } catch (...) {
        captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

void OdeIntegrator::correctAlgebraicState(std::vector<double>& state,
                                          double time,
                                          double tolerance) const {
    const std::size_t count = algebraicSpeciesIndices_.size();
    if (count == 0) return;
    std::vector<double> residual(count);
    std::vector<double> jacobian(count * count);
    std::vector<double> perturbed = state;
    const auto evaluate = [&](const std::vector<double>& values,
                              std::vector<double>& result) {
        for (std::size_t row = 0; row < count; ++row) {
            result[row] = evaluateExpressionWithHistory(
                algebraicResiduals_[row], time, values.data());
            if (!std::isfinite(result[row])) {
                throw std::runtime_error("algebraic residual is not finite");
            }
        }
    };
    const auto tryEvaluate = [&](const std::vector<double>& values,
                                 std::vector<double>& result) -> bool {
        try {
            for (std::size_t row = 0; row < count; ++row) {
                result[row] = evaluateExpressionWithHistory(
                    algebraicResiduals_[row], time, values.data());
                if (!std::isfinite(result[row])) {
                    return false;
                }
            }
            return true;
        } catch (const std::exception&) {
            return false;
        }
    };
    const auto norm = [](const std::vector<double>& values) {
        double value = 0.0;
        for (const double item : values) value = std::max(value, std::abs(item));
        return value;
    };
    const double epsilon = std::cbrt(std::numeric_limits<double>::epsilon());
    for (int iteration = 0; iteration < 30; ++iteration) {
        evaluate(state, residual);
        const double residualNorm = norm(residual);
        if (residualNorm <= tolerance) return;
        for (std::size_t column = 0; column < count; ++column) {
            const auto species = algebraicSpeciesIndices_[column];
            const double baseValue = state[species];
            const double absValue = std::abs(baseValue);
            double h = (absValue > 0.0)
                ? std::max(epsilon * absValue, std::numeric_limits<double>::min())
                : epsilon;
            std::vector<double> plus(count);
            std::vector<double> minus(count);
            const auto fillColumn = [&](double stepSize) -> bool {
                perturbed[species] = baseValue + stepSize;
                const bool plusOk = tryEvaluate(perturbed, plus);
                perturbed[species] = baseValue - stepSize;
                const bool minusOk = tryEvaluate(perturbed, minus);
                perturbed[species] = baseValue;
                if (plusOk && minusOk) {
                    for (std::size_t row = 0; row < count; ++row) {
                        jacobian[row * count + column] =
                            (plus[row] - minus[row]) / (2.0 * stepSize);
                    }
                    return true;
                }
                if (plusOk) {
                    for (std::size_t row = 0; row < count; ++row) {
                        jacobian[row * count + column] =
                            (plus[row] - residual[row]) / stepSize;
                    }
                    return true;
                }
                if (minusOk) {
                    for (std::size_t row = 0; row < count; ++row) {
                        jacobian[row * count + column] =
                            (residual[row] - minus[row]) / stepSize;
                    }
                    return true;
                }
                return false;
            };
            bool columnOk = fillColumn(h);
            // If a small relative perturbation underflows against a larger
            // residual, retry with an absolute step when finite.
            if (columnOk && h < epsilon) {
                double colMax = 0.0;
                for (std::size_t row = 0; row < count; ++row) {
                    colMax = std::max(colMax, std::abs(jacobian[row * count + column]));
                }
                if (colMax == 0.0) {
                    std::vector<double> savedCol(count);
                    for (std::size_t row = 0; row < count; ++row) {
                        savedCol[row] = jacobian[row * count + column];
                    }
                    if (!fillColumn(epsilon)) {
                        for (std::size_t row = 0; row < count; ++row) {
                            jacobian[row * count + column] = savedCol[row];
                        }
                    }
                }
            }
            for (int shrink = 0; !columnOk && shrink < 8; ++shrink) {
                h *= 0.125;
                if (!(h > 0.0)) break;
                columnOk = fillColumn(h);
            }
            if (!columnOk) {
                throw std::runtime_error("algebraic residual is not finite");
            }
        }
        std::vector<double> matrix = jacobian;
        std::vector<double> step(count);
        for (std::size_t i = 0; i < count; ++i) step[i] = -residual[i];
        // Row-equilibrate the Jacobian so small-scaled nonsingular constraints
        // (e.g. 1e-15 * (Z - 2*X) = 0) are not falsely rejected as singular.
        for (std::size_t row = 0; row < count; ++row) {
            double rowScale = 0.0;
            for (std::size_t j = 0; j < count; ++j) {
                rowScale = std::max(rowScale, std::abs(matrix[row * count + j]));
            }
            if (!std::isfinite(rowScale) ||
                rowScale <= std::numeric_limits<double>::min()) {
                throw std::runtime_error(
                    "algebraic constraint Jacobian is singular or inconsistent");
            }
            for (std::size_t j = 0; j < count; ++j) {
                matrix[row * count + j] /= rowScale;
            }
            step[row] /= rowScale;
        }
        for (std::size_t column = 0; column < count; ++column) {
            std::size_t pivot = column;
            for (std::size_t row = column + 1; row < count; ++row) {
                if (std::abs(matrix[row * count + column]) >
                    std::abs(matrix[pivot * count + column])) pivot = row;
            }
            if (std::abs(matrix[pivot * count + column]) <=
                64.0 * std::numeric_limits<double>::epsilon()) {
                throw std::runtime_error(
                    "algebraic constraint Jacobian is singular or inconsistent");
            }
            for (std::size_t j = column; j < count; ++j) {
                std::swap(matrix[column * count + j], matrix[pivot * count + j]);
            }
            std::swap(step[column], step[pivot]);
            const double diagonal = matrix[column * count + column];
            for (std::size_t j = column; j < count; ++j) {
                matrix[column * count + j] /= diagonal;
            }
            step[column] /= diagonal;
            for (std::size_t row = 0; row < count; ++row) {
                if (row == column) continue;
                const double factor = matrix[row * count + column];
                for (std::size_t j = column; j < count; ++j) {
                    matrix[row * count + j] -= factor * matrix[column * count + j];
                }
                step[row] -= factor * step[column];
            }
        }
        double damping = 1.0;
        bool accepted = false;
        for (int attempt = 0; attempt < 20; ++attempt) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto species = algebraicSpeciesIndices_[i];
                perturbed[species] = state[species] + damping * step[i];
            }
            std::vector<double> candidate(count);
            try {
                evaluate(perturbed, candidate);
                if (norm(candidate) < residualNorm) {
                    state.swap(perturbed);
                    accepted = true;
                    break;
                }
            } catch (const std::exception&) {
            }
            perturbed = state;
            damping *= 0.5;
        }
        if (!accepted) {
            throw std::runtime_error(
                "algebraic constraint is singular or inconsistent; no consistent state was found");
        }
    }
    throw std::runtime_error(
        "algebraic constraint solve did not converge to a consistent state");
}

bool OdeIntegrator::resolveTfunEntry(const std::string& tfunName, double value, double& out) const {
    if (tfunRegistry_.has(tfunName)) {
        out = tfunRegistry_.evaluate(tfunName, value);
        return true;
    }
    static constexpr const char* kHexPrefix = "file_hex_";
    constexpr std::size_t kHexPrefixLen = 9;
    if (tfunName.rfind(kHexPrefix, 0) == 0 &&
        (tfunName.size() - kHexPrefixLen) % 2 == 0) {
        std::string decoded;
        decoded.reserve((tfunName.size() - kHexPrefixLen) / 2);
        auto hexVal = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };
        bool ok = true;
        for (std::size_t i = kHexPrefixLen; i < tfunName.size(); i += 2) {
            const int hi = hexVal(tfunName[i]);
            const int lo = hexVal(tfunName[i + 1]);
            if (hi < 0 || lo < 0) {
                ok = false;
                break;
            }
            decoded.push_back(static_cast<char>((hi << 4) | lo));
        }
        if (ok && tfunRegistry_.has(decoded)) {
            out = tfunRegistry_.evaluate(decoded, value);
            return true;
        }
    } else {
        static constexpr char kHexDigits[] = "0123456789abcdef";
        std::string encoded = kHexPrefix;
        encoded.reserve(kHexPrefixLen + tfunName.size() * 2);
        for (unsigned char ch : tfunName) {
            encoded.push_back(kHexDigits[ch >> 4]);
            encoded.push_back(kHexDigits[ch & 0x0f]);
        }
        if (tfunRegistry_.has(encoded)) {
            out = tfunRegistry_.evaluate(encoded, value);
            return true;
        }
        const std::string encodedStep = encoded + "_73746570";
        if (tfunRegistry_.has(encodedStep)) {
            out = tfunRegistry_.evaluate(encodedStep, value);
            return true;
        }
    }
    return false;
}

bool OdeIntegrator::solveClockComparisonCrossings(
    const ast::Expression& surface, double tMin, double tMax,
    std::vector<double>& outKnots) const {
    // Solve pure-clock comparison surfaces a(t) = 0 using current event
    // parameter values. Handles factored products/quotients, polynomials in t
    // (through degree 16 via exact degree <= 2 formulas and Rolle's-theorem
    // recursive root isolation), and invertible elementary compositions
    // (powers, exp/log, sqrt, abs, and periodic trig of affine clock
    // expressions). Surfaces referencing dynamic species or uninvertible
    // nonlinear combinations return false so CVODE/IDA can monitor them via
    // rootfinding instead of silently skipping them.
    using Poly = std::vector<double>;  // c0 + c1*t + c2*t^2 + ...
    constexpr int kMaxPolyDegree = 16;
    const std::unordered_map<std::string, double> emptyEventValues;
    const auto& currentEventValues = activeSimulationSession_
        ? activeSimulationSession_->eventParameterValues
        : emptyEventValues;

    auto currentParamValue = [&](const std::string& name) -> double {
        if (eventDependentParameterNames_.count(name) > 0) {
            return evaluateParameterWithEventState(name, 0.0, currentEventValues);
        }
        return model_.getParameters().evaluate(name);
    };

    std::unordered_set<std::string> visiting;
    std::function<std::optional<double>(const ast::Expression&)> evalConstant;
    evalConstant = [&](const ast::Expression& expr) -> std::optional<double> {
        using Kind = ast::ExpressionKind;
        const auto& op = expr.name();
        if (expr.kind() == Kind::Number) return expr.numberValue();
        if (expr.kind() == Kind::Identifier || expr.kind() == Kind::ObservableRef) {
            if (isClockSymbol(op) || observableIndex_.count(op) ||
                !model_.getParameters().contains(op)) {
                return std::nullopt;
            }
            if (model_.getParameters().isTimeDependent(op)) {
                if (!visiting.insert(op).second) return std::nullopt;
                const auto expanded = functionEvaluator_.expandFunctions(
                    model_.getParameters().get(op).getExpression());
                const auto val = evalConstant(expanded);
                visiting.erase(op);
                return val;
            }
            const double val = currentParamValue(op);
            return std::isfinite(val) ? std::optional<double>(val) : std::nullopt;
        }
        if (expr.kind() == Kind::Unary && expr.args().size() == 1) {
            const auto arg = evalConstant(expr.args().front());
            if (!arg) return std::nullopt;
            if (op == "+") return *arg;
            if (op == "-") return -*arg;
            return std::nullopt;
        }
        if (expr.kind() == Kind::Binary && expr.args().size() == 2) {
            const auto lhs = evalConstant(expr.args()[0]);
            const auto rhs = evalConstant(expr.args()[1]);
            if (!lhs || !rhs) return std::nullopt;
            double v = std::numeric_limits<double>::quiet_NaN();
            if (op == "+") v = *lhs + *rhs;
            else if (op == "-") v = *lhs - *rhs;
            else if (op == "*") v = *lhs * *rhs;
            else if (op == "/" && *rhs != 0.0) v = *lhs / *rhs;
            else if (op == "^" || op == "**") v = std::pow(*lhs, *rhs);
            return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
        }
        if (expr.kind() == Kind::Function) {
            if (expr.args().empty() && isClockSymbol(op)) return std::nullopt;
            if (op == "delay" || op == "rateOf" || op == "tfun" || op == "TFUN") {
                return std::nullopt;
            }
            std::vector<double> evaluatedArgs;
            evaluatedArgs.reserve(expr.args().size());
            for (const auto& a : expr.args()) {
                const auto v = evalConstant(a);
                if (!v) return std::nullopt;
                evaluatedArgs.push_back(*v);
            }
            if (evaluatedArgs.size() == 1) {
                const double x = evaluatedArgs[0];
                double v = std::numeric_limits<double>::quiet_NaN();
                if (op == "abs") v = std::abs(x);
                else if (op == "sqrt" && x >= 0.0) v = std::sqrt(x);
                else if (op == "exp") v = std::exp(x);
                else if ((op == "ln" || op == "log") && x > 0.0) v = std::log(x);
                else if (op == "log10" && x > 0.0) v = std::log10(x);
                else if (op == "log2" && x > 0.0) v = std::log2(x);
                else if (op == "sin") v = std::sin(x);
                else if (op == "cos") v = std::cos(x);
                else if (op == "tan") v = std::tan(x);
                else if (op == "floor") v = std::floor(x);
                else if (op == "ceil" || op == "ceiling") v = std::ceil(x);
                return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
            }
            if (evaluatedArgs.size() == 2) {
                double v = std::numeric_limits<double>::quiet_NaN();
                if (op == "pow") v = std::pow(evaluatedArgs[0], evaluatedArgs[1]);
                else if (op == "min") v = std::min(evaluatedArgs[0], evaluatedArgs[1]);
                else if (op == "max") v = std::max(evaluatedArgs[0], evaluatedArgs[1]);
                return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
            }
        }
        return std::nullopt;
    };

    auto trimPoly = [](Poly& p) {
        while (p.size() > 1 && p.back() == 0.0) p.pop_back();
        if (p.empty()) p.push_back(0.0);
    };
    auto polyDeg = [](const Poly& p) -> int {
        for (int i = static_cast<int>(p.size()) - 1; i > 0; --i) {
            if (p[static_cast<std::size_t>(i)] != 0.0) return i;
        }
        return 0;
    };
    auto twoSum = [](double a, double b) -> std::pair<double, double> {
        const double s = a + b;
        const double bb = s - a;
        const double e = (a - (s - bb)) + (b - bb);
        return {s, e};
    };
    auto evalPolyAt = [&](const Poly& p, double x) -> double {
        // Compensated Horner (double-double accuracy via std::fma + TwoSum)
        // prevents cancellation chatter when isolating closely spaced roots
        // of expanded higher-degree polynomials across platforms.
        double s = p.back();
        double c = 0.0;
        for (std::size_t i = p.size() - 1; i-- > 0;) {
            const double prod = s * x;
            const double pi = std::fma(s, x, -prod);
            const auto [sum, sigma] = twoSum(prod, p[i]);
            s = sum;
            c = c * x + (pi + sigma);
        }
        return s + c;
    };
    auto evalPolyAbsBound = [](const Poly& p, double x) -> double {
        const double ax = std::abs(x);
        double acc = 0.0;
        for (std::size_t i = p.size(); i-- > 0;) {
            acc = acc * ax + std::abs(p[i]);
        }
        return acc;
    };
    auto mulPoly = [&](const Poly& a, const Poly& b) -> std::optional<Poly> {
        const int da = polyDeg(a);
        const int db = polyDeg(b);
        if (da + db > kMaxPolyDegree) return std::nullopt;
        Poly out(static_cast<std::size_t>(da + db + 1), 0.0);
        for (int i = 0; i <= da; ++i) {
            for (int j = 0; j <= db; ++j) {
                out[static_cast<std::size_t>(i + j)] +=
                    a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
            }
        }
        trimPoly(out);
        for (double c : out) {
            if (!std::isfinite(c)) return std::nullopt;
        }
        return out;
    };

    std::function<std::optional<Poly>(const ast::Expression&)> evalPoly;
    evalPoly = [&](const ast::Expression& expr) -> std::optional<Poly> {
        using Kind = ast::ExpressionKind;
        const auto& op = expr.name();
        if (expr.kind() == Kind::Number) return Poly{expr.numberValue()};
        if (expr.kind() == Kind::Identifier || expr.kind() == Kind::ObservableRef) {
            if (isClockSymbol(op)) return Poly{0.0, 1.0 / modelTimeScale_};
            if (observableIndex_.count(op) || !model_.getParameters().contains(op)) {
                return std::nullopt;
            }
            if (model_.getParameters().isTimeDependent(op)) {
                if (!visiting.insert(op).second) return std::nullopt;
                const auto expanded = functionEvaluator_.expandFunctions(
                    model_.getParameters().get(op).getExpression());
                const auto result = evalPoly(expanded);
                visiting.erase(op);
                return result;
            }
            const double val = currentParamValue(op);
            return std::isfinite(val) ? std::optional<Poly>(Poly{val})
                                      : std::nullopt;
        }
        if (expr.kind() == Kind::Function && expr.args().empty() && isClockSymbol(op)) {
            return Poly{0.0, 1.0 / modelTimeScale_};
        }
        if (const auto c = evalConstant(expr)) {
            return Poly{*c};
        }
        if (expr.kind() == Kind::Unary && expr.args().size() == 1 &&
            (op == "+" || op == "-")) {
            auto arg = evalPoly(expr.args().front());
            if (!arg || op == "+") return arg;
            for (double& coeff : *arg) coeff = -coeff;
            return arg;
        }
        if (expr.kind() != Kind::Binary || expr.args().size() != 2) {
            return std::nullopt;
        }
        const auto lhs = evalPoly(expr.args()[0]);
        const auto rhs = evalPoly(expr.args()[1]);
        if (!lhs || !rhs) return std::nullopt;
        if (op == "+" || op == "-") {
            const std::size_t n = std::max(lhs->size(), rhs->size());
            Poly out(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double lv = i < lhs->size() ? (*lhs)[i] : 0.0;
                const double rv = i < rhs->size() ? (*rhs)[i] : 0.0;
                out[i] = (op == "+") ? (lv + rv) : (lv - rv);
                if (!std::isfinite(out[i])) return std::nullopt;
            }
            trimPoly(out);
            return out;
        }
        if (op == "*") {
            return mulPoly(*lhs, *rhs);
        }
        if (op == "/" && polyDeg(*rhs) == 0 && rhs->at(0) != 0.0) {
            Poly out = *lhs;
            const double denom = rhs->at(0);
            for (double& coeff : out) {
                coeff /= denom;
                if (!std::isfinite(coeff)) return std::nullopt;
            }
            trimPoly(out);
            return out;
        }
        if (op == "^" && polyDeg(*rhs) == 0) {
            const double p = rhs->at(0);
            if (p == 0.0) return Poly{1.0};
            if (p == 1.0) return lhs;
            if (p > 1.0 && std::floor(p) == p && p <= static_cast<double>(kMaxPolyDegree)) {
                const int exp = static_cast<int>(p);
                const int d = polyDeg(*lhs);
                if (d * exp > kMaxPolyDegree) return std::nullopt;
                Poly acc{1.0};
                Poly base = *lhs;
                int e = exp;
                while (e > 0) {
                    if (e & 1) {
                        auto next = mulPoly(acc, base);
                        if (!next) return std::nullopt;
                        acc = std::move(*next);
                    }
                    e >>= 1;
                    if (e > 0) {
                        auto next = mulPoly(base, base);
                        if (!next) return std::nullopt;
                        base = std::move(*next);
                    }
                }
                return acc;
            }
        }
        return std::nullopt;
    };

    std::vector<double> candidateKnots;
    std::function<bool(const Poly&, double, double, std::vector<double>&)>
        findPolyRoots;
    findPolyRoots = [&](const Poly& rawPoly, double lo, double hi,
                        std::vector<double>& roots) -> bool {
        Poly p = rawPoly;
        trimPoly(p);
        double maxAbs = 0.0;
        for (double c : p) {
            if (!std::isfinite(c)) return false;
            maxAbs = std::max(maxAbs, std::abs(c));
        }
        if (maxAbs == 0.0) return true;
        for (double& c : p) c /= maxAbs;
        trimPoly(p);
        const int deg = polyDeg(p);
        if (deg == 0) return true;
        const bool hasFiniteBounds = std::isfinite(lo) && std::isfinite(hi);
        const auto inRange = [&](double r) -> bool {
            if (!std::isfinite(r)) return false;
            return !hasFiniteBounds || (r >= lo && r <= hi);
        };
        if (deg == 1) {
            const double root = -p[0] / p[1];
            if (inRange(root)) roots.push_back(root);
            return true;
        }
        if (deg == 2) {
            const double disc = p[1] * p[1] - 4.0 * p[2] * p[0];
            if (!std::isfinite(disc)) return false;
            if (disc < 0.0) return true;
            if (disc == 0.0) {
                const double root = -0.5 * p[1] / p[2];
                if (inRange(root)) roots.push_back(root);
                return true;
            }
            const double sqrtDisc = std::sqrt(disc);
            const double q = -0.5 * (p[1] + std::copysign(sqrtDisc, p[1]));
            if (q != 0.0) {
                const double r1 = q / p[2];
                const double r2 = p[0] / q;
                if (inRange(r1)) roots.push_back(r1);
                if (inRange(r2)) roots.push_back(r2);
            } else {
                const double r = std::sqrt(std::max(0.0, -p[0] / p[2]));
                if (inRange(-r)) roots.push_back(-r);
                if (inRange(r)) roots.push_back(r);
            }
            return true;
        }
        // Degree >= 3: isolate all real roots in [lo, hi] via Rolle's theorem.
        // Between any two roots of p lies a root of p', so p is strictly
        // monotonic on every subinterval between consecutive critical points.
        if (!hasFiniteBounds || !(lo < hi)) return false;
        Poly dp(static_cast<std::size_t>(deg), 0.0);
        for (int i = 1; i <= deg; ++i) {
            dp[static_cast<std::size_t>(i - 1)] =
                p[static_cast<std::size_t>(i)] * static_cast<double>(i);
        }
        std::vector<double> critical;
        if (!findPolyRoots(dp, lo, hi, critical)) return false;
        std::sort(critical.begin(), critical.end());
        std::vector<double> pts;
        pts.reserve(critical.size() + 2);
        pts.push_back(lo);
        for (double c : critical) {
            if (c > pts.back() && c < hi) pts.push_back(c);
        }
        pts.push_back(hi);
        for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
            double a = pts[i];
            double b = pts[i + 1];
            double fa = evalPolyAt(p, a);
            double fb = evalPolyAt(p, b);
            if (!std::isfinite(fa) || !std::isfinite(fb)) return false;
            const double tolA =
                64.0 * std::numeric_limits<double>::epsilon() * evalPolyAbsBound(p, a);
            const double tolB =
                64.0 * std::numeric_limits<double>::epsilon() * evalPolyAbsBound(p, b);
            if (std::abs(fa) <= tolA) {
                roots.push_back(a);
            }
            if (i + 2 == pts.size() && std::abs(fb) <= tolB) {
                roots.push_back(b);
            }
            if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) {
                double left = a;
                double right = b;
                double fLeft = fa;
                for (int iter = 0; iter < 80; ++iter) {
                    const double mid = left + 0.5 * (right - left);
                    if (mid <= left || mid >= right) break;
                    const double fMid = evalPolyAt(p, mid);
                    if (!std::isfinite(fMid)) return false;
                    if (fMid == 0.0) {
                        left = right = mid;
                        break;
                    }
                    if ((fLeft < 0.0 && fMid < 0.0) || (fLeft > 0.0 && fMid > 0.0)) {
                        left = mid;
                        fLeft = fMid;
                    } else {
                        right = mid;
                    }
                }
                roots.push_back(left + 0.5 * (right - left));
            }
        }
        return true;
    };

    std::function<bool(const ast::Expression&, double, int)> solveInverted;
    solveInverted = [&](const ast::Expression& expr, double target, int depth) -> bool {
        if (depth > 32 || !std::isfinite(target)) return false;
        using Kind = ast::ExpressionKind;
        const auto& op = expr.name();
        // Preserve exact factor roots before polynomial expansion:
        // f(t) * g(t) = 0 <=> f(t) = 0 or g(t) = 0, and f(t) / g(t) = 0
        // can change sign at zeros of f or poles of g.
        if (expr.kind() == Kind::Binary && expr.args().size() == 2) {
            if (op == "-" || op == "+") {
                if (const auto rhsConst = evalConstant(expr.args()[1]);
                    rhsConst && *rhsConst == 0.0) {
                    return solveInverted(expr.args()[0], target, depth + 1);
                }
                if (op == "+") {
                    if (const auto lhsConst = evalConstant(expr.args()[0]);
                        lhsConst && *lhsConst == 0.0) {
                        return solveInverted(expr.args()[1], target, depth + 1);
                    }
                }
            }
            if (target == 0.0 && (op == "*" || op == "/")) {
                const std::size_t savedSize = candidateKnots.size();
                if (solveInverted(expr.args()[0], 0.0, depth + 1) &&
                    solveInverted(expr.args()[1], 0.0, depth + 1)) {
                    return true;
                }
                candidateKnots.resize(savedSize);
            }
        }
        if (const auto poly = evalPoly(expr)) {
            Poly shifted = *poly;
            shifted[0] -= target;
            return findPolyRoots(shifted, tMin, tMax, candidateKnots);
        }
        if ((expr.kind() == Kind::Identifier || expr.kind() == Kind::ObservableRef) &&
            model_.getParameters().contains(op) &&
            model_.getParameters().isTimeDependent(op)) {
            if (!visiting.insert(op).second) return false;
            const auto expanded = functionEvaluator_.expandFunctions(
                model_.getParameters().get(op).getExpression());
            const bool ok = solveInverted(expanded, target, depth + 1);
            visiting.erase(op);
            return ok;
        }
        if (expr.kind() == Kind::Unary && expr.args().size() == 1) {
            if (op == "+") return solveInverted(expr.args().front(), target, depth + 1);
            if (op == "-") return solveInverted(expr.args().front(), -target, depth + 1);
            return false;
        }
        if (expr.kind() == Kind::Binary && expr.args().size() == 2) {
            const auto lhsConst = evalConstant(expr.args()[0]);
            const auto rhsConst = evalConstant(expr.args()[1]);
            if (lhsConst && rhsConst) return true;
            if (rhsConst) {
                const double c = *rhsConst;
                if (op == "+") return solveInverted(expr.args()[0], target - c, depth + 1);
                if (op == "-") return solveInverted(expr.args()[0], target + c, depth + 1);
                if (op == "*") {
                    return c == 0.0 ? true : solveInverted(expr.args()[0], target / c, depth + 1);
                }
                if (op == "/") {
                    return c == 0.0 ? false : solveInverted(expr.args()[0], target * c, depth + 1);
                }
                if (op == "%") {
                    const double absP = std::abs(c);
                    if (!(absP > 0.0) || !std::isfinite(tMin) || !std::isfinite(tMax)) return false;
                    const auto inner = evalPoly(expr.args()[0]);
                    if (!inner || polyDeg(*inner) != 1 || inner->at(1) == 0.0) return false;
                    const double a = inner->at(0);
                    const double b = inner->at(1);
                    const double uLo = std::min(a + b * tMin, a + b * tMax);
                    const double uHi = std::max(a + b * tMin, a + b * tMax);
                    const double spanPeriods = (uHi - uLo) / absP;
                    if (!std::isfinite(spanPeriods) || spanPeriods > 2048.0) return false;
                    const double kMinF = std::floor(uLo / absP);
                    const double kMaxF = std::ceil(uHi / absP);
                    if (!std::isfinite(kMinF) || !std::isfinite(kMaxF) ||
                        std::abs(kMinF) > 1e15 || std::abs(kMaxF) > 1e15) {
                        return false;
                    }
                    const long long kMin = static_cast<long long>(kMinF) - 1;
                    const long long kMax = static_cast<long long>(kMaxF) + 1;
                    for (long long k = kMin; k <= kMax; ++k) {
                        const double uWrap = static_cast<double>(k) * absP;
                        const double tWrap = (uWrap - a) / b;
                        if (std::isfinite(tWrap) && tWrap >= tMin && tWrap <= tMax) {
                            candidateKnots.push_back(tWrap);
                        }
                        if (std::abs(target) < absP) {
                            const double uHit = uWrap + target;
                            if ((target == 0.0) ||
                                (target > 0.0 && uHit >= 0.0) ||
                                (target < 0.0 && uHit <= 0.0)) {
                                const double tHit = (uHit - a) / b;
                                if (std::isfinite(tHit) && tHit >= tMin && tHit <= tMax) {
                                    candidateKnots.push_back(tHit);
                                }
                            }
                        }
                    }
                    return true;
                }
                if (op == "^" || op == "**") {
                    if (c == 0.0) return true;
                    if (target == 0.0) {
                        return solveInverted(expr.args()[0], 0.0, depth + 1);
                    }
                    if (c < 0.0 && !solveInverted(expr.args()[0], 0.0, depth + 1)) {
                        return false;
                    }
                    const bool isInt = std::floor(c) == c && std::abs(c) < 1e15;
                    const bool isEven = isInt && (static_cast<long long>(c) % 2 == 0);
                    const bool isOdd = isInt && (static_cast<long long>(c) % 2 != 0);
                    if (target > 0.0) {
                        const double r = std::pow(target, 1.0 / c);
                        if (!std::isfinite(r)) return false;
                        bool ok = solveInverted(expr.args()[0], r, depth + 1);
                        if (ok && isEven) {
                            ok = solveInverted(expr.args()[0], -r, depth + 1);
                        }
                        return ok;
                    }
                    if (isOdd) {
                        const double r = -std::pow(-target, 1.0 / c);
                        return std::isfinite(r) && solveInverted(expr.args()[0], r, depth + 1);
                    }
                    return true;
                }
            }
            if (lhsConst) {
                const double c = *lhsConst;
                if (op == "+") return solveInverted(expr.args()[1], target - c, depth + 1);
                if (op == "-") return solveInverted(expr.args()[1], c - target, depth + 1);
                if (op == "*") {
                    return c == 0.0 ? true : solveInverted(expr.args()[1], target / c, depth + 1);
                }
                if (op == "/") {
                    if (target == 0.0) {
                        return solveInverted(expr.args()[1], 0.0, depth + 1);
                    }
                    return solveInverted(expr.args()[1], c / target, depth + 1) &&
                           solveInverted(expr.args()[1], 0.0, depth + 1);
                }
                if ((op == "^" || op == "**") && c > 0.0 && c != 1.0) {
                    if (target <= 0.0) return true;
                    return solveInverted(expr.args()[1], std::log(target) / std::log(c),
                                         depth + 1);
                }
            }
            if (op == "/") {
                const auto numerEq = ast::Expression::binary(
                    "-",
                    expr.args()[0],
                    ast::Expression::binary("*", ast::Expression::number(target), expr.args()[1]));
                return solveInverted(numerEq, 0.0, depth + 1) &&
                       solveInverted(expr.args()[1], 0.0, depth + 1);
            }
            return false;
        }
        if (expr.kind() == Kind::Function && expr.args().size() == 1) {
            const auto& arg = expr.args().front();
            if (op == "exp") {
                return target <= 0.0 ? true : solveInverted(arg, std::log(target), depth + 1);
            }
            if (op == "ln" || op == "log") {
                return solveInverted(arg, std::exp(target), depth + 1);
            }
            if (op == "log10") {
                return solveInverted(arg, std::pow(10.0, target), depth + 1);
            }
            if (op == "log2") {
                return solveInverted(arg, std::pow(2.0, target), depth + 1);
            }
            if (op == "sqrt") {
                return target < 0.0 ? true : solveInverted(arg, target * target, depth + 1);
            }
            if (op == "abs") {
                if (target < 0.0) return true;
                if (target == 0.0) return solveInverted(arg, 0.0, depth + 1);
                return solveInverted(arg, target, depth + 1) &&
                       solveInverted(arg, -target, depth + 1);
            }
            if ((op == "floor" || op == "ceil" || op == "trunc" || op == "round") &&
                std::isfinite(tMin) && std::isfinite(tMax)) {
                std::vector<double> boundaryValues;
                if (op == "floor") {
                    const double f = std::floor(target);
                    boundaryValues.push_back(f);
                    boundaryValues.push_back(f + 1.0);
                    const double c = std::ceil(target);
                    if (c != f && c != f + 1.0) boundaryValues.push_back(c);
                } else if (op == "ceil") {
                    const double c = std::ceil(target);
                    boundaryValues.push_back(c - 1.0);
                    boundaryValues.push_back(c);
                    const double f = std::floor(target);
                    if (f != c && f != c - 1.0) boundaryValues.push_back(f);
                } else if (op == "round") {
                    const double r = std::round(target);
                    boundaryValues.push_back(r - 0.5);
                    boundaryValues.push_back(r + 0.5);
                } else {
                    const double tr = std::trunc(target);
                    boundaryValues.push_back(tr - 1.0);
                    boundaryValues.push_back(tr);
                    boundaryValues.push_back(tr + 1.0);
                }
                bool ok = true;
                for (const double bv : boundaryValues) {
                    if (!solveInverted(arg, bv, depth + 1)) {
                        ok = false;
                        break;
                    }
                }
                return ok;
            }
            if ((op == "sin" || op == "cos" || op == "tan") &&
                std::isfinite(tMin) && std::isfinite(tMax)) {
                const auto inner = evalPoly(arg);
                if (!inner || polyDeg(*inner) != 1 || inner->at(1) == 0.0) return false;
                if ((op == "sin" || op == "cos") && std::abs(target) > 1.0) return true;
                const double a = inner->at(0);
                const double b = inner->at(1);
                constexpr double kPi = 3.14159265358979323846;
                const double period = (op == "tan") ? kPi : (2.0 * kPi);
                const double uLo = std::min(a + b * tMin, a + b * tMax);
                const double uHi = std::max(a + b * tMin, a + b * tMax);
                const double spanPeriods = (uHi - uLo) / period;
                if (!std::isfinite(spanPeriods) || spanPeriods > 2048.0) return false;
                std::vector<double> baseAngles;
                if (op == "sin") {
                    const double theta = std::asin(target);
                    baseAngles.push_back(theta);
                    baseAngles.push_back(kPi - theta);
                } else if (op == "cos") {
                    const double theta = std::acos(target);
                    baseAngles.push_back(theta);
                    baseAngles.push_back(-theta);
                } else {
                    baseAngles.push_back(std::atan(target));
                    // tan(u) jumps across vertical asymptotes u = pi/2 + k*pi,
                    // changing sign of (tan(u) - target) without passing through 0.
                    baseAngles.push_back(0.5 * kPi);
                }
                for (double base : baseAngles) {
                    const double kStartF = std::floor((uLo - base) / period);
                    const double kEndF = std::ceil((uHi - base) / period);
                    if (!std::isfinite(kStartF) || !std::isfinite(kEndF) ||
                        std::abs(kStartF) > 1e15 || std::abs(kEndF) > 1e15) {
                        return false;
                    }
                    const long long kStart = static_cast<long long>(kStartF) - 1;
                    const long long kEnd = static_cast<long long>(kEndF) + 1;
                    for (long long k = kStart; k <= kEnd; ++k) {
                        const double u = base + static_cast<double>(k) * period;
                        const double tRoot = (u - a) / b;
                        if (std::isfinite(tRoot) && tRoot >= tMin && tRoot <= tMax) {
                            candidateKnots.push_back(tRoot);
                        }
                    }
                }
                return true;
            }
        }
        if (expr.kind() == Kind::Function && expr.args().size() == 2 &&
            (op == "rem" || op == "fmod" || op == "mod")) {
            return solveInverted(
                ast::Expression::binary("%", expr.args()[0], expr.args()[1]),
                target, depth + 1);
        }
        if (expr.kind() == Kind::Function && !expr.args().empty() &&
            (op == "min" || op == "max")) {
            bool allSolved = true;
            for (const auto& arg : expr.args()) {
                if (!solveInverted(arg, target, depth + 1)) {
                    allSolved = false;
                }
            }
            return allSolved;
        }
        return false;
    };

    try {
        if (solveInverted(surface, 0.0, 0)) {
            outKnots.insert(outKnots.end(), candidateKnots.begin(), candidateKnots.end());
            return true;
        }
    } catch (const std::runtime_error&) {
        // A non-evaluable expression may belong to an inactive branch.
        // Do not turn step-knot discovery into eager evaluation of the RHS.
    }
    return false;
}

std::vector<double> OdeIntegrator::collectClockComparisonKnots(
    double tMin, double tMax) const {
    std::vector<double> knots;
    knots.reserve(clockComparisonSurfaces_.size());
    for (const auto& surface : clockComparisonSurfaces_) {
        solveClockComparisonCrossings(surface, tMin, tMax, knots);
    }
    if (knots.empty()) return knots;
    std::sort(knots.begin(), knots.end());
    std::vector<double> uniqueKnots;
    uniqueKnots.reserve(knots.size());
    for (double x : knots) {
        if (!std::isfinite(x)) continue;
        if (uniqueKnots.empty() ||
            std::abs(x - uniqueKnots.back()) >
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(std::abs(x), std::abs(uniqueKnots.back()))) {
            uniqueKnots.push_back(x);
        }
    }
    return uniqueKnots;
}

void OdeIntegrator::buildUnresolvedClockComparisonRoots(double tMin, double tMax) {
    unresolvedClockComparisonRoots_.clear();
    std::vector<double> scratch;
    for (const auto& surface : clockComparisonSurfaces_) {
        scratch.clear();
        if (!solveClockComparisonCrossings(surface, tMin, tMax, scratch)) {
            unresolvedClockComparisonRoots_.push_back(&surface);
        }
    }
}

std::vector<double> OdeIntegrator::collectStepKnots(double tStart, double tEnd) const {
    std::vector<double> knots;
    knots.reserve(tfunInlineStepKnots_.size() + tfunFileStepKnots_.size() +
                  clockComparisonSurfaces_.size());
    const auto addKnots = [&](const std::vector<double>& src, double scale) {
        for (double rawX : src) {
            const double x = rawX * scale;
            if (std::isfinite(x) && x > tStart && x < tEnd) {
                knots.push_back(x);
            }
        }
    };
    addKnots(collectClockComparisonKnots(tStart, tEnd), 1.0);
    addKnots(tfunInlineStepKnots_, modelTimeScale_);
    if (!timeIndexedTfunKeys_.empty()) {
        for (const auto& [name, xs] : tfunFileStepKnotsByName_) {
            if (timeIndexedTfunKeys_.count(name) > 0) {
                addKnots(xs, modelTimeScale_);
            }
        }
    } else if (stateTfunStepSpecs_.empty()) {
        addKnots(tfunFileStepKnots_, modelTimeScale_);
    }
    if (knots.empty()) return knots;
    std::sort(knots.begin(), knots.end());
    std::vector<double> uniqueKnots;
    uniqueKnots.reserve(knots.size());
    for (double x : knots) {
        if (uniqueKnots.empty() ||
            std::abs(x - uniqueKnots.back()) >
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(std::abs(x), std::abs(uniqueKnots.back()))) {
            uniqueKnots.push_back(x);
        }
    }
    return uniqueKnots;
}

void OdeIntegrator::compile() {
    nSpecies_ = network_.species.size();
    fixedSpecies_.resize(nSpecies_, false);

    for (std::size_t i = 0; i < nSpecies_; ++i) {
        fixedSpecies_[i] = network_.species.get(i).isConstant();
    }

    // Compile reactions
    auto paramResolver = [&](const std::string& name) -> double {
        return model_.getParameters().evaluate(name);
    };
    const auto rateSymbols = bng::compile::SymbolTable::fromModel(model_);
    const auto hasRuntimeRateDependencies = [&](const ast::Expression& expression) {
        const auto rate = bng::compile::CompiledRateLaw::compile(expression, rateSymbols);
        const auto& dependencies = rate.dependencies();
        if (dependencies.requiresRuntimeEvaluation()) return true;
        const auto& parameters = model_.getParameters().all();
        for (const auto& reference : rate.references()) {
            if (reference.kind == bng::compile::SymbolKind::Parameter &&
                reference.index < parameters.size() &&
                model_.getParameters().isTimeDependent(
                    parameters[reference.index].getName())) {
                return true;
            }
            if (reference.kind == bng::compile::SymbolKind::Parameter &&
                reference.index < parameters.size() &&
                eventDependentParameterNames_.find(
                    parameters[reference.index].getName()) !=
                    eventDependentParameterNames_.end()) {
                return true;
            }
        }
        return false;
    };
    const auto rateTextHasRuntimeDependencies = [&](const std::string& text)
        -> std::optional<bool> {
        try {
            return hasRuntimeRateDependencies(parser::parseExpression(text));
        } catch (...) {
            return std::nullopt;
        }
    };

    // Pre-index compartments to detect dynamic (event-mutated or time-varying)
    // compartment volumes that cannot be baked into static scalar rates.
    std::unordered_map<std::string, const ast::Compartment*> compartmentsByName;
    bool anyDynamicCompartmentVolume = false;
    for (const auto& comp : model_.getCompartments()) {
        compartmentsByName.emplace(comp.getName(), &comp);
        if (comp.isVolumeTimeDependent() ||
            (comp.getVolumeExpression().has_value() &&
             hasRuntimeRateDependencies(*comp.getVolumeExpression()))) {
            anyDynamicCompartmentVolume = true;
        }
    }
    std::optional<double> numberPerQuantityUnit =
        bng::compile::resolveNumberPerQuantityUnit(model_);
    struct UnitConversionResult {
        std::optional<double> staticFactor;
        std::optional<ast::Expression> dynamicFactorExpr;
    };
    const auto compartmentIsDynamic = [&](const ast::Compartment& comp) -> bool {
        return comp.isVolumeTimeDependent() ||
               (comp.getVolumeExpression().has_value() &&
                hasRuntimeRateDependencies(*comp.getVolumeExpression()));
    };
    const auto compartmentSizeExpr = [&](const ast::Compartment& comp,
                                         bool applyNpq,
                                         bool historicalVolumeRefs = false) -> ast::Expression {
        ast::Expression expr = historicalVolumeRefs
            ? ast::Expression::identifier(std::string(kCompartmentVolumePrefix) + comp.getName())
            : (comp.getVolumeExpression().has_value()
                ? *comp.getVolumeExpression()
                : ast::Expression::number(comp.getVolume()));
        if (applyNpq && numberPerQuantityUnit.has_value()) {
            expr = ast::Expression::binary(
                "*", ast::Expression::number(*numberPerQuantityUnit), std::move(expr));
        }
        return expr;
    };
    const auto computeUnitConversionForRxn = [&](const ast::Rxn& rxn,
                                                 bool historicalVolumeRefs = false) -> UnitConversionResult {
        if ((!historicalVolumeRefs && !anyDynamicCompartmentVolume) ||
            network_.ratesIncludeUnitConversion ||
            model_.getCompartments().empty()) {
            return {bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_),
                    std::nullopt};
        }
        if (!rxn.getReactants().empty()) {
            std::vector<const ast::Compartment*> surfaces;
            std::vector<const ast::Compartment*> volumes;
            std::vector<const ast::Compartment*> others;
            for (const auto idx : rxn.getReactants()) {
                const auto& compName = network_.species.get(idx).getCompartment();
                if (compName.empty()) continue;
                const auto it = compartmentsByName.find(compName);
                if (it == compartmentsByName.end()) continue;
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
            if (remaining.empty()) {
                return {std::nullopt, std::nullopt};
            }
            const bool hasDynamic = historicalVolumeRefs || std::any_of(
                remaining.begin(), remaining.end(),
                [&](const ast::Compartment* comp) { return compartmentIsDynamic(*comp); });
            if (!hasDynamic) {
                return {bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_),
                        std::nullopt};
            }
            ast::Expression denom = compartmentSizeExpr(*remaining.front(), true, historicalVolumeRefs);
            for (std::size_t i = 1; i < remaining.size(); ++i) {
                denom = ast::Expression::binary(
                    "*", std::move(denom), compartmentSizeExpr(*remaining[i], true, historicalVolumeRefs));
            }
            return {std::nullopt,
                    ast::Expression::binary("/", ast::Expression::number(1.0), std::move(denom))};
        }
        if (!rxn.getProducts().empty()) {
            std::string prodComp;
            for (const auto idx : rxn.getProducts()) {
                const auto& compName = network_.species.get(idx).getCompartment();
                if (compName.empty()) {
                    return {std::nullopt, std::nullopt};
                }
                if (prodComp.empty()) prodComp = compName;
                else if (prodComp != compName) return {std::nullopt, std::nullopt};
            }
            const auto it = compartmentsByName.find(prodComp);
            if (it != compartmentsByName.end() &&
                (historicalVolumeRefs || compartmentIsDynamic(*it->second))) {
                return {std::nullopt, compartmentSizeExpr(*it->second, false, historicalVolumeRefs)};
            }
            return {bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_),
                    std::nullopt};
        }
        return {std::nullopt, std::nullopt};
    };
    const auto applyUnitAndStatToExpr = [&](ast::Expression expr,
                                            const ast::Rxn& rxn,
                                            bool omitUnitConversion,
                                            bool omitStatFactor,
                                            bool historicalVolumeRefs = false) -> ast::Expression {
        if (omitUnitConversion && omitStatFactor) return expr;
        const auto uc = omitUnitConversion
            ? UnitConversionResult{}
            : computeUnitConversionForRxn(rxn, historicalVolumeRefs);
        const double stat = omitStatFactor ? 1.0 : rxn.getFactor();
        if (uc.dynamicFactorExpr.has_value()) {
            expr = ast::Expression::binary("*", *uc.dynamicFactorExpr, std::move(expr));
            if (std::abs(stat - 1.0) >= 1e-9) {
                expr = ast::Expression::binary(
                    "*", ast::Expression::number(stat), std::move(expr));
            }
            return expr;
        }
        double combined = (uc.staticFactor.has_value() ? *uc.staticFactor : 1.0) * stat;
        if (std::abs(combined - 1.0) >= 1e-9) {
            expr = ast::Expression::binary(
                "*", ast::Expression::number(combined), std::move(expr));
        }
        return expr;
    };

    // Build per-reaction derived rate parameter map from NetWriter's naming convention.
    // This handles scoped functions (%x:: scope prefix), energy patterns, and Arrhenius
    // rates where the NetWriter creates per-reaction derived parameters.
    std::unordered_map<std::size_t, std::pair<std::string, double>> perRxnDerivedRates;
    std::unordered_map<std::size_t, ast::Expression> perRxnDerivedRateFunctions;
    std::unordered_map<std::size_t, double> perRxnDerivedRuntimeRateConstants;
    std::unordered_map<std::size_t, ast::Expression> perRxnSourceRateExprs;
    {
        auto derived = bng::io::NetWriter::buildDerivedRateParams(model_, network_);
        for (const auto& [ruleName, info] : derived) {
            if (info.isPerReactionArrhenius || info.isPerReactionLocalFunction || info.isLocalFunction) {
                for (const auto& [rxnIdx, functionPair] : info.perReactionRateFunctions) {
                    perRxnDerivedRateFunctions[rxnIdx] = functionPair.second;
                    perRxnSourceRateExprs[rxnIdx] = functionPair.second;
                }
                for (const auto& [rxnIdx, rate] : info.perReactionRuntimeRateConstants) {
                    auto fnIt = info.perReactionRateFunctions.find(rxnIdx);
                    if (!eventDependentParameterNames_.empty() &&
                        fnIt != info.perReactionRateFunctions.end() &&
                        hasRuntimeRateDependencies(fnIt->second.second)) {
                        continue;
                    }
                    perRxnDerivedRuntimeRateConstants[rxnIdx] = rate;
                }
                for (const auto& [rxnIdx, paramPair] : info.perReactionRates) {
                    perRxnDerivedRates[rxnIdx] = paramPair;
                }
                // Also build from perSpeciesRates by walking the reaction list
                if (!info.perReactionRates.empty() ||
                    !info.perReactionRateFunctions.empty() ||
                    !info.perReactionRuntimeRateConstants.empty()) continue;
                std::size_t rxnIdx = 0;
                for (const auto& rxn2 : network_.reactions.all()) {
                    if (rxn2.getOriginRuleName() == ruleName) {
                        if (!rxn2.getReactants().empty()) {
                            auto specIdx = rxn2.getReactants()[0];
                            auto it = info.perSpeciesRates.find(specIdx);
                            if (it != info.perSpeciesRates.end()) {
                                perRxnDerivedRates[rxnIdx] = it->second;
                            }
                        }
                    }
                    ++rxnIdx;
                }
            }
        }

        // When native events mutate parameters, promote any scoped-rate or
        // Arrhenius reaction referencing event-dependent parameters out of
        // static folding into a symbolic runtime functional expression so
        // post-event parameter updates take effect in both ODE and SSA.
        // Also preserve symbolic sourceRateExpr for delayed reactions so
        // setParameter + continue=>1 historical lookups remain exact.
        const bool anyDelayedRxn = std::any_of(
            network_.reactions.all().begin(), network_.reactions.all().end(),
            [](const ast::Rxn& rxn) { return rxn.getDelayExpression().has_value(); });
        if (!eventDependentParameterNames_.empty() || anyDelayedRxn) {
            std::unordered_map<std::string, const ast::ReactionRule*> rulesByName;
            for (const auto& rule : model_.getReactionRules()) {
                rulesByName.emplace(rule.getRuleName(), &rule);
            }
            std::unordered_set<std::string> modelObsNames;
            for (const auto& obs : model_.getObservables()) {
                modelObsNames.insert(obs.getName());
            }

            struct ScopedBinding {
                std::optional<std::string> scope;
                std::optional<ast::Expression> expr;
            };
            std::function<ast::Expression(
                const ast::Expression&,
                const std::unordered_map<std::string, double>&,
                const std::unordered_map<std::string, ScopedBinding>&,
                std::unordered_set<std::string>&)> lowerScopedSymbolic;
            lowerScopedSymbolic = [&](
                const ast::Expression& expr,
                const std::unordered_map<std::string, double>& localCounts,
                const std::unordered_map<std::string, ScopedBinding>& env,
                std::unordered_set<std::string>& activeFns) -> ast::Expression {
                using Kind = ast::ExpressionKind;
                const auto isScopeName = [&](const std::string& candidate) {
                    const std::string prefix = candidate + "::";
                    for (const auto& [k, v] : localCounts) {
                        if (k.rfind(prefix, 0) == 0) return true;
                    }
                    return false;
                };
                switch (expr.kind()) {
                case Kind::Number:
                    return expr;
                case Kind::Identifier: {
                    const auto it = env.find(expr.name());
                    if (it != env.end() && it->second.expr.has_value()) {
                        return *it->second.expr;
                    }
                    return expr;
                }
                case Kind::Unary:
                    return ast::Expression::unary(
                        expr.name(),
                        lowerScopedSymbolic(expr.args().front(), localCounts, env, activeFns));
                case Kind::Binary:
                    return ast::Expression::binary(
                        expr.name(),
                        lowerScopedSymbolic(expr.args()[0], localCounts, env, activeFns),
                        lowerScopedSymbolic(expr.args()[1], localCounts, env, activeFns));
                case Kind::ObservableRef: {
                    std::string lowerObsName = expr.name();
                    std::transform(lowerObsName.begin(), lowerObsName.end(), lowerObsName.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (lowerObsName == "functionproduct" && expr.args().size() == 2) {
                        return ast::Expression::binary(
                            "*",
                            lowerScopedSymbolic(expr.args()[0], localCounts, env, activeFns),
                            lowerScopedSymbolic(expr.args()[1], localCounts, env, activeFns));
                    }
                    if (expr.args().empty() && modelObsNames.count(expr.name()) > 0) {
                        return ast::Expression::identifier(expr.name());
                    }
                    if (expr.args().size() == 1 && expr.args().front().kind() == Kind::Identifier) {
                        const auto& actual = expr.args().front().name();
                        const auto bound = env.find(actual);
                        const std::string scopeName =
                            (bound != env.end() && bound->second.scope.has_value())
                                ? *bound->second.scope
                                : actual;
                        const auto found = localCounts.find(scopeName + "::" + expr.name());
                        if (found != localCounts.end()) {
                            return ast::Expression::number(found->second);
                        }
                        const auto bare = localCounts.find(expr.name());
                        if (bare != localCounts.end()) {
                            return ast::Expression::number(bare->second);
                        }
                    }
                    // Fall through to model-function lookup for ObservableRef-shaped calls.
                    const auto fnIt = std::find_if(
                        model_.getFunctions().begin(), model_.getFunctions().end(),
                        [&](const auto& f) { return f.getName() == expr.name(); });
                    if (fnIt != model_.getFunctions().end() &&
                        fnIt->getArgs().size() == expr.args().size() &&
                        activeFns.insert(expr.name()).second) {
                        auto nestedEnv = env;
                        for (std::size_t i = 0; i < expr.args().size(); ++i) {
                            ScopedBinding b;
                            if (expr.args()[i].kind() == Kind::Identifier) {
                                const auto prev = env.find(expr.args()[i].name());
                                if (prev != env.end()) b = prev->second;
                                else if (isScopeName(expr.args()[i].name())) b.scope = expr.args()[i].name();
                                else b.expr = expr.args()[i];
                            } else {
                                b.expr = lowerScopedSymbolic(expr.args()[i], localCounts, env, activeFns);
                            }
                            nestedEnv[fnIt->getArgs()[i]] = std::move(b);
                        }
                        auto lowered = lowerScopedSymbolic(fnIt->getExpression(), localCounts, nestedEnv, activeFns);
                        activeFns.erase(expr.name());
                        return lowered;
                    }
                    return expr;
                }
                case Kind::Function: {
                    std::string lowerName = expr.name();
                    std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (lowerName == "functionproduct" && expr.args().size() == 2) {
                        return ast::Expression::binary(
                            "*",
                            lowerScopedSymbolic(expr.args()[0], localCounts, env, activeFns),
                            lowerScopedSymbolic(expr.args()[1], localCounts, env, activeFns));
                    }
                    const auto fnIt = std::find_if(
                        model_.getFunctions().begin(), model_.getFunctions().end(),
                        [&](const auto& f) { return f.getName() == expr.name(); });
                    if (fnIt != model_.getFunctions().end() &&
                        fnIt->getArgs().size() == expr.args().size() &&
                        activeFns.insert(expr.name()).second) {
                        auto nestedEnv = env;
                        for (std::size_t i = 0; i < expr.args().size(); ++i) {
                            ScopedBinding b;
                            if (expr.args()[i].kind() == Kind::Identifier) {
                                const auto prev = env.find(expr.args()[i].name());
                                if (prev != env.end()) b = prev->second;
                                else if (isScopeName(expr.args()[i].name())) b.scope = expr.args()[i].name();
                                else b.expr = expr.args()[i];
                            } else {
                                b.expr = lowerScopedSymbolic(expr.args()[i], localCounts, env, activeFns);
                            }
                            nestedEnv[fnIt->getArgs()[i]] = std::move(b);
                        }
                        auto lowered = lowerScopedSymbolic(fnIt->getExpression(), localCounts, nestedEnv, activeFns);
                        activeFns.erase(expr.name());
                        return lowered;
                    }
                    std::vector<ast::Expression> loweredArgs;
                    loweredArgs.reserve(expr.args().size());
                    for (const auto& a : expr.args()) {
                        loweredArgs.push_back(lowerScopedSymbolic(a, localCounts, env, activeFns));
                    }
                    return ast::Expression::function(expr.name(), std::move(loweredArgs));
                }
                case Kind::TableFunction:
                    return expr;
                }
                return expr;
            };

            const auto parseLocalCounts = [](const std::string& rateLawText)
                -> std::unordered_map<std::string, double> {
                std::unordered_map<std::string, double> counts;
                const auto localPos = rateLawText.find("|local:");
                if (localPos == std::string::npos) return counts;
                std::istringstream tokens(rateLawText.substr(localPos + 7));
                std::string token;
                while (std::getline(tokens, token, ';')) {
                    if (token.empty()) continue;
                    if (token.rfind("|local:", 0) == 0) {
                        token.erase(0, std::string("|local:").size());
                    }
                    const auto eqPos = token.find('=');
                    if (eqPos == std::string::npos) continue;
                    try {
                        counts[token.substr(0, eqPos)] = std::stod(token.substr(eqPos + 1));
                    } catch (...) {}
                }
                return counts;
            };

            for (const auto& [ruleName, info] : derived) {
                const bool reverseDirection = ruleName.rfind("_reverse__", 0) == 0;
                const std::string ruleBase = reverseDirection
                    ? ruleName.substr(std::string("_reverse__").size())
                    : ruleName;
                const auto ruleIt = rulesByName.find(ruleBase);
                if (ruleIt == rulesByName.end()) continue;
                const ast::ReactionRule& originRule = *ruleIt->second;

                if (info.isPerReactionLocalFunction || info.isLocalFunction) {
                    if (originRule.getRates().empty()) continue;
                    const ast::Expression& rawRuleRate =
                        (reverseDirection && originRule.getRates().size() > 1)
                            ? originRule.getRates()[1]
                            : originRule.getRates()[0];
                    for (std::size_t rxnIdx = 0; rxnIdx < network_.reactions.all().size(); ++rxnIdx) {
                        const auto& rxn = network_.reactions.all()[rxnIdx];
                        if (rxn.getOriginRuleName() != ruleName) continue;
                        const bool isDelayed = rxn.getDelayExpression().has_value();
                        if (perRxnDerivedRateFunctions.count(rxnIdx) > 0 && !isDelayed) continue;
                        if (perRxnDerivedRates.count(rxnIdx) == 0 &&
                            perRxnDerivedRuntimeRateConstants.count(rxnIdx) == 0) continue;
                        const auto localCounts = parseLocalCounts(rxn.getRateLaw());
                        try {
                            std::unordered_set<std::string> activeFns;
                            auto lowered = lowerScopedSymbolic(rawRuleRate, localCounts, {}, activeFns);
                            if (!eventDependentParameterNames_.empty() &&
                                hasRuntimeRateDependencies(lowered)) {
                                perRxnDerivedRateFunctions[rxnIdx] = lowered;
                                perRxnDerivedRates.erase(rxnIdx);
                                perRxnDerivedRuntimeRateConstants.erase(rxnIdx);
                            }
                            if (isDelayed && perRxnSourceRateExprs.count(rxnIdx) == 0) {
                                perRxnSourceRateExprs[rxnIdx] = std::move(lowered);
                            }
                        } catch (...) {}
                    }
                } else if (info.isPerReactionArrhenius) {
                    // Collect any barrier pattern expressions matching this rule center.
                    std::optional<ast::Expression> barrierExpr;
                    if (!model_.getBarrierPatterns().empty()) {
                        compile::energy::ReactionCenterKey originCenter;
                        std::string centerDiag;
                        if (compile::energy::compileBarrierCenter(
                                originRule, originCenter, centerDiag)) {
                            for (const auto& bp : model_.getBarrierPatterns()) {
                                if (!bp.hasExpression()) continue;
                                compile::energy::ReactionCenterKey bpKey;
                                std::string bpDiag;
                                if (compile::energy::compileBarrierCenter(
                                        bp.transition(), bpKey, bpDiag) &&
                                    bpKey == originCenter) {
                                    if (!barrierExpr.has_value()) {
                                        barrierExpr = bp.expression();
                                    } else {
                                        barrierExpr = ast::Expression::binary(
                                            "+", std::move(*barrierExpr), bp.expression());
                                    }
                                }
                            }
                        }
                    }
                    std::optional<ast::Expression> directedWorkExpr;
                    if (originRule.hasDrivingWork()) {
                        directedWorkExpr = reverseDirection
                            ? ast::Expression::unary("-", originRule.drivingWorkExpression())
                            : originRule.drivingWorkExpression();
                    }

                    for (const auto& [rxnIdx, paramPair] : info.perReactionRates) {
                        (void)paramPair;
                        const auto& rxn = network_.reactions.all()[rxnIdx];
                        std::optional<ExtractedArrhenius> extractedArr;
                        if (rxn.getRateExpression().has_value()) {
                            try {
                                extractedArr = extractArrheniusFromExpr(
                                    functionEvaluator_.expandFunctions(*rxn.getRateExpression()));
                            } catch (...) {}
                        }
                        if (!extractedArr.has_value()) {
                            try {
                                extractedArr = extractArrheniusFromExpr(
                                    functionEvaluator_.expandFunctions(
                                        parser::parseExpression(rxn.getRateLaw())));
                            } catch (...) {}
                        }
                        if (!extractedArr.has_value() && !originRule.getRates().empty()) {
                            const ast::Expression& origRate =
                                (reverseDirection && originRule.getRates().size() > 1)
                                    ? originRule.getRates()[1]
                                    : originRule.getRates()[0];
                            try {
                                extractedArr = extractArrheniusFromExpr(
                                    functionEvaluator_.expandFunctions(origRate));
                            } catch (...) {}
                        }
                        if (!extractedArr.has_value()) continue;

                        const ast::Expression& phiArg = extractedArr->phiExpr;
                        const ast::Expression& eaArg = extractedArr->eaExpr;
                        const std::optional<ast::Expression>& prefArg = extractedArr->prefactorExpr;
                        const bool identicalDoubleArrhenius =
                            originRule.getRates().size() == 2 &&
                            originRule.getRates()[0].toString() == originRule.getRates()[1].toString();
                        ast::Expression phiDirExpr =
                            (reverseDirection &&
                             (originRule.getRates().size() <= 1 || identicalDoubleArrhenius))
                                ? ast::Expression::binary("-", ast::Expression::number(1.0), phiArg)
                                : phiArg;

                        std::optional<ast::Expression> deltaGExpr;
                        for (const auto& ep : model_.getEnergyPatterns()) {
                            long long delta = 0;
                            for (const auto rIdx : rxn.getReactants()) {
                                delta -= static_cast<long long>(
                                    countEnergyPatternMatchesForOde(ep, network_.species.get(rIdx)));
                            }
                            for (const auto pIdx : rxn.getProducts()) {
                                delta += static_cast<long long>(
                                    countEnergyPatternMatchesForOde(ep, network_.species.get(pIdx)));
                            }
                            if (delta == 0) continue;
                            ast::Expression term = (delta == 1)
                                ? ep.getExpression()
                                : ast::Expression::binary(
                                      "*", ast::Expression::number(static_cast<double>(delta)),
                                      ep.getExpression());
                            if (!deltaGExpr.has_value()) {
                                deltaGExpr = std::move(term);
                            } else {
                                deltaGExpr = ast::Expression::binary(
                                    "+", std::move(*deltaGExpr), std::move(term));
                            }
                        }

                        const bool isDelayed = rxn.getDelayExpression().has_value();
                        const bool promoteDynamic =
                            !eventDependentParameterNames_.empty() &&
                            (hasRuntimeRateDependencies(phiDirExpr) ||
                             hasRuntimeRateDependencies(eaArg) ||
                             (prefArg.has_value() && hasRuntimeRateDependencies(*prefArg)) ||
                             (barrierExpr.has_value() && hasRuntimeRateDependencies(*barrierExpr)) ||
                             (deltaGExpr.has_value() && hasRuntimeRateDependencies(*deltaGExpr)) ||
                             (directedWorkExpr.has_value() && hasRuntimeRateDependencies(*directedWorkExpr)));
                        if (!promoteDynamic && !isDelayed) continue;

                        ast::Expression effectiveDg = deltaGExpr.has_value()
                            ? std::move(*deltaGExpr)
                            : ast::Expression::number(0.0);
                        if (directedWorkExpr.has_value()) {
                            effectiveDg = ast::Expression::binary(
                                "-", std::move(effectiveDg), *directedWorkExpr);
                        }
                        ast::Expression exponent = eaArg;
                        if (barrierExpr.has_value()) {
                            exponent = ast::Expression::binary(
                                "+", std::move(exponent), *barrierExpr);
                        }
                        exponent = ast::Expression::binary(
                            "+", std::move(exponent),
                            ast::Expression::binary(
                                "*", std::move(phiDirExpr), std::move(effectiveDg)));
                        ast::Expression rateExpr = ast::Expression::function(
                            "exp", {ast::Expression::unary("-", std::move(exponent))});
                        if (prefArg.has_value()) {
                            rateExpr = ast::Expression::binary(
                                "*", *prefArg, std::move(rateExpr));
                        }
                        if (promoteDynamic) {
                            perRxnDerivedRateFunctions[rxnIdx] = rateExpr;
                            perRxnDerivedRates.erase(rxnIdx);
                            perRxnDerivedRuntimeRateConstants.erase(rxnIdx);
                        }
                        if (isDelayed && perRxnSourceRateExprs.count(rxnIdx) == 0) {
                            perRxnSourceRateExprs[rxnIdx] = std::move(rateExpr);
                        }
                    }
                }
            }
        }
    }

    // Precompute lowercase function names once instead of allocating and
    // transforming them for every reaction/function pair.
    std::vector<std::string> lowerFuncNames;
    lowerFuncNames.reserve(model_.getFunctions().size());
    for (const auto& func : model_.getFunctions()) {
        std::string name = func.getName();
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        lowerFuncNames.push_back(std::move(name));
    }

    struct RuleRateKinds {
        bng::compile::RateLawKind forward = bng::compile::RateLawKind::Expression;
        std::optional<bng::compile::RateLawKind> reverse;
    };
    std::unordered_map<std::string, RuleRateKinds> typedRateKinds;
    std::unordered_set<std::string> rateRuleOriginNames;
    for (const auto& rule : model_.getReactionRules()) {
        if (!rule.getRates().empty()) {
            RuleRateKinds kinds;
            kinds.forward =
                bng::compile::CompiledRateLaw::compile(rule.getRates().front()).kind;
            if (rule.getRates().size() >= 2) {
                kinds.reverse =
                    bng::compile::CompiledRateLaw::compile(rule.getRates()[1]).kind;
            }
            typedRateKinds.emplace(rule.getRuleName(), kinds);
        }
        const auto& label = rule.getLabel();
        const auto& ruleName = rule.getRuleName();
        if (label.rfind("__rate_rule", 0) == 0 ||
            ruleName.rfind("__rate_rule", 0) == 0) {
            rateRuleOriginNames.insert(ruleName);
            if (!label.empty()) {
                rateRuleOriginNames.insert(label);
                if (label.back() == ':') {
                    rateRuleOriginNames.insert(label.substr(0, label.size() - 1));
                }
            }
        }
    }
    const auto typedRateKindForOrigin = [&](std::string origin)
        -> std::optional<bng::compile::RateLawKind> {
        if (const auto exact = typedRateKinds.find(origin);
            exact != typedRateKinds.end()) {
            return exact->second.forward;
        }
        bool isReverse = false;
        if (origin.rfind("_reverse__", 0) == 0) {
            isReverse = true;
            origin = origin.substr(std::string("_reverse__").size());
        } else if (origin.rfind("__reverse__", 0) == 0) {
            isReverse = true;
            origin = origin.substr(std::string("__reverse__").size());
        } else if (!origin.empty() && origin.front() == '_') {
            origin.erase(origin.begin());
        }
        if (origin.size() > std::string("_reverse").size() &&
            origin.rfind("_reverse") == origin.size() - std::string("_reverse").size()) {
            isReverse = true;
            origin.erase(origin.size() - std::string("_reverse").size());
        }
        const auto it = typedRateKinds.find(origin);
        if (it == typedRateKinds.end()) return std::nullopt;
        return isReverse ? it->second.reverse : std::optional<bng::compile::RateLawKind>(it->second.forward);
    };
    const auto totalRateForOrigin = [&](const std::string& origin) {
        // The total-rate decision belongs to the shared capability owner,
        // which also resolves the reverse direction of a rule; a consumer
        // that re-derives it from the rule name alone cannot see that
        // direction.
        return bng::compile::isTotalRateReaction(model_, origin);
    };

    std::string lowerRawRL;
    bool lowerRawRLPopulated = false;
    std::function<bool(const ast::Expression&, std::unordered_set<std::string>&)>
        expressionReadsTime;
    expressionReadsTime = [&](const ast::Expression& expression,
                              std::unordered_set<std::string>& visitedFunctions) {
        switch (expression.kind()) {
        case ast::ExpressionKind::Identifier: {
            const auto& name = expression.name();
            if (model_.getParameters().contains(name)) {
                return model_.getParameters().isTimeDependent(name);
            }
            return isClockSymbol(name);
        }
        case ast::ExpressionKind::Function: {
            const auto& name = expression.name();
            const auto& args = expression.args();
            if (isClockSymbol(name)) {
                return true;
            }
            // TFUN(name) uses the simulation clock. With an explicit counter,
            // only that counter determines time dependence; the table name is
            // metadata and must not be resolved as a model parameter.
            if (name == "TFUN" || name == "tfun") {
                if (args.size() == 1) {
                    return true;
                }
                return !args.empty() && expressionReadsTime(args.front(), visitedFunctions);
            }
            for (const auto& arg : args) {
                if (expressionReadsTime(arg, visitedFunctions)) {
                    return true;
                }
            }
            for (const auto& function : model_.getFunctions()) {
                if (function.getName() == name &&
                    visitedFunctions.insert(name).second &&
                    expressionReadsTime(function.getExpression(), visitedFunctions)) {
                    return true;
                }
            }
            return false;
        }
        case ast::ExpressionKind::TableFunction:
            if (expression.args().empty()) {
                return true;
            }
            for (const auto& arg : expression.args()) {
                if (expressionReadsTime(arg, visitedFunctions)) {
                    return true;
                }
            }
            return false;
        case ast::ExpressionKind::Unary:
        case ast::ExpressionKind::Binary:
            for (const auto& arg : expression.args()) {
                if (expressionReadsTime(arg, visitedFunctions)) {
                    return true;
                }
            }
            return false;
        case ast::ExpressionKind::ObservableRef: {
            // Imported .net rates are parsed without the typed lowering that
            // rewrites model-function references to Function nodes. Keep
            // walking their arguments and declarations so time dependence is
            // not lost at this representation boundary.
            for (const auto& arg : expression.args()) {
                if (expressionReadsTime(arg, visitedFunctions)) {
                    return true;
                }
            }
            for (const auto& function : model_.getFunctions()) {
                if (function.getName() == expression.name() &&
                    visitedFunctions.insert(expression.name()).second &&
                    expressionReadsTime(function.getExpression(), visitedFunctions)) {
                    return true;
                }
            }
            return false;
        }
        case ast::ExpressionKind::Number:
            return false;
        }
        return false;
    };
    std::size_t rxnIndex = 0;
    for (const auto& rxn : network_.reactions.all()) {
        lowerRawRLPopulated = false;
        CompiledReaction crxn;
        crxn.reactantIndices = rxn.getReactants();
        crxn.productIndices = rxn.getProducts();
        crxn.statFactor = rxn.getFactor();
        crxn.delay = rxn.getDelayExpression()
            ? delayedTime(*rxn.getDelayExpression(), model_) : 0.0;
        crxn.nonConsuming = rxn.isNonConsuming();
        // The rule-level TotalRate decision is kept apart from the
        // per-reaction flag.  A special rate law reuses that flag to mean
        // "this rate is already a complete flux", and that reuse must not
        // hide the rule's TotalRate modifier from the statistical-factor
        // decision made further down.
        const bool ruleIsTotalRate = totalRateForOrigin(rxn.getOriginRuleName());
        crxn.isAbsoluteFlux = bng::compile::isAbsoluteFluxReaction(model_, rxn);
        const bool ruleIsAbsoluteFlux = crxn.isAbsoluteFlux;
        crxn.isTotalRate = ruleIsTotalRate || crxn.isAbsoluteFlux;
        const bool suppressUnitConv =
            crxn.isTotalRate ||
            bng::compile::suppressesCompartmentUnitConversion(model_, rxn);

        // TotalRate omits the reaction-center symmetry factor and compartment
        // unit conversion (matching NetWriter and test_engine_network_factor_agreement).
        // Finite-network authored BNGL laws still receive reactant counts below;
        // only separately marked Atomizer absolute fluxes omit reactant counts too.
        const auto& originRuleName = rxn.getOriginRuleName();
        const auto resolvedOrigin = bng::compile::resolveOriginRule(originRuleName).name;
        crxn.isRateRuleChannel =
            crxn.isAbsoluteFlux &&
            (originRuleName.rfind("__rate_rule", 0) == 0 ||
             resolvedOrigin.rfind("__rate_rule", 0) == 0 ||
             rateRuleOriginNames.count(originRuleName) > 0 ||
             rateRuleOriginNames.count(resolvedOrigin) > 0);

        // Fast path: If NetWriter pre-computed a per-reaction derived rate parameter
        // (local functions with %x:: scope prefix or energy patterns), use it directly.
        // The derived value is the raw rate (e.g. exp(-(Ea0 + phi*DG/RT))), so we
        // still need to apply unit conversion (for bimolecular reactions in
        // compartments) and the statistical factor, matching what Perl writes in
        // the .net reactions section.
        {
            auto runtimeConstantIt =
                perRxnDerivedRuntimeRateConstants.find(rxnIndex);
            if (runtimeConstantIt != perRxnDerivedRuntimeRateConstants.end()) {
                const auto uc = suppressUnitConv
                    ? UnitConversionResult{}
                    : computeUnitConversionForRxn(rxn);
                if (uc.dynamicFactorExpr.has_value()) {
                    crxn.functionalRateExpr = applyUnitAndStatToExpr(
                        ast::Expression::number(runtimeConstantIt->second), rxn,
                        suppressUnitConv, crxn.isTotalRate);
                    crxn.compiledRateLaw = bng::compile::CompiledRateLaw::compile(
                        *crxn.functionalRateExpr, rateSymbols);
                    crxn.rateConstant = 0.0;
                    crxn.isFunctional = true;
                    std::unordered_set<std::string> visitedFunctions;
                    crxn.isTimeDependent = expressionReadsTime(
                        *crxn.functionalRateExpr, visitedFunctions);
                    hasFunctionalRates_ = true;
                    compiledRxns_.push_back(crxn);
                    ++rxnIndex;
                    continue;
                }
                double rate = runtimeConstantIt->second;
                if (!suppressUnitConv && uc.staticFactor.has_value()) {
                    rate *= *uc.staticFactor;
                }
                if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) {
                    rate *= rxn.getFactor();
                }
                crxn.rateConstant = rate;
                crxn.isFunctional = false;
                crxn.isTimeDependent = false;
                if (const auto srcIt = perRxnSourceRateExprs.find(rxnIndex);
                    srcIt != perRxnSourceRateExprs.end()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        srcIt->second, rxn, suppressUnitConv, crxn.isTotalRate,
                        rxn.getDelayExpression().has_value());
                }
                compiledRxns_.push_back(crxn);
                ++rxnIndex;
                continue;
            }
            auto functionIt = perRxnDerivedRateFunctions.find(rxnIndex);
            if (functionIt != perRxnDerivedRateFunctions.end()) {
                auto rateExpression = applyUnitAndStatToExpr(
                    functionIt->second, rxn, suppressUnitConv, crxn.isTotalRate);
                if (rxn.getDelayExpression().has_value()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        functionIt->second, rxn, suppressUnitConv, crxn.isTotalRate,
                        /*historicalVolumeRefs=*/true);
                }
                crxn.functionalRateExpr = std::move(rateExpression);
                crxn.compiledRateLaw = bng::compile::CompiledRateLaw::compile(
                    *crxn.functionalRateExpr, rateSymbols);
                crxn.rateConstant = 0.0;
                crxn.isFunctional = true;
                std::unordered_set<std::string> visitedFunctions;
                crxn.isTimeDependent = expressionReadsTime(
                    *crxn.functionalRateExpr, visitedFunctions);
                hasFunctionalRates_ = true;
                compiledRxns_.push_back(crxn);
                ++rxnIndex;
                continue;
            }
            auto drIt = perRxnDerivedRates.find(rxnIndex);
            if (drIt != perRxnDerivedRates.end()) {
                const auto uc = suppressUnitConv
                    ? UnitConversionResult{}
                    : computeUnitConversionForRxn(rxn);
                if (uc.dynamicFactorExpr.has_value()) {
                    crxn.functionalRateExpr = applyUnitAndStatToExpr(
                        ast::Expression::number(drIt->second.second), rxn,
                        suppressUnitConv, crxn.isTotalRate);
                    crxn.compiledRateLaw = bng::compile::CompiledRateLaw::compile(
                        *crxn.functionalRateExpr, rateSymbols);
                    crxn.rateConstant = 0.0;
                    crxn.isFunctional = true;
                    std::unordered_set<std::string> visitedFunctions;
                    crxn.isTimeDependent = expressionReadsTime(
                        *crxn.functionalRateExpr, visitedFunctions);
                    hasFunctionalRates_ = true;
                    compiledRxns_.push_back(crxn);
                    ++rxnIndex;
                    continue;
                }
                double rate = drIt->second.second;  // numeric value
                if (!suppressUnitConv && uc.staticFactor.has_value()) {
                    rate *= *uc.staticFactor;
                }
                if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) {
                    rate *= rxn.getFactor();
                }
                crxn.rateConstant = rate;
                crxn.isFunctional = false;
                if (const auto srcIt = perRxnSourceRateExprs.find(rxnIndex);
                    srcIt != perRxnSourceRateExprs.end()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        srcIt->second, rxn, suppressUnitConv, crxn.isTotalRate,
                        rxn.getDelayExpression().has_value());
                }
                compiledRxns_.push_back(crxn);
                ++rxnIndex;
                continue;
            }
        }

        // Build the complete rate string that NetWriter writes to .net file
        // Format: [unitConvFactor*][statFactor*]derivedParam OR [statFactor*]rawRate
        std::ostringstream rateStrBuilder;
        // This text is parsed back into the executable rate expression. The
        // stream default of six digits changes nonterminating volume factors.
        rateStrBuilder << std::setprecision(std::numeric_limits<double>::max_digits10);
        bool foundDerived = false;

        if (!originRuleName.empty()) {
            // Check if this is an Arrhenius rate with a derived parameter
            const bool isReverse = originRuleName.rfind("_reverse__", 0) == 0;
            std::string ruleBase = isReverse
                ? originRuleName.substr(std::string("_reverse__").size())
                : originRuleName;

            // Remove leading underscore if present
            if (!ruleBase.empty() && ruleBase[0] == '_' && ruleBase != "_reverse") {
                ruleBase = ruleBase.substr(1);
            }

            const std::string derivedParamName = isReverse
                ? ("__reverse__" + ruleBase + "_local1")
                : ("__" + ruleBase + "_local1");

            // Also try alternative naming: {ruleName}Rate_{rxnIndex} (energy pattern format)
            const std::string rxnLabel = rxn.getLabel();
            // Extract reaction index from label (e.g., "R1|..." -> look for "R1Rate_1")
            std::string altDerivedName;
            {
                // Try: ruleBase + "Rate_" + "1" (per-species index, usually 1 for single-species)
                std::string altBase = ruleBase;
                if (altBase.front() == '_') altBase = altBase.substr(1);
                altDerivedName = altBase + "Rate_1";
                // Also try reverse: "R1rRate_1" for reverse rules
                if (isReverse) {
                    altDerivedName = altBase + "rRate_1";
                }
            }

            // Check if any derived parameter exists
            try {
                paramResolver(derivedParamName);
                foundDerived = true;

                // Build rate string with unit conversion and derived param
                // This matches what NetWriter writes: unitFactor*statFactor*derivedParam
                if (!suppressUnitConv) {
                    const auto unitFactor = bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
                    if (unitFactor.has_value()) rateStrBuilder << *unitFactor << "*";
                }
                if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) {
                    rateStrBuilder << rxn.getFactor() << "*";
                }
                rateStrBuilder << derivedParamName;
            } catch (const std::exception& e) {
                // Try alternative name format (energy pattern derived params)
                try {
                    paramResolver(altDerivedName);
                    foundDerived = true;
                    const auto unitFactor2 = suppressUnitConv
                        ? std::optional<double>{}
                        : bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
                    // Reset and rebuild with alternative name
                    rateStrBuilder.str("");
                    rateStrBuilder.clear();
                    if (unitFactor2.has_value()) {
                        rateStrBuilder << *unitFactor2 << "*";
                    }
                    if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) {
                        rateStrBuilder << rxn.getFactor() << "*";
                    }
                    rateStrBuilder << altDerivedName;
                } catch (const std::exception&) {
                    // Also try the rate string from .net directly (it may already be the param name)
                    // The .net writes "R1Rate_1" but the Rxn has "Arrhenius(phi,Ea_AB)"
                    // Check all model parameters for one matching the reaction's origin rule
                    const auto rateNameSeparator = altDerivedName.rfind('_');
                    // Rule labels such as R1 can occur inside unrelated
                    // parameters (for example proAUR1_degradation_rate).
                    // Keep the legacy fallback anchored to the NetWriter
                    // derived-rate prefix.
                    const std::string derivedRatePrefix =
                        rateNameSeparator == std::string::npos
                            ? std::string{}
                            : altDerivedName.substr(0, rateNameSeparator + 1);
                    for (const auto& param : model_.getParameters().all()) {
                        const auto& pname = param.getName();
                        if (derivedRatePrefix.empty() ||
                            pname.compare(0, derivedRatePrefix.size(), derivedRatePrefix) != 0) {
                            continue;
                        }
                        if (pname.find("Rate") != std::string::npos ||
                            pname.find("rate") != std::string::npos) {
                            try {
                                paramResolver(pname);
                                foundDerived = true;
                                rateStrBuilder.str("");
                                rateStrBuilder.clear();
                                const auto uf = suppressUnitConv
                                    ? std::optional<double>{}
                                    : bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
                                if (uf.has_value()) rateStrBuilder << *uf << "*";
                                if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) rateStrBuilder << rxn.getFactor() << "*";
                                rateStrBuilder << pname;
                                break;
                            } catch (...) {}
                        }
                    }
                    if (!foundDerived) foundDerived = false;
                }
            }
        }

        if (!foundDerived) {
            // No derived parameter — apply volume scaling factor (Bug 3 fix)
            if (!suppressUnitConv) {
                const auto unitFactor = bng::io::NetWriter::computeUnitConversionFactor(rxn, model_, network_);
                if (unitFactor.has_value()) rateStrBuilder << *unitFactor << "*";
            }
            if (!crxn.isTotalRate && std::abs(rxn.getFactor() - 1.0) >= 1e-9) {
                rateStrBuilder << rxn.getFactor() << "*";
            }
            rateStrBuilder << rxn.getRateLaw();
        }

        std::string rateStr = rateStrBuilder.str();
        const std::string rawRateLaw = rxn.getRateLaw();

        // Extract optional leading numeric multiplier(s) (e.g. "0.125*Sat k1 k2"
        // emitted by NetWriter for compartment/symmetry-scaled special rate laws).
        double leadingFactor = 1.0;
        std::string effectiveRawRateLaw = rawRateLaw;
        {
            std::string work = rawRateLaw;
            auto ws = work.find_first_not_of(" \t\r\n");
            if (ws != std::string::npos) work = work.substr(ws);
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
                std::string wLower = work;
                std::transform(wLower.begin(), wLower.end(), wLower.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                auto isWordPrefixLocal = [](const std::string& str, const std::string& kw) {
                    if (str.rfind(kw, 0) != 0) return false;
                    if (str.size() == kw.size()) return true;
                    char nextC = str[kw.size()];
                    return nextC == ' ' || nextC == '\t' || nextC == '\r' || nextC == '\n' || nextC == '(';
                };
                if (isWordPrefixLocal(wLower, "sat") ||
                    isWordPrefixLocal(wLower, "mm") ||
                    isWordPrefixLocal(wLower, "hill")) {
                    leadingFactor = accum;
                    effectiveRawRateLaw = std::move(work);
                }
            }
        }

        const auto registerHillSubstrateRoots = [&](const ast::Expression& sRef) -> std::optional<std::size_t> {
            const auto addRootSpecies = [&](std::size_t sp) {
                if (sp >= nSpecies_ || fixedSpecies_[sp]) return;
                if (std::find(hillSubstrateSpeciesRoots_.begin(),
                              hillSubstrateSpeciesRoots_.end(),
                              sp) == hillSubstrateSpeciesRoots_.end()) {
                    hillSubstrateSpeciesRoots_.push_back(sp);
                }
            };
            std::optional<std::size_t> directSubstrateSpecies;
            if (sRef.kind() == ast::ExpressionKind::Identifier) {
                constexpr std::string_view kPrefix = "__substrate_";
                const std::string& name = sRef.name();
                if (name.rfind(kPrefix, 0) == 0) {
                    const std::size_t endPos = name.find('_', kPrefix.size());
                    try {
                        const std::size_t sp = std::stoull(
                            name.substr(kPrefix.size(),
                                        endPos == std::string::npos
                                            ? std::string::npos
                                            : endPos - kPrefix.size()));
                        if (sp < nSpecies_ && !fixedSpecies_[sp]) {
                            directSubstrateSpecies = sp;
                            addRootSpecies(sp);
                        }
                    } catch (...) {
                    }
                }
            }
            for (const std::size_t sp : crxn.reactantIndices) {
                const auto rCount = std::count(
                    crxn.reactantIndices.begin(), crxn.reactantIndices.end(), sp);
                const auto pCount = std::count(
                    crxn.productIndices.begin(), crxn.productIndices.end(), sp);
                if (rCount > pCount) {
                    addRootSpecies(sp);
                }
            }
            return directSubstrateSpecies;
        };
        const auto buildHillExpr = [&](const ast::Expression& vmaxExpr,
                                       const ast::Expression& khExpr,
                                       const ast::Expression& nExpr,
                                       const ast::Expression& sRef) {
            auto rawHill = ast::Expression::function(
                "Hill", {vmaxExpr, khExpr, nExpr, sRef});
            // For Hill exponents n >= 1, Vmax * S^n / (Kh^n + S^n) is already C^1
            // continuous at S = 0 (evaluating to 0 for S <= 0), so no root-latched
            // exhaustion guard is needed and re-synthesis from S = 0 stays exact
            // independent of n_steps in both CVODE and IDA.
            bool staticSmoothAtZero = false;
            if (!hasRuntimeRateDependencies(nExpr)) {
                try {
                    const double nVal = nExpr.evaluate(paramResolver);
                    if (std::isfinite(nVal) && nVal >= 1.0) {
                        staticSmoothAtZero = true;
                    }
                } catch (...) {}
            }
            if (staticSmoothAtZero) {
                return rawHill;
            }
            const auto directSp = registerHillSubstrateRoots(sRef);
            if (directSp.has_value()) {
                // Keep exact Hill(Vmax, Kh, n, S) for all S > 0, and extend
                // continuously across S = 0 only while the substrate is active
                // during CVODE/IDA trial steps so BDF Newton does not oscillate
                // before root localization latches __hill_active_N to 0 at S = 0.
                auto activeRef = ast::Expression::identifier(
                    "__hill_active_" + std::to_string(*directSp));
                auto limitAtZero = ast::Expression::function(
                    "if", {ast::Expression::binary("<", nExpr, ast::Expression::number(0.0)),
                           vmaxExpr,
                           ast::Expression::function(
                               "if", {ast::Expression::binary("==", nExpr, ast::Expression::number(0.0)),
                                      ast::Expression::binary("*", ast::Expression::number(0.5), vmaxExpr),
                                      ast::Expression::number(0.0)})});
                auto smoothAtRoot = ast::Expression::function(
                    "if", {ast::Expression::binary(">", sRef, ast::Expression::number(0.0)),
                           std::move(rawHill),
                           std::move(limitAtZero)});
                return ast::Expression::function(
                    "if", {std::move(activeRef),
                           std::move(smoothAtRoot),
                           ast::Expression::number(0.0)});
            }
            return rawHill;
        };

        // --- Detect Sat/MM/Hill rate law types ---
        // Format in .net: "Sat kcat Km" or "MM kcat Km" or "Hill Vmax Kh n"
        // Prefer the reaction's own parsed rateExpression when available so
        // forward and reverse directions of reversible rules never bleed their
        // rate law kinds into each other.
        bool isSatMMHill = false;
        bool isMM = false;  // True when rate law is MM (Michaelis-Menten), not Sat
        bool isHill = false;  // True only for the Hill law; Sat/MM must never take the Hill path
        std::size_t kwLen = 0;
        std::optional<bng::compile::RateLawKind> typedKind;
        if (rxn.getRateExpression().has_value()) {
            typedKind = bng::compile::CompiledRateLaw::compile(*rxn.getRateExpression()).kind;
        } else {
            typedKind = typedRateKindForOrigin(originRuleName);
        }
        if (typedKind.has_value()) {
            switch (*typedKind) {
            case bng::compile::RateLawKind::Saturation:
                isSatMMHill = true;
                kwLen = 3;
                break;
            case bng::compile::RateLawKind::MichaelisMenten:
                isSatMMHill = true;
                isMM = true;
                kwLen = 2;
                break;
            case bng::compile::RateLawKind::Hill:
                isSatMMHill = true;
                isHill = true;
                kwLen = 4;
                break;
            default:
                break;
            }
        } else {
            std::string rlLower = effectiveRawRateLaw;
            std::transform(rlLower.begin(), rlLower.end(), rlLower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            // Trim leading whitespace
            auto start = rlLower.find_first_not_of(" \t\r\n");
            if (start != std::string::npos) rlLower = rlLower.substr(start);

            auto isWordPrefix = [](const std::string& str, const std::string& kw) {
                if (str.rfind(kw, 0) != 0) return false;
                if (str.size() == kw.size()) return true;
                char nextC = str[kw.size()];
                return nextC == ' ' || nextC == '\t' || nextC == '\r' || nextC == '\n' || nextC == '(';
            };

            if (isWordPrefix(rlLower, "sat")) {
                isSatMMHill = true;
                kwLen = 3;
            } else if (isWordPrefix(rlLower, "mm")) {
                isSatMMHill = true;
                isMM = true;
                kwLen = 2;
            } else if (isWordPrefix(rlLower, "hill")) {
                isSatMMHill = true;
                isHill = true;
                kwLen = 4;
            }
        }

        if (isSatMMHill) {
            // Extract argument expressions from the parsed AST when available,
            // preserving numeric literals, parameter expressions (e.g. 2*kcat,
            // Km/2), and nested calls. Fall back to parsing .net space-separated
            // syntax ("Sat kcat Km") when rxn.getRateExpression() is absent.
            std::vector<ast::Expression> argExprs;
            auto matchesKeyword = [&](const std::string& fnName) {
                std::string lo = fnName;
                std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if (isHill) return lo == "hill";
                if (isMM) return lo == "mm";
                return lo == "sat";
            };
            if (rxn.getRateExpression().has_value() &&
                rxn.getRateExpression()->kind() == ast::ExpressionKind::Function &&
                matchesKeyword(rxn.getRateExpression()->name())) {
                argExprs = rxn.getRateExpression()->args();
            } else {
                bool parsedCall = false;
                try {
                    const auto parsed = parser::parseExpression(effectiveRawRateLaw);
                    if (parsed.kind() == ast::ExpressionKind::Function &&
                        matchesKeyword(parsed.name())) {
                        argExprs = parsed.args();
                        parsedCall = true;
                    }
                } catch (...) {}

                if (!parsedCall) {
                    auto parseArgToken = [](const std::string& text) -> ast::Expression {
                        try {
                            return parser::parseExpression(text);
                        } catch (...) {
                            char* end = nullptr;
                            const double value = std::strtod(text.c_str(), &end);
                            if (end != text.c_str() && end != nullptr && *end == '\0') {
                                return ast::Expression::number(value);
                            }
                            return ast::Expression::identifier(text);
                        }
                    };

                    std::string cleaned = effectiveRawRateLaw;
                    auto startP = cleaned.find_first_not_of(" \t\r\n");
                    if (startP != std::string::npos) cleaned = cleaned.substr(startP);
                    else cleaned.clear();
                    auto endP = cleaned.find_last_not_of(" \t\r\n");
                    if (endP != std::string::npos) cleaned = cleaned.substr(0, endP + 1);

                    if (cleaned.size() >= kwLen) {
                        cleaned = cleaned.substr(kwLen);
                    } else {
                        cleaned.clear();
                    }

                    startP = cleaned.find_first_not_of(" \t\r\n");
                    if (startP != std::string::npos) cleaned = cleaned.substr(startP);
                    else cleaned.clear();

                    auto isSingleWrappedParen = [](const std::string& s) {
                        if (s.size() < 2 || s.front() != '(' || s.back() != ')') return false;
                        int d = 0;
                        for (std::size_t i = 0; i < s.size(); ++i) {
                            if (s[i] == '(') ++d;
                            else if (s[i] == ')') {
                                --d;
                                if (d == 0 && i + 1 < s.size()) return false;
                            }
                        }
                        return d == 0;
                    };

                    if (isSingleWrappedParen(cleaned)) {
                        cleaned = cleaned.substr(1, cleaned.size() - 2);
                        // Split top-level commas respecting nested parentheses.
                        int depth = 0;
                        std::size_t segStart = 0;
                        for (std::size_t ci = 0; ci <= cleaned.size(); ++ci) {
                            if (ci < cleaned.size()) {
                                if (cleaned[ci] == '(') ++depth;
                                else if (cleaned[ci] == ')' && depth > 0) --depth;
                            }
                            if (ci == cleaned.size() || (cleaned[ci] == ',' && depth == 0)) {
                                std::string tok = cleaned.substr(segStart, ci - segStart);
                                auto f = tok.find_first_not_of(" \t\r\n");
                                if (f != std::string::npos) {
                                    tok.erase(0, f);
                                    tok.erase(tok.find_last_not_of(" \t\r\n") + 1);
                                    argExprs.push_back(parseArgToken(tok));
                                }
                                segStart = ci + 1;
                            }
                        }
                    } else {
                        // Split space-separated .net arguments at parenthesis depth 0 so
                        // compound parenthesized args like "(k1 + k2) (K1 + K2)" stay intact.
                        std::size_t pos = 0;
                        const std::size_t len = cleaned.size();
                        while (pos < len) {
                            while (pos < len && std::isspace(static_cast<unsigned char>(cleaned[pos])) != 0) ++pos;
                            if (pos >= len) break;
                            const std::size_t start = pos;
                            int depth = 0;
                            while (pos < len) {
                                if (cleaned[pos] == '(') ++depth;
                                else if (cleaned[pos] == ')' && depth > 0) --depth;
                                else if (depth == 0 && std::isspace(static_cast<unsigned char>(cleaned[pos])) != 0) break;
                                ++pos;
                            }
                            argExprs.push_back(parseArgToken(cleaned.substr(start, pos - start)));
                        }
                    }
                }
            }

            const bool canExpand =
                !crxn.reactantIndices.empty() ||
                (!isMM && !isHill && argExprs.size() == 1) ||
                (isMM && argExprs.size() >= 3) ||
                (isHill && argExprs.size() >= 4);

            if (canExpand && !argExprs.empty()) {
                // Expand Sat/MM/Hill to functional rate with implicit substrate
                // Sat(k): rate = statFactor * k (zeroth order, canonical BNG2)
                // Sat(k, K1, ..., KN): rate = statFactor * k * prod(R_i) / prod_{i=1..N}(K_i + R_i)
                // MM(kcat, Km): self-consistent MM quadratic for 2 reactants
                // Hill(Vmax, Kh, n): rate = statFactor * (S > 0 ? Vmax*S^n/(Kh^n+S^n) : 0) * prod_{i>=1} R_i
                crxn.isFunctional = true;
                crxn.isTotalRate = true;  // Don't multiply by reactant conc again
                crxn.isAbsoluteFlux = true;
                hasFunctionalRates_ = true;

                const auto plainReactantRef = [&crxn](std::size_t position) {
                    return ast::Expression::identifier(
                        "__substrate_" + std::to_string(crxn.reactantIndices[position]));
                };

                // The reference to the reactant at `position` of the reaction's
                // reactant list.
                //
                // A repeated identical reactant does not contribute the plain
                // population: it contributes the number of *distinct* reactant
                // pairs, `population - offset`, exactly as canonical BioNetGen
                // 2.9.3's discrete branch does (`bng2/Network3/src/network.cpp`,
                // `rxn_rate`: a repeated reactant is multiplied by `X - n`).  The
                // offset travels with the reference, so the deterministic and the
                // stochastic evaluations can read the same expression and still
                // use the convention their own law calls for: the deterministic
                // path resolves the reference to the plain population, the
                // stochastic path to `population - offset`.
                const auto reactantReference = [&crxn](std::size_t position) {
                    const std::size_t species = crxn.reactantIndices[position];
                    const std::size_t offset =
                        identicalReactantOffset(crxn.reactantIndices, position);
                    if (offset == 0) {
                        return ast::Expression::identifier(
                            "__substrate_" + std::to_string(species));
                    }
                    return ast::Expression::identifier(
                        "__substrate_" + std::to_string(species) + "_off" +
                        std::to_string(offset));
                };

                ast::Expression baseExpr = ast::Expression::number(0.0);
                bool builtBaseExpr = false;

                if (isHill && argExprs.size() >= 2) {
                    const ast::Expression& nExpr =
                        (argExprs.size() >= 3) ? argExprs[2] : ast::Expression::number(1.0);
                    const bool explicitSubstrate = (argExprs.size() >= 4);
                    const ast::Expression sRef =
                        explicitSubstrate ? argExprs[3] : plainReactantRef(0);
                    baseExpr = buildHillExpr(argExprs[0], argExprs[1], nExpr, sRef);
                    if (!explicitSubstrate) {
                        for (std::size_t ri = 1; ri < crxn.reactantIndices.size(); ++ri) {
                            baseExpr = ast::Expression::binary(
                                "*", std::move(baseExpr), reactantReference(ri));
                        }
                    }
                    builtBaseExpr = true;
                } else if (isMM && argExprs.size() >= 4) {
                    // Explicit 4-argument MM(kcat, Km, St, Et): complete flux
                    // with both substrate and enzyme supplied explicitly.
                    baseExpr = ast::Expression::function(
                        "MM", {argExprs[0], argExprs[1], argExprs[2], argExprs[3]});
                    builtBaseExpr = true;
                } else if (isMM && argExprs.size() >= 3) {
                    // MM(Vmax, Km, S) with a named substrate: complete saturating
                    // flux using the 3-argument MM builtin.
                    baseExpr = ast::Expression::function(
                        "MM", {argExprs[0], argExprs[1], argExprs[2]});
                    builtBaseExpr = true;
                } else if (isMM && argExprs.size() >= 2 && crxn.reactantIndices.size() >= 2) {
                    for (std::size_t ri = 1; ri < crxn.reactantIndices.size(); ++ri) {
                        if (crxn.reactantIndices[0] == crxn.reactantIndices[ri]) {
                            throw std::runtime_error(
                                "MM(kcat,Km) with identical substrate and enzyme "
                                "reactants is unsupported; canonical BioNetGen "
                                "rejects this rate-law configuration");
                        }
                    }
                    // MM(kcat, Km) with >= 2 reactants: self-consistent Michaelis-Menten
                    // Use 4-arg MM(kcat, Km, St, Et) with Et = sum_{i>=1} R_i.
                    ast::Expression etExpr = plainReactantRef(1);
                    for (std::size_t ri = 2; ri < crxn.reactantIndices.size(); ++ri) {
                        etExpr = ast::Expression::binary(
                            "+", std::move(etExpr), plainReactantRef(ri));
                    }
                    baseExpr = ast::Expression::function(
                        "MM", {argExprs[0], argExprs[1],
                               plainReactantRef(0), std::move(etExpr)});
                    builtBaseExpr = true;
                } else if (isMM && argExprs.size() >= 2) {
                    // MM(kcat, Km) with single reactant: preserve 3-arg MM builtin
                    // so Km == 0 and S <= 0 exhaustion guards apply uniformly.
                    baseExpr = ast::Expression::function(
                        "MM", {argExprs[0], argExprs[1], plainReactantRef(0)});
                    builtBaseExpr = true;
                } else if (!isHill && !isMM) {
                    if (argExprs.size() == 1) {
                        // 1-arg Sat(k): zeroth-order constant rate (canonical BNG2)
                        baseExpr = argExprs[0];
                        builtBaseExpr = true;
                    } else {
                        // Multi-constant Sat(k, K1, K2, ..., KN):
                        // rate = k * prod_{i=0..M-1}(R_i - offset_i) / prod_{i=0..nDenom-1}(K_{i+1} + R_i)
                        // where nDenom = min(argExprs.size() - 1, reactantIndices.size()).
                        // (For a 1-reactant rule with 3 args like Sat(Vmax, Km, n),
                        // nDenom = 1 preserves Sat(Vmax, Km, R_0).)
                        const std::size_t nDenom =
                            std::min(argExprs.size() - 1, crxn.reactantIndices.size());
                        baseExpr = ast::Expression::function(
                            "Sat", {argExprs[0], argExprs[1], plainReactantRef(0)});
                        for (std::size_t ri = 1; ri < nDenom; ++ri) {
                            auto denom = ast::Expression::binary(
                                "+", argExprs[ri + 1], plainReactantRef(ri));
                            auto satTerm = ast::Expression::function(
                                "if",
                                {ast::Expression::binary(
                                     "!=", denom, ast::Expression::number(0.0)),
                                 ast::Expression::binary("/", reactantReference(ri), denom),
                                 ast::Expression::number(0.0)});
                            baseExpr = ast::Expression::binary(
                                "*", std::move(baseExpr), std::move(satTerm));
                        }
                        for (std::size_t ri = nDenom; ri < crxn.reactantIndices.size(); ++ri) {
                            baseExpr = ast::Expression::binary(
                                "*", std::move(baseExpr), reactantReference(ri));
                        }
                        builtBaseExpr = true;
                    }
                }

                if (builtBaseExpr) {
                    if (leadingFactor != 1.0) {
                        baseExpr = ast::Expression::binary(
                            "*", ast::Expression::number(leadingFactor),
                            std::move(baseExpr));
                    }
                    // A special rate law is a complete flux: the engine does not
                    // multiply it by the reactant concentrations.  It does carry
                    // the rule's statistical factor and the compartment-volume
                    // conversion, because canonical Perl BNG2 2.9.3 writes both
                    // as a prefix on the rate law for every rate law type
                    // (RateLaw::toString in RateLaw.pm).
                    //
                    // Authored TotalRate keeps the coefficient as written:
                    // canonical BioNetGen forces the statistical factor to one
                    // (Rxn.pm) and omits its unit conversion.
                    if (rxn.getDelayExpression().has_value()) {
                        crxn.sourceRateExpr = applyUnitAndStatToExpr(
                            baseExpr, rxn, suppressUnitConv,
                            ruleIsTotalRate || ruleIsAbsoluteFlux,
                            /*historicalVolumeRefs=*/true);
                    }
                    baseExpr = applyUnitAndStatToExpr(
                        std::move(baseExpr), rxn, suppressUnitConv,
                        ruleIsTotalRate || ruleIsAbsoluteFlux);
                    crxn.functionalRateExpr = std::move(baseExpr);
                }
            }
        }

        if (!crxn.isFunctional) {
            std::optional<ast::Expression> candidateRateExpr;
            if (rxn.getRateExpression().has_value()) {
                candidateRateExpr = *rxn.getRateExpression();
            } else {
                try {
                    candidateRateExpr = parser::parseExpression(rawRateLaw);
                } catch (...) {}
            }
            if (candidateRateExpr.has_value()) {
                const ast::Expression expandedRate =
                    functionEvaluator_.expandFunctions(*candidateRateExpr);
                if (containsImplicitSaturatingMacro(expandedRate, crxn.reactantIndices)) {
                    const auto plainReactantRef = [&crxn](std::size_t position) {
                        return ast::Expression::identifier(
                            "__substrate_" + std::to_string(crxn.reactantIndices[position]));
                    };
                    const auto reactantReference = [&crxn](std::size_t position) {
                        const std::size_t species = crxn.reactantIndices[position];
                        const std::size_t offset =
                            identicalReactantOffset(crxn.reactantIndices, position);
                        if (offset == 0) {
                            return ast::Expression::identifier(
                                "__substrate_" + std::to_string(species));
                        }
                        return ast::Expression::identifier(
                            "__substrate_" + std::to_string(species) + "_off" +
                            std::to_string(offset));
                    };
                    const auto multiplyByReactants = [&](ast::Expression expr) {
                        for (std::size_t ri = 0; ri < crxn.reactantIndices.size(); ++ri) {
                            expr = ast::Expression::binary(
                                "*", std::move(expr), reactantReference(ri));
                        }
                        return expr;
                    };
                    const auto expandImplicitMacro = [&](const ast::Expression& macroExpr,
                                                         bool& consumedReactants) -> std::optional<ast::Expression> {
                        if (!isImplicitSaturatingMacro(macroExpr, crxn.reactantIndices)) {
                            return std::nullopt;
                        }
                        const std::string lower = toLowerAscii(macroExpr.name());
                        const auto& argExprs = macroExpr.args();
                        if (lower == "sat") {
                            consumedReactants = true;
                            if (argExprs.size() == 1) {
                                return argExprs[0];
                            }
                            const std::size_t nDenom =
                                std::min(argExprs.size() - 1, crxn.reactantIndices.size());
                            ast::Expression res = ast::Expression::function(
                                "Sat", {argExprs[0], argExprs[1], plainReactantRef(0)});
                            for (std::size_t ri = 1; ri < nDenom; ++ri) {
                                auto denom = ast::Expression::binary(
                                    "+", argExprs[ri + 1], plainReactantRef(ri));
                                auto satTerm = ast::Expression::function(
                                    "if",
                                    {ast::Expression::binary(
                                         "!=", denom, ast::Expression::number(0.0)),
                                     ast::Expression::binary("/", reactantReference(ri), denom),
                                     ast::Expression::number(0.0)});
                                res = ast::Expression::binary(
                                    "*", std::move(res), std::move(satTerm));
                            }
                            for (std::size_t ri = nDenom; ri < crxn.reactantIndices.size(); ++ri) {
                                res = ast::Expression::binary(
                                    "*", std::move(res), reactantReference(ri));
                            }
                            return res;
                        }
                        if (lower == "mm") {
                            consumedReactants = true;
                            if (crxn.reactantIndices.size() >= 2) {
                                for (std::size_t ri = 1; ri < crxn.reactantIndices.size(); ++ri) {
                                    if (crxn.reactantIndices[0] == crxn.reactantIndices[ri]) {
                                        throw std::runtime_error(
                                            "MM(kcat,Km) with identical substrate and enzyme "
                                            "reactants is unsupported; canonical BioNetGen "
                                            "rejects this rate-law configuration");
                                    }
                                }
                                ast::Expression etExpr = plainReactantRef(1);
                                for (std::size_t ri = 2; ri < crxn.reactantIndices.size(); ++ri) {
                                    etExpr = ast::Expression::binary(
                                        "+", std::move(etExpr), plainReactantRef(ri));
                                }
                                return ast::Expression::function(
                                    "MM", {argExprs[0], argExprs[1],
                                           plainReactantRef(0), std::move(etExpr)});
                            }
                            return ast::Expression::function(
                                "Sat", {argExprs[0], argExprs[1], plainReactantRef(0)});
                        }
                        if (lower == "hill") {
                            consumedReactants = true;
                            const ast::Expression& nExpr =
                                (argExprs.size() >= 3) ? argExprs[2] : ast::Expression::number(1.0);
                            const ast::Expression sRef = plainReactantRef(0);
                            ast::Expression res = buildHillExpr(
                                argExprs[0], argExprs[1], nExpr, sRef);
                            for (std::size_t ri = 1; ri < crxn.reactantIndices.size(); ++ri) {
                                res = ast::Expression::binary(
                                    "*", std::move(res), reactantReference(ri));
                            }
                            return res;
                        }
                        return std::nullopt;
                    };
                    std::function<ast::Expression(const ast::Expression&, bool&)> lowerCompound =
                        [&](const ast::Expression& expr, bool& consumedReactants) -> ast::Expression {
                        using Kind = ast::ExpressionKind;
                        if (!containsImplicitSaturatingMacro(expr, crxn.reactantIndices)) {
                            consumedReactants = false;
                            return expr;
                        }
                        if (auto single = expandImplicitMacro(expr, consumedReactants);
                            single.has_value()) {
                            return *single;
                        }
                        if (expr.kind() == Kind::Unary &&
                            (expr.name() == "-" || expr.name() == "+")) {
                            return ast::Expression::unary(
                                expr.name(),
                                lowerCompound(expr.args().front(), consumedReactants));
                        }
                        if (expr.kind() == Kind::Binary && expr.args().size() == 2) {
                            const auto& op = expr.name();
                            const auto& lhs = expr.args()[0];
                            const auto& rhs = expr.args()[1];
                            const bool lhsMacro =
                                containsImplicitSaturatingMacro(lhs, crxn.reactantIndices);
                            const bool rhsMacro =
                                containsImplicitSaturatingMacro(rhs, crxn.reactantIndices);
                            if (op == "*") {
                                if (lhsMacro && !rhsMacro) {
                                    return ast::Expression::binary(
                                        "*", lowerCompound(lhs, consumedReactants), rhs);
                                }
                                if (rhsMacro && !lhsMacro) {
                                    return ast::Expression::binary(
                                        "*", lhs, lowerCompound(rhs, consumedReactants));
                                }
                                throw std::runtime_error(
                                    "Unsupported product of multiple implicit-reactant Sat/MM/Hill expressions");
                            }
                            if (op == "/") {
                                if (lhsMacro && !rhsMacro) {
                                    return ast::Expression::binary(
                                        "/", lowerCompound(lhs, consumedReactants), rhs);
                                }
                                throw std::runtime_error(
                                    "Unsupported implicit-reactant Sat/MM/Hill expression in divisor");
                            }
                            if (op == "+" || op == "-") {
                                bool lhsConsumed = false;
                                bool rhsConsumed = false;
                                ast::Expression loweredLhs = lhsMacro
                                    ? lowerCompound(lhs, lhsConsumed)
                                    : lhs;
                                ast::Expression loweredRhs = rhsMacro
                                    ? lowerCompound(rhs, rhsConsumed)
                                    : rhs;
                                if (!lhsConsumed) {
                                    loweredLhs = multiplyByReactants(std::move(loweredLhs));
                                }
                                if (!rhsConsumed) {
                                    loweredRhs = multiplyByReactants(std::move(loweredRhs));
                                }
                                consumedReactants = true;
                                return ast::Expression::binary(
                                    op, std::move(loweredLhs), std::move(loweredRhs));
                            }
                        }
                        if (expr.kind() == Kind::Function && expr.name() == "if" &&
                            expr.args().size() == 3) {
                            if (!containsImplicitSaturatingMacro(
                                    expr.args()[0], crxn.reactantIndices)) {
                                bool tConsumed = false;
                                bool fConsumed = false;
                                ast::Expression tBranch =
                                    lowerCompound(expr.args()[1], tConsumed);
                                ast::Expression fBranch =
                                    lowerCompound(expr.args()[2], fConsumed);
                                if (!tConsumed) {
                                    tBranch = multiplyByReactants(std::move(tBranch));
                                }
                                if (!fConsumed) {
                                    fBranch = multiplyByReactants(std::move(fBranch));
                                }
                                consumedReactants = true;
                                return ast::Expression::function(
                                    "if", {expr.args()[0], std::move(tBranch), std::move(fBranch)});
                            }
                        }
                        throw std::runtime_error(
                            "Unsupported compound rate expression containing implicit-reactant Sat/MM/Hill");
                    };
                    bool consumedReactants = false;
                    ast::Expression lowered = lowerCompound(expandedRate, consumedReactants);
                    if (!consumedReactants) {
                        lowered = multiplyByReactants(std::move(lowered));
                    }
                    if (rxn.getDelayExpression().has_value()) {
                        crxn.sourceRateExpr = applyUnitAndStatToExpr(
                            lowered, rxn, suppressUnitConv,
                            ruleIsTotalRate || ruleIsAbsoluteFlux,
                            /*historicalVolumeRefs=*/true);
                    }
                    crxn.functionalRateExpr = applyUnitAndStatToExpr(
                        std::move(lowered), rxn, suppressUnitConv,
                        ruleIsTotalRate || ruleIsAbsoluteFlux);
                    crxn.isFunctional = true;
                    crxn.isTotalRate = true;
                    crxn.isAbsoluteFlux = true;
                    crxn.rateConstant = 0.0;
                    hasFunctionalRates_ = true;
                }
            }
        }

        // Check if this reaction has a functional rate (depends on time or observables)
        bool isFunctional = crxn.isFunctional;  // May already be set by Sat/MM/Hill
        const auto& rateExpr = rxn.getRateExpression();
        const bool hasDynamicUnitConversion =
            !suppressUnitConv &&
            computeUnitConversionForRxn(rxn).dynamicFactorExpr.has_value();

        const auto ensureLowerRawRL = [&]() {
            if (lowerRawRLPopulated) {
                return;
            }
            lowerRawRL = rawRateLaw;
            std::transform(lowerRawRL.begin(), lowerRawRL.end(), lowerRawRL.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            lowerRawRLPopulated = true;
        };

        bool checkedFunctions = false;
        if (!isFunctional && rateExpr.has_value()) {
            isFunctional = hasDynamicUnitConversion || hasRuntimeRateDependencies(*rateExpr);
            if (!isFunctional) {
                // When present, the parsed AST is authoritative for the rate
                // expression; its serialized spelling may also carry local-
                // context metadata. A .net-loaded reaction has no AST, so its
                // serialized rate expression is parsed below as the source.
                const auto sourceDependencies = rateTextHasRuntimeDependencies(rawRateLaw);
                if (sourceDependencies.has_value()) {
                    isFunctional = *sourceDependencies;
                    checkedFunctions = true;
                } else {
                    // Keep a narrow compatibility fallback for legacy rate
                    // strings that the current expression parser cannot read.
                    ensureLowerRawRL();
                    if (lowerRawRL.find("time") != std::string::npos ||
                        (!tIsUserSymbol_ && hasWordBoundaryMatch(lowerRawRL, "t"))) {
                        isFunctional = true;
                    }
                }
            }

            if (isFunctional) {
                crxn.isFunctional = true;
                if (rxn.getDelayExpression().has_value()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        *rateExpr, rxn, suppressUnitConv, crxn.isTotalRate,
                        /*historicalVolumeRefs=*/true);
                }
                // Use the original parsed rate expression, but wrap with unit
                // conversion factor and stat factor so that compartment-volume
                // scaling is applied even for functional rates.
                ast::Expression funcExpr = applyUnitAndStatToExpr(
                    *rateExpr, rxn, suppressUnitConv, crxn.isTotalRate);

                crxn.functionalRateExpr = std::move(funcExpr);
                crxn.rateConstant = 0.0;
                hasFunctionalRates_ = true;
            }
        }

        // Bug 2 fix: Also check for user-defined function references OUTSIDE the rateExpr block
        // This catches cases where rateExpr is nullopt but the rate law string references a function
        if (!crxn.isFunctional && !checkedFunctions) {
            ensureLowerRawRL();
            std::size_t functionIndex = 0;
            for (const auto& func : model_.getFunctions()) {
                if (hasWordBoundaryMatchCaseInsensitive(rawRateLaw, lowerFuncNames[functionIndex]) ||
                    hasWordBoundaryMatch(rawRateLaw, func.getName())) {
                    crxn.isFunctional = true;
                    // Parse the full rate law string into an expression so that
                    // compound expressions like "k * funcName()" are preserved.
                    ast::Expression funcExpr2 = ast::Expression::number(0.0);
                    try {
                        funcExpr2 = parser::parseExpression(rawRateLaw);
                    } catch (...) {
                        // Fallback: use bare identifier if parsing fails
                        funcExpr2 = ast::Expression::identifier(func.getName());
                    }

                    if (rxn.getDelayExpression().has_value()) {
                        crxn.sourceRateExpr = applyUnitAndStatToExpr(
                            funcExpr2, rxn, suppressUnitConv, crxn.isTotalRate,
                            /*historicalVolumeRefs=*/true);
                    }
                    // Apply unit conversion and stat factor
                    funcExpr2 = applyUnitAndStatToExpr(
                        std::move(funcExpr2), rxn, suppressUnitConv, crxn.isTotalRate);

                    crxn.functionalRateExpr = std::move(funcExpr2);
                    crxn.rateConstant = 0.0;
                    hasFunctionalRates_ = true;
                    break;
                }
                ++functionIndex;
            }
        }

        // If the rate had no parsed AST and no user function call, but its
        // compartment volume is dynamic (e.g. mutated by an event), promote
        // the parsed rate expression with the symbolic compartment factor.
        if (!crxn.isFunctional && hasDynamicUnitConversion) {
            try {
                ast::Expression dynExpr = parser::parseExpression(rawRateLaw);
                if (rxn.getDelayExpression().has_value()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        dynExpr, rxn, suppressUnitConv, crxn.isTotalRate,
                        /*historicalVolumeRefs=*/true);
                }
                crxn.functionalRateExpr = applyUnitAndStatToExpr(
                    std::move(dynExpr), rxn, suppressUnitConv, crxn.isTotalRate);
                crxn.isFunctional = true;
                crxn.rateConstant = 0.0;
                hasFunctionalRates_ = true;
            } catch (...) {}
        }

        // Evaluate the rate string (only for non-functional, non-Sat/MM rates).
        // Use the full ANTLR parser so that complex expressions like
        // "k1*kPlus()" or "v_translat()/vol" are handled correctly.
        if (!crxn.isFunctional) {
            bool evaluated = false;

            // Try the ANTLR expression parser first — it handles function
            // calls, power operators, and all arithmetic correctly.
            auto tryParseAndEval = [&](const std::string& str) -> bool {
                std::optional<ast::Expression> parsed;
                try {
                    parsed = parser::parseExpression(str);
                } catch (...) {
                    return false;
                }
                // Dependency kinds come from one typed expression walk;
                // time-dependent parameter values remain model metadata.
                const bool needsRuntime = hasRuntimeRateDependencies(*parsed);
                if (needsRuntime) {
                    crxn.isFunctional = true;
                    crxn.functionalRateExpr = std::move(*parsed);
                    crxn.rateConstant = 0.0;
                    hasFunctionalRates_ = true;
                } else {
                    crxn.sourceRateExpr = *parsed;
                    crxn.rateConstant = parsed->evaluate(paramResolver);
                }
                return true;
            };

            // Prefer the full rateStr (includes unit/stat factor prefixes).
            evaluated = tryParseAndEval(rateStr);

            // If that failed, try the raw rate law without prefixes.
            if (!evaluated) {
                evaluated = tryParseAndEval(rawRateLaw);
            }

            // Last resort: the simple recursive descent evaluator for
            // trivial numeric expressions.
            if (!evaluated) {
                try {
                    try {
                        crxn.sourceRateExpr = parser::parseExpression(rateStr);
                    } catch (...) {
                        crxn.sourceRateExpr = parser::parseExpression(rawRateLaw);
                    }
                    crxn.rateConstant = evaluateRateString(rateStr, paramResolver);
                } catch (const std::exception& error) {
                    throw std::runtime_error(
                        "Failed to parse or evaluate rate law '" + rawRateLaw +
                        "' for reaction " + std::to_string(rxnIndex + 1) + ": " +
                        error.what());
                }
            }

            if (!crxn.isFunctional && rxn.getDelayExpression().has_value() &&
                !suppressUnitConv && !network_.ratesIncludeUnitConversion &&
                !model_.getCompartments().empty()) {
                std::optional<ast::Expression> baseSource = rxn.getRateExpression();
                if (!baseSource.has_value()) {
                    try {
                        baseSource = parser::parseExpression(rawRateLaw);
                    } catch (...) {}
                }
                if (baseSource.has_value()) {
                    crxn.sourceRateExpr = applyUnitAndStatToExpr(
                        std::move(*baseSource), rxn, suppressUnitConv, crxn.isTotalRate,
                        /*historicalVolumeRefs=*/true);
                }
            }
        }

        if (crxn.functionalRateExpr.has_value()) {
            std::unordered_set<std::string> visitedFunctions;
            crxn.isTimeDependent = expressionReadsTime(
                *crxn.functionalRateExpr, visitedFunctions);
            if (!crxn.compiledRateLaw.has_value()) {
                crxn.compiledRateLaw = bng::compile::CompiledRateLaw::compile(
                    *crxn.functionalRateExpr, rateSymbols);
            }
        } else if (crxn.sourceRateExpr.has_value() && !crxn.compiledRateLaw.has_value()) {
            crxn.compiledRateLaw = bng::compile::CompiledRateLaw::compile(
                *crxn.sourceRateExpr, rateSymbols);
        }
        compiledRxns_.push_back(crxn);
        ++rxnIndex;
    }

    // A rate coefficient that is not a finite number cannot be simulated.
    // The SSA would draw the next reaction from a NaN propensity table and
    // the ODE would integrate NaN derivatives, so both engines have to
    // refuse the model instead of running it.
    //
    // This is the first point at which a constant coefficient enters the
    // engine: a rate law with no runtime dependency -- a model function such
    // as `f() = ln(-1)`, a parameter expression, or a derived rate -- is
    // folded into a number here, whatever the reason that number is not
    // finite.  A coefficient that is non-finite only at some later time
    // belongs to a functional rate and is checked when the engine evaluates
    // it.
    for (std::size_t i = 0; i < compiledRxns_.size(); ++i) {
        const auto& rxn = compiledRxns_[i];
        if (rxn.isFunctional) continue;
        if (!std::isfinite(rxn.rateConstant)) {
            throw std::runtime_error(
                "Model has a non-finite functional rate coefficient for reaction " +
                std::to_string(i + 1));
        }
    }

    // Compile observable groups
    compileGroups();

    // Build performance optimization structures
    // 1. Observable & function name→index maps for O(1) lookup in derivs()
    observableIndex_.clear();
    for (std::size_t i = 0; i < compiledGroups_.size(); ++i) {
        observableIndex_[compiledGroups_[i].name] = i;
    }
    functionIndex_.clear();
    for (std::size_t i = 0; i < model_.getFunctions().size(); ++i) {
        functionIndex_.emplace(model_.getFunctions()[i].getName(), i);
    }

    // Result functions are immutable for the lifetime of this integrator.
    resultFunctionIndices_.clear();
    for (std::size_t i = 0; i < model_.getFunctions().size(); ++i) {
        const auto& function = model_.getFunctions()[i];
        if (function.getArgs().empty()) {
            if (isResultFunction(function.getName())) {
                resultFunctionIndices_.push_back(i);
            }
        }
    }

    // 2. Pre-allocate groupValues for reuse in derivs()
    groupValues_.resize(compiledGroups_.size(), 0.0);
    functionalRateCoefficients_.resize(compiledRxns_.size(), 0.0);

    // 3. Keep large constant-reaction networks in compact, contiguous arrays
    // for derivs(). Small networks retain the original indexed representation
    // because their one-time packing cost is not amortized by CVODE callbacks.
    constexpr std::size_t compactReactionThreshold = 512;
    constantRxnIndices_.clear();
    constantReactions_.clear();
    constantReactantIndices_.clear();
    constantProductIndices_.clear();
    useCompactConstantReactions_ = false;
    ++reactionCompileGeneration_;
    functionalRxnIndices_.clear();
    delayedRxnIndices_.clear();
    hasTimeDependentReactionRate_ = false;
    hasPiecewiseUndefined_ = false;
    const auto containsPiecewiseUndefined = [&](const auto& self,
                                                const ast::Expression& expr) -> bool {
        if (expr.kind() == ast::ExpressionKind::Function &&
            expr.name() == "piecewise_undefined") {
            return true;
        }
        for (const auto& child : expr.args()) {
            if (self(self, child)) return true;
        }
        return false;
    };
    for (std::size_t i = 0; i < compiledRxns_.size(); ++i) {
        const auto& reaction = compiledRxns_[i];
        if (reaction.isTimeDependent) {
            hasTimeDependentReactionRate_ = true;
        }
        if (!hasPiecewiseUndefined_ && reaction.functionalRateExpr &&
            containsPiecewiseUndefined(containsPiecewiseUndefined, *reaction.functionalRateExpr)) {
            hasPiecewiseUndefined_ = true;
        }
        if (!hasPiecewiseUndefined_ && reaction.sourceRateExpr &&
            containsPiecewiseUndefined(containsPiecewiseUndefined, *reaction.sourceRateExpr)) {
            hasPiecewiseUndefined_ = true;
        }
        if (reaction.delay > 0.0) {
            delayedRxnIndices_.push_back(i);
            if (reaction.isFunctional) functionalRxnIndices_.push_back(i);
        } else if (reaction.isFunctional) {
            functionalRxnIndices_.push_back(i);
        } else {
            constantRxnIndices_.push_back(i);
        }
    }
    if (!hasPiecewiseUndefined_) {
        for (const auto& fn : model_.getFunctions()) {
            if (containsPiecewiseUndefined(containsPiecewiseUndefined, fn.getExpression())) {
                hasPiecewiseUndefined_ = true;
                break;
            }
        }
    }
    if (!hasPiecewiseUndefined_) {
        for (const auto& res : algebraicResiduals_) {
            if (containsPiecewiseUndefined(containsPiecewiseUndefined, res)) {
                hasPiecewiseUndefined_ = true;
                break;
            }
        }
    }

    if (constantRxnIndices_.size() >= compactReactionThreshold) {
        useCompactConstantReactions_ = true;
        constantReactions_.reserve(constantRxnIndices_.size());
        constantReactantIndices_.reserve(constantRxnIndices_.size());
        constantProductIndices_.reserve(constantRxnIndices_.size());
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            CompiledConstantReaction compact;
            compact.reactantOffset = constantReactantIndices_.size();
            compact.productOffset = constantProductIndices_.size();
            compact.reactantCount = rxn.reactantIndices.size();
            compact.productCount = rxn.productIndices.size();
            compact.rateConstant = rxn.rateConstant;
            compact.isTotalRate = rxn.isTotalRate;
            compact.isAbsoluteFlux = rxn.isAbsoluteFlux;
            constantReactantIndices_.insert(constantReactantIndices_.end(),
                                            rxn.reactantIndices.begin(), rxn.reactantIndices.end());
            constantProductIndices_.insert(constantProductIndices_.end(),
                                           rxn.productIndices.begin(), rxn.productIndices.end());
            constantReactions_.push_back(compact);
        }
    }
}

void OdeIntegrator::compileGroups() {
    compiledGroups_.clear();

    // Note: const_cast needed because buildPatternGraph may infer molecule types
    auto& mutableModel = const_cast<ast::Model&>(model_);

    const auto& options = model_.getOptions();
    const auto readCountUnique = [&options](const std::string& key) -> bool {
        const auto found = options.find(key);
        if (found == options.end() || found->second == "CountAll") return false;
        if (found->second == "CountUnique") return true;
        throw std::runtime_error("unsupported " + key + " value '" + found->second +
                                 "' (expected 'CountUnique' or 'CountAll')");
    };
    const bool moleculesCountUnique = readCountUnique("MoleculesObservables");
    const bool speciesCountUnique = readCountUnique("SpeciesObservables");
    std::unordered_set<std::string> populationTypeNames;
    for (const auto& mt : model_.getMoleculeTypes()) {
        if (mt.isPopulation()) {
            populationTypeNames.insert(mt.getName());
        }
    }
    const auto graphHasPopulationMolecule = [&](const BNGcore::PatternGraph& g) -> bool {
        if (populationTypeNames.empty()) return false;
        const auto& bondTypeName = BNGcore::BOND_NODE_TYPE.get_type_name();
        for (auto it = g.begin(); it != g.end(); ++it) {
            const auto& node = **it;
            if (node.get_type().get_type_name() == bondTypeName) continue;
            bool isComp = false;
            for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
                if ((*edge)->get_type().get_type_name() != bondTypeName) {
                    isComp = true;
                    break;
                }
            }
            if (isComp) continue;
            if (populationTypeNames.count(node.get_type().get_type_name()) > 0) {
                return true;
            }
        }
        return false;
    };

    struct CachedObservablePattern {
        BNGcore::PatternGraph graph;
        std::string compartment;
        std::string surfaceCompartment;
        bool hasMoleculeCompartment = false;
        bool isCompartmentPrefix = false;
        std::size_t automorphisms = 0;  // 0 = not computed yet
        bool targetsPopulation = false;
    };
    struct ParsedPatternInfo {
        CachedObservablePattern* cached;
        std::string quantifier;
        int quantifierThreshold;
        bool hasQuantifier;
    };
    std::unordered_map<std::string, CachedObservablePattern> parsedObservableCache;

    for (const auto& observable : model_.getObservables()) {
        CompiledGroup group;
        group.name = observable.getName();

        if (const auto& indexedWeights = observable.getIndexedSpeciesWeights();
            indexedWeights.has_value()) {
            std::unordered_map<std::size_t, std::size_t> entryPositions;
            for (const auto& [speciesIndex, weight] : *indexedWeights) {
                if (speciesIndex >= network_.species.size()) {
                    throw std::runtime_error(
                        "Indexed observable " + observable.getName() +
                        " references species index " + std::to_string(speciesIndex) +
                        " outside the generated network");
                }
                if (!std::isfinite(weight)) {
                    throw std::runtime_error(
                        "Indexed observable " + observable.getName() +
                        " has a non-finite species weight");
                }

                const auto [position, inserted] = entryPositions.emplace(
                    speciesIndex, group.entries.size());
                if (inserted) {
                    group.entries.emplace_back(speciesIndex, weight);
                } else {
                    auto& combinedWeight = group.entries[position->second].second;
                    combinedWeight += weight;
                    if (!std::isfinite(combinedWeight)) {
                        throw std::runtime_error(
                            "Indexed observable " + observable.getName() +
                            " has a non-finite combined species weight");
                    }
                }
            }

            // NET groups name exact generated species indices. Do not treat
            // those rows as graph patterns, and preserve an explicitly empty
            // indexed group as an empty observable.
            compiledGroups_.push_back(std::move(group));
            continue;
        }

        std::vector<ParsedPatternInfo> parsedPatterns;
        parsedPatterns.reserve(observable.getPatterns().size());

        // Parse and cache each pattern once before matching it against all
        // species. Quantifier metadata remains per occurrence.
        for (const auto& patternText : observable.getPatterns()) {
            try {
                std::string cleanPattern = patternText;
                std::string quantifier;
                int quantifierThreshold = 0;
                bool hasQuantifier = false;

                static const std::vector<std::string> ops = {">=", "<=", "==", "!=", ">", "<"};
                for (const auto& op : ops) {
                    const auto pos = cleanPattern.rfind(op);
                    if (pos == std::string::npos || pos == 0) {
                        continue;
                    }

                    std::string after = cleanPattern.substr(pos + op.size());
                    after.erase(0, after.find_first_not_of(" \t"));
                    after.erase(after.find_last_not_of(" \t") + 1);
                    bool isInteger = !after.empty();
                    for (const char c : after) {
                        if (!std::isdigit(static_cast<unsigned char>(c))) {
                            isInteger = false;
                            break;
                        }
                    }
                    if (!isInteger) {
                        continue;
                    }

                    std::string before = cleanPattern.substr(0, pos);
                    before.erase(before.find_last_not_of(" \t") + 1);
                    if (before.empty() ||
                        (before.back() != ')' &&
                         !std::isalnum(static_cast<unsigned char>(before.back())) &&
                         before.back() != '_')) {
                        continue;
                    }

                    quantifier = op;
                    quantifierThreshold = std::stoi(after);
                    hasQuantifier = true;
                    cleanPattern = std::move(before);
                    break;
                }

                auto cacheIt = parsedObservableCache.find(cleanPattern);
                if (cacheIt == parsedObservableCache.end()) {
                    auto parsedPattern = bng::parser::parseSpeciesPattern(cleanPattern, mutableModel);
                    if (!parsedPattern) {
                        throw std::runtime_error("Could not parse observable pattern: " + patternText);
                    }

                    auto graph = std::move(parsedPattern->graph);
                    auto compartment = std::move(parsedPattern->compartment);
                    const bool isCompPrefix = parsedPattern->compartmentPrefix;
                    bool hasMolComp = false;
                    std::string surfaceComp;
                    for (auto it = graph.begin(); it != graph.end(); ++it) {
                        const auto& mc = (*it)->get_compartment();
                        if (!mc.empty()) {
                            hasMolComp = true;
                            if (surfaceComp.empty()) {
                                for (const auto& c : model_.getCompartments()) {
                                    if (c.getName() == mc && c.getDimension() == 2) {
                                        surfaceComp = mc;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    const bool targetsPopulation = graphHasPopulationMolecule(graph);
                    cacheIt = parsedObservableCache.emplace(
                        cleanPattern,
                        CachedObservablePattern {std::move(graph), std::move(compartment), std::move(surfaceComp), hasMolComp, isCompPrefix, 0, targetsPopulation})
                                  .first;
                }

                if (observable.getType() == "Molecules" && moleculesCountUnique &&
                    cacheIt->second.automorphisms == 0) {
                    const std::size_t aut = countExactPatternAutomorphisms(cacheIt->second.graph);
                    if (aut == 0) {
                        throw std::runtime_error(
                            "observable '" + observable.getName() +
                            "': pattern has no self-embedding, so its automorphism "
                            "count cannot be established for CountUnique");
                    }
                    cacheIt->second.automorphisms = aut;
                }

                parsedPatterns.push_back({&cacheIt->second,
                                          std::move(quantifier),
                                          quantifierThreshold,
                                          hasQuantifier});
            } catch (const std::exception& error) {
                throw std::runtime_error("Failed to compile observable " + observable.getName() +
                                         " pattern '" + patternText + "': " + error.what());
            }
        }

        // Match each pattern against all species
        for (std::size_t speciesIndex = 0; speciesIndex < network_.species.size(); ++speciesIndex) {
            std::size_t weight = 0;
            const auto& targetGraph = network_.species.get(speciesIndex).getSpeciesGraph().getGraph();
            const bool speciesIsPopulation =
                observable.getType() == "Species" &&
                graphHasPopulationMolecule(targetGraph);

            for (const auto& parsedPattern : parsedPatterns) {
                const auto& cached = *parsedPattern.cached;
                if (speciesIsPopulation && !cached.targetsPopulation) {
                    continue;
                }
                const auto& pattern = cached.graph;

                // Compartment matching strategy:
                // 1. Molecule-level compartment (e.g., SARM()@Cyt) -- handled
                //    by Ullmann matcher's Node::operator== compartment check.
                // 2. Species-level prefix compartment (e.g., @PM:L) -- no
                //    compartment on pattern nodes; filter at species level.
                //    A prefix mismatch yields 0 structural matches, which
                //    Species quantifiers such as ==0 or <2 still test.
                bool compartmentMatches = true;
                if (!cached.compartment.empty() &&
                    (cached.isCompartmentPrefix || !cached.hasMoleculeCompartment)) {
                    const auto& speciesCompartment =
                        network_.species.get(speciesIndex).getCompartment();
                    if (speciesCompartment != cached.compartment &&
                        (cached.surfaceCompartment.empty() ||
                         speciesCompartment != cached.surfaceCompartment)) {
                        compartmentMatches = false;
                    }
                }

                // Count matches using the shared BNGL pattern matcher (enforcing
                // node states, structural roles, per-molecule compartments, and
                // exact bond-cardinality semantics for !1 vs !+ vs !?).
                const std::size_t matchCount = compartmentMatches
                    ? bng::core::countPatternMatches(pattern, targetGraph)
                    : 0;

                if (observable.getType() == "Species") {
                    bool matches = false;
                    if (parsedPattern.hasQuantifier) {
                        const int matchCountInt = static_cast<int>(matchCount);
                        if (parsedPattern.quantifier == ">") matches = matchCountInt > parsedPattern.quantifierThreshold;
                        else if (parsedPattern.quantifier == "<") matches = matchCountInt < parsedPattern.quantifierThreshold;
                        else if (parsedPattern.quantifier == ">=") matches = matchCountInt >= parsedPattern.quantifierThreshold;
                        else if (parsedPattern.quantifier == "<=") matches = matchCountInt <= parsedPattern.quantifierThreshold;
                        else if (parsedPattern.quantifier == "==") matches = matchCountInt == parsedPattern.quantifierThreshold;
                        else if (parsedPattern.quantifier == "!=") matches = matchCountInt != parsedPattern.quantifierThreshold;
                    } else {
                        matches = matchCount > 0;
                    }
                    if (matches) {
                        ++weight;
                    }
                    // Honor SpeciesObservables CountUnique short-circuiting
                    // matching canonical BNG2 Perl2/Observable.pm:260.
                    if (speciesCountUnique && (parsedPattern.hasQuantifier || matches)) {
                        break;
                    }
                } else {
                    if (moleculesCountUnique) {
                        if (matchCount % cached.automorphisms != 0) {
                            throw std::runtime_error(
                                "observable '" + observable.getName() + "': match count " +
                                std::to_string(matchCount) + " is not divisible by the pattern's "
                                "automorphism count " + std::to_string(cached.automorphisms) +
                                "; CountUnique cannot produce an exact value");
                        }
                        weight += matchCount / cached.automorphisms;
                    } else {
                        weight += matchCount;
                    }
                }
            }

            if (weight > 0) {
                group.entries.push_back({speciesIndex, static_cast<double>(weight)});
            }
        }

        compiledGroups_.push_back(group);
    }
}

void OdeIntegrator::updateFunctions(
    const std::vector<double>& groupValues,
    double time,
    std::vector<double>& functionValues,
    const std::vector<double>* stateOverride,
    const std::unordered_map<std::string, double>* parametersOverride) const {
    functionValues.clear();

    // Functions are not state variables, but zero-argument functions are
    // observable model outputs in SBML (including algebraic species lowered
    // by the modern Atomizer).  Evaluate them against the same observable
    // snapshot used by the rate-law resolver so exported assignment values
    // are on exactly the integration output grid.
    // The model function list and result indices are immutable for this
    // integrator. The history-aware evaluator resolves observables, parameters,
    // and nested delay() calls from one state/time context.
    const auto& functions = model_.getFunctions();
    std::vector<double> historyState;
    const std::vector<double>* statePtr = stateOverride;
    if (statePtr == nullptr || statePtr->size() != nSpecies_) {
        historyState = historyStateAt(time);
        statePtr = &historyState;
    }
    // All result functions share this state and instant, so resolve the
    // observable snapshot and historical parameters once instead of once per
    // function.
    const auto functionParameters = parametersOverride != nullptr
        ? *parametersOverride
        : historyParametersAt(time);
    std::vector<double> functionGroupValues;
    const std::vector<double>* groupsPtr = &functionGroupValues;
    if (stateOverride != nullptr && stateOverride->size() == nSpecies_ &&
        groupValues.size() == compiledGroups_.size()) {
        groupsPtr = &groupValues;
    } else {
        updateGroups(statePtr->data(), functionGroupValues);
    }

    for (const auto index : resultFunctionIndices_) {
        const auto& function = functions[index];
        try {
            functionValues.push_back(
                evaluateExpressionWithHistoryPrepared(
                    function.getExpression(), time, statePtr->data(),
                    functionParameters, *groupsPtr));
        } catch (const std::exception&) {
            // Keep a malformed optional function from invalidating an
            // otherwise executable state trajectory.  The writer/parser
            // diagnostics remain the source of truth for unsupported math.
            functionValues.push_back(0.0);
        }
    }
}

std::vector<double> OdeIntegrator::evaluateRateCoefficients(
    double t, const double* y) const {
    std::vector<double> rates;
    rates.reserve(compiledRxns_.size());
    for (const auto& rxn : compiledRxns_) {
        rates.push_back(rxn.rateConstant);
    }
    if (hasFunctionalRates_) {
        // A local scratch keeps this query free of the shared member the ODE
        // path reuses, so it stays safe to call on an integrator that other
        // threads are using.
        std::vector<double> groupValues;
        evaluateFunctionalRateCoefficients(t, y, rates.data(), groupValues);
    }
    return rates;
}

void OdeIntegrator::evaluateSsaPropensities(
    double time, const std::vector<double>& state, std::vector<double>& propensities) const {
    if (state.size() != nSpecies_) throw std::invalid_argument("SSA state size mismatch");
    propensities.resize(compiledRxns_.size());
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        propensities[r] = compiledRxns_[r].rateConstant;
    }
    if (hasFunctionalRates_) {
        std::vector<double> groups;
        evaluateFunctionalRateCoefficients(time, state.data(), propensities.data(), groups,
                                           /*failOnError=*/true, /*discreteReactantCounts=*/true);
    }
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        propensities[r] = computePropensity(compiledRxns_[r], state, propensities[r]);
    }
}

void OdeIntegrator::evaluateFunctionalRateCoefficients(
    double t, const double* y, double* rates,
    std::vector<double>& groupValues, bool failOnError,
    bool discreteReactantCounts,
    bool preferLiveEventParameters) const {
    updateGroups(y, groupValues);
    const auto historicalParameters =
        preferLiveEventParameters ? std::unordered_map<std::string, double>{}
                                  : historyParametersAt(t);

    // Build resolver with O(1) observable lookup. Keep this shared with the
    // validation value hook so it exercises the same compiled expression
    // evaluation used by derivs().
    const double modelTime = expressionClock(t);
    std::function<double(const std::string&)> resolver;
    resolver = [&](const std::string& name) -> double {
        if (isClockSymbol(name)) return modelTime;

        // TFUN resolution: __tfun_NAME__ -> interpolate at current time (or custom index value)
        if (name.rfind("__tfun_", 0) == 0 && name.size() > 9 && name.substr(name.size() - 2) == "__") {
            auto atPos = name.find("_AT_");
            if (atPos != std::string::npos) {
                std::string tfunName = name.substr(7, atPos - 7);
                try {
                    double val = std::stod(name.substr(atPos + 4, name.size() - atPos - 6));
                    double tfunOut = 0.0;
                    if (resolveTfunEntry(tfunName, val, tfunOut)) {
                        return tfunOut;
                    }
                    throw std::runtime_error("TFUN table '" + tfunName + "' is not loaded");
                } catch (const std::invalid_argument&) {
                } catch (const std::out_of_range&) {}
            }
            std::string tfunName = name.substr(7, name.size() - 9);
            double tfunOut = 0.0;
            if (resolveTfunEntry(tfunName, modelTime, tfunOut)) {
                return tfunOut;
            }
            throw std::runtime_error("TFUN table '" + tfunName + "' is not loaded");
        }

        // Sat/MM/Hill substrate references: __substrate_N -> y[N]
        //
        // A reference that carries a count offset, `__substrate_N_offK`, names
        // a repeated identical reactant: the k-th copy of a reactant cannot
        // react with the copies before it, so it contributes `y[N] - K`
        // distinct pairs rather than `y[N]` reactant choices.  The stochastic
        // paths resolve it that way (canonical BioNetGen's discrete branch);
        // the deterministic path resolves it to the plain population
        // (canonical BioNetGen's continuous branch).
        if (name.rfind("__hill_active_", 0) == 0) {
            try {
                const std::size_t idx = static_cast<std::size_t>(std::stoul(name.substr(14)));
                if (idx < nSpecies_) {
                    if (hillExhaustionModeActive_ && idx < hillSubstrateExhausted_.size()) {
                        return hillSubstrateExhausted_[idx] ? 0.0 : 1.0;
                    }
                    return (y[idx] > 0.0) ? 1.0 : 0.0;
                }
            } catch (...) {}
            return 0.0;
        }
        if (name.rfind("__substrate_", 0) == 0) {
            const std::string rest = name.substr(12);
            const std::size_t marker = rest.find("_off");
            const std::string indexText =
                (marker == std::string::npos) ? rest : rest.substr(0, marker);
            std::size_t idx = 0;
            try {
                idx = static_cast<std::size_t>(std::stoul(indexText));
            } catch (...) {
                return 0.0;
            }
            double value = (idx < nSpecies_) ? y[idx] : 0.0;
            if (marker != std::string::npos && discreteReactantCounts) {
                double offset = 0.0;
                try {
                    offset = std::stod(rest.substr(marker + 4));
                } catch (...) {
                    offset = 0.0;
                }
                value = std::max(0.0, value - offset);
            }
            return value;
        }

        const auto observable = observableIndex_.find(name);
        if (observable != observableIndex_.end()) {
            return groupValues[observable->second];
        }

        // `t` must be passed: a parameter whose expression reads `time` is
        // evaluated at the current derivative time, not memoized at t=0.
        // Check O(1) parameter and function maps directly to avoid throwing
        // C++ exceptions and scanning functions linearly on every RHS call.
        static const std::unordered_map<std::string, double> noEventValues;
        const auto& eventValues = activeSimulationSession_
            ? activeSimulationSession_->eventParameterValues
            : noEventValues;
        if (!preferLiveEventParameters) {
            const auto histIt = historicalParameters.find(name);
            if (histIt != historicalParameters.end()) {
                return histIt->second;
            }
        }
        if (name.rfind(kCompartmentVolumePrefix, 0) == 0) {
            const std::string compName = name.substr(std::strlen(kCompartmentVolumePrefix));
            for (const auto& comp : model_.getCompartments()) {
                if (comp.getName() == compName) {
                    if (comp.getVolumeExpression().has_value()) {
                        return functionEvaluator_.evaluate(
                            *comp.getVolumeExpression(), resolver, modelTime);
                    }
                    return comp.getVolume();
                }
            }
        }
        if (eventValues.find(name) != eventValues.end() ||
            model_.getParameters().contains(name)) {
            return evaluateParameterWithEventState(
                name, t, preferLiveEventParameters ? eventValues : noEventValues);
        }
        if (functionIndex_.find(name) != functionIndex_.end()) {
            return functionEvaluator_.evaluate(
                ast::Expression::identifier(name), resolver, modelTime);
        }
        throw std::runtime_error("Unknown parameter '" + name + "'");
    };

    // Every compiled functional rate at this time/state shares the same
    // identifier/function/observable resolution and only differs in which
    // reaction supplies the reactant counts.  Build the evaluation context
    // once; rebuilding its std::function payload for each of the (typically
    // many) functional reactions dominated derivs() allocation cost.  The
    // context is created lazily so models whose functional rates stay on the
    // AST path do not pay for it.
    std::optional<bng::compile::RateEvaluationContext> compiledContext;
    const std::vector<std::size_t>* currentReactants = nullptr;
    const auto compiledContextFor = [&]() -> bng::compile::RateEvaluationContext& {
        if (!compiledContext.has_value()) {
            bng::compile::RateEvaluationContext ctx;
            ctx.time = modelTime;
            ctx.resolveIdentifier = resolver;
            ctx.resolveLocal = resolver;
            ctx.resolveParameter = [&](std::size_t, const std::string& name) {
                return resolver(name);
            };
            ctx.resolveObservable = [&](std::size_t, const std::string& name) {
                return resolver(name);
            };
            ctx.resolveFunction = [&](const std::string& funcName,
                                      const std::vector<double>& args) -> double {
                if (args.empty()) {
                    return functionEvaluator_.evaluate(
                        ast::Expression::identifier(funcName), resolver, modelTime);
                }
                std::vector<ast::Expression> argExprs;
                argExprs.reserve(args.size());
                for (double val : args) {
                    argExprs.push_back(ast::Expression::number(val));
                }
                return functionEvaluator_.evaluate(
                    ast::Expression::function(funcName, argExprs), resolver, modelTime);
            };
            ctx.resolveTable = [&](const std::string& tableFile, double counter) -> double {
                double tfunOut = 0.0;
                if (resolveTfunEntry(tableFile, counter, tfunOut)) {
                    return tfunOut;
                }
                throw std::runtime_error("TFUN table '" + tableFile + "' is not loaded");
            };
            ctx.discreteReactantCounts = discreteReactantCounts;
            ctx.resolveReactantCount = [&](std::size_t reactantIdx) {
                if (currentReactants != nullptr &&
                    reactantIdx < currentReactants->size()) {
                    const std::size_t specIdx = (*currentReactants)[reactantIdx];
                    return (specIdx < nSpecies_) ? y[specIdx] : 0.0;
                }
                return 0.0;
            };
            compiledContext.emplace(std::move(ctx));
        }
        return *compiledContext;
    };

    for (const auto idx : functionalRxnIndices_) {
        const auto& rxn = compiledRxns_[idx];
        double rate;
        if (rxn.compiledRateLaw.has_value() &&
            rxn.compiledRateLaw->resolvedExpression().fullyResolved() &&
            !rxn.compiledRateLaw->dependsOnDelay() &&
            !hasPositiveExpressionDelay_) {
            try {
                currentReactants = &rxn.reactantIndices;
                rate = rxn.compiledRateLaw->evaluate(compiledContextFor());
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    std::string(failOnError ? "SSA" : "ODE") +
                    " failed to evaluate functional rate coefficient for reaction " +
                    std::to_string(idx + 1) + ": " + error.what());
            }
        } else if (rxn.functionalRateExpr.has_value()) {
            try {
                rate = evaluateExpressionWithHistory(
                    *rxn.functionalRateExpr, t, y, discreteReactantCounts,
                    preferLiveEventParameters);
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    std::string(failOnError ? "SSA" : "ODE") +
                    " failed to evaluate functional rate coefficient for reaction " +
                    std::to_string(idx + 1) + ": " + error.what());
            }
        } else if (rxn.sourceRateExpr.has_value()) {
            try {
                rate = evaluateExpressionWithHistory(
                    *rxn.sourceRateExpr, t, y, discreteReactantCounts,
                    preferLiveEventParameters);
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    std::string(failOnError ? "SSA" : "ODE") +
                    " failed to evaluate functional rate coefficient for reaction " +
                    std::to_string(idx + 1) + ": " + error.what());
            }
        } else {
            throw std::runtime_error(
                std::string(failOnError ? "SSA" : "ODE") +
                " has no compiled functional rate expression for reaction " +
                std::to_string(idx + 1));
        }
        if (failOnError && !std::isfinite(rate)) {
            throw std::runtime_error(
                "SSA produced a non-finite functional rate coefficient for reaction " +
                std::to_string(idx + 1));
        }
        rates[idx] = rate;
    }
}

void OdeIntegrator::derivs(double t, const double* y, double* dydt) const {
    // Zero derivatives
    std::fill(dydt, dydt + nSpecies_, 0.0);

    // Update observables for functional rates (using pre-allocated buffer)
    if (hasFunctionalRates_) {
        evaluateFunctionalRateCoefficients(
            t, y, functionalRateCoefficients_.data(), groupValues_);
    }

    // Process constant-rate reactions first (no expression evaluation needed).
    if (useCompactConstantReactions_) {
        // Their small index arrays are flattened so this hot loop does not
        // chase a vector allocation for every reaction.
        for (const auto& rxn : constantReactions_) {
            double rate = rxn.rateConstant;

            if (!rxn.isAbsoluteFlux && rxn.reactantCount > 0) {
                const auto* reactants = constantReactantIndices_.data() + rxn.reactantOffset;
                for (std::size_t i = 0; i < rxn.reactantCount; ++i) {
                    rate *= y[reactants[i]];
                }
            }

            if (rxn.reactantCount > 0) {
                const auto* reactants = constantReactantIndices_.data() + rxn.reactantOffset;
                for (std::size_t i = 0; i < rxn.reactantCount; ++i) { dydt[reactants[i]] -= rate; }
            }
            if (rxn.productCount > 0) {
                const auto* products = constantProductIndices_.data() + rxn.productOffset;
                for (std::size_t i = 0; i < rxn.productCount; ++i) { dydt[products[i]] += rate; }
            }
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            double rate = rxn.rateConstant;

            if (!rxn.isAbsoluteFlux) {
                for (const auto ri : rxn.reactantIndices) {
                    rate *= y[ri];
                }
            }

            for (const auto ri : rxn.reactantIndices) { dydt[ri] -= rate; }
            for (const auto pi : rxn.productIndices) { dydt[pi] += rate; }
        }
    }

    // Process functional-rate reactions (require expression evaluation)
    if (hasFunctionalRates_) {
        for (const auto idx : functionalRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (rxn.delay > 0.0) continue;
            double rate = functionalRateCoefficients_[idx];

            if (!rxn.isAbsoluteFlux) {
                for (const auto ri : rxn.reactantIndices) {
                    rate *= y[ri];
                }
            }

            for (const auto ri : rxn.reactantIndices) { dydt[ri] -= rate; }
            for (const auto pi : rxn.productIndices) { dydt[pi] += rate; }
        }
    }

    for (const auto idx : delayedRxnIndices_) {
        const auto& rxn = compiledRxns_[idx];
        const double currentRate = rxn.isFunctional
            ? functionalRateCoefficients_[idx] : rxn.rateConstant;
        const double initiationFlux = reactionFlux(rxn, currentRate, y);
        if (!rxn.nonConsuming) {
            for (const auto ri : rxn.reactantIndices) dydt[ri] -= initiationFlux;
        }

        std::optional<SimulationSession> fallbackSession;
        const auto* session = activeSimulationSession_;
        if (!session) {
            fallbackSession = network_.snapshotSimulationSession();
            session = &*fallbackSession;
        }
        if (session && t >= session->startTime + rxn.delay) {
            const double delayedTimeValue = t - rxn.delay;
            const auto delayedState = historyStateAt(delayedTimeValue);
            double delayedRate = rxn.rateConstant;
            if (rxn.sourceRateExpr) {
                delayedRate = evaluateExpressionWithHistory(
                    *rxn.sourceRateExpr, delayedTimeValue, delayedState.data(),
                    false, /*preferLiveEventParameters=*/false);
            } else if (rxn.isFunctional) {
                std::vector<double> rates(compiledRxns_.size(), 0.0);
                std::vector<double> groups;
                evaluateFunctionalRateCoefficients(
                    delayedTimeValue, delayedState.data(), rates.data(), groups,
                    false, false, /*preferLiveEventParameters=*/false);
                delayedRate = rates[idx];
            }
            const double completionFlux =
                reactionFlux(rxn, delayedRate, delayedState.data());
            if (rxn.nonConsuming) {
                for (const auto ri : rxn.reactantIndices) dydt[ri] -= completionFlux;
            }
            for (const auto pi : rxn.productIndices) dydt[pi] += completionFlux;
        }
    }

    // Zero derivatives for fixed (constant) species
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        if (fixedSpecies_[i]) {
            dydt[i] = 0.0;
        }
    }
}

double OdeIntegrator::reactionFlux(const CompiledReaction& reaction,
                                  double rateCoefficient,
                                  const double* state) const {
    double flux = rateCoefficient;
    if (!reaction.isAbsoluteFlux) {
        for (const auto reactant : reaction.reactantIndices) {
            flux *= state[reactant];
        }
    }
    return flux;
}

std::vector<double> OdeIntegrator::historyStateAt(
    double time, const SimulationSession* sessionOverride) const {
    std::optional<SimulationSession> fallbackSession;
    const auto* session = sessionOverride ? sessionOverride : activeSimulationSession_;
    if (!session) {
        fallbackSession = network_.snapshotSimulationSession();
        session = &*fallbackSession;
    }
    if (!session || session->history.empty()) {
        std::vector<double> initial(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            initial[i] = network_.species.get(i).getAmount();
        }
        return initial;
    }
    const auto& history = session->history;
    if (time <= history.front().time) return history.front().state;
    if (time >= history.back().time) return history.back().state;

    auto right = std::upper_bound(
        history.begin(), history.end(), time,
        [](double query, const SimulationSession::HistoryPoint& point) {
            return query < point.time;
        });
    if (right == history.begin()) return right->state;
    const auto left = std::prev(right);
    if (time <= left->time) return left->state;
    if (right == history.end()) return left->state;
    if (session->piecewiseConstantHistory) return left->state;
    const double width = right->time - left->time;
    if (!(width > 0.0)) return right->state;
    const double x = (time - left->time) / width;
    const double x2 = x * x;
    const double x3 = x2 * x;
    const double h00 = 2 * x3 - 3 * x2 + 1;
    const double h10 = x3 - 2 * x2 + x;
    const double h01 = -2 * x3 + 3 * x2;
    const double h11 = x3 - x2;
    std::vector<double> result(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        result[i] = h00 * left->state[i] + h10 * width * left->derivative[i] +
                    h01 * right->state[i] + h11 * width * right->derivative[i];
    }
    return result;
}

double OdeIntegrator::evaluateCompartmentVolume(
    const ast::Compartment& comp, double time, const double* state,
    const std::unordered_map<std::string, double>& eventValues,
    const std::vector<double>* presetGroupValues) const {
    if (!comp.getVolumeExpression().has_value()) {
        return comp.getVolume();
    }
    std::vector<double> localGroupValues;
    const std::vector<double>* groupsPtr = presetGroupValues;
    if (groupsPtr == nullptr && state != nullptr) {
        updateGroups(state, localGroupValues);
        groupsPtr = &localGroupValues;
    }
    const double modelTime = expressionClock(time);
    std::function<double(const std::string&)> resolver;
    resolver = [&](const std::string& name) -> double {
        if (isClockSymbol(name)) return modelTime;
        if (groupsPtr != nullptr) {
            const auto obsIt = observableIndex_.find(name);
            if (obsIt != observableIndex_.end() &&
                obsIt->second < groupsPtr->size()) {
                return (*groupsPtr)[obsIt->second];
            }
        }
        if (eventValues.find(name) != eventValues.end() ||
            model_.getParameters().contains(name)) {
            return evaluateParameterWithEventState(name, time, eventValues);
        }
        if (functionIndex_.find(name) != functionIndex_.end()) {
            return functionEvaluator_.evaluate(
                ast::Expression::identifier(name), resolver, modelTime);
        }
        return evaluateParameterWithEventState(name, time, eventValues);
    };
    return functionEvaluator_.evaluate(*comp.getVolumeExpression(), resolver, modelTime);
}

void OdeIntegrator::populateHistoryParameters(
    double time, const std::vector<double>& state,
    const std::unordered_map<std::string, double>& eventValues,
    std::unordered_map<std::string, double>& parameters) const {
    for (const auto& parameter : model_.getParameters().all()) {
        try {
            parameters[parameter.getName()] =
                evaluateParameterWithEventState(
                    parameter.getName(), time, eventValues);
        } catch (...) {}
    }
    const auto& compartments = model_.getCompartments();
    const bool anyExpr = std::any_of(
        compartments.begin(), compartments.end(),
        [](const ast::Compartment& c) { return c.getVolumeExpression().has_value(); });
    std::vector<double> groupValues;
    const double* statePtr = state.size() == nSpecies_ ? state.data() : nullptr;
    if (anyExpr && statePtr != nullptr) {
        updateGroups(statePtr, groupValues);
    }
    for (const auto& comp : compartments) {
        double vol = comp.getVolume();
        if (comp.getVolumeExpression().has_value()) {
            try {
                vol = evaluateCompartmentVolume(
                    comp, time, statePtr, eventValues,
                    statePtr != nullptr ? &groupValues : nullptr);
            } catch (...) {}
        }
        parameters[std::string(kCompartmentVolumePrefix) + comp.getName()] = vol;
    }
}

std::unordered_map<std::string, double> OdeIntegrator::historyParametersAt(
    double time, const SimulationSession* sessionOverride) const {
    std::optional<SimulationSession> fallbackSession;
    const auto* session = sessionOverride ? sessionOverride : activeSimulationSession_;
    if (!session) {
        fallbackSession = network_.snapshotSimulationSession();
        session = &*fallbackSession;
    }
    if (!session || session->history.empty()) return {};
    const auto& history = session->history;
    if (time <= history.front().time) return history.front().parameters;
    const double backTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(time), std::abs(history.back().time));
    if (time > history.back().time + backTol) {
        std::unordered_map<std::string, double> current;
        static const std::unordered_map<std::string, double> noEventValues;
        const auto& eventValues = activeSimulationSession_
            ? activeSimulationSession_->eventParameterValues
            : noEventValues;
        populateHistoryParameters(time, session->state, eventValues, current);
        return current;
    }
    auto right = std::upper_bound(
        history.begin(), history.end(), time,
        [](double query, const SimulationSession::HistoryPoint& point) {
            return query < point.time;
        });
    if (right == history.end()) return history.back().parameters;
    if (right == history.begin()) return right->parameters;
    const auto left = std::prev(right);
    if (time <= left->time ||
        !(right->time > left->time)) return left->parameters;
    const double fraction = (time - left->time) / (right->time - left->time);
    auto values = left->parameters;
    for (const auto& [name, rightValue] : right->parameters) {
        const auto found = left->parameters.find(name);
        if (found != left->parameters.end()) {
            values[name] = found->second + fraction * (rightValue - found->second);
        } else {
            values[name] = rightValue;
        }
    }
    return values;
}

double OdeIntegrator::evaluateExpressionWithHistory(
    const ast::Expression& expression, double time, const double* state,
    bool discreteReactantCounts,
    bool preferLiveEventParameters) const {
    const auto parameters = historyParametersAt(time);
    std::vector<double> groupValues;
    updateGroups(state, groupValues);
    return evaluateExpressionWithHistoryPrepared(
        expression, time, state, parameters, groupValues,
        discreteReactantCounts, preferLiveEventParameters);
}

double OdeIntegrator::evaluateExpressionWithHistoryPrepared(
    const ast::Expression& expression, double time, const double* state,
    const std::unordered_map<std::string, double>& parameters,
    const std::vector<double>& groupValues,
    bool discreteReactantCounts,
    bool preferLiveEventParameters,
    const SimulationSession* sessionOverride) const {
    const auto* session = sessionOverride ? sessionOverride : activeSimulationSession_;
    double historyStart = 0.0;
    if (session != nullptr) {
        historyStart = !session->history.empty()
            ? session->history.front().time
            : session->startTime;
    } else {
        const auto fallback = network_.snapshotSimulationSession();
        if (!fallback.history.empty()) {
            historyStart = fallback.history.front().time;
        } else if (fallback.initialized) {
            historyStart = fallback.startTime;
        }
    }

    std::function<double(const ast::Expression&, double, const double*,
                         const std::unordered_map<std::string, double>&, bool,
                         const std::vector<double>*)> evaluateAt;
    evaluateAt = [&](const ast::Expression& current, double currentTime,
                     const double* currentState,
                     const std::unordered_map<std::string, double>& currentParameters,
                     bool useCurrentEventValues,
                     const std::vector<double>* presetGroupValues) {
        std::vector<double> localGroupValues;
        if (presetGroupValues == nullptr) {
            updateGroups(currentState, localGroupValues);
            presetGroupValues = &localGroupValues;
        }
        const auto& currentGroupValues = *presetGroupValues;
        const double currentModelTime = expressionClock(currentTime);
        const auto resolver = [&](const std::string& name) -> double {
            if (isClockSymbol(name)) return currentModelTime;
            if (name.rfind("__hill_active_", 0) == 0) {
                try {
                    const std::size_t idx = static_cast<std::size_t>(std::stoul(name.substr(14)));
                    if (idx < nSpecies_) {
                        if (hillExhaustionModeActive_ && idx < hillSubstrateExhausted_.size()) {
                            return hillSubstrateExhausted_[idx] ? 0.0 : 1.0;
                        }
                        return (currentState[idx] > 0.0) ? 1.0 : 0.0;
                    }
                } catch (...) {}
                return 0.0;
            }
            if (name.rfind("__substrate_", 0) == 0) {
                const std::string rest = name.substr(12);
                const auto marker = rest.find("_off");
                const auto indexText = marker == std::string::npos
                    ? rest : rest.substr(0, marker);
                try {
                    const auto index = static_cast<std::size_t>(std::stoul(indexText));
                    if (index < nSpecies_) {
                        double value = currentState[index];
                        if (marker != std::string::npos && discreteReactantCounts) {
                            const double offset = std::stod(rest.substr(marker + 4));
                            value = std::max(0.0, value - offset);
                        }
                        return value;
                    }
                } catch (...) {}
                return 0.0;
            }
            if (name.rfind("__tfun_", 0) == 0 && name.size() > 9 &&
                name.substr(name.size() - 2) == "__") {
                const auto atPos = name.find("_AT_");
                if (atPos != std::string::npos) {
                    const auto tfunName = name.substr(7, atPos - 7);
                    try {
                        const double value = std::stod(
                            name.substr(atPos + 4, name.size() - atPos - 6));
                        double tfunOut = 0.0;
                        if (resolveTfunEntry(tfunName, value, tfunOut)) {
                            return tfunOut;
                        }
                        throw std::runtime_error("TFUN table '" + tfunName + "' is not loaded");
                    } catch (const std::invalid_argument&) {
                    } catch (const std::out_of_range&) {}
                }
                const auto tfunName = name.substr(7, name.size() - 9);
                double tfunOut = 0.0;
                if (resolveTfunEntry(tfunName, currentModelTime, tfunOut)) {
                    return tfunOut;
                }
                throw std::runtime_error("TFUN table '" + tfunName + "' is not loaded");
            }
            const auto observable = observableIndex_.find(name);
            if (observable != observableIndex_.end() &&
                observable->second < currentGroupValues.size()) {
                return currentGroupValues[observable->second];
            }
            static const std::unordered_map<std::string, double> noEventValues;
            const auto& eventValues = activeSimulationSession_
                ? activeSimulationSession_->eventParameterValues
                : noEventValues;
            if (useCurrentEventValues && preferLiveEventParameters &&
                !eventValues.empty() &&
                eventDependentParameterNames_.find(name) !=
                    eventDependentParameterNames_.end()) {
                return evaluateParameterWithEventState(
                    name, currentTime, eventValues);
            }
            if (name.rfind(kCompartmentVolumePrefix, 0) == 0) {
                if (!(useCurrentEventValues && preferLiveEventParameters)) {
                    const auto histVol = currentParameters.find(name);
                    if (histVol != currentParameters.end()) {
                        return histVol->second;
                    }
                }
                const std::string compName = name.substr(std::strlen(kCompartmentVolumePrefix));
                for (const auto& comp : model_.getCompartments()) {
                    if (comp.getName() == compName) {
                        if (comp.getVolumeExpression().has_value()) {
                            return evaluateCompartmentVolume(
                                comp, currentTime, currentState,
                                useCurrentEventValues ? eventValues : noEventValues,
                                &currentGroupValues);
                        }
                        return comp.getVolume();
                    }
                }
            }
            const auto historicalParameter = currentParameters.find(name);
            if (historicalParameter != currentParameters.end()) {
                return historicalParameter->second;
            }
            if (useCurrentEventValues && !eventValues.empty() &&
                eventDependentParameterNames_.find(name) !=
                    eventDependentParameterNames_.end()) {
                return evaluateParameterWithEventState(
                    name, currentTime, eventValues);
            }
            return evaluateParameterWithEventState(
                name, currentTime,
                useCurrentEventValues ? eventValues : noEventValues);
        };
        const ast::Expression::DelayedEvaluator delayed =
            [&](const ast::Expression& delayedExpression, double delayedTime) {
                // SBML L3V2 Core Sec. 3.4.6-3.4.8: for t - tau <= t0, state
                // and historical parameter lookup clamps to the initial t0
                // limit, while the expression's own clock symbol evaluates
                // at the requested historical time t - tau.
                const double clampedTime = std::max(historyStart, delayedTime);
                std::vector<double> delayedState;
                // When tau is smaller than CVODE's current step h, clampedTime
                // lies strictly between the last accepted history point t1 and
                // the current trial point (currentTime, currentState).
                // Interpolate instead of clamping to stale history.back().state.
                if (session != nullptr && !session->history.empty() &&
                    currentState != nullptr &&
                    clampedTime > session->history.back().time &&
                    currentTime > session->history.back().time) {
                    if (clampedTime >= currentTime) {
                        delayedState.assign(currentState, currentState + nSpecies_);
                    } else {
                        const auto& history = session->history;
                        const auto& p1 = history.back();
                        const double t1 = p1.time;
                        const double t2 = currentTime;
                        const double h1 = t2 - t1;
                        const double dt = clampedTime - t1;
                        bool useCubic = false;
                        double t0 = 0.0;
                        double h0 = 0.0;
                        if (history.size() >= 2) {
                            t0 = history[history.size() - 2].time;
                            h0 = t1 - t0;
                            if (h0 > 0.0 && h1 > 0.0 && (t2 - t0) > 0.0 &&
                                h1 / h0 <= 10.0 && h0 / h1 <= 10.0) {
                                useCubic = true;
                            }
                        }
                        delayedState.resize(nSpecies_);
                        if (useCubic) {
                            // 4-point cubic Hermite Newton divided differences
                            // on (t0, t1, t1, t2) matching y0, y1, y1', y2.
                            const auto& p0 = history[history.size() - 2];
                            const double invH1 = 1.0 / h1;
                            const double invH0 = 1.0 / h0;
                            const double invSpan = 1.0 / (t2 - t0);
                            const double dt2 = dt * dt;
                            const double dt2_m_t2 = dt2 * (clampedTime - t2);
                            for (std::size_t i = 0; i < nSpecies_; ++i) {
                                const double y0 = p0.state[i];
                                const double y1 = p1.state[i];
                                const double d1 = p1.derivative[i];
                                const double y2 = currentState[i];
                                const double f12 = (y2 - y1) * invH1;
                                const double f112 = (f12 - d1) * invH1;
                                const double f01 = (y1 - y0) * invH0;
                                const double f011 = (d1 - f01) * invH0;
                                const double f0112 = (f112 - f011) * invSpan;
                                delayedState[i] =
                                    y1 + d1 * dt + f112 * dt2 + f0112 * dt2_m_t2;
                            }
                        } else {
                            // Quadratic Hermite on (t1, y1, y1') and (t2, y2).
                            const double s = dt / h1;
                            const double s2 = s * s;
                            for (std::size_t i = 0; i < nSpecies_; ++i) {
                                const double y1 = p1.state[i];
                                const double d1 = p1.derivative[i];
                                const double y2 = currentState[i];
                                delayedState[i] =
                                    y1 + dt * d1 + s2 * (y2 - y1 - h1 * d1);
                            }
                        }
                    }
                } else {
                    delayedState = historyStateAt(clampedTime, session);
                }
                const auto delayedParameters = historyParametersAt(clampedTime, session);
                return evaluateAt(delayedExpression, delayedTime,
                                  delayedState.data(), delayedParameters, false,
                                  nullptr);
            };
        return functionEvaluator_.evaluate(current, resolver, currentModelTime, delayed);
    };
    return evaluateAt(expression, time, state, parameters, true, &groupValues);
}

void OdeIntegrator::recordHistoryPoint(double time,
                                       const std::vector<double>& state) {
    recordHistoryPointAtDerivTime(time, time, state, false);
}

void OdeIntegrator::recordHistoryPointAtDerivTime(
    double time, double derivTime, const std::vector<double>& state,
    bool appendDuplicate) {
    auto* session = activeSimulationSession_;
    if (!session) return;
    std::vector<double> derivative(nSpecies_, 0.0);
    derivs(derivTime, state.data(), derivative.data());
    SimulationSession::HistoryPoint point;
    point.time = time;
    point.state = state;
    point.derivative = std::move(derivative);
    populateHistoryParameters(derivTime, state, session->eventParameterValues,
                              point.parameters);
    if (!appendDuplicate && !session->history.empty() &&
        !(time > session->history.back().time)) {
        session->history.back() = std::move(point);
    } else {
        session->history.push_back(std::move(point));
    }
}

void OdeIntegrator::recordHistoryJump(double time,
                                      const std::vector<double>& state) {
    auto* session = activeSimulationSession_;
    if (!session) return;
    std::vector<double> derivative(nSpecies_, 0.0);
    derivs(time, state.data(), derivative.data());
    SimulationSession::HistoryPoint point;
    point.time = time;
    point.state = state;
    point.derivative = std::move(derivative);
    populateHistoryParameters(time, state, session->eventParameterValues,
                              point.parameters);
    session->history.push_back(std::move(point));
    const double discTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(time),
                 session->discontinuities.empty()
                     ? 0.0
                     : std::abs(session->discontinuities.back()));
    if (session->discontinuities.empty() ||
        std::abs(session->discontinuities.back() - time) > discTol) {
        session->discontinuities.push_back(time);
    }
}

void OdeIntegrator::cvodeDerivs(double t, const double* y, double* dydt) const {
    if (cvodeStateScale_.size() != nSpecies_) {
        derivs(t, y, dydt);
        return;
    }

    cvodePhysicalState_.resize(nSpecies_);
    cvodePhysicalDerivatives_.resize(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        cvodePhysicalState_[i] = y[i] * cvodeStateScale_[i];
    }
    derivs(t, cvodePhysicalState_.data(), cvodePhysicalDerivatives_.data());
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        dydt[i] = cvodePhysicalDerivatives_[i] / cvodeStateScale_[i];
    }
}

bool OdeIntegrator::canUseAnalyticalMassActionJacobian() const noexcept {
    return nSpecies_ > 0 && !hasFunctionalRates_ &&
           delayedRxnIndices_.empty() && algebraicResiduals_.empty();
}

namespace {

std::string toLowerAsciiCopy(const std::string& input) {
    std::string out = input;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

void evalSatWithPartials(double vmax, double km, double s,
                         double& val, double& dVmax, double& dKm, double& dS) {
    val = ast::builtins::evaluateSaturation(vmax, km, s);
    dVmax = 0.0;
    dKm = 0.0;
    dS = 0.0;
    if (!std::isfinite(val)) return;
    if (km >= 0.0 && s <= 0.0) return;
    const double scale = std::max(std::abs(km), std::abs(s));
    if (scale == 0.0) return;
    const double kHat = km / scale;
    const double sHat = s / scale;
    const double denomHat = kHat + sHat;
    if (denomHat == 0.0) return;
    const double denomSq = denomHat * denomHat;
    dVmax = sHat / denomHat;
    dKm = -(vmax / scale) * (sHat / denomSq);
    dS = (vmax / scale) * (kHat / denomSq);
}

void evalMM4WithPartials(double kcat, double km, double st, double et,
                         double& val, double& dKcat, double& dKm,
                         double& dSt, double& dEt) {
    val = ast::builtins::evaluateMichaelisMenten4(kcat, km, st, et);
    dKcat = 0.0;
    dKm = 0.0;
    dSt = 0.0;
    dEt = 0.0;
    if (!std::isfinite(val)) return;
    if (st <= 0.0 || et <= 0.0) return;
    if (km == 0.0) {
        const double mn = std::min(st, et);
        dKcat = mn;
        dSt = (st < et) ? kcat : 0.0;
        dEt = (et < st) ? kcat : 0.0;
        return;
    }
    if (km > 0.0) {
        const double c = ast::builtins::evaluateMichaelisMenten4(1.0, km, st, et);
        const double m = std::max({km, st, et});
        if (m == 0.0) return;
        const double kHat = km / m;
        const double sHat = st / m;
        const double eHat = et / m;
        const double bHat = sHat - kHat - eHat;
        const double disc = bHat * bHat + 4.0 * sHat * kHat;
        const double d = m * ((disc > 0.0) ? std::sqrt(disc) : 0.0);
        dKcat = c;
        if (d > 0.0) {
            dKm = -kcat * (c / d);
            dSt = kcat * ((et - c) / d);
            dEt = kcat * ((st - c) / d);
        }
    }
}

void evalHillWithPartials(double vmax, double kh, double n, double s,
                          double& val, double& dVmax, double& dKh,
                          double& dN, double& dS) {
    val = ast::builtins::evaluateHillRate(vmax, kh, n, s);
    dVmax = 0.0;
    dKh = 0.0;
    dN = 0.0;
    dS = 0.0;
    if (!std::isfinite(val) || s <= 0.0) return;
    if (kh == 0.0) {
        if (n > 0.0) dVmax = 1.0;
        else if (n == 0.0) dVmax = 0.5;
        return;
    }
    if (kh > 0.0) {
        if (n == 0.0) {
            dVmax = 0.5;
            dN = 0.25 * vmax * (std::log(s) - std::log(kh));
            return;
        }
        const double logDiff = std::log(s) - std::log(kh);
        const double logRatio = n * logDiff;
        double sigma = 0.0;
        double oneMinusSigma = 0.0;
        if (logRatio >= 0.0) {
            const double e = std::exp(-logRatio);
            sigma = 1.0 / (1.0 + e);
            oneMinusSigma = e / (1.0 + e);
        } else {
            const double e = std::exp(logRatio);
            sigma = e / (1.0 + e);
            oneMinusSigma = 1.0 / (1.0 + e);
        }
        const double w = vmax * sigma * oneMinusSigma;
        dVmax = sigma;
        dS = w * (n / s);
        dKh = -w * (n / kh);
        dN = w * logDiff;
    }
}

} // namespace

bool OdeIntegrator::compileDiffExpression(const ast::Expression& expr,
                                          CompiledDiffExpr& out) const {
    out = CompiledDiffExpr{};
    ast::Expression expanded;
    try {
        expanded = functionEvaluator_.expandFunctions(expr);
    } catch (...) {
        return false;
    }

    std::unordered_map<std::string, std::size_t> paramSlot;
    std::unordered_map<std::size_t, std::size_t> obsSlot;
    std::unordered_map<std::size_t, std::size_t> spSlot;

    const auto addNode = [&](DiffNode node) -> std::size_t {
        const std::size_t idx = out.nodes.size();
        out.nodes.push_back(std::move(node));
        return idx;
    };

    const auto getParamSlot = [&](const std::string& name) -> std::size_t {
        const auto it = paramSlot.find(name);
        if (it != paramSlot.end()) return it->second;
        const std::size_t slot = out.paramNames.size();
        out.paramNames.push_back(name);
        paramSlot.emplace(name, slot);
        return slot;
    };
    const auto getObsSlot = [&](std::size_t globalObsIdx) -> std::size_t {
        const auto it = obsSlot.find(globalObsIdx);
        if (it != obsSlot.end()) return it->second;
        const std::size_t slot = out.obsDeps.size();
        out.obsDeps.push_back(globalObsIdx);
        obsSlot.emplace(globalObsIdx, slot);
        return slot;
    };
    const auto getSpeciesSlot = [&](std::size_t globalSpIdx) -> std::size_t {
        const auto it = spSlot.find(globalSpIdx);
        if (it != spSlot.end()) return it->second;
        const std::size_t slot = out.speciesDeps.size();
        out.speciesDeps.push_back(globalSpIdx);
        spSlot.emplace(globalSpIdx, slot);
        return slot;
    };

    std::function<std::optional<std::size_t>(const ast::Expression&, int)> lower;
    lower = [&](const ast::Expression& e, int depth) -> std::optional<std::size_t> {
        if (depth > 256) return std::nullopt;
        switch (e.kind()) {
            case ast::ExpressionKind::Number: {
                DiffNode n;
                n.op = DiffNode::Op::Const;
                n.constVal = e.numberValue();
                return addNode(n);
            }
            case ast::ExpressionKind::Identifier: {
                const std::string& name = e.name();
                if (isClockSymbol(name)) {
                    DiffNode n;
                    n.op = DiffNode::Op::Clock;
                    return addNode(n);
                }
                if (name.rfind("__tfun_", 0) == 0 ||
                    name.rfind("__hill_active_", 0) == 0) {
                    return std::nullopt;
                }
                if (name.rfind("__substrate_", 0) == 0) {
                    const std::string rest = name.substr(12);
                    const std::size_t marker = rest.find("_off");
                    const std::string indexText =
                        (marker == std::string::npos) ? rest : rest.substr(0, marker);
                    std::size_t idx = 0;
                    try {
                        idx = static_cast<std::size_t>(std::stoul(indexText));
                    } catch (...) {
                        return std::nullopt;
                    }
                    if (idx >= nSpecies_) return std::nullopt;
                    DiffNode n;
                    n.op = DiffNode::Op::Species;
                    n.dependsOnState = true;
                    n.a = getSpeciesSlot(idx);
                    return addNode(n);
                }
                const auto obsIt = observableIndex_.find(name);
                if (obsIt != observableIndex_.end()) {
                    DiffNode n;
                    n.op = DiffNode::Op::Observable;
                    n.dependsOnState = true;
                    n.a = getObsSlot(obsIt->second);
                    return addNode(n);
                }
                if (name.rfind(kCompartmentVolumePrefix, 0) == 0) {
                    const std::string compName =
                        name.substr(std::strlen(kCompartmentVolumePrefix));
                    for (const auto& comp : model_.getCompartments()) {
                        if (comp.getName() == compName) {
                            if (comp.getVolumeExpression().has_value()) {
                                ast::Expression volExpanded;
                                try {
                                    volExpanded = functionEvaluator_.expandFunctions(
                                        *comp.getVolumeExpression());
                                } catch (...) {
                                    return std::nullopt;
                                }
                                return lower(volExpanded, depth + 1);
                            }
                            DiffNode n;
                            n.op = DiffNode::Op::Const;
                            n.constVal = comp.getVolume();
                            return addNode(n);
                        }
                    }
                    return std::nullopt;
                }
                if (model_.getParameters().contains(name) ||
                    eventDependentParameterNames_.find(name) !=
                        eventDependentParameterNames_.end()) {
                    DiffNode n;
                    n.op = DiffNode::Op::Parameter;
                    n.a = getParamSlot(name);
                    return addNode(n);
                }
                if (name == "pi" || name == "PI") {
                    DiffNode n;
                    n.op = DiffNode::Op::Const;
                    n.constVal = 3.14159265358979323846;
                    return addNode(n);
                }
                if (name == "e" || name == "E") {
                    DiffNode n;
                    n.op = DiffNode::Op::Const;
                    n.constVal = 2.71828182845904523536;
                    return addNode(n);
                }
                return std::nullopt;
            }
            case ast::ExpressionKind::ObservableRef: {
                if (!e.args().empty()) return std::nullopt;
                const auto obsIt = observableIndex_.find(e.name());
                if (obsIt == observableIndex_.end()) return std::nullopt;
                DiffNode n;
                n.op = DiffNode::Op::Observable;
                n.dependsOnState = true;
                n.a = getObsSlot(obsIt->second);
                return addNode(n);
            }
            case ast::ExpressionKind::Unary: {
                if (e.args().size() != 1) return std::nullopt;
                const auto child = lower(e.args()[0], depth + 1);
                if (!child.has_value()) return std::nullopt;
                if (e.name() == "+") return *child;
                if (e.name() == "-") {
                    DiffNode n;
                    n.op = DiffNode::Op::Neg;
                    n.a = *child;
                    n.dependsOnState = out.nodes[*child].dependsOnState;
                    return addNode(n);
                }
                if (e.name() == "!" || e.name() == "~") {
                    DiffNode n;
                    n.op = DiffNode::Op::Not;
                    n.a = *child;
                    n.dependsOnState = out.nodes[*child].dependsOnState;
                    if (n.dependsOnState) out.hasConditional = true;
                    return addNode(n);
                }
                return std::nullopt;
            }
            case ast::ExpressionKind::Binary: {
                if (e.args().size() != 2) return std::nullopt;
                const auto lhs = lower(e.args()[0], depth + 1);
                const auto rhs = lower(e.args()[1], depth + 1);
                if (!lhs.has_value() || !rhs.has_value()) return std::nullopt;
                DiffNode n;
                n.a = *lhs;
                n.b = *rhs;
                n.dependsOnState =
                    out.nodes[*lhs].dependsOnState || out.nodes[*rhs].dependsOnState;
                if (e.name() == "+") n.op = DiffNode::Op::Add;
                else if (e.name() == "-") n.op = DiffNode::Op::Sub;
                else if (e.name() == "*") n.op = DiffNode::Op::Mul;
                else if (e.name() == "/") n.op = DiffNode::Op::Div;
                else if (e.name() == "^" || e.name() == "**") n.op = DiffNode::Op::Pow;
                else if (e.name() == "==") { n.op = DiffNode::Op::Eq; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "!=" || e.name() == "~=") { n.op = DiffNode::Op::Ne; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "<") { n.op = DiffNode::Op::Lt; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "<=") { n.op = DiffNode::Op::Le; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == ">") { n.op = DiffNode::Op::Gt; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == ">=") { n.op = DiffNode::Op::Ge; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "&&") { n.op = DiffNode::Op::And; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "||") { n.op = DiffNode::Op::Or; if (n.dependsOnState) out.hasConditional = true; }
                else if (e.name() == "^^") { n.op = DiffNode::Op::Xor; if (n.dependsOnState) out.hasConditional = true; }
                else return std::nullopt;
                return addNode(n);
            }
            case ast::ExpressionKind::Function: {
                const std::string fn = toLowerAsciiCopy(e.name());
                const auto& args = e.args();
                if ((fn == "time" || (fn == "t" && isClockSymbol("t"))) &&
                    args.empty()) {
                    DiffNode n;
                    n.op = DiffNode::Op::Clock;
                    return addNode(n);
                }
                if (fn == "pi" && args.empty()) {
                    DiffNode n;
                    n.op = DiffNode::Op::Const;
                    n.constVal = 3.14159265358979323846;
                    return addNode(n);
                }
                if (fn == "e" && args.empty()) {
                    DiffNode n;
                    n.op = DiffNode::Op::Const;
                    n.constVal = 2.71828182845904523536;
                    return addNode(n);
                }
                if (args.size() == 1) {
                    const auto a0 = lower(args[0], depth + 1);
                    if (!a0.has_value()) return std::nullopt;
                    DiffNode n;
                    n.a = *a0;
                    n.dependsOnState = out.nodes[*a0].dependsOnState;
                    if (fn == "exp") n.op = DiffNode::Op::Exp;
                    else if (fn == "ln") n.op = DiffNode::Op::Ln;
                    else if (fn == "log10") n.op = DiffNode::Op::Log10;
                    else if (fn == "log2") n.op = DiffNode::Op::Log2;
                    else if (fn == "sqrt") n.op = DiffNode::Op::Sqrt;
                    else if (fn == "sin") n.op = DiffNode::Op::Sin;
                    else if (fn == "cos") n.op = DiffNode::Op::Cos;
                    else if (fn == "tan") n.op = DiffNode::Op::Tan;
                    else if (fn == "asin") n.op = DiffNode::Op::Asin;
                    else if (fn == "acos") n.op = DiffNode::Op::Acos;
                    else if (fn == "atan") n.op = DiffNode::Op::Atan;
                    else if (fn == "sinh") n.op = DiffNode::Op::Sinh;
                    else if (fn == "cosh") n.op = DiffNode::Op::Cosh;
                    else if (fn == "tanh") n.op = DiffNode::Op::Tanh;
                    else if (fn == "asinh") n.op = DiffNode::Op::Asinh;
                    else if (fn == "acosh") n.op = DiffNode::Op::Acosh;
                    else if (fn == "atanh") n.op = DiffNode::Op::Atanh;
                    else if (fn == "abs" || fn == "fabs") {
                        n.op = DiffNode::Op::Abs;
                        if (n.dependsOnState) out.hasConditional = true;
                    } else if (fn == "floor") {
                        n.op = DiffNode::Op::Floor;
                        if (n.dependsOnState) out.hasConditional = true;
                    } else if (fn == "ceil" || fn == "ceiling") {
                        n.op = DiffNode::Op::Ceil;
                        if (n.dependsOnState) out.hasConditional = true;
                    } else if (fn == "rint") {
                        n.op = DiffNode::Op::Rint;
                        if (n.dependsOnState) out.hasConditional = true;
                    } else if (fn == "sign") {
                        n.op = DiffNode::Op::Sign;
                        if (n.dependsOnState) out.hasConditional = true;
                    } else if (fn == "sum" || fn == "avg" || fn == "min" || fn == "max") {
                        return *a0;
                    } else return std::nullopt;
                    return addNode(n);
                }
                if ((fn == "min" || fn == "max") && args.size() >= 2) {
                    auto acc = lower(args[0], depth + 1);
                    if (!acc.has_value()) return std::nullopt;
                    for (std::size_t i = 1; i < args.size(); ++i) {
                        const auto rhs = lower(args[i], depth + 1);
                        if (!rhs.has_value()) return std::nullopt;
                        DiffNode cmp;
                        cmp.op = (fn == "min") ? DiffNode::Op::Min : DiffNode::Op::Max;
                        cmp.a = *acc;
                        cmp.b = *rhs;
                        cmp.dependsOnState =
                            out.nodes[*acc].dependsOnState || out.nodes[*rhs].dependsOnState;
                        if (cmp.dependsOnState) out.hasConditional = true;
                        acc = addNode(cmp);
                    }
                    return *acc;
                }
                if (fn == "if" && args.size() == 3) {
                    const auto cond = lower(args[0], depth + 1);
                    const auto tBranch = lower(args[1], depth + 1);
                    const auto fBranch = lower(args[2], depth + 1);
                    if (!cond.has_value() || !tBranch.has_value() || !fBranch.has_value()) {
                        return std::nullopt;
                    }
                    DiffNode n;
                    n.op = DiffNode::Op::If;
                    n.a = *cond;
                    n.b = *tBranch;
                    n.c = *fBranch;
                    n.dependsOnState =
                        out.nodes[*tBranch].dependsOnState || out.nodes[*fBranch].dependsOnState;
                    if (out.nodes[*cond].dependsOnState) {
                        out.hasConditional = true;
                    }
                    return addNode(n);
                }
                if ((fn == "sum" || fn == "avg") && !args.empty()) {
                    auto acc = lower(args[0], depth + 1);
                    if (!acc.has_value()) return std::nullopt;
                    for (std::size_t i = 1; i < args.size(); ++i) {
                        const auto rhs = lower(args[i], depth + 1);
                        if (!rhs.has_value()) return std::nullopt;
                        DiffNode add;
                        add.op = DiffNode::Op::Add;
                        add.a = *acc;
                        add.b = *rhs;
                        add.dependsOnState =
                            out.nodes[*acc].dependsOnState || out.nodes[*rhs].dependsOnState;
                        acc = addNode(add);
                    }
                    if (fn == "avg") {
                        DiffNode denom;
                        denom.op = DiffNode::Op::Const;
                        denom.constVal = static_cast<double>(args.size());
                        const std::size_t dIdx = addNode(denom);
                        DiffNode div;
                        div.op = DiffNode::Op::Div;
                        div.a = *acc;
                        div.b = dIdx;
                        div.dependsOnState = out.nodes[*acc].dependsOnState;
                        acc = addNode(div);
                    }
                    return *acc;
                }
                if (fn == "functionproduct" && args.size() == 2) {
                    const auto a0 = lower(args[0], depth + 1);
                    const auto a1 = lower(args[1], depth + 1);
                    if (!a0.has_value() || !a1.has_value()) return std::nullopt;
                    DiffNode n;
                    n.op = DiffNode::Op::Mul;
                    n.a = *a0;
                    n.b = *a1;
                    n.dependsOnState =
                        out.nodes[*a0].dependsOnState || out.nodes[*a1].dependsOnState;
                    return addNode(n);
                }
                if (fn == "arrhenius" && args.size() == 2) {
                    const auto phi = lower(args[0], depth + 1);
                    const auto ea = lower(args[1], depth + 1);
                    if (!phi.has_value() || !ea.has_value()) return std::nullopt;
                    DiffNode neg;
                    neg.op = DiffNode::Op::Neg;
                    neg.a = *ea;
                    neg.dependsOnState = out.nodes[*ea].dependsOnState;
                    const std::size_t negIdx = addNode(neg);
                    DiffNode ex;
                    ex.op = DiffNode::Op::Exp;
                    ex.a = negIdx;
                    ex.dependsOnState = out.nodes[negIdx].dependsOnState;
                    return addNode(ex);
                }
                if ((fn == "sat" || fn == "mm") && args.size() == 3) {
                    const auto a0 = lower(args[0], depth + 1);
                    const auto a1 = lower(args[1], depth + 1);
                    const auto a2 = lower(args[2], depth + 1);
                    if (!a0.has_value() || !a1.has_value() || !a2.has_value()) {
                        return std::nullopt;
                    }
                    DiffNode n;
                    n.op = DiffNode::Op::Sat;
                    n.a = *a0;
                    n.b = *a1;
                    n.c = *a2;
                    n.dependsOnState = out.nodes[*a0].dependsOnState ||
                                       out.nodes[*a1].dependsOnState ||
                                       out.nodes[*a2].dependsOnState;
                    return addNode(n);
                }
                if (fn == "mm" && args.size() == 4) {
                    const auto a0 = lower(args[0], depth + 1);
                    const auto a1 = lower(args[1], depth + 1);
                    const auto a2 = lower(args[2], depth + 1);
                    const auto a3 = lower(args[3], depth + 1);
                    if (!a0.has_value() || !a1.has_value() ||
                        !a2.has_value() || !a3.has_value()) {
                        return std::nullopt;
                    }
                    DiffNode n;
                    n.op = DiffNode::Op::MM4;
                    n.a = *a0;
                    n.b = *a1;
                    n.c = *a2;
                    n.d = *a3;
                    n.dependsOnState = out.nodes[*a0].dependsOnState ||
                                       out.nodes[*a1].dependsOnState ||
                                       out.nodes[*a2].dependsOnState ||
                                       out.nodes[*a3].dependsOnState;
                    return addNode(n);
                }
                if (fn == "hill" && args.size() == 4) {
                    const auto a0 = lower(args[0], depth + 1);
                    const auto a1 = lower(args[1], depth + 1);
                    const auto a2 = lower(args[2], depth + 1);
                    const auto a3 = lower(args[3], depth + 1);
                    if (!a0.has_value() || !a1.has_value() ||
                        !a2.has_value() || !a3.has_value()) {
                        return std::nullopt;
                    }
                    DiffNode n;
                    n.op = DiffNode::Op::Hill;
                    n.a = *a0;
                    n.b = *a1;
                    n.c = *a2;
                    n.d = *a3;
                    n.dependsOnState = out.nodes[*a0].dependsOnState ||
                                       out.nodes[*a1].dependsOnState ||
                                       out.nodes[*a2].dependsOnState ||
                                       out.nodes[*a3].dependsOnState;
                    return addNode(n);
                }
                return std::nullopt;
            }
            case ast::ExpressionKind::TableFunction:
                return std::nullopt;
        }
        return std::nullopt;
    };

    const auto root = lower(expanded, 0);
    if (!root.has_value() || out.nodes.empty()) {
        out = CompiledDiffExpr{};
        return false;
    }
    out.dependsOnState = out.nodes.back().dependsOnState;
    return true;
}

bool OdeIntegrator::ensureAnalyticalOdeDiffCache() const {
    if (nSpecies_ == 0 || !delayedRxnIndices_.empty() ||
        hasPositiveExpressionDelay_ || !hillSubstrateSpeciesRoots_.empty()) {
        return false;
    }
    if (diffCache_.odeAnalyzed &&
        diffCache_.odeGeneration == reactionCompileGeneration_) {
        return diffCache_.odeSupported;
    }
    diffCache_.odeGeneration = reactionCompileGeneration_;
    diffCache_.odeAnalyzed = true;
    diffCache_.odeHasConditional = false;
    diffCache_.functionalExprs.clear();

    if (!hasFunctionalRates_) {
        diffCache_.odeSupported = true;
        return true;
    }

    diffCache_.functionalExprs.resize(functionalRxnIndices_.size());
    for (std::size_t k = 0; k < functionalRxnIndices_.size(); ++k) {
        const auto& rxn = compiledRxns_[functionalRxnIndices_[k]];
        if (rxn.delay > 0.0) {
            diffCache_.functionalExprs.clear();
            diffCache_.odeSupported = false;
            diffCache_.odeHasConditional = false;
            return false;
        }
        const ast::Expression* exprPtr = nullptr;
        if (rxn.functionalRateExpr.has_value()) {
            exprPtr = &*rxn.functionalRateExpr;
        } else if (rxn.sourceRateExpr.has_value()) {
            exprPtr = &*rxn.sourceRateExpr;
        } else {
            diffCache_.functionalExprs.clear();
            diffCache_.odeSupported = false;
            diffCache_.odeHasConditional = false;
            return false;
        }
        if (!compileDiffExpression(*exprPtr, diffCache_.functionalExprs[k])) {
            diffCache_.functionalExprs.clear();
            diffCache_.odeSupported = false;
            diffCache_.odeHasConditional = false;
            return false;
        }
        if (diffCache_.functionalExprs[k].hasConditional) {
            diffCache_.odeHasConditional = true;
        }
    }
    diffCache_.odeSupported = true;
    return true;
}

bool OdeIntegrator::ensureAnalyticalIdaDiffCache() const {
    if (algebraicResiduals_.empty() || !ensureAnalyticalOdeDiffCache()) {
        return false;
    }
    if (diffCache_.idaAnalyzed &&
        diffCache_.algebraicGeneration == algebraicRuleGeneration_ &&
        diffCache_.odeGeneration == reactionCompileGeneration_) {
        return diffCache_.idaSupported;
    }
    diffCache_.algebraicGeneration = algebraicRuleGeneration_;
    diffCache_.idaAnalyzed = true;
    diffCache_.idaHasConditional = false;
    diffCache_.algebraicExprs.clear();
    diffCache_.algebraicExprs.resize(algebraicResiduals_.size());
    for (std::size_t k = 0; k < algebraicResiduals_.size(); ++k) {
        if (!compileDiffExpression(algebraicResiduals_[k],
                                   diffCache_.algebraicExprs[k])) {
            diffCache_.algebraicExprs.clear();
            diffCache_.idaSupported = false;
            diffCache_.idaHasConditional = false;
            return false;
        }
        if (diffCache_.algebraicExprs[k].hasConditional) {
            diffCache_.idaHasConditional = true;
        }
    }
    diffCache_.idaSupported = true;
    return true;
}

bool OdeIntegrator::canUseAnalyticalOdeJacobian() const {
    return algebraicResiduals_.empty() && ensureAnalyticalOdeDiffCache() &&
           !diffCache_.odeHasConditional;
}

bool OdeIntegrator::canUseAnalyticalIdaJacobian() const {
    return !algebraicResiduals_.empty() && ensureAnalyticalIdaDiffCache() &&
           !diffCache_.odeHasConditional && !diffCache_.idaHasConditional;
}

std::pair<double, double> OdeIntegrator::evalDiffExprDual(
    const CompiledDiffExpr& expr, double t,
    const double* yPhys, const double* vPhys,
    const std::vector<double>& groupVals,
    const std::vector<double>& groupDots) const {
    const std::size_t count = expr.nodes.size();
    auto& vals = diffCache_.nodeVals;
    auto& dots = diffCache_.nodeDots;
    if (vals.size() < count) vals.resize(count);
    if (dots.size() < count) dots.resize(count);

    static const std::unordered_map<std::string, double> noEventValues;
    const auto& eventValues = activeSimulationSession_
        ? activeSimulationSession_->eventParameterValues
        : noEventValues;
    const double modelTime = expressionClock(t);
    static const double kInvLn10 = 1.0 / std::log(10.0);
    static const double kInvLn2 = 1.0 / std::log(2.0);

    for (std::size_t i = 0; i < count; ++i) {
        const auto& node = expr.nodes[i];
        double v = 0.0;
        double d = 0.0;
        switch (node.op) {
            case DiffNode::Op::Const:
                v = node.constVal;
                break;
            case DiffNode::Op::Clock:
                v = modelTime;
                break;
            case DiffNode::Op::Parameter:
                v = evaluateParameterWithEventState(
                    expr.paramNames[node.a], t, eventValues);
                break;
            case DiffNode::Op::Observable: {
                const std::size_t gIdx = expr.obsDeps[node.a];
                v = groupVals[gIdx];
                d = groupDots[gIdx];
                break;
            }
            case DiffNode::Op::Species: {
                const std::size_t sIdx = expr.speciesDeps[node.a];
                v = yPhys[sIdx];
                d = vPhys[sIdx];
                break;
            }
            case DiffNode::Op::Neg:
                v = -vals[node.a];
                d = -dots[node.a];
                break;
            case DiffNode::Op::Add:
                v = vals[node.a] + vals[node.b];
                d = dots[node.a] + dots[node.b];
                break;
            case DiffNode::Op::Sub:
                v = vals[node.a] - vals[node.b];
                d = dots[node.a] - dots[node.b];
                break;
            case DiffNode::Op::Mul:
                v = vals[node.a] * vals[node.b];
                d = dots[node.a] * vals[node.b] + vals[node.a] * dots[node.b];
                break;
            case DiffNode::Op::Div: {
                const double av = vals[node.a];
                const double bv = vals[node.b];
                v = av / bv;
                if (dots[node.a] != 0.0 || dots[node.b] != 0.0) {
                    d = (dots[node.a] * bv - av * dots[node.b]) / (bv * bv);
                }
                break;
            }
            case DiffNode::Op::Pow: {
                const double av = vals[node.a];
                const double bv = vals[node.b];
                const double ad = dots[node.a];
                const double bd = dots[node.b];
                v = std::pow(av, bv);
                if (ad != 0.0) {
                    double da = 0.0;
                    if (bv == 0.0) da = 0.0;
                    else if (bv == 1.0) da = 1.0;
                    else if (bv == 2.0) da = 2.0 * av;
                    else if (av == 0.0 && bv > 1.0) da = 0.0;
                    else da = bv * std::pow(av, bv - 1.0);
                    d += da * ad;
                }
                if (bd != 0.0 && av > 0.0) {
                    d += v * std::log(av) * bd;
                }
                break;
            }
            case DiffNode::Op::Exp:
                v = std::exp(vals[node.a]);
                d = v * dots[node.a];
                break;
            case DiffNode::Op::Ln:
                v = std::log(vals[node.a]);
                d = (dots[node.a] != 0.0) ? (dots[node.a] / vals[node.a]) : 0.0;
                break;
            case DiffNode::Op::Log10:
                v = std::log10(vals[node.a]);
                d = (dots[node.a] != 0.0)
                    ? (dots[node.a] * kInvLn10 / vals[node.a]) : 0.0;
                break;
            case DiffNode::Op::Log2:
                v = std::log2(vals[node.a]);
                d = (dots[node.a] != 0.0)
                    ? (dots[node.a] * kInvLn2 / vals[node.a]) : 0.0;
                break;
            case DiffNode::Op::Sqrt:
                v = std::sqrt(vals[node.a]);
                d = (dots[node.a] != 0.0 && v > 0.0) ? (0.5 * dots[node.a] / v) : 0.0;
                break;
            case DiffNode::Op::Sin:
                v = std::sin(vals[node.a]);
                d = (dots[node.a] != 0.0) ? (std::cos(vals[node.a]) * dots[node.a]) : 0.0;
                break;
            case DiffNode::Op::Cos:
                v = std::cos(vals[node.a]);
                d = (dots[node.a] != 0.0) ? (-std::sin(vals[node.a]) * dots[node.a]) : 0.0;
                break;
            case DiffNode::Op::Tan: {
                v = std::tan(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    const double c = std::cos(vals[node.a]);
                    d = dots[node.a] / (c * c);
                }
                break;
            }
            case DiffNode::Op::Asin:
                v = std::asin(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = dots[node.a] / std::sqrt(1.0 - vals[node.a] * vals[node.a]);
                }
                break;
            case DiffNode::Op::Acos:
                v = std::acos(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = -dots[node.a] / std::sqrt(1.0 - vals[node.a] * vals[node.a]);
                }
                break;
            case DiffNode::Op::Atan:
                v = std::atan(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = dots[node.a] / (1.0 + vals[node.a] * vals[node.a]);
                }
                break;
            case DiffNode::Op::Sinh:
                v = std::sinh(vals[node.a]);
                d = (dots[node.a] != 0.0) ? (std::cosh(vals[node.a]) * dots[node.a]) : 0.0;
                break;
            case DiffNode::Op::Cosh:
                v = std::cosh(vals[node.a]);
                d = (dots[node.a] != 0.0) ? (std::sinh(vals[node.a]) * dots[node.a]) : 0.0;
                break;
            case DiffNode::Op::Tanh:
                v = std::tanh(vals[node.a]);
                d = (dots[node.a] != 0.0) ? ((1.0 - v * v) * dots[node.a]) : 0.0;
                break;
            case DiffNode::Op::Asinh:
                v = std::asinh(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = dots[node.a] / std::sqrt(vals[node.a] * vals[node.a] + 1.0);
                }
                break;
            case DiffNode::Op::Acosh:
                v = std::acosh(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = dots[node.a] / std::sqrt(vals[node.a] * vals[node.a] - 1.0);
                }
                break;
            case DiffNode::Op::Atanh:
                v = std::atanh(vals[node.a]);
                if (dots[node.a] != 0.0) {
                    d = dots[node.a] / (1.0 - vals[node.a] * vals[node.a]);
                }
                break;
            case DiffNode::Op::Sat: {
                double dV = 0.0, dK = 0.0, dS = 0.0;
                evalSatWithPartials(vals[node.a], vals[node.b], vals[node.c],
                                    v, dV, dK, dS);
                d = dV * dots[node.a] + dK * dots[node.b] + dS * dots[node.c];
                break;
            }
            case DiffNode::Op::MM4: {
                double dKcat = 0.0, dKm = 0.0, dSt = 0.0, dEt = 0.0;
                evalMM4WithPartials(vals[node.a], vals[node.b],
                                    vals[node.c], vals[node.d],
                                    v, dKcat, dKm, dSt, dEt);
                d = dKcat * dots[node.a] + dKm * dots[node.b] +
                    dSt * dots[node.c] + dEt * dots[node.d];
                break;
            }
            case DiffNode::Op::Hill: {
                double dV = 0.0, dK = 0.0, dN = 0.0, dS = 0.0;
                evalHillWithPartials(vals[node.a], vals[node.b],
                                     vals[node.c], vals[node.d],
                                     v, dV, dK, dN, dS);
                d = dV * dots[node.a] + dK * dots[node.b] +
                    dN * dots[node.c] + dS * dots[node.d];
                break;
            }
            case DiffNode::Op::Abs:
                v = std::abs(vals[node.a]);
                d = (vals[node.a] > 0.0) ? dots[node.a]
                    : ((vals[node.a] < 0.0) ? -dots[node.a] : 0.0);
                break;
            case DiffNode::Op::Floor:
                v = std::floor(vals[node.a]);
                break;
            case DiffNode::Op::Ceil:
                v = std::ceil(vals[node.a]);
                break;
            case DiffNode::Op::Rint:
                v = ast::builtins::evaluateRintHalfUp(vals[node.a]);
                break;
            case DiffNode::Op::Sign:
                v = std::isnan(vals[node.a])
                    ? vals[node.a]
                    : ((vals[node.a] > 0.0) ? 1.0 : ((vals[node.a] < 0.0) ? -1.0 : 0.0));
                break;
            case DiffNode::Op::Not:
                v = (vals[node.a] == 0.0 || std::isnan(vals[node.a])) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Eq:
                v = (vals[node.a] == vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Ne:
                v = (vals[node.a] != vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Lt:
                v = (vals[node.a] < vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Le:
                v = (vals[node.a] <= vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Gt:
                v = (vals[node.a] > vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Ge:
                v = (vals[node.a] >= vals[node.b]) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::And: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT && rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Or: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT || rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Xor: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT != rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Min:
                if (std::isnan(vals[node.a]) || std::isnan(vals[node.b])) {
                    v = std::numeric_limits<double>::quiet_NaN();
                    d = 0.0;
                } else if (vals[node.a] <= vals[node.b]) {
                    v = vals[node.a];
                    d = dots[node.a];
                } else {
                    v = vals[node.b];
                    d = dots[node.b];
                }
                break;
            case DiffNode::Op::Max:
                if (std::isnan(vals[node.a]) || std::isnan(vals[node.b])) {
                    v = std::numeric_limits<double>::quiet_NaN();
                    d = 0.0;
                } else if (vals[node.a] >= vals[node.b]) {
                    v = vals[node.a];
                    d = dots[node.a];
                } else {
                    v = vals[node.b];
                    d = dots[node.b];
                }
                break;
            case DiffNode::Op::If: {
                const bool condT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                v = condT ? vals[node.b] : vals[node.c];
                d = condT ? dots[node.b] : dots[node.c];
                break;
            }
        }
        vals[i] = v;
        dots[i] = d;
    }
    return {vals[count - 1], dots[count - 1]};
}

double OdeIntegrator::evalDiffExprReverse(
    const CompiledDiffExpr& expr, double t,
    const double* yPhys, const std::vector<double>& groupVals,
    std::vector<double>& obsPartials,
    std::vector<double>& speciesPartials) const {
    const std::size_t count = expr.nodes.size();
    auto& vals = diffCache_.nodeVals;
    auto& adjs = diffCache_.nodeAdjs;
    if (vals.size() < count) vals.resize(count);

    static const std::unordered_map<std::string, double> noEventValues;
    const auto& eventValues = activeSimulationSession_
        ? activeSimulationSession_->eventParameterValues
        : noEventValues;
    const double modelTime = expressionClock(t);
    static const double kInvLn10 = 1.0 / std::log(10.0);
    static const double kInvLn2 = 1.0 / std::log(2.0);

    // Forward pass
    for (std::size_t i = 0; i < count; ++i) {
        const auto& node = expr.nodes[i];
        double v = 0.0;
        switch (node.op) {
            case DiffNode::Op::Const: v = node.constVal; break;
            case DiffNode::Op::Clock: v = modelTime; break;
            case DiffNode::Op::Parameter:
                v = evaluateParameterWithEventState(
                    expr.paramNames[node.a], t, eventValues);
                break;
            case DiffNode::Op::Observable: v = groupVals[expr.obsDeps[node.a]]; break;
            case DiffNode::Op::Species: v = yPhys[expr.speciesDeps[node.a]]; break;
            case DiffNode::Op::Neg: v = -vals[node.a]; break;
            case DiffNode::Op::Add: v = vals[node.a] + vals[node.b]; break;
            case DiffNode::Op::Sub: v = vals[node.a] - vals[node.b]; break;
            case DiffNode::Op::Mul: v = vals[node.a] * vals[node.b]; break;
            case DiffNode::Op::Div: v = vals[node.a] / vals[node.b]; break;
            case DiffNode::Op::Pow: v = std::pow(vals[node.a], vals[node.b]); break;
            case DiffNode::Op::Exp: v = std::exp(vals[node.a]); break;
            case DiffNode::Op::Ln: v = std::log(vals[node.a]); break;
            case DiffNode::Op::Log10: v = std::log10(vals[node.a]); break;
            case DiffNode::Op::Log2: v = std::log2(vals[node.a]); break;
            case DiffNode::Op::Sqrt: v = std::sqrt(vals[node.a]); break;
            case DiffNode::Op::Sin: v = std::sin(vals[node.a]); break;
            case DiffNode::Op::Cos: v = std::cos(vals[node.a]); break;
            case DiffNode::Op::Tan: v = std::tan(vals[node.a]); break;
            case DiffNode::Op::Asin: v = std::asin(vals[node.a]); break;
            case DiffNode::Op::Acos: v = std::acos(vals[node.a]); break;
            case DiffNode::Op::Atan: v = std::atan(vals[node.a]); break;
            case DiffNode::Op::Sinh: v = std::sinh(vals[node.a]); break;
            case DiffNode::Op::Cosh: v = std::cosh(vals[node.a]); break;
            case DiffNode::Op::Tanh: v = std::tanh(vals[node.a]); break;
            case DiffNode::Op::Asinh: v = std::asinh(vals[node.a]); break;
            case DiffNode::Op::Acosh: v = std::acosh(vals[node.a]); break;
            case DiffNode::Op::Atanh: v = std::atanh(vals[node.a]); break;
            case DiffNode::Op::Sat:
                v = ast::builtins::evaluateSaturation(
                    vals[node.a], vals[node.b], vals[node.c]);
                break;
            case DiffNode::Op::MM4:
                v = ast::builtins::evaluateMichaelisMenten4(
                    vals[node.a], vals[node.b], vals[node.c], vals[node.d]);
                break;
            case DiffNode::Op::Hill:
                v = ast::builtins::evaluateHillRate(
                    vals[node.a], vals[node.b], vals[node.c], vals[node.d]);
                break;
            case DiffNode::Op::Abs: v = std::abs(vals[node.a]); break;
            case DiffNode::Op::Floor: v = std::floor(vals[node.a]); break;
            case DiffNode::Op::Ceil: v = std::ceil(vals[node.a]); break;
            case DiffNode::Op::Rint:
                v = ast::builtins::evaluateRintHalfUp(vals[node.a]);
                break;
            case DiffNode::Op::Sign:
                v = std::isnan(vals[node.a])
                    ? vals[node.a]
                    : ((vals[node.a] > 0.0) ? 1.0 : ((vals[node.a] < 0.0) ? -1.0 : 0.0));
                break;
            case DiffNode::Op::Not:
                v = (vals[node.a] == 0.0 || std::isnan(vals[node.a])) ? 1.0 : 0.0;
                break;
            case DiffNode::Op::Eq: v = (vals[node.a] == vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::Ne: v = (vals[node.a] != vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::Lt: v = (vals[node.a] < vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::Le: v = (vals[node.a] <= vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::Gt: v = (vals[node.a] > vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::Ge: v = (vals[node.a] >= vals[node.b]) ? 1.0 : 0.0; break;
            case DiffNode::Op::And: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT && rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Or: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT || rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Xor: {
                const bool lhsT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                const bool rhsT = (vals[node.b] != 0.0 && !std::isnan(vals[node.b]));
                v = (lhsT != rhsT) ? 1.0 : 0.0;
                break;
            }
            case DiffNode::Op::Min:
                v = (std::isnan(vals[node.a]) || std::isnan(vals[node.b]))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::min(vals[node.a], vals[node.b]);
                break;
            case DiffNode::Op::Max:
                v = (std::isnan(vals[node.a]) || std::isnan(vals[node.b]))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::max(vals[node.a], vals[node.b]);
                break;
            case DiffNode::Op::If: {
                const bool condT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                v = condT ? vals[node.b] : vals[node.c];
                break;
            }
        }
        vals[i] = v;
    }

    obsPartials.assign(expr.obsDeps.size(), 0.0);
    speciesPartials.assign(expr.speciesDeps.size(), 0.0);
    if (!expr.dependsOnState) {
        return vals[count - 1];
    }

    if (adjs.size() < count) adjs.resize(count);
    std::fill(adjs.begin(), adjs.begin() + static_cast<std::ptrdiff_t>(count), 0.0);
    adjs[count - 1] = 1.0;

    // Reverse pass
    for (std::size_t i = count; i-- > 0;) {
        const double adj = adjs[i];
        if (adj == 0.0) continue;
        const auto& node = expr.nodes[i];
        if (!node.dependsOnState) continue;
        switch (node.op) {
            case DiffNode::Op::Const:
            case DiffNode::Op::Clock:
            case DiffNode::Op::Parameter:
                break;
            case DiffNode::Op::Observable:
                obsPartials[node.a] += adj;
                break;
            case DiffNode::Op::Species:
                speciesPartials[node.a] += adj;
                break;
            case DiffNode::Op::Neg:
                adjs[node.a] -= adj;
                break;
            case DiffNode::Op::Add:
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj;
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj;
                break;
            case DiffNode::Op::Sub:
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj;
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] -= adj;
                break;
            case DiffNode::Op::Mul:
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj * vals[node.b];
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj * vals[node.a];
                break;
            case DiffNode::Op::Div: {
                const double bv = vals[node.b];
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj / bv;
                if (expr.nodes[node.b].dependsOnState) {
                    adjs[node.b] -= adj * vals[node.a] / (bv * bv);
                }
                break;
            }
            case DiffNode::Op::Pow: {
                const double av = vals[node.a];
                const double bv = vals[node.b];
                if (expr.nodes[node.a].dependsOnState) {
                    double da = 0.0;
                    if (bv == 0.0) da = 0.0;
                    else if (bv == 1.0) da = 1.0;
                    else if (bv == 2.0) da = 2.0 * av;
                    else if (av == 0.0 && bv > 1.0) da = 0.0;
                    else da = bv * std::pow(av, bv - 1.0);
                    adjs[node.a] += adj * da;
                }
                if (expr.nodes[node.b].dependsOnState && av > 0.0) {
                    adjs[node.b] += adj * vals[i] * std::log(av);
                }
                break;
            }
            case DiffNode::Op::Exp:
                adjs[node.a] += adj * vals[i];
                break;
            case DiffNode::Op::Ln:
                adjs[node.a] += adj / vals[node.a];
                break;
            case DiffNode::Op::Log10:
                adjs[node.a] += adj * kInvLn10 / vals[node.a];
                break;
            case DiffNode::Op::Log2:
                adjs[node.a] += adj * kInvLn2 / vals[node.a];
                break;
            case DiffNode::Op::Sqrt:
                if (vals[i] > 0.0) adjs[node.a] += adj * (0.5 / vals[i]);
                break;
            case DiffNode::Op::Sin:
                adjs[node.a] += adj * std::cos(vals[node.a]);
                break;
            case DiffNode::Op::Cos:
                adjs[node.a] -= adj * std::sin(vals[node.a]);
                break;
            case DiffNode::Op::Tan: {
                const double c = std::cos(vals[node.a]);
                adjs[node.a] += adj / (c * c);
                break;
            }
            case DiffNode::Op::Asin:
                adjs[node.a] += adj / std::sqrt(1.0 - vals[node.a] * vals[node.a]);
                break;
            case DiffNode::Op::Acos:
                adjs[node.a] -= adj / std::sqrt(1.0 - vals[node.a] * vals[node.a]);
                break;
            case DiffNode::Op::Atan:
                adjs[node.a] += adj / (1.0 + vals[node.a] * vals[node.a]);
                break;
            case DiffNode::Op::Sinh:
                adjs[node.a] += adj * std::cosh(vals[node.a]);
                break;
            case DiffNode::Op::Cosh:
                adjs[node.a] += adj * std::sinh(vals[node.a]);
                break;
            case DiffNode::Op::Tanh:
                adjs[node.a] += adj * (1.0 - vals[i] * vals[i]);
                break;
            case DiffNode::Op::Asinh:
                adjs[node.a] += adj / std::sqrt(vals[node.a] * vals[node.a] + 1.0);
                break;
            case DiffNode::Op::Acosh:
                adjs[node.a] += adj / std::sqrt(vals[node.a] * vals[node.a] - 1.0);
                break;
            case DiffNode::Op::Atanh:
                adjs[node.a] += adj / (1.0 - vals[node.a] * vals[node.a]);
                break;
            case DiffNode::Op::Sat: {
                double dummy = 0.0, dV = 0.0, dK = 0.0, dS = 0.0;
                evalSatWithPartials(vals[node.a], vals[node.b], vals[node.c],
                                    dummy, dV, dK, dS);
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj * dV;
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj * dK;
                if (expr.nodes[node.c].dependsOnState) adjs[node.c] += adj * dS;
                break;
            }
            case DiffNode::Op::MM4: {
                double dummy = 0.0, dKcat = 0.0, dKm = 0.0, dSt = 0.0, dEt = 0.0;
                evalMM4WithPartials(vals[node.a], vals[node.b],
                                    vals[node.c], vals[node.d],
                                    dummy, dKcat, dKm, dSt, dEt);
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj * dKcat;
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj * dKm;
                if (expr.nodes[node.c].dependsOnState) adjs[node.c] += adj * dSt;
                if (expr.nodes[node.d].dependsOnState) adjs[node.d] += adj * dEt;
                break;
            }
            case DiffNode::Op::Hill: {
                double dummy = 0.0, dV = 0.0, dK = 0.0, dN = 0.0, dS = 0.0;
                evalHillWithPartials(vals[node.a], vals[node.b],
                                     vals[node.c], vals[node.d],
                                     dummy, dV, dK, dN, dS);
                if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj * dV;
                if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj * dK;
                if (expr.nodes[node.c].dependsOnState) adjs[node.c] += adj * dN;
                if (expr.nodes[node.d].dependsOnState) adjs[node.d] += adj * dS;
                break;
            }
            case DiffNode::Op::Abs:
                if (vals[node.a] > 0.0) {
                    adjs[node.a] += adj;
                } else if (vals[node.a] < 0.0) {
                    adjs[node.a] -= adj;
                }
                break;
            case DiffNode::Op::Floor:
            case DiffNode::Op::Ceil:
            case DiffNode::Op::Rint:
            case DiffNode::Op::Sign:
            case DiffNode::Op::Not:
            case DiffNode::Op::Eq:
            case DiffNode::Op::Ne:
            case DiffNode::Op::Lt:
            case DiffNode::Op::Le:
            case DiffNode::Op::Gt:
            case DiffNode::Op::Ge:
            case DiffNode::Op::And:
            case DiffNode::Op::Or:
            case DiffNode::Op::Xor:
                break;
            case DiffNode::Op::Min:
                if (!std::isnan(vals[node.a]) && !std::isnan(vals[node.b])) {
                    if (vals[node.a] <= vals[node.b]) {
                        if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj;
                    } else {
                        if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj;
                    }
                }
                break;
            case DiffNode::Op::Max:
                if (!std::isnan(vals[node.a]) && !std::isnan(vals[node.b])) {
                    if (vals[node.a] >= vals[node.b]) {
                        if (expr.nodes[node.a].dependsOnState) adjs[node.a] += adj;
                    } else {
                        if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj;
                    }
                }
                break;
            case DiffNode::Op::If: {
                const bool condT = (vals[node.a] != 0.0 && !std::isnan(vals[node.a]));
                if (condT) {
                    if (expr.nodes[node.b].dependsOnState) adjs[node.b] += adj;
                } else {
                    if (expr.nodes[node.c].dependsOnState) adjs[node.c] += adj;
                }
                break;
            }
        }
    }
    return vals[count - 1];
}

bool OdeIntegrator::canUseSparseIluPreconditioner() const {
    // ILU(0) left preconditioning accelerates GMRES. When functional rates are
    // analytically differentiable, both the CSR sparsity pattern and the
    // Jacobian values include exact functional-rate derivatives (including
    // smooth isAbsoluteFlux channels such as Sat/MM/Hill and SBML kinetic laws).
    // When functional rates are non-smooth/unsupported by AD, CVODE retains its
    // exact directional finite-difference Jv product while ILU(0) preconditions
    // the dominant mass-action and multiplicative functional-rate terms (and
    // skips isAbsoluteFlux channels).
    if (nSpecies_ == 0 || !delayedRxnIndices_.empty() ||
        !algebraicResiduals_.empty() || !hillSubstrateSpeciesRoots_.empty()) {
        return false;
    }
    const bool exactFunctional = canUseAnalyticalOdeJacobian();
    bool hasPreconditionedRxn = false;
    if (hasFunctionalRates_) {
        for (std::size_t k = 0; k < functionalRxnIndices_.size(); ++k) {
            const auto& rxn = compiledRxns_[functionalRxnIndices_[k]];
            if (rxn.delay > 0.0) continue;
            if (exactFunctional) {
                if (!rxn.reactantIndices.empty() ||
                    (k < diffCache_.functionalExprs.size() &&
                     diffCache_.functionalExprs[k].dependsOnState)) {
                    hasPreconditionedRxn = true;
                }
            } else {
                if (rxn.isAbsoluteFlux) {
                    return false;
                }
                if (!rxn.reactantIndices.empty()) {
                    hasPreconditionedRxn = true;
                }
            }
        }
    }
    if (hasPreconditionedRxn) return true;
    if (useCompactConstantReactions_) {
        for (const auto& rxn : constantReactions_) {
            if (!rxn.isAbsoluteFlux && rxn.reactantCount > 0) return true;
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (!rxn.isAbsoluteFlux && !rxn.reactantIndices.empty()) return true;
        }
    }
    return false;
}

void OdeIntegrator::cvodeDenseJacobian(double t, const double* yScaled,
                                       double* jacColMajor) const {
    const std::size_t n = nSpecies_;
    std::fill(jacColMajor, jacColMajor + n * n, 0.0);

    const bool hasScale = (cvodeStateScale_.size() == n && cvodeInvStateScale_.size() == n);
    const double* yPhys = yScaled;
    if (hasScale) {
        cvodePhysicalState_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cvodePhysicalState_[i] = yScaled[i] * cvodeStateScale_[i];
        }
        yPhys = cvodePhysicalState_.data();
    }

    const auto accumulateFluxPartial = [&](std::size_t j, double dFlux,
                                           const std::size_t* reactants,
                                           std::size_t reactantCount,
                                           const std::size_t* products,
                                           std::size_t productCount) {
        if (dFlux == 0.0) return;
        const double scaledDFlux = hasScale ? (dFlux * cvodeStateScale_[j]) : dFlux;
        double* col = jacColMajor + j * n;
        for (std::size_t r = 0; r < reactantCount; ++r) {
            const std::size_t p = reactants[r];
            if (!fixedSpecies_[p]) {
                col[p] -= hasScale ? (scaledDFlux * cvodeInvStateScale_[p]) : scaledDFlux;
            }
        }
        for (std::size_t q = 0; q < productCount; ++q) {
            const std::size_t p = products[q];
            if (!fixedSpecies_[p]) {
                col[p] += hasScale ? (scaledDFlux * cvodeInvStateScale_[p]) : scaledDFlux;
            }
        }
    };

    const auto accumulateReaction = [&](double k,
                                        const std::size_t* reactants,
                                        std::size_t reactantCount,
                                        const std::size_t* products,
                                        std::size_t productCount) {
        if (k == 0.0 || reactantCount == 0) return;
        for (std::size_t a = 0; a < reactantCount; ++a) {
            const std::size_t j = reactants[a];
            double dFlux = k;
            if (reactantCount == 2) {
                dFlux *= yPhys[reactants[1 - a]];
            } else if (reactantCount > 2) {
                for (std::size_t b = 0; b < reactantCount; ++b) {
                    if (b != a) dFlux *= yPhys[reactants[b]];
                }
            }
            accumulateFluxPartial(j, dFlux, reactants, reactantCount, products, productCount);
        }
    };

    if (useCompactConstantReactions_) {
        for (const auto& rxn : constantReactions_) {
            if (rxn.isAbsoluteFlux || rxn.reactantCount == 0) continue;
            accumulateReaction(
                rxn.rateConstant,
                constantReactantIndices_.data() + rxn.reactantOffset,
                rxn.reactantCount,
                constantProductIndices_.data() + rxn.productOffset,
                rxn.productCount);
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (rxn.isAbsoluteFlux || rxn.reactantIndices.empty()) continue;
            accumulateReaction(
                rxn.rateConstant,
                rxn.reactantIndices.data(),
                rxn.reactantIndices.size(),
                rxn.productIndices.data(),
                rxn.productIndices.size());
        }
    }

    if (hasFunctionalRates_ && ensureAnalyticalOdeDiffCache()) {
        updateGroups(yPhys, groupValues_);
        for (std::size_t kIdx = 0; kIdx < functionalRxnIndices_.size(); ++kIdx) {
            const auto& rxn = compiledRxns_[functionalRxnIndices_[kIdx]];
            if (rxn.delay > 0.0) continue;
            const auto& diffExpr = diffCache_.functionalExprs[kIdx];
            const double kVal = evalDiffExprReverse(
                diffExpr, t, yPhys, groupValues_,
                diffCache_.obsPartials, diffCache_.speciesPartials);
            const std::size_t* reactants = rxn.reactantIndices.data();
            const std::size_t rCount = rxn.reactantIndices.size();
            const std::size_t* products = rxn.productIndices.data();
            const std::size_t pCount = rxn.productIndices.size();

            double reactantProd = 1.0;
            if (!rxn.isAbsoluteFlux) {
                for (std::size_t r = 0; r < rCount; ++r) {
                    reactantProd *= yPhys[reactants[r]];
                }
                if (rCount > 0) {
                    accumulateReaction(kVal, reactants, rCount, products, pCount);
                }
            }
            if (diffExpr.dependsOnState && reactantProd != 0.0) {
                for (std::size_t s = 0; s < diffExpr.speciesDeps.size(); ++s) {
                    const double dp = diffCache_.speciesPartials[s];
                    if (dp != 0.0) {
                        accumulateFluxPartial(
                            diffExpr.speciesDeps[s], reactantProd * dp,
                            reactants, rCount, products, pCount);
                    }
                }
                for (std::size_t o = 0; o < diffExpr.obsDeps.size(); ++o) {
                    const double dObs = diffCache_.obsPartials[o];
                    if (dObs == 0.0) continue;
                    const double factor = reactantProd * dObs;
                    for (const auto& [spIdx, weight] : compiledGroups_[diffExpr.obsDeps[o]].entries) {
                        accumulateFluxPartial(
                            spIdx, factor * weight,
                            reactants, rCount, products, pCount);
                    }
                }
            }
        }
    }
}

void OdeIntegrator::cvodeJacTimesVec(const double* vScaled, double* jvScaled,
                                     double t, const double* yScaled) const {
    const std::size_t n = nSpecies_;
    std::fill(jvScaled, jvScaled + n, 0.0);

    const bool hasScale = (cvodeStateScale_.size() == n && cvodeInvStateScale_.size() == n);
    const double* yPhys = yScaled;
    const double* vPhys = vScaled;
    if (hasScale) {
        cvodePhysicalState_.resize(n);
        cvodePhysicalVec_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cvodePhysicalState_[i] = yScaled[i] * cvodeStateScale_[i];
            cvodePhysicalVec_[i] = vScaled[i] * cvodeStateScale_[i];
        }
        yPhys = cvodePhysicalState_.data();
        vPhys = cvodePhysicalVec_.data();
    }

    const auto accumulateJv = [&](double k,
                                  const std::size_t* reactants,
                                  std::size_t reactantCount,
                                  const std::size_t* products,
                                  std::size_t productCount) {
        if (k == 0.0 || reactantCount == 0) return;
        double dFlux = 0.0;
        if (reactantCount == 1) {
            dFlux = k * vPhys[reactants[0]];
        } else if (reactantCount == 2) {
            dFlux = k * (yPhys[reactants[1]] * vPhys[reactants[0]] +
                         yPhys[reactants[0]] * vPhys[reactants[1]]);
        } else {
            for (std::size_t a = 0; a < reactantCount; ++a) {
                double prod = k * vPhys[reactants[a]];
                for (std::size_t b = 0; b < reactantCount; ++b) {
                    if (b != a) prod *= yPhys[reactants[b]];
                }
                dFlux += prod;
            }
        }
        if (dFlux == 0.0) return;
        for (std::size_t r = 0; r < reactantCount; ++r) {
            jvScaled[reactants[r]] -= dFlux;
        }
        for (std::size_t q = 0; q < productCount; ++q) {
            jvScaled[products[q]] += dFlux;
        }
    };

    if (useCompactConstantReactions_) {
        for (const auto& rxn : constantReactions_) {
            if (rxn.isAbsoluteFlux || rxn.reactantCount == 0) continue;
            accumulateJv(
                rxn.rateConstant,
                constantReactantIndices_.data() + rxn.reactantOffset,
                rxn.reactantCount,
                constantProductIndices_.data() + rxn.productOffset,
                rxn.productCount);
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (rxn.isAbsoluteFlux || rxn.reactantIndices.empty()) continue;
            accumulateJv(
                rxn.rateConstant,
                rxn.reactantIndices.data(),
                rxn.reactantIndices.size(),
                rxn.productIndices.data(),
                rxn.productIndices.size());
        }
    }

    if (hasFunctionalRates_ && ensureAnalyticalOdeDiffCache()) {
        updateGroups(yPhys, groupValues_);
        updateGroups(vPhys, diffCache_.groupDots);
        for (std::size_t kIdx = 0; kIdx < functionalRxnIndices_.size(); ++kIdx) {
            const auto& rxn = compiledRxns_[functionalRxnIndices_[kIdx]];
            if (rxn.delay > 0.0) continue;
            const auto& diffExpr = diffCache_.functionalExprs[kIdx];
            const auto [kVal, kDot] = evalDiffExprDual(
                diffExpr, t, yPhys, vPhys, groupValues_, diffCache_.groupDots);
            const std::size_t* reactants = rxn.reactantIndices.data();
            const std::size_t rCount = rxn.reactantIndices.size();
            const std::size_t* products = rxn.productIndices.data();
            const std::size_t pCount = rxn.productIndices.size();

            double dFlux = 0.0;
            if (rxn.isAbsoluteFlux) {
                dFlux = kDot;
            } else {
                double prod = 1.0;
                double dProd = 0.0;
                if (rCount == 1) {
                    prod = yPhys[reactants[0]];
                    dProd = vPhys[reactants[0]];
                } else if (rCount == 2) {
                    prod = yPhys[reactants[0]] * yPhys[reactants[1]];
                    dProd = yPhys[reactants[1]] * vPhys[reactants[0]] +
                            yPhys[reactants[0]] * vPhys[reactants[1]];
                } else if (rCount > 2) {
                    for (std::size_t a = 0; a < rCount; ++a) {
                        prod *= yPhys[reactants[a]];
                        double term = vPhys[reactants[a]];
                        for (std::size_t b = 0; b < rCount; ++b) {
                            if (b != a) term *= yPhys[reactants[b]];
                        }
                        dProd += term;
                    }
                }
                dFlux = kDot * prod + kVal * dProd;
            }
            if (dFlux != 0.0) {
                for (std::size_t r = 0; r < rCount; ++r) {
                    jvScaled[reactants[r]] -= dFlux;
                }
                for (std::size_t q = 0; q < pCount; ++q) {
                    jvScaled[products[q]] += dFlux;
                }
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (fixedSpecies_[i]) {
            jvScaled[i] = 0.0;
        } else if (hasScale) {
            jvScaled[i] *= cvodeInvStateScale_[i];
        }
    }
}

void OdeIntegrator::idaDenseJacobian(double t, double cj, const double* yScaled,
                                     double* jacColMajor) const {
    const std::size_t n = nSpecies_;
    // Compute scaled ODE Jacobian J_ode = df/dz first.
    cvodeDenseJacobian(t, yScaled, jacColMajor);

    // For differential rows i: F_i = zdot_i - f_i(t, z), so
    // dF_i/dz_j + cj * dF_i/dzdot_j = cj * delta_{ij} - J_ode[i, j].
    for (std::size_t col = 0; col < n; ++col) {
        double* colPtr = jacColMajor + col * n;
        for (std::size_t row = 0; row < n; ++row) {
            colPtr[row] = -colPtr[row];
        }
        colPtr[col] += cj;
    }

    if (algebraicSpeciesIndices_.empty() || !ensureAnalyticalIdaDiffCache()) {
        return;
    }

    const bool hasScale = (cvodeStateScale_.size() == n);
    const double* yPhys = yScaled;
    if (hasScale) {
        cvodePhysicalState_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cvodePhysicalState_[i] = yScaled[i] * cvodeStateScale_[i];
        }
        yPhys = cvodePhysicalState_.data();
    }
    updateGroups(yPhys, groupValues_);

    // For algebraic rows a = algebraicSpeciesIndices_[k]:
    // F_a = g_k(t, y(z)), independent of zdot, so
    // dF_a/dz_j = (dg_k/dy_j) * scale_j.
    for (std::size_t k = 0; k < algebraicSpeciesIndices_.size(); ++k) {
        const std::size_t row = algebraicSpeciesIndices_[k];
        for (std::size_t col = 0; col < n; ++col) {
            jacColMajor[col * n + row] = 0.0;
        }
        const auto& diffExpr = diffCache_.algebraicExprs[k];
        evalDiffExprReverse(
            diffExpr, t, yPhys, groupValues_,
            diffCache_.obsPartials, diffCache_.speciesPartials);
        if (!diffExpr.dependsOnState) continue;
        for (std::size_t s = 0; s < diffExpr.speciesDeps.size(); ++s) {
            const double dp = diffCache_.speciesPartials[s];
            if (dp == 0.0) continue;
            const std::size_t j = diffExpr.speciesDeps[s];
            const double scaleJ = hasScale ? cvodeStateScale_[j] : 1.0;
            jacColMajor[j * n + row] += dp * scaleJ;
        }
        for (std::size_t o = 0; o < diffExpr.obsDeps.size(); ++o) {
            const double dObs = diffCache_.obsPartials[o];
            if (dObs == 0.0) continue;
            for (const auto& [spIdx, weight] : compiledGroups_[diffExpr.obsDeps[o]].entries) {
                const double scaleJ = hasScale ? cvodeStateScale_[spIdx] : 1.0;
                jacColMajor[spIdx * n + row] += dObs * weight * scaleJ;
            }
        }
    }
}

void OdeIntegrator::idaJacTimesVec(const double* vScaled, double* jvScaled,
                                   double t, double cj,
                                   const double* yScaled) const {
    const std::size_t n = nSpecies_;
    cvodeJacTimesVec(vScaled, jvScaled, t, yScaled);
    for (std::size_t i = 0; i < n; ++i) {
        jvScaled[i] = cj * vScaled[i] - jvScaled[i];
    }

    if (algebraicSpeciesIndices_.empty() || !ensureAnalyticalIdaDiffCache()) {
        return;
    }

    const bool hasScale = (cvodeStateScale_.size() == n);
    const double* yPhys = yScaled;
    const double* vPhys = vScaled;
    if (hasScale) {
        cvodePhysicalState_.resize(n);
        cvodePhysicalVec_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cvodePhysicalState_[i] = yScaled[i] * cvodeStateScale_[i];
            cvodePhysicalVec_[i] = vScaled[i] * cvodeStateScale_[i];
        }
        yPhys = cvodePhysicalState_.data();
        vPhys = cvodePhysicalVec_.data();
    }
    updateGroups(yPhys, groupValues_);
    updateGroups(vPhys, diffCache_.groupDots);

    for (std::size_t k = 0; k < algebraicSpeciesIndices_.size(); ++k) {
        const std::size_t row = algebraicSpeciesIndices_[k];
        const auto [val, dot] = evalDiffExprDual(
            diffCache_.algebraicExprs[k], t, yPhys, vPhys,
            groupValues_, diffCache_.groupDots);
        (void)val;
        jvScaled[row] = dot;
    }
}

void OdeIntegrator::cvodePrepareIluPreconditioner() const {
    const std::size_t n = nSpecies_;
    auto& prec = iluPrec_;
    if (prec.patternGeneration == reactionCompileGeneration_ &&
        prec.rowPtr.size() == n + 1) {
        prec.hasJacobianValues = false;
        return;
    }

    // Collect CSR sparsity pattern of I - gamma * J, always including every
    // diagonal entry (i, i).
    std::vector<std::vector<std::size_t>> rowCols(n);
    for (std::size_t i = 0; i < n; ++i) {
        rowCols[i].push_back(i);
    }

    const auto registerReaction = [&](const std::size_t* reactants,
                                      std::size_t reactantCount,
                                      const std::size_t* products,
                                      std::size_t productCount) {
        if (reactantCount == 0) return;
        for (std::size_t a = 0; a < reactantCount; ++a) {
            const std::size_t j = reactants[a];
            for (std::size_t r = 0; r < reactantCount; ++r) {
                const std::size_t p = reactants[r];
                if (!fixedSpecies_[p]) rowCols[p].push_back(j);
            }
            for (std::size_t q = 0; q < productCount; ++q) {
                const std::size_t p = products[q];
                if (!fixedSpecies_[p]) rowCols[p].push_back(j);
            }
        }
    };

    if (useCompactConstantReactions_) {
        for (const auto& rxn : constantReactions_) {
            if (rxn.isAbsoluteFlux || rxn.reactantCount == 0) continue;
            registerReaction(
                constantReactantIndices_.data() + rxn.reactantOffset,
                rxn.reactantCount,
                constantProductIndices_.data() + rxn.productOffset,
                rxn.productCount);
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (rxn.isAbsoluteFlux || rxn.reactantIndices.empty()) continue;
            registerReaction(
                rxn.reactantIndices.data(),
                rxn.reactantIndices.size(),
                rxn.productIndices.data(),
                rxn.productIndices.size());
        }
    }

    if (hasFunctionalRates_) {
        const bool exactFunctional = ensureAnalyticalOdeDiffCache();
        for (std::size_t kIdx = 0; kIdx < functionalRxnIndices_.size(); ++kIdx) {
            const auto& rxn = compiledRxns_[functionalRxnIndices_[kIdx]];
            if (rxn.delay > 0.0) continue;
            if (!rxn.isAbsoluteFlux && !rxn.reactantIndices.empty()) {
                registerReaction(
                    rxn.reactantIndices.data(),
                    rxn.reactantIndices.size(),
                    rxn.productIndices.data(),
                    rxn.productIndices.size());
            }
            if (exactFunctional && kIdx < diffCache_.functionalExprs.size()) {
                const auto& diffExpr = diffCache_.functionalExprs[kIdx];
                if (!diffExpr.dependsOnState) continue;
                const auto registerDepCol = [&](std::size_t j) {
                    for (const std::size_t p : rxn.reactantIndices) {
                        if (!fixedSpecies_[p]) rowCols[p].push_back(j);
                    }
                    for (const std::size_t p : rxn.productIndices) {
                        if (!fixedSpecies_[p]) rowCols[p].push_back(j);
                    }
                };
                for (const std::size_t spIdx : diffExpr.speciesDeps) {
                    registerDepCol(spIdx);
                }
                for (const std::size_t obsIdx : diffExpr.obsDeps) {
                    for (const auto& [spIdx, weight] : compiledGroups_[obsIdx].entries) {
                        (void)weight;
                        registerDepCol(spIdx);
                    }
                }
            }
        }
    }

    prec.rowPtr.assign(n + 1, 0);
    std::size_t totalNnz = 0;
    for (std::size_t i = 0; i < n; ++i) {
        auto& cols = rowCols[i];
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        totalNnz += cols.size();
        prec.rowPtr[i + 1] = totalNnz;
    }

    prec.colIdx.resize(totalNnz);
    prec.diagIdx.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t start = prec.rowPtr[i];
        const auto& cols = rowCols[i];
        for (std::size_t k = 0; k < cols.size(); ++k) {
            prec.colIdx[start + k] = cols[k];
            if (cols[k] == i) {
                prec.diagIdx[i] = start + k;
            }
        }
    }

    prec.jacValues.assign(totalNnz, 0.0);
    prec.iluValues.assign(totalNnz, 0.0);
    prec.diagInv.assign(n, 1.0);
    prec.colMarker.assign(n, -1);
    prec.patternGeneration = reactionCompileGeneration_;
    prec.jacGeneration = 0;
    prec.hasJacobianValues = false;
    prec.useDiagonalFallback = false;
}

void OdeIntegrator::assembleSparseJacobian(double t, const double* yScaled) const {
    const std::size_t n = nSpecies_;
    auto& prec = iluPrec_;
    std::fill(prec.jacValues.begin(), prec.jacValues.end(), 0.0);

    const bool hasScale = (cvodeStateScale_.size() == n && cvodeInvStateScale_.size() == n);
    const double* yPhys = yScaled;
    if (hasScale) {
        cvodePhysicalState_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cvodePhysicalState_[i] = yScaled[i] * cvodeStateScale_[i];
        }
        yPhys = cvodePhysicalState_.data();
    }

    const bool exactFunctional = hasFunctionalRates_ && ensureAnalyticalOdeDiffCache();
    if (hasFunctionalRates_ && !exactFunctional) {
        evaluateFunctionalRateCoefficients(
            t, yPhys, functionalRateCoefficients_.data(), groupValues_);
    } else if (exactFunctional) {
        updateGroups(yPhys, groupValues_);
    }

    const auto addEntry = [&](std::size_t row, std::size_t col, double delta) {
        const std::size_t begin = prec.rowPtr[row];
        const std::size_t end = prec.rowPtr[row + 1];
        const auto it = std::lower_bound(
            prec.colIdx.begin() + static_cast<std::ptrdiff_t>(begin),
            prec.colIdx.begin() + static_cast<std::ptrdiff_t>(end),
            col);
        if (it != prec.colIdx.begin() + static_cast<std::ptrdiff_t>(end) && *it == col) {
            const std::size_t pos = static_cast<std::size_t>(it - prec.colIdx.begin());
            prec.jacValues[pos] += delta;
        }
    };

    const auto accumulateFluxPartial = [&](std::size_t j, double dFlux,
                                           const std::size_t* reactants,
                                           std::size_t reactantCount,
                                           const std::size_t* products,
                                           std::size_t productCount) {
        if (dFlux == 0.0) return;
        const double scaledDFlux = hasScale ? (dFlux * cvodeStateScale_[j]) : dFlux;
        for (std::size_t r = 0; r < reactantCount; ++r) {
            const std::size_t p = reactants[r];
            if (!fixedSpecies_[p]) {
                addEntry(p, j, hasScale ? (-scaledDFlux * cvodeInvStateScale_[p]) : -scaledDFlux);
            }
        }
        for (std::size_t q = 0; q < productCount; ++q) {
            const std::size_t p = products[q];
            if (!fixedSpecies_[p]) {
                addEntry(p, j, hasScale ? (scaledDFlux * cvodeInvStateScale_[p]) : scaledDFlux);
            }
        }
    };

    const auto accumulateReaction = [&](double k,
                                        const std::size_t* reactants,
                                        std::size_t reactantCount,
                                        const std::size_t* products,
                                        std::size_t productCount) {
        if (k == 0.0 || reactantCount == 0) return;
        for (std::size_t a = 0; a < reactantCount; ++a) {
            const std::size_t j = reactants[a];
            double dFlux = k;
            if (reactantCount == 2) {
                dFlux *= yPhys[reactants[1 - a]];
            } else if (reactantCount > 2) {
                for (std::size_t b = 0; b < reactantCount; ++b) {
                    if (b != a) dFlux *= yPhys[reactants[b]];
                }
            }
            accumulateFluxPartial(j, dFlux, reactants, reactantCount, products, productCount);
        }
    };

    if (useCompactConstantReactions_) {
        for (const auto& rxn : constantReactions_) {
            if (rxn.isAbsoluteFlux || rxn.reactantCount == 0) continue;
            accumulateReaction(
                rxn.rateConstant,
                constantReactantIndices_.data() + rxn.reactantOffset,
                rxn.reactantCount,
                constantProductIndices_.data() + rxn.productOffset,
                rxn.productCount);
        }
    } else {
        for (const auto idx : constantRxnIndices_) {
            const auto& rxn = compiledRxns_[idx];
            if (rxn.isAbsoluteFlux || rxn.reactantIndices.empty()) continue;
            accumulateReaction(
                rxn.rateConstant,
                rxn.reactantIndices.data(),
                rxn.reactantIndices.size(),
                rxn.productIndices.data(),
                rxn.productIndices.size());
        }
    }
    if (hasFunctionalRates_) {
        if (exactFunctional) {
            for (std::size_t kIdx = 0; kIdx < functionalRxnIndices_.size(); ++kIdx) {
                const auto& rxn = compiledRxns_[functionalRxnIndices_[kIdx]];
                if (rxn.delay > 0.0) continue;
                const auto& diffExpr = diffCache_.functionalExprs[kIdx];
                const double kVal = evalDiffExprReverse(
                    diffExpr, t, yPhys, groupValues_,
                    diffCache_.obsPartials, diffCache_.speciesPartials);
                const std::size_t* reactants = rxn.reactantIndices.data();
                const std::size_t rCount = rxn.reactantIndices.size();
                const std::size_t* products = rxn.productIndices.data();
                const std::size_t pCount = rxn.productIndices.size();

                double reactantProd = 1.0;
                if (!rxn.isAbsoluteFlux) {
                    for (std::size_t r = 0; r < rCount; ++r) {
                        reactantProd *= yPhys[reactants[r]];
                    }
                    if (rCount > 0) {
                        accumulateReaction(kVal, reactants, rCount, products, pCount);
                    }
                }
                if (diffExpr.dependsOnState && reactantProd != 0.0) {
                    for (std::size_t s = 0; s < diffExpr.speciesDeps.size(); ++s) {
                        const double dp = diffCache_.speciesPartials[s];
                        if (dp != 0.0) {
                            accumulateFluxPartial(
                                diffExpr.speciesDeps[s], reactantProd * dp,
                                reactants, rCount, products, pCount);
                        }
                    }
                    for (std::size_t o = 0; o < diffExpr.obsDeps.size(); ++o) {
                        const double dObs = diffCache_.obsPartials[o];
                        if (dObs == 0.0) continue;
                        const double factor = reactantProd * dObs;
                        for (const auto& [spIdx, weight] : compiledGroups_[diffExpr.obsDeps[o]].entries) {
                            accumulateFluxPartial(
                                spIdx, factor * weight,
                                reactants, rCount, products, pCount);
                        }
                    }
                }
            }
        } else {
            for (const auto idx : functionalRxnIndices_) {
                const auto& rxn = compiledRxns_[idx];
                if (rxn.delay > 0.0 || rxn.isAbsoluteFlux || rxn.reactantIndices.empty()) continue;
                accumulateReaction(
                    functionalRateCoefficients_[idx],
                    rxn.reactantIndices.data(),
                    rxn.reactantIndices.size(),
                    rxn.productIndices.data(),
                    rxn.productIndices.size());
            }
        }
    }
}

bool OdeIntegrator::cvodeSetupIluPreconditioner(double t, const double* yScaled,
                                                bool jok, double gamma) const {
    auto& prec = iluPrec_;
    if (prec.patternGeneration != reactionCompileGeneration_ ||
        prec.rowPtr.size() != nSpecies_ + 1) {
        cvodePrepareIluPreconditioner();
    }

    bool jcur = false;
    if (!jok || !prec.hasJacobianValues || prec.jacGeneration != reactionCompileGeneration_) {
        assembleSparseJacobian(t, yScaled);
        prec.jacGeneration = reactionCompileGeneration_;
        prec.hasJacobianValues = true;
        jcur = true;
    }

    const std::size_t n = nSpecies_;
    const std::size_t nnz = prec.jacValues.size();
    for (std::size_t k = 0; k < nnz; ++k) {
        prec.iluValues[k] = -gamma * prec.jacValues[k];
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double diag = 1.0 + prec.iluValues[prec.diagIdx[i]];
        prec.iluValues[prec.diagIdx[i]] = diag;
        const double safeDiag = (std::isfinite(diag) && std::abs(diag) >= 1e-15)
            ? diag
            : ((diag < 0.0) ? -1e-15 : 1e-15);
        prec.diagInv[i] = 1.0 / safeDiag;
    }

    // In-place IKJ ILU(0) factorization of M = I - gamma * J.
    constexpr double kPivotFloor = 1e-15;
    bool iluOk = true;
    for (std::size_t i = 0; i < n && iluOk; ++i) {
        const std::size_t rowStart = prec.rowPtr[i];
        const std::size_t rowEnd = prec.rowPtr[i + 1];
        const std::size_t diagPos = prec.diagIdx[i];
        for (std::size_t k = rowStart; k < rowEnd; ++k) {
            prec.colMarker[prec.colIdx[k]] = static_cast<std::int64_t>(k);
        }
        for (std::size_t k = rowStart; k < diagPos; ++k) {
            const std::size_t col = prec.colIdx[k];
            const double pivot = prec.iluValues[prec.diagIdx[col]];
            const double safePivot = (std::abs(pivot) >= kPivotFloor)
                ? pivot
                : ((pivot < 0.0) ? -kPivotFloor : kPivotFloor);
            const double lik = prec.iluValues[k] / safePivot;
            if (!std::isfinite(lik)) {
                iluOk = false;
                break;
            }
            prec.iluValues[k] = lik;
            if (lik == 0.0) continue;
            const std::size_t uEnd = prec.rowPtr[col + 1];
            for (std::size_t m = prec.diagIdx[col] + 1; m < uEnd; ++m) {
                const std::int64_t pos = prec.colMarker[prec.colIdx[m]];
                if (pos >= 0) {
                    prec.iluValues[static_cast<std::size_t>(pos)] -= lik * prec.iluValues[m];
                }
            }
        }
        if (iluOk) {
            double& diagVal = prec.iluValues[diagPos];
            if (!std::isfinite(diagVal)) {
                iluOk = false;
            } else if (std::abs(diagVal) < kPivotFloor) {
                diagVal = (diagVal < 0.0) ? -kPivotFloor : kPivotFloor;
            }
        }
        for (std::size_t k = rowStart; k < rowEnd; ++k) {
            prec.colMarker[prec.colIdx[k]] = -1;
        }
    }

    prec.useDiagonalFallback = !iluOk;
    return jcur;
}

void OdeIntegrator::cvodeSolveIluPreconditioner(const double* r, double* z) const {
    const std::size_t n = nSpecies_;
    const auto& prec = iluPrec_;
    if (prec.useDiagonalFallback) {
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = r[i] * prec.diagInv[i];
        }
        return;
    }

    // Forward substitution: L y = r (L has unit diagonal)
    for (std::size_t i = 0; i < n; ++i) {
        double sum = r[i];
        const std::size_t diagPos = prec.diagIdx[i];
        for (std::size_t k = prec.rowPtr[i]; k < diagPos; ++k) {
            sum -= prec.iluValues[k] * z[prec.colIdx[k]];
        }
        z[i] = sum;
    }

    // Backward substitution: U z = y
    for (std::size_t i = n; i-- > 0;) {
        double sum = z[i];
        const std::size_t diagPos = prec.diagIdx[i];
        const std::size_t rowEnd = prec.rowPtr[i + 1];
        for (std::size_t k = diagPos + 1; k < rowEnd; ++k) {
            sum -= prec.iluValues[k] * z[prec.colIdx[k]];
        }
        z[i] = sum / prec.iluValues[diagPos];
    }
}

void OdeIntegrator::updateGroups(const double* y, std::vector<double>& groupValues) const {
    groupValues.resize(compiledGroups_.size(), 0.0);
    for (std::size_t i = 0; i < compiledGroups_.size(); ++i) {
        double value = 0.0;
        for (const auto& [speciesIdx, weight] : compiledGroups_[i].entries) {
            value += weight * y[speciesIdx];
        }
        groupValues[i] = value;
    }
}

std::vector<double> OdeIntegrator::outputTimes(const OdeOptions& options) const {
    if (!std::isfinite(options.tStart) || !std::isfinite(options.tEnd)) {
        throw std::runtime_error("t_start and t_end must be finite");
    }
    if (options.tEnd < options.tStart) {
        throw std::runtime_error("t_end must be greater than or equal to t_start");
    }

    if (!options.sampleTimes.empty()) {
        std::vector<double> times = options.sampleTimes;
        for (std::size_t i = 0; i < times.size(); ++i) {
            if (!std::isfinite(times[i])) {
                throw std::runtime_error("sample_times must contain only finite values");
            }
            if (times[i] < options.tStart || times[i] > options.tEnd) {
                throw std::runtime_error(
                    "sample_times must lie between t_start and t_end");
            }
            if (i > 0 && times[i] <= times[i - 1]) {
                throw std::runtime_error(
                    "sample_times must be strictly increasing");
            }
        }
        return times;
    }

    if (options.nSteps == 0) {
        throw std::runtime_error("n_steps must be positive");
    }
    constexpr std::size_t kMaxOutputSteps = 10000000;
    if (options.nSteps > kMaxOutputSteps) {
        throw std::runtime_error(
            "n_steps exceeds maximum supported limit (" +
            std::to_string(kMaxOutputSteps) + ")");
    }

    const double span = options.tEnd - options.tStart;
    const double nStepsDouble = static_cast<double>(options.nSteps);
    const double dt = span / nStepsDouble;
    const bool finiteSpan = std::isfinite(span);
    std::vector<double> times;
    times.reserve(options.nSteps + 1);
    for (std::size_t step = 0; step <= options.nSteps; ++step) {
        if (step == 0) {
            times.push_back(options.tStart);
        } else if (step == options.nSteps) {
            times.push_back(options.tEnd);
        } else if (finiteSpan) {
            times.push_back(options.tStart + static_cast<double>(step) * dt);
        } else {
            const double frac = static_cast<double>(step) / nStepsDouble;
            times.push_back((1.0 - frac) * options.tStart + frac * options.tEnd);
        }
    }
    return times;
}

std::optional<ast::Expression> OdeIntegrator::parseStopIf(
    const OdeOptions& options) const {
    if (options.stopIf.empty()) {
        return std::nullopt;
    }
    try {
        return parser::parseExpression(options.stopIf);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            "Failed to parse stop_if expression: " + std::string(error.what()));
    }
}

bool OdeIntegrator::stopConditionMet(const ast::Expression& condition,
                                     double time,
                                     const std::vector<double>& state) const {
    try {
        const double value = evaluateExpressionWithHistory(condition, time, state.data());
        return value != 0.0 && !std::isnan(value);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            "Failed to evaluate stop_if expression '" +
            condition.toString() + "': " + error.what());
    }
}

bool OdeIntegrator::steadyStateReached(
    const OdeOptions& options,
    double time,
    const std::vector<double>& state,
    const std::vector<double>* physicalDerivatives) const {
    if (!options.steadyState) {
        return false;
    }
    if (!pendingEvents_.empty() || hasTimeDependentEventTrigger_ ||
        algebraicRulesDependOnTime_ || hasTimeDependentReactionRate_) {
        return false;
    }
    for (const auto& clock : periodicEventClocks_) {
        if (clock.armed && clock.next <= options.tEnd) {
            return false;
        }
    }
    if (!collectStepKnots(time, options.tEnd).empty()) {
        return false;
    }
    if (hasDynamicExpressionDelay_) {
        return false;
    }
    if (!historyDelays_.empty()) {
        const double historyStart = activeSimulationSession_ != nullptr
            ? activeSimulationSession_->startTime
            : options.tStart;
        for (const double delay : historyDelays_) {
            if (time < historyStart + delay) {
                return false;
            }
        }
        if (activeSimulationSession_ != nullptr &&
            !activeSimulationSession_->history.empty()) {
            for (const double delay : historyDelays_) {
                const auto laggedState = historyStateAt(time - delay);
                for (std::size_t i = 0; i < nSpecies_ && i < laggedState.size(); ++i) {
                    const double diff = state[i] - laggedState[i];
                    if (!std::isfinite(diff) || std::abs(diff) > options.steadyStateTol) {
                        return false;
                    }
                }
            }
        }
    }
    if (nSpecies_ == 0) {
        const auto& functions = model_.getFunctions();
        for (const auto index : resultFunctionIndices_) {
            if (index < functions.size()) {
                const auto expanded =
                    functionEvaluator_.expandFunctions(functions[index].getExpression());
                if (expressionDependsOnClock(expanded)) {
                    return false;
                }
            }
        }
        return true;
    }

    std::vector<double> derivatives;
    const double* derivPtr = nullptr;
    if (physicalDerivatives != nullptr && physicalDerivatives->size() == nSpecies_) {
        derivPtr = physicalDerivatives->data();
    } else {
        derivatives.resize(nSpecies_);
        derivs(time, state.data(), derivatives.data());
        derivPtr = derivatives.data();
    }
    double maxAbs = 0.0;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double derivative = derivPtr[i];
        if (!std::isfinite(derivative)) {
            return false;
        }
        maxAbs = std::max(maxAbs, std::abs(derivative));
    }
    if (maxAbs == 0.0) {
        return 0.0 < options.steadyStateTol;
    }
    double scaledSumSq = 0.0;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double scaled = derivPtr[i] / maxAbs;
        scaledSumSq += scaled * scaled;
    }
    const double dx =
        maxAbs * (std::sqrt(scaledSumSq) / static_cast<double>(nSpecies_));
    return dx < options.steadyStateTol;
}

void OdeIntegrator::markContinuousSpecies() {
    continuousSpecies_.assign(network_.species.size(), false);
    for (const auto& reaction : network_.reactions.all()) {
        // Only a literal zero after function expansion proves that this
        // reaction cannot change its species. A parameter currently equal
        // to zero may later change, including through an event assignment.
        try {
            const auto rate = reaction.getRateExpression()
                                  ? *reaction.getRateExpression()
                                  : parser::parseExpression(reaction.getRateLaw());
            const auto expanded = functionEvaluator_.expandFunctions(rate);
            if (expanded.kind() == ast::ExpressionKind::Number &&
                expanded.numberValue() == 0.0) {
                continue;
            }
        } catch (const std::exception&) {
            // Unknown or specialized rate syntax remains conservatively
            // continuous; normal rate compilation reports invalid input.
        }
        std::unordered_map<std::size_t, long> net;
        for (const auto species : reaction.getReactants()) --net[species];
        for (const auto species : reaction.getProducts()) ++net[species];
        for (const auto& [species, change] : net) {
            if (change != 0 && species < continuousSpecies_.size()) {
                continuousSpecies_[species] = true;
            }
        }
    }
    for (const auto species : algebraicSpeciesIndices_) {
        if (species < continuousSpecies_.size()) {
            continuousSpecies_[species] = true;
        }
    }
}

bool OdeIntegrator::isDiscreteConjunct(const ast::Expression& conjunct) const {
    // A conjunct is discrete when it reads at least one species observable,
    // every species it reads is one that no reaction changes, and it reads
    // neither time, a delayed value nor a time-dependent parameter.  Its
    // value then changes only when an event assigns, so the trigger is
    // re-tested after each event execution (retestTriggers) instead of being
    // located by a root function: floor(ticks / 16) >= 1 with ticks counted
    // by an event is piecewise constant and has no continuous root.
    const auto expanded = functionEvaluator_.expandFunctions(conjunct);
    bool readsObservable = false;
    bool discrete = true;
    std::function<void(const ast::Expression&)> visit = [&](const ast::Expression& node) {
        if (!discrete) return;
        if (node.kind() == ast::ExpressionKind::Function && node.name() == "delay") {
            discrete = false;
            return;
        }
        if (node.kind() == ast::ExpressionKind::Identifier ||
            node.kind() == ast::ExpressionKind::ObservableRef) {
            const auto& name = node.name();
            if (isClockSymbol(name)) {
                discrete = false;
                return;
            }
            const auto observable = observableIndex_.find(name);
            if (observable != observableIndex_.end()) {
                readsObservable = true;
                for (const auto& entry : compiledGroups_[observable->second].entries) {
                    if (entry.first < continuousSpecies_.size() &&
                        continuousSpecies_[entry.first]) {
                        discrete = false;
                        return;
                    }
                }
                return;
            }
            try {
                if (model_.getParameters().isTimeDependent(name)) discrete = false;
            } catch (const std::exception&) {
                // An identifier that is neither an observable nor a known
                // parameter leaves the classification to the caller's checks.
                discrete = false;
            }
            return;
        }
        for (const auto& child : node.args()) visit(child);
    };
    visit(expanded);
    return discrete && readsObservable;
}

void OdeIntegrator::pruneDiscreteEventRoots() {
    discreteEventConjuncts_.clear();
    std::vector<std::pair<std::size_t, const ast::Expression*>> continuousRoots;
    continuousRoots.reserve(nativeEventRoots_.size());
    for (const auto& root : nativeEventRoots_) {
        if (isDiscreteConjunct(*root.second)) {
            discreteEventConjuncts_.insert(root.second);
        } else {
            continuousRoots.push_back(root);
        }
    }
    // A discrete conjunct is piecewise constant: as a root function it is
    // either identically zero or never changes sign between the solver's
    // steps.  Its rising edge can only be an event execution or the start,
    // where the triggers are tested directly.
    nativeEventRoots_ = std::move(continuousRoots);
}

bool OdeIntegrator::isProvablyStrictlyPositiveInvariant(
    const ast::Expression& expression) const {
    if (nSpecies_ == 0) return false;
    std::vector<double> speciesWeights(nSpecies_, 0.0);
    double constantOffset = 0.0;

    std::function<bool(const ast::Expression&, double)> flatten =
        [&](const ast::Expression& node, double factor) -> bool {
            if (node.kind() == ast::ExpressionKind::Number) {
                constantOffset += factor * node.numberValue();
                return true;
            }
            if (node.kind() == ast::ExpressionKind::Identifier ||
                node.kind() == ast::ExpressionKind::ObservableRef) {
                if (isClockSymbol(node.name())) return false;
                const auto obs = observableIndex_.find(node.name());
                if (obs != observableIndex_.end()) {
                    if (obs->second >= compiledGroups_.size()) return false;
                    for (const auto& entry : compiledGroups_[obs->second].entries) {
                        if (entry.first < nSpecies_) {
                            speciesWeights[entry.first] += factor * entry.second;
                        }
                    }
                    return true;
                }
                const auto& parameters = model_.getParameters();
                if (parameters.contains(node.name()) &&
                    !eventDependentParameterNames_.count(node.name()) &&
                    !parameters.isTimeDependent(node.name())) {
                    try {
                        constantOffset += factor * parameters.evaluate(node.name());
                        return true;
                    } catch (...) {
                        return false;
                    }
                }
                return false;
            }
            if (node.kind() == ast::ExpressionKind::Unary) {
                if (node.name() == "+") return flatten(node.args().front(), factor);
                if (node.name() == "-") return flatten(node.args().front(), -factor);
                return false;
            }
            if (node.kind() == ast::ExpressionKind::Binary) {
                const auto& op = node.name();
                if (op == "+") {
                    return flatten(node.args()[0], factor) &&
                           flatten(node.args()[1], factor);
                }
                if (op == "-") {
                    return flatten(node.args()[0], factor) &&
                           flatten(node.args()[1], -factor);
                }
                if (op == "*") {
                    const auto evaluateStatic = [&](const ast::Expression& expr, double& val) -> bool {
                        if (expr.kind() == ast::ExpressionKind::Number) {
                            val = expr.numberValue();
                            return true;
                        }
                        if (expr.kind() == ast::ExpressionKind::Identifier) {
                            const auto& parameters = model_.getParameters();
                            if (parameters.contains(expr.name()) &&
                                !eventDependentParameterNames_.count(expr.name()) &&
                                !parameters.isTimeDependent(expr.name())) {
                                try {
                                    val = parameters.evaluate(expr.name());
                                    return true;
                                } catch (...) { return false; }
                            }
                        }
                        return false;
                    };
                    double c = 0.0;
                    if (evaluateStatic(node.args()[0], c)) {
                        return flatten(node.args()[1], factor * c);
                    }
                    if (evaluateStatic(node.args()[1], c)) {
                        return flatten(node.args()[0], factor * c);
                    }
                    return false;
                }
            }
            return false;
        };

    const auto expanded = functionEvaluator_.expandFunctions(expression);
    if (!flatten(expanded, 1.0)) return false;

    bool hasDynamic = false;
    for (double w : speciesWeights) {
        if (std::abs(w) > 1e-12) {
            hasDynamic = true;
            break;
        }
    }

    if (!hasDynamic) {
        return constantOffset > 0.0 && std::isfinite(constantOffset);
    }

    // 1. Stoichiometric conservation across every reaction in the network.
    for (const auto& rxn : network_.reactions.all()) {
        double netChange = 0.0;
        for (const auto prod : rxn.getProducts()) {
            if (prod < nSpecies_) netChange += speciesWeights[prod];
        }
        for (const auto react : rxn.getReactants()) {
            if (react < nSpecies_) netChange -= speciesWeights[react];
        }
        if (std::abs(netChange) > 1e-12) {
            return false;
        }
    }

    // 2. Invariance across discrete event assignments.
    for (const auto& event : nativeEvents_) {
        for (const auto& assignment : event.assignments) {
            const auto obs = observableIndex_.find(assignment.target);
            if (obs != observableIndex_.end()) {
                if (obs->second < compiledGroups_.size()) {
                    for (const auto& entry : compiledGroups_[obs->second].entries) {
                        if (entry.first < nSpecies_ &&
                            std::abs(speciesWeights[entry.first]) > 1e-12) {
                            return false;
                        }
                    }
                }
            }
            if (eventDependentParameterNames_.count(assignment.target)) {
                return false;
            }
        }
    }

    // 3. Initial value positivity across the initial state.
    double initialVal = constantOffset;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double amt = activeSimulationSession_ &&
                activeSimulationSession_->state.size() == nSpecies_
            ? activeSimulationSession_->state[i]
            : network_.species.get(i).getAmount();
        initialVal += speciesWeights[i] * amt;
    }
    return initialVal > 0.0 && std::isfinite(initialVal);
}

void OdeIntegrator::validateEventRootSurface() {
    if (nativeEvents_.empty()) return;
    // Classify sums and constant multiples of the supported dynamic atoms.
    const auto dynamicAtom = [&](const ast::Expression& value) {
        return ((value.kind() == ast::ExpressionKind::Identifier ||
                 value.kind() == ast::ExpressionKind::ObservableRef) &&
                (isClockSymbol(value.name()) || observableIndex_.count(value.name()))) ||
               (value.kind() == ast::ExpressionKind::Function &&
                value.args().empty() && isClockSymbol(value.name())) ||
               (value.kind() == ast::ExpressionKind::Function &&
                value.name() == "delay" && value.args().size() == 2);
    };
    // Synthetic parameter states (__rate_rule_state__) with no continuous rate
    // (only modified by discrete events) are piecewise constant between event
    // instants, just like event-modified parameters.  Multiplying one by a
    // continuous observable keeps the root surface piecewise affine between
    // events while still refusing products of regular species observables.
    const auto isPiecewiseConstantParamObservable = [&](const ast::Expression& value) -> bool {
        if (value.kind() != ast::ExpressionKind::Identifier &&
            value.kind() != ast::ExpressionKind::ObservableRef) {
            return false;
        }
        const auto observable = observableIndex_.find(value.name());
        if (observable == observableIndex_.end() ||
            observable->second >= compiledGroups_.size()) {
            return false;
        }
        const auto& entries = compiledGroups_[observable->second].entries;
        if (entries.empty()) return false;
        for (const auto& entry : entries) {
            if (entry.first >= nSpecies_) return false;
            if (entry.first < continuousSpecies_.size() &&
                continuousSpecies_[entry.first]) {
                return false;
            }
            const auto spName =
                network_.species.get(entry.first).getSpeciesGraph().toString();
            if (spName.find("__rate_rule_state__") == std::string::npos) {
                return false;
            }
        }
        return true;
    };
    enum class RootTerm { Static, Dynamic, Unsupported };
    std::function<RootTerm(const ast::Expression&)> classify =
        [&](const ast::Expression& value) -> RootTerm {
            if (isPiecewiseConstantParamObservable(value)) return RootTerm::Static;
            if (dynamicAtom(value)) return RootTerm::Dynamic;
            if (value.kind() == ast::ExpressionKind::Number) return RootTerm::Static;
            if (value.kind() == ast::ExpressionKind::Identifier) {
                const auto& parameters = model_.getParameters();
                if (parameters.contains(value.name()) &&
                    !parameters.isTimeDependent(value.name())) return RootTerm::Static;
                return RootTerm::Unsupported;
            }
            const auto& op = value.name();
            if (value.kind() == ast::ExpressionKind::Unary && (op == "+" || op == "-"))
                return classify(value.args().front());
            if (value.kind() != ast::ExpressionKind::Binary) return RootTerm::Unsupported;
            if (op == "/") {
                if (isProvablyStrictlyPositiveInvariant(value.args()[1])) {
                    return classify(value.args()[0]);
                }
                return RootTerm::Unsupported;
            }
            if (op == "*") {
                const auto isMinusOne = [](const ast::Expression& expr) -> bool {
                    if (expr.kind() == ast::ExpressionKind::Number) {
                        return expr.numberValue() == -1.0;
                    }
                    if (expr.kind() == ast::ExpressionKind::Unary && expr.name() == "-" &&
                        expr.args().size() == 1 &&
                        expr.args()[0].kind() == ast::ExpressionKind::Number) {
                        return expr.args()[0].numberValue() == 1.0;
                    }
                    return false;
                };
                const auto isInverse = [&](const ast::Expression& expr) -> const ast::Expression* {
                    if (expr.kind() == ast::ExpressionKind::Binary &&
                        (expr.name() == "**" || expr.name() == "^") &&
                        expr.args().size() == 2 &&
                        isMinusOne(expr.args()[1])) {
                        return &expr.args()[0];
                    }
                    return nullptr;
                };
                if (const auto* denom = isInverse(value.args()[1])) {
                    if (isProvablyStrictlyPositiveInvariant(*denom)) {
                        return classify(value.args()[0]);
                    }
                    return RootTerm::Unsupported;
                }
                if (const auto* denom = isInverse(value.args()[0])) {
                    if (isProvablyStrictlyPositiveInvariant(*denom)) {
                        return classify(value.args()[1]);
                    }
                    return RootTerm::Unsupported;
                }
            }
            if ((op == "**" || op == "^") &&
                value.args().size() == 2) {
                const auto isMinusOne = [](const ast::Expression& expr) -> bool {
                    if (expr.kind() == ast::ExpressionKind::Number) {
                        return expr.numberValue() == -1.0;
                    }
                    if (expr.kind() == ast::ExpressionKind::Unary && expr.name() == "-" &&
                        expr.args().size() == 1 &&
                        expr.args()[0].kind() == ast::ExpressionKind::Number) {
                        return expr.args()[0].numberValue() == 1.0;
                    }
                    return false;
                };
                if (isMinusOne(value.args()[1])) {
                    if (isProvablyStrictlyPositiveInvariant(value.args()[0])) {
                        return RootTerm::Dynamic;
                    }
                    return RootTerm::Unsupported;
                }
            }
            if (op != "+" && op != "-" && op != "*") return RootTerm::Unsupported;
            const auto left = classify(value.args()[0]);
            const auto right = classify(value.args()[1]);
            if (left == RootTerm::Unsupported || right == RootTerm::Unsupported ||
                (op == "*" && left == RootTerm::Dynamic && right == RootTerm::Dynamic))
                return RootTerm::Unsupported;
            return left == RootTerm::Dynamic || right == RootTerm::Dynamic
                ? RootTerm::Dynamic : RootTerm::Static;
        };
    for (const auto& event : nativeEvents_) {
        const auto expandedTrigger = functionEvaluator_.expandFunctions(event.trigger);
        const auto originalConjuncts = triggerConjuncts(event.trigger);
        const auto expandedConjuncts = triggerConjuncts(expandedTrigger);
        for (std::size_t index = 0; index < expandedConjuncts.size(); ++index) {
            const auto* conjunct = expandedConjuncts[index];
            const auto& arguments = conjunct->args();
            // Preserve the direct-atom comparisons accepted by the existing runtime.
            if (dynamicAtom(arguments[0]) || dynamicAtom(arguments[1])) continue;
            const auto left = classify(arguments[0]);
            const auto right = classify(arguments[1]);
            if (left != RootTerm::Unsupported && right != RootTerm::Unsupported &&
                (left == RootTerm::Dynamic || right == RootTerm::Dynamic)) continue;
            // A conjunct of any arithmetic form over species that only events
            // change is admitted: it is re-tested at every event execution.
            if (index < originalConjuncts.size() &&
                isDiscreteConjunct(*originalConjuncts[index])) {
                continue;
            }
            throw std::runtime_error(
                "bng3_events trigger requires one time or species observable "
                "against a static threshold, or a comparison of species that only "
                "events change");
        }
    }
    // The runtime's contract is uniform: the trigger's rising edge is the
    // first sign change of the root function, and the root function is
    // positive exactly where the trigger holds.  A strict inequality is true
    // on one side of its root, so the sign change is exactly the rising
    // edge; a non-strict inequality is also true at a tangential contact
    // that leaves no sign change, which the crossing detection cannot see.
    // Both forms therefore carry the same documented limitation, and neither
    // needs a monotonicity proof on the state.
}

double OdeIntegrator::evaluateParameterWithEventState(
    const std::string& name, double time,
    const std::unordered_map<std::string, double>& eventValues) const {
    const double modelTime = expressionClock(time);
    const auto assigned = eventValues.find(name);
    if (assigned != eventValues.end()) return assigned->second;
    if (eventDependentParameterNames_.find(name) ==
        eventDependentParameterNames_.end()) {
        return model_.getParameters().evaluate(name, modelTime);
    }

    std::unordered_set<std::string> visiting;
    std::function<double(const std::string&)> resolve =
        [&](const std::string& parameterName) -> double {
            const auto value = eventValues.find(parameterName);
            if (value != eventValues.end()) return value->second;
            if (eventDependentParameterNames_.find(parameterName) ==
                eventDependentParameterNames_.end()) {
                return model_.getParameters().evaluate(parameterName, modelTime);
            }
            if (!model_.getParameters().contains(parameterName)) {
                return model_.getParameters().evaluate(parameterName, modelTime);
            }
            if (!visiting.insert(parameterName).second) {
                throw std::runtime_error(
                    "Circular parameter dependency detected at '" +
                    parameterName + "'");
            }
            const auto resolvedValue = functionEvaluator_.evaluate(
                model_.getParameters().get(parameterName).getExpression(),
                resolve, modelTime);
            visiting.erase(parameterName);
            return resolvedValue;
        };
    return resolve(name);
}

void OdeIntegrator::validateEventTargets() {
    if (nativeEvents_.empty()) return;
    for (auto& event : nativeEvents_) {
        for (const auto& assignment : event.assignments) {
            const auto found = observableIndex_.find(assignment.target);
            if (found == observableIndex_.end()) {
                if (!model_.getParameters().contains(assignment.target) ||
                    model_.getParameters().isTimeDependent(assignment.target)) {
                    throw std::runtime_error(
                        "bng3_events assignment target must be a species observable or static parameter");
                }
                const auto duplicate = std::find_if(
                    event.targets.begin(), event.targets.end(),
                    [&](const NativeEventTarget& target) {
                        return target.kind == NativeEventTarget::Kind::Parameter &&
                               target.parameterName == assignment.target;
                    });
                if (duplicate != event.targets.end()) {
                    throw std::runtime_error(
                        "bng3_events assignments alias the same parameter");
                }
                event.targets.push_back({
                    NativeEventTarget::Kind::Parameter, 0, assignment.target});
                continue;
            }
            const auto& entries = compiledGroups_[found->second].entries;
            if (entries.size() != 1 || entries.front().second != 1.0 ||
                fixedSpecies_[entries.front().first]) {
                throw std::runtime_error("bng3_events assignment target must identify one nonconstant species with weight one");
            }
            const auto target = entries.front().first;
            const auto duplicate = std::find_if(
                event.targets.begin(), event.targets.end(),
                [&](const NativeEventTarget& existing) {
                    return existing.kind == NativeEventTarget::Kind::Species &&
                           existing.speciesIndex == target;
                });
            if (duplicate != event.targets.end()) {
                throw std::runtime_error("bng3_events assignments alias the same species");
            }
            event.targets.push_back({NativeEventTarget::Kind::Species, target, {}});
        }
    }
}

double OdeIntegrator::eventValue(const ast::Expression& expression,
                                 double time, const double* state) const {
    return evaluateExpressionWithHistory(expression, time, state);
}

namespace {

double drawSbmlDistribution(const std::string& name,
                           const std::vector<double>& args,
                           std::mt19937_64& rng) {
    const auto requireCount = [&](std::initializer_list<std::size_t> allowed) {
        if (std::find(allowed.begin(), allowed.end(), args.size()) == allowed.end()) {
            throw std::runtime_error("SBML distrib function '" + name +
                                     "' has an invalid argument count");
        }
    };
    const auto requireFinite = [&](std::size_t index) {
        if (!std::isfinite(args[index])) {
            throw std::runtime_error("SBML distrib function '" + name +
                                     "' requires finite parameters");
        }
    };
    const auto sampleBounded = [&](const std::function<double()>& sample,
                                   double minimum, double maximum,
                                   bool discrete) {
        if (!(minimum <= maximum) ||
            (!discrete && !(minimum < maximum)) ||
            (discrete && std::ceil(minimum) > std::floor(maximum))) {
            throw std::runtime_error("SBML distrib function '" + name +
                                     "' has invalid truncation bounds");
        }
        for (std::size_t attempt = 0; attempt < 1000000; ++attempt) {
            const double value = sample();
            if (value >= minimum && (discrete ? value <= maximum : value < maximum)) {
                return value;
            }
        }
        throw std::runtime_error("SBML distrib function '" + name +
                                 "' could not draw within its truncation bounds");
    };
    const auto bounds = [&](std::size_t index) {
        return std::pair<double, double>{
            args.size() > index ? args[index] : -std::numeric_limits<double>::infinity(),
            args.size() > index + 1 ? args[index + 1]
                                    : std::numeric_limits<double>::infinity()};
    };
    const auto unit = [&]() {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double value = distribution(rng);
        while (value <= 0.0 || value >= 1.0) value = distribution(rng);
        return value;
    };

    if (name == "distrib_normal") {
        requireCount({2, 4});
        requireFinite(0);
        requireFinite(1);
        if (!(args[1] > 0.0)) {
            throw std::runtime_error("SBML normal stdev must be positive");
        }
        const auto [minimum, maximum] = bounds(2);
        std::normal_distribution<double> distribution(args[0], args[1]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_uniform") {
        requireCount({2});
        requireFinite(0);
        requireFinite(1);
        if (!(args[0] < args[1])) {
            throw std::runtime_error("SBML uniform minimum must be less than maximum");
        }
        const double span = args[1] - args[0];
        if (std::isfinite(span)) {
            std::uniform_real_distribution<double> distribution(args[0], args[1]);
            return distribution(rng);
        }
        std::uniform_real_distribution<double> unitDist(0.0, 1.0);
        const double u = unitDist(rng);
        // Since args[1] - args[0] overflowed while both endpoints are finite,
        // args[0] < 0 < args[1], so the two terms have opposite signs and the
        // convex combination cannot overflow.
        const double draw = (1.0 - u) * args[0] + u * args[1];
        return draw >= args[1] ? std::nextafter(args[1], args[0]) : draw;
    }
    if (name == "distrib_bernoulli") {
        requireCount({1});
        requireFinite(0);
        if (args[0] < 0.0 || args[0] > 1.0) {
            throw std::runtime_error("SBML Bernoulli probability must be in [0, 1]");
        }
        std::bernoulli_distribution distribution(args[0]);
        return distribution(rng) ? 1.0 : 0.0;
    }
    if (name == "distrib_binomial") {
        requireCount({2, 4});
        requireFinite(0);
        requireFinite(1);
        if (args[0] < 0.0 || std::floor(args[0]) != args[0] ||
            args[0] > static_cast<double>(std::numeric_limits<int>::max()) ||
            args[1] < 0.0 || args[1] > 1.0) {
            throw std::runtime_error("SBML binomial parameters are invalid");
        }
        const auto [minimum, maximum] = bounds(2);
        std::binomial_distribution<int> distribution(
            static_cast<int>(args[0]), args[1]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, true);
    }
    if (name == "distrib_cauchy") {
        requireCount({1, 2, 4});
        const double location = args.size() == 1 ? 0.0 : args[0];
        const double scale = args.size() == 1 ? args[0] : args[1];
        if (!std::isfinite(location) || !std::isfinite(scale) || !(scale > 0.0)) {
            throw std::runtime_error("SBML Cauchy parameters are invalid");
        }
        const auto [minimum, maximum] = bounds(2);
        std::cauchy_distribution<double> distribution(location, scale);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_chisquare") {
        requireCount({1, 3});
        requireFinite(0);
        if (!(args[0] > 0.0)) {
            throw std::runtime_error("SBML chi-square degrees of freedom must be positive");
        }
        const auto [minimum, maximum] = bounds(1);
        std::chi_squared_distribution<double> distribution(args[0]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_exponential") {
        requireCount({1, 3});
        requireFinite(0);
        if (!(args[0] > 0.0)) {
            throw std::runtime_error("SBML exponential rate must be positive");
        }
        const auto [minimum, maximum] = bounds(1);
        std::exponential_distribution<double> distribution(args[0]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_gamma") {
        requireCount({2, 4});
        requireFinite(0);
        requireFinite(1);
        if (!(args[0] > 0.0) || !(args[1] > 0.0)) {
            throw std::runtime_error("SBML gamma shape and scale must be positive");
        }
        const auto [minimum, maximum] = bounds(2);
        std::gamma_distribution<double> distribution(args[0], args[1]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_laplace") {
        requireCount({1, 2, 4});
        const double location = args.size() == 1 ? 0.0 : args[0];
        const double scale = args.size() == 1 ? args[0] : args[1];
        if (!std::isfinite(location) || !std::isfinite(scale) || !(scale > 0.0)) {
            throw std::runtime_error("SBML Laplace parameters are invalid");
        }
        const auto [minimum, maximum] = bounds(2);
        const auto sample = [&]() {
            const double u = unit();
            return u < 0.5 ? location + scale * std::log(2.0 * u)
                           : location - scale * std::log(2.0 * (1.0 - u));
        };
        return sampleBounded(sample, minimum, maximum, false);
    }
    if (name == "distrib_lognormal") {
        requireCount({2, 4});
        requireFinite(0);
        requireFinite(1);
        if (!(args[1] > 0.0)) {
            throw std::runtime_error("SBML lognormal stdev must be positive");
        }
        const auto [minimum, maximum] = bounds(2);
        std::lognormal_distribution<double> distribution(args[0], args[1]);
        return sampleBounded([&]() { return distribution(rng); }, minimum,
                             maximum, false);
    }
    if (name == "distrib_poisson") {
        requireCount({1, 3});
        requireFinite(0);
        if (args[0] < 0.0) {
            throw std::runtime_error("SBML Poisson rate must be nonnegative");
        }
        const auto [minimum, maximum] = bounds(1);
        const double mean = args[0];
        if (mean == 0.0) {
            if (!(minimum <= maximum) || std::ceil(minimum) > std::floor(maximum)) {
                throw std::runtime_error("SBML distrib function '" + name +
                                         "' has invalid truncation bounds");
            }
            if (0.0 < minimum || 0.0 > maximum) {
                throw std::runtime_error("SBML distrib function '" + name +
                                         "' could not draw within its truncation bounds");
            }
            return 0.0;
        }
        if (mean > 1e9) {
            std::normal_distribution<double> normal(mean, std::sqrt(mean));
            return sampleBounded(
                [&]() {
                    const double draw = std::round(normal(rng));
                    if (!std::isfinite(draw)) {
                        throw std::runtime_error(
                            "SBML distrib function '" + name +
                            "' produced a non-finite sample");
                    }
                    return draw < 0.0 ? 0.0 : draw;
                },
                minimum, maximum, true);
        }
        std::poisson_distribution<unsigned long long> distribution(mean);
        return sampleBounded(
            [&]() { return static_cast<double>(distribution(rng)); }, minimum,
            maximum, true);
    }
    if (name == "distrib_rayleigh") {
        requireCount({1, 3});
        requireFinite(0);
        if (!(args[0] > 0.0)) {
            throw std::runtime_error("SBML Rayleigh scale must be positive");
        }
        const auto [minimum, maximum] = bounds(1);
        const auto sample = [&]() { return args[0] * std::sqrt(-2.0 * std::log(1.0 - unit())); };
        return sampleBounded(sample, minimum, maximum, false);
    }
    throw std::runtime_error("Unsupported SBML distrib function '" + name + "'");
}

}  // namespace

double OdeIntegrator::eventAssignmentValue(const ast::Expression& expression,
                                            double time,
                                            const double* state) const {
    auto expanded = functionEvaluator_.expandFunctions(expression);
    std::function<bool(const ast::Expression&)> hasDraw;
    hasDraw = [&](const ast::Expression& current) {
        if (current.kind() == ast::ExpressionKind::Function &&
            current.name().rfind("distrib_", 0) == 0) {
            return true;
        }
        return std::any_of(current.args().begin(), current.args().end(), hasDraw);
    };
    if (hasDraw(expanded) &&
        (activeSimulationSession_ == nullptr ||
         !activeSimulationSession_->rngInitialized)) {
        throw std::runtime_error(
            "SBML distrib draws require a seeded simulation session");
    }
    std::function<ast::Expression(const ast::Expression&)> sampleDraws;
    sampleDraws = [&](const ast::Expression& current) -> ast::Expression {
        const auto& args = current.args();
        if (current.kind() == ast::ExpressionKind::Function &&
            current.name() == "if" && args.size() == 3) {
            // An event samples only the selected branch. Traversing both
            // branches would consume unused distribution draws and change
            // subsequent event values even when the condition selects a constant.
            const auto condition = sampleDraws(args[0]);
            const double condValue = eventValue(condition, time, state);
            const bool condTruthy = (condValue != 0.0 && !std::isnan(condValue));
            return sampleDraws(args[condTruthy ? 1 : 2]);
        }
        if (current.kind() == ast::ExpressionKind::Function &&
            current.name().rfind("distrib_", 0) == 0) {
            std::vector<double> parameters;
            parameters.reserve(args.size());
            for (const auto& argument : args) {
                const auto sampledArgument = sampleDraws(argument);
                parameters.push_back(eventValue(sampledArgument, time, state));
            }
            return ast::Expression::number(drawSbmlDistribution(
                current.name(), parameters, activeSimulationSession_->rng));
        }
        switch (current.kind()) {
        case ast::ExpressionKind::Number:
        case ast::ExpressionKind::Identifier:
            return current;
        case ast::ExpressionKind::Unary:
            return ast::Expression::unary(current.name(), sampleDraws(args.front()));
        case ast::ExpressionKind::Binary:
            return ast::Expression::binary(current.name(), sampleDraws(args[0]),
                                           sampleDraws(args[1]));
        case ast::ExpressionKind::Function:
        case ast::ExpressionKind::ObservableRef: {
            std::vector<ast::Expression> sampled;
            sampled.reserve(args.size());
            for (const auto& argument : args) sampled.push_back(sampleDraws(argument));
            return current.kind() == ast::ExpressionKind::Function
                ? ast::Expression::function(current.name(), std::move(sampled))
                : ast::Expression::observableRef(current.name(), std::move(sampled));
        }
        case ast::ExpressionKind::TableFunction:
            return ast::Expression::tableFunction(
                current.tableXValues(), current.tableYValues(),
                current.tableFilePath(), sampleDraws(args.front()),
                current.tableMethod());
        }
        throw std::runtime_error("Unsupported SBML event assignment expression");
    };
    const auto sampled = sampleDraws(expanded);
    const double value = eventValue(sampled, time, state);
    return value;
}

std::vector<double> OdeIntegrator::eventValues(const NativeEvent& event, double time,
                                                const double* state) const {
    std::vector<double> values;
    for (const auto& assignment : event.assignments) {
        values.push_back(eventAssignmentValue(assignment.value, time, state));
    }
    return values;
}

void OdeIntegrator::assignEventValues(const NativeEvent& event, std::vector<double>& state,
                                      const std::vector<double>& values) {
    if (values.size() != event.targets.size()) {
        throw std::runtime_error("bng3_events assignment values do not match targets");
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& target = event.targets[i];
        if (target.kind == NativeEventTarget::Kind::Species) {
            state[target.speciesIndex] = values[i];
            continue;
        }
        if (!activeSimulationSession_) {
            throw std::runtime_error(
                "bng3_events parameter assignments require a simulation session");
        }
        activeSimulationSession_->eventParameterValues[target.parameterName] =
            values[i];
    }
}

bool OdeIntegrator::triggerHolds(const ast::Expression& trigger, double time,
                                  const double* state) const {
    const auto clock = periodicClockTriggers_.find(&trigger);
    if (clock != periodicClockTriggers_.end()) {
        return time >= periodicEventClocks_[clock->second].next;
    }
    return eventValue(trigger, time, state) != 0.0;
}

bool OdeIntegrator::expressionDependsOnSpeciesSet(
    const ast::Expression& expression,
    const std::vector<bool>& speciesMask) const {
    if (speciesMask.empty()) return false;
    const auto expanded = functionEvaluator_.expandFunctions(expression);
    std::function<bool(const ast::Expression&)> walks =
        [&](const ast::Expression& node) -> bool {
            if (node.kind() == ast::ExpressionKind::Identifier ||
                node.kind() == ast::ExpressionKind::ObservableRef) {
                const auto& name = node.name();
                const auto found = observableIndex_.find(name);
                if (found != observableIndex_.end()) {
                    for (const auto& entry : compiledGroups_[found->second].entries) {
                        if (entry.first < speciesMask.size() &&
                            speciesMask[entry.first]) {
                            return true;
                        }
                    }
                }
                static constexpr const char* kSubPrefix = "__substrate_";
                if (name.rfind(kSubPrefix, 0) == 0) {
                    try {
                        const std::size_t idx = std::stoul(name.substr(12));
                        if (idx < speciesMask.size() && speciesMask[idx]) {
                            return true;
                        }
                    } catch (...) {}
                }
                if (name.rfind("__hill_active_", 0) == 0) {
                    try {
                        const std::size_t idx = std::stoul(name.substr(14));
                        if (idx < speciesMask.size() && speciesMask[idx]) {
                            return true;
                        }
                    } catch (...) {}
                }
            }
            return std::any_of(node.args().begin(), node.args().end(), walks);
        };
    return walks(expanded);
}

OdeIntegrator::HybridSsaPlan OdeIntegrator::analyzeHybridSsa() const {
    HybridSsaPlan plan;
    // Continuous hybrid rateRule stepping activates when native bng3_events
    // are present (where a Poisson-jump approximation of a continuous clock
    // corrupts event trigger times). Event-free models preserve direct SSA
    // propensity sampling for rateRule channels.
    if (nativeEvents_.empty()) {
        plan.exactHybridSupported = true;
        return plan;
    }
    std::size_t rateRuleCount = 0;
    std::size_t discreteCount = 0;
    for (const auto& rxn : compiledRxns_) {
        if (rxn.isRateRuleChannel) {
            ++rateRuleCount;
        } else {
            ++discreteCount;
        }
    }
    plan.hasRateRuleChannels = rateRuleCount > 0;
    plan.allRateRuleChannels = rateRuleCount > 0 && discreteCount == 0;
    if (!plan.hasRateRuleChannels) {
        plan.exactHybridSupported = true;
        return plan;
    }

    plan.continuousSpecies.assign(nSpecies_, false);
    for (const auto& rxn : compiledRxns_) {
        if (!rxn.isRateRuleChannel) continue;
        if (!rxn.reactantIndices.empty() || rxn.productIndices.size() != 1 ||
            rxn.productIndices.front() >= nSpecies_) {
            plan.unsupportedReason =
                "rateRule channel has unsupported stoichiometry for hybrid SSA";
            return plan;
        }
        if (rxn.delay > 0.0) {
            plan.unsupportedReason =
                "delayed rateRule channel is not supported in hybrid SSA";
            return plan;
        }
        // A promoted event-assigned parameter carries a synthetic zero drift
        // channel (dx/dt = 0). It is piecewise constant between events and
        // does not drift continuously, so discrete reactions may read it.
        if (!rxn.isFunctional && rxn.rateConstant == 0.0) {
            continue;
        }
        plan.continuousSpecies[rxn.productIndices.front()] = true;
    }

    // Between discrete jumps/events, continuous rateRule channels must have
    // exact constant drift (independent of time and of continuous states).
    for (const auto& rxn : compiledRxns_) {
        if (!rxn.isRateRuleChannel) continue;
        if (rxn.isTimeDependent) {
            plan.unsupportedReason =
                "time-dependent rateRule cannot be stepped analytically in hybrid SSA";
            return plan;
        }
        if (rxn.isFunctional && rxn.functionalRateExpr &&
            expressionDependsOnSpeciesSet(*rxn.functionalRateExpr,
                                          plan.continuousSpecies)) {
            plan.unsupportedReason =
                "continuous-state-dependent rateRule cannot be stepped analytically in hybrid SSA";
            return plan;
        }
    }

    // Discrete SSA propensities must remain piecewise constant between jumps
    // (independent of continuously drifting rateRule species).
    for (const auto& rxn : compiledRxns_) {
        if (rxn.isRateRuleChannel) continue;
        for (const auto idx : rxn.reactantIndices) {
            if (idx < plan.continuousSpecies.size() &&
                plan.continuousSpecies[idx]) {
                plan.unsupportedReason =
                    "discrete SSA reaction depends on continuously varying rateRule state";
                return plan;
            }
        }
        if (rxn.isFunctional && rxn.functionalRateExpr &&
            expressionDependsOnSpeciesSet(*rxn.functionalRateExpr,
                                          plan.continuousSpecies)) {
            plan.unsupportedReason =
                "discrete SSA propensity depends on continuously varying rateRule state";
            return plan;
        }
    }

    // Every native event trigger that reads time or continuous rateRule species
    // must be affine in (time, continuous rateRule species) so crossings are
    // scheduled analytically without numerical root-finding drift.
    const auto readsContinuousOrClock =
        [&](const auto& self, const ast::Expression& expression) -> bool {
            if ((expression.kind() == ast::ExpressionKind::Identifier ||
                 expression.kind() == ast::ExpressionKind::Function) &&
                (isClockSymbol(expression.name()) ||
                 (model_.getParameters().contains(expression.name()) &&
                  model_.getParameters().isTimeDependent(expression.name())))) {
                return true;
            }
            if (expression.kind() == ast::ExpressionKind::Identifier ||
                expression.kind() == ast::ExpressionKind::ObservableRef) {
                const auto found = observableIndex_.find(expression.name());
                if (found != observableIndex_.end()) {
                    for (const auto& entry :
                         compiledGroups_[found->second].entries) {
                        if (entry.first < plan.continuousSpecies.size() &&
                            plan.continuousSpecies[entry.first]) {
                            return true;
                        }
                    }
                }
            }
            return std::any_of(expression.args().begin(),
                               expression.args().end(),
                               [&](const auto& child) {
                                   return self(self, child);
                               });
        };
    for (const auto& event : nativeEvents_) {
        const auto expanded = functionEvaluator_.expandFunctions(event.trigger);
        if (!readsContinuousOrClock(readsContinuousOrClock, expanded)) continue;
        for (const auto* conjunct : triggerConjuncts(expanded)) {
            const auto& args = conjunct->args();
            if (args.size() != 2 ||
                !isAffineInTime(args[0], &plan.continuousSpecies) ||
                !isAffineInTime(args[1], &plan.continuousSpecies)) {
                plan.unsupportedReason =
                    "non-affine continuous or time-dependent native event trigger";
                return plan;
            }
        }
    }

    plan.exactHybridSupported = true;
    return plan;
}

bool OdeIntegrator::isAffineInTime(
    const ast::Expression& expression,
    const std::vector<bool>* continuousSpecies) const {
    const auto expanded = functionEvaluator_.expandFunctions(expression);
    // Returns 0 = constant between jumps, 1 = affine in time/continuous states, -1 = unsupported.
    std::function<int(const ast::Expression&)> classify =
        [&](const ast::Expression& node) -> int {
            switch (node.kind()) {
            case ast::ExpressionKind::Number:
                return 0;
            case ast::ExpressionKind::Identifier:
            case ast::ExpressionKind::ObservableRef: {
                const auto& name = node.name();
                if (isClockSymbol(name)) return 1;
                const auto obsIt = observableIndex_.find(name);
                if (obsIt != observableIndex_.end()) {
                    if (continuousSpecies != nullptr) {
                        for (const auto& entry :
                             compiledGroups_[obsIt->second].entries) {
                            if (entry.first < continuousSpecies->size() &&
                                (*continuousSpecies)[entry.first]) {
                                return 1;
                            }
                        }
                    }
                    return 0;
                }
                if (model_.getParameters().contains(name)) {
                    if (model_.getParameters().isTimeDependent(name)) return -1;
                    return 0;
                }
                return 0;
            }
            case ast::ExpressionKind::Unary: {
                if (node.name() != "+" && node.name() != "-") return -1;
                return classify(node.args().front());
            }
            case ast::ExpressionKind::Binary: {
                const auto& op = node.name();
                if (node.args().size() != 2) return -1;
                const int left = classify(node.args()[0]);
                const int right = classify(node.args()[1]);
                if (left < 0 || right < 0) return -1;
                if (op == "+" || op == "-") return std::max(left, right);
                if (op == "*") {
                    if (left == 1 && right == 1) return -1;
                    return std::max(left, right);
                }
                if (op == "/") {
                    if (right != 0) return -1;
                    return left;
                }
                if (left == 0 && right == 0) return 0;
                return -1;
            }
            case ast::ExpressionKind::Function: {
                if (isClockSymbol(node.name())) return 1;
                if (node.name() == "delay" || node.name() == "tfun" ||
                    node.name() == "TFUN") {
                    return -1;
                }
                for (const auto& arg : node.args()) {
                    if (classify(arg) != 0) return -1;
                }
                return 0;
            }
            case ast::ExpressionKind::TableFunction:
                return -1;
            }
            return -1;
        };
    return classify(expanded) >= 0;
}

std::pair<double, double> OdeIntegrator::evaluateAffineInTime(
    const ast::Expression& expression, double time, const double* state,
    const std::vector<double>* continuousRates) const {
    const auto expanded = functionEvaluator_.expandFunctions(expression);
    std::function<std::pair<double, double>(const ast::Expression&)> eval =
        [&](const ast::Expression& node) -> std::pair<double, double> {
            switch (node.kind()) {
            case ast::ExpressionKind::Number:
                return {node.numberValue(), 0.0};
            case ast::ExpressionKind::Identifier:
            case ast::ExpressionKind::ObservableRef: {
                if (isClockSymbol(node.name())) {
                    return {expressionClock(time), 1.0 / modelTimeScale_};
                }
                double slope = 0.0;
                if (continuousRates != nullptr) {
                    const auto obsIt = observableIndex_.find(node.name());
                    if (obsIt != observableIndex_.end()) {
                        for (const auto& entry :
                             compiledGroups_[obsIt->second].entries) {
                            if (entry.first < continuousRates->size()) {
                                slope += entry.second *
                                         (*continuousRates)[entry.first];
                            }
                        }
                    }
                }
                return {eventValue(node, time, state), slope};
            }
            case ast::ExpressionKind::Unary: {
                auto inner = eval(node.args().front());
                if (node.name() == "-") return {-inner.first, -inner.second};
                return inner;
            }
            case ast::ExpressionKind::Binary: {
                const auto& op = node.name();
                if (op == "+" || op == "-" || op == "*" || op == "/") {
                    const auto left = eval(node.args()[0]);
                    const auto right = eval(node.args()[1]);
                    if (op == "+") return {left.first + right.first, left.second + right.second};
                    if (op == "-") return {left.first - right.first, left.second - right.second};
                    if (op == "*") {
                        return {left.first * right.first,
                                left.second * right.first + left.first * right.second};
                    }
                    return {left.first / right.first, left.second / right.first};
                }
                return {eventValue(node, time, state), 0.0};
            }
            case ast::ExpressionKind::Function:
                if (isClockSymbol(node.name())) {
                    return {expressionClock(time), 1.0 / modelTimeScale_};
                }
                return {eventValue(node, time, state), 0.0};
            case ast::ExpressionKind::TableFunction:
                return {eventValue(node, time, state), 0.0};
            }
            return {eventValue(node, time, state), 0.0};
        };
    return eval(expanded);
}

bool OdeIntegrator::triggerHoldsAtRightLimit(
    const ast::Expression& trigger, double time, const double* state,
    const std::vector<double>* continuousRates,
    const std::vector<bool>* continuousSpecies) const {
    const auto clock = periodicClockTriggers_.find(&trigger);
    if (clock != periodicClockTriggers_.end()) {
        return time >= periodicEventClocks_[clock->second].next;
    }
    const auto conjuncts = triggerConjuncts(trigger);
    for (const auto* conjunct : conjuncts) {
        const auto& args = conjunct->args();
        if (args.size() != 2 ||
            !isAffineInTime(args[0], continuousSpecies) ||
            !isAffineInTime(args[1], continuousSpecies)) {
            if (!triggerHolds(*conjunct, time, state)) return false;
            continue;
        }
        const auto lhs =
            evaluateAffineInTime(args[0], time, state, continuousRates);
        const auto rhs =
            evaluateAffineInTime(args[1], time, state, continuousRates);
        const double diff0 = lhs.first - rhs.first;
        const double diff1 = lhs.second - rhs.second;
        const auto& op = conjunct->name();
        if (op == "==") {
            if (!(diff0 == 0.0 && diff1 == 0.0)) return false;
            continue;
        }
        const double sign = (op[0] == '<') ? -1.0 : 1.0;
        const double g0 = sign * diff0;
        const double g1 = sign * diff1;
        const bool strict = (op == "<" || op == ">");
        if (g1 == 0.0) {
            if (strict ? !(g0 > 0.0) : !(g0 >= 0.0)) return false;
        } else {
            if (!(g0 > 0.0 || (g0 == 0.0 && g1 > 0.0))) return false;
        }
    }
    return true;
}

bool OdeIntegrator::triggerHoldsAtRightLimitWithDerivatives(
    const ast::Expression& trigger, double time, const double* state,
    const std::vector<double>& derivatives) const {
    const auto clock = periodicClockTriggers_.find(&trigger);
    if (clock != periodicClockTriggers_.end()) {
        return time >= periodicEventClocks_[clock->second].next;
    }
    for (const auto* conjunct : triggerConjuncts(trigger)) {
        if (discreteEventConjuncts_.count(conjunct) || conjunct->name() == "==") {
            if (!triggerHolds(*conjunct, time, state)) return false;
            continue;
        }
        const double val = eventRootValue(*conjunct, time, state);
        const double deriv = eventRootDerivative(*conjunct, time, state, derivatives);
        const double scale = eventRootScale(*conjunct, time, state);
        const double tol = std::max(
            1e-9 * scale,
            1e-9 * std::abs(deriv) * std::max(1.0, std::abs(time)));
        if (val > tol) continue;
        if (val < -tol) return false;
        const bool strict = (conjunct->name() == "<" || conjunct->name() == ">");
        if (strict ? !(deriv > 0.0) : !(deriv >= 0.0)) return false;
    }
    return true;
}

void OdeIntegrator::pruneNonPersistentEvents(
    double time, const std::vector<double>& state, bool rightLimit,
    const std::vector<double>* continuousRates,
    const std::vector<bool>* continuousSpecies) {
    constexpr double timeTolerance = 0.0;
    pendingEvents_.erase(
        std::remove_if(
            pendingEvents_.begin(), pendingEvents_.end(),
            [&](const PendingEvent& pending) {
                const auto& event = nativeEvents_[pending.event];
                if (event.persistent) return false;
                if (rightLimit) {
                    return !triggerHoldsAtRightLimit(
                        event.trigger, time, state.data(), continuousRates,
                        continuousSpecies);
                }
                if (triggerHolds(event.trigger, time, state.data())) {
                    return false;
                }
                const bool justRose =
                    std::abs(triggerRoseAt_[pending.event] - time) <= timeTolerance;
                if (justRose &&
                    triggerHoldsAtRightLimit(event.trigger, time, state.data(),
                                             continuousRates,
                                             continuousSpecies)) {
                    return false;
                }
                return true;
            }),
        pendingEvents_.end());
}

void OdeIntegrator::pruneNonPersistentAtRightLimit(
    double time, const std::vector<double>& state,
    const std::vector<double>& derivatives) {
    if (pendingEvents_.empty()) return;
    constexpr double timeTolerance = 0.0;
    pendingEvents_.erase(
        std::remove_if(
            pendingEvents_.begin(), pendingEvents_.end(),
            [&](const PendingEvent& pending) {
                const auto& event = nativeEvents_[pending.event];
                if (event.persistent) return false;
                if (pending.executionTime <= time + timeTolerance) return false;
                for (const auto* conjunct : triggerConjuncts(event.trigger)) {
                    if (discreteEventConjuncts_.count(conjunct)) {
                        if (!triggerHolds(*conjunct, time, state.data())) {
                            return true;
                        }
                        continue;
                    }
                    const double val = eventRootValue(*conjunct, time, state.data());
                    const double tol = 1e-9 * (1.0 + std::abs(val));
                    if (val < -tol) {
                        return true;
                    }
                    if (std::abs(val) <= tol) {
                        const double deriv = eventRootDerivative(
                            *conjunct, time, state.data(), derivatives);
                        if (std::isfinite(deriv) && deriv < 0.0) {
                            return true;
                        }
                    }
                }
                return false;
            }),
        pendingEvents_.end());
}

double OdeIntegrator::nextSsaTimeTriggerTime(
    double time, double tLimit, const std::vector<double>& state,
    const std::vector<bool>& triggerHeld,
    const std::vector<double>* continuousRates,
    const std::vector<bool>* continuousSpecies) const {
    double earliest = std::numeric_limits<double>::infinity();
    const double endpointRoundingTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(1.0, std::abs(tLimit));
    const bool hasDrift = continuousRates != nullptr && !continuousRates->empty();
    std::vector<double> propagated;
    const auto stateDataAt = [&](double targetTime) -> const double* {
        if (!hasDrift) return state.data();
        propagated = state;
        const double dt = targetTime - time;
        for (std::size_t s = 0; s < propagated.size() && s < continuousRates->size(); ++s) {
            const double rate = (*continuousRates)[s];
            if (rate != 0.0) propagated[s] += rate * dt;
        }
        return propagated.data();
    };
    for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
        const auto& trigger = nativeEvents_[index].trigger;
        const auto conjuncts = triggerConjuncts(trigger);
        std::vector<double> candidates;
        for (const auto* conjunct : conjuncts) {
            const auto& args = conjunct->args();
            if (args.size() != 2 ||
                !isAffineInTime(args[0], continuousSpecies) ||
                !isAffineInTime(args[1], continuousSpecies)) {
                continue;
            }
            const auto lhs =
                evaluateAffineInTime(args[0], time, state.data(), continuousRates);
            const auto rhs =
                evaluateAffineInTime(args[1], time, state.data(), continuousRates);
            const double diff0 = lhs.first - rhs.first;
            const double diff1 = lhs.second - rhs.second;
            if (!std::isfinite(diff0) || !std::isfinite(diff1) || diff1 == 0.0) {
                continue;
            }
            const double dt = -diff0 / diff1;
            const double crossTime = time + dt;
            if (dt > 0.0 && crossTime <= tLimit + endpointRoundingTol) {
                candidates.push_back(crossTime);
            }
        }
        if (candidates.empty()) continue;
        std::sort(candidates.begin(), candidates.end());
        for (const double crossTime : candidates) {
            if (crossTime >= earliest) break;
            const auto crossesAt = [&](double candidateTime) -> bool {
                const double* data = stateDataAt(candidateTime);
                const bool holdsAt = triggerHolds(trigger, candidateTime, data);
                const bool holdsAfter =
                    (candidateTime < tLimit)
                        ? triggerHoldsAtRightLimit(trigger, candidateTime, data,
                                                   continuousRates,
                                                   continuousSpecies)
                        : holdsAt;
                const bool prevHeld = triggerHeld[index];
                return holdsAt != prevHeld || holdsAfter != prevHeld;
            };
            if (crossTime > time && crossesAt(crossTime)) {
                earliest = crossTime;
                break;
            }
            // Guard against 1-ULP under-rounding at an analytical root
            // (e.g. non-dyadic arithmetic such as 3.0 * time >= 0.9,
            // time / 0.1 >= 3.0, or state + drift * dt). Without continuous
            // drift, callers clamp wakeups to tLimit before re-evaluating
            // time-only triggers, so only accept a nudged wakeup <= tLimit.
            const double nudged = std::nextafter(
                crossTime, std::numeric_limits<double>::infinity());
            const double nudgedLimit = hasDrift ? (tLimit + endpointRoundingTol) : tLimit;
            if (nudged > time && nudged <= nudgedLimit &&
                nudged < earliest && crossesAt(nudged)) {
                earliest = nudged;
                break;
            }
        }
    }
    return earliest;
}

double OdeIntegrator::eventSideDerivative(const ast::Expression& expression,
                                           double time,
                                           const double* state,
                                           const std::vector<double>& derivatives) const {
    switch (expression.kind()) {
    case ast::ExpressionKind::Number:
        return 0.0;
    case ast::ExpressionKind::Identifier:
    case ast::ExpressionKind::ObservableRef: {
        if (isClockSymbol(expression.name())) return 1.0 / modelTimeScale_;
        const auto observable = observableIndex_.find(expression.name());
        if (observable != observableIndex_.end()) {
            double total = 0.0;
            for (const auto& entry : compiledGroups_[observable->second].entries) {
                if (entry.first < derivatives.size()) {
                    total += entry.second * derivatives[entry.first];
                }
            }
            return total;
        }
        if (functionIndex_.find(expression.name()) != functionIndex_.end()) {
            return eventSideDerivative(
                functionEvaluator_.expandFunctions(expression), time, state,
                derivatives);
        }
        return 0.0;
    }
    case ast::ExpressionKind::Unary:
        if (expression.name() == "-") {
            return -eventSideDerivative(expression.args().front(), time, state,
                                        derivatives);
        }
        return eventSideDerivative(expression.args().front(), time, state,
                                   derivatives);
    case ast::ExpressionKind::Binary: {
        const auto& lhs = expression.args()[0];
        const auto& rhs = expression.args()[1];
        const double left = eventSideDerivative(lhs, time, state, derivatives);
        const double right = eventSideDerivative(rhs, time, state, derivatives);
        if (expression.name() == "+") return left + right;
        if (expression.name() == "-") return left - right;
        if (expression.name() == "*") {
            return left * eventValue(rhs, time, state) +
                   eventValue(lhs, time, state) * right;
        }
        if (expression.name() == "/") {
            const double rVal = eventValue(rhs, time, state);
            const double lVal = eventValue(lhs, time, state);
            if (rVal == 0.0) {
                return (left * rVal - lVal * right) / (rVal * rVal);
            }
            return (left - (lVal / rVal) * right) / rVal;
        }
        if ((expression.name() == "**" || expression.name() == "^") &&
            expression.args().size() == 2) {
            const double lVal = eventValue(lhs, time, state);
            const double rVal = eventValue(rhs, time, state);
            double derivative = 0.0;
            if (left != 0.0 && rVal != 0.0) {
                derivative += rVal * std::pow(lVal, rVal - 1.0) * left;
            }
            if (right != 0.0 && lVal > 0.0) {
                derivative += std::pow(lVal, rVal) * std::log(lVal) * right;
            }
            return derivative;
        }
        return 0.0;
    }
    case ast::ExpressionKind::Function:
        if (expression.args().empty() && isClockSymbol(expression.name())) {
            return 1.0 / modelTimeScale_;
        }
        if (expression.name() == "pow" && expression.args().size() == 2) {
            const auto& lhs = expression.args()[0];
            const auto& rhs = expression.args()[1];
            const double left = eventSideDerivative(lhs, time, state, derivatives);
            const double right = eventSideDerivative(rhs, time, state, derivatives);
            const double lVal = eventValue(lhs, time, state);
            const double rVal = eventValue(rhs, time, state);
            double derivative = 0.0;
            if (left != 0.0 && rVal != 0.0) {
                derivative += rVal * std::pow(lVal, rVal - 1.0) * left;
            }
            if (right != 0.0 && lVal > 0.0) {
                derivative += std::pow(lVal, rVal) * std::log(lVal) * right;
            }
            return derivative;
        }
        if (expression.name() == "abs" && expression.args().size() == 1) {
            const auto& argument = expression.args().front();
            const double value = eventValue(argument, time, state);
            if (value == 0.0) return 0.0;
            return std::copysign(1.0, value) *
                   eventSideDerivative(argument, time, state, derivatives);
        }
        if (functionIndex_.find(expression.name()) != functionIndex_.end()) {
            return eventSideDerivative(
                functionEvaluator_.expandFunctions(expression), time, state,
                derivatives);
        }
        return 0.0;
    case ast::ExpressionKind::TableFunction:
        return 0.0;
    }
    return 0.0;
}

double OdeIntegrator::eventRootDerivative(const ast::Expression& trigger,
                                           double time,
                                           const double* state,
                                           const std::vector<double>& derivatives) const {
    const auto& arguments = trigger.args();
    const double difference =
        eventSideDerivative(arguments[0], time, state, derivatives) -
        eventSideDerivative(arguments[1], time, state, derivatives);
    // The root function is positive exactly where the trigger holds.
    return trigger.name()[0] == '<' ? -difference : difference;
}

std::vector<const ast::Expression*> OdeIntegrator::triggerConjuncts(
    const ast::Expression& trigger) {
    std::vector<const ast::Expression*> conjuncts;
    if (trigger.kind() == ast::ExpressionKind::Binary && trigger.name() == "&&") {
        for (const auto& child : trigger.args()) {
            for (const auto* conjunct : triggerConjuncts(child)) {
                conjuncts.push_back(conjunct);
            }
        }
        return conjuncts;
    }
    conjuncts.push_back(&trigger);
    return conjuncts;
}

bool OdeIntegrator::isStrictTrigger(const ast::Expression& trigger) {
    for (const auto* conjunct : triggerConjuncts(trigger)) {
        if (conjunct->name() != "<" && conjunct->name() != ">") return false;
    }
    return true;
}

double OdeIntegrator::eventRootValue(const ast::Expression& trigger, double time,
                                      const double* state) const {
    const auto clock = periodicClockTriggers_.find(&trigger);
    if (clock != periodicClockTriggers_.end()) {
        return time - periodicEventClocks_[clock->second].next;
    }
    const auto conjuncts = triggerConjuncts(trigger);
    if (conjuncts.size() == 1) {
        const auto& arguments = conjuncts.front()->args();
        if (conjuncts.front()->name() == "==") {
            return eventValue(arguments[0], time, state) ==
                           eventValue(arguments[1], time, state)
                       ? 1.0
                       : -1.0;
        }
        const double difference =
            eventValue(arguments[0], time, state) -
            eventValue(arguments[1], time, state);
        return conjuncts.front()->name()[0] == '<' ? -difference : difference;
    }
    // A conjunction holds only where every conjunct holds, so its root
    // function is the smallest of the conjunct root functions.
    double smallest = std::numeric_limits<double>::infinity();
    for (const auto* conjunct : conjuncts) {
        smallest = std::min(smallest, eventRootValue(*conjunct, time, state));
    }
    return smallest;
}

double OdeIntegrator::eventRootScale(const ast::Expression& conjunct,
                                     double time,
                                     const double* state) const {
    const auto clock = periodicClockTriggers_.find(&conjunct);
    if (clock != periodicClockTriggers_.end()) {
        return std::abs(time) + std::abs(periodicEventClocks_[clock->second].next);
    }
    const auto& arguments = conjunct.args();
    if (arguments.size() == 2 && conjunct.name() != "==") {
        return std::abs(eventValue(arguments[0], time, state)) +
               std::abs(eventValue(arguments[1], time, state));
    }
    return 1.0;
}

OdeIntegrator::TriggerSurface OdeIntegrator::triggerSurface(
    const ast::Expression& trigger, double time, const double* state,
    const std::vector<double>& derivatives) const {
    TriggerSurface surface;
    const auto conjuncts = triggerConjuncts(trigger);
    double smallest = std::numeric_limits<double>::infinity();
    std::vector<double> values;
    values.reserve(conjuncts.size());
    for (const auto* conjunct : conjuncts) {
        const double value = eventRootValue(*conjunct, time, state);
        values.push_back(value);
        if (value < smallest) {
            smallest = value;
        }
    }
    surface.difference = smallest;
    bool hasActive = false;
    double minDerivative = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
        if (values[i] == smallest) {
            const double d =
                eventRootDerivative(*conjuncts[i], time, state, derivatives);
            if (!hasActive || d < minDerivative) {
                minDerivative = d;
                hasActive = true;
            }
        }
    }
    if (hasActive) {
        surface.derivative = minDerivative;
    }
    return surface;
}

void OdeIntegrator::queueTriggeredGroup(std::size_t groupIndex, double time,
                                        const std::vector<double>& state) {
    for (const auto index : nativeEventGroups_[groupIndex].events) {
        const auto& event = nativeEvents_[index];
        PendingEvent pending;
        pending.event = index;
        pending.executionTime = time + eventDelay(event, time, state.data());
        if (event.useValuesFromTriggerTime) {
            pending.values = eventValues(event, time, state.data());
        }
        triggerRoseAt_[index] = time;
        pendingEvents_.push_back(std::move(pending));
    }
}

void OdeIntegrator::evaluatePreInterventionHeldBefore(
    double time, std::vector<bool>& heldBefore) const {
    heldBefore.clear();
    heldBefore.reserve(nativeEvents_.size());
    std::vector<double> preGroups;
    if (interventionPreParameters_ != nullptr &&
        interventionPreState_ != nullptr &&
        interventionPreState_->size() == nSpecies_) {
        updateGroups(interventionPreState_->data(), preGroups);
    }
    for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
        const auto& event = nativeEvents_[index];
        const bool handledByClock =
            periodicClockTriggers_.count(&event.trigger) > 0;
        const bool alreadyRose = triggerRoseAt_[index] >= time;
        bool held = false;
        if (handledByClock || alreadyRose) {
            held = true;
        } else if (interventionPreParameters_ != nullptr) {
            held = evaluateExpressionWithHistoryPrepared(
                       event.trigger, time, interventionPreState_->data(),
                       *interventionPreParameters_, preGroups, false,
                       /*preferLiveEventParameters=*/false) != 0.0;
        } else {
            held = triggerHolds(event.trigger, time, interventionPreState_->data());
        }
        heldBefore.push_back(held);
    }
}

void OdeIntegrator::retestTriggers(double time, std::vector<double>& state,
                                   const std::vector<bool>& heldBefore) {
    // SBML L3V2 Core Sec. 4.12.7 ("Detailed semantics of events"): every
    // trigger is re-tested after an execution, so an event whose trigger the
    // assignment made true joins the same execution point.
    for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
        if (heldBefore[index]) continue;
        if (!triggerHolds(nativeEvents_[index].trigger, time, state.data())) continue;
        const auto& event = nativeEvents_[index];
        PendingEvent pending;
        pending.event = index;
        pending.executionTime = time + eventDelay(event, time, state.data());
        if (event.useValuesFromTriggerTime) {
            pending.values = eventValues(event, time, state.data());
        }
        triggerRoseAt_[index] = time;
        pendingEvents_.push_back(std::move(pending));
    }
}

double OdeIntegrator::eventDelay(const NativeEvent& event, double time,
                                 const double* state) const {
    const double delay = event.delay ? eventValue(*event.delay, time, state) : 0.0;
    if (!std::isfinite(delay) || delay < 0.0) {
        throw std::runtime_error(
            "bng3_events delay must be a finite nonnegative value at trigger time");
    }
    return delay;
}

bool OdeIntegrator::applyDueEvents(
    double time, std::vector<double>& state,
    const std::vector<double>* continuousRates,
    const std::vector<bool>* continuousSpecies,
    double algebraicTolerance) {
    bool applied = false;
    // Preserve represented calendar deadlines and use priority only within a
    // single execution instant. Root localization applies its own tolerance
    // before scheduling; collapsing distinct deadlines here can fire a delayed
    // event early or invert priority ordering.
    constexpr double timeTolerance = 0.0;
    const double resolvedAlgebraicTol =
        algebraicTolerance > 0.0 ? algebraicTolerance : 1e-12;
    constexpr std::size_t kMaxSameInstantEventCascades = 10000;
    std::size_t sameInstantCascades = 0;
    double lastExecutionInstant = -std::numeric_limits<double>::infinity();
    while (true) {
        // The queued events are executed in the order the specification
        // defines: the events with the earliest execution instant first, and
        // the events executed at the same instant in the order of their
        // priority, the highest priority first (SBML L3V2 Core Sec. 4.12.3).
        double earliest = std::numeric_limits<double>::infinity();
        for (const auto& pending : pendingEvents_) {
            if (pending.executionTime <= time + timeTolerance) {
                earliest = std::min(earliest, pending.executionTime);
            }
        }
        if (!std::isfinite(earliest)) break;
        if (std::isfinite(lastExecutionInstant) &&
            std::abs(earliest - lastExecutionInstant) <= timeTolerance) {
            ++sameInstantCascades;
        } else {
            lastExecutionInstant = earliest;
            sameInstantCascades = 1;
        }
        if (sameInstantCascades > kMaxSameInstantEventCascades) {
            throw std::runtime_error(
                "bng3_events: cyclic or unbounded zero-delay event cascade detected at t=" +
                std::to_string(earliest) + " (exceeded " +
                std::to_string(kMaxSameInstantEventCascades) + " simultaneous executions)");
        }
        constexpr std::size_t kMaxTotalEventExecutions = 100000;
        ++totalEventExecutions_;
        if (totalEventExecutions_ > kMaxTotalEventExecutions) {
            throw std::runtime_error(
                "bng3_events: excessive event executions detected at t=" +
                std::to_string(earliest) + " (exceeded " +
                std::to_string(kMaxTotalEventExecutions) +
                " total executions in one simulation; check for tiny-delay ping-pong cascade)");
        }
        auto selected = pendingEvents_.end();
        double selectedPriority = -std::numeric_limits<double>::infinity();
        std::vector<std::vector<PendingEvent>::iterator> equalPriority;
        for (auto candidate = pendingEvents_.begin();
             candidate != pendingEvents_.end(); ++candidate) {
            if (candidate->executionTime > earliest + timeTolerance) continue;
            const auto& event = nativeEvents_[candidate->event];
            const double priority = event.dynamicPriority
                ? eventValue(*event.dynamicPriority, candidate->executionTime,
                             state.data())
                : event.priority;
            if (!std::isfinite(priority)) {
                throw std::runtime_error("bng3_events expression is nonfinite");
            }
            if (selected == pendingEvents_.end() || priority > selectedPriority) {
                selected = candidate;
                selectedPriority = priority;
                equalPriority.clear();
                equalPriority.push_back(candidate);
            } else if (priority == selectedPriority) {
                equalPriority.push_back(candidate);
            }
        }
        if (equalPriority.size() > 1) {
            if (activeSimulationSession_ == nullptr ||
                !activeSimulationSession_->rngInitialized) {
                throw std::runtime_error(
                    "random native event ordering requires a seeded simulation session");
            }
            std::uniform_int_distribution<std::size_t> choose(
                0, equalPriority.size() - 1);
            selected = equalPriority[choose(activeSimulationSession_->rng)];
        }
        const PendingEvent pending = *selected;
        pendingEvents_.erase(selected);
        const auto& event = nativeEvents_[pending.event];
        // The event executes at its own instant, which is the instant its
        // delay put it at.
        const double instant = pending.executionTime;
        if (!event.persistent) {
            const bool holdsNow = triggerHolds(event.trigger, instant, state.data());
            const bool justRoseHere =
                std::abs(triggerRoseAt_[pending.event] - instant) <= timeTolerance;
            const bool holdsRight =
                justRoseHere &&
                (triggerHoldsAtRightLimit(event.trigger, instant, state.data(),
                                          continuousRates, continuousSpecies) ||
                 (continuousRates != nullptr &&
                  triggerHoldsAtRightLimitWithDerivatives(
                      event.trigger, instant, state.data(), *continuousRates)));
            if (!holdsNow && !holdsRight) {
                // SBML L3V2 Core Sec. 4.12.2: a trigger that is not persistent is
                // re-evaluated before the execution, and the event is not executed
                // at all when the trigger has become false again.
                continue;
            }
        }
        // The values are computed at the trigger time or at the execution
        // time, as the event's useValuesFromTriggerTime says.
        const std::vector<double> values =
            event.useValuesFromTriggerTime
                ? pending.values
                : eventValues(event, instant, state.data());
        // The trigger values before the assignment tell a rising edge from a
        // trigger that was already true.  The trigger of an event that rose
        // at this very instant holds conceptually, even where the numerical
        // comparison is an equality: the event has just been triggered, so
        // its own assignment cannot make it rise again.
        std::vector<bool> exactHeldBefore;
        std::vector<double> rootBefore;
        std::vector<bool> heldBefore;
        exactHeldBefore.reserve(nativeEvents_.size());
        rootBefore.reserve(nativeEvents_.size());
        heldBefore.reserve(nativeEvents_.size());
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            const bool justRose =
                std::abs(triggerRoseAt_[index] - instant) <= timeTolerance;
            const bool exactNow =
                triggerHolds(nativeEvents_[index].trigger, instant, state.data());
            exactHeldBefore.push_back(exactNow);
            rootBefore.push_back(
                eventRootValue(nativeEvents_[index].trigger, instant, state.data()));
            heldBefore.push_back(justRose || exactNow);
        }
        assignEventValues(event, state, values);
        advancePeriodicEventClocks(pending.event, instant);
        if (!algebraicResiduals_.empty()) {
            // Re-enforce algebraic constraints immediately after every event
            // assignment so subsequent same-instant cascades and triggers see
            // the consistent post-assignment algebraic state (SBML L3V2 §4.12.7).
            correctAlgebraicState(state, instant, resolvedAlgebraicTol);
        }
        // If an event assignment genuinely drove a previously-risen trigger
        // false, clear its same-instant rise marker so a subsequent event at
        // the same timestamp can re-trigger it on a true false->true edge.
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            if (std::abs(triggerRoseAt_[index] - instant) > timeTolerance) continue;
            if (!triggerHolds(nativeEvents_[index].trigger, instant, state.data())) {
                const double rootAfter =
                    eventRootValue(nativeEvents_[index].trigger, instant, state.data());
                double activeScale = 0.0;
                for (const auto* conjunct : triggerConjuncts(nativeEvents_[index].trigger)) {
                    activeScale = std::max(
                        activeScale, eventRootScale(*conjunct, instant, state.data()));
                }
                const double moveTol =
                    1e-12 * std::max(activeScale, std::abs(rootBefore[index]));
                const bool droppedFromTrue = exactHeldBefore[index];
                const bool movedDown = rootAfter < rootBefore[index] - moveTol;
                if (droppedFromTrue || movedDown) {
                    triggerRoseAt_[index] = -std::numeric_limits<double>::infinity();
                }
            }
        }
        pruneNonPersistentEvents(instant, state, false, continuousRates,
                                 continuousSpecies);
        applied = true;
        retestTriggers(instant, state, heldBefore);
    }
    return applied;
}

void OdeIntegrator::cvodeEventRoots(double time, const double* scaledState,
                                    double* roots) const {
    std::vector<double> state(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) state[i] = scaledState[i] * cvodeStateScale_[i];
    if (!algebraicSpeciesIndices_.empty()) {
        const_cast<OdeIntegrator*>(this)->correctAlgebraicState(state, time, 1e-12);
    }
    for (std::size_t root = 0; root < nativeEventRoots_.size(); ++root) {
        // Analytic clocks stop the solver at their known next instant; they
        // do not need root localization (or its interpolation error).
        roots[root] = periodicClockTriggers_.count(nativeEventRoots_[root].second)
            ? 1.0 : eventRootValue(*nativeEventRoots_[root].second, time, state.data());
    }
    const std::size_t offset = nativeEventRoots_.size();
    for (std::size_t k = 0; k < stateTfunKnotRoots_.size(); ++k) {
        const auto& knotRoot = stateTfunKnotRoots_[k];
        roots[offset + k] =
            evaluateExpressionWithHistory(knotRoot.counter, time, state.data()) -
            knotRoot.knot;
    }
    const std::size_t clockOffset = offset + stateTfunKnotRoots_.size();
    for (std::size_t k = 0; k < unresolvedClockComparisonRoots_.size(); ++k) {
        if (k < clockSurfaceMuted_.size() && clockSurfaceMuted_[k]) {
            roots[clockOffset + k] = 1.0;
            continue;
        }
        double value = 0.0;
        try {
            value = evaluateExpressionWithHistory(
                *unresolvedClockComparisonRoots_[k], time, state.data());
        } catch (...) {
            value = 0.0;
        }
        roots[clockOffset + k] = std::isfinite(value) ? value : 0.0;
    }
    const std::size_t hillOffset = clockOffset + unresolvedClockComparisonRoots_.size();
    for (std::size_t k = 0; k < hillSubstrateSpeciesRoots_.size(); ++k) {
        const std::size_t sp = hillSubstrateSpeciesRoots_[k];
        if (hillExhaustionModeActive_ && sp < hillSubstrateExhausted_.size() &&
            hillSubstrateExhausted_[sp]) {
            // While latched exhausted at S == 0, monitor rising re-synthesis
            // past a tiny positive threshold so Hill resumes immediately
            // without waiting for the next output step.
            roots[hillOffset + k] = scaledState[sp] - 1e-12;
        } else {
            roots[hillOffset + k] = scaledState[sp];
        }
    }
}

double OdeIntegrator::cvodeEventRoot(double time, const double* scaledState) const {
    if (nativeEventGroups_.empty()) return 0.0;
    std::vector<double> state(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) state[i] = scaledState[i] * cvodeStateScale_[i];
    return eventRootValue(nativeEventGroups_.front().trigger, time, state.data());
}

OdeResult OdeIntegrator::integrate(const OdeOptions& options) {
    if (options.isolatedTrajectory) {
        if (options.method != "ssa") {
            throw std::runtime_error(
                "isolatedTrajectory is reserved for independent SSA samples");
        }
        if (options.continueSimulation) {
            throw std::runtime_error(
                "continue_simulation is not supported for isolated trajectories");
        }
        if (hasPositiveExpressionDelay_) {
            throw std::runtime_error(
                "delay(expr, tau) is not supported by batch SSA");
        }
        SimulationSession trajectory;
        trajectory.initialized = true;
        trajectory.startTime = options.tStart;
        trajectory.currentTime = options.tStart;
        trajectory.reactionDelays.reserve(compiledRxns_.size());
        for (const auto& reaction : compiledRxns_) {
            trajectory.reactionDelays.push_back(reaction.delay);
        }
        trajectory.state.resize(nSpecies_);
        trajectory.initialState.resize(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            trajectory.state[i] = network_.species.get(i).getAmount();
            trajectory.initialState[i] = trajectory.state[i];
        }
        const std::mt19937_64::result_type seedValue =
            options.seed > 0
                ? static_cast<std::mt19937_64::result_type>(options.seed)
                : static_cast<std::mt19937_64::result_type>(
                      std::random_device{}());
        trajectory.rng.seed(seedValue);
        trajectory.rngInitialized = true;
        activeSimulationSession_ = &trajectory;
        try {
            auto result = integrateCore(options);
            activeSimulationSession_ = nullptr;
            return result;
        } catch (...) {
            activeSimulationSession_ = nullptr;
            throw;
        }
    }
    if (options.batchSize > 0) {
        if (options.continueSimulation) {
            throw std::runtime_error(
                "continue_simulation is not supported for batch SSA");
        }
        if (hasPositiveExpressionDelay_) {
            throw std::runtime_error(
                "delay(expr, tau) is not supported by batch SSA");
        }
        return integrateCore(options);
    }

    SimulationSession working = network_.snapshotSimulationSession();
    if (options.method == "ssa" && hasDynamicExpressionDelay_) {
        throw std::runtime_error(
            "state- or time-dependent delay(expr, tau) duration has no direct SSA semantics");
    }
    bool hasNetworkIntervention = false;
    bool hasParameterIntervention = false;
    std::vector<double> stateBeforeIntervention;
    std::vector<double> stateAfterIntervention;
    std::unordered_map<std::string, double> parametersBeforeIntervention;
    static constexpr const char* kParamBaselinePrefix = "\x1f__bng3_param_baseline__";
    if (options.continueSimulation) {
        if (!working.initialized ||
            std::abs(working.currentTime - options.tStart) > 1e-10) {
            throw std::runtime_error(
                "continue_simulation requires a prior successful run ending at t_start");
        }
        if (working.reactionDelays.size() != compiledRxns_.size()) {
            throw std::runtime_error(
                "continue_simulation cannot change the compiled reaction set");
        }
        for (std::size_t i = 0; i < compiledRxns_.size(); ++i) {
            if (working.reactionDelays[i] != compiledRxns_[i].delay) {
                throw std::runtime_error(
                    "continue_simulation requires reaction delays to remain constant");
            }
        }
        // If the caller mutated a model parameter via set_parameter() /
        // setParameter() / resetParameters() between segments, drop the stale
        // event override so the new model value takes effect instead of being
        // shadowed by prior eventParameterValues. Use explicit parameter edit
        // versions and exact value comparison rather than an absolute 1e-12
        // gate so small finite edits and edits restoring the original value
        // are never silently discarded.
        for (const auto& assignedName : eventAssignedParameterNames_) {
            const auto evIt = working.eventParameterValues.find(assignedName);
            const std::string baselineKey = std::string(kParamBaselinePrefix) + assignedName;
            const auto baseIt = working.eventParameterValues.find(baselineKey);
            if (evIt == working.eventParameterValues.end()) {
                if (baseIt != working.eventParameterValues.end()) {
                    working.eventParameterValues.erase(baseIt);
                }
                continue;
            }
            if (model_.getParameters().contains(assignedName)) {
                bool changed = false;
                const auto verIt = working.parameterVersions.find(assignedName);
                const std::uint64_t currentVersion =
                    model_.getParameters().version(assignedName);
                if (verIt != working.parameterVersions.end() &&
                    currentVersion != verIt->second) {
                    changed = true;
                }
                if (!changed && baseIt != working.eventParameterValues.end()) {
                    try {
                        const double currentModelVal =
                            model_.getParameters().evaluate(assignedName, options.tStart);
                        changed =
                            std::isnan(currentModelVal) != std::isnan(baseIt->second) ||
                            currentModelVal != baseIt->second;
                    } catch (...) {}
                }
                if (changed) {
                    working.eventParameterValues.erase(evIt);
                    if (baseIt != working.eventParameterValues.end()) {
                        working.eventParameterValues.erase(baseIt);
                    }
                    hasParameterIntervention = true;
                }
            }
        }
        if (!working.history.empty()) {
            const auto& previousParameters = working.history.back().parameters;
            for (const auto& parameter : model_.getParameters().all()) {
                const auto verIt = working.parameterVersions.find(parameter.getName());
                if (verIt != working.parameterVersions.end() &&
                    model_.getParameters().version(parameter.getName()) != verIt->second) {
                    hasParameterIntervention = true;
                    break;
                }
                try {
                    const double current = evaluateParameterWithEventState(
                        parameter.getName(), options.tStart,
                        working.eventParameterValues);
                    const auto previous = previousParameters.find(parameter.getName());
                    if (previous != previousParameters.end() &&
                        (std::isnan(previous->second) != std::isnan(current) ||
                         previous->second != current)) {
                        hasParameterIntervention = true;
                        break;
                    }
                } catch (...) {}
            }
            if (!hasParameterIntervention) {
                for (const auto& comp : model_.getCompartments()) {
                    const auto previous = previousParameters.find(
                        std::string(kCompartmentVolumePrefix) + comp.getName());
                    if (previous != previousParameters.end()) {
                        double currentVol = comp.getVolume();
                        try {
                            currentVol = evaluateCompartmentVolume(
                                comp, options.tStart, working.state.data(),
                                working.eventParameterValues);
                        } catch (...) {}
                        if (std::isnan(previous->second) != std::isnan(currentVol) ||
                            previous->second != currentVol) {
                            hasParameterIntervention = true;
                            break;
                        }
                    }
                }
            }
        }
        std::vector<double> networkState(nSpecies_);
        std::vector<bool> speciesExplicitlyChanged(nSpecies_, false);
        bool anySpeciesExplicitlyChanged = false;
        bool networkDiffers = false;
        bool networkIsOriginal = working.initialState.size() == nSpecies_;
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            networkState[i] = network_.species.get(i).getAmount();
            const bool versionChanged =
                working.networkAmountVersions.size() == nSpecies_ &&
                network_.species.get(i).getAmountVersion() !=
                    working.networkAmountVersions[i];
            speciesExplicitlyChanged[i] = versionChanged;
            anySpeciesExplicitlyChanged = anySpeciesExplicitlyChanged || versionChanged;
            networkDiffers = networkDiffers ||
                (std::isnan(networkState[i]) != std::isnan(working.state[i]) ||
                 networkState[i] != working.state[i]);
            networkIsOriginal = networkIsOriginal &&
                !(std::isnan(networkState[i]) != std::isnan(working.initialState[i]) ||
                  networkState[i] != working.initialState[i]);
        }
        if (anySpeciesExplicitlyChanged) {
            std::vector<double> mergedState = working.state;
            bool stateChanged = false;
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                if (!speciesExplicitlyChanged[i]) continue;
                if (std::isnan(networkState[i]) != std::isnan(mergedState[i]) ||
                    networkState[i] != mergedState[i]) {
                    stateChanged = true;
                }
                mergedState[i] = networkState[i];
            }
            if (stateChanged) {
                hasNetworkIntervention = true;
                stateBeforeIntervention = working.state;
                stateAfterIntervention = mergedState;
                working.state = std::move(mergedState);
            }
        } else if (networkDiffers && !networkIsOriginal) {
            hasNetworkIntervention = true;
            stateBeforeIntervention = working.state;
            stateAfterIntervention = networkState;
            working.state = std::move(networkState);
        }
        if (!hasNetworkIntervention && hasParameterIntervention) {
            stateBeforeIntervention = working.state;
        }
        if ((hasNetworkIntervention || hasParameterIntervention) &&
            !working.history.empty()) {
            parametersBeforeIntervention = working.history.back().parameters;
        }
    } else {
        std::vector<double> freshState;
        if (options.freshFromInitialState && working.initialized &&
            working.initialState.size() == nSpecies_) {
            freshState = working.initialState;
        } else {
            freshState.resize(nSpecies_);
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                freshState[i] = network_.species.get(i).getAmount();
            }
        }
        working.reset();
        working.initialized = true;
        working.startTime = options.tStart;
        working.currentTime = options.tStart;
        working.reactionDelays.reserve(compiledRxns_.size());
        for (const auto& reaction : compiledRxns_) {
            working.reactionDelays.push_back(reaction.delay);
        }
        working.state.resize(nSpecies_);
        working.initialState.resize(nSpecies_);
        working.networkAmountVersions.resize(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            working.state[i] = freshState[i];
            working.initialState[i] = working.state[i];
            working.networkAmountVersions[i] =
                network_.species.get(i).getAmountVersion();
        }
        working.parameterVersions.clear();
        for (const auto& parameter : model_.getParameters().all()) {
            working.parameterVersions[parameter.getName()] =
                model_.getParameters().version(parameter.getName());
        }
    }
    activeSimulationSession_ = &working;
    interventionPreState_ =
        (hasNetworkIntervention || hasParameterIntervention)
            ? &stateBeforeIntervention
            : nullptr;
    interventionPreParameters_ =
        (hasNetworkIntervention || hasParameterIntervention) &&
                !parametersBeforeIntervention.empty()
            ? &parametersBeforeIntervention
            : nullptr;
    try {
        if (!working.rngInitialized) {
            const std::mt19937_64::result_type seedValue =
                options.seed > 0
                    ? static_cast<std::mt19937_64::result_type>(options.seed)
                    : static_cast<std::mt19937_64::result_type>(
                          std::random_device{}());
            working.rng.seed(seedValue);
            working.rngInitialized = true;
        }
        if (hasNetworkIntervention) {
            recordHistoryJump(options.tStart, stateBeforeIntervention);
            recordHistoryJump(options.tStart, stateAfterIntervention);
        }
        if (hasParameterIntervention) {
            recordHistoryJump(options.tStart, working.state);
        }
        if (options.method != "cvode" && options.method != "ssa") {
            if (hasPositiveExpressionDelay_) {
                throw std::runtime_error(
                    "delay(expr, tau) requires the CVODE ODE method");
            }
            for (const auto& reaction : compiledRxns_) {
                if (reaction.delay > 0.0) {
                    throw std::runtime_error(
                        "Delayed reactions require the CVODE ODE method");
                }
            }
        }
        auto result = integrateCore(options);
        if (!result.concentrations.empty()) {
            working.state = result.concentrations.back();
            working.currentTime = result.timePoints.back();
        }
        working.pendingNativeEvents.clear();
        for (const auto& pending : pendingEvents_) {
            working.pendingNativeEvents.push_back({
                pending.event, pending.executionTime, pending.values});
        }
        working.eventTriggerRoseAt = triggerRoseAt_;
        for (const auto& assignedName : eventAssignedParameterNames_) {
            const std::string baselineKey = std::string(kParamBaselinePrefix) + assignedName;
            if (working.eventParameterValues.count(assignedName) > 0 &&
                model_.getParameters().contains(assignedName)) {
                try {
                    working.eventParameterValues[baselineKey] =
                        model_.getParameters().evaluate(assignedName, working.currentTime);
                } catch (...) {}
            } else {
                working.eventParameterValues.erase(baselineKey);
            }
        }
        working.networkAmountVersions.resize(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            working.networkAmountVersions[i] =
                network_.species.get(i).getAmountVersion();
        }
        working.parameterVersions.clear();
        for (const auto& parameter : model_.getParameters().all()) {
            working.parameterVersions[parameter.getName()] =
                model_.getParameters().version(parameter.getName());
        }
        working.initialized = true;
        network_.replaceSimulationSession(std::move(working));
        interventionPreState_ = nullptr;
        interventionPreParameters_ = nullptr;
        activeSimulationSession_ = nullptr;
        return result;
    } catch (...) {
        interventionPreState_ = nullptr;
        interventionPreParameters_ = nullptr;
        activeSimulationSession_ = nullptr;
        throw;
    }
}

OdeResult OdeIntegrator::integrateCore(const OdeOptions& options) {
    periodicEventClocks_.clear();
    periodicClockTriggers_.clear();
    totalEventExecutions_ = 0;
    if (!std::isfinite(options.maxStep) || options.maxStep < 0.0) {
        throw std::runtime_error("max_step must be finite and nonnegative");
    }
#ifdef BNG3_HOSTED_PROFILE
    if (options.saveProgress || options.printNet || !options.netfile.empty() ||
        options.binaryOutput) {
        throw std::runtime_error(
            "Unsupported in hosted profile: host filesystem I/O options "
            "(save_progress, print_net, netfile, binary_output) are disabled");
    }
    if (options.batchSize > 0) {
        throw std::runtime_error(
            "Unsupported in hosted profile: batched SSA is not enabled");
    }
    if (!algebraicResiduals_.empty()) {
        throw std::runtime_error(
            "Unsupported in hosted profile: IDA DAE algebraic rules are not enabled");
    }
#endif
    if (!algebraicResiduals_.empty() && options.method != "cvode" &&
        options.method != "euler" && options.method != "rk4") {
        throw std::runtime_error(
            "DAE algebraic rules require an ODE method (cvode, rk4, or euler)");
    }
    if (!nativeEvents_.empty() && options.method != "cvode" &&
        options.method != "ssa") {
        throw std::runtime_error(
            "bng3_events require CVODE or SSA event detection");
    }
    if (options.method != "ssa" &&
        (options.maxSimSteps > 0 || options.maxSimStepsSpecified ||
         options.outputStepInterval > 0)) {
        throw std::runtime_error(
            "max_sim_steps and output_step_interval are supported only for SSA");
    }
    if (options.method == "ssa" && options.batchSize > 0 &&
        !options.stopIf.empty()) {
        throw std::runtime_error("batch SSA does not support stop_if");
    }
    if (options.method == "ssa" && options.batchSize > 0 &&
        options.outputStepInterval > 0) {
        throw std::runtime_error("batch SSA does not support output_step_interval");
    }
    if (nSpecies_ == 0 &&
        (options.method == "euler" || options.method == "rk4" ||
         options.method == "cvode" || options.method == "ssa")) {
        // SBML permits models with parameters and no dynamic state. CVODE
        // cannot allocate a zero-length state vector, but these models still
        // have a well-defined output grid, may execute parameter-mutating
        // native events, and may expose time/parameter-only functions.
        auto times = outputTimes(options);
        const auto stopIfExpr = parseStopIf(options);
        std::vector<double> emptyState;
        pendingEvents_.clear();
        if (options.continueSimulation && activeSimulationSession_) {
            for (const auto& pending : activeSimulationSession_->pendingNativeEvents) {
                pendingEvents_.push_back(
                    {pending.event, pending.executionTime, pending.values});
            }
            triggerRoseAt_ = activeSimulationSession_->eventTriggerRoseAt;
        }
        if (!options.continueSimulation ||
            triggerRoseAt_.size() != nativeEvents_.size()) {
            triggerRoseAt_.assign(
                nativeEvents_.size(), -std::numeric_limits<double>::infinity());
        }
        const auto queueZeroSpeciesEvent = [&](std::size_t idx, double atTime) {
            const auto& event = nativeEvents_[idx];
            PendingEvent pending;
            pending.event = idx;
            pending.executionTime = atTime + eventDelay(event, atTime, emptyState.data());
            if (event.useValuesFromTriggerTime) {
                pending.values = eventValues(event, atTime, emptyState.data());
            }
            triggerRoseAt_[idx] = atTime;
            pendingEvents_.push_back(std::move(pending));
        };
        if (!nativeEvents_.empty() && !options.continueSimulation) {
            for (std::size_t idx = 0; idx < nativeEvents_.size(); ++idx) {
                const auto& event = nativeEvents_[idx];
                if (!event.initialValue &&
                    triggerHolds(event.trigger, options.tStart, emptyState.data())) {
                    queueZeroSpeciesEvent(idx, options.tStart);
                }
            }
            applyDueEvents(options.tStart, emptyState);
        }
        recordHistoryPoint(options.tStart, emptyState);
        if (stopIfExpr.has_value() &&
            stopConditionMet(*stopIfExpr, options.tStart, emptyState) &&
            times.front() != options.tStart) {
            times.insert(times.begin(), options.tStart);
        }
        OdeResult result;
        result.lastValidTime = options.tStart;
        result.timePoints.reserve(times.size());
        result.concentrations.reserve(times.size());
        result.observables.reserve(times.size());
        result.functions.reserve(times.size());
        std::size_t startStep = 0;
        if (!times.empty() && times.front() == options.tStart) {
            result.timePoints.push_back(options.tStart);
            result.concentrations.emplace_back();
            result.observables.emplace_back();
            result.functions.emplace_back();
            updateGroups(emptyState.data(), result.observables.back());
            updateFunctions(result.observables.back(), options.tStart,
                            result.functions.back(), &emptyState);
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, options.tStart, emptyState)) {
                result.stoppedByCondition = true;
                result.truncationReason = "stop_if";
                result.lastValidTime = options.tStart;
                return result;
            }
            startStep = 1;
        }
        if (options.method == "ssa" && options.maxSimStepsSpecified && options.maxSimSteps == 0) {
            result.truncated = true;
            result.truncationReason = options.maxEventsSpecified ? "maxEvents" : "maxSimSteps";
            result.lastValidTime = options.tStart;
            return result;
        }
        std::vector<bool> triggerHeld(nativeEvents_.size(), false);
        if (!nativeEvents_.empty()) {
            if (!options.continueSimulation && options.tStart < options.tEnd) {
                for (std::size_t idx = 0; idx < nativeEvents_.size(); ++idx) {
                    if (triggerRoseAt_[idx] >= options.tStart) continue;
                    const auto& event = nativeEvents_[idx];
                    if (isStrictTrigger(event.trigger) &&
                        !triggerHolds(event.trigger, options.tStart, emptyState.data()) &&
                        triggerHoldsAtRightLimit(event.trigger, options.tStart,
                                                 emptyState.data())) {
                        queueZeroSpeciesEvent(idx, options.tStart);
                    }
                }
                pruneNonPersistentEvents(options.tStart, emptyState, true);
                if (applyDueEvents(options.tStart, emptyState)) {
                    recordHistoryJump(options.tStart, emptyState);
                    pruneNonPersistentEvents(options.tStart, emptyState, true);
                }
            }
            for (std::size_t idx = 0; idx < nativeEvents_.size(); ++idx) {
                const auto& event = nativeEvents_[idx];
                triggerHeld[idx] = (options.tStart < options.tEnd)
                    ? triggerHoldsAtRightLimit(event.trigger, options.tStart, emptyState.data())
                    : triggerHolds(event.trigger, options.tStart, emptyState.data());
            }
        }
        double currentTime = options.tStart;
        const double timeTol =
            64.0 * std::numeric_limits<double>::epsilon() *
            std::max(1.0, std::max(std::abs(options.tStart), std::abs(options.tEnd)));
        for (std::size_t step = startStep; step < times.size(); ++step) {
            const double targetTime = times[step];
            if (!nativeEvents_.empty()) {
                while (true) {
                    double nextPending = std::numeric_limits<double>::infinity();
                    for (const auto& pending : pendingEvents_) {
                        if (pending.executionTime <= targetTime) {
                            nextPending = std::min(nextPending, pending.executionTime);
                        }
                    }
                    const double nextTrig = nextSsaTimeTriggerTime(
                        currentTime, targetTime, emptyState, triggerHeld);
                    const double nextInstant = std::min(nextPending, nextTrig);
                    if (!std::isfinite(nextInstant) || nextInstant > targetTime + timeTol) {
                        currentTime = targetTime;
                        break;
                    }
                    currentTime = std::min(nextInstant, targetTime);
                    std::vector<bool> heldBefore = triggerHeld;
                    for (std::size_t idx = 0; idx < nativeEvents_.size(); ++idx) {
                        const auto& event = nativeEvents_[idx];
                        const bool holdsAt =
                            triggerHolds(event.trigger, currentTime, emptyState.data());
                        const bool holdsRight = (currentTime < options.tEnd)
                            ? triggerHoldsAtRightLimit(event.trigger, currentTime,
                                                       emptyState.data())
                            : holdsAt;
                        if (!heldBefore[idx] && (holdsAt || holdsRight)) {
                            queueZeroSpeciesEvent(idx, currentTime);
                            heldBefore[idx] = true;
                        } else if (heldBefore[idx] && !holdsAt && !holdsRight) {
                            heldBefore[idx] = false;
                        }
                    }
                    pruneNonPersistentEvents(currentTime, emptyState, false);
                    recordHistoryPoint(currentTime, emptyState);
                    if (applyDueEvents(currentTime, emptyState)) {
                        recordHistoryJump(currentTime, emptyState);
                        if (currentTime < options.tEnd) {
                            pruneNonPersistentEvents(currentTime, emptyState, true);
                        }
                    }
                    for (std::size_t idx = 0; idx < nativeEvents_.size(); ++idx) {
                        const auto& event = nativeEvents_[idx];
                        triggerHeld[idx] = (currentTime < options.tEnd)
                            ? triggerHoldsAtRightLimit(event.trigger, currentTime,
                                                       emptyState.data())
                            : triggerHolds(event.trigger, currentTime, emptyState.data());
                    }
                    if (currentTime >= targetTime - timeTol) {
                        bool moreDue = false;
                        for (const auto& pending : pendingEvents_) {
                            if (pending.executionTime <= targetTime) {
                                moreDue = true;
                                break;
                            }
                        }
                        if (!moreDue) break;
                    }
                }
            } else {
                currentTime = targetTime;
            }
            result.timePoints.push_back(targetTime);
            result.concentrations.emplace_back();
            result.observables.emplace_back();
            result.functions.emplace_back();
            updateGroups(emptyState.data(), result.observables.back());
            updateFunctions(result.observables.back(), targetTime,
                            result.functions.back(), &emptyState);
            if (targetTime > options.tStart && options.steadyState &&
                steadyStateReached(options, targetTime, emptyState)) {
                result.stoppedByCondition = true;
                result.truncationReason = "steady_state";
                break;
            }
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, targetTime, emptyState)) {
                result.stoppedByCondition = true;
                result.truncationReason = "stop_if";
                break;
            }
        }
        result.lastValidTime = result.timePoints.empty() ? options.tStart : result.timePoints.back();
        return result;
    }
    if (options.method == "euler") {
        return integrateEuler(options);
    } else if (options.method == "rk4") {
        return integrateRK4(options);
    } else if (options.method == "cvode") {
        const auto runWithSessionRetry = [&](auto&& fn) -> OdeResult {
            std::optional<SimulationSession> savedSession;
            if (activeSimulationSession_ != nullptr) {
                savedSession = *activeSimulationSession_;
            }
            try {
                return fn(false);
            } catch (const std::runtime_error& error) {
                // When the user explicitly requested sparse=>1 (unpreconditioned
                // GMRES) and CVODE/IDA failed, retry once with dense at any
                // network size. When sparse=>0 (default), the first attempt
                // already uses dense (matching BNG2).
                if (!options.sparse) {
                    throw;
                }
                const std::string msg(error.what());
                if (msg.find("CVODE") == std::string::npos &&
                    msg.find("IDA DAE") == std::string::npos) {
                    throw;
                }
                if (activeSimulationSession_ != nullptr && savedSession.has_value()) {
                    *activeSimulationSession_ = *savedSession;
                }
                return fn(true);
            }
        };
        if (!algebraicResiduals_.empty()) {
            if (options.enforceNonnegative) {
                throw std::runtime_error(
                    "DAE integration does not combine with CVODE nonnegative constraints");
            }
            return runWithSessionRetry([&](bool forceDense) {
                return integrateIda(options, forceDense);
            });
        }
        const auto runCvodeWithDenseFallback = [&](const OdeOptions& runOpts) -> OdeResult {
            return runWithSessionRetry([&](bool forceDense) {
                return integrateCvode(runOpts, false, forceDense);
            });
        };
        if (options.enforceNonnegative) {
            return runCvodeWithDenseFallback(options);
        }
        const std::optional<SimulationSession> sessionBeforeCvode =
            activeSimulationSession_
                ? std::optional<SimulationSession>(*activeSimulationSession_)
                : std::nullopt;
        const auto restoreSessionBeforeCvode = [&]() {
            if (activeSimulationSession_ && sessionBeforeCvode) {
                *activeSimulationSession_ = *sessionBeforeCvode;
            }
        };
        const auto integrateWithExistingRetries = [&]() -> OdeResult {
            try {
                // SBML state variables are not inherently nonnegative.
                // Preserve that source semantics on the first attempt; use
                // constraints only as a solver-stability fallback when CVODE
                // cannot complete otherwise valid nonnegative populations.
                return runCvodeWithDenseFallback(options);
            } catch (const std::runtime_error& error) {
                if (std::string(error.what()).find("CVODE") == std::string::npos) {
                    throw;
                }
                restoreSessionBeforeCvode();
                OdeOptions retry = options;
                retry.enforceNonnegative = true;
                try {
                    return runCvodeWithDenseFallback(retry);
                } catch (const std::runtime_error& constrainedError) {
                    // A few imported SBML models have an extremely small
                    // characteristic timescale (often from a tiny declared
                    // compartment). With no user max_step, CVODE can spend
                    // its internal-step budget chasing that scale. Retry once
                    // with a bounded step only after the existing ordinary
                    // and constrained CVODE paths fail.
                    if (options.maxStep > 0.0 ||
                        std::string(constrainedError.what()).find("CVODE") ==
                            std::string::npos) {
                        throw;
                    }
                    restoreSessionBeforeCvode();
                    OdeOptions stepped = options;
                    const double span = std::abs(options.tEnd - options.tStart);
                    stepped.maxStep = std::max(span / 2000.0, 1e-6);
                    return runCvodeWithDenseFallback(stepped);
                }
            }
        };

        try {
            return integrateWithExistingRetries();
        } catch (const std::runtime_error& error) {
            restoreSessionBeforeCvode();
            const std::string message = error.what();
            if (message != "CVODE failed with flag " +
                               std::to_string(CV_CONV_FAILURE)) {
                throw;
            }
            try {
                // Only a terminal BDF convergence failure gets one complete
                // Adams restart. Start with the caller's original model state,
                // tolerances, output grid, and unconstrained semantics.
                return integrateCvode(options, true);
            } catch (const std::exception& fallbackError) {
                if (activeSimulationSession_ && sessionBeforeCvode) {
                    *activeSimulationSession_ = *sessionBeforeCvode;
                }
                throw std::runtime_error(
                    message + "; Adams fixed-point fallback failed: " +
                    fallbackError.what());
            }
        }
    } else if (options.method == "ssa") {
        if (options.batchSize > 0) {
            return integrateBatchSSA(options);
        }
        const auto hybridPlan = analyzeHybridSsa();
        if (hybridPlan.hasRateRuleChannels) {
            if (hybridPlan.exactHybridSupported) {
                return integrateSSA(options);
            }
            if (hybridPlan.allRateRuleChannels && !nativeEvents_.empty()) {
                // A model with no stochastic reaction channels can still have
                // nonlinear or time-varying continuous SBML rateRule states
                // that drive discrete events. Preserve those trajectories with
                // CVODE and let event assignments consume the seeded RNG.
                return integrateCvode(options);
            }
            throw std::runtime_error(
                "SSA does not support hybrid continuous rateRule dynamics: " +
                hybridPlan.unsupportedReason);
        }
        return integrateSSA(options);
    } else {
        throw std::runtime_error("Unknown ODE method: " + options.method);
    }
}

OdeResult OdeIntegrator::integrateEuler(const OdeOptions& opts) {
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);
    std::vector<double> y(nSpecies_);

    // Initialize from committed session state when continuing, else species amounts.
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        y[i] = activeSimulationSession_ &&
                activeSimulationSession_->state.size() == nSpecies_
            ? activeSimulationSession_->state[i]
            : network_.species.get(i).getAmount();
    }
    const bool hasAlgebraic = !algebraicSpeciesIndices_.empty();
    std::vector<bool> isAlgebraic(nSpecies_, false);
    for (const auto idx : algebraicSpeciesIndices_) isAlgebraic[idx] = true;
    const double algTol = std::min(1e-10, std::max(1e-13, opts.atol * 0.1));
    if (hasAlgebraic) {
        correctAlgebraicState(y, opts.tStart, algTol);
    }
    if (stopIfExpr.has_value() && stopConditionMet(*stopIfExpr, opts.tStart, y) &&
        times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }

    const std::vector<double> stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
    buildStateTfunKnotRoots();
    std::size_t nextStepKnotIdx = 0;
    const double knotTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(opts.tStart), std::abs(opts.tEnd));

    OdeResult result;
    result.timePoints.reserve(times.size());
    result.concentrations.reserve(times.size());

    std::vector<double> dydt(nSpecies_);
    double currentTime = opts.tStart;
    for (std::size_t step = 0; step < times.size(); ++step) {
        const double targetTime = times[step];
        bool prevEndedAtStepKnot = false;
        while (currentTime < targetTime) {
            bool startsAtStepKnot = prevEndedAtStepKnot;
            while (nextStepKnotIdx < stepKnots.size() &&
                   stepKnots[nextStepKnotIdx] <= currentTime + knotTol) {
                if (std::abs(stepKnots[nextStepKnotIdx] - currentTime) <= knotTol) {
                    startsAtStepKnot = true;
                }
                ++nextStepKnotIdx;
            }
            if (!startsAtStepKnot && nextStepKnotIdx > 0 &&
                std::abs(stepKnots[nextStepKnotIdx - 1] - currentTime) <= knotTol) {
                startsAtStepKnot = true;
            }
            double segEnd = targetTime;
            bool endsAtStepKnot = false;
            if (nextStepKnotIdx < stepKnots.size() &&
                stepKnots[nextStepKnotIdx] < segEnd - knotTol) {
                segEnd = stepKnots[nextStepKnotIdx];
                endsAtStepKnot = true;
            } else if (nextStepKnotIdx < stepKnots.size() &&
                       std::abs(stepKnots[nextStepKnotIdx] - segEnd) <= knotTol) {
                endsAtStepKnot = true;
            }
            if (!stateTfunSortedKnots_.empty() && segEnd > currentTime) {
                const double probeTime =
                    startsAtStepKnot ? std::nextafter(currentTime, segEnd) : currentTime;
                derivs(probeTime, y.data(), dydt.data());
                bool hitStateTfunKnot = false;
                segEnd = capTargetForStateTfunExplicit(
                    currentTime, segEnd, y, dydt, hitStateTfunKnot);
                endsAtStepKnot = endsAtStepKnot || hitStateTfunKnot;
            }
            const double segDt = segEnd - currentTime;
            if (segDt <= 0.0) {
                currentTime = segEnd;
                prevEndedAtStepKnot = endsAtStepKnot;
                break;
            }
            constexpr std::size_t kMaxExplicitSubSteps = 10000000;
            std::size_t subSteps = 1;
            if (opts.maxStep > 0.0 && segDt > opts.maxStep) {
                const double rawSubSteps = std::ceil(segDt / opts.maxStep);
                if (!std::isfinite(rawSubSteps) || rawSubSteps < 1.0 ||
                    rawSubSteps > static_cast<double>(kMaxExplicitSubSteps)) {
                    throw std::runtime_error(
                        "Euler integration requires too many substeps for max_step=" +
                        std::to_string(opts.maxStep) + " (limit " +
                        std::to_string(kMaxExplicitSubSteps) + " per segment)");
                }
                subSteps = static_cast<std::size_t>(rawSubSteps);
            }
            const double dt = segDt / static_cast<double>(subSteps);
            for (std::size_t k = 0; k < subSteps; ++k) {
                double tEval = currentTime + static_cast<double>(k) * dt;
                if (startsAtStepKnot && k == 0 && segEnd > tEval) {
                    // Use right-limit dynamics on (t_knot, segEnd) for strict clock steps.
                    tEval = std::nextafter(tEval, segEnd);
                }
                derivs(tEval, y.data(), dydt.data());
                for (std::size_t i = 0; i < nSpecies_; ++i) {
                    if (isAlgebraic[i]) continue;
                    y[i] += dt * dydt[i];
                    if (!std::isfinite(y[i])) {
                        throw std::runtime_error(
                            "Euler integration produced a non-finite state value");
                    }
                    if (opts.enforceNonnegative && y[i] < 0.0) y[i] = 0.0;
                }
                if (hasAlgebraic) {
                    const double tAfterStep =
                        (k + 1 == subSteps) ? segEnd : (currentTime + static_cast<double>(k + 1) * dt);
                    correctAlgebraicState(y, tAfterStep, algTol);
                }
            }
            currentTime = segEnd;
            prevEndedAtStepKnot = endsAtStepKnot;
        }
        currentTime = targetTime;

        result.timePoints.push_back(targetTime);
        result.concentrations.push_back(y);

        if (targetTime > opts.tStart && steadyStateReached(opts, targetTime, y)) {
            result.stoppedByCondition = true;
            result.truncationReason = "steady_state";
            break;
        }
        if (stopIfExpr.has_value() &&
            stopConditionMet(*stopIfExpr, targetTime, y)) {
            result.stoppedByCondition = true;
            result.truncationReason = "stop_if";
            break;
        }
    }

    // Compute observables for each time point
    result.observables.resize(result.timePoints.size());
    result.functions.resize(result.timePoints.size());
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        updateFunctions(result.observables[step], result.timePoints[step], result.functions[step],
                        &result.concentrations[step]);
    }
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();

    return result;
}

OdeResult OdeIntegrator::integrateRK4(const OdeOptions& opts) {
    // Use internal sub-stepping for stability
    // For stiff systems, we need many more steps than the output points
    const std::size_t internalStepsPerOutput = 1000;  // Subdivide each output interval
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);

    std::vector<double> y(nSpecies_);

    // Initialize from committed session state when continuing, else species amounts.
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        y[i] = activeSimulationSession_ &&
                activeSimulationSession_->state.size() == nSpecies_
            ? activeSimulationSession_->state[i]
            : network_.species.get(i).getAmount();
    }
    const bool hasAlgebraic = !algebraicSpeciesIndices_.empty();
    std::vector<bool> isAlgebraic(nSpecies_, false);
    for (const auto idx : algebraicSpeciesIndices_) isAlgebraic[idx] = true;
    const double algTol = std::min(1e-10, std::max(1e-13, opts.atol * 0.1));
    if (hasAlgebraic) {
        correctAlgebraicState(y, opts.tStart, algTol);
    }
    if (stopIfExpr.has_value() && stopConditionMet(*stopIfExpr, opts.tStart, y) &&
        times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }

    const std::vector<double> stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
    buildStateTfunKnotRoots();
    std::size_t nextStepKnotIdx = 0;
    const double knotTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(opts.tStart), std::abs(opts.tEnd));

    OdeResult result;
    result.timePoints.reserve(times.size());
    result.concentrations.reserve(times.size());

    std::vector<double> k1(nSpecies_), k2(nSpecies_), k3(nSpecies_), k4(nSpecies_);
    std::vector<double> yTemp(nSpecies_);

    double t = opts.tStart;
    for (std::size_t outputStep = 0; outputStep < times.size(); ++outputStep) {
        const double targetT = times[outputStep];
        const double outputDt = targetT - t;
        if (outputDt > 0.0) {
            bool prevEndedAtStepKnot = false;
            while (t < targetT) {
                bool startsAtStepKnot = prevEndedAtStepKnot;
                while (nextStepKnotIdx < stepKnots.size() &&
                       stepKnots[nextStepKnotIdx] <= t + knotTol) {
                    if (std::abs(stepKnots[nextStepKnotIdx] - t) <= knotTol) {
                        startsAtStepKnot = true;
                    }
                    ++nextStepKnotIdx;
                }
                if (!startsAtStepKnot && nextStepKnotIdx > 0 &&
                    std::abs(stepKnots[nextStepKnotIdx - 1] - t) <= knotTol) {
                    startsAtStepKnot = true;
                }
                double segEnd = targetT;
                bool endsAtStepKnot = false;
                if (nextStepKnotIdx < stepKnots.size() &&
                    stepKnots[nextStepKnotIdx] < segEnd - knotTol) {
                    segEnd = stepKnots[nextStepKnotIdx];
                    endsAtStepKnot = true;
                } else if (nextStepKnotIdx < stepKnots.size() &&
                           std::abs(stepKnots[nextStepKnotIdx] - segEnd) <= knotTol) {
                    endsAtStepKnot = true;
                }
                if (!stateTfunSortedKnots_.empty() && segEnd > t) {
                    const double probeTime =
                        startsAtStepKnot ? std::nextafter(t, segEnd) : t;
                    derivs(probeTime, y.data(), k1.data());
                    bool hitStateTfunKnot = false;
                    segEnd = capTargetForStateTfunExplicit(
                        t, segEnd, y, k1, hitStateTfunKnot);
                    endsAtStepKnot = endsAtStepKnot || hitStateTfunKnot;
                }
                const double segDt = segEnd - t;
                if (segDt <= 0.0) {
                    t = segEnd;
                    prevEndedAtStepKnot = endsAtStepKnot;
                    break;
                }
                constexpr std::size_t kMaxExplicitSubSteps = 10000000;
                std::size_t subSteps = std::max<std::size_t>(
                    1, static_cast<std::size_t>(std::ceil(
                           static_cast<double>(internalStepsPerOutput) *
                           (segDt / outputDt))));
                if (opts.maxStep > 0.0 &&
                    segDt / static_cast<double>(subSteps) > opts.maxStep) {
                    const double rawSubSteps = std::ceil(segDt / opts.maxStep);
                    if (!std::isfinite(rawSubSteps) || rawSubSteps < 1.0 ||
                        rawSubSteps > static_cast<double>(kMaxExplicitSubSteps)) {
                        throw std::runtime_error(
                            "RK4 integration requires too many substeps for max_step=" +
                            std::to_string(opts.maxStep) + " (limit " +
                            std::to_string(kMaxExplicitSubSteps) + " per segment)");
                    }
                    subSteps = static_cast<std::size_t>(rawSubSteps);
                }
                const double dt = segDt / static_cast<double>(subSteps);
                for (std::size_t internalStep = 0; internalStep < subSteps; ++internalStep) {
                    const double tStep = t + static_cast<double>(internalStep) * dt;
                    double tStartEval = tStep;
                    if (startsAtStepKnot && internalStep == 0 && segEnd > tStep) {
                        // Evaluate k1 on the right side of a step knot for strict clock steps.
                        tStartEval = std::nextafter(tStep, segEnd);
                    }
                    const double tHalf = tStep + 0.5 * dt;
                    double tNext = (internalStep + 1 == subSteps) ? segEnd : (tStep + dt);
                    if (endsAtStepKnot && internalStep + 1 == subSteps && tNext > tStep) {
                        // Evaluate k4 on the left side of a right-continuous step knot.
                        tNext = std::nextafter(tNext, tStep);
                    }

                    // k1 = f(t, y)
                    derivs(tStartEval, y.data(), k1.data());

                    // k2 = f(t + dt/2, y + dt*k1/2)
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        yTemp[i] = isAlgebraic[i] ? y[i] : (y[i] + 0.5 * dt * k1[i]);
                        if (opts.enforceNonnegative && !isAlgebraic[i] && yTemp[i] < 0.0) yTemp[i] = 0.0;
                    }
                    if (hasAlgebraic) {
                        correctAlgebraicState(yTemp, tHalf, algTol);
                    }
                    derivs(tHalf, yTemp.data(), k2.data());

                    // k3 = f(t + dt/2, y + dt*k2/2)
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        yTemp[i] = isAlgebraic[i] ? y[i] : (y[i] + 0.5 * dt * k2[i]);
                        if (opts.enforceNonnegative && !isAlgebraic[i] && yTemp[i] < 0.0) yTemp[i] = 0.0;
                    }
                    if (hasAlgebraic) {
                        correctAlgebraicState(yTemp, tHalf, algTol);
                    }
                    derivs(tHalf, yTemp.data(), k3.data());

                    // k4 = f(t + dt, y + dt*k3)
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        yTemp[i] = isAlgebraic[i] ? y[i] : (y[i] + dt * k3[i]);
                        if (opts.enforceNonnegative && !isAlgebraic[i] && yTemp[i] < 0.0) yTemp[i] = 0.0;
                    }
                    if (hasAlgebraic) {
                        correctAlgebraicState(yTemp, tNext, algTol);
                    }
                    derivs(tNext, yTemp.data(), k4.data());

                    // y_next = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        if (isAlgebraic[i]) continue;
                        y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                        if (!std::isfinite(y[i])) {
                            throw std::runtime_error(
                                "RK4 integration produced a non-finite state value");
                        }
                        if (opts.enforceNonnegative && y[i] < 0.0) y[i] = 0.0;
                    }
                    if (hasAlgebraic) {
                        const double tAfterStep =
                            (internalStep + 1 == subSteps) ? segEnd : (tStep + dt);
                        correctAlgebraicState(y, tAfterStep, algTol);
                    }
                }
                t = segEnd;
                prevEndedAtStepKnot = endsAtStepKnot;
            }
            t = targetT;
        }

        result.timePoints.push_back(targetT);
        result.concentrations.push_back(y);

        if (targetT > opts.tStart && steadyStateReached(opts, targetT, y)) {
            result.stoppedByCondition = true;
            result.truncationReason = "steady_state";
            break;
        }
        if (stopIfExpr.has_value() &&
            stopConditionMet(*stopIfExpr, targetT, y)) {
            result.stoppedByCondition = true;
            result.truncationReason = "stop_if";
            break;
        }
    }

    // Compute observables for each time point
    result.observables.resize(result.timePoints.size());
    result.functions.resize(result.timePoints.size());
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        updateFunctions(result.observables[step], result.timePoints[step], result.functions[step],
                        &result.concentrations[step]);
    }
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();

    return result;
}

namespace {

// Emits one .cdat/.gdat numeric field.
//
// The writer's established byte format is
//     out << " " << std::setw(18) << value
// with `std::scientific` and `std::setprecision(12)` latched on the stream, i.e.
// the 18-column right-justified form of "%.12e". This helper produces those
// same bytes without the per-value ostream sentry, num_put facet lookup and
// num_put locale grouping that dominate this loop.
//
// std::to_chars(chars_format::scientific, 12) was verified to emit identical
// digits to operator<< over 8,998,531 doubles (including 0.0, -0.0, 5e-324,
// -5e-324, DBL_MIN, DBL_MAX and raw 64-bit patterns) on this toolchain; see
// the bench/format_probe evidence quoted in the PR. The emitted bytes are
// identical, so the .cdat/.gdat files are unchanged byte-for-byte.
//
// `leadingSpace` reproduces the literal " " the caller inserted before every
// field except the first on a row. `dst` must have room for kMaxFieldBytes;
// the return value is the first byte after the field.
constexpr std::size_t kMaxFieldBytes = 24;

// Portable path for toolchains whose standard library does not yet provide
// floating-point std::to_chars (for example Apple deployment targets older
// than 13.3, where __cpp_lib_to_chars is undefined). It goes back through the
// stream, which is the definition of correct for this format: a literal space,
// then the value right-justified into 18 columns as "%.12e". Slower than the
// to_chars path, but it emits the same bytes, so the .cdat/.gdat files are
// identical on every supported target.
char* appendScientificFieldPortable(char* dst, double value, bool leadingSpace) {
    std::ostringstream s;
    s << std::setprecision(12) << std::scientific << std::setw(18) << value;
    const std::string text = s.str();
    std::size_t offset = 0;
    if (leadingSpace) {
        dst[offset++] = ' ';
    }
    std::memcpy(dst + offset, text.data(), text.size());
    return dst + offset + text.size();
}

// Select the direct byte-building path only where the standard library
// actually provides floating-point std::to_chars.
//
// Note __cpp_lib_to_chars is NOT a usable signal here: this libc++ does not
// define it at all, even where the facility works, so testing it selects the
// portable path everywhere and costs an ostringstream per emitted field.
// libc++'s own availability macro is the signal that carries information.
#if defined(_LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT)
#if _LIBCPP_AVAILABILITY_HAS_TO_CHARS_FLOATING_POINT
#define BNG3_HAS_FP_TO_CHARS 1
#endif
#elif defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
#define BNG3_HAS_FP_TO_CHARS 1
#endif
#if defined(BNG3_HAS_FP_TO_CHARS)

// Floating-point std::to_chars is available: build the bytes directly.
//
// Non-finite values go through the stream instead. std::to_chars formats NaN
// as "-nan(ind)" or "nan(snan)" depending on the payload, while the stream
// emits plain "nan"; those are different bytes, and the stream is what this
// writer has always emitted. Measured over 6,019,750 values, the two agreed on
// every finite value and on infinity, and disagreed only on NaN. A diverged
// simulation is exactly when NaN reaches this loop, so the faithful path has
// to win there.
char* appendScientificField(char* dst, double value, bool leadingSpace) {
    if (!std::isfinite(value)) {
        return appendScientificFieldPortable(dst, value, leadingSpace);
    }
    constexpr std::size_t kWidth = 18;
    char buf[64];
    char* cursor = buf;
    if (leadingSpace) {
        *cursor++ = ' ';
    }
    char* const fieldStart = cursor;
    const auto result = std::to_chars(fieldStart, buf + sizeof(buf), value,
                                      std::chars_format::scientific, 12);
    if (result.ec != std::errc{}) {
        // Cannot happen with a 64-byte buffer and this format (the longest
        // field is 20 characters), but the length below feeds a memmove, so
        // do not trust an errored result.
        return appendScientificFieldPortable(dst, value, leadingSpace);
    }
    const std::size_t length = static_cast<std::size_t>(result.ptr - fieldStart);
    // "%18.12e" right-justifies into 18 columns. The digit string is shorter
    // than that for an ordinary value (17 characters, e.g. "1.000000000000e+00")
    // and LONGER for a three-digit exponent or a wider one with a sign
    // (19 characters, or 20 for -DBL_MAX). Only the short case is padded; the
    // long case is emitted in full, exactly as the stream would.
    const std::size_t pad = (length < kWidth) ? (kWidth - length) : 0;
    if (pad != 0) {
        std::memmove(fieldStart + pad, fieldStart, length);
        std::memset(fieldStart, ' ', pad);
    }
    const std::size_t total = static_cast<std::size_t>(cursor - buf) + pad + length;
    std::memcpy(dst, buf, total);
    return dst + total;
}

#else

char* appendScientificField(char* dst, double value, bool leadingSpace) {
    return appendScientificFieldPortable(dst, value, leadingSpace);
}

#endif

// Accumulates formatted rows and hands the ofstream one write per ~1 MiB
// instead of one insertion per row. Measured on a 40001-row x 9-field write,
// the per-row insertion costs a stream sentry, a filebuf copy and a
// buffer-full test, which together are about a third of what is left of the
// loop once the digit conversion is done. The bytes that reach the file are
// the same bytes, in the same order.
class RowBuffer {
public:
    // `totalBytes` estimates the whole file: the buffer is capped at ~1 MiB so
    // a large file is written in a handful of chunks, and sized down for a
    // small one so a two-row .gdat does not allocate a megabyte.
    RowBuffer(std::ofstream& out, std::size_t totalBytes) : out_(out) {
        buf_.resize(std::min(totalBytes, kFlushAt));
    }

    // Start of writable space for the next row, flushing if fewer than
    // `bytes` remain.
    char* reserve(std::size_t bytes) {
        if (buf_.size() - used_ < bytes) {
            flush();
            if (buf_.size() < bytes) {
                buf_.resize(bytes);
            }
        }
        return buf_.data() + used_;
    }

    void commit(const char* end) { used_ = static_cast<std::size_t>(end - buf_.data()); }

    void flush() {
        if (used_ != 0) {
            out_.write(buf_.data(), static_cast<std::streamsize>(used_));
            used_ = 0;
        }
    }

private:
    static constexpr std::size_t kFlushAt = 1u << 20;

    std::ofstream& out_;
    std::vector<char> buf_;
    std::size_t used_ = 0;
};

// Upper bound on the bytes a text output file of `rows` rows will need, using
// the widest field the emitter can produce. Only used to size RowBuffer.
std::size_t textFileBytes(std::size_t fieldsPerRow, std::size_t rows) {
    return kMaxFieldBytes * (fieldsPerRow + 2) * rows;
}

std::string cdatSpeciesColumnName(const ast::Species& species) {
    // SpeciesGraph::toString() is a display serialization of the graph alone:
    // it omits both the outer compartment and the constant-species marker.
    // CDAT needs a stable identity for each network column, including the
    // compartment-aware graph spelling used by species deduplication.
    std::string name = species.getSpeciesGraph().toStringForDedup();
    if (species.isConstant()) {
        const auto compartmentEnd = !name.empty() && name.front() == '@'
            ? name.find("::")
            : std::string::npos;
        const auto markerPosition = compartmentEnd == std::string::npos
            ? 0
            : compartmentEnd + 2;
        name.insert(markerPosition, "$");
    }
    return name;
}

} // namespace

void OdeIntegrator::writeOutputFiles(const std::string& prefix, const OdeResult& result, bool printCDAT, bool printFunctions, bool append) const {
    // When appending (continue=1), skip the first output row since it
    // duplicates the last row of the previous phase — matches Perl/run_network
    // behavior with the -c flag.
    const std::size_t startStep = append ? 1 : 0;

    // Write .cdat (concentrations) - only if printCDAT is true
    if (printCDAT) {
        std::ofstream cdat(prefix + ".cdat", append ? std::ios::app : std::ios::trunc);
        if (!cdat) {
            throw std::runtime_error("Failed to open " + prefix + ".cdat for writing");
        }

        // Header line - only write if not appending
        if (!append) {
            cdat << "#";
            cdat << std::setw(17) << "time";
            for (std::size_t i = 0; i < network_.species.size(); ++i) {
                cdat << " " << std::setw(18)
                     << cdatSpeciesColumnName(network_.species.get(i));
            }
            cdat << "\n";
        }

        // Rows are formatted into a reused buffer and the buffer is written
        // once per ~1 MiB, so the loop pays neither an ostream insertion
        // (sentry + num_put facet lookup + num_put locale grouping) nor a
        // stream write per numeric field.
        RowBuffer rows(cdat,
                       textFileBytes(result.concentrations.empty()
                                         ? 0
                                         : result.concentrations.front().size(),
                                     result.timePoints.size() - startStep));
        for (std::size_t step = startStep; step < result.timePoints.size(); ++step) {
            const std::vector<double>& conc = result.concentrations[step];
            char* const row = rows.reserve(kMaxFieldBytes * (conc.size() + 2));
            char* cursor = appendScientificField(row, result.timePoints[step],
                                                /*leadingSpace=*/false);
            for (const auto& c : conc) {
                cursor = appendScientificField(cursor, c, /*leadingSpace=*/true);
            }
            *cursor++ = '\n';
            rows.commit(cursor);
        }
        rows.flush();
    }

    // Write .gdat (observables)
    std::ofstream gdat(prefix + ".gdat", append ? std::ios::app : std::ios::trunc);
    if (!gdat) {
        throw std::runtime_error("Failed to open " + prefix + ".gdat for writing");
    }

    // Collect zero-argument global function names and expressions for
    // print_functions output (skip argument-bearing/local functions, matching
    // canonical BNG2 and result.functions).
    std::vector<std::string> funcNames;
    std::vector<ast::Expression> funcExprs;
    if (printFunctions) {
        funcNames.reserve(model_.getFunctions().size());
        funcExprs.reserve(model_.getFunctions().size());
        for (const auto& function : model_.getFunctions()) {
            if (!function.getArgs().empty()) continue;
            funcNames.push_back(function.getName());
            funcExprs.push_back(function.getExpression());
        }
    }

    // Header line - only write if not appending
    if (!append) {
        gdat << "#";
        gdat << std::setw(17) << "time";
        for (const auto& group : compiledGroups_) {
            gdat << " " << std::setw(18) << group.name;
        }
        for (const auto& fname : funcNames) {
            gdat << " " << std::setw(18) << fname;
        }
        gdat << "\n";
    }

    // Rows are built in a reused buffer and written once per ~1 MiB; see the
    // .cdat loop above for why.
    RowBuffer rows(gdat,
                   textFileBytes((result.observables.empty()
                                      ? 0
                                      : result.observables.front().size()) +
                                     funcNames.size(),
                                 result.timePoints.size() - startStep));
    std::optional<SimulationSession> outputSessionSnapshot;
    const SimulationSession* outputSession = activeSimulationSession_;
    if (printFunctions && !funcNames.empty() && outputSession == nullptr) {
        outputSessionSnapshot = network_.snapshotSimulationSession();
        outputSession = &*outputSessionSnapshot;
    }
    std::vector<double> outputGroupValues;
    for (std::size_t step = startStep; step < result.timePoints.size(); ++step) {
        const std::vector<double>& obs = result.observables[step];
        char* const row = rows.reserve(kMaxFieldBytes * (obs.size() + funcNames.size() + 2));
        char* cursor = appendScientificField(row, result.timePoints[step],
                                            /*leadingSpace=*/false);
        for (const auto& o : obs) {
            cursor = appendScientificField(cursor, o, /*leadingSpace=*/true);
        }
        // Evaluate and print function values
        if (printFunctions && !funcNames.empty()) {
            // Use the integrator's history-aware evaluator for printed
            // functions so delay() has the same semantics in numerical results
            // and .gdat output.
            const double time = result.timePoints[step];
            // Use the state snapshot belonging to this output row.  Some
            // simulators (notably SSA) retain no continuous history, so
            // historyStateAt(time) can resolve every row against the final
            // state instead.  Delayed subexpressions still consult the
            // history-aware evaluator below.
            const auto& state = result.concentrations[step];
            const auto parameters = historyParametersAt(time, outputSession);
            updateGroups(state.data(), outputGroupValues);
            for (const auto& expression : funcExprs) {
                const double value = evaluateExpressionWithHistoryPrepared(
                    expression, time, state.data(), parameters, outputGroupValues, false,
                    /*preferLiveEventParameters=*/false, outputSession);
                cursor = appendScientificField(cursor, value,
                                               /*leadingSpace=*/true);
            }
        }
        *cursor++ = '\n';
        rows.commit(cursor);
    }
    rows.flush();
}

void OdeIntegrator::writeSpeciesStatsFile(
    const std::string& prefix, const OdeResult& result, bool append) const {
    std::ofstream jdat(prefix + ".jdat", append ? std::ios::app : std::ios::trunc);
    if (!jdat) {
        throw std::runtime_error("Failed to open " + prefix + ".jdat for writing");
    }

    if (!append) {
        jdat << "#" << std::setw(18) << "time"
             << std::setw(19) << "curr_pop_species"
             << std::setw(19) << "ever_pop_species"
             << std::setw(19) << "tot_species_net" << "\n";
    }

    const std::size_t startStep = append ? 1 : 0;
    for (std::size_t step = startStep; step < result.timePoints.size(); ++step) {
        const auto& concentrations = result.concentrations[step];
        const auto activeSpecies = static_cast<std::size_t>(std::count_if(
            concentrations.begin(), concentrations.end(),
            [](double amount) { return amount > 0.0; }));
        jdat << std::scientific << std::setprecision(12)
             << std::setw(19) << result.timePoints[step]
             << std::defaultfloat
             << std::setw(19) << activeSpecies
             << std::setw(19)
             << (step < result.everPopulatedSpeciesCounts.size()
                     ? result.everPopulatedSpeciesCounts[step]
                     : 0)
             << std::setw(19) << network_.species.size() << "\n";
    }
}

void OdeIntegrator::writeBinaryOutputFiles(const std::string& prefix, const OdeResult& result, bool printCDAT, bool append) const {
    if (printCDAT) {
        const std::string cdatPath = prefix + ".cdat";
        const bool appendCdat = append && std::filesystem::exists(cdatPath);
        const std::size_t startStep = appendCdat ? 1 : 0;
        std::ofstream cdat(cdatPath, std::ios::binary | (appendCdat ? std::ios::app : std::ios::trunc));
        if (!cdat) {
            throw std::runtime_error("Failed to open " + cdatPath + " for binary writing");
        }
        // Accumulated and written once per ~1 MiB; see RowBuffer above.
        if (result.timePoints.size() > startStep) {
            RowBuffer rows(cdat,
                           sizeof(float) * (result.timePoints.size() - startStep) *
                               (result.concentrations.empty()
                                    ? 1
                                    : result.concentrations.front().size() + 1));
            for (std::size_t step = startStep; step < result.timePoints.size(); ++step) {
                const std::vector<double>& conc = result.concentrations[step];
                char* const row = rows.reserve(sizeof(float) * (conc.size() + 1));
                char* cursor = row;
                float t = static_cast<float>(result.timePoints[step]);
                std::memcpy(cursor, &t, sizeof(float));
                cursor += sizeof(float);
                for (const auto& c : conc) {
                    float val = static_cast<float>(c);
                    std::memcpy(cursor, &val, sizeof(float));
                    cursor += sizeof(float);
                }
                rows.commit(cursor);
            }
            rows.flush();
        }
    }

    const std::string gdatPath = prefix + ".gdat";
    const bool appendGdat = append && std::filesystem::exists(gdatPath);
    const std::size_t gdatStartStep = appendGdat ? 1 : 0;
    std::ofstream gdat(gdatPath, std::ios::binary | (appendGdat ? std::ios::app : std::ios::trunc));
    if (!gdat) {
        throw std::runtime_error("Failed to open " + gdatPath + " for binary writing");
    }
    if (result.timePoints.size() > gdatStartStep) {
        RowBuffer rows(gdat,
                       sizeof(float) * (result.timePoints.size() - gdatStartStep) *
                           (result.observables.empty() ? 1 : result.observables.front().size() + 1));
        for (std::size_t step = gdatStartStep; step < result.timePoints.size(); ++step) {
            const std::vector<double>& obs = result.observables[step];
            char* const row = rows.reserve(sizeof(float) * (obs.size() + 1));
            char* cursor = row;
            float t = static_cast<float>(result.timePoints[step]);
            std::memcpy(cursor, &t, sizeof(float));
            cursor += sizeof(float);
            for (const auto& o : obs) {
                float val = static_cast<float>(o);
                std::memcpy(cursor, &val, sizeof(float));
                cursor += sizeof(float);
            }
            rows.commit(cursor);
        }
        rows.flush();
    }
}

// ---------------------------------------------------------------------------
// Batch SSA: run N independent trajectories, aggregate mean + std dev.
// Routes to a GPU backend when one is compiled in, has a device, and the batch
// is large enough to pay for the launch; otherwise falls back to the CPU pool.
// ---------------------------------------------------------------------------
OdeResult OdeIntegrator::integrateBatchSSA(const OdeOptions& opts) {
#ifdef BNG3_HOSTED_PROFILE
    (void)opts;
    throw std::runtime_error(
        "Unsupported in hosted profile: batched SSA is not enabled");
#else
    if (opts.outputStepInterval > 0) {
        throw std::runtime_error("batch SSA does not support output_step_interval");
    }
    unsigned int resolvedBaseSeed = opts.seed;
    if (resolvedBaseSeed == 0) {
        std::random_device rd;
        resolvedBaseSeed = rd();
        if (resolvedBaseSeed == 0) resolvedBaseSeed = 1u;
    }
    const bool hasDelayedReactions = std::any_of(
        compiledRxns_.begin(), compiledRxns_.end(),
        [](const CompiledReaction& reaction) { return reaction.delay > 0.0; });
    const bool hasRateRuleChannels = std::any_of(
        compiledRxns_.begin(), compiledRxns_.end(),
        [](const CompiledReaction& reaction) { return reaction.isRateRuleChannel; });
    if (opts.batchGpuPreferred && !hasDelayedReactions && nativeEvents_.empty() &&
        !hasRateRuleChannels && opts.sampleTimes.empty() &&
        opts.outputStepInterval == 0) {
        const GpuBackendKind requested = gpuBackendFromName(opts.batchGpuBackend);
        const GpuBackendKind selected =
            (requested == GpuBackendKind::Auto) ? defaultGpuBackend() : requested;

        if (selected != GpuBackendKind::None) {
            if (!gpuBatchSsaWorthwhile(compiledRxns_.size(), opts.batchSize)) {
                std::cerr << "[bng_cpp] batch_ssa: " << gpuBackendName(selected)
                          << " backend skipped, batch of " << opts.batchSize
                          << " over " << compiledRxns_.size()
                          << " reactions is below the launch-overhead threshold.\n";
            } else {
                try {
                    const auto flat =
                        FlattenedReactionNetwork::fromModelAndNetwork(model_, network_);
                    auto backend = makeGpuSsaBackend(selected, flat);
                    if (backend) {
                        BatchSsaOptions batchOpts;
                        batchOpts.batchSize = opts.batchSize;
                        batchOpts.tStart    = opts.tStart;
                        batchOpts.tEnd      = opts.tEnd;
                        batchOpts.nSteps    = static_cast<int>(opts.nSteps);
                        batchOpts.baseSeed  = resolvedBaseSeed;
                        batchOpts.maxSimSteps = opts.maxSimSteps;
                        batchOpts.maxSimStepsSpecified = opts.maxSimStepsSpecified;
                        auto metrics = backend->simulate(flat, batchOpts);

                        // Convert BatchSsaMetrics -> OdeResult (mean trajectory + std devs)
                        OdeResult result;
                        result.backend         = gpuBackendName(selected);
                        result.batchSize       = opts.batchSize;
                        result.timePoints      = metrics.timePointsDouble;
                        result.concentrations  = metrics.meanSpecies;
                        result.observables     = metrics.meanObservables;
                        result.batchStdDevs    = metrics.stdSpecies;
                        result.batchObsStdDevs = metrics.stdObservables;
                        result.eventCount      = static_cast<std::size_t>(metrics.totalEvents);

                        // OdeResult::concentrations / batchStdDevs are
                        // [timeIndex][speciesIndex], and every consumer walks
                        // them in lockstep with timePoints: writeOutputFiles
                        // indexes concentrations[step] for step up to
                        // timePoints.size(), save_progress does the same, and
                        // the Python binding shapes them as an (n_steps,
                        // n_species) array.  A backend that records only the
                        // per-trajectory final species -- which is what
                        // detail::fillDoubleFields does, collapsing
                        // finalSpecies into a single row -- cannot satisfy
                        // that shape, and handing it back would both mis-shape
                        // the result and read out of bounds in the .cdat
                        // writer.  Reject it so the catch below routes to the
                        // CPU thread pool, which produces the full grid.
                        if (result.concentrations.size() != result.timePoints.size() ||
                            result.batchStdDevs.size() != result.timePoints.size()) {
                            throw std::runtime_error(
                                "backend cannot produce a full species time course: "
                                "got " + std::to_string(result.concentrations.size()) +
                                " species row(s) for " +
                                std::to_string(result.timePoints.size()) +
                                " output time point(s)");
                        }

                        return result;
                    }
                } catch (const std::exception& ex) {
                    std::cerr << "[bng_cpp] batch_ssa: GPU path unavailable (" << ex.what()
                              << "), falling back to CPU thread pool.\n";
                }
            }
        }
    }

    // CPU thread-pool fallback.
    // Each thread runs integrateSSA independently; results are aggregated.
    const std::size_t B = opts.batchSize;
    const std::size_t nWorkers = std::min(B,
        static_cast<std::size_t>(std::max(1u, std::thread::hardware_concurrency())));

    // Pre-compute output time grid from a single reference run's time points.
    OdeOptions singleOpts = opts;
    singleOpts.batchSize = 0;
    singleOpts.isolatedTrajectory = true;
    singleOpts.seed = resolvedBaseSeed;
    const auto refTimes = outputTimes(singleOpts);
    const std::size_t T = refTimes.size();
    const std::size_t S = nSpecies_;
    const std::size_t G = compiledGroups_.size();

    // Numerically stable centered Welford + Chan parallel merge accumulators.
    std::vector<std::vector<RunningMoments>> specMoments(
        T, std::vector<RunningMoments>(S));
    std::vector<std::vector<RunningMoments>> obsMoments(
        T, std::vector<RunningMoments>(G));
    std::size_t totalEvents = 0;
    std::mutex mu;

    // Chunk trajectories across workers.
    std::vector<std::future<void>> futures;
    futures.reserve(nWorkers);
    const std::size_t chunk = (B + nWorkers - 1) / nWorkers;
    for (std::size_t w = 0; w < nWorkers; ++w) {
        const std::size_t lo = w * chunk;
        const std::size_t hi = std::min(lo + chunk, B);
        if (lo >= hi) break;
        futures.push_back(std::async(std::launch::async, [&, lo, hi]() {
            // Local accumulators avoid lock contention inside the hot loop.
            std::vector<std::vector<RunningMoments>> locSpec(
                T, std::vector<RunningMoments>(S));
            std::vector<std::vector<RunningMoments>> locObs(
                T, std::vector<RunningMoments>(G));
            std::size_t locEvents = 0;

            OdeIntegrator localInt(model_, network_);
            localInt.tfunRegistry_ = tfunRegistry_;
            OdeOptions trajOpts = opts;
            trajOpts.batchSize = 0;
            trajOpts.isolatedTrajectory = true;
            for (std::size_t traj = lo; traj < hi; ++traj) {
                // Each trajectory gets its own decorrelated seed. See
                // batchTrajectorySeed in engine/BatchSsa.hpp for why this is a
                // hash of (base, traj) rather than base + traj, and why it must
                // match the GPU backends' derivation exactly.
                trajOpts.seed = batchTrajectoryEngineSeed(resolvedBaseSeed, traj);
                OdeResult r = localInt.integrate(trajOpts);
                locEvents += r.eventCount;
                if (r.timePoints.empty()) continue;
                // Aggregate by exact sample identity when the trajectory shares
                // the requested output grid (holding its final state if
                // max_sim_steps or stop_if ended it early). For trajectories
                // with custom output_step_interval timestamps, use a strictly
                // causal mapping (never pulling future states backward).
                bool alignedPrefix = r.timePoints.size() <= T;
                if (alignedPrefix) {
                    for (std::size_t k = 0; k < r.timePoints.size(); ++k) {
                        if (r.timePoints[k] != refTimes[k]) {
                            alignedPrefix = false;
                            break;
                        }
                    }
                }
                std::size_t sampleIdx = 0;
                for (std::size_t t = 0; t < T; ++t) {
                    if (alignedPrefix) {
                        sampleIdx = std::min(t, r.timePoints.size() - 1);
                    } else {
                        while (sampleIdx + 1 < r.timePoints.size() &&
                               r.timePoints[sampleIdx + 1] <= refTimes[t]) {
                            ++sampleIdx;
                        }
                    }
                    const auto& conc = r.concentrations[sampleIdx];
                    const auto& obs = r.observables[sampleIdx];
                    for (std::size_t s = 0; s < std::min(S, conc.size()); ++s) {
                        locSpec[t][s].add(conc[s]);
                    }
                    for (std::size_t g = 0; g < std::min(G, obs.size()); ++g) {
                        locObs[t][g].add(obs[g]);
                    }
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            totalEvents += locEvents;
            for (std::size_t t = 0; t < T; ++t) {
                for (std::size_t s = 0; s < S; ++s) {
                    specMoments[t][s].merge(locSpec[t][s]);
                }
                for (std::size_t g = 0; g < G; ++g) {
                    obsMoments[t][g].merge(locObs[t][g]);
                }
            }
        }));
    }
    for (auto& f : futures) f.get();

    // Build mean + std-dev result.
    OdeResult result;
    result.batchSize  = B;
    result.eventCount = totalEvents;
    result.timePoints = refTimes;
    result.concentrations.resize(T, std::vector<double>(S));
    result.batchStdDevs.resize(T, std::vector<double>(S));
    result.observables.resize(T, std::vector<double>(G));
    result.batchObsStdDevs.resize(T, std::vector<double>(G));
    for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t s = 0; s < S; ++s) {
            result.concentrations[t][s] = specMoments[t][s].average();
            result.batchStdDevs[t][s] = specMoments[t][s].standardDeviation();
        }
        for (std::size_t g = 0; g < G; ++g) {
            result.observables[t][g] = obsMoments[t][g].average();
            result.batchObsStdDevs[t][g] = obsMoments[t][g].standardDeviation();
        }
    }
    return result;
#endif
}

void OdeIntegrator::writeBatchStdDevsFile(const std::string& prefix, const OdeResult& result) const {
    if (result.batchSize == 0 || result.batchObsStdDevs.empty()) return;
    std::ofstream bdat(prefix + ".bdat", std::ios::trunc);
    if (!bdat) {
        throw std::runtime_error("Failed to open " + prefix + ".bdat for writing");
    }
    // Header: same columns as .gdat but values are std devs.
    bdat << "# Batch SSA std dev  batch_size=" << result.batchSize << "\n";
    bdat << "#";
    bdat << std::setw(17) << "time";
    for (const auto& group : compiledGroups_) {
        bdat << " " << std::setw(18) << group.name;
    }
    bdat << "\n";
    // Same field format as the .gdat loop above, emitted the same way.
    RowBuffer rows(bdat,
                   textFileBytes(result.batchObsStdDevs.front().size(),
                                 result.timePoints.size()));
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        const std::vector<double>& sd = result.batchObsStdDevs[step];
        char* const row = rows.reserve(kMaxFieldBytes * (sd.size() + 2));
        char* cursor = appendScientificField(row, result.timePoints[step],
                                            /*leadingSpace=*/false);
        for (const auto& s : sd) {
            cursor = appendScientificField(cursor, s, /*leadingSpace=*/true);
        }
        *cursor++ = '\n';
        rows.commit(cursor);
    }
    rows.flush();
}


// Static C-style callback for CVODE (v7: sunrealtype instead of realtype)
static int cvodeDenseJacWrapper(sunrealtype t, N_Vector y, N_Vector /*fy*/,
                                SUNMatrix Jac, void* user_data,
                                N_Vector /*tmp1*/, N_Vector /*tmp2*/, N_Vector /*tmp3*/) {
    auto* self = static_cast<OdeIntegrator*>(user_data);
    try {
        self->cvodeDenseJacobian(
            static_cast<double>(t), NV_DATA_S(y), SM_DATA_D(Jac));
        return 0;
    } catch (...) {
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int cvodeJacTimesWrapper(N_Vector v, N_Vector Jv, sunrealtype t,
                                N_Vector y, N_Vector /*fy*/, void* user_data,
                                N_Vector /*tmp*/) {
    auto* self = static_cast<OdeIntegrator*>(user_data);
    try {
        self->cvodeJacTimesVec(
            NV_DATA_S(v), NV_DATA_S(Jv), static_cast<double>(t), NV_DATA_S(y));
        return 0;
    } catch (...) {
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int cvodePrecSetupWrapper(sunrealtype t, N_Vector y, N_Vector /*fy*/,
                                 sunbooleantype jok, sunbooleantype* jcurPtr,
                                 sunrealtype gamma, void* user_data) {
    auto* self = static_cast<OdeIntegrator*>(user_data);
    try {
        const bool jcur = self->cvodeSetupIluPreconditioner(
            static_cast<double>(t), NV_DATA_S(y), jok == SUNTRUE,
            static_cast<double>(gamma));
        if (jcurPtr != nullptr) {
            *jcurPtr = jcur ? SUNTRUE : SUNFALSE;
        }
        return 0;
    } catch (...) {
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int cvodePrecSolveWrapper(sunrealtype /*t*/, N_Vector /*y*/, N_Vector /*fy*/,
                                 N_Vector r, N_Vector z, sunrealtype /*gamma*/,
                                 sunrealtype /*delta*/, int /*lr*/, void* user_data) {
    auto* self = static_cast<OdeIntegrator*>(user_data);
    try {
        self->cvodeSolveIluPreconditioner(NV_DATA_S(r), NV_DATA_S(z));
        return 0;
    } catch (...) {
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int cvodeCallbackWrapper(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data) {
    auto* self = static_cast<OdeIntegrator*>(user_data);
    try {
        self->cvodeDerivs(static_cast<double>(t), NV_DATA_S(y), NV_DATA_S(ydot));
        return 0;
    } catch (...) {
        // When CVODE probes an unphysical negative trial state during a BDF
        // predictor step (e.g. factorial(ceil(4*S)) when S overshoots < 0),
        // signal a recoverable RHS error (+1) so CVODE shrinks h and retries
        // inside the valid domain rather than aborting.
        const sunindextype n = N_VGetLength_Serial(y);
        const sunrealtype* data = NV_DATA_S(y);
        for (sunindextype i = 0; i < n; ++i) {
            if (static_cast<double>(data[i]) < 0.0) {
                return 1;
            }
        }
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

#ifndef BNG3_HOSTED_PROFILE
struct IdaUserData {
    OdeIntegrator* self = nullptr;
    double timeOffset = 0.0;
    double clockLeft = -std::numeric_limits<double>::infinity();
    double clockRight = std::numeric_limits<double>::infinity();

    double residualTime(double time) const {
        // At or within floating-point cancellation chatter of a scheduled RHS
        // discontinuity, IDA must see the branch for the current integration
        // segment rather than a sign-chattering ULP near the knot. This also
        // provides a right-sided consistent derivative when restarting at a
        // strict inequality.
        const auto interior = [&](double knotTime, double opposite, double sign) {
            const double delta = std::min(
                2048.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, std::abs(knotTime)),
                std::abs(opposite - knotTime) / 4.0);
            const double shifted = knotTime + sign * delta;
            return shifted == knotTime ? std::nextafter(knotTime, opposite) : shifted;
        };
        if (std::isfinite(clockLeft)) {
            const double leftInterior = interior(clockLeft, clockRight, 1.0);
            if (time <= leftInterior) return leftInterior;
        }
        if (std::isfinite(clockRight)) {
            const double rightInterior = interior(clockRight, clockLeft, -1.0);
            if (time >= rightInterior) return rightInterior;
        }
        return time;
    }
};

static int idaResidualWrapper(sunrealtype t, N_Vector y, N_Vector ydot,
                              N_Vector residual, void* user_data) {
    auto* data = static_cast<IdaUserData*>(user_data);
    try {
        return data->self->idaResidual(
            data->residualTime(data->timeOffset + static_cast<double>(t)),
            NV_DATA_S(y), NV_DATA_S(ydot), NV_DATA_S(residual));
    } catch (...) {
        data->self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int idaDenseJacWrapper(sunrealtype t, sunrealtype cj, N_Vector y,
                              N_Vector /*yp*/, N_Vector /*r*/, SUNMatrix Jac,
                              void* user_data, N_Vector /*tmp1*/,
                              N_Vector /*tmp2*/, N_Vector /*tmp3*/) {
    auto* data = static_cast<IdaUserData*>(user_data);
    try {
        data->self->idaDenseJacobian(
            data->residualTime(data->timeOffset + static_cast<double>(t)),
            static_cast<double>(cj), NV_DATA_S(y), SM_DATA_D(Jac));
        return 0;
    } catch (...) {
        data->self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int idaJacTimesWrapper(sunrealtype t, N_Vector y, N_Vector /*yp*/,
                              N_Vector /*r*/, N_Vector v, N_Vector Jv,
                              sunrealtype cj, void* user_data,
                              N_Vector /*tmp1*/, N_Vector /*tmp2*/) {
    auto* data = static_cast<IdaUserData*>(user_data);
    try {
        data->self->idaJacTimesVec(
            NV_DATA_S(v), NV_DATA_S(Jv),
            data->residualTime(data->timeOffset + static_cast<double>(t)),
            static_cast<double>(cj), NV_DATA_S(y));
        return 0;
    } catch (...) {
        data->self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

static int idaEventRootWrapper(sunrealtype time, N_Vector state, N_Vector,
                               sunrealtype* roots, void* userData) {
    auto* data = static_cast<IdaUserData*>(userData);
    try {
        data->self->cvodeEventRoots(
            data->timeOffset + static_cast<double>(time), NV_DATA_S(state), roots);
        return 0;
    } catch (...) {
        data->self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}
#endif // !BNG3_HOSTED_PROFILE

static int cvodeEventRootWrapper(sunrealtype time, N_Vector state,
                                 sunrealtype* roots, void* userData) {
    auto* self = static_cast<OdeIntegrator*>(userData);
    try {
        self->cvodeEventRoots(static_cast<double>(time), NV_DATA_S(state), roots);
        return 0;
    } catch (...) {
        self->captureSolverCallbackException(std::current_exception());
        return -1;
    }
}

namespace {

// Owns the SUNDIALS resources of one CVODE integration.
//
// CVODE, its state vector, the linear solver, the matrix and the SUNDIALS
// context are raw handles with manual cleanup.  When an exception unwinds
// the integration -- for example the right-hand side of a lazy ``stop_if``
// expression -- none of the explicit cleanup blocks run and every handle
// leaks.  Releasing them from one owner keeps the release order identical
// to the manual sequence and makes it impossible for an exception to skip
// it.
struct CvodeSession {
    SUNContext sunctx = nullptr;
    N_Vector y = nullptr;
    void* cvode_mem = nullptr;
    SUNNonlinearSolver nonlinearSolver = nullptr;
    SUNMatrix A = nullptr;
    SUNLinearSolver LS = nullptr;

    CvodeSession() = default;
    CvodeSession(const CvodeSession&) = delete;
    CvodeSession& operator=(const CvodeSession&) = delete;

    ~CvodeSession() {
        if (LS) { SUNLinSolFree(LS); LS = nullptr; }
        if (A) { SUNMatDestroy(A); A = nullptr; }
        if (cvode_mem) { CVodeFree(&cvode_mem); }
        if (nonlinearSolver) {
            SUNNonlinSolFree(nonlinearSolver);
            nonlinearSolver = nullptr;
        }
        if (y) { N_VDestroy(y); y = nullptr; }
        if (sunctx) { SUNContext_Free(&sunctx); }
    }
};

#ifndef BNG3_HOSTED_PROFILE
struct IdaSession {
    SUNContext sunctx = nullptr;
    N_Vector y = nullptr;
    N_Vector ydot = nullptr;
    N_Vector id = nullptr;
    N_Vector absTol = nullptr;
    void* ida_mem = nullptr;
    SUNMatrix A = nullptr;
    SUNLinearSolver LS = nullptr;

    IdaSession() = default;
    IdaSession(const IdaSession&) = delete;
    IdaSession& operator=(const IdaSession&) = delete;
    ~IdaSession() {
        if (LS) SUNLinSolFree(LS);
        if (A) SUNMatDestroy(A);
        if (ida_mem) IDAFree(&ida_mem);
        if (absTol) N_VDestroy(absTol);
        if (id) N_VDestroy(id);
        if (ydot) N_VDestroy(ydot);
        if (y) N_VDestroy(y);
        if (sunctx) SUNContext_Free(&sunctx);
    }
};
#endif // !BNG3_HOSTED_PROFILE

}  // namespace

OdeResult OdeIntegrator::integrateCvode(const OdeOptions& opts,
                                         bool useAdamsFallback,
                                         bool forceDense) {
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);
    pendingEvents_.clear();
    std::optional<SimulationSession> fallbackSession;
    auto* eventSession = activeSimulationSession_;
    if (!eventSession) {
        fallbackSession = network_.snapshotSimulationSession();
        eventSession = &*fallbackSession;
    }
    if (eventSession && !eventSession->rngInitialized) {
        const auto seed = opts.seed > 0
            ? static_cast<std::mt19937_64::result_type>(opts.seed)
            : static_cast<std::mt19937_64::result_type>(std::random_device{}());
        eventSession->rng.seed(seed);
        eventSession->rngInitialized = true;
    }
    if (opts.continueSimulation && eventSession) {
        for (const auto& pending : eventSession->pendingNativeEvents) {
            pendingEvents_.push_back({pending.event, pending.executionTime,
                                      pending.values});
        }
        triggerRoseAt_ = eventSession->eventTriggerRoseAt;
    }
    if (!opts.continueSimulation ||
        triggerRoseAt_.size() != nativeEvents_.size()) {
        triggerRoseAt_.assign(nativeEvents_.size(),
                              -std::numeric_limits<double>::infinity());
    }

    std::vector<double> initialState(nSpecies_);
    std::vector<double> initialDerivatives(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        initialState[i] = activeSimulationSession_ &&
                activeSimulationSession_->state.size() == nSpecies_
            ? activeSimulationSession_->state[i]
            : network_.species.get(i).getAmount();
    }
    initializePeriodicEventClocks(initialState, opts.continueSimulation, opts.tStart);
    const auto refreshLastRootValues = [&](double atTime, const std::vector<double>& atState) {
        if (lastRootValues_.size() != nativeEventGroups_.size()) {
            lastRootValues_.resize(nativeEventGroups_.size(), 0.0);
        }
        for (std::size_t g = 0; g < nativeEventGroups_.size(); ++g) {
            lastRootValues_[g] = eventRootValue(
                nativeEventGroups_[g].trigger, atTime, atState.data());
        }
    };
    const double horizonSpan = std::abs(opts.tEnd - opts.tStart);
    const double rootRelTol = std::max(
        1000.0 * std::numeric_limits<double>::epsilon(),
        std::min(1e-9, 10.0 * opts.rtol));
    const auto conjunctRootTol = [&](const ast::Expression& conjunct,
                                     double atTime,
                                     const double* atState,
                                     const std::vector<double>& derivatives) -> double {
        const double timeScale = std::max(horizonSpan, std::abs(atTime));
        const double rootTimeTol = rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
        const double cderiv = eventRootDerivative(conjunct, atTime, atState, derivatives);
        const double operandScale = eventRootScale(conjunct, atTime, atState);
        return std::max(std::abs(cderiv) * rootTimeTol, rootRelTol * operandScale);
    };
    const auto triggerRootTol = [&](const ast::Expression& trigger,
                                    double atTime,
                                    const double* atState,
                                    const std::vector<double>& derivatives,
                                    double* outActiveScale = nullptr,
                                    double* outActiveDeriv = nullptr) -> double {
        const auto conjuncts = triggerConjuncts(trigger);
        double smallest = std::numeric_limits<double>::infinity();
        const ast::Expression* active = conjuncts.front();
        for (const auto* conjunct : conjuncts) {
            const double v = eventRootValue(*conjunct, atTime, atState);
            if (v < smallest) {
                smallest = v;
                active = conjunct;
            }
        }
        const double timeScale = std::max(horizonSpan, std::abs(atTime));
        const double rootTimeTol = rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
        const double deriv = eventRootDerivative(*active, atTime, atState, derivatives);
        const double scale = eventRootScale(*active, atTime, atState);
        if (outActiveScale) *outActiveScale = scale;
        if (outActiveDeriv) *outActiveDeriv = deriv;
        return std::max(std::abs(deriv) * rootTimeTol, rootRelTol * scale);
    };
    const auto triggerCrossedAtRoot = [&](const ast::Expression& trigger,
                                          double atTime,
                                          const double* atState,
                                          const std::vector<double>& derivatives,
                                          bool atEndOfHorizon) -> bool {
        bool hasRisingConjunct = false;
        for (const auto* conjunct : triggerConjuncts(trigger)) {
            if (discreteEventConjuncts_.count(conjunct)) {
                if (!triggerHolds(*conjunct, atTime, atState)) return false;
                continue;
            }
            const double cval = eventRootValue(*conjunct, atTime, atState);
            const double ctol = conjunctRootTol(*conjunct, atTime, atState, derivatives);
            if (cval < -ctol) return false;
            if (std::abs(cval) <= ctol) {
                if (atEndOfHorizon &&
                    (conjunct->name() == "<" || conjunct->name() == ">")) {
                    return false;
                }
                if (eventRootDerivative(*conjunct, atTime, atState, derivatives) <= 0.0) {
                    return false;
                }
                hasRisingConjunct = true;
            }
        }
        return hasRisingConjunct;
    };
    const double endEps = std::min(
        1e-3 * horizonSpan,
        256.0 * std::numeric_limits<double>::epsilon() *
            std::max(1.0, std::abs(opts.tEnd)));
    std::vector<double> tStartOutputState = initialState;
    if (!nativeEvents_.empty()) {
        // The root function value of every group at the start of the run.
        // A group whose value changed its sign since then crossed its trigger
        // in the meantime.
        lastRootValues_.clear();
        zeroRootStrictGroups_.assign(nativeEventGroups_.size(), false);
        for (std::size_t groupIndex = 0; groupIndex < nativeEventGroups_.size();
             ++groupIndex) {
            const auto& group = nativeEventGroups_[groupIndex];
            const double initialRoot =
                eventRootValue(group.trigger, opts.tStart, initialState.data());
            lastRootValues_.push_back(initialRoot);
            zeroRootStrictGroups_[groupIndex] =
                (initialRoot == 0.0 && isStrictTrigger(group.trigger));
        }
        // On a continued phase with an intervening setConcentration /
        // addConcentration, test whether any trigger transitioned from
        // false (pre-intervention) to true (post-intervention) at tStart.
        if (opts.continueSimulation && interventionPreState_ != nullptr &&
            interventionPreState_->size() == nSpecies_) {
            std::vector<bool> heldBefore;
            evaluatePreInterventionHeldBefore(opts.tStart, heldBefore);
            std::vector<double> preStartRates(nSpecies_);
            derivs(opts.tStart, initialState.data(), preStartRates.data());
            pruneNonPersistentEvents(opts.tStart, initialState, false,
                                     &preStartRates, &continuousSpecies_);
            retestTriggers(opts.tStart, initialState, heldBefore);
        }
        // First apply events that genuinely hold at tStart with initial_value=false
        // (SBML L3V2 Core Sec. 4.12.2). Their assignments belong to the t=tStart
        // output state.
        for (std::size_t index = 0;
             !opts.continueSimulation && index < nativeEvents_.size(); ++index) {
            const auto& event = nativeEvents_[index];
            const auto& trigger = event.trigger;
            if (!event.initialValue &&
                triggerHolds(trigger, opts.tStart, initialState.data())) {
                PendingEvent pending;
                pending.event = index;
                pending.executionTime =
                    opts.tStart + eventDelay(event, opts.tStart, initialState.data());
                if (event.useValuesFromTriggerTime) {
                    pending.values = eventValues(event, opts.tStart, initialState.data());
                }
                triggerRoseAt_[index] = opts.tStart;
                pendingEvents_.push_back(std::move(pending));
            }
        }
        if (!pendingEvents_.empty()) {
            std::vector<double> preStartRates(nSpecies_);
            derivs(opts.tStart, initialState.data(), preStartRates.data());
            if (applyDueEvents(opts.tStart, initialState, &preStartRates,
                               &continuousSpecies_)) {
                recordHistoryJump(opts.tStart, initialState);
            }
        }
        refreshLastRootValues(opts.tStart, initialState);
        tStartOutputState = initialState;
    }
    if (!opts.continueSimulation || !activeSimulationSession_ ||
        activeSimulationSession_->history.empty() ||
        activeSimulationSession_->history.back().time < opts.tStart) {
        recordHistoryPoint(opts.tStart, tStartOutputState);
    }
    std::unordered_map<std::string, double> tStartOutputParameters;
    if (activeSimulationSession_ && !activeSimulationSession_->history.empty()) {
        tStartOutputParameters = activeSimulationSession_->history.back().parameters;
    } else {
        static const std::unordered_map<std::string, double> noEventValues;
        populateHistoryParameters(opts.tStart, tStartOutputState, noEventValues,
                                  tStartOutputParameters);
    }
    const bool stopAtInitial =
        stopIfExpr.has_value() &&
        stopConditionMet(*stopIfExpr, opts.tStart, tStartOutputState);
    if (stopAtInitial && times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }
    if (!nativeEvents_.empty()) {
        // Now queue strict triggers whose root starts at zero and is rising at
        // tStart (e.g. ``time > 0``). The trigger itself is false at tStart and
        // becomes true at tStart+, so the recorded t=tStart output preserves
        // tStartOutputState while CVODE starts integrating t > tStart from the
        // post-trigger state.
        for (std::size_t index = 0;
             !opts.continueSimulation && opts.tStart < opts.tEnd &&
             index < nativeEvents_.size(); ++index) {
            if (triggerRoseAt_[index] >= opts.tStart) continue;
            const auto& event = nativeEvents_[index];
            const auto& trigger = event.trigger;
            if (isStrictTrigger(trigger) &&
                eventRootValue(trigger, opts.tStart, initialState.data()) == 0.0) {
                std::vector<double> initialRates(nSpecies_);
                derivs(opts.tStart, initialState.data(), initialRates.data());
                const auto surface = triggerSurface(
                    trigger, opts.tStart, initialState.data(), initialRates);
                if (surface.derivative > 0.0) {
                    PendingEvent pending;
                    pending.event = index;
                    pending.executionTime = opts.tStart +
                        eventDelay(event, opts.tStart, initialState.data());
                    if (event.useValuesFromTriggerTime) {
                        pending.values = eventValues(
                            event, opts.tStart, initialState.data());
                    }
                    triggerRoseAt_[index] = opts.tStart;
                    pendingEvents_.push_back(std::move(pending));
                } else if (surface.derivative == 0.0) {
                    // The strict trigger is exactly at its threshold and not
                    // yet rising. CVODE will not report this initial zero as a
                    // root, but the per-step crossing check compares the root
                    // function against its value at the last processed instant
                    // (zero here), so a later positive value is still detected.
                    // Do not refuse to simulate a model whose trigger simply
                    // has not risen yet.
                }
            }
        }
        // Any group whose event already queued its rising edge at tStart must
        // not be queued a second time by the initially-zero strict-trigger
        // poll on a later step.
        for (std::size_t groupIndex = 0;
             groupIndex < nativeEventGroups_.size(); ++groupIndex) {
            if (!zeroRootStrictGroups_[groupIndex]) continue;
            for (const auto eventIndex : nativeEventGroups_[groupIndex].events) {
                if (triggerRoseAt_[eventIndex] >= opts.tStart) {
                    zeroRootStrictGroups_[groupIndex] = false;
                    break;
                }
            }
        }
        // Apply right-limit strict events before CVODE takes its first step.
        if (!pendingEvents_.empty()) {
            std::vector<double> preRightRates(nSpecies_);
            derivs(opts.tStart, initialState.data(), preRightRates.data());
            if (applyDueEvents(opts.tStart, initialState, &preRightRates,
                               &continuousSpecies_)) {
                recordHistoryJump(opts.tStart, initialState);
            }
        }
        if (!pendingEvents_.empty() && opts.tStart < opts.tEnd) {
            std::vector<double> rightLimitRates(nSpecies_);
            derivs(opts.tStart, initialState.data(), rightLimitRates.data());
            pruneNonPersistentAtRightLimit(opts.tStart, initialState, rightLimitRates);
        }
        refreshLastRootValues(opts.tStart, initialState);
    }

    // The SUNDIALS handles used below are raw pointers with manual
    // cleanup.  ``CvodeSession`` owns them, so an exception that unwinds
    // this function releases them instead of leaking them.  The aliases
    // keep the rest of the function unchanged.
    CvodeSession session;
    SUNContext& sunctx = session.sunctx;
    N_Vector& y = session.y;
    void*& cvode_mem = session.cvode_mem;
    SUNNonlinearSolver& nonlinearSolver = session.nonlinearSolver;
    SUNMatrix& A = session.A;
    SUNLinearSolver& LS = session.LS;

    // SUNDIALS v7: Create context (required for all SUNDIALS objects)
    int flag = SUNContext_Create(SUN_COMM_NULL, &sunctx);
    if (flag != 0) {
        throw std::runtime_error("SUNContext_Create failed");
    }

    // Initialize state vector (v7: takes sunctx)
    y = N_VNew_Serial(static_cast<sunindextype>(nSpecies_), sunctx);
    if (y == nullptr) {
        throw std::runtime_error("Failed to allocate CVODE state vector");
    }

    // Converted SBML models can legitimately combine sub-molecular amounts
    // with molecule-number rate constants.  Use a per-state scale based on
    // initial nonzero amounts; for zero-initialized species, bound the
    // derivative-based estimate by the maximum initial state so fast stiff
    // transients (e.g. k=1e12 over t_end=1e10) never over-scale states by
    // 1e22 and induce conservation drift or mxstep failures.
    derivs(opts.tStart, initialState.data(), initialDerivatives.data());
    const double timeScale = std::max(std::abs(opts.tEnd - opts.tStart), 1.0);
    double maxInitialState = 0.0;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        if (std::isfinite(initialState[i])) {
            maxInitialState = std::max(maxInitialState, std::abs(initialState[i]));
        }
    }
    const double maxDerivCap = (maxInitialState >= 1e-30)
        ? maxInitialState * 100.0
        : 1e6;
    const bool hasRootSurfaces =
        !clockComparisonSurfaces_.empty() || !stateTfunStepSpecs_.empty() ||
        !hillSubstrateSpeciesRoots_.empty() || !nativeEventRoots_.empty();
    cvodeStateScale_.resize(nSpecies_);
    cvodeInvStateScale_.resize(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        double scale = std::abs(initialState[i]);
        if (std::isfinite(initialDerivatives[i]) &&
            std::abs(initialDerivatives[i]) > 0.0) {
            const double derivScale = std::abs(initialDerivatives[i]) * timeScale;
            if (derivScale <= maxDerivCap) {
                scale = std::max(scale, derivScale);
            } else if (scale < 1e-30) {
                scale = (maxInitialState >= 1e-30) ? maxInitialState : 1e6;
            }
        } else if (scale < 1e-30 && maxInitialState >= 1e-30) {
            scale = maxInitialState;
        }
        if (!std::isfinite(scale) || scale < 1e-30) scale = 1.0;
        // Event-only propagation is exact; scaling would unnecessarily round
        // discrete counters and captured reset times on every assignment.
        if (!periodicEventClocks_.empty()) {
            scale = 1.0;
        } else if (hasRootSurfaces) {
            // Use an exact power-of-two scale when rootfinding surfaces are
            // active so dividing and multiplying the state vector only adjusts
            // IEEE-754 exponents with zero mantissa rounding error (preventing
            // 1-ULP perturbations of initial states sitting on a root surface).
            scale = std::ldexp(1.0, std::ilogb(scale));
        }
        cvodeStateScale_[i] = scale;
        cvodeInvStateScale_[i] = 1.0 / scale;
        NV_Ith_S(y, i) = initialState[i] / scale;
    }

    // The default solver remains BDF/Newton. After a repeated BDF corrector
    // convergence failure, one fresh attempt uses Adams with fixed-point
    // iteration, which avoids finite-difference Jacobians at singular
    // fractional-power states without changing the model or error weights.
    const int linearMultistepMethod = useAdamsFallback ? CV_ADAMS : CV_BDF;
    cvode_mem = CVodeCreate(linearMultistepMethod, sunctx);
    if (cvode_mem == nullptr) {
        throw std::runtime_error("Failed to create CVODE solver");
    }

    // Initialize CVODE at the requested start time (critical for continue=1 phases)
    flag = CVodeInit(cvode_mem, cvodeCallbackWrapper, opts.tStart, y);
    if (flag != CV_SUCCESS) {
        throw std::runtime_error("CVodeInit failed with flag " + std::to_string(flag));
    }
    if (useAdamsFallback) {
        nonlinearSolver = SUNNonlinSol_FixedPoint(y, 0, sunctx);
        if (nonlinearSolver == nullptr) {
            throw std::runtime_error("Failed to create CVODE fixed-point solver");
        }
        flag = CVodeSetNonlinearSolver(cvode_mem, nonlinearSolver);
        if (flag != CV_SUCCESS) {
            throw std::runtime_error("CVodeSetNonlinearSolver (fixed-point) failed");
        }
    }
    // Keep the standard BDF order ceiling. The component-scaled state
    // addresses disparate SBML scales while the normal order ceiling
    // preserves parity with libRoadRunner CVODE.
    if (!useAdamsFallback) {
        CVodeSetMaxOrd(cvode_mem, 5);
    }

    // The state is scaled below, so use component-wise absolute tolerances
    // that map the requested physical ``atol`` back into scaled coordinates.
    // A scalar tolerance here would be far too strict for sub-molecular SBML
    // amounts and far too loose for molecule-number states.
    N_Vector scaledAbsTol = N_VNew_Serial(static_cast<sunindextype>(nSpecies_), sunctx);
    if (scaledAbsTol == nullptr) {
        throw std::runtime_error("Failed to allocate CVODE absolute tolerances");
    }
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        NV_Ith_S(scaledAbsTol, i) = opts.atol / cvodeStateScale_[i];
    }
    flag = CVodeSVtolerances(cvode_mem, opts.rtol, scaledAbsTol);
    N_VDestroy(scaledAbsTol);
    if (flag != CV_SUCCESS) {
        throw std::runtime_error("CVodeSStolerances failed");
    }

    if (opts.enforceNonnegative) {
        // Constraints are an opt-in solver fallback.  Never apply them to
        // rate-rule states or initially negative values: those are explicit
        // signs that the source model is not a population-constrained system.
        bool canConstrainStates = true;
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            const auto name = network_.species.get(i).getSpeciesGraph().toString();
            const bool isRateRuleState = name.find("__rate_rule_state__") != std::string::npos;
            if (isRateRuleState || initialState[i] < 0.0) {
                canConstrainStates = false;
                break;
            }
        }
        if (canConstrainStates) {
            N_Vector constraints = N_VNew_Serial(static_cast<sunindextype>(nSpecies_), sunctx);
            if (constraints == nullptr) {
                throw std::runtime_error("Failed to allocate CVODE constraints");
            }
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                NV_Ith_S(constraints, i) = 1.0;
            }
            flag = CVodeSetConstraints(cvode_mem, constraints);
            N_VDestroy(constraints);
            if (flag != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetConstraints failed");
            }
        }
    }

    // Set user data
    CVodeSetUserData(cvode_mem, this);
    buildStateTfunKnotRoots();
    buildUnresolvedClockComparisonRoots(opts.tStart, opts.tEnd);
    clockSurfaceMuted_.assign(unresolvedClockComparisonRoots_.size(), false);
    struct ClockSurfaceMuteGuard {
        std::vector<bool>& muted;
        ~ClockSurfaceMuteGuard() { muted.clear(); }
    } clockMuteGuard{clockSurfaceMuted_};
    hillSubstrateExhausted_.assign(nSpecies_, false);
    struct HillExhaustionModeGuard {
        bool& active;
        HillExhaustionModeGuard(bool& flag, bool enable) : active(flag) { active = enable; }
        ~HillExhaustionModeGuard() { active = false; }
    } hillModeGuard(hillExhaustionModeActive_, !hillSubstrateSpeciesRoots_.empty());
    if (hillExhaustionModeActive_) {
        // Only latch a Hill substrate exhausted at tStart when S <= 0 AND
        // net right-limit dS/dt <= 0 with Hill active (so active synthesis
        // from S(0) == 0 is never suppressed by a stale exhaustion latch).
        std::vector<double> initDerivs(nSpecies_, 0.0);
        const double probeT =
            (opts.tEnd > opts.tStart) ? std::nextafter(opts.tStart, opts.tEnd) : opts.tStart;
        derivs(probeT, initialState.data(), initDerivs.data());
        for (const std::size_t sp : hillSubstrateSpeciesRoots_) {
            hillSubstrateExhausted_[sp] =
                (initialState[sp] <= 0.0 && initDerivs[sp] <= 0.0);
        }
    }
    const std::size_t eventRootCount = nativeEventRoots_.size();
    const std::size_t stateTfunRootEnd = eventRootCount + stateTfunKnotRoots_.size();
    const std::size_t clockSurfaceRootEnd =
        stateTfunRootEnd + unresolvedClockComparisonRoots_.size();
    const std::size_t totalRootCount =
        clockSurfaceRootEnd + hillSubstrateSpeciesRoots_.size();
    if (totalRootCount > 0) {
        // One root per trigger conjunct plus one root per observable-indexed
        // step tfun knot, unresolved clock comparison surface, and Hill
        // substrate exhaustion/resynthesis zero crossing (direction 0: both
        // falling depletion and rising re-synthesis).
        const auto roots = static_cast<int>(totalRootCount);
        if (CVodeRootInit(cvode_mem, roots, cvodeEventRootWrapper) != CV_SUCCESS) {
            throw std::runtime_error("bng3_events CVodeRootInit failed");
        }
        std::vector<int> directions(totalRootCount, 1);
        for (std::size_t r = 0; r < eventRootCount; ++r) {
            const std::size_t groupIndex = nativeEventRoots_[r].first;
            for (const auto eventIndex : nativeEventGroups_[groupIndex].events) {
                if (!nativeEvents_[eventIndex].persistent) {
                    directions[r] = 0;
                    break;
                }
            }
        }
        for (std::size_t r = eventRootCount; r < totalRootCount; ++r) {
            directions[r] = 0;
        }
        CVodeSetRootDirection(cvode_mem, directions.data());
    }

    // Set max number of internal steps per output step.
    // Default (maxNumSteps == 0): start at 2000 and auto-double up to 200000,
    // matching BNG2 run_network's CV_TOO_MUCH_WORK doubling while still
    // bounding runaway singularities.
    // Explicit max_num_steps > 0: honor the user-specified budget directly.
    constexpr long int kDefaultInitialMaxSteps = 2000;
    constexpr long int kDefaultMaxInternalSteps = 200000;
    const long int initialMaxSteps = opts.maxNumSteps > 0
        ? static_cast<long int>(std::min<std::size_t>(
              opts.maxNumSteps,
              static_cast<std::size_t>(std::numeric_limits<long int>::max())))
        : kDefaultInitialMaxSteps;
    const long int maxInternalSteps = opts.maxNumSteps > 0
        ? initialMaxSteps
        : kDefaultMaxInternalSteps;
    if (CVodeSetMaxNumSteps(cvode_mem, initialMaxSteps) != CV_SUCCESS) {
        throw std::runtime_error("CVodeSetMaxNumSteps failed");
    }
    if (opts.maxStep > 0.0) {
        flag = CVodeSetMaxStep(cvode_mem, opts.maxStep);
        if (flag != CV_SUCCESS) {
            throw std::runtime_error("CVodeSetMaxStep failed");
        }
    }

    constexpr std::size_t kMaxMethodOfStepsBreakpoints = 100000;
    double minimumDelay = std::numeric_limits<double>::infinity();
    for (const double delay : historyDelays_) {
        minimumDelay = std::min(minimumDelay, delay);
    }
    if (std::isfinite(minimumDelay)) {
        if (minimumDelay > 0.0 && opts.tEnd > opts.tStart &&
            (opts.tEnd - opts.tStart) / minimumDelay >
                static_cast<double>(kMaxMethodOfStepsBreakpoints)) {
            throw std::runtime_error(
                "DDE method-of-steps requires too many delay intervals (delay=" +
                std::to_string(minimumDelay) + " over span " +
                std::to_string(opts.tEnd - opts.tStart) + " exceeds limit " +
                std::to_string(kMaxMethodOfStepsBreakpoints) + ")");
        }
        const double stepLimit = opts.maxStep > 0.0
            ? std::min(opts.maxStep, minimumDelay) : minimumDelay;
        if (CVodeSetMaxStep(cvode_mem, stepLimit) != CV_SUCCESS) {
            throw std::runtime_error("CVodeSetMaxStep for delayed history failed");
        }
    }

    // Note: Perl's run_network does NOT enable stability limit detection.
    // Disabled for exact parity with Perl CVODE stepping behavior.
    // CVodeSetStabLimDet(cvode_mem, 1);

    // Linear solver setup (v7 API: SUNMatrix + SUNLinearSolver + CVodeSetLinearSolver)
    // Match BNG2 sparse semantics: dense direct solver by default (sparse=>0) at
    // any network size; iterative GMRES (SPGMR) only when sparse=>1 is requested.
    if (!useAdamsFallback) {
        const bool useAnalyticalJac = canUseAnalyticalOdeJacobian();
        const bool useIluPrec = canUseSparseIluPreconditioner();
        if (forceDense || !opts.sparse) {
            // Dense direct solver
            A = SUNDenseMatrix(static_cast<sunindextype>(nSpecies_),
                               static_cast<sunindextype>(nSpecies_), sunctx);
            if (A == nullptr) {
                throw std::runtime_error("SUNDenseMatrix failed");
            }
            LS = SUNLinSol_Dense(y, A, sunctx);
            if (LS == nullptr) {
                throw std::runtime_error("SUNLinSol_Dense failed");
            }
            flag = CVodeSetLinearSolver(cvode_mem, LS, A);
            if (flag != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetLinearSolver (dense) failed");
            }
            // For small smooth dense networks (< 100 species), keep CVODE's
            // default dense finite-difference Jacobian so BDF step-size
            // sequences stay tightly aligned with canonical BNG2 on sub-atol
            // transient species. Use the analytical dense Jacobian for larger
            // dense networks AND for conditional/piecewise functional rates
            // (if/min/max/abs/floor/ceil/rint) where finite-difference
            // perturbations can straddle a discontinuity and inject a huge
            // spurious Jacobian spike that stalls Newton convergence.
            const bool usePiecewiseDenseJac =
                algebraicResiduals_.empty() && ensureAnalyticalOdeDiffCache() &&
                diffCache_.odeHasConditional;
            if ((useAnalyticalJac && nSpecies_ >= 100) || usePiecewiseDenseJac) {
                flag = CVodeSetJacFn(cvode_mem, cvodeDenseJacWrapper);
                if (flag != CV_SUCCESS) {
                    throw std::runtime_error("CVodeSetJacFn (dense) failed");
                }
            }
        } else if (useIluPrec) {
            // ILU(0)-preconditioned GMRES; uses exact analytical Jv for pure
            // mass-action networks and CVODE's directional FD Jv when
            // functional rates are present.
            cvodePrepareIluPreconditioner();
            LS = SUNLinSol_SPGMR(y, SUN_PREC_LEFT, 30, sunctx);
            if (LS == nullptr) {
                throw std::runtime_error("SUNLinSol_SPGMR failed");
            }
            flag = CVodeSetLinearSolver(cvode_mem, LS, nullptr);
            if (flag != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetLinearSolver (GMRES) failed");
            }
            if (useAnalyticalJac) {
                flag = CVodeSetJacTimes(cvode_mem, nullptr, cvodeJacTimesWrapper);
                if (flag != CV_SUCCESS) {
                    throw std::runtime_error("CVodeSetJacTimes (GMRES) failed");
                }
            }
            flag = CVodeSetPreconditioner(cvode_mem, cvodePrecSetupWrapper,
                                          cvodePrecSolveWrapper);
            if (flag != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetPreconditioner (GMRES) failed");
            }
        } else {
            // GMRES iterative solver (fallback for delayed/DAE models)
            LS = SUNLinSol_SPGMR(y, SUN_PREC_NONE, 0, sunctx);
            if (LS == nullptr) {
                throw std::runtime_error("SUNLinSol_SPGMR failed");
            }
            flag = CVodeSetLinearSolver(cvode_mem, LS, nullptr);
            if (flag != CV_SUCCESS) {
                throw std::runtime_error("CVodeSetLinearSolver (GMRES) failed");
            }
        }
    }

    // Integration loop
    OdeResult result;
    result.timePoints.reserve(times.size());
    result.concentrations.reserve(times.size());

    double t = opts.tStart;
    if (!activeSimulationSession_ || activeSimulationSession_->history.empty() ||
        activeSimulationSession_->history.back().time < t) {
        std::vector<double> state(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            state[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
        }
        recordHistoryPoint(t, state);
    }

    std::size_t cvodeDiscontinuityCount = 0;
    const auto recordCvodeDiscontinuity = [&](double atTime) {
        if (!activeSimulationSession_ || !recordsHistory()) return;
        auto& discontinuities = activeSimulationSession_->discontinuities;
        const double discTol =
            64.0 * std::numeric_limits<double>::epsilon() *
            std::max(std::abs(atTime),
                     discontinuities.empty() ? 0.0 : std::abs(discontinuities.back()));
        if (discontinuities.empty() ||
            std::abs(discontinuities.back() - atTime) > discTol) {
            if (++cvodeDiscontinuityCount > kMaxMethodOfStepsBreakpoints) {
                throw std::runtime_error(
                    "DDE method-of-steps exceeded maximum discontinuity budget (" +
                    std::to_string(kMaxMethodOfStepsBreakpoints) + ")");
            }
            discontinuities.push_back(atTime);
        }
    };

    // Split at scheduled rate discontinuities (TFUN knots and clock comparison
    // knots, refreshed whenever an event mutates parameters) so CVODE never
    // steps across a whole narrow pulse.
    std::vector<double> stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
    std::size_t nextStepKnotIdx = 0;
    auto refreshCvodeStepKnots = [&]() {
        stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
        nextStepKnotIdx = 0;
    };
    const double stepKnotTol =
        64.0 * std::numeric_limits<double>::epsilon() *
        std::max(std::abs(opts.tStart), std::abs(opts.tEnd));

    // A strict trigger that starts with root exactly zero needs a right-limit
    // probe: CVODE cannot localize a crossing out of a root that starts at
    // zero, so the per-step poll would not run until the first requested output
    // step.  Take one probe step at a time so small that any state an event
    // would freeze is numerically negligible (1e-30 is far below any
    // comparison absolute tolerance, yet large enough that polynomial root
    // functions become positive).  The poll then fires the event at the
    // trigger's true rising edge, t_start+.
    bool forcedZeroRootFirstStep = false;
    bool justHitStateTfunRoot = false;
    double lastStateTfunReinitTime = -std::numeric_limits<double>::infinity();
    double lastClockSurfaceReinitTime = -std::numeric_limits<double>::infinity();
    double lastHillExhaustionReinitTime = -std::numeric_limits<double>::infinity();
    bool hasMutedClockSurface = false;
    double clockSurfaceMuteReleaseTime = -std::numeric_limits<double>::infinity();
    constexpr double kZeroRootProbeTime = 1e-30;
    for (std::size_t step = 0; step < times.size(); ++step) {
        const double tOut = times[step];
        bool hasPreStrictEventOutputState = false;
        std::vector<double> preStrictEventOutputState;

        if (tOut > t) {
            long int maxSteps = initialMaxSteps;
            bool bypassTightClamp = false;
            while (true) {
                // A queued event executes at its own instant, so the solver
                // stops there before the output grid continues.
                double target = tOut;
                if (hasMutedClockSurface &&
                    clockSurfaceMuteReleaseTime > t &&
                    clockSurfaceMuteReleaseTime < target) {
                    target = clockSurfaceMuteReleaseTime;
                }
                while (nextStepKnotIdx < stepKnots.size() &&
                       stepKnots[nextStepKnotIdx] <= t + stepKnotTol) {
                    ++nextStepKnotIdx;
                }
                if (nextStepKnotIdx < stepKnots.size() &&
                    stepKnots[nextStepKnotIdx] < target) {
                    target = stepKnots[nextStepKnotIdx];
                }
                for (const auto& clock : periodicEventClocks_) {
                    if (clock.next > t && clock.next < target) target = clock.next;
                }
                for (const auto& pending : pendingEvents_) {
                    if (pending.executionTime < target) target = pending.executionTime;
                }
                for (const double delay : historyDelays_) {
                    const double historyStart = activeSimulationSession_
                        ? activeSimulationSession_->startTime : opts.tStart;
                    const double elapsed = std::max(0.0, t - historyStart);
                    const double interval = std::floor(elapsed / delay) + 1.0;
                    const double breakpoint = historyStart + interval * delay;
                    const double delayTol =
                        256.0 * std::numeric_limits<double>::epsilon() *
                        std::max({std::abs(t), std::abs(breakpoint), delay});
                    if (breakpoint > t + delayTol && breakpoint < target) {
                        target = breakpoint;
                    }
                    if (activeSimulationSession_) {
                        for (const double discontinuity :
                             activeSimulationSession_->discontinuities) {
                            const double discSpanTol =
                                256.0 * std::numeric_limits<double>::epsilon() *
                                std::max({std::abs(t), std::abs(discontinuity), delay});
                            if (discontinuity > t + discSpanTol) continue;
                            const double lagged =
                                std::floor((t - discontinuity) / delay) + 1.0;
                            const double propagated = discontinuity + lagged * delay;
                            const double propTol =
                                256.0 * std::numeric_limits<double>::epsilon() *
                                std::max({std::abs(t), std::abs(propagated), delay});
                            if (propagated > t + propTol && propagated < target) {
                                target = propagated;
                            }
                        }
                    }
                }
                if (!bypassTightClamp && !stateTfunSortedKnots_.empty() && target > t) {
                    std::vector<double> curState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        curState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                    }
                    std::vector<double> curDeriv(nSpecies_);
                    derivs(t, curState.data(), curDeriv.data());
                    bool atStateTfunKnot = false;
                    target = capTargetForStateTfun(
                        t, target, curState, curDeriv, justHitStateTfunRoot,
                        atStateTfunKnot);
                    const double reinitTol =
                        256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(t));
                    if (atStateTfunKnot && t > opts.tStart && t < opts.tEnd &&
                        t > lastStateTfunReinitTime + reinitTol) {
                        if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                            throw std::runtime_error("tfun state knot CVodeReInit failed");
                        }
                        lastStateTfunReinitTime = t;
                    }
                }
                if (target < t) target = t;
                if (!bypassTightClamp && !forcedZeroRootFirstStep &&
                    t == opts.tStart && target > t) {
                    for (bool pending : zeroRootStrictGroups_) {
                        if (pending) {
                            const double probeStep = std::max(
                                kZeroRootProbeTime,
                                1024.0 * std::numeric_limits<double>::epsilon() *
                                    std::abs(t));
                            target = t + std::min(probeStep, target - t);
                            forcedZeroRootFirstStep = true;
                            break;
                        }
                    }
                }
                const double closeTol =
                    256.0 * std::numeric_limits<double>::epsilon() *
                    std::max(std::abs(t), std::abs(target));
                auto unmuteClockSurfacesIfDue = [&](double atTime, bool allowReinit) -> bool {
                    if (!hasMutedClockSurface ||
                        atTime < clockSurfaceMuteReleaseTime - closeTol) {
                        return false;
                    }
                    std::fill(clockSurfaceMuted_.begin(), clockSurfaceMuted_.end(), false);
                    hasMutedClockSurface = false;
                    clockSurfaceMuteReleaseTime = -std::numeric_limits<double>::infinity();
                    if (allowReinit && atTime < opts.tEnd) {
                        if (CVodeReInit(cvode_mem, atTime, y) != CV_SUCCESS) {
                            throw std::runtime_error("clock surface unmute CVodeReInit failed");
                        }
                        lastClockSurfaceReinitTime = atTime;
                        return true;
                    }
                    return false;
                };
                if (target <= t + closeTol) {
                    // Target is at or within machine-epsilon CV_TOO_CLOSE gap of t:
                    // execute any due events and consume step knots without invoking CVode.
                    const double previousT = t;
                    const std::size_t pendingBefore = pendingEvents_.size();
                    t = std::max(t, target);
                    const bool unmutedCloseClock = unmuteClockSurfacesIfDue(t, true);
                    std::vector<double> dueState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        dueState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                    }
                    queueDuePeriodicEventClocks(t, dueState);
                    std::vector<double> dueRates(nSpecies_);
                    if (!pendingEvents_.empty()) {
                        derivs(t, dueState.data(), dueRates.data());
                    }
                    if (applyDueEvents(t, dueState,
                                       pendingEvents_.empty() ? nullptr : &dueRates,
                                       &continuousSpecies_)) {
                        if (!pendingEvents_.empty() && t < opts.tEnd) {
                            std::vector<double> rightLimitRates(nSpecies_);
                            derivs(t, dueState.data(), rightLimitRates.data());
                            pruneNonPersistentAtRightLimit(t, dueState, rightLimitRates);
                        }
                        refreshLastRootValues(t, dueState);
                        for (std::size_t i = 0; i < nSpecies_; ++i) {
                            NV_Ith_S(y, i) = dueState[i] / cvodeStateScale_[i];
                        }
                        recordHistoryJump(t, dueState);
                        if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                            // The session releases the SUNDIALS handles.
                            throw std::runtime_error("bng3_events CVodeReInit failed");
                        }
                        refreshCvodeStepKnots();
                        bypassTightClamp = false;
                        continue;
                    }
                    bool reachedStepKnot = false;
                    while (nextStepKnotIdx < stepKnots.size() &&
                           stepKnots[nextStepKnotIdx] <= t + stepKnotTol) {
                        ++nextStepKnotIdx;
                        reachedStepKnot = true;
                    }
                    if (reachedStepKnot && t < opts.tEnd) {
                        if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                            throw std::runtime_error("scheduled step knot CVodeReInit failed");
                        }
                        if (recordsHistory()) {
                            std::vector<double> knotState(nSpecies_);
                            for (std::size_t i = 0; i < nSpecies_; ++i) {
                                knotState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                            }
                            recordHistoryPointAtDerivTime(
                                t, std::nextafter(t, opts.tEnd), knotState, true);
                        }
                        recordCvodeDiscontinuity(t);
                    }
                    if (t >= tOut - closeTol) {
                        break;
                    }
                    if (t > previousT || reachedStepKnot || unmutedCloseClock ||
                        pendingEvents_.size() != pendingBefore) {
                        bypassTightClamp = false;
                        continue;
                    }
                    if (!bypassTightClamp) {
                        bypassTightClamp = true;
                        continue;
                    }
                    throw std::runtime_error(
                        "CVODE failed to advance past stalled internal stop target");
                }
                sunrealtype internalTime = t;
                if (periodicEventClocks_.empty()) {
                    if (CVodeClearStopTime(cvode_mem) != CV_SUCCESS) {
                        throw std::runtime_error("CVodeClearStopTime failed");
                    }
                    if (CVodeGetCurrentTime(cvode_mem, &internalTime) != CV_SUCCESS) {
                        throw std::runtime_error("CVodeGetCurrentTime failed");
                    }
                    if (target < tOut - stepKnotTol || recordsHistory() ||
                        hasMutedClockSurface ||
                        nextStepKnotIdx < stepKnots.size() ||
                        hasPiecewiseUndefined_ ||
                        (!nativeEvents_.empty() && target >= opts.tEnd - stepKnotTol)) {
                        // CV_NORMAL may step past a returned output/root time.
                        // Never allow CVODE to step internally past a pending
                        // stop target, an upcoming tfun step discontinuity, or
                        // the closed horizon [tStart, tEnd] when events or
                        // partial piecewise expressions exist.
                        double stopAt = hasPiecewiseUndefined_ ? opts.tEnd : target;
                        if (target < tOut - stepKnotTol || recordsHistory() ||
                            hasMutedClockSurface) {
                            stopAt = target;
                        } else if (nextStepKnotIdx < stepKnots.size()) {
                            stopAt = stepKnots[nextStepKnotIdx];
                        }
                        if ((!nativeEvents_.empty() || hasPiecewiseUndefined_) &&
                            stopAt > opts.tEnd) {
                            stopAt = opts.tEnd;
                        }
                        if (stopAt > internalTime &&
                            CVodeSetStopTime(cvode_mem, stopAt) != CV_SUCCESS) {
                            throw std::runtime_error("CVodeSetStopTime failed");
                        }
                    }
                }
                // Method-of-steps needs every accepted solver state in the
                // history. Keep CV_NORMAL for ordinary simulations so this
                // feature does not change their established CVODE path.
                clearSolverCallbackException();
                if (!periodicEventClocks_.empty()) {
                    // The clock proof establishes zero continuous dynamics
                    // and known crossing instants for every remaining root.
                    // Propagation between instants is the identity, including
                    // adjacent floating-point times too close for CVODE to
                    // take an initial step. No future event is brought forward.
                    t = target;
                    flag = CV_SUCCESS;
                } else {
                    flag = CVode(
                        cvode_mem, target, y, &t,
                        (recordsHistory() && target > internalTime) ? CV_ONE_STEP
                                                                    : CV_NORMAL);
                    rethrowSolverCallbackException();
                    if ((flag == CV_TSTOP_RETURN ||
                         (flag == CV_SUCCESS && !recordsHistory())) &&
                        std::abs(t - target) <= closeTol && t < target) {
                        t = target;
                    }
                }
                bypassTightClamp = false;
                justHitStateTfunRoot = false;

                // A strict trigger whose root was exactly zero at t_start
                // has no sign change for CVODE to localize. Poll those groups
                // after the accepted step: once the root is positive, the
                // trigger has risen and the group fires at this instant.
                // CV_TSTOP_RETURN is the flag produced by the forced probe
                // step; include it so the zero-root poll sees that result.
                if (flag == CV_SUCCESS || flag == CV_ROOT_RETURN ||
                    flag == CV_TSTOP_RETURN) {
                    std::vector<double> pollState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        pollState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                    }
                    for (std::size_t groupIndex = 0;
                         groupIndex < nativeEventGroups_.size(); ++groupIndex) {
                        if (!zeroRootStrictGroups_[groupIndex]) continue;
                        if (eventRootValue(nativeEventGroups_[groupIndex].trigger,
                                           t, pollState.data()) <= 0.0) continue;
                        // CVODE may have localized the same rising edge and
                        // queued this group already.  An initially-zero
                        // strict trigger must fire once, not once per path.
                        bool alreadyRose = false;
                        for (const auto eventIndex :
                             nativeEventGroups_[groupIndex].events) {
                            if (triggerRoseAt_[eventIndex] >= opts.tStart) {
                                alreadyRose = true;
                                break;
                            }
                        }
                        if (alreadyRose) {
                            zeroRootStrictGroups_[groupIndex] = false;
                            continue;
                        }
                        queueTriggeredGroup(groupIndex, t, pollState);
                        zeroRootStrictGroups_[groupIndex] = false;
                    }
                }
                if (flag == CV_ROOT_RETURN) {
                    // CVodeGetRootInfo writes one entry per registered root
                    // function, not a single root index. Keep the buffer sized
                    // to the total roots passed to CVodeRootInit above.
                    std::vector<int> rootsFound(totalRootCount);
                    if (CVodeGetRootInfo(cvode_mem, rootsFound.data()) != CV_SUCCESS) {
                        throw std::runtime_error("bng3_events CVodeGetRootInfo failed");
                    }
                    bool anyRisingRoot = false;
                    bool anyFallingRoot = false;
                    for (std::size_t r = 0; r < eventRootCount; ++r) {
                        if (rootsFound[r] > 0) anyRisingRoot = true;
                        else if (rootsFound[r] < 0) anyFallingRoot = true;
                    }
                    bool anyStateTfunRoot = false;
                    for (std::size_t r = eventRootCount; r < stateTfunRootEnd; ++r) {
                        if (rootsFound[r] != 0) {
                            anyStateTfunRoot = true;
                            break;
                        }
                    }
                    bool anyClockSurfaceRoot = false;
                    for (std::size_t r = stateTfunRootEnd; r < clockSurfaceRootEnd; ++r) {
                        if (rootsFound[r] != 0) {
                            anyClockSurfaceRoot = true;
                            break;
                        }
                    }
                    bool anyHillExhaustionRoot = false;
                    for (std::size_t r = clockSurfaceRootEnd; r < totalRootCount; ++r) {
                        const std::size_t sp =
                            hillSubstrateSpeciesRoots_[r - clockSurfaceRootEnd];
                        if (rootsFound[r] < 0) {
                            NV_Ith_S(y, sp) = 0.0;
                            if (sp < hillSubstrateExhausted_.size()) {
                                hillSubstrateExhausted_[sp] = true;
                            }
                            anyHillExhaustionRoot = true;
                        } else if (rootsFound[r] > 0 &&
                                   sp < hillSubstrateExhausted_.size() &&
                                   hillSubstrateExhausted_[sp]) {
                            hillSubstrateExhausted_[sp] = false;
                            anyHillExhaustionRoot = true;
                        }
                    }
                    bool didReinit = false;
                    const bool unmutedAtRoot = unmuteClockSurfacesIfDue(t, false);
                    if (anyRisingRoot || anyFallingRoot) {
                        std::vector<double> state(nSpecies_);
                        for (std::size_t i = 0; i < nSpecies_; ++i) state[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                        recordHistoryPoint(t, state);
                        std::vector<double> derivatives(nSpecies_);
                        derivs(t, state.data(), derivatives.data());
                        const bool atEndOfHorizon = t >= opts.tEnd - endEps;
                        // Cancel any pending non-persistent events whose trigger
                        // just crossed downward (SBML L3V2 Core §4.12.2).
                        std::set<std::size_t> fallingGroups;
                        if (anyFallingRoot) {
                            std::unordered_set<std::size_t> fallingEvents;
                            for (std::size_t rootIndex = 0; rootIndex < eventRootCount; ++rootIndex) {
                                if (rootsFound[rootIndex] < 0) {
                                    const auto group = nativeEventRoots_[rootIndex].first;
                                    fallingGroups.insert(group);
                                    for (const auto evIdx : nativeEventGroups_[group].events) {
                                        if (!nativeEvents_[evIdx].persistent) {
                                            fallingEvents.insert(evIdx);
                                        }
                                    }
                                }
                            }
                            const double cancelTol =
                                periodicEventClocks_.empty() ? 1e-12 : 0.0;
                            if (!fallingEvents.empty()) {
                                pendingEvents_.erase(
                                    std::remove_if(
                                        pendingEvents_.begin(), pendingEvents_.end(),
                                        [&](const PendingEvent& pending) {
                                            if (fallingEvents.count(pending.event) == 0) {
                                                return false;
                                            }
                                            return pending.executionTime > t + cancelTol ||
                                                   !triggerHolds(
                                                       nativeEvents_[pending.event].trigger,
                                                       t, state.data());
                                        }),
                                    pendingEvents_.end());
                            }
                            pruneNonPersistentEvents(t, state, false, &derivatives,
                                                     &continuousSpecies_);
                        }
                        std::set<std::size_t> risingGroups;
                        for (std::size_t rootIndex = 0; rootIndex < eventRootCount; ++rootIndex) {
                            if (rootsFound[rootIndex] <= 0) continue;
                            const auto group = nativeEventRoots_[rootIndex].first;
                            if (risingGroups.count(group)) continue;
                            // This group's rising edge was localized by CVODE;
                            // the initially-zero strict-trigger poll must not
                            // queue it a second time on a later accepted step.
                            if (group < zeroRootStrictGroups_.size()) {
                                zeroRootStrictGroups_[group] = false;
                            }
                            // A conjunction rises only when every surface holds.
                            // At this root, the selected surface is exactly zero;
                            // its positive direction makes it conceptually true.
                            // At the closed horizon endpoint t_end, a strict
                            // trigger that is just reaching equality does not
                            // hold on [t_start, t_end].
                            bool conjunctionHolds = true;
                            const auto* risingConjunct = nativeEventRoots_[rootIndex].second;
                            if (atEndOfHorizon &&
                                (risingConjunct->name() == "<" ||
                                 risingConjunct->name() == ">")) {
                                conjunctionHolds = false;
                            }
                            for (const auto* conjunct : triggerConjuncts(
                                     nativeEventGroups_[group].trigger)) {
                                if (!conjunctionHolds) break;
                                // CVODE reported this conjunct's root with an
                                // increasing direction, so it is rising here even
                                // where its slope has no analytic form (a user
                                // function or delay() side has no derivative in
                                // eventSideDerivative).
                                if (conjunct == risingConjunct) continue;
                                if (discreteEventConjuncts_.count(conjunct)) {
                                    // Piecewise constant: it holds or it does not;
                                    // a zero slope says nothing about tangency.
                                    if (!triggerHolds(*conjunct, t, state.data())) {
                                        conjunctionHolds = false;
                                        break;
                                    }
                                    continue;
                                }
                                const double value = eventRootValue(*conjunct, t, state.data());
                                const double tolerance =
                                    conjunctRootTol(*conjunct, t, state.data(), derivatives);
                                if (atEndOfHorizon &&
                                    (conjunct->name() == "<" || conjunct->name() == ">") &&
                                    value <= tolerance) {
                                    conjunctionHolds = false;
                                    break;
                                }
                                if (value < -tolerance ||
                                    (std::abs(value) <= tolerance &&
                                     eventRootDerivative(*conjunct, t, state.data(),
                                                         derivatives) <= 0.0)) {
                                    conjunctionHolds = false;
                                    break;
                                }
                            }
                            if (conjunctionHolds) {
                                bool alreadyFiredAtSameRoot = false;
                                const double prevRoot = lastRootValues_[group];
                                const double timeScale = std::max(horizonSpan, std::abs(t));
                                const double rootTimeTol =
                                    rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
                                const double prevTol = std::max(
                                    triggerRootTol(nativeEventGroups_[group].trigger, t,
                                                   state.data(), derivatives),
                                    rootRelTol * std::abs(prevRoot));
                                if (prevRoot >= -prevTol) {
                                    for (const auto evIdx : nativeEventGroups_[group].events) {
                                        if (triggerRoseAt_[evIdx] >= opts.tStart &&
                                            std::abs(t - triggerRoseAt_[evIdx]) <= rootTimeTol) {
                                            alreadyFiredAtSameRoot = true;
                                            break;
                                        }
                                    }
                                }
                                if (group < zeroRootStrictGroups_.size()) {
                                    zeroRootStrictGroups_[group] = false;
                                }
                                risingGroups.insert(group);
                                if (!alreadyFiredAtSameRoot) {
                                    queueTriggeredGroup(group, t, state);
                                }
                            }
                        }
                        // Another group may have crossed in the same step:
                        // the solver reports one crossing per step, so the
                        // other groups are compared against the value their
                        // root function had at the last instant the events
                        // were processed.
                        for (std::size_t other = 0; other < nativeEventGroups_.size(); ++other) {
                            if (risingGroups.count(other) || fallingGroups.count(other)) continue;
                            const double value = eventRootValue(
                                nativeEventGroups_[other].trigger, t, state.data());
                            const double previous = lastRootValues_[other];
                            double activeScale = 0.0;
                            double activeDeriv = 0.0;
                            const double baseTol = triggerRootTol(
                                nativeEventGroups_[other].trigger, t, state.data(),
                                derivatives, &activeScale, &activeDeriv);
                            const double timeScale = std::max(horizonSpan, std::abs(t));
                            const double rootTimeTol =
                                rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
                            const double valueTol =
                                std::max(baseTol, rootRelTol * std::abs(previous));
                            const double prevTol = std::max(
                                rootRelTol * std::abs(previous),
                                1000.0 * std::numeric_limits<double>::epsilon() *
                                    std::max(activeScale,
                                             std::abs(activeDeriv) *
                                                 (timeScale > 0.0 ? timeScale : 1.0)));
                            bool alreadyFiredAtSameRoot = false;
                            if (previous >= -valueTol) {
                                for (const auto evIdx : nativeEventGroups_[other].events) {
                                    if (triggerRoseAt_[evIdx] >= opts.tStart &&
                                        std::abs(t - triggerRoseAt_[evIdx]) <= rootTimeTol) {
                                        alreadyFiredAtSameRoot = true;
                                        break;
                                    }
                                }
                            }
                            bool crossed = false;
                            if (!alreadyFiredAtSameRoot) {
                                if (value > valueTol) {
                                    crossed = previous <= -prevTol;
                                } else if (value < -valueTol) {
                                    crossed = false;
                                } else {
                                    // The group is at its root, where the sign of
                                    // the root function is the interpolation error.
                                    // Require the root to have been strictly below
                                    // threshold before this step so triggers that
                                    // already held or already fired cannot
                                    // spuriously fire on an unrelated root return.
                                    crossed = previous <= -prevTol &&
                                        triggerCrossedAtRoot(
                                            nativeEventGroups_[other].trigger, t,
                                            state.data(), derivatives, atEndOfHorizon);
                                }
                            }
                            if (crossed) {
                                if (other < zeroRootStrictGroups_.size()) {
                                    zeroRootStrictGroups_[other] = false;
                                }
                                queueTriggeredGroup(other, t, state);
                            }
                        }
                        // The trigger just became true, so the events that
                        // execute at this instant run now.  A delayed event
                        // waits in the queue until its delay has elapsed.
                        // If a strict inequality (< or >) crosses its zero
                        // surface right at the requested output time tOut, the
                        // strict trigger is still false at t = tOut and fires
                        // at t = tOut+ (SBML L3V2 Core §4.12.2), so preserve
                        // the pre-event state for the tOut output sample while
                        // advancing the solver from the post-event state.
                        bool capturePreStrictOutput = false;
                        if (t >= tOut - closeTol && !pendingEvents_.empty()) {
                            const double dueTol =
                                1e-12 * std::max(1.0, std::abs(t));
                            bool sawDue = false;
                            bool allDueStrictAtRoot = true;
                            for (const auto& pending : pendingEvents_) {
                                if (pending.executionTime > t + dueTol) continue;
                                sawDue = true;
                                if (std::abs(triggerRoseAt_[pending.event] - t) > closeTol) {
                                    allDueStrictAtRoot = false;
                                    break;
                                }
                                bool hasStrictAtRoot = false;
                                for (const auto* conjunct :
                                     triggerConjuncts(nativeEvents_[pending.event].trigger)) {
                                    if (conjunct->name() == "<" || conjunct->name() == ">") {
                                        const double val = eventRootValue(
                                            *conjunct, t, state.data());
                                        const double tol = conjunctRootTol(
                                            *conjunct, t, state.data(), derivatives);
                                        if (std::abs(val) <= tol) {
                                            hasStrictAtRoot = true;
                                            break;
                                        }
                                    }
                                }
                                if (!hasStrictAtRoot) {
                                    allDueStrictAtRoot = false;
                                    break;
                                }
                            }
                            capturePreStrictOutput = sawDue && allDueStrictAtRoot;
                        }
                        const std::vector<double> preEventState =
                            capturePreStrictOutput ? state : std::vector<double>{};
                        if (applyDueEvents(t, state, &derivatives,
                                           &continuousSpecies_)) {
                            if (capturePreStrictOutput && !hasPreStrictEventOutputState) {
                                preStrictEventOutputState = preEventState;
                                hasPreStrictEventOutputState = true;
                            }
                            if (!pendingEvents_.empty() && t < opts.tEnd) {
                                std::vector<double> rightLimitRates(nSpecies_);
                                derivs(t, state.data(), rightLimitRates.data());
                                pruneNonPersistentAtRightLimit(t, state, rightLimitRates);
                            }
                            for (std::size_t i = 0; i < nSpecies_; ++i) NV_Ith_S(y, i) = state[i] / cvodeStateScale_[i];
                            recordHistoryJump(t, state);
                            if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                throw std::runtime_error("bng3_events CVodeReInit failed");
                            }
                            refreshCvodeStepKnots();
                            didReinit = true;
                        }
                        // Refresh lastRootValues_ AFTER applyDueEvents so any
                        // state change from discrete assignments or cascades
                        // is reflected and previously triggered events cannot
                        // spuriously re-fire on a later unrelated root return.
                        refreshLastRootValues(t, state);
                    }
                    if (anyStateTfunRoot) {
                        justHitStateTfunRoot = true;
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(t));
                        if (!didReinit && t < opts.tEnd &&
                            t > lastStateTfunReinitTime + reinitTol) {
                            if (recordsHistory()) {
                                std::vector<double> knotState(nSpecies_);
                                for (std::size_t i = 0; i < nSpecies_; ++i) {
                                    knotState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                                }
                                const double prevHistTime =
                                    (activeSimulationSession_ &&
                                     !activeSimulationSession_->history.empty())
                                        ? activeSimulationSession_->history.back().time
                                        : opts.tStart;
                                recordHistoryPointAtDerivTime(
                                    t,
                                    t > prevHistTime ? std::nextafter(t, prevHistTime) : t,
                                    knotState, false);
                                recordHistoryPointAtDerivTime(
                                    t, std::nextafter(t, opts.tEnd), knotState, true);
                            }
                            if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                throw std::runtime_error("tfun state knot CVodeReInit failed");
                            }
                            didReinit = true;
                            lastStateTfunReinitTime = t;
                            recordCvodeDiscontinuity(t);
                        }
                    }
                    if (anyClockSurfaceRoot) {
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(t));
                        if (!didReinit && t < opts.tEnd) {
                            if (t > lastClockSurfaceReinitTime + reinitTol) {
                                if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                    throw std::runtime_error("clock surface CVodeReInit failed");
                                }
                                didReinit = true;
                                lastClockSurfaceReinitTime = t;
                                recordCvodeDiscontinuity(t);
                            } else {
                                // A clock-comparison surface fired again within
                                // reinitTol (e.g., sitting on a zero/ULP plateau).
                                // Skipping CVodeReInit would leave cv_irfnd=1 so
                                // cvRcheck2 aborts with CLOSERT (CV_ILL_INPUT -22).
                                // Temporarily mute only the firing surface(s) across
                                // a tiny release window and reinitialize so CVODE
                                // advances cleanly, then re-arm immediately after.
                                for (std::size_t r = stateTfunRootEnd; r < clockSurfaceRootEnd; ++r) {
                                    if (rootsFound[r] != 0) {
                                        clockSurfaceMuted_[r - stateTfunRootEnd] = true;
                                        hasMutedClockSurface = true;
                                    }
                                }
                                clockSurfaceMuteReleaseTime = std::min(
                                    opts.tEnd,
                                    std::max(clockSurfaceMuteReleaseTime, t + 4.0 * reinitTol));
                                if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                    throw std::runtime_error(
                                        "clock surface close-root CVodeReInit failed");
                                }
                                didReinit = true;
                            }
                        }
                    }
                    if (anyHillExhaustionRoot) {
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(t));
                        if (!didReinit && t < opts.tEnd &&
                            t > lastHillExhaustionReinitTime + reinitTol) {
                            if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                throw std::runtime_error("Hill exhaustion CVodeReInit failed");
                            }
                            didReinit = true;
                            lastHillExhaustionReinitTime = t;
                            recordCvodeDiscontinuity(t);
                        }
                    }
                    if (!didReinit && t < opts.tEnd) {
                        bool needZeroPlateauReinit = unmutedAtRoot;
                        if (!needZeroPlateauReinit) {
                            std::vector<double> rootsAtT(totalRootCount, 1.0);
                            cvodeEventRoots(t, NV_DATA_S(y), rootsAtT.data());
                            for (std::size_t r = 0; r < totalRootCount; ++r) {
                                if (rootsAtT[r] == 0.0) {
                                    needZeroPlateauReinit = true;
                                    break;
                                }
                            }
                        }
                        if (needZeroPlateauReinit) {
                            if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                throw std::runtime_error("zero-root plateau CVodeReInit failed");
                            }
                            didReinit = true;
                        }
                    }
                    if (t >= tOut) break;
                    continue;
                }
                if (flag == CV_SUCCESS || flag == CV_TSTOP_RETURN) {
                    const bool unmutedAtStep = unmuteClockSurfacesIfDue(t, true);
                    if (unmutedAtStep && t < tOut - closeTol) {
                        continue;
                    }
                    // Execute the queued events whose delay has elapsed before
                    // the trajectory continues.
                    std::vector<double> dueState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        dueState[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
                    }
                    if (hillExhaustionModeActive_) {
                        bool hillModeChanged = false;
                        const double probeT =
                            (t < opts.tEnd) ? std::nextafter(t, opts.tEnd) : t;
                        for (const std::size_t sp : hillSubstrateSpeciesRoots_) {
                            if (!hillSubstrateExhausted_[sp] && NV_Ith_S(y, sp) <= 0.0) {
                                NV_Ith_S(y, sp) = 0.0;
                                dueState[sp] = 0.0;
                                std::vector<double> probeDerivs(nSpecies_, 0.0);
                                derivs(probeT, dueState.data(), probeDerivs.data());
                                if (probeDerivs[sp] <= 0.0) {
                                    hillSubstrateExhausted_[sp] = true;
                                    hillModeChanged = true;
                                }
                            } else if (hillSubstrateExhausted_[sp]) {
                                if (NV_Ith_S(y, sp) > 0.0) {
                                    hillSubstrateExhausted_[sp] = false;
                                    hillModeChanged = true;
                                } else if (t < opts.tEnd) {
                                    hillSubstrateExhausted_[sp] = false;
                                    std::vector<double> probeDerivs(nSpecies_, 0.0);
                                    derivs(probeT, dueState.data(), probeDerivs.data());
                                    if (probeDerivs[sp] > 0.0) {
                                        hillModeChanged = true;
                                    } else {
                                        hillSubstrateExhausted_[sp] = true;
                                    }
                                }
                            }
                        }
                        if (hillModeChanged && t < opts.tEnd) {
                            if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                                throw std::runtime_error("Hill mode switch CVodeReInit failed");
                            }
                        }
                    }
                    const bool atScheduledStepKnot =
                        nextStepKnotIdx < stepKnots.size() &&
                        stepKnots[nextStepKnotIdx] <= t + stepKnotTol;
                    if (atScheduledStepKnot && recordsHistory()) {
                        const double prevHistTime =
                            (activeSimulationSession_ &&
                             !activeSimulationSession_->history.empty())
                                ? activeSimulationSession_->history.back().time
                                : opts.tStart;
                        recordHistoryPointAtDerivTime(
                            t,
                            t > prevHistTime ? std::nextafter(t, prevHistTime) : t,
                            dueState, false);
                    } else {
                        recordHistoryPoint(t, dueState);
                    }
                    std::vector<double> dueRates(nSpecies_);
                    if (!pendingEvents_.empty()) {
                        derivs(t, dueState.data(), dueRates.data());
                        pruneNonPersistentEvents(t, dueState, false, &dueRates,
                                                 &continuousSpecies_);
                    }
                    queueDuePeriodicEventClocks(t, dueState);
                    if (!pendingEvents_.empty() && dueRates.empty()) {
                        derivs(t, dueState.data(), dueRates.data());
                    }
                    if (applyDueEvents(t, dueState,
                                       pendingEvents_.empty() ? nullptr : &dueRates,
                                       &continuousSpecies_)) {
                        if (!pendingEvents_.empty() && t < opts.tEnd) {
                            std::vector<double> rightLimitRates(nSpecies_);
                            derivs(t, dueState.data(), rightLimitRates.data());
                            pruneNonPersistentAtRightLimit(t, dueState, rightLimitRates);
                        }
                        refreshLastRootValues(t, dueState);
                        for (std::size_t i = 0; i < nSpecies_; ++i) {
                            NV_Ith_S(y, i) = dueState[i] / cvodeStateScale_[i];
                        }
                        recordHistoryJump(t, dueState);
                        if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                            // The session releases the SUNDIALS handles.
                            throw std::runtime_error("bng3_events CVodeReInit failed");
                        }
                        refreshCvodeStepKnots();
                        continue;
                    }
                    bool reachedStepKnot = false;
                    while (nextStepKnotIdx < stepKnots.size() &&
                           stepKnots[nextStepKnotIdx] <= t + stepKnotTol) {
                        ++nextStepKnotIdx;
                        reachedStepKnot = true;
                    }
                    if (reachedStepKnot && t < opts.tEnd) {
                        if (CVodeReInit(cvode_mem, t, y) != CV_SUCCESS) {
                            throw std::runtime_error("scheduled step knot CVodeReInit failed");
                        }
                        if (recordsHistory()) {
                            recordHistoryPointAtDerivTime(
                                t, std::nextafter(t, opts.tEnd), dueState, true);
                        }
                        recordCvodeDiscontinuity(t);
                    }
                    const double targetTol = periodicEventClocks_.empty() ? closeTol : 0.0;
                    if (t < target - targetTol) continue;
                    const double outTol = periodicEventClocks_.empty()
                        ? (256.0 * std::numeric_limits<double>::epsilon() *
                           std::max(std::abs(target), std::abs(tOut)))
                        : 0.0;
                    if (target < tOut - outTol) {
                        // A method-of-steps kink (including a sum-generated
                        // breakpoint) becomes a source discontinuity for each
                        // other delay in the model.
                        recordCvodeDiscontinuity(t);
                        continue;
                    }
                    break;
                } else if (flag == CV_TOO_MUCH_WORK) {
                    // Auto-increase max steps up to maxInternalSteps when using
                    // the default budget, or stop at the explicit max_num_steps
                    // budget once reached.
                    if (maxSteps >= maxInternalSteps) {
                        throw std::runtime_error(
                            "CVODE failed with flag " + std::to_string(flag) +
                            " after reaching the internal step budget");
                    }
                    maxSteps = (maxSteps > maxInternalSteps / 2)
                        ? maxInternalSteps
                        : (maxSteps * 2);
                    CVodeSetMaxNumSteps(cvode_mem, maxSteps);
                    continue;
                } else {
                    throw std::runtime_error("CVODE failed with flag " + std::to_string(flag));
                }
            }
            t = tOut;
        }

        // Save current state
        result.timePoints.push_back(tOut);
        std::vector<double> conc(nSpecies_);
        if (step == 0 && tOut == opts.tStart) {
            conc = tStartOutputState;
        } else if (hasPreStrictEventOutputState) {
            conc = preStrictEventOutputState;
        } else {
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                conc[i] = NV_Ith_S(y, i) * cvodeStateScale_[i];
            }
        }
        result.concentrations.push_back(conc);

        // Check product concentration scale (warn if exceeded)
        if (opts.checkProductScale > 0.0 && step > 0) {
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                if (conc[i] > opts.checkProductScale) {
                    std::cerr << "[bng_cpp] WARNING: species " << (i + 1)
                              << " concentration (" << conc[i]
                              << ") exceeds check_product_scale threshold ("
                              << opts.checkProductScale << ") at t=" << tOut << "\n";
                    break;
                }
            }
        }

        if (tOut > opts.tStart && steadyStateReached(opts, tOut, conc)) {
            result.stoppedByCondition = true;
            result.truncationReason = "steady_state";
            break;
        }
        if (stopIfExpr.has_value()) {
            if (tOut == opts.tStart) {
                if (stopAtInitial) {
                    result.stoppedByCondition = true;
                    result.truncationReason = "stop_if";
                    break;
                }
            } else if (stopConditionMet(*stopIfExpr, tOut, conc)) {
                result.stoppedByCondition = true;
                result.truncationReason = "stop_if";
                break;
            }
        }
    }

    // Compute observables for each time point
    result.observables.resize(result.timePoints.size());
    result.functions.resize(result.timePoints.size());
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        const auto* paramsOverride =
            (step == 0 && result.timePoints[step] == opts.tStart &&
             !tStartOutputParameters.empty())
                ? &tStartOutputParameters
                : nullptr;
        updateFunctions(result.observables[step], result.timePoints[step], result.functions[step],
                        &result.concentrations[step], paramsOverride);
    }
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();

    // Optional solver profile for bench/ode_large_bench.py: one stderr line
    // with CVODE's own counters (steps, RHS evals, Jacobian evals, linear
    // work). Off unless BNG3_CVODE_STATS is set; the default path only pays
    // one getenv per integration.
    if (std::getenv("BNG3_CVODE_STATS") != nullptr) {
        long int nsteps = 0, nfevals = 0, njevals = 0, nsetups = 0;
        long int netfails = 0, nni = 0, nnf = 0, nliters = 0, nlnfails = 0;
        long int nfeDQ = 0;
        CVodeGetNumSteps(cvode_mem, &nsteps);
        CVodeGetNumRhsEvals(cvode_mem, &nfevals);
        if (!useAdamsFallback) {
            CVodeGetNumJacEvals(cvode_mem, &njevals);
            CVodeGetNumLinSolvSetups(cvode_mem, &nsetups);
            CVodeGetNumLinIters(cvode_mem, &nliters);
            CVodeGetNumLinConvFails(cvode_mem, &nlnfails);
        }
        nfeDQ = 0;  // Not available in SUNDIALS 7.6.0
        CVodeGetNumErrTestFails(cvode_mem, &netfails);
        CVodeGetNumNonlinSolvIters(cvode_mem, &nni);
        CVodeGetNumNonlinSolvConvFails(cvode_mem, &nnf);
        std::cerr << "BNG3_CVODE_STATS {\"lmm\": \""
                  << (useAdamsFallback ? "Adams" : "BDF")
                  << "\", \"steps\": " << nsteps
                  << ", \"rhs_evals\": " << nfevals
                  << ", \"jac_evals\": " << njevals
                  << ", \"jac_rhs_evals\": " << nfeDQ
                  << ", \"lin_setups\": " << nsetups
                  << ", \"err_test_fails\": " << netfails
                  << ", \"nonlin_iters\": " << nni
                  << ", \"nonlin_conv_fails\": " << nnf
                  << ", \"lin_iters\": " << nliters
                  << ", \"lin_conv_fails\": " << nlnfails
                  << ", \"n_species\": " << nSpecies_ << "}\n";
    }

    // Cleanup (v7: also free linear solver, matrix, and context) happens
    // when ``session`` goes out of scope, after the result is returned.
    return result;
}

OdeResult OdeIntegrator::integrateIda(const OdeOptions& opts, bool forceDense) {
#ifdef BNG3_HOSTED_PROFILE
    (void)opts;
    (void)forceDense;
    throw std::runtime_error(
        "Unsupported in hosted profile: IDA DAE solver is not enabled");
#else
    if (hasPositiveExpressionDelay_ || !historyDelays_.empty()) {
        throw std::runtime_error(
            "DAE integration with delayed expressions is not supported");
    }
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);
    pendingEvents_.clear();
    if (opts.continueSimulation && activeSimulationSession_) {
        for (const auto& pending : activeSimulationSession_->pendingNativeEvents) {
            pendingEvents_.push_back({pending.event, pending.executionTime,
                                      pending.values});
        }
        triggerRoseAt_ = activeSimulationSession_->eventTriggerRoseAt;
    }
    if (!opts.continueSimulation || triggerRoseAt_.size() != nativeEvents_.size()) {
        triggerRoseAt_.assign(nativeEvents_.size(),
                              -std::numeric_limits<double>::infinity());
    }

    std::vector<double> initialState(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        initialState[i] = activeSimulationSession_ &&
                activeSimulationSession_->state.size() == nSpecies_
            ? activeSimulationSession_->state[i]
            : network_.species.get(i).getAmount();
    }
    const double algebraicTol = opts.atol > 0.0
        ? opts.atol
        : 32.0 * std::numeric_limits<double>::epsilon();
    correctAlgebraicState(initialState, opts.tStart, algebraicTol);
    const auto refreshLastRootValues = [&](double atTime, const std::vector<double>& atState) {
        if (lastRootValues_.size() != nativeEventGroups_.size()) {
            lastRootValues_.resize(nativeEventGroups_.size(), 0.0);
        }
        for (std::size_t g = 0; g < nativeEventGroups_.size(); ++g) {
            lastRootValues_[g] = eventRootValue(
                nativeEventGroups_[g].trigger, atTime, atState.data());
        }
    };
    std::vector<bool> idaContinuousSpecies = continuousSpecies_;
    if (idaContinuousSpecies.size() < nSpecies_) {
        idaContinuousSpecies.resize(nSpecies_, false);
    }
    for (const auto index : algebraicSpeciesIndices_) {
        if (index < idaContinuousSpecies.size()) {
            idaContinuousSpecies[index] = true;
        }
    }
    const double horizonSpan = std::abs(opts.tEnd - opts.tStart);
    const double rootRelTol = std::max(
        1000.0 * std::numeric_limits<double>::epsilon(),
        std::min(1e-9, 10.0 * opts.rtol));
    const auto conjunctRootTol = [&](const ast::Expression& conjunct,
                                     double atTime,
                                     const double* atState,
                                     const std::vector<double>& derivatives) -> double {
        const double timeScale = std::max(horizonSpan, std::abs(atTime));
        const double rootTimeTol = rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
        const double cderiv = eventRootDerivative(conjunct, atTime, atState, derivatives);
        const double operandScale = eventRootScale(conjunct, atTime, atState);
        return std::max(std::abs(cderiv) * rootTimeTol, rootRelTol * operandScale);
    };
    const auto triggerRootTol = [&](const ast::Expression& trigger,
                                    double atTime,
                                    const double* atState,
                                    const std::vector<double>& derivatives,
                                    double* outActiveScale = nullptr,
                                    double* outActiveDeriv = nullptr) -> double {
        const auto conjuncts = triggerConjuncts(trigger);
        double smallest = std::numeric_limits<double>::infinity();
        const ast::Expression* active = conjuncts.front();
        for (const auto* conjunct : conjuncts) {
            const double v = eventRootValue(*conjunct, atTime, atState);
            if (v < smallest) {
                smallest = v;
                active = conjunct;
            }
        }
        const double timeScale = std::max(horizonSpan, std::abs(atTime));
        const double rootTimeTol = rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
        const double deriv = eventRootDerivative(*active, atTime, atState, derivatives);
        const double scale = eventRootScale(*active, atTime, atState);
        if (outActiveScale) *outActiveScale = scale;
        if (outActiveDeriv) *outActiveDeriv = deriv;
        return std::max(std::abs(deriv) * rootTimeTol, rootRelTol * scale);
    };
    const auto triggerCrossedAtRoot = [&](const ast::Expression& trigger,
                                          double atTime,
                                          const double* atState,
                                          const std::vector<double>& derivatives,
                                          bool atEndOfHorizon) -> bool {
        bool hasRisingConjunct = false;
        for (const auto* conjunct : triggerConjuncts(trigger)) {
            if (discreteEventConjuncts_.count(conjunct)) {
                if (!triggerHolds(*conjunct, atTime, atState)) return false;
                continue;
            }
            const double cval = eventRootValue(*conjunct, atTime, atState);
            const double ctol = conjunctRootTol(*conjunct, atTime, atState, derivatives);
            if (cval < -ctol) return false;
            if (std::abs(cval) <= ctol) {
                if (atEndOfHorizon &&
                    (conjunct->name() == "<" || conjunct->name() == ">")) {
                    return false;
                }
                if (eventRootDerivative(*conjunct, atTime, atState, derivatives) <= 0.0) {
                    return false;
                }
                hasRisingConjunct = true;
            }
        }
        return hasRisingConjunct;
    };
    const double endEps = std::min(
        1e-3 * horizonSpan,
        256.0 * std::numeric_limits<double>::epsilon() *
            std::max(1.0, std::abs(opts.tEnd)));
    lastRootValues_.clear();
    zeroRootStrictGroups_.assign(nativeEventGroups_.size(), false);
    for (std::size_t groupIndex = 0; groupIndex < nativeEventGroups_.size();
         ++groupIndex) {
        const auto& group = nativeEventGroups_[groupIndex];
        const double initialRoot =
            eventRootValue(group.trigger, opts.tStart, initialState.data());
        lastRootValues_.push_back(initialRoot);
        zeroRootStrictGroups_[groupIndex] =
            (std::abs(initialRoot) <= 1e-14 && isStrictTrigger(group.trigger));
    }
    if (opts.continueSimulation && interventionPreState_ != nullptr &&
        interventionPreState_->size() == nSpecies_ && !nativeEvents_.empty()) {
        std::vector<bool> heldBefore;
        evaluatePreInterventionHeldBefore(opts.tStart, heldBefore);
        std::vector<double> preStartRates(nSpecies_);
        derivs(opts.tStart, initialState.data(), preStartRates.data());
        pruneNonPersistentEvents(opts.tStart, initialState, false,
                                 &preStartRates, &idaContinuousSpecies);
        retestTriggers(opts.tStart, initialState, heldBefore);
    }
    // First apply events that genuinely hold at tStart with initial_value=false
    // (and any continuation intervention triggers). Their assignments belong to
    // the t=tStart output state.
    for (std::size_t index = 0;
         !opts.continueSimulation && index < nativeEvents_.size(); ++index) {
        const auto& event = nativeEvents_[index];
        if (!event.initialValue &&
            triggerHolds(event.trigger, opts.tStart, initialState.data())) {
            PendingEvent pending;
            pending.event = index;
            pending.executionTime =
                opts.tStart + eventDelay(event, opts.tStart, initialState.data());
            if (event.useValuesFromTriggerTime) {
                pending.values = eventValues(event, opts.tStart, initialState.data());
            }
            triggerRoseAt_[index] = opts.tStart;
            pendingEvents_.push_back(std::move(pending));
        }
    }
    if (!pendingEvents_.empty()) {
        std::vector<double> preStartRates(nSpecies_);
        derivs(opts.tStart, initialState.data(), preStartRates.data());
        if (applyDueEvents(opts.tStart, initialState, &preStartRates,
                           &idaContinuousSpecies, algebraicTol)) {
            correctAlgebraicState(initialState, opts.tStart, algebraicTol);
        }
    }
    refreshLastRootValues(opts.tStart, initialState);
    std::vector<double> tStartOutputState = initialState;
    if (stopIfExpr.has_value() &&
        stopConditionMet(*stopIfExpr, opts.tStart, tStartOutputState) &&
        times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }
    recordHistoryPoint(opts.tStart, initialState);
    const double span = std::abs(opts.tEnd - opts.tStart);
    const double derivSpan = (span > 0.0) ? span : 1.0;
    const double icDelta = (span > 0.0)
        ? std::min(std::max(span * 1e-3, 1e-30), span)
        : 1e-8;
    const double stepScaleRef = (span > 0.0) ? span : 1.0;
    const double stepTol =
        64.0 * std::numeric_limits<double>::epsilon() * stepScaleRef;
    const double idaTimeOffset = opts.tStart;
    IdaUserData idaUserData{this, idaTimeOffset};
    auto clockKnots = collectClockComparisonKnots(opts.tStart, opts.tEnd);
    const auto setClockWindow = [&](double time) {
        const auto next = std::upper_bound(clockKnots.begin(), clockKnots.end(), time + stepTol);
        const double inf = std::numeric_limits<double>::infinity();
        idaUserData.clockLeft = next == clockKnots.begin() ? -inf : *std::prev(next);
        idaUserData.clockRight = next == clockKnots.end() ? inf : *next;
    };
    setClockWindow(opts.tStart);
    std::vector<double> initialRhs(nSpecies_);
    derivs(idaUserData.residualTime(opts.tStart), initialState.data(), initialRhs.data());
    double maxInitialState = 0.0;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        if (std::isfinite(initialState[i])) {
            maxInitialState = std::max(maxInitialState, std::abs(initialState[i]));
        }
    }
    cvodeStateScale_.resize(nSpecies_);
    cvodeInvStateScale_.resize(nSpecies_);

    IdaSession session;
    if (SUNContext_Create(SUN_COMM_NULL, &session.sunctx) != 0) {
        throw std::runtime_error("IDA DAE solver could not create SUNDIALS context");
    }
    const auto reinitialize = [&](double time) {
        setClockWindow(time);
        return IDAReInit(session.ida_mem, time - idaTimeOffset, session.y, session.ydot);
    };
    const auto count = static_cast<sunindextype>(nSpecies_);
    session.y = N_VNew_Serial(count, session.sunctx);
    session.ydot = N_VNew_Serial(count, session.sunctx);
    session.id = N_VNew_Serial(count, session.sunctx);
    session.absTol = N_VNew_Serial(count, session.sunctx);
    if (!session.y || !session.ydot || !session.id || !session.absTol) {
        throw std::runtime_error("IDA DAE solver could not allocate state vectors");
    }
    std::vector<bool> isAlgebraic(nSpecies_, false);
    for (const auto index : algebraicSpeciesIndices_) isAlgebraic[index] = true;
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        double scale = std::abs(initialState[i]);
        if (scale < 1e-30) {
            if (std::isfinite(initialRhs[i]) &&
                std::abs(initialRhs[i]) > 0.0) {
                const double derivScale = std::abs(initialRhs[i]) * derivSpan;
                if (maxInitialState >= 1e-30) {
                    scale = std::min(derivScale, maxInitialState);
                } else {
                    scale = std::min(derivScale, 1e6);
                }
            } else if (maxInitialState >= 1e-30) {
                scale = maxInitialState;
            }
        }
        if (!std::isfinite(scale) || scale < 1e-30) scale = 1.0;
        if (!clockComparisonSurfaces_.empty() || !stateTfunStepSpecs_.empty() ||
            !hillSubstrateSpeciesRoots_.empty() || !nativeEventRoots_.empty()) {
            scale = std::ldexp(1.0, std::ilogb(scale));
        }
        cvodeStateScale_[i] = scale;
        cvodeInvStateScale_[i] = 1.0 / scale;
        NV_Ith_S(session.y, i) = initialState[i] / scale;
        NV_Ith_S(session.ydot, i) = initialRhs[i] / scale;
        NV_Ith_S(session.id, i) = isAlgebraic[i] ? 0.0 : 1.0;
        NV_Ith_S(session.absTol, i) = opts.atol / scale;
    }

    session.ida_mem = IDACreate(session.sunctx);
    if (!session.ida_mem || IDAInit(session.ida_mem, idaResidualWrapper,
                                    0.0, session.y, session.ydot) != IDA_SUCCESS) {
        throw std::runtime_error("IDA DAE solver initialization failed");
    }
    IDASetUserData(session.ida_mem, &idaUserData);
    const long int idaMaxSteps = opts.maxNumSteps > 0
        ? static_cast<long int>(std::min<std::size_t>(
              opts.maxNumSteps,
              static_cast<std::size_t>(std::numeric_limits<long int>::max())))
        : 200000;
    if (IDASVtolerances(session.ida_mem, opts.rtol, session.absTol) != IDA_SUCCESS ||
        IDASetId(session.ida_mem, session.id) != IDA_SUCCESS ||
        IDASetSuppressAlg(session.ida_mem, SUNTRUE) != IDA_SUCCESS ||
        IDASetMaxNumSteps(session.ida_mem, idaMaxSteps) != IDA_SUCCESS) {
        throw std::runtime_error("IDA DAE solver configuration failed");
    }
    if (opts.maxStep > 0.0 &&
        IDASetMaxStep(session.ida_mem, opts.maxStep) != IDA_SUCCESS) {
        throw std::runtime_error("IDA DAE solver maximum step setup failed");
    }
    const bool useIdaDense = (forceDense || !opts.sparse);
    if (useIdaDense) {
        session.A = SUNDenseMatrix(count, count, session.sunctx);
        session.LS = session.A
            ? SUNLinSol_Dense(session.y, session.A, session.sunctx)
            : nullptr;
    } else {
        session.LS = SUNLinSol_SPGMR(session.y, SUN_PREC_NONE, 0, session.sunctx);
    }
    if (!session.LS ||
        IDASetLinearSolver(session.ida_mem, session.LS, session.A) != IDA_SUCCESS) {
        throw std::runtime_error("IDA DAE solver linear system setup failed");
    }
    if (canUseAnalyticalIdaJacobian()) {
        if (useIdaDense) {
            if (IDASetJacFn(session.ida_mem, idaDenseJacWrapper) != IDA_SUCCESS) {
                throw std::runtime_error("IDA DAE analytical dense Jacobian setup failed");
            }
        } else {
            if (IDASetJacTimes(session.ida_mem, nullptr, idaJacTimesWrapper) != IDA_SUCCESS) {
                throw std::runtime_error("IDA DAE analytical JacTimes setup failed");
            }
        }
    }
    buildStateTfunKnotRoots();
    buildUnresolvedClockComparisonRoots(opts.tStart, opts.tEnd);
    clockSurfaceMuted_.assign(unresolvedClockComparisonRoots_.size(), false);
    struct IdaClockSurfaceMuteGuard {
        std::vector<bool>& muted;
        ~IdaClockSurfaceMuteGuard() { muted.clear(); }
    } idaClockMuteGuard{clockSurfaceMuted_};
    hillSubstrateExhausted_.assign(nSpecies_, false);
    struct IdaHillExhaustionModeGuard {
        bool& active;
        IdaHillExhaustionModeGuard(bool& flag, bool enable) : active(flag) { active = enable; }
        ~IdaHillExhaustionModeGuard() { active = false; }
    } idaHillModeGuard(hillExhaustionModeActive_, !hillSubstrateSpeciesRoots_.empty());
    if (hillExhaustionModeActive_) {
        std::vector<double> initDerivs(nSpecies_, 0.0);
        const double probeT =
            (opts.tEnd > opts.tStart) ? std::nextafter(opts.tStart, opts.tEnd) : opts.tStart;
        derivs(probeT, initialState.data(), initDerivs.data());
        for (const std::size_t sp : hillSubstrateSpeciesRoots_) {
            hillSubstrateExhausted_[sp] =
                (initialState[sp] <= 0.0 && initDerivs[sp] <= 0.0);
        }
    }
    const std::size_t idaEventRootCount = nativeEventRoots_.size();
    const std::size_t idaStateTfunRootEnd =
        idaEventRootCount + stateTfunKnotRoots_.size();
    const std::size_t idaClockSurfaceRootEnd =
        idaStateTfunRootEnd + unresolvedClockComparisonRoots_.size();
    const std::size_t idaTotalRootCount =
        idaClockSurfaceRootEnd + hillSubstrateSpeciesRoots_.size();
    if (idaTotalRootCount > 0) {
        const int rootCount = static_cast<int>(idaTotalRootCount);
        std::vector<int> rootDirections(idaTotalRootCount, 1);
        for (std::size_t r = 0; r < idaEventRootCount; ++r) {
            const std::size_t groupIndex = nativeEventRoots_[r].first;
            for (const auto eventIndex : nativeEventGroups_[groupIndex].events) {
                if (!nativeEvents_[eventIndex].persistent) {
                    rootDirections[r] = 0;
                    break;
                }
            }
        }
        for (std::size_t r = idaEventRootCount; r < idaTotalRootCount; ++r) {
            rootDirections[r] = 0;
        }
        if (IDARootInit(session.ida_mem, rootCount, idaEventRootWrapper) != IDA_SUCCESS ||
            IDASetRootDirection(session.ida_mem, rootDirections.data()) != IDA_SUCCESS) {
            throw std::runtime_error("DAE event root initialization failed");
        }
    }
    double icTarget = icDelta;
    clearSolverCallbackException();
    const int initIcFlag = IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget);
    rethrowSolverCallbackException();
    if (initIcFlag != IDA_SUCCESS ||
        IDAGetConsistentIC(session.ida_mem, session.y, session.ydot) != IDA_SUCCESS) {
        throw std::runtime_error(
            "DAE consistent initial conditions failed; algebraic constraint may be singular or inconsistent");
    }
    const auto readPhysicalIdaYdot = [&]() {
        std::vector<double> physicalYdot(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            physicalYdot[i] = NV_Ith_S(session.ydot, i) * cvodeStateScale_[i];
        }
        return physicalYdot;
    };
    if (!nativeEvents_.empty()) {
        std::vector<double> consistentState(nSpecies_);
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            consistentState[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
        }
        auto consistentYdot = readPhysicalIdaYdot();
        if (!pendingEvents_.empty() && opts.tStart < opts.tEnd) {
            pruneNonPersistentAtRightLimit(opts.tStart, consistentState, consistentYdot);
        }
        // Now queue strict triggers whose root starts at zero and is rising at
        // tStart (using IDA's consistent physical derivatives for both
        // differential and algebraic species).
        for (std::size_t index = 0;
             !opts.continueSimulation && opts.tStart < opts.tEnd &&
             index < nativeEvents_.size(); ++index) {
            if (triggerRoseAt_[index] >= opts.tStart) continue;
            const auto& event = nativeEvents_[index];
            if (isStrictTrigger(event.trigger)) {
                const double rootValue = eventRootValue(
                    event.trigger, opts.tStart, consistentState.data());
                if (std::abs(rootValue) <= 1e-14) {
                    const auto surface = triggerSurface(
                        event.trigger, opts.tStart, consistentState.data(), consistentYdot);
                    if (std::abs(surface.difference) <= 1e-14 &&
                        surface.derivative > 0.0) {
                        PendingEvent pending;
                        pending.event = index;
                        pending.executionTime = opts.tStart +
                            eventDelay(event, opts.tStart, consistentState.data());
                        if (event.useValuesFromTriggerTime) {
                            pending.values = eventValues(
                                event, opts.tStart, consistentState.data());
                        }
                        triggerRoseAt_[index] = opts.tStart;
                        pendingEvents_.push_back(std::move(pending));
                    }
                }
            }
        }
        for (std::size_t groupIndex = 0;
             groupIndex < nativeEventGroups_.size(); ++groupIndex) {
            const auto& group = nativeEventGroups_[groupIndex];
            bool alreadyRose = false;
            for (const auto eventIndex : group.events) {
                if (triggerRoseAt_[eventIndex] >= opts.tStart) {
                    alreadyRose = true;
                    break;
                }
            }
            if (alreadyRose) {
                zeroRootStrictGroups_[groupIndex] = false;
                continue;
            }
            const double consistentRoot = eventRootValue(
                group.trigger, opts.tStart, consistentState.data());
            zeroRootStrictGroups_[groupIndex] =
                (std::abs(consistentRoot) <= 1e-14 && isStrictTrigger(group.trigger));
        }
        if (!opts.continueSimulation &&
            applyDueEvents(opts.tStart, consistentState, &consistentYdot,
                           &idaContinuousSpecies, algebraicTol)) {
            correctAlgebraicState(consistentState, opts.tStart, algebraicTol);
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                NV_Ith_S(session.y, i) = consistentState[i] / cvodeStateScale_[i];
            }
            clockKnots = collectClockComparisonKnots(opts.tStart, opts.tEnd);
            if (reinitialize(opts.tStart) != IDA_SUCCESS ||
                IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                throw std::runtime_error("DAE strict initial event reinitialization failed");
            }
            clearSolverCallbackException();
            const int reIcFlag = IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget);
            rethrowSolverCallbackException();
            if (reIcFlag != IDA_SUCCESS ||
                IDAGetConsistentIC(session.ida_mem, session.y, session.ydot) != IDA_SUCCESS) {
                throw std::runtime_error(
                    "DAE strict initial event left inconsistent algebraic state");
            }
            consistentYdot = readPhysicalIdaYdot();
            if (!pendingEvents_.empty() && opts.tStart < opts.tEnd) {
                pruneNonPersistentAtRightLimit(opts.tStart, consistentState, consistentYdot);
            }
            recordHistoryJump(opts.tStart, consistentState);
        }
        refreshLastRootValues(opts.tStart, consistentState);
    }

    std::vector<double> stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
    std::size_t nextStepKnotIdx = 0;
    auto refreshIdaDiscontinuityKnots = [&]() {
        clockKnots = collectClockComparisonKnots(opts.tStart, opts.tEnd);
        stepKnots = collectStepKnots(opts.tStart, opts.tEnd);
        nextStepKnotIdx = 0;
    };
    bool forcedZeroRootFirstStep = false;
    bool justHitStateTfunRoot = false;
    double lastStateTfunReinitTime = -std::numeric_limits<double>::infinity();
    double lastClockSurfaceReinitTime = -std::numeric_limits<double>::infinity();
    double lastHillExhaustionReinitTime = -std::numeric_limits<double>::infinity();
    bool hasMutedClockSurface = false;
    double clockSurfaceMuteReleaseTime = -std::numeric_limits<double>::infinity();
    constexpr double kZeroRootProbeTime = 1e-30;

    OdeResult result;
    result.timePoints.reserve(times.size());
    result.concentrations.reserve(times.size());
    double time = opts.tStart;
    for (std::size_t step = 0; step < times.size(); ++step) {
        const double outputTime = times[step];
        if (outputTime > time) {
            while (true) {
                double target = outputTime;
                if (hasMutedClockSurface &&
                    clockSurfaceMuteReleaseTime > time &&
                    clockSurfaceMuteReleaseTime < target) {
                    target = clockSurfaceMuteReleaseTime;
                }
                while (nextStepKnotIdx < stepKnots.size() &&
                       stepKnots[nextStepKnotIdx] <= time + stepTol) {
                    ++nextStepKnotIdx;
                }
                if (nextStepKnotIdx < stepKnots.size() &&
                    stepKnots[nextStepKnotIdx] < target) {
                    target = stepKnots[nextStepKnotIdx];
                }
                for (const auto& pending : pendingEvents_) {
                    target = std::min(target, pending.executionTime);
                }
                if (!stateTfunSortedKnots_.empty() && target > time) {
                    std::vector<double> curState(nSpecies_);
                    std::vector<double> curDeriv(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        curState[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
                        curDeriv[i] = NV_Ith_S(session.ydot, i) * cvodeStateScale_[i];
                    }
                    bool atStateTfunKnot = false;
                    target = capTargetForStateTfun(
                        time, target, curState, curDeriv, justHitStateTfunRoot,
                        atStateTfunKnot);
                    const double reinitTol =
                        256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(time));
                    if (atStateTfunKnot && time > opts.tStart && time < opts.tEnd &&
                        time > lastStateTfunReinitTime + reinitTol) {
                        if (reinitialize(time) != IDA_SUCCESS ||
                            IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                            throw std::runtime_error("DAE tfun state knot reinitialization failed");
                        }
                        const double icTargetLocal = (time - idaTimeOffset) + icDelta;
                        if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTargetLocal) !=
                                IDA_SUCCESS ||
                            IDAGetConsistentIC(session.ida_mem, session.y,
                                               session.ydot) != IDA_SUCCESS) {
                            throw std::runtime_error(
                                "DAE tfun state knot left inconsistent algebraic state");
                        }
                        lastStateTfunReinitTime = time;
                    }
                }
                if (!forcedZeroRootFirstStep && time == opts.tStart && target > time) {
                    for (bool pending : zeroRootStrictGroups_) {
                        if (pending) {
                            const double probeStep = std::max(
                                kZeroRootProbeTime,
                                1024.0 * std::numeric_limits<double>::epsilon() *
                                    std::abs(time));
                            target = time + std::min(probeStep, target - time);
                            forcedZeroRootFirstStep = true;
                            break;
                        }
                    }
                }
                const double closeTol =
                    256.0 * std::numeric_limits<double>::epsilon() *
                    std::max(std::abs(time - idaTimeOffset),
                             std::abs(target - idaTimeOffset));
                auto reinitIdaAt = [&](double atTime, const char* context) {
                    if (reinitialize(atTime) != IDA_SUCCESS ||
                        IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                        throw std::runtime_error(std::string(context) + " reinitialization failed");
                    }
                    const double icTargetLocal = (atTime - idaTimeOffset) + icDelta;
                    if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTargetLocal) !=
                            IDA_SUCCESS ||
                        IDAGetConsistentIC(session.ida_mem, session.y,
                                           session.ydot) != IDA_SUCCESS) {
                        throw std::runtime_error(
                            std::string(context) + " left inconsistent algebraic state");
                    }
                };
                auto unmuteIdaClockSurfacesIfDue = [&](double atTime, bool allowReinit) -> bool {
                    if (!hasMutedClockSurface ||
                        atTime < clockSurfaceMuteReleaseTime - closeTol) {
                        return false;
                    }
                    std::fill(clockSurfaceMuted_.begin(), clockSurfaceMuted_.end(), false);
                    hasMutedClockSurface = false;
                    clockSurfaceMuteReleaseTime = -std::numeric_limits<double>::infinity();
                    if (allowReinit && atTime < opts.tEnd) {
                        reinitIdaAt(atTime, "DAE clock surface unmute");
                        lastClockSurfaceReinitTime = atTime;
                        return true;
                    }
                    return false;
                };
                if (target <= time + closeTol) {
                    const double previousTime = time;
                    const std::size_t pendingBefore = pendingEvents_.size();
                    time = std::max(time, target);
                    const bool unmutedCloseClock = unmuteIdaClockSurfacesIfDue(time, true);
                    std::vector<double> dueState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        dueState[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
                    }
                    const auto dueYdot = readPhysicalIdaYdot();
                    if (applyDueEvents(time, dueState, &dueYdot,
                                       &idaContinuousSpecies, algebraicTol)) {
                        correctAlgebraicState(dueState, time, algebraicTol);
                        refreshLastRootValues(time, dueState);
                        for (std::size_t i = 0; i < nSpecies_; ++i) {
                            NV_Ith_S(session.y, i) = dueState[i] / cvodeStateScale_[i];
                        }
                        refreshIdaDiscontinuityKnots();
                        if (reinitialize(time) != IDA_SUCCESS ||
                            IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                            throw std::runtime_error("DAE event reinitialization failed");
                        }
                        const double icTarget = (time - idaTimeOffset) + icDelta;
                        clearSolverCallbackException();
                        const int evIcFlag = IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget);
                        rethrowSolverCallbackException();
                        if (evIcFlag != IDA_SUCCESS ||
                            IDAGetConsistentIC(session.ida_mem, session.y,
                                               session.ydot) != IDA_SUCCESS) {
                            throw std::runtime_error(
                                "DAE event reset left inconsistent algebraic state");
                        }
                        if (!pendingEvents_.empty() && time < opts.tEnd) {
                            pruneNonPersistentAtRightLimit(time, dueState, readPhysicalIdaYdot());
                        }
                        recordHistoryJump(time, dueState);
                        continue;
                    }
                    bool reachedStepKnot = false;
                    while (nextStepKnotIdx < stepKnots.size() &&
                           stepKnots[nextStepKnotIdx] <= time + stepTol) {
                        ++nextStepKnotIdx;
                        reachedStepKnot = true;
                    }
                    if (reachedStepKnot && time < opts.tEnd) {
                        if (reinitialize(time) != IDA_SUCCESS ||
                            IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                            throw std::runtime_error("DAE scheduled step knot reinitialization failed");
                        }
                        const double icTarget = (time - idaTimeOffset) + icDelta;
                        if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget) !=
                                IDA_SUCCESS ||
                            IDAGetConsistentIC(session.ida_mem, session.y,
                                               session.ydot) != IDA_SUCCESS) {
                            throw std::runtime_error(
                                "DAE scheduled step knot left inconsistent algebraic state");
                        }
                    }
                    if (time >= outputTime - closeTol) break;
                    if (time > previousTime || reachedStepKnot || unmutedCloseClock ||
                        pendingEvents_.size() != pendingBefore) {
                        continue;
                    }
                    break;
                }
                if (idaTotalRootCount == 0) {
                    if (IDASetStopTime(session.ida_mem, target - idaTimeOffset) != IDA_SUCCESS) {
                        throw std::runtime_error("IDA DAE stop time setup failed");
                    }
                } else {
                    if (IDAClearStopTime(session.ida_mem) != IDA_SUCCESS) {
                        throw std::runtime_error("IDAClearStopTime failed");
                    }
                    if (target < outputTime - stepTol ||
                        hasMutedClockSurface ||
                        nextStepKnotIdx < stepKnots.size() ||
                        ((!nativeEvents_.empty() || idaUserData.clockRight <= opts.tEnd) &&
                         target >= opts.tEnd - stepTol)) {
                        double stopAt = target;
                        if (!(target < outputTime - stepTol || hasMutedClockSurface) &&
                            nextStepKnotIdx < stepKnots.size()) {
                            stopAt = stepKnots[nextStepKnotIdx];
                        }
                        if (!nativeEvents_.empty() && stopAt > opts.tEnd) {
                            stopAt = opts.tEnd;
                        }
                        sunrealtype internalTime = 0.0;
                        if (IDAGetCurrentTime(session.ida_mem, &internalTime) != IDA_SUCCESS) {
                            throw std::runtime_error("IDAGetCurrentTime failed");
                        }
                        if (stopAt - idaTimeOffset > internalTime &&
                            IDASetStopTime(session.ida_mem, stopAt - idaTimeOffset) != IDA_SUCCESS) {
                            throw std::runtime_error("IDA DAE stop time setup failed");
                        }
                    }
                }
                clearSolverCallbackException();
                double idaTau = time - idaTimeOffset;
                const int flag = IDASolve(session.ida_mem, target - idaTimeOffset, &idaTau,
                                          session.y, session.ydot, IDA_NORMAL);
                time = idaTimeOffset + idaTau;
                if ((flag == IDA_TSTOP_RETURN || flag == IDA_SUCCESS) &&
                    std::abs(time - target) <= closeTol && time < target) {
                    time = target;
                }
                rethrowSolverCallbackException();
                justHitStateTfunRoot = false;
                if (flag == IDA_SUCCESS || flag == IDA_ROOT_RETURN ||
                    flag == IDA_TSTOP_RETURN) {
                    std::vector<double> pollState(nSpecies_);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        pollState[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
                    }
                    for (std::size_t groupIndex = 0;
                         groupIndex < nativeEventGroups_.size(); ++groupIndex) {
                        if (!zeroRootStrictGroups_[groupIndex]) continue;
                        if (eventRootValue(nativeEventGroups_[groupIndex].trigger,
                                           time, pollState.data()) <= 0.0) continue;
                        bool alreadyRose = false;
                        for (const auto eventIndex :
                             nativeEventGroups_[groupIndex].events) {
                            if (triggerRoseAt_[eventIndex] >= opts.tStart) {
                                alreadyRose = true;
                                break;
                            }
                        }
                        if (alreadyRose) {
                            zeroRootStrictGroups_[groupIndex] = false;
                            continue;
                        }
                        queueTriggeredGroup(groupIndex, time, pollState);
                        zeroRootStrictGroups_[groupIndex] = false;
                    }
                }
                if (flag == IDA_ROOT_RETURN) {
                    std::vector<int> rootsFound(idaTotalRootCount);
                    if (IDAGetRootInfo(session.ida_mem, rootsFound.data()) != IDA_SUCCESS) {
                        throw std::runtime_error("DAE event root information failed");
                    }
                    bool anyRisingRoot = false;
                    bool anyFallingRoot = false;
                    for (std::size_t r = 0; r < idaEventRootCount; ++r) {
                        if (rootsFound[r] > 0) anyRisingRoot = true;
                        else if (rootsFound[r] < 0) anyFallingRoot = true;
                    }
                    bool anyStateTfunRoot = false;
                    for (std::size_t r = idaEventRootCount; r < idaStateTfunRootEnd; ++r) {
                        if (rootsFound[r] != 0) {
                            anyStateTfunRoot = true;
                            break;
                        }
                    }
                    bool anyClockSurfaceRoot = false;
                    for (std::size_t r = idaStateTfunRootEnd; r < idaClockSurfaceRootEnd; ++r) {
                        if (rootsFound[r] != 0) {
                            anyClockSurfaceRoot = true;
                            break;
                        }
                    }
                    bool anyHillExhaustionRoot = false;
                    for (std::size_t r = idaClockSurfaceRootEnd; r < idaTotalRootCount; ++r) {
                        const std::size_t sp =
                            hillSubstrateSpeciesRoots_[r - idaClockSurfaceRootEnd];
                        if (rootsFound[r] < 0) {
                            NV_Ith_S(session.y, sp) = 0.0;
                            if (sp < hillSubstrateExhausted_.size()) {
                                hillSubstrateExhausted_[sp] = true;
                            }
                            anyHillExhaustionRoot = true;
                        } else if (rootsFound[r] > 0 &&
                                   sp < hillSubstrateExhausted_.size() &&
                                   hillSubstrateExhausted_[sp]) {
                            hillSubstrateExhausted_[sp] = false;
                            anyHillExhaustionRoot = true;
                        }
                    }
                    bool didReinit = false;
                    const bool unmutedAtRoot = unmuteIdaClockSurfacesIfDue(time, false);
                    if (anyRisingRoot || anyFallingRoot) {
                        std::vector<double> state(nSpecies_);
                        for (std::size_t i = 0; i < nSpecies_; ++i) {
                            state[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
                        }
                        recordHistoryPoint(time, state);
                        const std::vector<double> derivatives = readPhysicalIdaYdot();
                        const bool atEndOfHorizon = time >= opts.tEnd - endEps;
                        std::set<std::size_t> fallingGroups;
                        if (anyFallingRoot) {
                            std::unordered_set<std::size_t> fallingEvents;
                            for (std::size_t root = 0; root < idaEventRootCount; ++root) {
                                if (rootsFound[root] < 0) {
                                    const auto group = nativeEventRoots_[root].first;
                                    fallingGroups.insert(group);
                                    for (const auto evIdx : nativeEventGroups_[group].events) {
                                        if (!nativeEvents_[evIdx].persistent) {
                                            fallingEvents.insert(evIdx);
                                        }
                                    }
                                }
                            }
                            if (!fallingEvents.empty()) {
                                pendingEvents_.erase(
                                    std::remove_if(
                                        pendingEvents_.begin(), pendingEvents_.end(),
                                        [&](const PendingEvent& pending) {
                                            if (fallingEvents.count(pending.event) == 0) {
                                                return false;
                                            }
                                            return pending.executionTime > time + 1e-12 ||
                                                   !triggerHolds(
                                                       nativeEvents_[pending.event].trigger,
                                                       time, state.data());
                                        }),
                                    pendingEvents_.end());
                            }
                            pruneNonPersistentEvents(time, state, false, &derivatives,
                                                     &idaContinuousSpecies);
                        }
                        std::set<std::size_t> risingGroups;
                        for (std::size_t root = 0; root < idaEventRootCount; ++root) {
                            if (rootsFound[root] <= 0) continue;
                            const auto [group, risingConjunct] = nativeEventRoots_[root];
                            if (risingGroups.count(group)) continue;
                            if (group < zeroRootStrictGroups_.size()) {
                                zeroRootStrictGroups_[group] = false;
                            }
                            bool conjunctionHolds = true;
                            if (atEndOfHorizon &&
                                (risingConjunct->name() == "<" ||
                                 risingConjunct->name() == ">")) {
                                conjunctionHolds = false;
                            }
                            for (const auto* conjunct : triggerConjuncts(
                                     nativeEventGroups_[group].trigger)) {
                                if (!conjunctionHolds) break;
                                if (conjunct == risingConjunct) continue;
                                if (discreteEventConjuncts_.count(conjunct)) {
                                    if (!triggerHolds(*conjunct, time, state.data())) {
                                        conjunctionHolds = false;
                                        break;
                                    }
                                    continue;
                                }
                                const double value = eventRootValue(
                                    *conjunct, time, state.data());
                                const double tolerance =
                                    conjunctRootTol(*conjunct, time, state.data(), derivatives);
                                if (atEndOfHorizon &&
                                    (conjunct->name() == "<" || conjunct->name() == ">") &&
                                    value <= tolerance) {
                                    conjunctionHolds = false;
                                    break;
                                }
                                if (value < -tolerance ||
                                    (std::abs(value) <= tolerance &&
                                     eventRootDerivative(*conjunct, time, state.data(),
                                                         derivatives) <= 0.0)) {
                                    conjunctionHolds = false;
                                    break;
                                }
                            }
                            if (conjunctionHolds) {
                                bool alreadyFiredAtSameRoot = false;
                                const double prevRoot = lastRootValues_[group];
                                const double timeScale = std::max(horizonSpan, std::abs(time));
                                const double rootTimeTol =
                                    rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
                                const double prevTol = std::max(
                                    triggerRootTol(nativeEventGroups_[group].trigger, time,
                                                   state.data(), derivatives),
                                    rootRelTol * std::abs(prevRoot));
                                if (prevRoot >= -prevTol) {
                                    for (const auto evIdx : nativeEventGroups_[group].events) {
                                        if (triggerRoseAt_[evIdx] >= opts.tStart &&
                                            std::abs(time - triggerRoseAt_[evIdx]) <= rootTimeTol) {
                                            alreadyFiredAtSameRoot = true;
                                            break;
                                        }
                                    }
                                }
                                if (group < zeroRootStrictGroups_.size()) {
                                    zeroRootStrictGroups_[group] = false;
                                }
                                risingGroups.insert(group);
                                if (!alreadyFiredAtSameRoot) {
                                    queueTriggeredGroup(group, time, state);
                                }
                            }
                        }
                        for (std::size_t group = 0;
                             group < nativeEventGroups_.size(); ++group) {
                            if (risingGroups.count(group) || fallingGroups.count(group)) continue;
                            const double value = eventRootValue(
                                nativeEventGroups_[group].trigger, time, state.data());
                            const double previous = lastRootValues_[group];
                            double activeScale = 0.0;
                            double activeDeriv = 0.0;
                            const double baseTol = triggerRootTol(
                                nativeEventGroups_[group].trigger, time, state.data(),
                                derivatives, &activeScale, &activeDeriv);
                            const double timeScale = std::max(horizonSpan, std::abs(time));
                            const double rootTimeTol =
                                rootRelTol * (timeScale > 0.0 ? timeScale : 1.0);
                            const double valueTol =
                                std::max(baseTol, rootRelTol * std::abs(previous));
                            const double prevTol = std::max(
                                rootRelTol * std::abs(previous),
                                1000.0 * std::numeric_limits<double>::epsilon() *
                                    std::max(activeScale,
                                             std::abs(activeDeriv) *
                                                 (timeScale > 0.0 ? timeScale : 1.0)));
                            bool alreadyFiredAtSameRoot = false;
                            if (previous >= -valueTol) {
                                for (const auto evIdx : nativeEventGroups_[group].events) {
                                    if (triggerRoseAt_[evIdx] >= opts.tStart &&
                                        std::abs(time - triggerRoseAt_[evIdx]) <= rootTimeTol) {
                                        alreadyFiredAtSameRoot = true;
                                        break;
                                    }
                                }
                            }
                            // Root localization can leave `previous` a tiny negative
                            // interpolation artifact. Require it negative beyond the
                            // scale-invariant tolerance so a later, unrelated event
                            // instant is not reported as a second rising edge.
                            bool crossed = false;
                            if (!alreadyFiredAtSameRoot) {
                                if (value > valueTol) {
                                    crossed = previous <= -prevTol;
                                } else if (value < -valueTol) {
                                    crossed = false;
                                } else {
                                    crossed = previous <= -prevTol &&
                                        triggerCrossedAtRoot(
                                            nativeEventGroups_[group].trigger, time, state.data(),
                                            derivatives, atEndOfHorizon);
                                }
                            }
                            if (crossed) {
                                if (group < zeroRootStrictGroups_.size()) {
                                    zeroRootStrictGroups_[group] = false;
                                }
                                queueTriggeredGroup(group, time, state);
                            }
                        }
                        if (applyDueEvents(time, state, &derivatives,
                                           &idaContinuousSpecies, algebraicTol)) {
                            correctAlgebraicState(state, time, algebraicTol);
                            for (std::size_t i = 0; i < nSpecies_; ++i) {
                                NV_Ith_S(session.y, i) = state[i] / cvodeStateScale_[i];
                            }
                            recordHistoryJump(time, state);
                            refreshIdaDiscontinuityKnots();
                            if (reinitialize(time) != IDA_SUCCESS ||
                                IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                                throw std::runtime_error("DAE event reinitialization failed");
                            }
                            const double icTarget = (time - idaTimeOffset) + icDelta;
                            clearSolverCallbackException();
                            const int icFlag = IDACalcIC(
                                session.ida_mem, IDA_YA_YDP_INIT, icTarget);
                            rethrowSolverCallbackException();
                            const int getIcFlag = icFlag == IDA_SUCCESS
                                ? IDAGetConsistentIC(session.ida_mem, session.y,
                                                     session.ydot)
                                : IDA_SUCCESS;
                            if (icFlag != IDA_SUCCESS || getIcFlag != IDA_SUCCESS) {
                                std::ostringstream detail;
                                detail << "DAE event reset left inconsistent algebraic state"
                                       << " (IDA flags " << icFlag << ", " << getIcFlag
                                       << ", time " << time << ", state";
                                for (std::size_t i = 0; i < state.size(); ++i) {
                                    detail << " " << state[i];
                                }
                                detail << ")";
                                throw std::runtime_error(detail.str());
                            }
                            if (!pendingEvents_.empty() && time < opts.tEnd) {
                                pruneNonPersistentAtRightLimit(time, state, readPhysicalIdaYdot());
                            }
                            didReinit = true;
                        }
                        // Refresh lastRootValues_ AFTER applyDueEvents and
                        // algebraic state correction so discrete assignments
                        // never cause stale spurious re-firing later.
                        refreshLastRootValues(time, state);
                    }
                    if (anyStateTfunRoot) {
                        justHitStateTfunRoot = true;
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(time));
                        if (!didReinit && time < opts.tEnd &&
                            time > lastStateTfunReinitTime + reinitTol) {
                            if (reinitialize(time) != IDA_SUCCESS ||
                                IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                                throw std::runtime_error("DAE tfun state knot reinitialization failed");
                            }
                            const double icTargetLocal = (time - idaTimeOffset) + icDelta;
                            if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTargetLocal) !=
                                    IDA_SUCCESS ||
                                IDAGetConsistentIC(session.ida_mem, session.y,
                                                   session.ydot) != IDA_SUCCESS) {
                                throw std::runtime_error(
                                    "DAE tfun state knot left inconsistent algebraic state");
                            }
                            lastStateTfunReinitTime = time;
                            didReinit = true;
                        }
                    }
                    if (anyClockSurfaceRoot) {
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(time));
                        if (!didReinit && time < opts.tEnd) {
                            if (time > lastClockSurfaceReinitTime + reinitTol) {
                                clockKnots.push_back(time);
                                std::sort(clockKnots.begin(), clockKnots.end());
                                reinitIdaAt(time, "DAE clock surface");
                                lastClockSurfaceReinitTime = time;
                                didReinit = true;
                            } else {
                                for (std::size_t r = idaStateTfunRootEnd;
                                     r < idaClockSurfaceRootEnd; ++r) {
                                    if (rootsFound[r] != 0) {
                                        clockSurfaceMuted_[r - idaStateTfunRootEnd] = true;
                                        hasMutedClockSurface = true;
                                    }
                                }
                                clockSurfaceMuteReleaseTime = std::min(
                                    opts.tEnd,
                                    std::max(clockSurfaceMuteReleaseTime,
                                             time + 4.0 * reinitTol));
                                reinitIdaAt(time, "DAE clock surface close-root");
                                didReinit = true;
                            }
                        }
                    }
                    if (anyHillExhaustionRoot) {
                        const double reinitTol =
                            256.0 * std::numeric_limits<double>::epsilon() *
                            std::max(1.0, std::abs(time));
                        if (!didReinit && time < opts.tEnd &&
                            time > lastHillExhaustionReinitTime + reinitTol) {
                            reinitIdaAt(time, "DAE Hill exhaustion root");
                            lastHillExhaustionReinitTime = time;
                            didReinit = true;
                        }
                    }
                    if (!didReinit && time < opts.tEnd) {
                        bool needZeroPlateauReinit = unmutedAtRoot;
                        if (!needZeroPlateauReinit) {
                            std::vector<double> rootsAtT(idaTotalRootCount, 1.0);
                            cvodeEventRoots(time, NV_DATA_S(session.y), rootsAtT.data());
                            for (std::size_t r = 0; r < idaTotalRootCount; ++r) {
                                if (rootsAtT[r] == 0.0) {
                                    needZeroPlateauReinit = true;
                                    break;
                                }
                            }
                        }
                        if (needZeroPlateauReinit) {
                            reinitIdaAt(time, "DAE zero-root plateau");
                            didReinit = true;
                        }
                    }
                    if (time >= outputTime) break;
                    continue;
                }
                if (flag != IDA_SUCCESS && flag != IDA_TSTOP_RETURN) {
                    throw std::runtime_error("IDA DAE integration failed with flag " +
                                             std::to_string(flag));
                }
                if (unmuteIdaClockSurfacesIfDue(time, true) && time < outputTime - closeTol) {
                    continue;
                }
                std::vector<double> dueState(nSpecies_);
                for (std::size_t i = 0; i < nSpecies_; ++i) {
                    dueState[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
                }
                if (hillExhaustionModeActive_) {
                    bool hillModeChanged = false;
                    const double probeT =
                        (time < opts.tEnd) ? std::nextafter(time, opts.tEnd) : time;
                    for (const std::size_t sp : hillSubstrateSpeciesRoots_) {
                        if (!hillSubstrateExhausted_[sp] && NV_Ith_S(session.y, sp) <= 0.0) {
                            NV_Ith_S(session.y, sp) = 0.0;
                            dueState[sp] = 0.0;
                            std::vector<double> probeDerivs(nSpecies_, 0.0);
                            derivs(probeT, dueState.data(), probeDerivs.data());
                            if (probeDerivs[sp] <= 0.0) {
                                hillSubstrateExhausted_[sp] = true;
                                hillModeChanged = true;
                            }
                        } else if (hillSubstrateExhausted_[sp]) {
                            if (NV_Ith_S(session.y, sp) > 0.0) {
                                hillSubstrateExhausted_[sp] = false;
                                hillModeChanged = true;
                            } else if (time < opts.tEnd) {
                                hillSubstrateExhausted_[sp] = false;
                                std::vector<double> probeDerivs(nSpecies_, 0.0);
                                derivs(probeT, dueState.data(), probeDerivs.data());
                                if (probeDerivs[sp] > 0.0) {
                                    hillModeChanged = true;
                                } else {
                                    hillSubstrateExhausted_[sp] = true;
                                }
                            }
                        }
                    }
                    if (hillModeChanged && time < opts.tEnd) {
                        if (reinitialize(time) != IDA_SUCCESS ||
                            IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                            throw std::runtime_error("DAE Hill mode switch reinitialization failed");
                        }
                        const double icTargetLocal = (time - idaTimeOffset) + icDelta;
                        if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTargetLocal) !=
                                IDA_SUCCESS ||
                            IDAGetConsistentIC(session.ida_mem, session.y,
                                               session.ydot) != IDA_SUCCESS) {
                            throw std::runtime_error(
                                "DAE Hill mode switch left inconsistent algebraic state");
                        }
                    }
                }
                std::vector<double> dueYdot;
                if (!pendingEvents_.empty()) {
                    dueYdot = readPhysicalIdaYdot();
                    pruneNonPersistentEvents(time, dueState, false, &dueYdot,
                                             &idaContinuousSpecies);
                }
                if (!pendingEvents_.empty() &&
                    applyDueEvents(time, dueState, &dueYdot,
                                   &idaContinuousSpecies, algebraicTol)) {
                    correctAlgebraicState(dueState, time, algebraicTol);
                    refreshLastRootValues(time, dueState);
                    for (std::size_t i = 0; i < nSpecies_; ++i) {
                        NV_Ith_S(session.y, i) = dueState[i] / cvodeStateScale_[i];
                    }
                    recordHistoryJump(time, dueState);
                    refreshIdaDiscontinuityKnots();
                    if (reinitialize(time) != IDA_SUCCESS ||
                        IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                        throw std::runtime_error("DAE event reinitialization failed");
                    }
                    const double icTarget = (time - idaTimeOffset) + icDelta;
                    clearSolverCallbackException();
                    const int evIcFlag = IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget);
                    rethrowSolverCallbackException();
                    if (evIcFlag != IDA_SUCCESS ||
                        IDAGetConsistentIC(session.ida_mem, session.y,
                                           session.ydot) != IDA_SUCCESS) {
                        throw std::runtime_error(
                            "DAE event reset left inconsistent algebraic state");
                    }
                    if (!pendingEvents_.empty() && time < opts.tEnd) {
                        pruneNonPersistentAtRightLimit(time, dueState, readPhysicalIdaYdot());
                    }
                    continue;
                }
                bool reachedStepKnot = false;
                while (nextStepKnotIdx < stepKnots.size() &&
                       stepKnots[nextStepKnotIdx] <= time + stepTol) {
                    ++nextStepKnotIdx;
                    reachedStepKnot = true;
                }
                if (reachedStepKnot && time < opts.tEnd) {
                    if (reinitialize(time) != IDA_SUCCESS ||
                        IDASetId(session.ida_mem, session.id) != IDA_SUCCESS) {
                        throw std::runtime_error("DAE scheduled step knot reinitialization failed");
                    }
                    const double icTarget = (time - idaTimeOffset) + icDelta;
                    if (IDACalcIC(session.ida_mem, IDA_YA_YDP_INIT, icTarget) !=
                            IDA_SUCCESS ||
                        IDAGetConsistentIC(session.ida_mem, session.y,
                                           session.ydot) != IDA_SUCCESS) {
                        throw std::runtime_error(
                            "DAE scheduled step knot left inconsistent algebraic state");
                    }
                }
                if (time < target - stepTol) continue;
                if (target < outputTime - stepTol) continue;
                break;
            }
        }
        result.timePoints.push_back(outputTime);
        std::vector<double> state(nSpecies_);
        if (step == 0 && outputTime == opts.tStart) {
            state = tStartOutputState;
        } else {
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                state[i] = NV_Ith_S(session.y, i) * cvodeStateScale_[i];
            }
            if (idaTotalRootCount > 0) {
                correctAlgebraicState(state, outputTime, algebraicTol);
            }
        }
        result.concentrations.push_back(state);
        recordHistoryPoint(outputTime, state);
        if (stopIfExpr && stopConditionMet(*stopIfExpr, outputTime, state)) {
            result.stoppedByCondition = true;
            result.truncationReason = "stop_if";
            break;
        }
        if (outputTime > opts.tStart && opts.steadyState) {
            std::vector<double> physicalYdot(nSpecies_);
            for (std::size_t i = 0; i < nSpecies_; ++i) {
                physicalYdot[i] = NV_Ith_S(session.ydot, i) * cvodeStateScale_[i];
            }
            if (steadyStateReached(opts, outputTime, state, &physicalYdot)) {
                result.stoppedByCondition = true;
                result.truncationReason = "steady_state";
                break;
            }
        }
    }
    result.observables.resize(result.timePoints.size());
    result.functions.resize(result.timePoints.size());
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        updateFunctions(result.observables[step], result.timePoints[step], result.functions[step],
                        &result.concentrations[step]);
    }
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();
    return result;
#endif
}

double OdeIntegrator::computePropensity(const CompiledReaction& rxn,
                                        const std::vector<double>& y,
                                        double rateCoefficient) const {
    // The stochastic propensity uses the discrete reactant count: a rule with
    // two identical reactants has `n * (n - 1)` ways to react, not `n * n`,
    // because the same molecule cannot react with itself.  This is canonical
    // BioNetGen's convention: the `discrete` branch of
    // `bng2/Network3/src/network.cpp`'s `rxn_rate` multiplies a repeated
    // reactant by `X - n`, and NFsim reaches the same count by rejecting the
    // degenerate self-pair as a null event.
    //
    // The stat_factor is already baked into rateConstant.
    if (!std::isfinite(rateCoefficient)) {
        throw std::runtime_error("SSA produced a non-finite reaction propensity");
    }
    if (rateCoefficient <= 0.0) {
        return 0.0;
    }
    double propensity = rateCoefficient;

    // Atomizer absolute fluxes already contain reactant dependence. Authored
    // BNGL TotalRate laws follow BNG2's finite-network convention: omit the
    // symmetry factor but still multiply by the reactant counts.
    //
    // The availability check stops an absolute flux from consuming molecules
    // that are not there. A constant ($ or SBML boundaryCondition) reactant is
    // never consumed, so it is not checked: an SBML zero-order source such as
    // `$Source() -> X()` with Source at 0 fires at its full rate, matching the
    // deterministic reading.
    if (rxn.isAbsoluteFlux) {
        for (std::size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
            const auto index = rxn.reactantIndices[i];
            if (index < fixedSpecies_.size() && fixedSpecies_[index]) continue;
            const auto required = static_cast<double>(
                std::count(rxn.reactantIndices.begin(),
                           rxn.reactantIndices.begin() + i, index) + 1);
            if (index >= y.size() || y[index] < required) return 0.0;
        }
        return propensity;
    }

    // Apply the discrete combinatorial formula for repeated reactants (even
    // when reactantIndices is unsorted, e.g. A + B + A -> C).
    for (size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
        std::size_t idx = rxn.reactantIndices[i];
        const double n_offset =
            static_cast<double>(identicalReactantOffset(rxn.reactantIndices, i));

        // Discrete formula: multiply by (population - offset)
        double population = y[idx];
        if (!std::isfinite(population)) {
            throw std::runtime_error("SSA produced a non-finite reaction propensity");
        }
        propensity *= std::max(0.0, population - n_offset);
    }

    if (!std::isfinite(propensity)) {
        throw std::runtime_error("SSA produced a non-finite reaction propensity");
    }
    return std::max(0.0, propensity);
}

namespace {

// Per-thread scratch for integrateSSA.
//
// The batch pool drives one trajectory per call against a single shared
// integrator, so the state vector, the propensity table, its prefix sums /
// Fenwick tree, and the species->reaction dependency graph are rebuilt once
// per trajectory -- a million times over a pool run -- while depending only on
// the compiled network.  Holding them here makes that rebuild a resize instead
// of a fresh allocation.  Every field is written in full before it is read, and
// integrateSSA never recurses, so nothing leaks between trajectories or
// between threads.
struct SsaScratch {
    std::vector<double> state;
    std::vector<double> propensities;
    std::vector<double> prefixSums;
    std::vector<double> fenwickTree;
    std::vector<std::size_t> depOffset;
    std::vector<std::size_t> depReactions;
    // Observable scratch for state-dependent rate laws.  It lives here, not on
    // the OdeIntegrator, because the batched CPU pool shares one integrator
    // across its worker threads: a member scratch would be written by every
    // worker at once, and a rate expression that reads an observable would
    // then resolve against another trajectory's state.
    std::vector<double> groupValues;
};

} // namespace

OdeResult OdeIntegrator::integrateSSA(const OdeOptions& opts) {
    const auto hybridPlan = analyzeHybridSsa();
    if (hybridPlan.hasRateRuleChannels && !hybridPlan.exactHybridSupported) {
        throw std::runtime_error(
            "SSA does not support hybrid continuous rateRule dynamics: " +
            hybridPlan.unsupportedReason);
    }
    const bool hasContinuousRateRules = hybridPlan.hasRateRuleChannels;
    if (hasContinuousRateRules && hasPositiveExpressionDelay_) {
        throw std::runtime_error(
            "SSA does not support combining delay(expr, tau) with continuous rateRule dynamics");
    }
    if (!hasContinuousRateRules) {
        const auto readsClock = [&](const auto& self, const ast::Expression& expression) -> bool {
            if ((expression.kind() == ast::ExpressionKind::Identifier ||
                 expression.kind() == ast::ExpressionKind::Function) &&
                (isClockSymbol(expression.name()) ||
                 (model_.getParameters().contains(expression.name()) &&
                  model_.getParameters().isTimeDependent(expression.name())))) {
                return true;
            }
            return std::any_of(expression.args().begin(), expression.args().end(),
                               [&](const auto& child) { return self(self, child); });
        };
        for (const auto& event : nativeEvents_) {
            const auto expanded = functionEvaluator_.expandFunctions(event.trigger);
            if (readsClock(readsClock, expanded)) {
                bool schedulable = true;
                for (const auto* conjunct : triggerConjuncts(expanded)) {
                    const auto& args = conjunct->args();
                    if (args.size() != 2 || !isAffineInTime(args[0]) ||
                        !isAffineInTime(args[1])) {
                        schedulable = false;
                        break;
                    }
                }
                if (!schedulable) {
                    throw std::runtime_error(
                        "SSA does not support time-dependent native event triggers");
                }
            }
        }
    }
    // Direct Gillespie algorithm (matches BNG2 implementation), extended with
    // exact analytical piecewise-constant continuous rateRule channels.
    std::vector<std::size_t> rateRuleRxnIndices;
    std::vector<std::size_t> continuousSpeciesIndices;
    std::vector<bool> participatesInSsa(nSpecies_, false);
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        const auto& rxn = compiledRxns_[r];
        if (hasContinuousRateRules && rxn.isRateRuleChannel) {
            rateRuleRxnIndices.push_back(r);
            continue;
        }
        if (rxn.isTimeDependent) {
            throw std::runtime_error(
                "SSA does not support explicitly time-dependent rate laws");
        }
        for (const auto idx : rxn.reactantIndices) {
            if (idx < nSpecies_) participatesInSsa[idx] = true;
        }
        for (const auto idx : rxn.productIndices) {
            if (idx < nSpecies_) participatesInSsa[idx] = true;
        }
    }
    if (hasContinuousRateRules) {
        for (std::size_t s = 0; s < nSpecies_; ++s) {
            if (s < hybridPlan.continuousSpecies.size() &&
                hybridPlan.continuousSpecies[s]) {
                continuousSpeciesIndices.push_back(s);
            }
        }
    }
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);
    const bool explicitTimes = !opts.sampleTimes.empty();
    pendingEvents_.clear();
    auto* eventSession = activeSimulationSession_;
    if (opts.continueSimulation && eventSession) {
        for (const auto& pending : eventSession->pendingNativeEvents) {
            pendingEvents_.push_back({pending.event, pending.executionTime,
                                      pending.values});
        }
        triggerRoseAt_ = eventSession->eventTriggerRoseAt;
    }
    if (!opts.continueSimulation || triggerRoseAt_.size() != nativeEvents_.size()) {
        triggerRoseAt_.assign(nativeEvents_.size(),
                              -std::numeric_limits<double>::infinity());
    }
    // Constructing with the value seeds the engine once.  Declaring the engine
    // and then calling seed() runs the 312-word state initialisation twice per
    // trajectory and throws the first result away; a pool run pays that on
    // every trajectory for a state the very next line overwrites.  The seeded
    // state is the same either way, so the draw sequence is unchanged.
    const std::mt19937_64::result_type seedValue =
        opts.seed > 0
            ? static_cast<std::mt19937_64::result_type>(opts.seed)
            : static_cast<std::mt19937_64::result_type>(std::random_device{}());
    auto* session = activeSimulationSession_;
    std::mt19937_64 localRng(seedValue);
    if (session && !session->rngInitialized) {
        session->rng.seed(seedValue);
        session->rngInitialized = true;
    }
    auto& rng = session ? session->rng : localRng;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    // Initialize state: discrete SSA species round to molecule counts, while
    // continuous rateRule states and event-only continuous states preserve
    // exact double values.
    static thread_local SsaScratch scratch;
    auto& y = scratch.state;
    y.resize(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double state = session && session->state.size() == nSpecies_
            ? session->state[i] : network_.species.get(i).getAmount();
        if (!std::isfinite(state)) {
            throw std::runtime_error("SSA requires finite initial species counts");
        }
        const bool isContinuousRateRuleState =
            hasContinuousRateRules &&
            i < hybridPlan.continuousSpecies.size() &&
            hybridPlan.continuousSpecies[i];
        if (!isContinuousRateRuleState && state < 0.0) {
            throw std::runtime_error("SSA requires non-negative initial species counts");
        }
        y[i] = participatesInSsa[i] ? std::round(state) : state;
    }
    std::vector<bool> everPopulated(nSpecies_, false);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        everPopulated[i] = y[i] > 0.0;
    }
    const auto everPopulatedCount = [&]() {
        return static_cast<std::size_t>(std::count(
            everPopulated.begin(), everPopulated.end(), true));
    };
    const auto markCurrentPopulations = [&]() {
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            if (y[i] > 0.0) everPopulated[i] = true;
        }
    };

    const double tOrigin = opts.tStart;
    const double horizon = opts.tEnd - tOrigin;
    double tau = 0.0;
    const auto absTime = [&](double localT) {
        return localT >= horizon ? opts.tEnd : (tOrigin + localT);
    };

    // Exact delayed-expression (delay(expr, tau)) CTMC history tracking:
    // because the discrete state trajectory is piecewise-constant between
    // jumps, any propensity reading delay(expr, d) is also piecewise-constant
    // and changes only at jumps and at future knot times t_jump + d.
    std::vector<double> ssaExprDelays;
    if (hasPositiveExpressionDelay_ && !hasDynamicExpressionDelay_) {
        for (const double d : historyDelays_) {
            if (d > 0.0 && std::isfinite(d)) ssaExprDelays.push_back(d);
        }
        std::sort(ssaExprDelays.begin(), ssaExprDelays.end());
        ssaExprDelays.erase(
            std::unique(ssaExprDelays.begin(), ssaExprDelays.end()),
            ssaExprDelays.end());
    }
    const bool trackExprDelayHistory = !ssaExprDelays.empty() && session != nullptr;
    std::priority_queue<double, std::vector<double>, std::greater<double>> exprDelayKnots;
    const auto pushExprDelayKnots = [&](double atAbsTime) {
        if (!trackExprDelayHistory) return;
        for (const double d : ssaExprDelays) {
            double knot = atAbsTime + d;
            if (knot - d < atAbsTime) {
                knot = std::nextafter(knot, std::numeric_limits<double>::infinity());
            }
            if (knot > tOrigin && knot <= opts.tEnd) {
                exprDelayKnots.push(knot);
            }
        }
    };
    const auto recordSsaDelayState = [&](double atAbsTime) {
        if (!trackExprDelayHistory) return;
        session->piecewiseConstantHistory = true;
        if (!session->history.empty() &&
            std::abs(session->history.back().time - atAbsTime) <= 1e-15 * std::max(1.0, std::abs(atAbsTime))) {
            session->history.back().state = y;
            session->history.back().parameters = session->eventParameterValues;
        } else {
            SimulationSession::HistoryPoint point;
            point.time = atAbsTime;
            point.state = y;
            point.derivative.assign(nSpecies_, 0.0);
            point.parameters = session->eventParameterValues;
            session->history.push_back(std::move(point));
        }
        pushExprDelayKnots(atAbsTime);
    };
    if (trackExprDelayHistory) {
        session->piecewiseConstantHistory = true;
        for (const auto& pt : session->history) {
            pushExprDelayKnots(pt.time);
        }
        recordSsaDelayState(tOrigin);
    }
    std::vector<double> continuousRates(hasContinuousRateRules ? nSpecies_ : 0, 0.0);
    const std::vector<double>* continuousRatesPtr =
        hasContinuousRateRules ? &continuousRates : nullptr;
    const std::vector<bool>* continuousSpeciesPtr =
        hasContinuousRateRules ? &hybridPlan.continuousSpecies : nullptr;
    const auto recomputeContinuousRates = [&]() {
        if (!hasContinuousRateRules) return;
        std::fill(continuousRates.begin(), continuousRates.end(), 0.0);
        const double tNow = absTime(tau);
        for (const std::size_t r : rateRuleRxnIndices) {
            const auto& rxn = compiledRxns_[r];
            const double rate =
                (rxn.isFunctional && rxn.functionalRateExpr.has_value())
                    ? eventValue(*rxn.functionalRateExpr, tNow, y.data())
                    : rxn.rateConstant;
            const std::size_t prod = rxn.productIndices.front();
            if (!fixedSpecies_[prod]) {
                continuousRates[prod] += rate;
            }
        }
    };
    const auto advanceContinuous = [&](double targetLocal) {
        if (!hasContinuousRateRules || targetLocal <= tau) return;
        const double dt = targetLocal - tau;
        for (const std::size_t s : continuousSpeciesIndices) {
            if (!fixedSpecies_[s] && continuousRates[s] != 0.0) {
                y[s] += continuousRates[s] * dt;
                if (y[s] > 0.0) everPopulated[s] = true;
            }
        }
    };
    recomputeContinuousRates();

    std::vector<bool> triggerHeld(nativeEvents_.size(), false);
    const auto queueEventAt = [&](std::size_t index, double instant) {
        const auto& event = nativeEvents_[index];
        PendingEvent pending;
        pending.event = index;
        pending.executionTime = instant + eventDelay(event, instant, y.data());
        if (event.useValuesFromTriggerTime) {
            pending.values = eventValues(event, instant, y.data());
        }
        triggerRoseAt_[index] = instant;
        pendingEvents_.push_back(std::move(pending));
    };
    const auto syncTriggerHeldForAdvance = [&](double instant) {
        if (nativeEvents_.empty()) return;
        const bool advancing = instant < opts.tEnd;
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            triggerHeld[index] = advancing
                ? triggerHoldsAtRightLimit(nativeEvents_[index].trigger, instant,
                                           y.data(), continuousRatesPtr,
                                           continuousSpeciesPtr)
                : triggerHolds(nativeEvents_[index].trigger, instant, y.data());
        }
        if (advancing) {
            pruneNonPersistentEvents(instant, y, true, continuousRatesPtr,
                                     continuousSpeciesPtr);
        }
    };
    const auto applyEventsWithHistory = [&](double atTime) -> bool {
        auto* sessionPtr = activeSimulationSession_;
        std::unordered_map<std::string, double> preEventValues;
        std::vector<double> preY;
        const bool trackPreJump =
            sessionPtr != nullptr && !opts.isolatedTrajectory &&
            (!pendingEvents_.empty() || !nativeEvents_.empty() ||
             !periodicEventClocks_.empty());
        if (trackPreJump) {
            preEventValues = sessionPtr->eventParameterValues;
            preY = y;
        }
        const bool applied = applyDueEvents(
            atTime, y, continuousRatesPtr, continuousSpeciesPtr);
        if (applied) {
            markCurrentPopulations();
            if (!opts.isolatedTrajectory && sessionPtr != nullptr) {
                if (trackPreJump &&
                    (sessionPtr->history.empty() ||
                     std::abs(sessionPtr->history.back().time - atTime) > 1e-14)) {
                    // Record pre-event parameters at atTime before the jump
                    // so historyParametersAt() keeps step discontinuities exact.
                    const auto postEventValues = sessionPtr->eventParameterValues;
                    sessionPtr->eventParameterValues = std::move(preEventValues);
                    recordHistoryPoint(atTime, preY);
                    sessionPtr->eventParameterValues = postEventValues;
                }
                recordHistoryJump(atTime, y);
            }
        }
        return applied;
    };
    std::vector<double> tStartOutputState = y;
    std::size_t tStartEverPopulated = everPopulatedCount();
    if (!opts.continueSimulation) {
        std::vector<bool> holdsAtStartList(nativeEvents_.size(), false);
        std::vector<bool> queuedAtStart(nativeEvents_.size(), false);
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            const auto& event = nativeEvents_[index];
            holdsAtStartList[index] =
                triggerHolds(event.trigger, opts.tStart, y.data());
            if (!event.initialValue && holdsAtStartList[index]) {
                queueEventAt(index, opts.tStart);
                queuedAtStart[index] = true;
            }
        }
        if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                           continuousSpeciesPtr)) {
            markCurrentPopulations();
            recomputeContinuousRates();
        }
        tStartOutputState = y;
        tStartEverPopulated = everPopulatedCount();
        if (!opts.isolatedTrajectory) {
            recordHistoryPoint(opts.tStart, tStartOutputState);
        }
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            if (queuedAtStart[index] || triggerRoseAt_[index] >= opts.tStart) continue;
            const auto& event = nativeEvents_[index];
            const bool holdsRight =
                opts.tEnd > opts.tStart &&
                triggerHoldsAtRightLimit(event.trigger, opts.tStart, y.data(),
                                         continuousRatesPtr,
                                         continuousSpeciesPtr);
            if (!holdsAtStartList[index] && holdsRight) {
                queueEventAt(index, opts.tStart);
            }
        }
        if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                           continuousSpeciesPtr)) {
            markCurrentPopulations();
            recomputeContinuousRates();
            if (!opts.isolatedTrajectory) {
                recordHistoryJump(opts.tStart, y);
            }
        }
        syncTriggerHeldForAdvance(opts.tStart);
    } else {
        if (interventionPreState_ != nullptr &&
            interventionPreState_->size() == nSpecies_ && !nativeEvents_.empty()) {
            std::vector<bool> heldBefore;
            evaluatePreInterventionHeldBefore(opts.tStart, heldBefore);
            pruneNonPersistentEvents(opts.tStart, y, false, continuousRatesPtr,
                                     continuousSpeciesPtr);
            retestTriggers(opts.tStart, y, heldBefore);
            if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                               continuousSpeciesPtr)) {
                markCurrentPopulations();
                recomputeContinuousRates();
            }
        }
        tStartOutputState = y;
        tStartEverPopulated = everPopulatedCount();
        if (!opts.isolatedTrajectory) {
            recordHistoryPoint(opts.tStart, tStartOutputState);
        }
        // A strict trigger that was false at the closed endpoint of the
        // previous stage (e.g. `time > 1` resumed at `t_start = 1`) becomes
        // true immediately at the right limit `t_start+` once the horizon
        // advances. Queue any such unhandled rising edge before marking
        // `triggerHeld` from the right limit.
        if (opts.tEnd > opts.tStart) {
            for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
                if (triggerRoseAt_[index] >= opts.tStart) continue;
                const auto& event = nativeEvents_[index];
                const bool holdsAtStart =
                    triggerHolds(event.trigger, opts.tStart, y.data());
                const bool holdsRight = triggerHoldsAtRightLimit(
                    event.trigger, opts.tStart, y.data(), continuousRatesPtr,
                    continuousSpeciesPtr);
                if (!holdsAtStart && holdsRight) {
                    queueEventAt(index, opts.tStart);
                }
            }
            if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                               continuousSpeciesPtr)) {
                markCurrentPopulations();
                recomputeContinuousRates();
                if (!opts.isolatedTrajectory) {
                    recordHistoryJump(opts.tStart, y);
                }
            }
        }
        syncTriggerHeldForAdvance(opts.tStart);
    }
    const bool stopAtInitial =
        stopIfExpr.has_value() &&
        stopConditionMet(*stopIfExpr, opts.tStart, tStartOutputState);
    if (stopAtInitial && times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }

    OdeResult result;
    result.timePoints.reserve(times.size() + 1);
    result.concentrations.reserve(times.size() + 1);

    std::size_t nextOutputTime = 0;
    std::size_t ssaStepCount = 0;  // track internal SSA steps for output_step_interval
    std::size_t stagnantTimeSteps = 0;
    std::size_t stagnantProgressWindows = 0;
    double lastProgressCheckTau = tau;
    bool stoppedEarly = false;
    bool hitMaxSteps = false;
    bool hitMaxFiringEvents = false;
    bool hitStopIf = stopAtInitial;

    // Express output samples in the local [0, horizon] coordinate so neither
    // sample ordering nor deadline comparison is inflated by a large clock origin.
    std::vector<double> localTimes(times.size());
    if (!explicitTimes && !times.empty()) {
        const std::size_t nIntervals = times.size() - 1;
        for (std::size_t i = 0; i < times.size(); ++i) {
            localTimes[i] = (i == nIntervals)
                ? horizon
                : (horizon * static_cast<double>(i) / static_cast<double>(nIntervals));
        }
    } else {
        for (std::size_t i = 0; i < times.size(); ++i) {
            localTimes[i] = times[i] - tOrigin;
        }
    }

    const auto localSampleTol = [](double a, double b) {
        return 64.0 * std::numeric_limits<double>::epsilon() *
               std::max({1e-12, std::abs(a), std::abs(b)});
    };
    const double eventDeadlineTol =
        16.0 * std::numeric_limits<double>::epsilon() * horizon;
    double lastRecordedLocalTime = -std::numeric_limits<double>::infinity();

    const auto pushScheduledSample = [&](std::size_t sampleIdx) {
        const double sampleTime = times[sampleIdx];
        const double sampleLocal = localTimes[sampleIdx];
        result.timePoints.push_back(sampleTime);
        if (!hasContinuousRateRules || sampleLocal <= tau) {
            result.concentrations.push_back(y);
        } else {
            std::vector<double> sample = y;
            const double dt = sampleLocal - tau;
            for (const std::size_t s : continuousSpeciesIndices) {
                if (!fixedSpecies_[s] && continuousRates[s] != 0.0) {
                    sample[s] += continuousRates[s] * dt;
                }
            }
            result.concentrations.push_back(std::move(sample));
        }
        result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
        lastRecordedLocalTime = sampleLocal;
    };

    const auto appendScheduledBefore = [&](double untilLocal) -> bool {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <
                   untilLocal - localSampleTol(localTimes[nextOutputTime], untilLocal)) {
            const std::size_t pushedIdx = nextOutputTime;
            pushScheduledSample(pushedIdx);
            ++nextOutputTime;
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, times[pushedIdx],
                                 result.concentrations.back())) {
                stoppedEarly = true;
                advanceContinuous(localTimes[pushedIdx]);
                tau = localTimes[pushedIdx];
                return true;
            }
        }
        return false;
    };

    const auto appendScheduledThrough = [&](double untilLocal) -> bool {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <=
                   untilLocal + localSampleTol(localTimes[nextOutputTime], untilLocal)) {
            const std::size_t pushedIdx = nextOutputTime;
            pushScheduledSample(pushedIdx);
            ++nextOutputTime;
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, times[pushedIdx],
                                 result.concentrations.back())) {
                stoppedEarly = true;
                advanceContinuous(localTimes[pushedIdx]);
                tau = localTimes[pushedIdx];
                return true;
            }
        }
        return false;
    };

    const auto appendEventState = [&]() {
        if (result.timePoints.empty() ||
            std::abs(tau - lastRecordedLocalTime) >
                localSampleTol(tau, lastRecordedLocalTime)) {
            result.timePoints.push_back(absTime(tau));
            result.concentrations.push_back(y);
            result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
            lastRecordedLocalTime = tau;
        } else {
            // An event may land exactly on an explicit output time.  The
            // sample at that instant represents the post-event state.
            result.concentrations.back() = y;
            result.everPopulatedSpeciesCounts.back() = everPopulatedCount();
        }
    };

    // Propensity table and either prefix sums (small networks) or a Fenwick
    // tree (networks using the dependency graph) so per-event updates and
    // selection are O(deg * log R) instead of O(R).  Periodic exact rebuilds
    // guarantee zero floating-point drift (Hlavacek #123).
    const std::size_t nRxns = compiledRxns_.size();
    constexpr std::size_t dependencyGraphThreshold = 64;
    const bool useDependencyGraph = nRxns > dependencyGraphThreshold;
    auto& propensities = scratch.propensities;
    auto& prefixSums = scratch.prefixSums;
    auto& fenwickTree = scratch.fenwickTree;
    propensities.resize(nRxns);
    if (!useDependencyGraph) {
        prefixSums.resize(nRxns);
    } else {
        fenwickTree.resize(nRxns + 1);
    }
    std::size_t fenwickBitMask = 1;
    while ((fenwickBitMask << 1) <= nRxns) {
        fenwickBitMask <<= 1;
    }
    // Functional-rate coefficients are re-evaluated from the current state,
    // so they stay local to this trajectory; only the value tables are reused.
    std::vector<double> rateCoefficients;
    if (hasFunctionalRates_) {
        rateCoefficients.resize(nRxns);
        for (std::size_t r = 0; r < nRxns; ++r) {
            rateCoefficients[r] = compiledRxns_[r].rateConstant;
        }
    }
    const auto rateCoefficientFor = [&](std::size_t r) {
        return compiledRxns_[r].isFunctional
                   ? rateCoefficients[r]
                   : compiledRxns_[r].rateConstant;
    };
    double totalPropensity = 0.0;
    double peakTotalPropensity = 0.0;
    std::size_t fenwickUpdatesSinceRebuild = 0;
    constexpr std::size_t kFenwickRebuildInterval = 4096;

    auto rebuildFenwickExact = [&]() {
        std::fill(fenwickTree.begin(), fenwickTree.end(), 0.0);
        double exactTotal = 0.0;
        for (std::size_t r = 0; r < nRxns; ++r) {
            const double p = propensities[r];
            exactTotal += p;
            const std::size_t idx = r + 1;
            fenwickTree[idx] += p;
            const std::size_t parent = idx + (idx & (~idx + 1));
            if (parent <= nRxns) {
                fenwickTree[parent] += fenwickTree[idx];
            }
        }
        totalPropensity = exactTotal;
        peakTotalPropensity = exactTotal;
        fenwickUpdatesSinceRebuild = 0;
    };

    auto updateFenwickPoint = [&](std::size_t r, double newProp) {
        const double delta = newProp - propensities[r];
        if (delta == 0.0) return;
        propensities[r] = newProp;
        totalPropensity += delta;
        if (totalPropensity > peakTotalPropensity) {
            peakTotalPropensity = totalPropensity;
        }
        for (std::size_t idx = r + 1; idx <= nRxns; idx += idx & (~idx + 1)) {
            fenwickTree[idx] += delta;
        }
    };

    auto recomputeAll = [&]() {
        if (hasFunctionalRates_) {
            evaluateFunctionalRateCoefficients(
                absTime(tau), y.data(), rateCoefficients.data(), scratch.groupValues, true,
                /*discreteReactantCounts=*/true);
        }
        totalPropensity = 0.0;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) {
                propensities[r] = 0.0;
            } else {
                const double rateCoef = rateCoefficientFor(r);
                propensities[r] = computePropensity(
                    compiledRxns_[r], y, rateCoef);
            }
            totalPropensity += propensities[r];
            if (!useDependencyGraph) {
                prefixSums[r] = totalPropensity;
            }
        }
        if (useDependencyGraph) {
            rebuildFenwickExact();
        }
    };

    recomputeAll();

    // Species -> reactions whose propensity reads that species.  A propensity
    // consults only reactantIndices (see computePropensity), so firing a
    // reaction can only change propensities of reactions sharing a species
    // with its reactants or products.  Every other stored propensity is
    // already exact, and is what recomputeAll would re-derive.
    auto& depOffset = scratch.depOffset;
    auto& depReactions = scratch.depReactions;
    if (useDependencyGraph) {
        depOffset.assign(nSpecies_ + 1, 0);
        for (const auto& rxn : compiledRxns_) {
            if (hasContinuousRateRules && rxn.isRateRuleChannel) continue;
            for (const auto idx : rxn.reactantIndices) {
                assert(idx < nSpecies_);
                ++depOffset[idx + 1];
            }
        }
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            depOffset[i + 1] += depOffset[i];
        }
        depReactions.resize(depOffset[nSpecies_]);
        std::vector<std::size_t> cursor(depOffset.begin(),
                                        depOffset.end() - 1);
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) continue;
            for (const auto idx : compiledRxns_[r].reactantIndices) {
                depReactions[cursor[idx]++] = r;
            }
        }
    }

    auto refreshAffected = [&](std::size_t firedIndex) {
        const auto& fired = compiledRxns_[firedIndex];
        if (hasFunctionalRates_) {
            // An observable-backed function may read any species in the
            // model, so refresh every functional coefficient after a state
            // change. Constant-rate reactions retain dependency-indexed work.
            evaluateFunctionalRateCoefficients(
                absTime(tau), y.data(), rateCoefficients.data(), scratch.groupValues, true,
                /*discreteReactantCounts=*/true);
            for (const auto r : functionalRxnIndices_) {
                if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) continue;
                const double newProp = computePropensity(
                    compiledRxns_[r], y, rateCoefficients[r]);
                updateFenwickPoint(r, newProp);
            }
        }
        auto refreshSpecies = [&](std::size_t speciesIndex) {
            for (std::size_t p = depOffset[speciesIndex];
                 p < depOffset[speciesIndex + 1]; ++p) {
                const std::size_t r = depReactions[p];
                if (!compiledRxns_[r].isFunctional &&
                    !(hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel)) {
                    const double newProp = computePropensity(
                        compiledRxns_[r], y, rateCoefficientFor(r));
                    updateFenwickPoint(r, newProp);
                }
            }
        };
        for (const auto idx : fired.reactantIndices) {
            refreshSpecies(idx);
        }
        for (const auto idx : fired.productIndices) {
            refreshSpecies(idx);
        }
        ++fenwickUpdatesSinceRebuild;
        if (fenwickUpdatesSinceRebuild >= kFenwickRebuildInterval ||
            totalPropensity <= 0.0 ||
            totalPropensity < 0.01 * peakTotalPropensity) {
            rebuildFenwickExact();
        }
    };

    // Record initial state (only samples exactly at t_start receive startup state)
    if (opts.outputStepInterval == 0 || explicitTimes) {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <= 0.0) {
            result.timePoints.push_back(times[nextOutputTime]);
            result.concentrations.push_back(tStartOutputState);
            result.everPopulatedSpeciesCounts.push_back(tStartEverPopulated);
            lastRecordedLocalTime = localTimes[nextOutputTime];
            ++nextOutputTime;
        }
    } else {
        result.timePoints.push_back(opts.tStart);
        result.concentrations.push_back(tStartOutputState);
        result.everPopulatedSpeciesCounts.push_back(tStartEverPopulated);
        lastRecordedLocalTime = 0.0;
    }

    // Initial-state checks use the rounded molecule-count state and run before
    // any RNG draws. The initial row was scheduled above when explicit times
    // omitted t_start.
    if (stopAtInitial) {
        stoppedEarly = true;
    } else if (opts.maxSimStepsSpecified && opts.maxSimSteps == 0) {
        stoppedEarly = true;
        hitMaxSteps = true;
    }

    // Main SSA loop in local elapsed time tau in [0, horizon]
    while (tau <= horizon && !stoppedEarly) {
        // Record scheduled output points as events advance the trajectory.
        if (tau > 0.0 && (opts.outputStepInterval == 0 || explicitTimes)) {
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
                break;
            }
        }

        // Check if we've passed the end time or reached the event/step cap
        if (opts.maxSimSteps > 0 && ssaStepCount >= opts.maxSimSteps) {
            stoppedEarly = true;
            hitMaxSteps = true;
            break;
        }
        double nextPendingCompletionLocal = std::numeric_limits<double>::infinity();
        if (session) {
            for (const auto& pending : session->pendingCompletions) {
                nextPendingCompletionLocal =
                    std::min(nextPendingCompletionLocal, pending.localOffset(tOrigin));
            }
        }
        double nextNativeEventLocal = std::numeric_limits<double>::infinity();
        for (const auto& pending : pendingEvents_) {
            if (pending.executionTime <= opts.tEnd) {
                nextNativeEventLocal =
                    std::min(nextNativeEventLocal, pending.executionTime - tOrigin);
            }
        }
        const double nextTimeTriggerAbs = nativeEvents_.empty()
            ? std::numeric_limits<double>::infinity()
            : nextSsaTimeTriggerTime(absTime(tau), opts.tEnd, y, triggerHeld,
                                     continuousRatesPtr, continuousSpeciesPtr);
        const double nextTimeTriggerLocal = std::isfinite(nextTimeTriggerAbs)
            ? (nextTimeTriggerAbs - tOrigin)
            : std::numeric_limits<double>::infinity();
        double nextExprDelayKnotLocal = std::numeric_limits<double>::infinity();
        if (trackExprDelayHistory) {
            const double curAbs = absTime(tau);
            const double knotTol = 1e-15 * std::max(1.0, std::abs(curAbs));
            while (!exprDelayKnots.empty() && exprDelayKnots.top() <= curAbs + knotTol) {
                exprDelayKnots.pop();
            }
            if (!exprDelayKnots.empty()) {
                nextExprDelayKnotLocal = exprDelayKnots.top() - tOrigin;
            }
        }
        // Delayed reaction completions use exact local deadlines (never released
        // early past the segment horizon); native event clocks retain a narrow
        // span-scaled rounding allowance at the segment endpoint.
        double nextWakeupLocal = std::numeric_limits<double>::infinity();
        if (nextPendingCompletionLocal <= horizon) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextPendingCompletionLocal);
        }
        if (nextExprDelayKnotLocal <= horizon) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextExprDelayKnotLocal);
        }
        if (nextNativeEventLocal <= horizon + eventDeadlineTol) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextNativeEventLocal);
        }
        if (nextTimeTriggerLocal <= horizon + eventDeadlineTol) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextTimeTriggerLocal);
        }
        if (tau >= horizon && !std::isfinite(nextWakeupLocal)) {
            break;
        }
        double nextReactionLocal = std::numeric_limits<double>::infinity();
        if (!std::isfinite(totalPropensity)) {
            throw std::runtime_error(
                "SSA total propensity overflowed finite range");
        }
        if (tau < horizon && totalPropensity > 0.0) {
            if (session) {
                if (!session->ssaHazardInitialized) {
                    double r1 = uniform(rng);
                    while (r1 == 0.0 || r1 == 1.0) r1 = uniform(rng);
                    session->ssaRemainingHazard = -std::log(r1);
                    session->ssaHazardInitialized = true;
                }
                nextReactionLocal = tau + session->ssaRemainingHazard / totalPropensity;
            } else {
                double r1 = uniform(rng);
                while (r1 == 0.0 || r1 == 1.0) r1 = uniform(rng);
                nextReactionLocal = tau - std::log(r1) / totalPropensity;
            }
            if (!std::isfinite(nextReactionLocal)) {
                throw std::runtime_error(
                    "SSA waiting time became non-finite due to extreme propensity");
            }
        }

        if (nextWakeupLocal <= nextReactionLocal && std::isfinite(nextWakeupLocal)) {
            const double clampedWakeupLocal = std::min(nextWakeupLocal, horizon);
            const double prevTau = tau;
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledBefore(clampedWakeupLocal)) {
                    hitStopIf = true;
                    if (session && totalPropensity > 0.0) {
                        session->ssaRemainingHazard = std::max(
                            0.0, session->ssaRemainingHazard -
                                     totalPropensity * std::max(0.0, tau - prevTau));
                    }
                    break;
                }
            }
            if (session && totalPropensity > 0.0) {
                session->ssaRemainingHazard = std::max(
                    0.0, session->ssaRemainingHazard -
                             totalPropensity * std::max(0.0, clampedWakeupLocal - prevTau));
            }
            advanceContinuous(nextWakeupLocal);
            tau = clampedWakeupLocal;
            const double tNow = absTime(tau);
            std::vector<bool> heldBefore = triggerHeld;
            // Fire any affine-in-time / continuous-clock triggers that cross at tNow.
            if (!nativeEvents_.empty()) {
                for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
                    const auto& event = nativeEvents_[index];
                    const bool holdsAt = triggerHolds(event.trigger, tNow, y.data());
                    const bool holdsRight =
                        (tau < horizon)
                            ? triggerHoldsAtRightLimit(event.trigger, tNow, y.data(),
                                                       continuousRatesPtr,
                                                       continuousSpeciesPtr)
                            : holdsAt;
                    if (!heldBefore[index] && (holdsAt || holdsRight)) {
                        queueEventAt(index, tNow);
                        heldBefore[index] = true;
                    } else if (heldBefore[index] && !holdsAt && !holdsRight) {
                        heldBefore[index] = false;
                    }
                }
                pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                         continuousSpeciesPtr);
            }
            bool reactionCompletionApplied = false;
            std::vector<std::size_t> completed;
            if (session) {
                for (std::size_t i = 0;
                     i < session->pendingCompletions.size(); ++i) {
                    if (session->pendingCompletions[i].localOffset(tOrigin) <= tau) {
                        completed.push_back(i);
                    }
                }
            }
            std::sort(completed.rbegin(), completed.rend());
            for (const auto index : completed) {
                const auto pending = session->pendingCompletions[index];
                const auto& reaction = compiledRxns_[pending.reaction];
                reactionCompletionApplied = true;
                if (reaction.nonConsuming) {
                    for (const auto idx : reaction.reactantIndices) {
                        if (!fixedSpecies_[idx]) {
                            y[idx] -= pending.count;
                            if (y[idx] < 0.0) y[idx] = 0.0;
                        }
                    }
                }
                for (const auto idx : reaction.productIndices) {
                    if (!fixedSpecies_[idx]) {
                        y[idx] += pending.count;
                        everPopulated[idx] = true;
                    }
                }
                session->pendingCompletions.erase(
                    session->pendingCompletions.begin() +
                    static_cast<std::ptrdiff_t>(index));
            }
            if (reactionCompletionApplied && !nativeEvents_.empty()) {
                pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                         continuousSpeciesPtr);
                retestTriggers(tNow, y, heldBefore);
            }
            const bool eventApplied = applyEventsWithHistory(tNow);
            bool exprDelayKnotReached = false;
            if (trackExprDelayHistory) {
                const double knotTol = 1e-15 * std::max(1.0, std::abs(tNow));
                while (!exprDelayKnots.empty() && exprDelayKnots.top() <= tNow + knotTol) {
                    exprDelayKnots.pop();
                    exprDelayKnotReached = true;
                }
            }
            if (reactionCompletionApplied || eventApplied) {
                recordSsaDelayState(tNow);
            }
            if (reactionCompletionApplied || eventApplied || exprDelayKnotReached) {
                recomputeContinuousRates();
                recomputeAll();
            }
            syncTriggerHeldForAdvance(tNow);
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledThrough(tau)) {
                    hitStopIf = true;
                    break;
                }
            }
            if (stopIfExpr.has_value() && stopConditionMet(*stopIfExpr, tNow, y)) {
                stoppedEarly = true;
                hitStopIf = true;
            }
            continue;
        }

        if (nextReactionLocal > horizon) {
            const double prevTau = tau;
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledBefore(horizon)) {
                    hitStopIf = true;
                    if (session && totalPropensity > 0.0) {
                        session->ssaRemainingHazard = std::max(
                            0.0, session->ssaRemainingHazard -
                                     totalPropensity * std::max(0.0, tau - prevTau));
                    }
                    break;
                }
            }
            if (session && totalPropensity > 0.0) {
                session->ssaRemainingHazard = std::max(
                    0.0, session->ssaRemainingHazard -
                             totalPropensity * std::max(0.0, horizon - prevTau));
            }
            advanceContinuous(horizon);
            tau = horizon;
            break;
        }

        const double eventLocal = nextReactionLocal;
        if (eventLocal <= tau) {
            if (++stagnantTimeSteps >= 1024) {
                throw std::runtime_error(
                    "SSA time stagnation detected: reaction waiting time is below "
                    "floating-point clock precision");
            }
        } else {
            stagnantTimeSteps = 0;
        }
        if (opts.outputStepInterval == 0 || explicitTimes) {
            // Scheduled samples before the event see the pre-event state.
            const double prevTau = tau;
            if (appendScheduledBefore(eventLocal)) {
                hitStopIf = true;
                if (session && totalPropensity > 0.0) {
                    session->ssaRemainingHazard = std::max(
                        0.0, session->ssaRemainingHazard -
                                 totalPropensity * std::max(0.0, tau - prevTau));
                }
                break;
            }
        }
        advanceContinuous(eventLocal);
        tau = eventLocal;
        const double tNow = absTime(tau);
        if (session) {
            session->ssaHazardInitialized = false;
            session->ssaRemainingHazard = 0.0;
        }

        // Select next reaction
        double r2 = uniform(rng);
        double target = r2 * totalPropensity;
        std::size_t selectedRxn = nRxns;

        if (useDependencyGraph) {
            auto selectFromFenwick = [&](double query) -> std::size_t {
                std::size_t idx = 0;
                double remaining = query;
                for (std::size_t bit = fenwickBitMask; bit > 0; bit >>= 1) {
                    const std::size_t next = idx + bit;
                    if (next <= nRxns && fenwickTree[next] < remaining) {
                        remaining -= fenwickTree[next];
                        idx = next;
                    }
                }
                while (idx < nRxns && propensities[idx] <= 0.0) {
                    ++idx;
                }
                return idx;
            };
            selectedRxn = selectFromFenwick(target);
            if (selectedRxn >= nRxns) {
                // Re-sum cleanly in case incremental Fenwick roundoff left
                // target slightly above the stored prefix sum.
                rebuildFenwickExact();
                if (totalPropensity > 0.0) {
                    selectedRxn = selectFromFenwick(r2 * totalPropensity);
                    if (selectedRxn >= nRxns) {
                        for (std::size_t r = nRxns; r > 0; --r) {
                            if (propensities[r - 1] > 0.0) {
                                selectedRxn = r - 1;
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            // First index whose prefix sum reaches the target (binary search
            // over a non-decreasing sequence of nonnegative propensities).
            std::size_t lo = 0;
            std::size_t hi = nRxns;
            while (lo < hi) {
                const std::size_t mid = lo + (hi - lo) / 2;
                if (prefixSums[mid] >= target) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            while (lo < nRxns && propensities[lo] <= 0.0) {
                ++lo;
            }
            if (lo >= nRxns && totalPropensity > 0.0) {
                for (std::size_t r = nRxns; r > 0; --r) {
                    if (propensities[r - 1] > 0.0) {
                        lo = r - 1;
                        break;
                    }
                }
            }
            selectedRxn = lo;
        }

        if (selectedRxn >= nRxns) {
            // Shouldn't happen unless totalPropensity dropped to 0 on rebuild
            stoppedEarly = true;
            break;
        }

        // Fire the selected reaction
        std::vector<bool> heldBefore;
        if (!nativeEvents_.empty()) {
            heldBefore = triggerHeld;
        }
        const auto& rxn = compiledRxns_[selectedRxn];
        constexpr double kMaxExactFloat64Int = 9007199254740992.0;  // 2^53
        if (rxn.delay > 0.0) {
            if (!rxn.nonConsuming) {
                for (const auto idx : rxn.reactantIndices) {
                    if (fixedSpecies_[idx]) continue;
                    if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                        throw std::runtime_error(
                            "SSA discrete population exceeds exact float64 integer "
                            "precision (2^53); cannot decrement without stagnation");
                    }
                    y[idx] -= 1.0;
                    if (y[idx] < 0.0) y[idx] = 0.0;
                }
            }
            session->pendingCompletions.push_back({
                tOrigin + (tau + rxn.delay), tOrigin, tau + rxn.delay,
                selectedRxn, session->nextCompletionOrder++});
        } else {
            for (const auto idx : rxn.reactantIndices) {
                if (fixedSpecies_[idx]) continue;
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot decrement without stagnation");
                }
                y[idx] -= 1.0;
                if (y[idx] < 0.0) y[idx] = 0.0;
            }
            for (const auto idx : rxn.productIndices) {
                if (fixedSpecies_[idx]) continue;
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot increment without stagnation");
                }
                y[idx] += 1.0;
                everPopulated[idx] = true;
            }
        }

        if (opts.recordFirings) {
            const std::string rxnLabel = selectedRxn < network_.reactions.size()
                ? network_.reactions.all()[selectedRxn].getLabel()
                : std::string();
            result.firingLog.push_back(OdeResult::FiringLogEntry{
                tNow, selectedRxn, rxnLabel});
        }

        if (!nativeEvents_.empty()) {
            pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                     continuousSpeciesPtr);
            retestTriggers(tNow, y, heldBefore);
        }
        const bool eventApplied = applyEventsWithHistory(tNow);
        recordSsaDelayState(tNow);
        recomputeContinuousRates();
        syncTriggerHeldForAdvance(tNow);

        // Recompute propensities.  On a network with a dependency graph only
        // reactions that read a species whose amount this event changed can
        // differ from the previous step, and the total is rebuilt over all
        // reactions in the original order; on a small network the whole table
        // is re-derived instead.  Both are bit-identical to each other.
        if (eventApplied) {
            // Event assignments can write species unrelated to the reaction
            // that triggered them, so refresh the complete propensity table.
            recomputeAll();
        } else if (useDependencyGraph) {
            refreshAffected(selectedRxn);
        } else {
            recomputeAll();
        }

        if (opts.outputStepInterval == 0 || explicitTimes) {
            // Include an explicit sample that coincides with the event using
            // the post-event state.
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
                break;
            }
        }

        // output_step_interval: record output every N internal SSA steps
        ++ssaStepCount;
        if (!opts.maxSimStepsSpecified && (ssaStepCount % 100000) == 0) {
            const double progress = tau - lastProgressCheckTau;
            lastProgressCheckTau = tau;
            if (progress <= 0.0 || (horizon > 0.0 && progress < horizon * 1e-12)) {
                if (++stagnantProgressWindows >= 10) {
                    throw std::runtime_error(
                        "SSA progress stagnation detected: elapsed time advance is "
                        "negligible relative to simulation horizon (reaction rate too "
                        "stiff for exact SSA)");
                }
            } else {
                stagnantProgressWindows = 0;
            }
        }
        if (opts.outputStepInterval > 0 && !explicitTimes &&
            (ssaStepCount % opts.outputStepInterval) == 0) {
            result.timePoints.push_back(tNow);
            result.concentrations.push_back(y);
            result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
            lastRecordedLocalTime = tau;
        }

        if (stopIfExpr.has_value() &&
            stopConditionMet(*stopIfExpr, tNow, y)) {
            stoppedEarly = true;
            hitStopIf = true;
            break;
        }
        if (opts.recordFirings && opts.maxFiringEvents > 0 &&
            result.firingLog.size() >= opts.maxFiringEvents) {
            stoppedEarly = true;
            hitMaxFiringEvents = true;
            break;
        }
    }

    if (opts.outputStepInterval > 0 && !explicitTimes) {
        // Record final state at the actual stopping time.
        appendEventState();
    } else {
        if (!stoppedEarly) {
            tau = horizon;
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
            }
        } else {
            appendEventState();
        }
    }

    if (!opts.isolatedTrajectory) {
        recordHistoryPoint(absTime(tau), y);
    }

    // Compute observables (and nullary functions) for each time point
    result.observables.resize(result.timePoints.size());
    if (!opts.isolatedTrajectory) {
        result.functions.resize(result.timePoints.size());
    }
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        if (!opts.isolatedTrajectory) {
            updateFunctions(result.observables[step], result.timePoints[step],
                            result.functions[step], &result.concentrations[step]);
        }
    }
    result.eventCount = ssaStepCount;
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();
    if (hitMaxFiringEvents) {
        result.truncated = true;
        result.truncationReason = "maxFiringEvents";
    } else if (hitMaxSteps) {
        result.truncated = true;
        result.truncationReason = opts.maxEventsSpecified ? "maxEvents" : "maxSimSteps";
    } else if (hitStopIf) {
        result.stoppedByCondition = true;
        result.truncationReason = "stop_if";
    }

    return result;
}

} // namespace bng::engine
