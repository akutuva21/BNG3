#include "nfnext/from_bng.hpp"

#include "ternary_match_count.hpp"

#include "compile/CompiledModel.hpp"
#include "compile/DelaySupport.hpp"
#include "compile/RuleUnitConversion.hpp"
#include "compile/UnitAnalysis.hpp"
#include "compile/energy/BarrierTable.hpp"
#include "compile/energy/DrivenEnergy.hpp"
#include "nfnext/compiler.hpp"
#include "nfnext/counter_rng.hpp"
#include "nfnext/function_vm.hpp"
#include "nfnext/generic_matcher.hpp"
#include "nfnext/incremental_index.hpp"
#include "nfnext/transformation.hpp"
#include "units/Unit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace nfnext {
namespace {

using detail::TernaryMatchCount;

using BngPattern = bng::compile::Pattern;
using BngPatternSide = bng::compile::PatternSide;
using BngMutationKind = bng::compile::MutationKind;

using BondEndpoint = std::tuple<std::size_t, std::size_t, std::size_t>;

// Helper to check whether a resolved expression tree contains any delay() call.
// Used to reject nested delay(delay(...), ...) and delay() inside delay durations.
bool resolvedExpressionUsesDelay(const bng::compile::ResolvedExpression& expression) {
    if (expression.kind == bng::compile::ResolvedExpressionKind::BuiltinCall &&
        expression.builtin == bng::compile::BuiltinFunction::Delay) {
        return true;
    }
    for (const auto& argument : expression.arguments) {
        if (resolvedExpressionUsesDelay(argument)) return true;
    }
    return false;
}

bool resolvedExpressionUsesArrhenius(const bng::compile::ResolvedExpression& expression) {
    if (expression.kind == bng::compile::ResolvedExpressionKind::BuiltinCall &&
        expression.builtin == bng::compile::BuiltinFunction::Arrhenius) {
        return true;
    }
    for (const auto& argument : expression.arguments) {
        if (resolvedExpressionUsesArrhenius(argument)) return true;
    }
    return false;
}

bool patternHasMultiBondSite(const BngPattern& pattern) {
    for (const auto& molecule : pattern.molecules()) {
        for (const auto& site : molecule.sites) {
            if (site.bondConstraints.size() > 1) return true;
        }
    }
    return false;
}

std::vector<bng::compile::PatternBondDescriptor> patternBonds(
    const bng::compile::PatternSiteDescriptor& site) {
    if (!site.bondConstraints.empty()) return site.bondConstraints;
    return {{site.bondConstraint, site.bondKind, site.bondGroup}};
}

bng::compile::BondConstraintKind normalizedBondKind(
    bng::compile::BondConstraintKind kind) {
    return kind == bng::compile::BondConstraintKind::Unspecified
               ? bng::compile::BondConstraintKind::Unbound
               : kind;
}

bool moleculePatternShapeMatches(const BngPattern& left, std::size_t leftIndex,
                                 const BngPattern& right, std::size_t rightIndex) {
    const auto& leftMolecule = left.molecules()[leftIndex];
    const auto& rightMolecule = right.molecules()[rightIndex];
    const auto leftCompartment = leftMolecule.compartment.empty()
                                     ? left.compartment()
                                     : leftMolecule.compartment;
    const auto rightCompartment = rightMolecule.compartment.empty()
                                      ? right.compartment()
                                      : rightMolecule.compartment;
    if (leftMolecule.moleculeType != rightMolecule.moleculeType ||
        leftCompartment != rightCompartment ||
        leftMolecule.sites.size() != rightMolecule.sites.size())
        return false;
    for (std::size_t siteIndex = 0; siteIndex < leftMolecule.sites.size(); ++siteIndex) {
        const auto& leftSite = leftMolecule.sites[siteIndex];
        const auto& rightSite = rightMolecule.sites[siteIndex];
        if (leftSite.componentName != rightSite.componentName ||
            leftSite.stateConstraint != rightSite.stateConstraint ||
            leftSite.label != rightSite.label)
            return false;
        const auto leftBonds = patternBonds(leftSite);
        const auto rightBonds = patternBonds(rightSite);
        if (leftBonds.size() != rightBonds.size()) return false;
        for (std::size_t bondIndex = 0; bondIndex < leftBonds.size(); ++bondIndex) {
            if (normalizedBondKind(leftBonds[bondIndex].kind) !=
                normalizedBondKind(rightBonds[bondIndex].kind))
                return false;
        }
    }
    return true;
}

bool exactBondRelationMatches(const BngPattern& left, const BngPattern& right,
                              const std::vector<std::size_t>& mapping,
                              const std::vector<bool>& assigned) {
    for (std::size_t leftMolecule = 0; leftMolecule < mapping.size(); ++leftMolecule) {
        if (!assigned[leftMolecule]) continue;
        for (std::size_t rightMolecule = 0; rightMolecule <= leftMolecule;
             ++rightMolecule) {
            if (!assigned[rightMolecule]) continue;
            const auto& leftSites = left.molecules()[leftMolecule].sites;
            const auto& rightSites = right.molecules()[mapping[leftMolecule]].sites;
            const auto& leftOtherSites = left.molecules()[rightMolecule].sites;
            const auto& rightOtherSites = right.molecules()[mapping[rightMolecule]].sites;
            for (std::size_t site = 0; site < leftSites.size(); ++site) {
                const auto leftBonds = patternBonds(leftSites[site]);
                const auto rightBonds = patternBonds(rightSites[site]);
                for (std::size_t otherSite = 0; otherSite < leftOtherSites.size();
                     ++otherSite) {
                    const auto leftOtherBonds = patternBonds(leftOtherSites[otherSite]);
                    const auto rightOtherBonds = patternBonds(rightOtherSites[otherSite]);
                    for (std::size_t bond = 0; bond < leftBonds.size(); ++bond) {
                        if (leftBonds[bond].kind != bng::compile::BondConstraintKind::Exact)
                            continue;
                        for (std::size_t otherBond = 0;
                             otherBond < leftOtherBonds.size(); ++otherBond) {
                            if (leftOtherBonds[otherBond].kind !=
                                bng::compile::BondConstraintKind::Exact)
                                continue;
                            const bool sameLeft =
                                leftBonds[bond].group.value ==
                                leftOtherBonds[otherBond].group.value;
                            const bool sameRight =
                                rightBonds[bond].group.value ==
                                rightOtherBonds[otherBond].group.value;
                            if (sameLeft != sameRight) return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

std::optional<std::vector<std::size_t>> patternMoleculeMapping(
    const BngPattern& left, const BngPattern& right) {
    if (left.molecules().size() != right.molecules().size() ||
        left.compartmentIsPrefix() != right.compartmentIsPrefix())
        return std::nullopt;
    const std::size_t count = left.molecules().size();
    if (left == right) {
        std::vector<std::size_t> identity(count);
        for (std::size_t index = 0; index < count; ++index) identity[index] = index;
        return identity;
    }

    std::vector<std::vector<std::size_t>> candidates(count);
    std::vector<std::size_t> order(count);
    for (std::size_t leftIndex = 0; leftIndex < count; ++leftIndex) {
        order[leftIndex] = leftIndex;
        for (std::size_t rightIndex = 0; rightIndex < count; ++rightIndex) {
            if (moleculePatternShapeMatches(left, leftIndex, right, rightIndex))
                candidates[leftIndex].push_back(rightIndex);
        }
        if (candidates[leftIndex].empty()) return std::nullopt;
    }
    std::stable_sort(order.begin(), order.end(), [&](auto first, auto second) {
        return candidates[first].size() < candidates[second].size();
    });

    std::vector<std::size_t> mapping(count, 0);
    std::vector<bool> assigned(count, false);
    std::vector<bool> used(count, false);
    std::function<bool(std::size_t)> visit = [&](std::size_t depth) {
        if (depth == count) return true;
        const auto leftIndex = order[depth];
        for (const auto rightIndex : candidates[leftIndex]) {
            if (used[rightIndex]) continue;
            mapping[leftIndex] = rightIndex;
            assigned[leftIndex] = true;
            used[rightIndex] = true;
            if (exactBondRelationMatches(left, right, mapping, assigned) &&
                visit(depth + 1))
                return true;
            assigned[leftIndex] = false;
            used[rightIndex] = false;
        }
        return false;
    };
    if (!visit(0)) return std::nullopt;
    return mapping;
}

void issue(BngLoweringResult& result, BngLoweringSeverity severity,
           std::string entity, std::string message) {
    result.issues.push_back({severity, std::move(entity), std::move(message)});
}

bool validateNFnextIdPacking(const bng::compile::CompiledModel& source,
                             BngLoweringResult& result) {
    for (std::size_t moleculeIndex = 0;
         moleculeIndex < source.moleculeTypes().size(); ++moleculeIndex) {
        const auto& molecule = source.moleculeTypes()[moleculeIndex];
        if (!molecule.id.valid() || molecule.id.value() != moleculeIndex ||
            molecule.index != moleculeIndex || source.moleculeType(molecule.id) != &molecule) {
            issue(result, BngLoweringSeverity::Error, molecule.name,
                  "molecule type ID is not its canonical declaration index");
            return false;
        }
        if (moleculeIndex > static_cast<std::size_t>(std::numeric_limits<TypeId>::max())) {
            issue(result, BngLoweringSeverity::Error, molecule.name,
                  "molecule type index exceeds NFIR v5 uint32 type capacity");
            return false;
        }

        for (std::size_t componentIndex = 0;
             componentIndex < molecule.components.size(); ++componentIndex) {
            const auto& component = molecule.components[componentIndex];
            const auto entity = molecule.name + "." + component.name;
            if (!component.id.valid() || component.id.moleculeType != molecule.id ||
                component.id.index != componentIndex ||
                source.component(component.id) != &component) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "component ID is not its canonical molecule-local declaration index");
                return false;
            }
            if (componentIndex > static_cast<std::size_t>(
                                    std::numeric_limits<std::uint16_t>::max())) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "component index exceeds NFIR v5 uint16 site capacity");
                return false;
            }

            for (std::size_t stateIndex = 0;
                 stateIndex < component.stateNames.size(); ++stateIndex) {
                if (stateIndex > static_cast<std::size_t>(
                                     std::numeric_limits<std::int32_t>::max()) ||
                    source.stateName({component.id, stateIndex}) == nullptr) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "state ID is not representable by NFIR v5 int32 state values");
                    return false;
                }
            }
        }
    }
    return true;
}

std::optional<double> constantExpression(
    const bng::compile::ResolvedExpression& expression,
    const bng::compile::CompiledModel& model) {
    using Kind = bng::compile::ResolvedExpressionKind;
    using Unary = bng::compile::UnaryOp;
    using Binary = bng::compile::BinaryOp;
    using Builtin = bng::compile::BuiltinFunction;

    const auto finiteOpt = [](double v) -> std::optional<double> {
        return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
    };
    const auto isTruthy = [](double v) -> bool {
        return v != 0.0 && !std::isnan(v);
    };

    switch (expression.kind) {
    case Kind::Number:
        return finiteOpt(expression.numberValue);
    case Kind::ParameterRef:
        if (expression.symbol && expression.symbol->kind == bng::compile::SymbolKind::Parameter) {
            const auto* parameter = model.parameter(
                bng::compile::ParameterId::fromDenseIndex(expression.symbol->index));
            if (parameter && !parameter->timeDependent && parameter->constantValue)
                return finiteOpt(*parameter->constantValue);
        }
        return std::nullopt;
    case Kind::Unary: {
        if (expression.arguments.size() != 1 || !expression.unaryOp) return std::nullopt;
        const auto value = constantExpression(expression.arguments.front(), model);
        if (!value) return std::nullopt;
        switch (*expression.unaryOp) {
        case Unary::Plus: return finiteOpt(*value);
        case Unary::Negate: return finiteOpt(-*value);
        case Unary::LogicalNot: return isTruthy(*value) ? 0.0 : 1.0;
        case Unary::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case Kind::Binary: {
        if (expression.arguments.size() != 2 || !expression.binaryOp) return std::nullopt;
        const auto left = constantExpression(expression.arguments[0], model);
        if (!left) return std::nullopt;
        if (*expression.binaryOp == Binary::LogicalAnd) {
            if (!isTruthy(*left)) return 0.0;
            const auto right = constantExpression(expression.arguments[1], model);
            return right ? std::optional<double>(isTruthy(*right) ? 1.0 : 0.0) : std::nullopt;
        }
        if (*expression.binaryOp == Binary::LogicalOr) {
            if (isTruthy(*left)) return 1.0;
            const auto right = constantExpression(expression.arguments[1], model);
            return right ? std::optional<double>(isTruthy(*right) ? 1.0 : 0.0) : std::nullopt;
        }
        const auto right = constantExpression(expression.arguments[1], model);
        if (!right) return std::nullopt;
        switch (*expression.binaryOp) {
        case Binary::Add: return finiteOpt(*left + *right);
        case Binary::Subtract: return finiteOpt(*left - *right);
        case Binary::Multiply: return finiteOpt(*left * *right);
        case Binary::Divide: return *right == 0.0 ? std::nullopt : finiteOpt(*left / *right);
        case Binary::Modulo: return *right == 0.0 ? std::nullopt : finiteOpt(std::fmod(*left, *right));
        case Binary::Power: return finiteOpt(std::pow(*left, *right));
        case Binary::Less: return *left < *right ? 1.0 : 0.0;
        case Binary::LessEqual: return *left <= *right ? 1.0 : 0.0;
        case Binary::Greater: return *left > *right ? 1.0 : 0.0;
        case Binary::GreaterEqual: return *left >= *right ? 1.0 : 0.0;
        case Binary::Equal: return *left == *right ? 1.0 : 0.0;
        case Binary::NotEqual: return *left != *right ? 1.0 : 0.0;
        case Binary::LogicalAnd:
        case Binary::LogicalOr:
            return std::nullopt;
        case Binary::LogicalXor: return (isTruthy(*left) != isTruthy(*right)) ? 1.0 : 0.0;
        case Binary::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case Kind::BuiltinCall: {
        if (!expression.builtin) return std::nullopt;
        if (*expression.builtin == Builtin::If) {
            if (expression.arguments.size() != 3) return std::nullopt;
            const auto cond = constantExpression(expression.arguments[0], model);
            if (!cond) return std::nullopt;
            return constantExpression(
                expression.arguments[isTruthy(*cond) ? 1 : 2], model);
        }
        std::vector<double> args;
        for (const auto& argument : expression.arguments) {
            const auto value = constantExpression(argument, model);
            if (!value) return std::nullopt;
            args.push_back(*value);
        }
        if (*expression.builtin == Builtin::Pi && args.empty()) return std::acos(-1.0);
        if (*expression.builtin == Builtin::E && args.empty()) return std::exp(1.0);
        if (args.size() == 1) {
            switch (*expression.builtin) {
            case Builtin::Abs: return finiteOpt(std::fabs(args[0]));
            case Builtin::Exp: return finiteOpt(std::exp(args[0]));
            case Builtin::Ln: return finiteOpt(std::log(args[0]));
            case Builtin::Log10: return finiteOpt(std::log10(args[0]));
            case Builtin::Log2: return finiteOpt(std::log2(args[0]));
            case Builtin::Sqrt: return finiteOpt(std::sqrt(args[0]));
            case Builtin::Sin: return finiteOpt(std::sin(args[0]));
            case Builtin::Cos: return finiteOpt(std::cos(args[0]));
            case Builtin::Tan: return finiteOpt(std::tan(args[0]));
            case Builtin::Sinh: return finiteOpt(std::sinh(args[0]));
            case Builtin::Cosh: return finiteOpt(std::cosh(args[0]));
            case Builtin::Tanh: return finiteOpt(std::tanh(args[0]));
            case Builtin::Floor: return finiteOpt(std::floor(args[0]));
            case Builtin::Ceil: return finiteOpt(std::ceil(args[0]));
            case Builtin::Rint: return finiteOpt(bng::compile::evaluateRintHalfUp(args[0]));
            default: break;
            }
        }
        if (*expression.builtin == Builtin::Min && !args.empty()) {
            double value = args.front();
            for (double arg : args) {
                if (std::isnan(value) || std::isnan(arg)) return std::nullopt;
                value = std::min(value, arg);
            }
            return finiteOpt(value);
        }
        if (*expression.builtin == Builtin::Max && !args.empty()) {
            double value = args.front();
            for (double arg : args) {
                if (std::isnan(value) || std::isnan(arg)) return std::nullopt;
                value = std::max(value, arg);
            }
            return finiteOpt(value);
        }
        if (*expression.builtin == Builtin::Sum && !args.empty()) {
            double value = 0.0;
            for (double arg : args) value += arg;
            return finiteOpt(value);
        }
        if (*expression.builtin == Builtin::Avg && !args.empty()) {
            const double invCount = 1.0 / static_cast<double>(args.size());
            double value = 0.0;
            for (double arg : args) value += arg * invCount;
            return finiteOpt(value);
        }
        if (*expression.builtin == Builtin::Arrhenius && args.size() >= 2) {
            // BNGL Arrhenius(phi, Ea): base rate exp(-Ea) in canonical RT==1
            // convention when no deltaG/barrier/driving modulation applies.
            return finiteOpt(std::exp(-args[1]));
        }
        return std::nullopt;
    }
    default:
        return std::nullopt;
    }
}

std::optional<bng::compile::ResolvedExpression> expandZeroArgumentRateFunctions(
    const bng::compile::ResolvedExpression& expression,
    const bng::compile::CompiledModel& model,
    std::set<std::size_t>& activeFunctions) {
    using Kind = bng::compile::ResolvedExpressionKind;
    if (expression.kind == Kind::FunctionRef) {
        if (!expression.symbol ||
            expression.symbol->kind != bng::compile::SymbolKind::Function ||
            !expression.arguments.empty())
            return std::nullopt;
        const auto index = expression.symbol->index;
        const auto* function = model.function(
            bng::compile::FunctionId::fromDenseIndex(index));
        if (!function || function->id.value() != index ||
            !function->arguments.empty() || !activeFunctions.insert(index).second)
            return std::nullopt;
        auto expanded = expandZeroArgumentRateFunctions(
            function->expression, model, activeFunctions);
        activeFunctions.erase(index);
        return expanded;
    }
    auto expanded = expression;
    expanded.arguments.clear();
    expanded.arguments.reserve(expression.arguments.size());
    for (const auto& argument : expression.arguments) {
        auto child = expandZeroArgumentRateFunctions(
            argument, model, activeFunctions);
        if (!child) return std::nullopt;
        expanded.arguments.push_back(std::move(*child));
    }
    return expanded;
}

double energyFactorValue(const bng::compile::CompiledEnergyFactor& ep,
                         const bng::compile::CompiledModel& source) {
    if (ep.evaluatedValue) return *ep.evaluatedValue;
    std::set<std::size_t> activeFunctions;
    if (const auto expanded = expandZeroArgumentRateFunctions(
            source.expandFunctions(ep.expression), source, activeFunctions)) {
        if (const auto value = constantExpression(*expanded, source)) return *value;
    }
    if (const auto value = constantExpression(ep.expression, source)) return *value;
    return 0.0;
}

// A dynamic energy factor has no static value. Its expression must be
// evaluated against runtime state instead of being folded into a constant
// rate; folding it to zero would silently change the model semantics.
bool isDynamicEnergyFactor(const bng::compile::CompiledEnergyFactor& ep,
                           const bng::compile::CompiledModel& source) {
    if (ep.evaluatedValue) return false;
    std::set<std::size_t> activeFunctions;
    if (const auto expanded = expandZeroArgumentRateFunctions(
            source.expandFunctions(ep.expression), source, activeFunctions)) {
        if (constantExpression(*expanded, source)) return false;
    }
    return !constantExpression(ep.expression, source);
}

struct FlattenedPattern {
    PatternIR pattern;
    std::vector<std::size_t> patternOffsets;
};

std::optional<std::string> observableRateExpression(
    const bng::compile::ResolvedExpression& expression,
    const bng::compile::CompiledModel& model,
    std::set<std::size_t>& observableIds,
    const std::vector<bng::compile::CompiledLocalScope>* localScopes = nullptr,
    const FlattenedPattern* flattened = nullptr,
    std::vector<LocalObservableBinding>* localBindings = nullptr,
    std::vector<DelaySlotIR>* delaySlots = nullptr) {
    using Kind = bng::compile::ResolvedExpressionKind;
    using Unary = bng::compile::UnaryOp;
    using Binary = bng::compile::BinaryOp;

    if (const auto constant = constantExpression(expression, model)) {
        if (!std::isfinite(*constant)) return std::nullopt;
        std::ostringstream out;
        out.precision(17);
        if (*constant < 0.0) {
            out << '(' << *constant << ')';
        } else {
            out << (*constant == 0.0 ? 0.0 : *constant);
        }
        return out.str();
    }
    switch (expression.kind) {
    case Kind::ObservableRef: {
        if (!expression.symbol ||
            expression.symbol->kind != bng::compile::SymbolKind::Observable)
            return std::nullopt;
        const auto index = expression.symbol->index;
        const auto* observable = model.observable(
            bng::compile::ObservableId::fromDenseIndex(index));
        if (!observable || observable->id.value() != index ||
            (observable->kind != bng::compile::ObservableKind::Molecules &&
             observable->kind != bng::compile::ObservableKind::Species))
            return std::nullopt;
        if (!expression.arguments.empty()) {
            // Local observable reference: must bind to a reactant local scope.
            if (expression.arguments.size() != 1 ||
                expression.arguments.front().kind != Kind::LocalRef ||
                localScopes == nullptr || flattened == nullptr || localBindings == nullptr) {
                return std::nullopt;
            }
            const auto& localName = expression.arguments.front().localName;
            const bng::compile::CompiledLocalScope* matchedScope = nullptr;
            for (const auto& scope : *localScopes) {
                if (scope.name == localName && scope.side == BngPatternSide::Reactant) {
                    matchedScope = &scope;
                    break;
                }
            }
            if (!matchedScope || matchedScope->patternIndex >= flattened->patternOffsets.size()) {
                return std::nullopt;
            }
            const bool isMolScope =
                matchedScope->kind == bng::compile::LocalScopeKind::Molecule;
            const std::size_t reactantNode =
                flattened->patternOffsets[matchedScope->patternIndex] +
                (isMolScope ? matchedScope->moleculeOccurrence.value_or(0) : 0);
            if (reactantNode >= flattened->pattern.nodes.size()) return std::nullopt;
            for (const auto& existing : *localBindings) {
                if (existing.observable_index == index &&
                    existing.reactant_node == reactantNode &&
                    existing.molecule_scope == isMolScope) {
                    return "local_obs_" + std::to_string(existing.slot);
                }
            }
            const auto slot = static_cast<std::uint32_t>(localBindings->size());
            localBindings->push_back(LocalObservableBinding{slot, index, reactantNode, isMolScope});
            return "local_obs_" + std::to_string(slot);
        }
        observableIds.insert(index);
        return "observable_" + std::to_string(index);
    }
    case Kind::Unary: {
        if (!expression.unaryOp || expression.arguments.size() != 1)
            return std::nullopt;
        const auto child = observableRateExpression(
            expression.arguments.front(), model, observableIds,
            localScopes, flattened, localBindings, delaySlots);
        if (!child) return std::nullopt;
        if (*expression.unaryOp == Unary::Negate) return "(-" + *child + ")";
        if (*expression.unaryOp == Unary::Plus) return "(" + *child + ")";
        if (*expression.unaryOp == Unary::LogicalNot) return "if(" + *child + ",0,1)";
        return std::nullopt;
    }
    case Kind::Binary: {
        if (!expression.binaryOp || expression.arguments.size() != 2)
            return std::nullopt;
        const auto left = observableRateExpression(
            expression.arguments[0], model, observableIds,
            localScopes, flattened, localBindings, delaySlots);
        const auto right = observableRateExpression(
            expression.arguments[1], model, observableIds,
            localScopes, flattened, localBindings, delaySlots);
        if (!left || !right) return std::nullopt;
        if (*expression.binaryOp == Binary::LogicalAnd) {
            return "if(" + *left + ",if(" + *right + ",1,0),0)";
        }
        if (*expression.binaryOp == Binary::LogicalOr) {
            return "if(" + *left + ",1,if(" + *right + ",1,0))";
        }
        if (*expression.binaryOp == Binary::LogicalXor) {
            return "if(" + *left + ",if(" + *right + ",0,1),if(" + *right + ",1,0))";
        }
        const char* operation = nullptr;
        switch (*expression.binaryOp) {
        case Binary::Add: operation = "+"; break;
        case Binary::Subtract: operation = "-"; break;
        case Binary::Multiply: operation = "*"; break;
        case Binary::Divide: operation = "/"; break;
        case Binary::Power: operation = "^"; break;
        case Binary::Less: operation = "<"; break;
        case Binary::LessEqual: operation = "<="; break;
        case Binary::Greater: operation = ">"; break;
        case Binary::GreaterEqual: operation = ">="; break;
        case Binary::Equal: operation = "=="; break;
        case Binary::NotEqual: operation = "!="; break;
        default: return std::nullopt;
        }
        if (*expression.binaryOp == Binary::Power) {
            return "((" + *left + ")^(" + *right + "))";
        }
        return "(" + *left + operation + *right + ")";
    }
    case Kind::BuiltinCall: {
        if (!expression.builtin) return std::nullopt;
        if (*expression.builtin == bng::compile::BuiltinFunction::Delay) {
            if (expression.arguments.size() != 2 || delaySlots == nullptr) {
                return std::nullopt;
            }
            // Reject nested delay() or local-argument delay().
            if (resolvedExpressionUsesDelay(expression.arguments[0]) ||
                resolvedExpressionUsesDelay(expression.arguments[1])) {
                return std::nullopt;
            }
            const auto lag = constantExpression(expression.arguments[1], model);
            if (!lag || !std::isfinite(*lag) || *lag < 0.0) {
                return std::nullopt;
            }
            if (*lag == 0.0) {
                // Zero-lag delay(expr, 0) lowers directly to instantaneous expr.
                const auto inner = observableRateExpression(
                    expression.arguments[0], model, observableIds,
                    nullptr, nullptr, nullptr, nullptr);
                if (!inner) return std::nullopt;
                return "(" + *inner + ")";
            }
            std::set<std::size_t> innerObsIds;
            const auto inner = observableRateExpression(
                expression.arguments[0], model, innerObsIds,
                nullptr, nullptr, nullptr, nullptr);
            if (!inner) return std::nullopt;
            const auto slotId = static_cast<std::uint32_t>(delaySlots->size());
            DelaySlotIR slot;
            slot.slot = slotId;
            slot.lag = *lag;
            slot.expression = *inner;
            slot.observable_ids.reserve(innerObsIds.size());
            for (const auto oid : innerObsIds) {
                slot.observable_ids.push_back(static_cast<ObservableId>(oid));
            }
            delaySlots->push_back(std::move(slot));
            return "delay_slot_" + std::to_string(slotId);
        }
        if (*expression.builtin == bng::compile::BuiltinFunction::Log10 &&
            expression.arguments.size() == 1) {
            const auto child = observableRateExpression(
                expression.arguments.front(), model, observableIds,
                localScopes, flattened, localBindings, delaySlots);
            if (!child) return std::nullopt;
            return "(log(" + *child + ")/log(10))";
        }
        if (*expression.builtin == bng::compile::BuiltinFunction::Log2 &&
            expression.arguments.size() == 1) {
            const auto child = observableRateExpression(
                expression.arguments.front(), model, observableIds,
                localScopes, flattened, localBindings, delaySlots);
            if (!child) return std::nullopt;
            return "(log(" + *child + ")/log(2))";
        }
        const char* name = nullptr;
        std::size_t arity = 0;
        switch (*expression.builtin) {
        case bng::compile::BuiltinFunction::Exp: name = "exp"; arity = 1; break;
        case bng::compile::BuiltinFunction::Ln: name = "log"; arity = 1; break;
        case bng::compile::BuiltinFunction::Sqrt: name = "sqrt"; arity = 1; break;
        case bng::compile::BuiltinFunction::Sin: name = "sin"; arity = 1; break;
        case bng::compile::BuiltinFunction::Cos: name = "cos"; arity = 1; break;
        case bng::compile::BuiltinFunction::Tan: name = "tan"; arity = 1; break;
        case bng::compile::BuiltinFunction::Abs: name = "abs"; arity = 1; break;
        case bng::compile::BuiltinFunction::Min: name = "min"; arity = 2; break;
        case bng::compile::BuiltinFunction::Max: name = "max"; arity = 2; break;
        case bng::compile::BuiltinFunction::If: name = "if"; arity = 3; break;
        default:
            // Builtins without a FunctionVM counterpart (time, tables,
            // variadic reductions) stay unrepresentable rather than being
            // approximated.
            return std::nullopt;
        }
        if (expression.arguments.size() != arity) return std::nullopt;
        std::vector<std::string> arguments;
        arguments.reserve(arity);
        for (const auto& argument : expression.arguments) {
            const auto child = observableRateExpression(
                argument, model, observableIds,
                localScopes, flattened, localBindings, delaySlots);
            if (!child) return std::nullopt;
            arguments.push_back(*child);
        }
        std::ostringstream out;
        out << name << '(';
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            if (i != 0) out << ',';
            out << arguments[i];
        }
        out << ')';
        return out.str();
    }
    default:
        return std::nullopt;
    }
}

bool appendPattern(const BngPattern& source, PatternIR& destination,
                   BngLoweringResult& result, const std::string& entity,
                   std::size_t& firstNode,
                   bool unspecifiedBondIsUnbound = false,
                   const bng::compile::CompiledModel* sourceModel = nullptr) {
    if (!source.isResolved()) {
        issue(result, BngLoweringSeverity::Error, entity,
              "pattern is not fully symbol-resolved");
        return false;
    }
    std::optional<CompartmentId> patternCompId;
    bool isSurfaceSpeciesPrefix = false;
    bool isSpeciesPrefix = false;
    if (source.compartmentId().has_value()) {
        patternCompId = static_cast<CompartmentId>(source.compartmentId()->value());
        if (sourceModel && source.compartmentIsPrefix()) {
            isSpeciesPrefix = true;
            const auto* comp = sourceModel->compartment(*source.compartmentId());
            if (comp && comp->dimension == 2) {
                isSurfaceSpeciesPrefix = true;
            }
        }
    }
    const bool anyMolHasComp = std::any_of(
        source.molecules().begin(), source.molecules().end(),
        [](const auto& m) { return !m.compartment.empty(); });
    const bool inheritPatternComp =
        patternCompId.has_value() && !isSurfaceSpeciesPrefix &&
        (isSpeciesPrefix || !anyMolHasComp);
    firstNode = destination.nodes.size();
    std::map<std::size_t, std::vector<std::pair<std::size_t, std::uint32_t>>> exactBonds;
    for (const auto& molecule : source.molecules()) {
        if (!molecule.moleculeTypeId) {
            issue(result, BngLoweringSeverity::Error, entity, "pattern molecule has no typed molecule ID");
            return false;
        }
        const auto node = destination.addNode(static_cast<TypeId>(molecule.moleculeTypeId->value()));
        std::optional<CompartmentId> molCompId;
        if (!molecule.compartment.empty() && molecule.compartmentId.has_value()) {
            molCompId = static_cast<CompartmentId>(molecule.compartmentId->value());
        } else if (inheritPatternComp) {
            molCompId = patternCompId;
        }
        destination.node(node).compartment = molCompId;
        const auto* molDecl = sourceModel ? sourceModel->moleculeType(*molecule.moleculeTypeId) : nullptr;
        for (const auto& site : molecule.sites) {
            if (!site.componentType) {
                issue(result, BngLoweringSeverity::Error, entity, "pattern site has no typed component ID");
                return false;
            }
            const auto siteIndex = static_cast<std::uint32_t>(site.componentType->index);
            bool emittedConstraintOrBond = false;
            const auto& state = site.stateConstraintResolved;
            if (state.kind == bng::compile::StateConstraintKind::Exact) {
                if (!state.exact) {
                    issue(result, BngLoweringSeverity::Error, entity, "exact state constraint has no state ID");
                    return false;
                }
                destination.node(node).siteState(siteIndex, static_cast<std::int32_t>(state.exact->index));
                emittedConstraintOrBond = true;
            } else if (state.kind == bng::compile::StateConstraintKind::Set) {
                std::vector<std::int32_t> states;
                for (const auto& value : state.states) states.push_back(static_cast<std::int32_t>(value.index));
                if (states.empty()) {
                    issue(result, BngLoweringSeverity::Error, entity, "empty state-set constraint");
                    return false;
                }
                destination.node(node).siteStateSet(siteIndex, std::move(states));
                emittedConstraintOrBond = true;
            }

            const auto bonds = site.bondConstraints.empty()
                ? std::vector<bng::compile::PatternBondDescriptor>{
                      {site.bondConstraint, site.bondKind, site.bondGroup}}
                : site.bondConstraints;
            if (bonds.size() > 1) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "multi-bond single site is not supported in NFnext lowering");
                return false;
            }
            for (const auto& bond : bonds) {
                switch (bond.kind) {
                case bng::compile::BondConstraintKind::Unspecified:
                    if (unspecifiedBondIsUnbound) {
                        destination.node(node).siteFree(siteIndex);
                        emittedConstraintOrBond = true;
                    }
                    break;
                case bng::compile::BondConstraintKind::Any:
                    break;
                case bng::compile::BondConstraintKind::Unbound:
                    destination.node(node).siteFree(siteIndex);
                    emittedConstraintOrBond = true;
                    break;
                case bng::compile::BondConstraintKind::Bound:
                    destination.node(node).siteBound(siteIndex);
                    emittedConstraintOrBond = true;
                    break;
                case bng::compile::BondConstraintKind::Exact:
                    exactBonds[bond.group.value].push_back({node, siteIndex});
                    emittedConstraintOrBond = true;
                    break;
                }
            }
            // Preserve duplicate-site multiplicity when a site carries only wildcard state/bond
            // constraints (e.g. A(b!?) or A(p~?!?) on duplicate sites) so matchers enumerate all
            // equivalent site instances regardless of whether the site declares states.
            if (!emittedConstraintOrBond && molDecl != nullptr &&
                siteIndex < molDecl->components.size()) {
                std::size_t sameNameCount = 0;
                for (const auto& c : molDecl->components) {
                    if (c.name == molDecl->components[siteIndex].name) ++sameNameCount;
                }
                if (sameNameCount > 1) {
                    destination.node(node).siteAnyBond(siteIndex);
                }
            }
        }
    }
    if (isSpeciesPrefix && patternCompId.has_value() && !source.molecules().empty()) {
        destination.species_compartments.emplace_back(firstNode, *patternCompId);
    }
    for (const auto& [group, endpoints] : exactBonds) {
        if (endpoints.size() != 2) {
            std::ostringstream message;
            message << "exact bond group " << group << " has " << endpoints.size()
                    << " endpoints; NFIR requires exactly two";
            issue(result, BngLoweringSeverity::Error, entity, message.str());
            return false;
        }
        destination.requireBond(endpoints[0].first, endpoints[0].second,
                                endpoints[1].first, endpoints[1].second);
    }
    // A single BNGL pattern denotes one complex even when some bonds are
    // unspecified. Preserve that relation; '+' boundaries are added separately
    // by flattenReactants as DifferentComplex constraints.
    for (std::size_t moleculeOffset = 1;
         moleculeOffset < source.molecules().size(); ++moleculeOffset) {
        destination.requireSameComplex(firstNode, firstNode + moleculeOffset);
    }
    return true;
}

std::optional<FlattenedPattern> flattenReactants(
    const std::vector<BngPattern>& patterns, BngLoweringResult& result,
    const std::string& entity, bool unspecifiedBondIsUnbound = false,
    const bng::compile::CompiledModel* sourceModel = nullptr) {
    const auto maxNodeIndex = static_cast<std::size_t>(
        std::numeric_limits<std::uint16_t>::max());
    const auto maxNodeCount = maxNodeIndex + 1;
    std::size_t nodeCount = 0;
    for (const auto& pattern : patterns) {
        const auto patternNodeCount = pattern.molecules().size();
        if (patternNodeCount > maxNodeCount - nodeCount) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "reactant pattern node index exceeds NFIR v5 uint16 molecularity capacity");
            return std::nullopt;
        }
        nodeCount += patternNodeCount;
    }

    FlattenedPattern flattened;
    flattened.patternOffsets.reserve(patterns.size());
    std::vector<std::size_t> representatives;
    for (const auto& pattern : patterns) {
        std::size_t first = 0;
        flattened.patternOffsets.push_back(flattened.pattern.nodes.size());
        if (!appendPattern(pattern, flattened.pattern, result, entity, first,
                           unspecifiedBondIsUnbound, sourceModel))
            return std::nullopt;
        representatives.push_back(first);
    }
    // A '+' between reactant patterns denotes distinct reactant complexes.
    for (std::size_t i = 0; i < patterns.size(); ++i) {
        if (patterns[i].molecules().empty()) continue;
        for (std::size_t j = i + 1; j < patterns.size(); ++j) {
            if (patterns[j].molecules().empty()) continue;
            flattened.pattern.requireDifferentComplex(representatives[i], representatives[j]);
        }
    }
    return flattened;
}

std::optional<PatternNodeId> nodeFor(const bng::compile::PatternMoleculeRef& ref,
                                     const FlattenedPattern& pattern) {
    if (ref.side != BngPatternSide::Reactant || ref.patternIndex >= pattern.patternOffsets.size())
        return std::nullopt;
    return static_cast<PatternNodeId>(pattern.patternOffsets[ref.patternIndex] + ref.moleculeIndex);
}

std::optional<PatternNodeId> nodeFor(const bng::compile::PatternSiteRef& ref,
                                     const FlattenedPattern& pattern) {
    return nodeFor(bng::compile::PatternMoleculeRef{ref.side, ref.patternIndex, ref.moleculeIndex}, pattern);
}

void addPredicates(const PatternIR& pattern, std::vector<PredicateIR>& predicates) {
    for (std::size_t nodeIndex = 0; nodeIndex < pattern.nodes.size(); ++nodeIndex) {
        const auto& node = pattern.nodes[nodeIndex];
        for (const auto& constraint : node.constraints) {
            PredicateIR predicate;
            predicate.node = static_cast<PatternNodeId>(nodeIndex);
            predicate.molecule_type = node.molecule_type;
            predicate.site = static_cast<std::uint16_t>(constraint.site);
            switch (constraint.kind) {
            case PatternIR::SiteConstraintKind::State:
                predicate.kind = PredicateKind::SiteStateEq;
                predicate.value = constraint.state;
                break;
            case PatternIR::SiteConstraintKind::StateSet:
                predicate.kind = PredicateKind::SiteStateEq;
                predicate.state_set = constraint.states;
                break;
            case PatternIR::SiteConstraintKind::Free:
                predicate.kind = PredicateKind::SiteFree;
                break;
            case PatternIR::SiteConstraintKind::Bound:
                predicate.kind = PredicateKind::SiteBound;
                break;
            }
            predicates.push_back(std::move(predicate));
        }
    }
}

using MoleculeKey = std::pair<std::size_t, std::size_t>;

struct DirectionNodeMap {
    std::map<MoleculeKey, PatternNodeId> productNodes;
    std::set<MoleculeKey> createdProducts;
    std::set<PatternNodeId> mappedReactants;
};

std::vector<std::pair<bng::compile::PatternMoleculeRef,
                      bng::compile::PatternMoleculeRef>>
directionMoleculeMappings(const bng::compile::CompiledRule& rule,
                          bool reverseDirection) {
    std::vector<std::pair<bng::compile::PatternMoleculeRef,
                          bng::compile::PatternMoleculeRef>> mappings;
    mappings.reserve(rule.moleculeMappings().size());
    for (const auto& [forwardProduct, forwardReactant] : rule.moleculeMappings()) {
        if (!reverseDirection) {
            mappings.push_back({
                {BngPatternSide::Product, forwardProduct.patternIndex, forwardProduct.moleculeIndex},
                {BngPatternSide::Reactant, forwardReactant.patternIndex, forwardReactant.moleculeIndex}});
        } else {
            mappings.push_back({
                {BngPatternSide::Product, forwardReactant.patternIndex, forwardReactant.moleculeIndex},
                {BngPatternSide::Reactant, forwardProduct.patternIndex, forwardProduct.moleculeIndex}});
        }
    }
    return mappings;
}

std::optional<DirectionNodeMap> buildDirectionNodeMap(
    const bng::compile::CompiledRule& rule,
    const bng::compile::CompiledRuleDirection& direction,
    const FlattenedPattern& reactants,
    bool reverseDirection,
    BngLoweringResult& result,
    const std::string& entity) {
    DirectionNodeMap nodes;
    for (const auto& [productRef, reactantRef] :
         directionMoleculeMappings(rule, reverseDirection)) {
        const auto reactantNode = nodeFor(reactantRef, reactants);
        if (!reactantNode) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "molecule identity mapping references an unknown reactant node");
            return std::nullopt;
        }
        const MoleculeKey key{productRef.patternIndex, productRef.moleculeIndex};
        if (!nodes.productNodes.emplace(key, *reactantNode).second) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "multiple molecule mappings target the same product occurrence");
            return std::nullopt;
        }
        nodes.mappedReactants.insert(*reactantNode);
    }

    PatternNodeId nextCreated = static_cast<PatternNodeId>(reactants.pattern.nodes.size());
    for (std::size_t patternIndex = 0; patternIndex < direction.productPatterns.size(); ++patternIndex) {
        const auto& pattern = direction.productPatterns[patternIndex];
        for (std::size_t moleculeIndex = 0; moleculeIndex < pattern.molecules().size(); ++moleculeIndex) {
            const MoleculeKey key{patternIndex, moleculeIndex};
            if (nodes.productNodes.count(key) != 0) continue;
            nodes.productNodes.emplace(key, nextCreated++);
            nodes.createdProducts.insert(key);
        }
    }
    return nodes;
}

bool appendCreateActions(
    const bng::compile::CompiledRuleDirection& direction,
    const bng::compile::CompiledModel& source,
    const FlattenedPattern& reactants,
    const DirectionNodeMap& nodes,
    std::vector<ActionIR>& actions,
    std::vector<std::pair<PatternNodeId, PatternNodeId>>& createdCompartmentInherit,
    BngLoweringResult& result,
    const std::string& entity) {
    const auto effectiveMolComp = [&](const BngPattern& pat,
                                      const bng::compile::PatternMoleculeDescriptor& mol)
        -> std::optional<bng::compile::CompartmentId> {
        if (!mol.compartment.empty() && mol.compartmentId) return mol.compartmentId;
        if (pat.compartmentId()) {
            return pat.compartmentId();
        }
        return std::nullopt;
    };
    const std::size_t reactantNodeCount = reactants.pattern.nodes.size();
    for (const auto& key : nodes.createdProducts) {
        if (key.first >= direction.productPatterns.size() ||
            key.second >= direction.productPatterns[key.first].molecules().size()) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "created molecule occurrence is outside the product pattern");
            return false;
        }
        const auto& prodPattern = direction.productPatterns[key.first];
        const auto& molecule = prodPattern.molecules()[key.second];
        if (!molecule.moleculeTypeId) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "created product molecule has no typed molecule ID");
            return false;
        }
        ActionIR create;
        create.kind = ActionKind::Create;
        create.molecule_type = static_cast<TypeId>(molecule.moleculeTypeId->value());
        create.target_node = nodes.productNodes.at(key);
        actions.push_back(create);

        auto compId = effectiveMolComp(prodPattern, molecule);
        if (!compId && !source.compartments().empty()) {
            // Check surviving reactants in the same product pattern with 2D surface priority
            // so inherited compartments do not depend on molecule write order (A03-06).
            std::optional<bng::compile::CompartmentId> samePatternSurfaceComp;
            std::optional<bng::compile::CompartmentId> samePatternFirstComp;
            std::optional<PatternNodeId> samePatternReactant;
            for (std::size_t mi = 0; mi < prodPattern.molecules().size(); ++mi) {
                const MoleculeKey sibling{key.first, mi};
                if (nodes.createdProducts.count(sibling) != 0) continue;
                const auto siblingComp = effectiveMolComp(prodPattern, prodPattern.molecules()[mi]);
                if (siblingComp) {
                    const auto* c = source.compartment(*siblingComp);
                    if (c && c->dimension == 2) {
                        samePatternSurfaceComp = siblingComp;
                    } else if (!samePatternFirstComp) {
                        samePatternFirstComp = siblingComp;
                    }
                }
                const auto it = nodes.productNodes.find(sibling);
                if (it != nodes.productNodes.end() && it->second < reactantNodeCount &&
                    !samePatternReactant.has_value()) {
                    samePatternReactant = it->second;
                }
            }
            if (samePatternSurfaceComp) {
                compId = samePatternSurfaceComp;
            } else if (samePatternReactant.has_value()) {
                // Defer to runtime complex species compartment (handles membrane-anchored
                // complexes like L@EC.R@PM when only L@EC is in the pattern).
                createdCompartmentInherit.emplace_back(create.target_node, *samePatternReactant);
            } else if (samePatternFirstComp) {
                compId = samePatternFirstComp;
            } else if (reactantNodeCount > 0) {
                // Separate unbound created product: check for an explicit 2D surface across all
                // reactant patterns first (order-independent); otherwise inherit at runtime from
                // the reactant interacting set's species compartment (2D surface priority).
                std::optional<bng::compile::CompartmentId> reactantSurfaceComp;
                for (const auto& rPat : direction.reactantPatterns) {
                    if (rPat.compartmentId()) {
                        const auto* c = source.compartment(*rPat.compartmentId());
                        if (c && c->dimension == 2) {
                            reactantSurfaceComp = rPat.compartmentId();
                            break;
                        }
                    }
                    for (const auto& rMol : rPat.molecules()) {
                        if (rMol.compartmentId) {
                            const auto* c = source.compartment(*rMol.compartmentId);
                            if (c && c->dimension == 2) {
                                reactantSurfaceComp = rMol.compartmentId;
                                break;
                            }
                        }
                    }
                    if (reactantSurfaceComp) break;
                }
                if (reactantSurfaceComp) {
                    compId = reactantSurfaceComp;
                } else {
                    PatternNodeId donor = 0;
                    for (std::size_t ni = 0; ni < reactantNodeCount; ++ni) {
                        const auto* mt = source.moleculeType(
                            bng::compile::MoleculeTypeId::fromDenseIndex(
                                static_cast<std::size_t>(reactants.pattern.nodes[ni].molecule_type)));
                        if (mt && !mt->population) {
                            donor = static_cast<PatternNodeId>(ni);
                            break;
                        }
                    }
                    createdCompartmentInherit.emplace_back(create.target_node, donor);
                }
            }
        }
        if (compId) {
            ActionIR setComp;
            setComp.kind = ActionKind::SetCompartment;
            setComp.target_node = create.target_node;
            setComp.molecule_type = create.molecule_type;
            setComp.value = static_cast<std::int32_t>(compId->value());
            actions.push_back(std::move(setComp));
        }

        for (const auto& site : molecule.sites) {
            if (!site.componentType) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "created product molecule has an unresolved component");
                return false;
            }
            const auto& state = site.stateConstraintResolved;
            if (state.kind == bng::compile::StateConstraintKind::Set) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "created product molecule has a non-deterministic state-set constraint");
                return false;
            }
            if (state.kind != bng::compile::StateConstraintKind::Exact) continue;
            if (!state.exact) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "created product molecule exact state is unresolved");
                return false;
            }
            ActionIR setState;
            setState.kind = ActionKind::SetSiteState;
            setState.target_node = create.target_node;
            setState.molecule_type = create.molecule_type;
            setState.site = static_cast<std::uint16_t>(site.componentType->index);
            setState.value = static_cast<std::int32_t>(state.exact->index);
            actions.push_back(std::move(setState));
        }
    }
    return true;
}

bool appendCreatedProductBonds(
    const bng::compile::CompiledRuleDirection& direction,
    const DirectionNodeMap& nodes,
    std::vector<ActionIR>& actions,
    BngLoweringResult& result,
    const std::string& entity) {
    struct Endpoint {
        MoleculeKey molecule;
        const bng::compile::PatternMoleculeDescriptor* moleculeDescriptor = nullptr;
        const bng::compile::PatternSiteDescriptor* site = nullptr;
    };

    for (std::size_t patternIndex = 0; patternIndex < direction.productPatterns.size(); ++patternIndex) {
        const auto& pattern = direction.productPatterns[patternIndex];
        std::map<std::size_t, std::vector<Endpoint>> bonds;
        for (std::size_t moleculeIndex = 0; moleculeIndex < pattern.molecules().size(); ++moleculeIndex) {
            const auto& molecule = pattern.molecules()[moleculeIndex];
            for (const auto& site : molecule.sites) {
                const auto descriptors = site.bondConstraints.empty()
                    ? std::vector<bng::compile::PatternBondDescriptor>{
                          {site.bondConstraint, site.bondKind, site.bondGroup}}
                    : site.bondConstraints;
                for (const auto& bond : descriptors) {
                    if (bond.kind == bng::compile::BondConstraintKind::Exact) {
                        bonds[bond.group.value].push_back(
                            Endpoint{{patternIndex, moleculeIndex}, &molecule, &site});
                    }
                }
            }
        }
        for (const auto& [group, endpoints] : bonds) {
            if (endpoints.size() != 2) {
                std::ostringstream message;
                message << "product exact bond group " << group << " has "
                        << endpoints.size() << " endpoints";
                issue(result, BngLoweringSeverity::Error, entity, message.str());
                return false;
            }
            const bool firstCreated = nodes.createdProducts.count(endpoints[0].molecule) != 0;
            const bool secondCreated = nodes.createdProducts.count(endpoints[1].molecule) != 0;
            if (!firstCreated && !secondCreated) continue; // ordinary AddBond mutation owns this case
            if (!endpoints[0].moleculeDescriptor->moleculeTypeId ||
                !endpoints[0].site->componentType || !endpoints[1].site->componentType) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "product bond involving a created molecule is not fully typed");
                return false;
            }
            ActionIR bond;
            bond.kind = ActionKind::Bind;
            bond.target_node = nodes.productNodes.at(endpoints[0].molecule);
            bond.partner_node = nodes.productNodes.at(endpoints[1].molecule);
            bond.molecule_type = static_cast<TypeId>(
                endpoints[0].moleculeDescriptor->moleculeTypeId->value());
            bond.site = static_cast<std::uint16_t>(endpoints[0].site->componentType->index);
            bond.partner_site = static_cast<std::uint16_t>(endpoints[1].site->componentType->index);
            actions.push_back(std::move(bond));
        }
    }
    return true;
}

bool hasDeleteMoleculesModifier(const bng::compile::CompiledRule& rule) {
    return std::any_of(rule.modifiers().begin(), rule.modifiers().end(), [](const auto& modifier) {
        return modifier.kind == bng::compile::ModifierKind::DeleteMolecules;
    });
}

bool isWholeSpeciesDeletion(const bng::compile::CompiledRuleDirection& direction,
                            std::size_t patternIndex) {
    return std::find(direction.wholeSpeciesDeletions.begin(),
                     direction.wholeSpeciesDeletions.end(), patternIndex) !=
           direction.wholeSpeciesDeletions.end();
}

bool appendDeletionActions(
    const bng::compile::CompiledRule& rule,
    const bng::compile::CompiledRuleDirection& direction,
    const FlattenedPattern& reactants,
    const DirectionNodeMap& nodes,
    std::vector<ActionIR>& actions,
    BngLoweringResult& result,
    const std::string& entity) {
    const bool pureDegradation = direction.productPatterns.empty();
    const bool deleteMolecules = hasDeleteMoleculesModifier(rule);

    const auto appendWholeSpeciesDeletion = [&](std::size_t patternIndex) {
        if (patternIndex >= direction.reactantPatterns.size() ||
            direction.reactantPatterns[patternIndex].molecules().empty()) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "whole-species deletion has no reactant complex representative");
            return false;
        }
        const bng::compile::PatternMoleculeRef ref{
            BngPatternSide::Reactant, patternIndex, 0};
        const auto node = nodeFor(ref, reactants);
        if (!node) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "whole-species deletion could not identify a reactant complex representative");
            return false;
        }
        const auto& molecule = direction.reactantPatterns[patternIndex].molecules().front();
        if (!molecule.moleculeTypeId) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "whole-species deletion representative is not typed");
            return false;
        }
        ActionIR destroy;
        destroy.kind = ActionKind::DestroyComplex;
        destroy.target_node = *node;
        destroy.molecule_type = static_cast<TypeId>(molecule.moleculeTypeId->value());
        actions.push_back(std::move(destroy));
        return true;
    };

    if (pureDegradation && !deleteMolecules) {
        // Standard BNGL degradation removes the matched reactant species/complex,
        // including context not explicitly present in the pattern. One action per
        // '+' reactant pattern is sufficient because each pattern is a distinct
        // reactant complex in NFIR.
        for (std::size_t patternIndex = 0; patternIndex < direction.reactantPatterns.size(); ++patternIndex) {
            if (direction.reactantPatterns[patternIndex].molecules().empty()) continue;
            if (!appendWholeSpeciesDeletion(patternIndex)) return false;
        }
        return true;
    }

    // A simultaneous unmatched deletion + creation is the legacy molecule-
    // replacement case. BioNetGen's mature network engine suppresses orphaned
    // context when a molecule is replaced inside a surviving complex without an
    // explicit cleanup program. NFIR v5 has no such implicit cleanup.
    //
    // Allow the case where every unmapped reactant molecule belongs to a reactant
    // pattern with no mapped/surviving molecules (the whole pattern is being
    // removed or replaced explicitly). In that situation deletion is fully
    // determined by explicit mutations/actions and there is no surviving context
    // that could be orphaned.
    bool hasOrphanRiskUnmappedReactant = false;
    for (std::size_t patternIndex = 0; patternIndex < direction.reactantPatterns.size(); ++patternIndex) {
        const auto& pattern = direction.reactantPatterns[patternIndex];
        bool patternHasMapped = false;
        bool patternHasUnmapped = false;
        for (std::size_t moleculeIndex = 0; moleculeIndex < pattern.molecules().size(); ++moleculeIndex) {
            const bng::compile::PatternMoleculeRef ref{
                BngPatternSide::Reactant, patternIndex, moleculeIndex};
            const auto node = nodeFor(ref, reactants);
            if (!node) continue;
            if (nodes.mappedReactants.count(*node) != 0) patternHasMapped = true;
            else patternHasUnmapped = true;
        }
        if (patternHasUnmapped && patternHasMapped) {
            hasOrphanRiskUnmappedReactant = true;
            break;
        }
    }
    if (!hasDeleteMoleculesModifier(rule) && hasOrphanRiskUnmappedReactant) {
        if (!nodes.createdProducts.empty()) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "simultaneous molecule replacement requires orphan-context semantics "
                  "not yet representable in NFIR v5");
        } else {
            issue(result, BngLoweringSeverity::Error, entity,
                  "conditional partial pattern deletion is unsupported; "
                  "requires DeleteMolecules");
        }
        return false;
    }

    // The compiler resolves default whole-pattern deletion once. Remove each
    // matched species as a unit so connected, unspecified context is included.
    // DeleteMolecules deliberately bypasses this path and stays molecule-scoped.
    if (!deleteMolecules) {
        for (const auto patternIndex : direction.wholeSpeciesDeletions) {
            if (!appendWholeSpeciesDeletion(patternIndex)) return false;
        }
    }

    // DeleteMolecules and partial rule rewrites remove only explicit unmatched
    // molecule occurrences, preserving any unmatched surrounding context.
    for (std::size_t patternIndex = 0; patternIndex < direction.reactantPatterns.size(); ++patternIndex) {
        if (!deleteMolecules && isWholeSpeciesDeletion(direction, patternIndex)) continue;
        const auto& pattern = direction.reactantPatterns[patternIndex];
        for (std::size_t moleculeIndex = 0; moleculeIndex < pattern.molecules().size(); ++moleculeIndex) {
            const bng::compile::PatternMoleculeRef ref{
                BngPatternSide::Reactant, patternIndex, moleculeIndex};
            const auto node = nodeFor(ref, reactants);
            if (!node || nodes.mappedReactants.count(*node) != 0) continue;
            const auto& molecule = pattern.molecules()[moleculeIndex];
            if (!molecule.moleculeTypeId) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "deleted reactant molecule is not typed");
                return false;
            }
            ActionIR destroy;
            destroy.kind = ActionKind::Destroy;
            destroy.target_node = *node;
            destroy.molecule_type = static_cast<TypeId>(molecule.moleculeTypeId->value());
            actions.push_back(std::move(destroy));
        }
    }
    return true;
}

bool addActions(const bng::compile::CompiledRule& rule,
                const bng::compile::CompiledRuleDirection& direction,
                const bng::compile::CompiledModel& source,
                const FlattenedPattern& pattern,
                bool reverseDirection,
                std::vector<ActionIR>& actions,
                std::vector<std::pair<PatternNodeId, PatternNodeId>>& createdCompartmentInherit,
                DirectionNodeMap& outNodes,
                BngLoweringResult& result, const std::string& entity) {
    if (!direction.transformationsComplete) {
        issue(result, BngLoweringSeverity::Error, entity,
              "compiled rule transformation program is incomplete");
        return false;
    }

    const auto nodes = buildDirectionNodeMap(
        rule, direction, pattern, reverseDirection, result, entity);
    if (!nodes) return false;
    outNodes = *nodes;
    if (!appendCreateActions(direction, source, pattern, *nodes, actions,
                             createdCompartmentInherit, result, entity)) return false;

    const bool deleteMolecules = hasDeleteMoleculesModifier(rule);
    // RULEHUB-05: Always emit DeleteBond (Unbind) operations BEFORE AddBond (Bind)
    // operations so simultaneous bond-break + bond-form rules (e.g. bond transfer)
    // free the site before binding its new partner.
    std::vector<ActionIR> deferredBinds;
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind == BngMutationKind::DeleteBond && !deleteMolecules &&
            (isWholeSpeciesDeletion(direction, mutation.source.patternIndex) ||
             isWholeSpeciesDeletion(direction, mutation.partner.patternIndex))) {
            // Keep the matched graph connected until DestroyComplex traverses it.
            continue;
        }
        ActionIR action;
        switch (mutation.kind) {
        case BngMutationKind::ChangeState: {
            const auto node = nodeFor(mutation.source, pattern);
            if (!node || !mutation.newStateId) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "state change could not be mapped to a typed reactant endpoint");
                return false;
            }
            action.kind = ActionKind::SetSiteState;
            action.target_node = *node;
            action.molecule_type = static_cast<TypeId>(mutation.newStateId->component.moleculeType.value());
            action.site = static_cast<std::uint16_t>(mutation.newStateId->component.index);
            action.value = static_cast<std::int32_t>(mutation.newStateId->index);
            actions.push_back(std::move(action));
            break;
        }
        case BngMutationKind::AddBond:
        case BngMutationKind::DeleteBond: {
            const auto first = nodeFor(mutation.source, pattern);
            const auto second = nodeFor(mutation.partner, pattern);
            if (!first || !second) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "bond edit could not be mapped to reactant pattern nodes");
                return false;
            }
            if (mutation.source.patternIndex >= direction.reactantPatterns.size() ||
                mutation.source.moleculeIndex >= direction.reactantPatterns[mutation.source.patternIndex].molecules().size()) {
                issue(result, BngLoweringSeverity::Error, entity, "bond edit source is outside reactant pattern");
                return false;
            }
            const auto& molecule = direction.reactantPatterns[mutation.source.patternIndex].molecules()[mutation.source.moleculeIndex];
            if (mutation.source.siteIndex >= molecule.sites.size() || !molecule.moleculeTypeId || !molecule.sites[mutation.source.siteIndex].componentType) {
                issue(result, BngLoweringSeverity::Error, entity, "bond edit source site is unresolved");
                return false;
            }
            action.kind = mutation.kind == BngMutationKind::AddBond ? ActionKind::Bind : ActionKind::Unbind;
            action.target_node = *first;
            action.partner_node = *second;
            action.molecule_type = static_cast<TypeId>(molecule.moleculeTypeId->value());
            action.site = static_cast<std::uint16_t>(molecule.sites[mutation.source.siteIndex].componentType->index);
            const auto& partnerMolecule = direction.reactantPatterns[mutation.partner.patternIndex].molecules()[mutation.partner.moleculeIndex];
            if (mutation.partner.siteIndex >= partnerMolecule.sites.size() ||
                !partnerMolecule.sites[mutation.partner.siteIndex].componentType) {
                issue(result, BngLoweringSeverity::Error, entity, "bond edit partner site is unresolved");
                return false;
            }
            action.partner_site = static_cast<std::uint16_t>(partnerMolecule.sites[mutation.partner.siteIndex].componentType->index);
            if (mutation.kind == BngMutationKind::AddBond) {
                deferredBinds.push_back(std::move(action));
            } else {
                actions.push_back(std::move(action));
            }
            break;
        }
        case BngMutationKind::AddMolecule:
        case BngMutationKind::DeleteMolecule:
            // Creation/deletion is derived from the authoritative product-to-
            // reactant identity mapping below. This also covers zero-order
            // synthesis/degradation where the legacy operation list is empty.
            break;
        }
    }
    for (auto& bindAction : deferredBinds) {
        actions.push_back(std::move(bindAction));
    }

    const auto effectiveMolComp = [&](const BngPattern& pat,
                                      const bng::compile::PatternMoleculeDescriptor& mol)
        -> std::optional<bng::compile::CompartmentId> {
        if (!mol.compartment.empty() && mol.compartmentId) return mol.compartmentId;
        if (pat.compartmentId()) {
            const auto* c = source.compartment(*pat.compartmentId());
            if (c && c->dimension == 2 && pat.compartmentIsPrefix()) return std::nullopt;
            if (!pat.compartmentIsPrefix()) {
                const bool anyMolHasComp = std::any_of(
                    pat.molecules().begin(), pat.molecules().end(),
                    [](const auto& m) { return !m.compartment.empty(); });
                if (anyMolHasComp) return std::nullopt;
            }
            return pat.compartmentId();
        }
        return std::nullopt;
    };

    // Validate species-prefix compartment transport compatibility (NFN-BUG-11, BUG-A20-07, A03-12):
    // (1) Species-level transfer between compartments of non-equal spatial dimensions (2D <-> 3D)
    //     is invalid per canonical cBNGL semantics.
    // (2) Multi-reactant merges into a product carrying an incompatible explicit species-prefix
    //     compartment (e.g. @PM:R + S@CP -> @EM:R.S) are invalid per canonical cBNGL semantics.
    if (!source.compartments().empty()) {
        std::map<std::size_t, std::set<std::size_t>> reactPatToProdPats;
        std::map<std::size_t, std::set<std::size_t>> prodPatToReactPats;
        for (const auto& [productRef, reactantRef] :
             directionMoleculeMappings(rule, reverseDirection)) {
            if (productRef.patternIndex >= direction.productPatterns.size() ||
                reactantRef.patternIndex >= direction.reactantPatterns.size()) continue;
            reactPatToProdPats[reactantRef.patternIndex].insert(productRef.patternIndex);
            prodPatToReactPats[productRef.patternIndex].insert(reactantRef.patternIndex);
        }
        for (const auto& [rPi, pSet] : reactPatToProdPats) {
            if (pSet.size() != 1) continue;
            const std::size_t pPi = *pSet.begin();
            const auto& reactPattern = direction.reactantPatterns[rPi];
            const auto& prodPattern = direction.productPatterns[pPi];
            if (!reactPattern.compartmentIsPrefix() || !prodPattern.compartmentIsPrefix()) continue;
            if (!reactPattern.compartmentId() || !prodPattern.compartmentId()) continue;
            const auto* rComp = source.compartment(*reactPattern.compartmentId());
            const auto* pComp = source.compartment(*prodPattern.compartmentId());
            if (rComp && pComp && rComp->dimension != pComp->dimension &&
                prodPatToReactPats[pPi].size() == 1) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "Reaction Rule attempts to transfer a species between compartments of non-equal SpatialDimensions");
                return false;
            }
        }
        for (const auto& [pPi, rSet] : prodPatToReactPats) {
            if (rSet.size() < 2) continue;
            const auto& prodPattern = direction.productPatterns[pPi];
            if (!prodPattern.compartmentIsPrefix() || !prodPattern.compartmentId()) continue;
            const auto pCompId = *prodPattern.compartmentId();
            std::optional<bng::compile::CompartmentId> inferredSurface;
            std::optional<bng::compile::CompartmentId> inferredVolume;
            bool allReactantsHaveExplicitComp = true;
            for (const std::size_t rPi : rSet) {
                const auto& reactPattern = direction.reactantPatterns[rPi];
                std::optional<bng::compile::CompartmentId> rCompId;
                if (reactPattern.compartmentId()) {
                    rCompId = reactPattern.compartmentId();
                } else {
                    for (const auto& mol : reactPattern.molecules()) {
                        if (!mol.compartmentId) continue;
                        const auto* mc = source.compartment(*mol.compartmentId);
                        if (mc && mc->dimension == 2) { rCompId = mol.compartmentId; break; }
                        if (!rCompId) rCompId = mol.compartmentId;
                    }
                }
                if (!rCompId) {
                    allReactantsHaveExplicitComp = false;
                    continue;
                }
                const auto* rc = source.compartment(*rCompId);
                if (!rc) continue;
                if (rc->dimension == 2) {
                    inferredSurface = rCompId;
                } else if (rc->dimension == 3) {
                    inferredVolume = rCompId;
                }
            }
            if (inferredSurface && *inferredSurface != pCompId) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "Explicit Species Compartment is not compatible with inferred Species Compartment");
                return false;
            }
            if (!inferredSurface && allReactantsHaveExplicitComp && inferredVolume &&
                *inferredVolume != pCompId) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "Explicit Species Compartment is not compatible with inferred Species Compartment");
                return false;
            }
        }
    }

    // Compartment transport actions for mapped reactant molecules
    for (const auto& [productRef, reactantRef] :
         directionMoleculeMappings(rule, reverseDirection)) {
        if (productRef.patternIndex >= direction.productPatterns.size() ||
            reactantRef.patternIndex >= direction.reactantPatterns.size()) continue;
        const auto& prodPattern = direction.productPatterns[productRef.patternIndex];
        const auto& reactPattern = direction.reactantPatterns[reactantRef.patternIndex];
        if (productRef.moleculeIndex >= prodPattern.molecules().size() ||
            reactantRef.moleculeIndex >= reactPattern.molecules().size()) continue;
        const auto& prodMol = prodPattern.molecules()[productRef.moleculeIndex];
        const auto& reactMol = reactPattern.molecules()[reactantRef.moleculeIndex];
        const auto prodComp = effectiveMolComp(prodPattern, prodMol);
        const auto reactComp = effectiveMolComp(reactPattern, reactMol);
        if (prodComp.has_value() && prodComp != reactComp) {
            const auto node = nodeFor(reactantRef, pattern);
            if (node) {
                ActionIR setComp;
                setComp.kind = ActionKind::SetCompartment;
                setComp.target_node = *node;
                setComp.molecule_type = static_cast<TypeId>(reactMol.moleculeTypeId->value());
                setComp.value = static_cast<std::int32_t>(prodComp->value());
                actions.push_back(std::move(setComp));
            }
        }
    }

    if (!appendCreatedProductBonds(direction, *nodes, actions, result, entity)) return false;
    return appendDeletionActions(rule, direction, pattern, *nodes, actions, result, entity);
}

bool filtersInvariantUnderReactantSwap(
    const std::vector<bng::compile::CompiledFilter>& filters,
    std::size_t firstPattern, std::size_t secondPattern) {
    if (filters.empty()) return true;
    for (const auto& f : filters) {
        if (f.products) return false;
    }
    std::vector<bool> matched(filters.size(), false);
    for (const auto& f : filters) {
        const std::size_t mapped =
            (f.patternIndex == firstPattern) ? secondPattern :
            (f.patternIndex == secondPattern) ? firstPattern : f.patternIndex;
        bool found = false;
        for (std::size_t j = 0; j < filters.size(); ++j) {
            if (matched[j]) continue;
            const auto& g = filters[j];
            if (g.include == f.include && g.products == f.products &&
                g.patternIndex == mapped && g.patterns == f.patterns) {
                matched[j] = true;
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

// Precompute reaction-center nodes and sites for a lowered rule so unmodified
// context molecules and context bonds inside the same reactant pattern do not
// inflate match counts or within-pattern symmetry divisors (NF-8).
struct RuleRelevantCenter {
    std::vector<bool> relevantNodes;
    std::vector<std::vector<std::uint16_t>> relevantSites;
    bool hasContextNode{false};
};

RuleRelevantCenter computeRuleRelevantCenter(
    const PatternIR& pattern,
    const std::vector<ActionIR>& actions,
    const std::vector<std::size_t>& reactantPatternOffsets,
    const std::vector<LocalObservableBinding>& localBindings = {},
    const std::vector<std::pair<PatternNodeId, PatternNodeId>>& createdCompInherit = {},
    const std::vector<std::tuple<PatternNodeId, CompartmentId, CompartmentId>>& surfaceTransports = {}) {
    RuleRelevantCenter center;
    const std::size_t n = pattern.nodes.size();
    center.relevantNodes.assign(n, false);
    center.relevantSites.resize(n);
    for (const auto& a : actions) {
        if (a.kind == ActionKind::SetSiteState) {
            if (a.target_node < n) {
                center.relevantNodes[a.target_node] = true;
                center.relevantSites[a.target_node].push_back(a.site);
            }
        } else if (a.kind == ActionKind::Bind || a.kind == ActionKind::Unbind) {
            if (a.target_node < n) {
                center.relevantNodes[a.target_node] = true;
                center.relevantSites[a.target_node].push_back(a.site);
            }
            if (a.partner_node < n) {
                center.relevantNodes[a.partner_node] = true;
                center.relevantSites[a.partner_node].push_back(a.partner_site);
            }
        } else if (a.kind == ActionKind::Destroy ||
                   a.kind == ActionKind::DestroyComplex ||
                   a.kind == ActionKind::SetCompartment) {
            if (a.target_node < n) {
                center.relevantNodes[a.target_node] = true;
            }
        }
    }
    for (const auto& lb : localBindings) {
        if (lb.reactant_node < n) center.relevantNodes[lb.reactant_node] = true;
    }
    for (const auto& [createdNode, donorNode] : createdCompInherit) {
        (void)createdNode;
        if (donorNode < n) center.relevantNodes[donorNode] = true;
    }
    for (const auto& [anchorNode, srcSurf, dstSurf] : surfaceTransports) {
        (void)srcSurf;
        (void)dstSurf;
        if (anchorNode < n) center.relevantNodes[anchorNode] = true;
    }

    std::vector<std::size_t> offsets = reactantPatternOffsets;
    if (offsets.empty() && n > 0) offsets.push_back(0);
    for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
        const std::size_t start = offsets[pi];
        const std::size_t end = (pi + 1 < offsets.size()) ? offsets[pi + 1] : n;
        bool anyRelevant = false;
        for (std::size_t u = start; u < end; ++u) {
            if (center.relevantNodes[u]) {
                anyRelevant = true;
                break;
            }
        }
        // Pure-context reactant patterns (e.g. separate catalyst '+ B()') keep
        // their nodes so separate complexes remain distinct (MatchOnce handles
        // per-complex deduplication).
        if (!anyRelevant) {
            for (std::size_t u = start; u < end; ++u) {
                center.relevantNodes[u] = true;
            }
        }
    }
    for (std::size_t u = 0; u < n; ++u) {
        auto& rs = center.relevantSites[u];
        std::sort(rs.begin(), rs.end());
        rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
        if (!center.relevantNodes[u]) center.hasContextNode = true;
    }
    return center;
}

// Compute within-pattern (node, site) rule-action symmetry divisor for a lowered rule.
// Cross-pattern symmetries are handled by PatternIR::interchangeable; whole-species
// deletions are deduplicated per complex at runtime. This computes the exact product
// of distinct reaction-center automorphism images leaving the pattern and action
// multiset invariant.
double computeWithinPatternSymmetry(
    const PatternIR& pattern,
    const std::vector<ActionIR>& actions,
    const std::vector<std::size_t>& reactantPatternOffsets,
    const std::vector<std::size_t>& destroyComplexPatterns,
    const std::vector<bool>& reactantMatchOnce,
    const bng::compile::CompiledModel& source,
    const std::vector<LocalObservableBinding>& localBindings = {},
    const std::vector<std::pair<PatternNodeId, PatternNodeId>>& createdCompInherit = {},
    const std::vector<std::tuple<PatternNodeId, CompartmentId, CompartmentId>>& surfaceTransports = {}) {
    const std::size_t n = pattern.nodes.size();
    if (n == 0) return 1.0;

    const auto center = computeRuleRelevantCenter(
        pattern, actions, reactantPatternOffsets,
        localBindings, createdCompInherit, surfaceTransports);

    std::vector<std::size_t> offsets = reactantPatternOffsets;
    if (offsets.empty()) offsets.push_back(0);
    std::unordered_set<std::size_t> destroySet(
        destroyComplexPatterns.begin(), destroyComplexPatterns.end());

    // Precompute mentioned sites & per-site constraint signatures per node.
    using ConstraintSig = std::vector<std::tuple<int, std::int32_t, std::vector<std::int32_t>>>;
    std::vector<std::vector<std::uint16_t>> mentioned(n);
    std::vector<std::map<std::uint16_t, ConstraintSig>> siteSigs(n);
    for (std::size_t u = 0; u < n; ++u) {
        for (const auto& c : pattern.nodes[u].constraints) {
            const auto s = static_cast<std::uint16_t>(c.site);
            mentioned[u].push_back(s);
            siteSigs[u][s].emplace_back(static_cast<int>(c.kind), c.state, c.states);
        }
        for (auto& [_, sig] : siteSigs[u]) std::sort(sig.begin(), sig.end());
    }
    for (const auto& b : pattern.bonds) {
        mentioned[b.first].push_back(static_cast<std::uint16_t>(b.first_site));
        mentioned[b.second].push_back(static_cast<std::uint16_t>(b.second_site));
    }
    for (auto& m : mentioned) {
        std::sort(m.begin(), m.end());
        m.erase(std::unique(m.begin(), m.end()), m.end());
    }

    auto actionKeysFor = [&](const std::vector<std::size_t>& perm,
                             const std::vector<std::vector<std::uint16_t>>& smaps) {
        auto mapNode = [&](std::uint32_t node) -> std::uint32_t {
            return node < perm.size() ? static_cast<std::uint32_t>(perm[node]) : node;
        };
        auto mapSite = [&](std::uint32_t node, std::uint16_t site) -> std::uint16_t {
            if (node < smaps.size() && site < smaps[node].size()) return smaps[node][site];
            return site;
        };
        std::vector<std::vector<int>> keys;
        keys.reserve(actions.size());
        for (const auto& a : actions) {
            std::vector<int> k{static_cast<int>(a.kind)};
            if (a.kind == ActionKind::Bind || a.kind == ActionKind::Unbind) {
                std::pair<std::uint32_t, std::uint16_t> e1{mapNode(a.target_node), mapSite(a.target_node, a.site)};
                std::pair<std::uint32_t, std::uint16_t> e2{mapNode(a.partner_node), mapSite(a.partner_node, a.partner_site)};
                if (e2 < e1) std::swap(e1, e2);
                k.push_back(static_cast<int>(e1.first));
                k.push_back(static_cast<int>(e1.second));
                k.push_back(static_cast<int>(e2.first));
                k.push_back(static_cast<int>(e2.second));
            } else {
                k.push_back(static_cast<int>(a.molecule_type));
                k.push_back(static_cast<int>(mapNode(a.target_node)));
                k.push_back(static_cast<int>(mapSite(a.target_node, a.site)));
                k.push_back(static_cast<int>(a.value));
                k.push_back(static_cast<int>(a.aux));
            }
            keys.push_back(std::move(k));
        }
        std::sort(keys.begin(), keys.end());
        return keys;
    };

    std::vector<std::size_t> idPerm(n);
    std::iota(idPerm.begin(), idPerm.end(), 0);
    std::vector<std::vector<std::uint16_t>> idSiteMaps(n);
    for (std::size_t u = 0; u < n; ++u) {
        const auto* mt = source.moleculeType(
            bng::compile::MoleculeTypeId::fromDenseIndex(pattern.nodes[u].molecule_type));
        if (mt) {
            idSiteMaps[u].resize(mt->components.size());
            std::iota(idSiteMaps[u].begin(), idSiteMaps[u].end(), static_cast<std::uint16_t>(0));
        }
    }
    const auto baseActionKeys = actionKeysFor(idPerm, idSiteMaps);

    // Sites participating in bonds or actions (needed to enumerate full graph automorphisms).
    std::vector<std::vector<std::uint16_t>> graphActiveSites(n);
    for (const auto& b : pattern.bonds) {
        if (b.first < n) graphActiveSites[b.first].push_back(static_cast<std::uint16_t>(b.first_site));
        if (b.second < n) graphActiveSites[b.second].push_back(static_cast<std::uint16_t>(b.second_site));
    }
    for (const auto& a : actions) {
        if (a.kind == ActionKind::SetSiteState && a.target_node < n) {
            graphActiveSites[a.target_node].push_back(a.site);
        } else if (a.kind == ActionKind::Bind || a.kind == ActionKind::Unbind) {
            if (a.target_node < n) graphActiveSites[a.target_node].push_back(a.site);
            if (a.partner_node < n) graphActiveSites[a.partner_node].push_back(a.partner_site);
        }
    }
    for (auto& r : graphActiveSites) {
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
    }
    auto isGraphActiveSite = [&](std::size_t u, std::uint16_t s) -> bool {
        return std::binary_search(graphActiveSites[u].begin(), graphActiveSites[u].end(), s);
    };

    double divisor = 1.0;
    for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
        if (destroySet.count(pi)) continue; // whole-species deletion deduplicated per complex
        if (pi < reactantMatchOnce.size() && reactantMatchOnce[pi]) continue; // MatchOnce deduplicated per complex
        const std::size_t start = offsets[pi];
        const std::size_t end = (pi + 1 < offsets.size()) ? offsets[pi + 1] : n;
        const std::size_t len = end - start;
        if (len == 0) continue;

        // Fast skip: single node with no duplicate reaction-center site names.
        // Unmodified duplicate sites (including context bonds) are collapsed at match time.
        if (len == 1) {
            const auto* mt = source.moleculeType(
                bng::compile::MoleculeTypeId::fromDenseIndex(pattern.nodes[start].molecule_type));
            bool hasDupRelevant = false;
            const auto& rcSites = center.relevantSites[start];
            if (mt && rcSites.size() >= 2) {
                for (std::size_t i = 0; i < rcSites.size() && !hasDupRelevant; ++i) {
                    for (std::size_t j = i + 1; j < rcSites.size(); ++j) {
                        if (mt->components[rcSites[i]].name == mt->components[rcSites[j]].name) {
                            hasDupRelevant = true;
                            break;
                        }
                    }
                }
            }
            if (!hasDupRelevant) continue;
        }

        // Collect undirected bonds inside [start, end).
        using UBond = std::tuple<std::size_t, std::uint16_t, std::size_t, std::uint16_t>;
        auto makeUBond = [](std::size_t a, std::uint16_t sa, std::size_t b, std::uint16_t sb) -> UBond {
            if (std::tie(b, sb) < std::tie(a, sa)) return {b, sb, a, sa};
            return {a, sa, b, sb};
        };
        std::vector<UBond> subBonds;
        std::vector<std::vector<std::size_t>> localAdj(len);
        for (const auto& b : pattern.bonds) {
            if (b.first >= start && b.first < end && b.second >= start && b.second < end) {
                subBonds.push_back(makeUBond(b.first, static_cast<std::uint16_t>(b.first_site),
                                             b.second, static_cast<std::uint16_t>(b.second_site)));
                if (b.first != b.second) {
                    localAdj[b.first - start].push_back(b.second - start);
                    localAdj[b.second - start].push_back(b.first - start);
                }
            }
        }
        std::sort(subBonds.begin(), subBonds.end());
        std::set<UBond> subBondSet(subBonds.begin(), subBonds.end());

        // Order local nodes by BFS along bonds.
        std::vector<std::size_t> order;
        std::vector<std::optional<std::size_t>> parentLocal(len);
        std::vector<bool> inOrder(len, false);
        while (order.size() < len) {
            std::size_t s0 = 0;
            while (inOrder[s0]) ++s0;
            std::vector<std::size_t> q{s0};
            inOrder[s0] = true;
            for (std::size_t h = 0; h < q.size(); ++h) {
                const std::size_t c = q[h];
                order.push_back(c);
                for (const std::size_t nb : localAdj[c]) {
                    if (!inOrder[nb]) {
                        inOrder[nb] = true;
                        parentLocal[nb] = c;
                        q.push_back(nb);
                    }
                }
            }
        }

        auto perm = idPerm;
        auto smaps = idSiteMaps;
        std::vector<bool> assigned(len, false);
        std::vector<bool> used(len, false);
        using RcAutSig = std::pair<std::vector<std::size_t>, std::vector<std::uint16_t>>;
        std::set<RcAutSig> seenRcAuts;

        auto enumSiteMaps = [&](std::size_t u, std::size_t pu, auto&& cb) {
            const auto* mt = source.moleculeType(
                bng::compile::MoleculeTypeId::fromDenseIndex(pattern.nodes[u].molecule_type));
            if (!mt) return;
            const auto& uSites = mentioned[u];
            const auto& puSites = mentioned[pu];
            if (uSites.size() != puSites.size()) return;
            auto smap = idSiteMaps[u];
            if (uSites.empty()) { cb(smap); return; }

            std::vector<std::uint16_t> uRel, uUnmod, puRel, puUnmod;
            for (const auto s : uSites) {
                if (isGraphActiveSite(u, s)) uRel.push_back(s);
                else uUnmod.push_back(s);
            }
            for (const auto s : puSites) {
                if (isGraphActiveSite(pu, s)) puRel.push_back(s);
                else puUnmod.push_back(s);
            }
            if (uRel.size() != puRel.size() || uUnmod.size() != puUnmod.size()) return;

            if (!uUnmod.empty()) {
                if (u == pu) {
                    if (uUnmod != puUnmod) return;
                } else {
                    auto cmpU = [&](std::uint16_t a, std::uint16_t b) {
                        return std::tie(mt->components[a].name, siteSigs[u][a], a) <
                               std::tie(mt->components[b].name, siteSigs[u][b], b);
                    };
                    auto cmpPU = [&](std::uint16_t a, std::uint16_t b) {
                        return std::tie(mt->components[a].name, siteSigs[pu][a], a) <
                               std::tie(mt->components[b].name, siteSigs[pu][b], b);
                    };
                    std::sort(uUnmod.begin(), uUnmod.end(), cmpU);
                    std::sort(puUnmod.begin(), puUnmod.end(), cmpPU);
                    for (std::size_t k = 0; k < uUnmod.size(); ++k) {
                        if (mt->components[uUnmod[k]].name != mt->components[puUnmod[k]].name ||
                            siteSigs[u][uUnmod[k]] != siteSigs[pu][puUnmod[k]]) {
                            return;
                        }
                        smap[uUnmod[k]] = puUnmod[k];
                    }
                }
            }

            if (uRel.empty()) { cb(smap); return; }
            std::vector<std::uint8_t> usedT(puRel.size(), 0);
            std::function<void(std::size_t)> assignS = [&](std::size_t idx) {
                if (idx == uRel.size()) { cb(smap); return; }
                const auto us = uRel[idx];
                const auto& uSig = siteSigs[u][us];
                for (std::size_t j = 0; j < puRel.size(); ++j) {
                    if (usedT[j]) continue;
                    const auto ps = puRel[j];
                    if (mt->components[us].name != mt->components[ps].name) continue;
                    if (uSig != siteSigs[pu][ps]) continue;
                    smap[us] = ps;
                    usedT[j] = 1;
                    assignS(idx + 1);
                    usedT[j] = 0;
                }
            };
            assignS(0);
        };

        auto checkSubBonds = [&](std::size_t lu) -> bool {
            const std::size_t u = start + lu;
            for (const auto& b : pattern.bonds) {
                if (b.first != u && b.second != u) continue;
                if (b.first < start || b.first >= end || b.second < start || b.second >= end) continue;
                if (!assigned[b.first - start] || !assigned[b.second - start]) continue;
                if (!subBondSet.count(makeUBond(
                        perm[b.first], smaps[b.first][b.first_site],
                        perm[b.second], smaps[b.second][b.second_site]))) {
                    return false;
                }
            }
            return true;
        };

        std::function<void(std::size_t)> dfs = [&](std::size_t depth) {
            if (depth == len) {
                if (actionKeysFor(perm, smaps) == baseActionKeys) {
                    std::vector<std::size_t> rcNodeImg;
                    std::vector<std::uint16_t> rcSiteImg;
                    for (std::size_t u = start; u < end; ++u) {
                        if (!center.relevantNodes[u]) continue;
                        rcNodeImg.push_back(perm[u]);
                        for (const auto rs : center.relevantSites[u]) {
                            rcSiteImg.push_back(rs < smaps[u].size() ? smaps[u][rs] : rs);
                        }
                    }
                    seenRcAuts.emplace(std::move(rcNodeImg), std::move(rcSiteImg));
                }
                return;
            }
            const std::size_t lu = order[depth];
            const std::size_t u = start + lu;
            auto tryLocal = [&](std::size_t lpu) {
                if (used[lpu]) return;
                const std::size_t pu = start + lpu;
                if (pattern.nodes[u].molecule_type != pattern.nodes[pu].molecule_type) return;
                if (pattern.nodes[u].compartment != pattern.nodes[pu].compartment) return;
                if (localAdj[lu].size() != localAdj[lpu].size()) return;
                if (mentioned[u].size() != mentioned[pu].size()) return;
                perm[u] = pu;
                assigned[lu] = true;
                used[lpu] = true;
                enumSiteMaps(u, pu, [&](const std::vector<std::uint16_t>& sm) {
                    smaps[u] = sm;
                    if (checkSubBonds(lu)) dfs(depth + 1);
                });
                assigned[lu] = false;
                used[lpu] = false;
            };
            if (parentLocal[lu].has_value()) {
                const std::size_t pParent = perm[start + *parentLocal[lu]] - start;
                std::unordered_set<std::size_t> tried;
                for (const std::size_t nb : localAdj[pParent]) {
                    if (tried.insert(nb).second) tryLocal(nb);
                }
            } else {
                for (std::size_t lpu = 0; lpu < len; ++lpu) tryLocal(lpu);
            }
        };
        dfs(0);
        if (seenRcAuts.size() > 1) divisor *= static_cast<double>(seenRcAuts.size());
    }
    return divisor;
}

std::vector<MolecularityConstraint> computeProductMolecularity(
    const bng::compile::CompiledRuleDirection& direction,
    const FlattenedPattern& reactants,
    const DirectionNodeMap& nodes,
    const std::vector<ActionIR>& actions) {
    std::vector<MolecularityConstraint> result;
    const std::size_t reactantCount = reactants.pattern.nodes.size();
    if (reactantCount == 0 || direction.productPatterns.empty()) return result;

    // Identify destroyed reactant nodes and deleted bonds.
    std::unordered_set<PatternNodeId> destroyedNodes;
    using BondPair = std::tuple<PatternNodeId, std::uint16_t, PatternNodeId, std::uint16_t>;
    auto normBond = [](PatternNodeId a, std::uint16_t sa, PatternNodeId b, std::uint16_t sb) -> BondPair {
        if (std::tie(b, sb) < std::tie(a, sa)) return {b, sb, a, sa};
        return {a, sa, b, sb};
    };
    std::set<BondPair> deletedBonds;
    PatternNodeId maxNode = static_cast<PatternNodeId>(reactantCount);
    for (const auto& a : actions) {
        if (a.kind == ActionKind::Destroy || a.kind == ActionKind::DestroyComplex) {
            destroyedNodes.insert(a.target_node);
        } else if (a.kind == ActionKind::Unbind) {
            deletedBonds.insert(normBond(a.target_node, a.site, a.partner_node, a.partner_site));
        } else if (a.kind == ActionKind::Create) {
            maxNode = std::max(maxNode, a.target_node + 1);
        }
    }

    // Union-Find for static product connectivity (bonds surviving or added).
    std::vector<std::size_t> prodUf(maxNode);
    std::iota(prodUf.begin(), prodUf.end(), 0);
    auto findRoot = [](std::vector<std::size_t>& uf, std::size_t x) {
        while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
        return x;
    };
    auto unite = [&](std::vector<std::size_t>& uf, std::size_t a, std::size_t b) {
        a = findRoot(uf, a); b = findRoot(uf, b);
        if (a != b) uf[b] = a;
    };
    for (const auto& b : reactants.pattern.bonds) {
        const auto u = static_cast<PatternNodeId>(b.first);
        const auto v = static_cast<PatternNodeId>(b.second);
        if (destroyedNodes.count(u) || destroyedNodes.count(v)) continue;
        if (deletedBonds.count(normBond(u, static_cast<std::uint16_t>(b.first_site),
                                        v, static_cast<std::uint16_t>(b.second_site)))) continue;
        unite(prodUf, u, v);
    }
    for (const auto& a : actions) {
        if (a.kind == ActionKind::Bind && a.target_node < maxNode && a.partner_node < maxNode) {
            unite(prodUf, a.target_node, a.partner_node);
        }
    }

    // Union-Find for reactant pattern connectivity (including any cross-reactant Bind).
    std::vector<std::size_t> reactUf(maxNode);
    std::iota(reactUf.begin(), reactUf.end(), 0);
    for (std::size_t pi = 0; pi < reactants.patternOffsets.size(); ++pi) {
        const std::size_t start = reactants.patternOffsets[pi];
        const std::size_t end = (pi + 1 < reactants.patternOffsets.size())
                                    ? reactants.patternOffsets[pi + 1]
                                    : reactantCount;
        for (std::size_t u = start + 1; u < end; ++u) unite(reactUf, start, u);
    }
    for (const auto& a : actions) {
        if (a.kind == ActionKind::Bind && a.target_node < maxNode && a.partner_node < maxNode) {
            unite(reactUf, a.target_node, a.partner_node);
        }
    }

    // Collect surviving reactant nodes per product pattern.
    std::vector<std::vector<PatternNodeId>> prodSurviving(direction.productPatterns.size());
    for (std::size_t pi = 0; pi < direction.productPatterns.size(); ++pi) {
        const auto& pat = direction.productPatterns[pi];
        for (std::size_t mi = 0; mi < pat.molecules().size(); ++mi) {
            const auto it = nodes.productNodes.find({pi, mi});
            if (it == nodes.productNodes.end()) continue;
            if (it->second < reactantCount && !destroyedNodes.count(it->second)) {
                prodSurviving[pi].push_back(it->second);
            }
        }
        // Within each product pattern, surviving reactants must end up in the same complex.
        if (prodSurviving[pi].size() >= 2) {
            const auto rep = prodSurviving[pi].front();
            for (std::size_t k = 1; k < prodSurviving[pi].size(); ++k) {
                const auto other = prodSurviving[pi][k];
                if (findRoot(prodUf, rep) != findRoot(prodUf, other)) {
                    result.push_back(MolecularityConstraint::sameComplex(
                        static_cast<std::uint16_t>(rep), static_cast<std::uint16_t>(other)));
                }
            }
        }
    }

    // Across distinct '+'-separated product patterns, surviving reactants must end up
    // in different complexes whenever they could possibly be connected after transformation.
    for (std::size_t pi = 0; pi < prodSurviving.size(); ++pi) {
        if (prodSurviving[pi].empty()) continue;
        for (std::size_t pj = pi + 1; pj < prodSurviving.size(); ++pj) {
            if (prodSurviving[pj].empty()) continue;
            const auto a = prodSurviving[pi].front();
            const auto b = prodSurviving[pj].front();
            if (findRoot(reactUf, a) == findRoot(reactUf, b)) {
                result.push_back(MolecularityConstraint::differentComplex(
                    static_cast<std::uint16_t>(a), static_cast<std::uint16_t>(b)));
            }
        }
    }
    return result;
}

// Helper for ETH-13: add a state or state-set branch constraint to a PatternIR::Node
// while checking compatibility with any existing constraints from the rule pattern.
bool tryAddBranchStateConstraint(PatternIR::Node& node, std::uint32_t site,
                                 const std::vector<std::int32_t>& allowedStates) {
    if (allowedStates.empty()) return false;
    std::vector<std::int32_t> effective = allowedStates;
    for (auto it = node.constraints.begin(); it != node.constraints.end();) {
        if (it->site != site) { ++it; continue; }
        if (it->kind == PatternIR::SiteConstraintKind::State) {
            if (std::find(effective.begin(), effective.end(), it->state) == effective.end()) {
                return false; // Contradicts existing rule state constraint!
            }
            effective = {it->state};
            it = node.constraints.erase(it);
            continue;
        }
        if (it->kind == PatternIR::SiteConstraintKind::StateSet) {
            std::vector<std::int32_t> inter;
            for (const auto s : effective) {
                if (std::find(it->states.begin(), it->states.end(), s) != it->states.end()) {
                    inter.push_back(s);
                }
            }
            if (inter.empty()) return false;
            effective = std::move(inter);
            it = node.constraints.erase(it);
            continue;
        }
        ++it;
    }
    if (effective.size() == 1) node.siteState(site, effective.front());
    else node.siteStateSet(site, std::move(effective));
    return true;
}

bool tryAddBranchBondConstraint(PatternIR& pattern, std::size_t nodeIdx,
                                std::uint32_t site, bool requireBound) {
    for (const auto& b : pattern.bonds) {
        if ((b.first == nodeIdx && b.first_site == site) ||
            (b.second == nodeIdx && b.second_site == site)) {
            return requireBound; // Bond already implies bound; Free contradicts bond!
        }
    }
    auto& node = pattern.nodes[nodeIdx];
    for (const auto& c : node.constraints) {
        if (c.site != site) continue;
        if (c.kind == PatternIR::SiteConstraintKind::Free) return !requireBound;
        if (c.kind == PatternIR::SiteConstraintKind::Bound) return requireBound;
    }
    if (requireBound) node.siteBound(site);
    else node.siteFree(site);
    return true;
}

// Swap-insensitive key for one action. Bind/Unbind are undirected, so their
// endpoints are ordered by (node, site); that lets a bond action remain
// identical when interchangeable reactant nodes are exchanged. `swaps` holds
// the node pairs exchanged when two duplicate reactant patterns are swapped.
std::vector<int> actionSymmetryKey(
    const ActionIR& action,
    const std::vector<std::pair<std::size_t, std::size_t>>& swaps) {
    const auto node = [&](std::uint32_t n) -> std::uint32_t {
        for (const auto& [a, b] : swaps) {
            if (n == a) return static_cast<std::uint32_t>(b);
            if (n == b) return static_cast<std::uint32_t>(a);
        }
        return n;
    };
    std::vector<int> key{static_cast<int>(action.kind)};
    if (action.kind == ActionKind::Bind || action.kind == ActionKind::Unbind) {
        std::array<std::pair<std::uint32_t, std::uint16_t>, 2> endpoints{{
            {node(action.target_node), action.site},
            {node(action.partner_node), action.partner_site},
        }};
        if (endpoints[1] < endpoints[0]) std::swap(endpoints[0], endpoints[1]);
        for (const auto& endpoint : endpoints) {
            key.push_back(static_cast<int>(endpoint.first));
            key.push_back(static_cast<int>(endpoint.second));
        }
    } else {
        key.push_back(static_cast<int>(action.molecule_type));
        key.push_back(static_cast<int>(node(action.target_node)));
        key.push_back(static_cast<int>(action.site));
        key.push_back(static_cast<int>(action.value));
        key.push_back(static_cast<int>(action.aux));
    }
    return key;
}

// True when exchanging whole duplicate reactant patterns leaves the
// transformation program unchanged (as a multiset of actions). Only then may
// the matcher collapse ordered embeddings into unordered combinations.
bool actionsInvariantUnderSwaps(
    const std::vector<ActionIR>& actions,
    const std::vector<std::pair<std::size_t, std::size_t>>& swaps) {
    if (swaps.empty()) return true;
    std::vector<std::vector<int>> before;
    std::vector<std::vector<int>> after;
    before.reserve(actions.size());
    after.reserve(actions.size());
    for (const auto& action : actions) {
        before.push_back(actionSymmetryKey(action, {}));
        after.push_back(actionSymmetryKey(action, swaps));
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    return before == after;
}

bool energyPatternHasCompartment(const bng::compile::CompiledEnergyFactor& ep) {
    if (ep.pattern.compartmentId().has_value() || !ep.pattern.compartment().empty()) return true;
    for (const auto& mol : ep.pattern.molecules()) {
        if (mol.compartmentId.has_value() || !mol.compartment.empty()) return true;
    }
    return false;
}


void addDirection(const bng::compile::CompiledRule& rule,
                  const bng::compile::CompiledRuleDirection& direction,
                  RuleId id, const std::string& suffix, bool reverseDirection,
                  const bng::compile::CompiledModel& source,
                  BngLoweringResult& result) {
    const std::string entity = rule.name() + suffix;
    const auto flattened = flattenReactants(
        direction.reactantPatterns, result, entity, false, &source);
    if (!flattened) return;

    // Lower filters into NFIR FilterIR. Filters constrain rule applicability
    // by requiring or excluding species matching specific patterns in the
    // reactant or product set. The filter patterns are lowered to PatternIR
    // with unspecifiedBondIsUnbound = true (NFN-07).
    std::vector<FilterIR> loweredFilters;
    bool hasProductFilter = false;
    if (!direction.filters.empty()) {
        loweredFilters.reserve(direction.filters.size());
        for (const auto& filter : direction.filters) {
            FilterIR irFilter;
            irFilter.include = filter.include;
            irFilter.products = filter.products;
            if (filter.products) hasProductFilter = true;
            irFilter.pattern_index = filter.patternIndex;
            irFilter.reactant_node_offset = (!filter.products && filter.patternIndex < flattened->patternOffsets.size())
                ? flattened->patternOffsets[filter.patternIndex]
                : 0;
            irFilter.patterns.reserve(filter.patterns.size());
            for (const auto& pattern : filter.patterns) {
                BngLoweringResult filterValidation;
                const auto loweredPattern = flattenReactants(
                    {pattern}, filterValidation, entity, true, &source);
                if (loweredPattern && filterValidation.ok()) {
                    irFilter.patterns.push_back(loweredPattern->pattern);
                } else {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "include/exclude filter pattern could not be lowered to NFIR");
                    return;
                }
            }
            loweredFilters.push_back(std::move(irFilter));
        }
    }
    // Lower modifiers into NFIR rule annotations. Each modifier is carried
    // through as a boolean or structural annotation on the ExpandedRuleIR.
    // DeleteMolecules is already handled via the action lowering path.
    bool matchOnce = false;
    bool totalRate = false;
    bool moveConnected = false;
    for (const auto& modifier : rule.modifiers()) {
        switch (modifier.kind) {
        case bng::compile::ModifierKind::DeleteMolecules:
            // Already handled by deletion action lowering
            break;
        case bng::compile::ModifierKind::MatchOnce:
            matchOnce = true;
            break;
        case bng::compile::ModifierKind::TotalRate:
            totalRate = true;
            break;
        case bng::compile::ModifierKind::MoveConnected:
            moveConnected = true;
            break;
        case bng::compile::ModifierKind::IncludeReactants:
        case bng::compile::ModifierKind::ExcludeReactants:
        case bng::compile::ModifierKind::IncludeProducts:
        case bng::compile::ModifierKind::ExcludeProducts:
            // These are already represented by CompiledFilter entries
            break;
        case bng::compile::ModifierKind::Unknown:
            issue(result, BngLoweringSeverity::Error, entity,
                  "rule modifier '" + modifier.source +
                  "' is not recognized by NFIR lowering");
            return;
        }
    }
    if (!direction.rateLaw) {
        issue(result, BngLoweringSeverity::Error, entity, "rule direction has no rate law");
        return;
    }

    for (const auto& prodPattern : direction.productPatterns) {
        if (patternHasMultiBondSite(prodPattern)) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "multi-bond single site in product pattern is not supported in NFnext lowering");
            return;
        }
    }
    auto loweredPattern = flattened->pattern;
    // Actions must be lowered before deciding reactant interchangeability:
    // a symmetric transformation leaves the action program invariant under
    // the exchange, and only then may ordered embeddings be collapsed.
    std::vector<ActionIR> loweredActions;
    std::vector<std::pair<PatternNodeId, PatternNodeId>> createdCompartmentInherit;
    DirectionNodeMap directionNodes;
    if (!addActions(rule, direction, source, *flattened, reverseDirection,
                    loweredActions, createdCompartmentInherit, directionNodes,
                    result, entity)) return;

    // Resolve product filter target logical node offsets (NFN-06).
    for (auto& irFilter : loweredFilters) {
        if (!irFilter.products) continue;
        if (irFilter.pattern_index < direction.productPatterns.size() &&
            !direction.productPatterns[irFilter.pattern_index].molecules().empty()) {
            const auto it = directionNodes.productNodes.find({irFilter.pattern_index, 0});
            if (it != directionNodes.productNodes.end()) {
                irFilter.reactant_node_offset = it->second;
            }
        }
    }

    // Track which reactant patterns perform whole-species deletion (DestroyComplex).
    std::vector<std::size_t> destroyComplexPatterns;
    if (!hasDeleteMoleculesModifier(rule)) {
        if (direction.productPatterns.empty()) {
            for (std::size_t pi = 0; pi < direction.reactantPatterns.size(); ++pi) {
                if (!direction.reactantPatterns[pi].molecules().empty())
                    destroyComplexPatterns.push_back(pi);
            }
        } else {
            destroyComplexPatterns = direction.wholeSpeciesDeletions;
        }
    }

    // Determine per-reactant-pattern MatchOnce flags before symmetry computation
    // so MatchOnce-deduplicated patterns are not divided a second time.
    // Also mark untransformed non-population catalyst reactant patterns as
    // contextCountsPerComplex (reactantMatchOnce[pi] = true), matching canonical
    // BNG2 and NFcore semantics.
    bool anyPerPatternMatchOnce = false;
    std::vector<bool> reactantMatchOnce(direction.reactantPatterns.size(), false);
    for (std::size_t pi = 0; pi < direction.reactantPatterns.size(); ++pi) {
        if (direction.isReactantMatchOnce(pi, false)) {
            reactantMatchOnce[pi] = true;
            anyPerPatternMatchOnce = true;
        }
    }
    if (!anyPerPatternMatchOnce && matchOnce) {
        reactantMatchOnce.assign(direction.reactantPatterns.size(), true);
    }
    const bool explicitMatchOnce = anyPerPatternMatchOnce || matchOnce;
    bool anyPureContextMatchOnce = false;
    for (std::size_t pi = 0; pi < direction.reactantPatterns.size(); ++pi) {
        if (reactantMatchOnce[pi]) continue;
        const std::size_t start = flattened->patternOffsets[pi];
        const std::size_t end = (pi + 1 < flattened->patternOffsets.size())
            ? flattened->patternOffsets[pi + 1]
            : loweredPattern.nodes.size();
        if (start >= end) continue;
        bool hasPopulationNode = false;
        for (std::size_t u = start; u < end; ++u) {
            const auto* mt = source.moleculeType(
                bng::compile::MoleculeTypeId::fromDenseIndex(loweredPattern.nodes[u].molecule_type));
            if (mt && mt->population) {
                hasPopulationNode = true;
                break;
            }
        }
        if (hasPopulationNode) continue;
        bool hasActionInPattern = false;
        for (const auto& act : loweredActions) {
            if (act.target_node >= start && act.target_node < end) {
                hasActionInPattern = true;
                break;
            }
            if ((act.kind == ActionKind::Bind || act.kind == ActionKind::Unbind) &&
                act.partner_node >= start && act.partner_node < end) {
                hasActionInPattern = true;
                break;
            }
        }
        if (hasActionInPattern) continue;
        bool hasLocalScopeInPattern = false;
        for (const auto& scope : direction.localScopes) {
            if (scope.side == BngPatternSide::Reactant && scope.patternIndex == pi) {
                hasLocalScopeInPattern = true;
                break;
            }
        }
        if (hasLocalScopeInPattern) continue;
        reactantMatchOnce[pi] = true;
        anyPureContextMatchOnce = true;
    }

    // Cross-pattern reactant interchangeability and symmetry divisors (including
    // whole-species deletion, symmetric/asymmetric filters, product filters, and scoped rates).
    const bool wholeDeletionSymmetry =
        !hasDeleteMoleculesModifier(rule) &&
        direction.wholeSpeciesDeletions.size() == direction.reactantPatterns.size();
    double asymmetricFilterSymmetryDivisor = 1.0;
    double popAsymmetricSymmetryDivisor = 1.0;
    {
        std::vector<bool> grouped(direction.reactantPatterns.size(), false);
        for (std::size_t first = 0; first < direction.reactantPatterns.size(); ++first) {
            if (grouped[first]) continue;
            const auto moleculeCount =
                direction.reactantPatterns[first].molecules().size();
            if (moleculeCount == 0) continue;
            std::vector<std::size_t> duplicates{first};
            std::vector<std::vector<std::size_t>> duplicateMappings;
            std::vector<std::size_t> selfMapping(moleculeCount);
            for (std::size_t m = 0; m < moleculeCount; ++m) selfMapping[m] = m;
            duplicateMappings.push_back(std::move(selfMapping));
            grouped[first] = true;
            for (std::size_t other = first + 1;
                 other < direction.reactantPatterns.size(); ++other) {
                if (grouped[other] ||
                    direction.reactantPatterns[other].molecules().size() != moleculeCount)
                    continue;
                const auto mapping = patternMoleculeMapping(
                    direction.reactantPatterns[first], direction.reactantPatterns[other]);
                if (!mapping) continue;
                duplicates.push_back(other);
                duplicateMappings.push_back(*mapping);
                grouped[other] = true;
            }
            if (duplicates.size() < 2) continue;
            bool actionsSymmetric = true;
            bool filtersSymmetric = true;
            bool allSameMatchOnce = true;
            for (std::size_t dupIdx = 1; dupIdx < duplicates.size(); ++dupIdx) {
                if (reactantMatchOnce[duplicates[dupIdx]] != reactantMatchOnce[duplicates[0]]) {
                    allSameMatchOnce = false;
                }
                if (!filtersInvariantUnderReactantSwap(
                        direction.filters, duplicates[0], duplicates[dupIdx])) {
                    filtersSymmetric = false;
                }
                if (!wholeDeletionSymmetry) {
                    std::vector<std::pair<std::size_t, std::size_t>> swaps;
                    swaps.reserve(moleculeCount);
                    for (std::size_t m = 0; m < moleculeCount; ++m) {
                        swaps.emplace_back(
                            flattened->patternOffsets[duplicates[0]] + duplicateMappings[0][m],
                            flattened->patternOffsets[duplicates[dupIdx]] + duplicateMappings[dupIdx][m]);
                    }
                    if (!actionsInvariantUnderSwaps(loweredActions, swaps)) {
                        actionsSymmetric = false;
                        break;
                    }
                }
            }
            if (!actionsSymmetric) continue;
            const bool allowInterchangeable =
                direction.localScopes.empty() && !hasProductFilter && filtersSymmetric &&
                allSameMatchOnce;
            if (!allowInterchangeable) {
                // Keep ordered matching so slot-specific filters, product filters, and
                // scoped expressions evaluate on exact slots while preserving the
                // canonical reaction-center permutation symmetry divisor.
                double fact = 1.0;
                for (std::size_t k = 2; k <= duplicates.size(); ++k) {
                    fact *= static_cast<double>(k);
                }
                asymmetricFilterSymmetryDivisor *= fact;
                if (moleculeCount == 1) {
                    const auto nodeIdx = flattened->patternOffsets[duplicates[0]];
                    if (nodeIdx < loweredPattern.nodes.size() &&
                        loweredPattern.nodes[nodeIdx].molecule_type < result.model.molecule_types.size() &&
                        result.model.molecule_types[loweredPattern.nodes[nodeIdx].molecule_type].is_population) {
                        popAsymmetricSymmetryDivisor *= fact;
                    }
                }
                continue;
            }
            for (std::size_t molecule = 0; molecule < moleculeCount; ++molecule) {
                std::vector<std::size_t> interchangeable;
                interchangeable.reserve(duplicates.size());
                for (std::size_t dupIdx = 0; dupIdx < duplicates.size(); ++dupIdx) {
                    const auto reactant = duplicates[dupIdx];
                    const auto targetMolecule = duplicateMappings[dupIdx][molecule];
                    interchangeable.push_back(
                        flattened->patternOffsets[reactant] + targetMolecule);
                }
                loweredPattern.interchangeable.push_back(std::move(interchangeable));
            }
        }
    }

    ExpandedRuleIR lowered;
    lowered.id = id;
    lowered.name = entity;
    lowered.pattern = std::move(loweredPattern);
    lowered.actions = std::move(loweredActions);
    lowered.reactant_pattern_offsets = flattened->patternOffsets;
    lowered.destroy_complex_patterns = std::move(destroyComplexPatterns);
    lowered.created_compartment_inherit = std::move(createdCompartmentInherit);
    lowered.product_molecularity = computeProductMolecularity(
        direction, *flattened, directionNodes, lowered.actions);
    if (popAsymmetricSymmetryDivisor > 1.0) {
        lowered.annotations["bng.pop_asymmetric_symmetry_divisor"] =
            std::to_string(popAsymmetricSymmetryDivisor);
    }
    addPredicates(lowered.pattern, lowered.predicates);

    const auto partiallyExpandedRate = source.expandFunctions(
        direction.rateLaw->resolvedExpression());
    std::set<std::size_t> activeRateFunctions;
    const auto expandedRate = expandZeroArgumentRateFunctions(
        partiallyExpandedRate, source, activeRateFunctions);
    if (!expandedRate) {
        issue(result, BngLoweringSeverity::Error, entity,
              "rate references an invalid or recursive global function");
        return;
    }
    const bool usesArrheniusBuiltin = resolvedExpressionUsesArrhenius(*expandedRate);
    const bng::compile::ResolvedExpression* arrheniusNode = nullptr;
    double arrheniusPrefactor = 1.0;
    bool extractedPrefactoredArrhenius = false;
    if (direction.rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy &&
        expandedRate->kind == bng::compile::ResolvedExpressionKind::BuiltinCall &&
        expandedRate->builtin == bng::compile::BuiltinFunction::Arrhenius) {
        arrheniusNode = &*expandedRate;
        extractedPrefactoredArrhenius = true;
    } else if (usesArrheniusBuiltin) {
        std::function<bool(const bng::compile::ResolvedExpression&, double&)> extractArr =
            [&](const bng::compile::ResolvedExpression& expr, double& scale) -> bool {
            using Kind = bng::compile::ResolvedExpressionKind;
            using Unary = bng::compile::UnaryOp;
            using Binary = bng::compile::BinaryOp;
            if (expr.kind == Kind::BuiltinCall &&
                expr.builtin == bng::compile::BuiltinFunction::Arrhenius) {
                if (arrheniusNode != nullptr) return false;
                arrheniusNode = &expr;
                return true;
            }
            if (expr.kind == Kind::Unary && expr.unaryOp == Unary::Plus &&
                expr.arguments.size() == 1) {
                return extractArr(expr.arguments[0], scale);
            }
            if (expr.kind == Kind::Binary && expr.binaryOp && expr.arguments.size() == 2) {
                const bool leftHas = resolvedExpressionUsesArrhenius(expr.arguments[0]);
                const bool rightHas = resolvedExpressionUsesArrhenius(expr.arguments[1]);
                if (leftHas && rightHas) return false;
                if (*expr.binaryOp == Binary::Multiply) {
                    const auto& cExpr = leftHas ? expr.arguments[1] : expr.arguments[0];
                    const auto& aExpr = leftHas ? expr.arguments[0] : expr.arguments[1];
                    const auto cVal = constantExpression(cExpr, source);
                    if (!cVal || !std::isfinite(*cVal) || *cVal < 0.0) return false;
                    scale *= *cVal;
                    return extractArr(aExpr, scale);
                }
                if (*expr.binaryOp == Binary::Divide && leftHas) {
                    const auto cVal = constantExpression(expr.arguments[1], source);
                    if (!cVal || !std::isfinite(*cVal) || *cVal <= 0.0) return false;
                    scale /= *cVal;
                    return extractArr(expr.arguments[0], scale);
                }
            }
            return false;
        };
        double scale = 1.0;
        if (extractArr(*expandedRate, scale) && arrheniusNode != nullptr &&
            std::isfinite(scale) && scale >= 0.0) {
            arrheniusPrefactor = scale;
            extractedPrefactoredArrhenius = true;
        }
    }
    const bool isArrheniusRate =
        direction.rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy ||
        extractedPrefactoredArrhenius;
    if (usesArrheniusBuiltin && !extractedPrefactoredArrhenius) {
        issue(result, BngLoweringSeverity::Error, entity,
              "nested or non-constant prefactored Arrhenius expression is not supported in NFnext lowering");
        return;
    }
    if (!source.barrierFactors().empty() && !bng::compile::energy::generalEnergyEnabled()) {
        issue(result, BngLoweringSeverity::Error, entity,
              std::string("model uses barrier patterns but ") +
                  bng::compile::energy::generalEnergyGateName() + " is not set");
        return;
    }
    if (isArrheniusRate && rule.hasDrivingWork() &&
        !bng::compile::energy::generalEnergyEnabled()) {
        issue(result, BngLoweringSeverity::Error, entity,
              std::string("model uses driven_by() reservoir work on Arrhenius rule but ") +
                  bng::compile::energy::generalEnergyGateName() + " is not set");
        return;
    }
    const bool zeroPrefactorArrhenius = isArrheniusRate && arrheniusPrefactor == 0.0;
    const double arrheniusEaOffset =
        (isArrheniusRate && arrheniusPrefactor > 0.0) ? -std::log(arrheniusPrefactor) : 0.0;
    const bool energyModulatedArrhenius =
        isArrheniusRate && !zeroPrefactorArrhenius &&
        (!source.energyFactors().empty() || !source.barrierFactors().empty() ||
         rule.hasDrivingWork());
    const auto drivingWorkValue = rule.drivingWorkValue();
    const bool hasStaticDrivingWork =
        drivingWorkValue && std::isfinite(*drivingWorkValue);
    const bool expandableEnergyStateChange =
        energyModulatedArrhenius &&
        direction.mutations.size() == 1 &&
        direction.reactantPatterns.size() == 1 &&
        direction.mutations.front().kind == BngMutationKind::ChangeState &&
        direction.mutations.front().newStateId.has_value() &&
        direction.mutations.front().source.side == BngPatternSide::Reactant &&
        (!drivingWorkValue || hasStaticDrivingWork);
    const bool expandableEnergyBinding =
        energyModulatedArrhenius &&
        direction.mutations.size() == 1 &&
        direction.reactantPatterns.size() == 2 &&
        direction.reactantPatterns[0].molecules().size() == 1 &&
        direction.reactantPatterns[1].molecules().size() == 1 &&
        direction.mutations.front().kind == BngMutationKind::AddBond &&
        direction.mutations.front().source.side == BngPatternSide::Reactant &&
        direction.mutations.front().partner.side == BngPatternSide::Reactant &&
        (!drivingWorkValue || hasStaticDrivingWork);
    const bool expandableEnergyUnbinding =
        energyModulatedArrhenius &&
        direction.mutations.size() == 1 &&
        direction.reactantPatterns.size() == 1 &&
        direction.reactantPatterns[0].molecules().size() == 2 &&
        direction.mutations.front().kind == BngMutationKind::DeleteBond &&
        direction.mutations.front().source.side == BngPatternSide::Reactant &&
        direction.mutations.front().partner.side == BngPatternSide::Reactant &&
        (!drivingWorkValue || hasStaticDrivingWork);
    const bool pureDrivenArrheniusNoEnergy =
        energyModulatedArrhenius &&
        source.energyFactors().empty() && source.barrierFactors().empty() &&
        rule.hasDrivingWork() && hasStaticDrivingWork &&
        !expandableEnergyStateChange && !expandableEnergyBinding && !expandableEnergyUnbinding;
    if (energyModulatedArrhenius && !expandableEnergyStateChange &&
        !expandableEnergyBinding && !expandableEnergyUnbinding && !pureDrivenArrheniusNoEnergy) {
        issue(result, BngLoweringSeverity::Error, entity,
              "energy-modulated Arrhenius rule form is not yet supported in NFnext lowering");
        return;
    }
    std::optional<double> constant;
    if (zeroPrefactorArrhenius) {
        constant = 0.0;
    } else if (pureDrivenArrheniusNoEnergy) {
        const auto& rateExpr = arrheniusNode ? *arrheniusNode : *expandedRate;
        if (rateExpr.arguments.size() != 2) {
            issue(result, BngLoweringSeverity::Error, entity, "Arrhenius requires phi and activation energy");
            return;
        }
        const auto phi = constantExpression(rateExpr.arguments[0], source);
        const auto eaRaw = constantExpression(rateExpr.arguments[1], source);
        if (!phi || !eaRaw) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated Arrhenius requires static phi and activation energy");
            return;
        }
        const double eaVal = *eaRaw + arrheniusEaOffset;
        const double phiEff = reverseDirection ? (1.0 - *phi) : *phi;
        const double exponent = eaVal + (reverseDirection ? phiEff * (*drivingWorkValue) : -phiEff * (*drivingWorkValue));
        constant = std::exp(-exponent);
    } else if (!energyModulatedArrhenius) {
        constant = constantExpression(*expandedRate, source);
    }
    if (constant) {
        if (!std::isfinite(*constant) || *constant < 0.0) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "elementary BioNetGen rate must be finite and non-negative");
            return;
        }
        lowered.rate = *constant;
        lowered.rate_law.kind = RateLawKind::Elementary;
        std::ostringstream rateText;
        rateText.precision(17);
        rateText << *constant;
        lowered.rate_law.expression = rateText.str();
    } else if (!energyModulatedArrhenius) {
        if (!direction.rateLaw->dependencies().function &&
            !direction.rateLaw->dependencies().observable &&
            !direction.rateLaw->dependencies().parameter &&
            !direction.rateLaw->dependencies().delay) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "dynamic NFIR rates require a resolved dependency on an observable, function, delay or parameter");
            return;
        }
        std::set<std::size_t> observableIds;
        const auto expression = observableRateExpression(
            *expandedRate, source, observableIds,
            direction.localScopes.empty() ? nullptr : &direction.localScopes,
            &*flattened, &lowered.local_observable_bindings,
            &result.model.delay_slots);
        if (!expression) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "dynamic rate expression could not be resolved to an NFIR arithmetic expression");
            return;
        }
        lowered.rate = 0.0;
        lowered.rate_law.kind = RateLawKind::Function;
        lowered.rate_law.expression = *expression;
    }
    if (rule.resolvedDelayExpression().has_value()) {
        std::set<std::size_t> activeDelayFns;
        const auto expandedDelay = expandZeroArgumentRateFunctions(
            *rule.resolvedDelayExpression(), source, activeDelayFns);
        const auto delayVal = expandedDelay
            ? constantExpression(*expandedDelay, source)
            : std::nullopt;
        if (!delayVal || !std::isfinite(*delayVal) || *delayVal < 0.0) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "delayed rule duration must be a constant finite nonnegative expression");
            return;
        }
        if (*delayVal > 0.0) {
            if (rule.isNonConsuming()) {
                const std::size_t nReactantNodes = lowered.pattern.nodes.size();
                bool mutatesReactant = false;
                for (const auto& action : lowered.actions) {
                    if (action.kind == ActionKind::Create) continue;
                    if (action.target_node < nReactantNodes) {
                        mutatesReactant = true;
                        break;
                    }
                    if ((action.kind == ActionKind::Bind || action.kind == ActionKind::Unbind) &&
                        action.partner_node < nReactantNodes) {
                        mutatesReactant = true;
                        break;
                    }
                }
                if (mutatesReactant) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "NFnext does not support NonConsuming delayed rules that mutate or delete reactants");
                    return;
                }
                lowered.non_consuming_delay = true;
            }
            bool involvesPopulation = false;
            for (const auto& node : lowered.pattern.nodes) {
                if (node.molecule_type < result.model.molecule_types.size() &&
                    result.model.molecule_types[node.molecule_type].is_population) {
                    involvesPopulation = true;
                    break;
                }
            }
            if (!involvesPopulation) {
                for (const auto& action : lowered.actions) {
                    if (action.kind == ActionKind::Create &&
                        action.molecule_type < result.model.molecule_types.size() &&
                        result.model.molecule_types[action.molecule_type].is_population) {
                        involvesPopulation = true;
                        break;
                    }
                }
            }
            if (involvesPopulation) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "NFnext does not support delayed reactions (delay=tau) involving population species");
                return;
            }
            lowered.delay_duration = *delayVal;
        }
    }
    if (totalRate && !lowered.local_observable_bindings.empty()) {
        issue(result, BngLoweringSeverity::Error, entity,
              "TotalRate keyword is not compatible with scoped functional rates");
        return;
    }
    lowered.annotations.emplace("bng.rule_label", rule.label());
    if (explicitMatchOnce) {
        lowered.annotations.emplace("bng.explicit_match_once", "1");
    }
    if (hasDeleteMoleculesModifier(rule)) {
        lowered.annotations.emplace("bng.delete_molecules", "1");
    }
    if (explicitMatchOnce || anyPureContextMatchOnce) {
        lowered.match_once = true;
        lowered.reactant_match_once = reactantMatchOnce;
    } else {
        lowered.match_once = false;
    }
    lowered.total_rate = totalRate;
    lowered.move_connected = moveConnected;
    lowered.filters = std::move(loweredFilters);

    // Detect species-level prefix compartment transport (@SRC:A() -> @DST:A()),
    // including 2D surface-to-surface endocytosis/exocytosis (@PM:R() -> @EM:R()).
    if (!source.compartments().empty()) {
        for (const auto& action : lowered.actions) {
            if (action.kind != ActionKind::SetCompartment) continue;
            if (action.target_node >= lowered.pattern.nodes.size()) continue;
            std::size_t rPatIdx = 0;
            for (std::size_t pi = 0; pi < lowered.reactant_pattern_offsets.size(); ++pi) {
                if (lowered.reactant_pattern_offsets[pi] <= action.target_node) rPatIdx = pi;
            }
            if (rPatIdx < direction.reactantPatterns.size() &&
                direction.reactantPatterns[rPatIdx].compartmentIsPrefix()) {
                for (const auto& pp : direction.productPatterns) {
                    if (pp.compartmentIsPrefix() && pp.compartmentId().has_value() &&
                        static_cast<CompartmentId>(pp.compartmentId()->value()) ==
                            static_cast<CompartmentId>(action.value)) {
                        lowered.species_level_transport = true;
                        break;
                    }
                }
            }
            if (lowered.species_level_transport) break;
        }
        std::set<std::pair<std::size_t, std::size_t>> recordedSurfacePairs;
        for (const auto& [productRef, reactantRef] :
             directionMoleculeMappings(rule, reverseDirection)) {
            if (productRef.patternIndex >= direction.productPatterns.size() ||
                reactantRef.patternIndex >= direction.reactantPatterns.size()) continue;
            const auto& prodPattern = direction.productPatterns[productRef.patternIndex];
            const auto& reactPattern = direction.reactantPatterns[reactantRef.patternIndex];
            if (!reactPattern.compartmentIsPrefix() || !prodPattern.compartmentIsPrefix()) continue;
            if (!reactPattern.compartmentId() || !prodPattern.compartmentId()) continue;
            if (*reactPattern.compartmentId() == *prodPattern.compartmentId()) continue;
            const auto* rComp = source.compartment(*reactPattern.compartmentId());
            const auto* pComp = source.compartment(*prodPattern.compartmentId());
            if (!rComp || !pComp || rComp->dimension != 2 || pComp->dimension != 2) continue;
            if (!recordedSurfacePairs.emplace(reactantRef.patternIndex, productRef.patternIndex).second) {
                continue;
            }
            const auto anchorNode = nodeFor(reactantRef, *flattened);
            if (!anchorNode) continue;
            lowered.surface_transports.emplace_back(
                *anchorNode,
                static_cast<CompartmentId>(reactPattern.compartmentId()->value()),
                static_cast<CompartmentId>(prodPattern.compartmentId()->value()));
            lowered.species_level_transport = true;
        }
    }

    lowered.symmetry_divisor = computeWithinPatternSymmetry(
        lowered.pattern, lowered.actions, lowered.reactant_pattern_offsets,
        lowered.destroy_complex_patterns, reactantMatchOnce, source,
        lowered.local_observable_bindings, lowered.created_compartment_inherit,
        lowered.surface_transports) *
        asymmetricFilterSymmetryDivisor;

    // Honor NumberPerQuantityUnit (numeric literal or parameter name, A10-08).
    double numberPerQuantityUnit = 1.0;
    {
        std::string npquError;
        const auto resolvedNpqu = bng::compile::resolveNumberPerQuantityUnit(source, &npquError);
        if (!npquError.empty()) {
            issue(result, BngLoweringSeverity::Error, entity, npquError);
            return;
        }
        if (resolvedNpqu) {
            numberPerQuantityUnit = *resolvedNpqu;
        }
    }

    double volumeFactor = 1.0;
    if (!source.compartments().empty() && !rule.isAbsoluteFlux()) {
        auto effectivePatternCompartment = [&](const BngPattern& pat, bool& anyMolMissing)
            -> std::optional<bng::compile::CompartmentId> {
            anyMolMissing = false;
            if (pat.compartmentId()) return pat.compartmentId();
            std::optional<bng::compile::CompartmentId> surfaceComp;
            std::optional<bng::compile::CompartmentId> firstComp;
            for (const auto& mol : pat.molecules()) {
                if (!mol.compartmentId) {
                    anyMolMissing = true;
                    continue;
                }
                if (!firstComp) firstComp = mol.compartmentId;
                const auto* c = source.compartment(*mol.compartmentId);
                if (c && c->dimension == 2) {
                    surfaceComp = mol.compartmentId;
                }
            }
            if (pat.molecules().empty()) anyMolMissing = true;
            return surfaceComp ? surfaceComp : firstComp;
        };
        if (direction.reactantPatterns.empty()) {
            // Untyped 0th-order synthesis scales by compartment volume * NumberPerQuantityUnit
            // when all product patterns resolve to the exact same species compartment (A03-05).
            if (!direction.productPatterns.empty()) {
                std::optional<bng::compile::CompartmentId> commonComp;
                bool allSameComp = true;
                for (const auto& pPat : direction.productPatterns) {
                    bool anyMissing = false;
                    const auto pCompId = effectivePatternCompartment(pPat, anyMissing);
                    if (!pCompId) {
                        allSameComp = false;
                        break;
                    }
                    if (!commonComp) {
                        commonComp = pCompId;
                    } else if (*commonComp != *pCompId) {
                        allSameComp = false;
                        break;
                    }
                }
                if (allSameComp && commonComp) {
                    const auto* comp = source.compartment(*commonComp);
                    if (comp && std::isfinite(comp->volume) && comp->volume > 0.0) {
                        volumeFactor = comp->volume * numberPerQuantityUnit;
                    }
                }
            }
        } else if (direction.reactantPatterns.size() >= 2 && !totalRate) {
            std::vector<bng::compile::ReactantCompartment> rcList;
            bool anyUnqualified = false;
            auto volumeHasAdjacentSurface = [&](bng::compile::CompartmentId volId) -> bool {
                const auto* volComp = source.compartment(volId);
                if (!volComp || volComp->dimension != 3) return false;
                for (const auto& c : source.compartments()) {
                    if (c.dimension != 2) continue;
                    if ((c.parent.has_value() && *c.parent == volId) ||
                        (volComp->parent.has_value() && *volComp->parent == c.id)) {
                        return true;
                    }
                }
                return false;
            };
            for (const auto& rPat : direction.reactantPatterns) {
                bool molMissing = false;
                const auto rCompId = effectivePatternCompartment(rPat, molMissing);
                if (rCompId && !molMissing) {
                    const auto* comp = source.compartment(*rCompId);
                    if (comp && std::isfinite(comp->volume) && comp->volume > 0.0) {
                        // A03-01: A molecule-level 3D pattern (not species-prefix @VOL: and not
                        // containing a 2D surface) can match a complex anchored to an adjacent 2D
                        // surface (e.g. L@EC.R@PM), whose species compartment is the 2D surface.
                        if (!rPat.compartmentIsPrefix() && comp->dimension == 3 &&
                            volumeHasAdjacentSurface(*rCompId)) {
                            anyUnqualified = true;
                        } else {
                            rcList.push_back({comp->dimension, comp->volume * numberPerQuantityUnit});
                        }
                    }
                } else {
                    anyUnqualified = true;
                }
            }
            if (anyUnqualified) {
                // Scale dynamically per candidate match from runtime complex compartments (NFN-09d / A03-01).
                lowered.has_unqualified_compartments = true;
                volumeFactor = 1.0;
            } else {
                const auto factor = bng::compile::reactantUnitConversionFactor(rcList);
                if (factor) {
                    volumeFactor = *factor;
                }
            }
        }
    }
    lowered.volume_factor = volumeFactor;

    if (source.features().contains(bng::compile::Feature::Units) &&
        (!direction.rateLaw || !direction.rateLaw->unit.has_value())) {
        issue(result, BngLoweringSeverity::Error, entity,
              "every rate in a unit-bearing NFnext model must have a typed physical unit");
        return;
    }

    if (direction.rateLaw && direction.rateLaw->unit.has_value()) {
        if (!constant || lowered.rate_law.kind != RateLawKind::Elementary) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "physical unit rate conversion requires a constant elementary rate in NFnext");
            return;
        }
        const auto validStaticVolume = [&](bng::compile::CompartmentId cid) {
            const auto* comp = source.compartment(cid);
            return comp != nullptr && comp->dimension == 3 &&
                   !comp->volumeTimeDependent &&
                   std::isfinite(comp->volume) && comp->volume > 0.0 &&
                   comp->declaredUnit.has_value() &&
                   comp->declaredUnit->dimension.length == 3 &&
                   comp->declaredUnit->dimension.substance == 0 &&
                   comp->declaredUnit->dimension.time == 0;
        };
        const auto patternMolComp = [](const BngPattern& pat,
                                       const bng::compile::PatternMoleculeDescriptor& mol) {
            return mol.compartmentId.has_value() ? mol.compartmentId : pat.compartmentId();
        };
        bng::units::ConversionContext baseContext;
        {
            std::string npquError;
            const auto resolvedNpqu = bng::compile::resolveNumberPerQuantityUnit(source, &npquError);
            if (!npquError.empty()) {
                issue(result, BngLoweringSeverity::Error, entity, npquError);
                return;
            }
            if (resolvedNpqu) baseContext.numberPerQuantityUnit = *resolvedNpqu;
        }
        const auto molecularity = direction.reactantPatterns.size();
        bng::units::ConversionContext context = baseContext;
        if (molecularity == 0) {
            std::optional<bng::compile::CompartmentId> pCompId;
            std::size_t productMols = 0;
            for (const auto& prod : direction.productPatterns) {
                for (const auto& mol : prod.molecules()) {
                    ++productMols;
                    const auto cid = patternMolComp(prod, mol);
                    if (!cid) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "physical zero-order rate requires one declared product compartment");
                        return;
                    }
                    if (pCompId && *pCompId != *cid) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "physical zero-order products in multiple compartments are ambiguous");
                        return;
                    }
                    pCompId = cid;
                }
            }
            if (productMols == 0 || !pCompId) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "physical zero-order rate requires one declared product compartment");
                return;
            }
            if (!validStaticVolume(*pCompId)) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "physical zero-order rate requires a static declared product volume unit");
                return;
            }
            const auto* decl = source.compartment(*pCompId);
            context.compartmentVolume = decl->volume;
            context.volumeUnit = decl->declaredUnit;
            const auto conversion = bng::units::stochasticRateFactor(*direction.rateLaw->unit, 0, context);
            if (!conversion || !conversion.factor.has_value() || !std::isfinite(*conversion.factor) ||
                *conversion.factor < 0.0) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "physical zero-order rate unit cannot be converted to a count rate");
                return;
            }
            lowered.rate = *constant * *conversion.factor;
            // Typed conversion includes volume and any required mole/item bridge.
            lowered.volume_factor = 1.0;
        } else if (molecularity == 1) {
            for (const auto& pat : direction.reactantPatterns) {
                for (const auto& mol : pat.molecules()) {
                    const auto cid = patternMolComp(pat, mol);
                    if (cid && !validStaticVolume(*cid)) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "physical unimolecular rate requires a positive static declared 3D compartment");
                        return;
                    }
                }
            }
            for (const auto& pat : direction.productPatterns) {
                for (const auto& mol : pat.molecules()) {
                    const auto cid = patternMolComp(pat, mol);
                    if (cid && !validStaticVolume(*cid)) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "physical unimolecular rate requires a positive static declared 3D compartment");
                        return;
                    }
                }
            }
            const auto conversion = bng::units::stochasticRateFactor(*direction.rateLaw->unit, 1, context);
            if (!conversion || !conversion.factor.has_value() || !std::isfinite(*conversion.factor) ||
                *conversion.factor < 0.0) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "physical unimolecular rate unit cannot be converted to a count rate");
                return;
            }
            lowered.rate = *constant * *conversion.factor;
            lowered.volume_factor = 1.0;
        } else {
            const std::string missingVolumeMessage =
                molecularity == 2
                    ? "physical bimolecular rate requires one declared reactant volume unit"
                    : "physical multi-reactant rate requires one declared reactant volume unit";
            std::optional<bng::compile::CompartmentId> sharedCompId;
            for (const auto& rPat : direction.reactantPatterns) {
                for (const auto& mol : rPat.molecules()) {
                    const auto cid = patternMolComp(rPat, mol);
                    if (!cid) {
                        issue(result, BngLoweringSeverity::Error, entity, missingVolumeMessage);
                        return;
                    }
                    if (sharedCompId && *sharedCompId != *cid) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "physical multi-reactant rate spanning multiple compartments is ambiguous");
                        return;
                    }
                    sharedCompId = cid;
                }
            }
            if (!sharedCompId || !validStaticVolume(*sharedCompId)) {
                issue(result, BngLoweringSeverity::Error, entity, missingVolumeMessage);
                return;
            }
            const auto* decl = source.compartment(*sharedCompId);
            // Convert directly using the full compartment volume and volume
            // unit so every molecularity >= 2 gets exact 1/(N_A*V)^(m-1)
            // count-rate scaling once, and reset geometric volume_factor to 1.
            context.compartmentVolume = decl->volume;
            context.volumeUnit = decl->declaredUnit;
            const auto conversion = bng::units::stochasticRateFactor(
                *direction.rateLaw->unit, molecularity, context);
            if (!conversion || !conversion.factor.has_value() ||
                !std::isfinite(*conversion.factor) || *conversion.factor < 0.0) {
                issue(result, BngLoweringSeverity::Error, entity,
                      molecularity == 2
                          ? "physical bimolecular rate unit cannot be converted to a count rate"
                          : "physical multi-reactant rate unit cannot be converted to a count rate");
                return;
            }
            lowered.rate = *constant * (*conversion.factor);
            lowered.volume_factor = 1.0;
        }
        if (!std::isfinite(lowered.rate) || lowered.rate < 0.0) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "converted physical count rate must be finite and non-negative");
            return;
        }
        std::ostringstream rateText;
        rateText.precision(17);
        rateText << lowered.rate;
        lowered.rate_law.expression = rateText.str();
    }

    if (expandableEnergyStateChange) {
        const auto& mutation = direction.mutations.front();
        if (mutation.source.patternIndex >= direction.reactantPatterns.size() ||
            mutation.source.moleculeIndex >= lowered.pattern.nodes.size()) {
            issue(result, BngLoweringSeverity::Error, entity, "invalid energy state-change mutation source");
            return;
        }
        const auto& reactantMol = direction.reactantPatterns[mutation.source.patternIndex]
                                      .molecules().at(mutation.source.moleculeIndex);
        if (mutation.source.siteIndex >= reactantMol.sites.size() ||
            !reactantMol.moleculeTypeId || !reactantMol.sites[mutation.source.siteIndex].componentType ||
            reactantMol.sites[mutation.source.siteIndex].stateConstraintResolved.kind != bng::compile::StateConstraintKind::Exact ||
            !reactantMol.sites[mutation.source.siteIndex].stateConstraintResolved.exact) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated state change requires a typed exact-state reactant site");
            return;
        }
        const auto& rateExpr = arrheniusNode ? *arrheniusNode : *expandedRate;
        if (rateExpr.arguments.size() != 2) {
            issue(result, BngLoweringSeverity::Error, entity, "Arrhenius requires phi and activation energy");
            return;
        }
        const auto phi = constantExpression(rateExpr.arguments[0], source);
        const auto eaRaw = constantExpression(rateExpr.arguments[1], source);
        if (!phi || !eaRaw) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated Arrhenius requires static phi and activation energy");
            return;
        }
        const std::optional<double> ea = *eaRaw + arrheniusEaOffset;

        const auto molTypeId = reactantMol.moleculeTypeId->value();
        const auto centerSiteTypeId = reactantMol.sites[mutation.source.siteIndex].componentType->index;
        const auto fromStateId = reactantMol.sites[mutation.source.siteIndex].stateConstraintResolved.exact->index;
        const auto toStateId = mutation.newStateId->index;

        double barrierContribution = 0.0;
        if (!source.barrierFactors().empty()) {
            const auto* molTypeDecl = source.moleculeType(*reactantMol.moleculeTypeId);
            const auto* compDecl = source.component(*reactantMol.sites[mutation.source.siteIndex].componentType);
            const auto* fromStateDecl = source.stateName(*reactantMol.sites[mutation.source.siteIndex].stateConstraintResolved.exact);
            const auto* toStateDecl = source.stateName(bng::compile::StateId{
                *reactantMol.sites[mutation.source.siteIndex].componentType, mutation.newStateId->index});
            if (!molTypeDecl || !compDecl || !fromStateDecl || !toStateDecl) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "energy-modulated state change barrier center could not be resolved");
                return;
            }
            const auto centerKey = bng::compile::energy::ReactionCenterKey::stateChange(
                molTypeDecl->name, compDecl->name, *fromStateDecl, *toStateDecl);
            for (const auto& barrier : source.barrierFactors()) {
                if (!barrier.centerResolved) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "barrier pattern has no supported reaction center");
                    return;
                }
                if (barrier.reactionCenter == centerKey) {
                    if (!barrier.evaluatedValue) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "barrier pattern energy is not statically evaluable");
                        return;
                    }
                    barrierContribution += *barrier.evaluatedValue;
                }
            }
        }

        // Decide whether any relevant energy pattern requires exact runtime per-match
        // deltaG evaluation (partner molecule/state, homotypic multi-molecule Ising
        // couplings, duplicate-site patterns, compartments, or center-site bond constraints).
        auto molTypeHasDupSites = [&](std::size_t mtId) -> bool {
            const auto* mt = source.moleculeType(bng::compile::MoleculeTypeId::fromDenseIndex(mtId));
            if (!mt) return false;
            for (std::size_t i = 0; i < mt->components.size(); ++i)
                for (std::size_t j = i + 1; j < mt->components.size(); ++j)
                    if (mt->components[i].name == mt->components[j].name) return true;
            return false;
        };
        bool useRuntimeArrhenius = molTypeHasDupSites(molTypeId);
        if (!useRuntimeArrhenius) {
            for (const auto& ep : source.energyFactors()) {
                if (energyPatternHasCompartment(ep)) {
                    useRuntimeArrhenius = true;
                    break;
                }
                bool relevant = false;
                int weighted = 0;
                for (const auto& mol : ep.pattern.molecules()) {
                    if (!mol.moleculeTypeId) continue;
                    if (mol.moleculeTypeId->value() == molTypeId) {
                        ++weighted;
                        for (const auto& site : mol.sites) {
                            if (site.componentType && site.componentType->index == centerSiteTypeId &&
                                site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact) {
                                relevant = true;
                            }
                        }
                    }
                }
                if (!relevant) continue;
                if (weighted != 1 || ep.pattern.molecules().size() > 1) {
                    useRuntimeArrhenius = true;
                    break;
                }
                // Check if center site itself has a bond constraint or any site has Exact bond.
                for (const auto& site : ep.pattern.molecules().front().sites) {
                    if (!site.componentType) continue;
                    for (const auto& b : patternBonds(site)) {
                        if (b.kind == bng::compile::BondConstraintKind::Exact) {
                            useRuntimeArrhenius = true;
                            break;
                        }
                        if (site.componentType->index == centerSiteTypeId &&
                            (b.kind == bng::compile::BondConstraintKind::Bound ||
                             b.kind == bng::compile::BondConstraintKind::Unbound)) {
                            // Only requires runtime Arrhenius when the rule's own center site
                            // does not already guarantee the exact same bond state (e.g. an
                            // unbound energy pattern A(x~u) on rule A(x~u) -> A(x~p) is static!).
                            bool ruleGuaranteesSame = false;
                            for (const auto& rb : patternBonds(reactantMol.sites[mutation.source.siteIndex])) {
                                if (rb.kind == b.kind) {
                                    ruleGuaranteesSame = true;
                                    break;
                                }
                            }
                            if (!ruleGuaranteesSame) {
                                useRuntimeArrhenius = true;
                                break;
                            }
                        }
                    }
                    if (useRuntimeArrhenius) break;
                }
                if (useRuntimeArrhenius) break;
            }
        }
        if (useRuntimeArrhenius) {
            const double work = drivingWorkValue ? *drivingWorkValue : 0.0;
            lowered.runtime_arrhenius = RuntimeArrheniusInfo{
                true, *phi, *ea, barrierContribution, work, reverseDirection};
            lowered.rate = 0.0;
            lowered.rate_law.kind = RateLawKind::Elementary;
            lowered.rate_law.expression = "0";
            result.model.expanded_rules.push_back(std::move(lowered));
            return;
        }

        struct BondCondSC {
            std::string key;
            std::uint32_t site{0};
            bool requireBound{true};
        };
        struct StateCond {
            std::string key;
            std::uint32_t site{0};
            std::int32_t state{0};
            std::vector<std::int32_t> otherStates;
        };
        std::map<std::string, BondCondSC> condMap;
        std::map<std::string, StateCond> stateCondMap;
        std::vector<int> always;
        // For each conditional energy pattern pi, track all required bond/state condition keys (AND semantics, ETH-08).
        std::map<int, std::vector<std::pair<bool, std::string>>> epRequiredConds; // (isState, key)

        struct CenterContribution {
            bool has_center{false};
            int coefficient{0};
        };
        auto signedCenterContribution = [&](std::size_t patternIndex) -> CenterContribution {
            const auto& ep = source.energyFactors()[patternIndex];
            CenterContribution res;
            for (const auto& mol : ep.pattern.molecules()) {
                if (!mol.moleculeTypeId || mol.moleculeTypeId->value() != molTypeId) continue;
                for (const auto& site : mol.sites) {
                    if (!site.componentType || site.componentType->index != centerSiteTypeId) continue;
                    if (site.stateConstraintResolved.kind != bng::compile::StateConstraintKind::Exact ||
                        !site.stateConstraintResolved.exact) continue;
                    res.has_center = true;
                    const auto st = site.stateConstraintResolved.exact->index;
                    if (st == toStateId) ++res.coefficient;
                    else if (st == fromStateId) --res.coefficient;
                }
            }
            return res;
        };
        auto appendDynamicEnergyTerm = [&](int coefficient,
                                           const bng::compile::CompiledEnergyFactor& ep,
                                           std::vector<std::string>& terms) -> bool {
            if (coefficient == 0) return true;
            std::set<std::size_t> activeFunctions;
            const auto expandedEp = expandZeroArgumentRateFunctions(
                source.expandFunctions(ep.expression), source, activeFunctions);
            if (!expandedEp) return false;
            std::set<std::size_t> observableIds;
            const auto expression = observableRateExpression(*expandedEp, source, observableIds);
            if (!expression) return false;
            std::ostringstream term;
            term << '(' << coefficient << "*(" << *expression << "))";
            terms.push_back(term.str());
            return true;
        };

        // Helper: returns true if (molTypeId, siteIdx) can ever hold a bond in any
        // seed species or rule product pattern. If a site can never be bound in the
        // model, an Unbound constraint on it is tautologically true and needs no
        // branch split.
        auto siteCanEverBeBound = [&](std::size_t mtId, std::size_t sIdx) -> bool {
            auto checkPattern = [&](const bng::compile::Pattern& pat) -> bool {
                for (const auto& pm : pat.molecules()) {
                    if (!pm.moleculeTypeId || pm.moleculeTypeId->value() != mtId) continue;
                    for (const auto& ps : pm.sites) {
                        if (!ps.componentType || ps.componentType->index != sIdx) continue;
                        for (const auto& pb : patternBonds(ps)) {
                            if (pb.kind == bng::compile::BondConstraintKind::Exact ||
                                pb.kind == bng::compile::BondConstraintKind::Bound) {
                                return true;
                            }
                        }
                    }
                }
                return false;
            };
            for (const auto& sd : source.seeds()) {
                if (checkPattern(sd.pattern)) return true;
            }
            for (const auto& r : source.rules()) {
                for (const auto& pp : r.forward().productPatterns) {
                    if (checkPattern(pp)) return true;
                }
                if (r.reverse()) {
                    for (const auto& pp : r.reverse()->productPatterns) {
                        if (checkPattern(pp)) return true;
                    }
                }
            }
            return false;
        };

        for (std::size_t pi = 0; pi < source.energyFactors().size(); ++pi) {
            const auto& ep = source.energyFactors()[pi];
            bool relevant = false;
            for (const auto& mol : ep.pattern.molecules()) {
                if (!mol.moleculeTypeId || mol.moleculeTypeId->value() != molTypeId) continue;
                for (const auto& site : mol.sites) {
                    if (site.componentType && site.componentType->index == centerSiteTypeId &&
                        site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact)
                        relevant = true;
                }
            }
            if (!relevant) continue;

            if (!signedCenterContribution(pi).has_center) {
                issue(result, BngLoweringSeverity::Error, entity,
                      "energy-modulated state change requires a reaction-center state constraint in relevant energy patterns");
                return;
            }

            std::vector<std::pair<bool, std::string>> reqs;
            const auto& mol = ep.pattern.molecules().front();
            for (const auto& site : mol.sites) {
                if (!site.componentType || site.componentType->index == centerSiteTypeId) continue;
                const auto bonds = patternBonds(site);
                bool hasBound = false;
                bool hasUnbound = false;
                for (const auto& b : bonds) {
                    if (b.kind == bng::compile::BondConstraintKind::Exact ||
                        b.kind == bng::compile::BondConstraintKind::Bound) hasBound = true;
                    else if (b.kind == bng::compile::BondConstraintKind::Unbound) hasUnbound = true;
                }
                if (hasBound || (hasUnbound && siteCanEverBeBound(molTypeId, site.componentType->index))) {
                    const auto cname = source.component(*site.componentType)->name;
                    const std::string key = cname + (hasBound ? "!+" : "!-");
                    auto& cc = condMap[key];
                    cc.key = key;
                    cc.site = static_cast<std::uint32_t>(site.componentType->index);
                    cc.requireBound = hasBound;
                    reqs.emplace_back(false, key);
                }
                if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact &&
                    site.stateConstraintResolved.exact.has_value()) {
                    const auto* compDecl = source.component(*site.componentType);
                    if (!compDecl || compDecl->stateNames.size() < 2) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "state-conditioned energy pattern requires a multi-state site");
                        return;
                    }
                    const auto requiredState = static_cast<std::int32_t>(
                        site.stateConstraintResolved.exact->index);
                    const auto key = compDecl->name + "~" + std::to_string(requiredState);
                    auto& sc = stateCondMap[key];
                    if (sc.key.empty()) {
                        sc.key = key;
                        sc.site = static_cast<std::uint32_t>(site.componentType->index);
                        sc.state = requiredState;
                        for (std::size_t si = 0; si < compDecl->stateNames.size(); ++si) {
                            if (static_cast<std::int32_t>(si) != requiredState)
                                sc.otherStates.push_back(static_cast<std::int32_t>(si));
                        }
                    }
                    reqs.emplace_back(true, key);
                }
            }
            if (reqs.empty()) {
                always.push_back(static_cast<int>(pi));
            } else {
                epRequiredConds[static_cast<int>(pi)] = std::move(reqs);
            }
        }

        double baseEnergy = 0.0;
        std::vector<std::string> baseDynamicTerms;
        for (int pi : always) {
            const auto center = signedCenterContribution(static_cast<std::size_t>(pi));
            const auto& ep = source.energyFactors()[static_cast<std::size_t>(pi)];
            if (isDynamicEnergyFactor(ep, source)) {
                if (!appendDynamicEnergyTerm(center.coefficient, ep, baseDynamicTerms)) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "dynamic energy expression could not be resolved to NFIR arithmetic");
                    return;
                }
            } else {
                baseEnergy += static_cast<double>(center.coefficient) * energyFactorValue(ep, source);
            }
        }

        std::vector<BondCondSC> conditions;
        conditions.reserve(condMap.size());
        std::map<std::string, std::size_t> bondCondBit;
        for (auto& kv : condMap) {
            bondCondBit[kv.first] = conditions.size();
            conditions.push_back(std::move(kv.second));
        }
        std::vector<StateCond> stateConditions;
        stateConditions.reserve(stateCondMap.size());
        std::map<std::string, std::size_t> stateCondBit;
        for (auto& kv : stateCondMap) {
            stateCondBit[kv.first] = conditions.size() + stateConditions.size();
            stateConditions.push_back(std::move(kv.second));
        }

        const std::size_t totalConditionCount = conditions.size() + stateConditions.size();
        if (totalConditionCount >= 20) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated state change expansion too large for NFnext");
            return;
        }

        // Build per-EP required bitmasks (logical AND — ETH-08).
        std::vector<std::pair<int, std::uint32_t>> epMasks;
        epMasks.reserve(epRequiredConds.size());
        for (const auto& [pi, reqs] : epRequiredConds) {
            std::uint32_t mask = 0;
            for (const auto& [isState, key] : reqs) {
                const std::size_t bit = isState ? stateCondBit.at(key) : bondCondBit.at(key);
                mask |= (std::uint32_t{1} << bit);
            }
            epMasks.emplace_back(pi, mask);
        }

        const std::size_t targetNode = mutation.source.moleculeIndex;
        const int combos = 1 << static_cast<int>(totalConditionCount);
        for (int combo = 0; combo < combos; ++combo) {
            ExpandedRuleIR variant = lowered;
            variant.id = static_cast<RuleId>(id * 1024u + static_cast<RuleId>(combo));
            variant.name = entity + (reverseDirection ? "_rev_v" : "_v") + std::to_string(combo);
            variant.rate_law.kind = RateLawKind::Elementary;
            if (targetNode >= variant.pattern.nodes.size()) continue;
            bool feasible = true;
            for (std::size_t ci = 0; ci < conditions.size() && feasible; ++ci) {
                const bool met = (combo >> ci) & 1;
                const bool wantBound = met ? conditions[ci].requireBound : !conditions[ci].requireBound;
                if (!tryAddBranchBondConstraint(variant.pattern, targetNode, conditions[ci].site, wantBound)) {
                    feasible = false;
                }
            }
            for (std::size_t si = 0; si < stateConditions.size() && feasible; ++si) {
                const bool met = (combo >> (conditions.size() + si)) & 1;
                const auto& sc = stateConditions[si];
                const std::vector<std::int32_t> states =
                    met ? std::vector<std::int32_t>{sc.state} : sc.otherStates;
                if (!tryAddBranchStateConstraint(variant.pattern.nodes[targetNode], sc.site, states)) {
                    feasible = false;
                }
            }
            if (!feasible) continue;
            variant.predicates.clear();
            addPredicates(variant.pattern, variant.predicates);
            double deltaG = baseEnergy;
            std::vector<std::string> dynamicTerms = baseDynamicTerms;
            const auto comboMask = static_cast<std::uint32_t>(combo);
            for (const auto& [pi, reqMask] : epMasks) {
                if ((comboMask & reqMask) != reqMask) continue;
                const auto center = signedCenterContribution(static_cast<std::size_t>(pi));
                const auto& ep = source.energyFactors()[static_cast<std::size_t>(pi)];
                if (isDynamicEnergyFactor(ep, source)) {
                    if (!appendDynamicEnergyTerm(center.coefficient, ep, dynamicTerms)) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "dynamic energy expression could not be resolved to NFIR arithmetic");
                        return;
                    }
                } else {
                    deltaG += static_cast<double>(center.coefficient) * energyFactorValue(ep, source);
                }
            }
            const double work = drivingWorkValue ? *drivingWorkValue : 0.0;
            const double phiEff = reverseDirection ? (1.0 - *phi) : *phi;
            const double constantPart = *ea + barrierContribution + phiEff * deltaG +
                                         (reverseDirection ? phiEff * work : -phiEff * work);
            if (!std::isfinite(constantPart)) {
                issue(result, BngLoweringSeverity::Error, entity, "expanded energy-modulated rate is invalid");
                return;
            }
            if (dynamicTerms.empty()) {
                const double rate = std::exp(-constantPart);
                if (!std::isfinite(rate) || rate < 0.0) {
                    issue(result, BngLoweringSeverity::Error, entity, "expanded energy-modulated rate is invalid");
                    return;
                }
                variant.rate = rate;
                std::ostringstream rateText;
                rateText.precision(17);
                rateText << rate;
                variant.rate_law.expression = rateText.str();
            } else {
                std::ostringstream dynamicDelta;
                for (std::size_t i = 0; i < dynamicTerms.size(); ++i) {
                    if (i != 0) dynamicDelta << '+';
                    dynamicDelta << dynamicTerms[i];
                }
                std::ostringstream rateText;
                rateText.precision(17);
                rateText << "exp(-(" << constantPart << " + (" << phiEff
                         << ")*(" << dynamicDelta.str() << ")))";
                variant.rate = 0.0;
                variant.rate_law.kind = RateLawKind::Function;
                variant.rate_law.expression = rateText.str();
            }
            result.model.expanded_rules.push_back(std::move(variant));
        }
        return;
    }

    if (expandableEnergyBinding || expandableEnergyUnbinding) {
        const auto& mutation = direction.mutations.front();
        const auto nodeA = nodeFor(mutation.source, *flattened);
        const auto nodeB = nodeFor(mutation.partner, *flattened);
        if (!nodeA || !nodeB ||
            mutation.source.patternIndex >= direction.reactantPatterns.size() ||
            mutation.partner.patternIndex >= direction.reactantPatterns.size()) {
            issue(result, BngLoweringSeverity::Error, entity, "invalid energy bond mutation endpoints");
            return;
        }
        const auto& molA = direction.reactantPatterns[mutation.source.patternIndex]
                               .molecules().at(mutation.source.moleculeIndex);
        const auto& molB = direction.reactantPatterns[mutation.partner.patternIndex]
                               .molecules().at(mutation.partner.moleculeIndex);
        if (mutation.source.siteIndex >= molA.sites.size() ||
            mutation.partner.siteIndex >= molB.sites.size() ||
            !molA.moleculeTypeId || !molB.moleculeTypeId ||
            !molA.sites[mutation.source.siteIndex].componentType ||
            !molB.sites[mutation.partner.siteIndex].componentType) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated binding/unbinding requires typed reaction-center sites");
            return;
        }
        const auto& rateExpr = arrheniusNode ? *arrheniusNode : *expandedRate;
        if (rateExpr.arguments.size() != 2) {
            issue(result, BngLoweringSeverity::Error, entity, "Arrhenius requires phi and activation energy");
            return;
        }
        const auto phi = constantExpression(rateExpr.arguments[0], source);
        const auto eaRaw = constantExpression(rateExpr.arguments[1], source);
        if (!phi || !eaRaw) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated Arrhenius requires static phi and activation energy");
            return;
        }
        const std::optional<double> ea = *eaRaw + arrheniusEaOffset;

        const auto molTypeA = molA.moleculeTypeId->value();
        const auto siteA = molA.sites[mutation.source.siteIndex].componentType->index;
        const auto molTypeB = molB.moleculeTypeId->value();
        const auto siteB = molB.sites[mutation.partner.siteIndex].componentType->index;
        const int bondSign = expandableEnergyBinding ? 1 : -1;

        const auto* molDeclA = source.moleculeType(*molA.moleculeTypeId);
        const auto* compDeclA = source.component(*molA.sites[mutation.source.siteIndex].componentType);
        const auto* molDeclB = source.moleculeType(*molB.moleculeTypeId);
        const auto* compDeclB = source.component(*molB.sites[mutation.partner.siteIndex].componentType);
        if (!molDeclA || !compDeclA || !molDeclB || !compDeclB) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated binding/unbinding declarations could not be resolved");
            return;
        }

        double barrierContribution = 0.0;
        if (!source.barrierFactors().empty()) {
            const auto centerKey = bng::compile::energy::ReactionCenterKey::binding(
                molDeclA->name, compDeclA->name, molDeclB->name, compDeclB->name);
            for (const auto& barrier : source.barrierFactors()) {
                if (!barrier.centerResolved) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "barrier pattern has no supported reaction center");
                    return;
                }
                if (barrier.reactionCenter == centerKey) {
                    if (!barrier.evaluatedValue) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "barrier pattern energy is not statically evaluable");
                        return;
                    }
                    barrierContribution += *barrier.evaluatedValue;
                }
            }
        }

        auto declHasDupSites = [](const bng::compile::CompiledMoleculeType* mt) -> bool {
            if (!mt) return false;
            for (std::size_t i = 0; i < mt->components.size(); ++i)
                for (std::size_t j = i + 1; j < mt->components.size(); ++j)
                    if (mt->components[i].name == mt->components[j].name) return true;
            return false;
        };

        // Route to exact runtime per-match deltaG evaluation when any energy pattern
        // has >=3 molecules (cooperativity, ETH-11), duplicate component names (e.g.
        // R(s,s) in energy_cooperativity_adh, ETH-13), wildcard !+ single-molecule
        // patterns (ETH-11), extra bond context (ETH-09), compartments, or homodimer asymmetry.
        bool useRuntimeArrhenius = declHasDupSites(molDeclA) || declHasDupSites(molDeclB);
        if (!useRuntimeArrhenius) {
            for (const auto& ep : source.energyFactors()) {
                if (energyPatternHasCompartment(ep)) {
                    useRuntimeArrhenius = true;
                    break;
                }
                const auto& mols = ep.pattern.molecules();
                if (mols.size() >= 3) {
                    useRuntimeArrhenius = true;
                    break;
                }
                if (mols.size() == 1 && mols[0].moleculeTypeId) {
                    const auto mType = mols[0].moleculeTypeId->value();
                    if (mType == molTypeA || mType == molTypeB) {
                        for (const auto& s : mols[0].sites) {
                            if (!s.componentType) continue;
                            for (const auto& b : patternBonds(s)) {
                                if (b.kind == bng::compile::BondConstraintKind::Bound) {
                                    useRuntimeArrhenius = true;
                                    break;
                                }
                            }
                            if (mols[0].sites.size() > 1 ||
                                s.stateConstraintResolved.kind != bng::compile::StateConstraintKind::Any) {
                                useRuntimeArrhenius = true;
                            }
                            if (useRuntimeArrhenius) break;
                        }
                    }
                } else if (mols.size() == 2) {
                    // Any disconnected 2-molecule energy pattern (e.g. A().B() or C().D())
                    // depends on complex membership changed by arbitrary binding/unbinding
                    // rules and must be evaluated via exact runtime deltaG.
                    std::unordered_set<std::uint64_t> mol0ExactGroups;
                    for (const auto& s : mols[0].sites) {
                        for (const auto& b : patternBonds(s)) {
                            if (b.kind == bng::compile::BondConstraintKind::Exact &&
                                b.group.value != 0) {
                                mol0ExactGroups.insert(b.group.value);
                            }
                        }
                    }
                    bool hasInterMolBond = false;
                    for (const auto& s : mols[1].sites) {
                        for (const auto& b : patternBonds(s)) {
                            if (b.kind == bng::compile::BondConstraintKind::Exact &&
                                b.group.value != 0 &&
                                mol0ExactGroups.count(b.group.value) != 0) {
                                hasInterMolBond = true;
                                break;
                            }
                        }
                        if (hasInterMolBond) break;
                    }
                    if (!hasInterMolBond) {
                        useRuntimeArrhenius = true;
                        break;
                    }
                    for (const auto& m : mols) {
                        if (!m.moleculeTypeId) continue;
                        if (m.moleculeTypeId->value() == molTypeA || m.moleculeTypeId->value() == molTypeB) {
                            // If a 2-mol EP has any extra bond constraint outside the center bond,
                            // or asymmetric homodimer constraints, use exact runtime deltaG.
                            std::size_t bondCount = 0;
                            for (const auto& s : m.sites) {
                                for (const auto& b : patternBonds(s)) {
                                    if (b.kind == bng::compile::BondConstraintKind::Exact ||
                                        b.kind == bng::compile::BondConstraintKind::Bound ||
                                        b.kind == bng::compile::BondConstraintKind::Unbound) {
                                        ++bondCount;
                                    }
                                }
                            }
                            if (bondCount > 1) {
                                useRuntimeArrhenius = true;
                                break;
                            }
                            for (const auto& s : m.sites) {
                                if (s.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set) {
                                    useRuntimeArrhenius = true;
                                    break;
                                }
                            }
                            if (useRuntimeArrhenius) break;
                        }
                    }
                }
                if (useRuntimeArrhenius) break;
            }
        }
        if (useRuntimeArrhenius) {
            const double work = drivingWorkValue ? *drivingWorkValue : 0.0;
            lowered.runtime_arrhenius = RuntimeArrheniusInfo{
                true, *phi, *ea, barrierContribution, work, reverseDirection};
            lowered.rate = 0.0;
            lowered.rate_law.kind = RateLawKind::Elementary;
            lowered.rate_law.expression = "0";
            result.model.expanded_rules.push_back(std::move(lowered));
            return;
        }

        auto appendDynamicEnergyTerm = [&](int coefficient,
                                           const bng::compile::CompiledEnergyFactor& ep,
                                           std::vector<std::string>& terms) -> bool {
            if (coefficient == 0) return true;
            std::set<std::size_t> activeFunctions;
            const auto expandedEp = expandZeroArgumentRateFunctions(
                source.expandFunctions(ep.expression), source, activeFunctions);
            if (!expandedEp) return false;
            std::set<std::size_t> observableIds;
            const auto expression = observableRateExpression(*expandedEp, source, observableIds);
            if (!expression) return false;
            std::ostringstream term;
            term << '(' << coefficient << "*(" << *expression << "))";
            terms.push_back(term.str());
            return true;
        };

        struct BondCond {
            std::string key;
            std::size_t targetNode{0};
            std::uint32_t site{0};
            bool isState{false};
            std::int32_t state{0};
            std::vector<std::int32_t> otherStates;
        };
        std::map<std::string, BondCond> condMap;
        std::vector<std::pair<int, int>> alwaysTerms; // (energyPatternIndex, coeff)
        // Per-EP required condition keys + coeff (logical AND — ETH-08).
        std::vector<std::tuple<int, int, std::vector<std::string>>> conditionalTerms;

        // Helper: returns true if (molTypeId, siteIdx) can ever hold a bond in any
        // seed species or rule product pattern. If a site can never be bound in the
        // model, an Unbound constraint on it is tautologically true and needs no
        // branch split.
        auto siteCanEverBeBound = [&](std::size_t mtId, std::size_t sIdx) -> bool {
            auto checkPattern = [&](const bng::compile::Pattern& pat) -> bool {
                for (const auto& pm : pat.molecules()) {
                    if (!pm.moleculeTypeId || pm.moleculeTypeId->value() != mtId) continue;
                    for (const auto& ps : pm.sites) {
                        if (!ps.componentType || ps.componentType->index != sIdx) continue;
                        for (const auto& pb : patternBonds(ps)) {
                            if (pb.kind == bng::compile::BondConstraintKind::Exact ||
                                pb.kind == bng::compile::BondConstraintKind::Bound) {
                                return true;
                            }
                        }
                    }
                }
                return false;
            };
            for (const auto& sd : source.seeds()) {
                if (checkPattern(sd.pattern)) return true;
            }
            for (const auto& r : source.rules()) {
                for (const auto& pp : r.forward().productPatterns) {
                    if (checkPattern(pp)) return true;
                }
                if (r.reverse()) {
                    for (const auto& pp : r.reverse()->productPatterns) {
                        if (checkPattern(pp)) return true;
                    }
                }
            }
            return false;
        };

        for (std::size_t pi = 0; pi < source.energyFactors().size(); ++pi) {
            const auto& ep = source.energyFactors()[pi];
            const auto& mols = ep.pattern.molecules();
            if (mols.size() == 2) {
                struct EpEnd { std::size_t molIdx; std::size_t molType; std::size_t siteIdx; };
                std::map<std::size_t, std::vector<EpEnd>> bondGroups;
                for (std::size_t mi = 0; mi < 2; ++mi) {
                    if (!mols[mi].moleculeTypeId) continue;
                    for (const auto& s : mols[mi].sites) {
                        if (!s.componentType) continue;
                        for (const auto& b : patternBonds(s)) {
                            if (b.kind == bng::compile::BondConstraintKind::Exact) {
                                bondGroups[b.group.value].push_back(
                                    {mi, mols[mi].moleculeTypeId->value(), s.componentType->index});
                            }
                        }
                    }
                }
                int matchOrient = -1;
                for (const auto& [grp, ends] : bondGroups) {
                    if (ends.size() != 2 || ends[0].molIdx == ends[1].molIdx) continue;
                    const auto& e0 = ends[0].molIdx == 0 ? ends[0] : ends[1];
                    const auto& e1 = ends[0].molIdx == 0 ? ends[1] : ends[0];
                    if (e0.molType == molTypeA && e0.siteIdx == siteA &&
                        e1.molType == molTypeB && e1.siteIdx == siteB) {
                        matchOrient = 0;
                        break;
                    }
                    if (e0.molType == molTypeB && e0.siteIdx == siteB &&
                        e1.molType == molTypeA && e1.siteIdx == siteA) {
                        matchOrient = 1;
                        break;
                    }
                }
                if (matchOrient < 0) continue;

                std::vector<BondCond> epConditions;
                const std::array<std::size_t, 2> epToNode =
                    matchOrient == 0
                        ? std::array<std::size_t, 2>{static_cast<std::size_t>(*nodeA), static_cast<std::size_t>(*nodeB)}
                        : std::array<std::size_t, 2>{static_cast<std::size_t>(*nodeB), static_cast<std::size_t>(*nodeA)};
                for (std::size_t mi = 0; mi < 2; ++mi) {
                    for (const auto& s : mols[mi].sites) {
                        if (!s.componentType) continue;
                        if (s.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact &&
                            s.stateConstraintResolved.exact.has_value()) {
                            const auto* cDecl = source.component(*s.componentType);
                            if (!cDecl || cDecl->stateNames.size() < 2) {
                                issue(result, BngLoweringSeverity::Error, entity,
                                      "state-conditioned bond energy pattern requires a multi-state site");
                                return;
                            }
                            BondCond c;
                            c.targetNode = epToNode[mi];
                            c.site = static_cast<std::uint32_t>(s.componentType->index);
                            c.isState = true;
                            c.state = static_cast<std::int32_t>(s.stateConstraintResolved.exact->index);
                            for (std::size_t si = 0; si < cDecl->stateNames.size(); ++si) {
                                if (static_cast<std::int32_t>(si) != c.state)
                                    c.otherStates.push_back(static_cast<std::int32_t>(si));
                            }
                            c.key = "n" + std::to_string(c.targetNode) + ":s:" + std::to_string(c.site) + "~" + std::to_string(c.state);
                            epConditions.push_back(std::move(c));
                        }
                    }
                }
                if (epConditions.empty()) {
                    alwaysTerms.emplace_back(static_cast<int>(pi), bondSign);
                } else {
                    if (molTypeA == molTypeB && siteA == siteB) {
                        // Homodimer conditional energy pattern -> route to exact runtime deltaG!
                        const double work = drivingWorkValue ? *drivingWorkValue : 0.0;
                        lowered.runtime_arrhenius = RuntimeArrheniusInfo{
                            true, *phi, *ea, barrierContribution, work, reverseDirection};
                        lowered.rate = 0.0;
                        lowered.rate_law.kind = RateLawKind::Elementary;
                        lowered.rate_law.expression = "0";
                        result.model.expanded_rules.push_back(std::move(lowered));
                        return;
                    }
                    std::vector<std::string> reqKeys;
                    for (auto& ec : epConditions) {
                        reqKeys.push_back(ec.key);
                        auto& slot = condMap[ec.key];
                        if (slot.key.empty()) slot = std::move(ec);
                    }
                    conditionalTerms.emplace_back(static_cast<int>(pi), bondSign, std::move(reqKeys));
                }
            } else if (mols.size() == 1 && mols[0].moleculeTypeId) {
                const auto mType = mols[0].moleculeTypeId->value();
                for (const auto& s : mols[0].sites) {
                    if (!s.componentType) continue;
                    const auto bonds = patternBonds(s);
                    const bool isUnboundConstraint =
                        bonds.size() == 1 &&
                        normalizedBondKind(bonds.front().kind) == bng::compile::BondConstraintKind::Unbound;
                    if (!isUnboundConstraint) continue;
                    int coeff = 0;
                    if (mType == molTypeA && s.componentType->index == siteA) coeff -= bondSign;
                    if (mType == molTypeB && s.componentType->index == siteB) coeff -= bondSign;
                    if (coeff != 0) alwaysTerms.emplace_back(static_cast<int>(pi), coeff);
                }
            }
        }

        double baseEnergy = 0.0;
        std::vector<std::string> baseDynamicTerms;
        for (const auto& [pi, coeff] : alwaysTerms) {
            const auto& ep = source.energyFactors()[static_cast<std::size_t>(pi)];
            if (isDynamicEnergyFactor(ep, source)) {
                if (!appendDynamicEnergyTerm(coeff, ep, baseDynamicTerms)) {
                    issue(result, BngLoweringSeverity::Error, entity,
                          "dynamic energy expression could not be resolved to NFIR arithmetic");
                    return;
                }
            } else {
                baseEnergy += static_cast<double>(coeff) * energyFactorValue(ep, source);
            }
        }

        std::vector<BondCond> conditions;
        conditions.reserve(condMap.size());
        std::map<std::string, std::size_t> condBit;
        for (auto& kv : condMap) {
            condBit[kv.first] = conditions.size();
            conditions.push_back(std::move(kv.second));
        }
        if (conditions.size() >= 20) {
            issue(result, BngLoweringSeverity::Error, entity,
                  "energy-modulated binding/unbinding expansion too large for NFnext");
            return;
        }

        std::vector<std::tuple<int, int, std::uint32_t>> condMasks;
        condMasks.reserve(conditionalTerms.size());
        for (const auto& [pi, coeff, keys] : conditionalTerms) {
            std::uint32_t mask = 0;
            for (const auto& k : keys) mask |= (std::uint32_t{1} << condBit.at(k));
            condMasks.emplace_back(pi, coeff, mask);
        }

        const int combos = 1 << static_cast<int>(conditions.size());
        for (int combo = 0; combo < combos; ++combo) {
            ExpandedRuleIR variant = lowered;
            variant.id = static_cast<RuleId>(id * 1024u + static_cast<RuleId>(combo));
            variant.name = entity + (reverseDirection ? "_rev_v" : "_v") + std::to_string(combo);
            variant.rate_law.kind = RateLawKind::Elementary;
            bool feasible = true;
            for (std::size_t ci = 0; ci < conditions.size() && feasible; ++ci) {
                const bool met = (combo >> ci) & 1;
                const auto& c = conditions[ci];
                if (c.targetNode >= variant.pattern.nodes.size()) continue;
                if (c.isState) {
                    const std::vector<std::int32_t> states =
                        met ? std::vector<std::int32_t>{c.state} : c.otherStates;
                    if (!tryAddBranchStateConstraint(variant.pattern.nodes[c.targetNode], c.site, states)) {
                        feasible = false;
                    }
                } else {
                    if (!tryAddBranchBondConstraint(variant.pattern, c.targetNode, c.site, met)) {
                        feasible = false;
                    }
                }
            }
            if (!feasible) continue;
            variant.predicates.clear();
            addPredicates(variant.pattern, variant.predicates);

            double deltaG = baseEnergy;
            std::vector<std::string> dynamicTerms = baseDynamicTerms;
            const auto comboMask = static_cast<std::uint32_t>(combo);
            for (const auto& [pi, coeff, reqMask] : condMasks) {
                if ((comboMask & reqMask) != reqMask) continue;
                const auto& ep = source.energyFactors()[static_cast<std::size_t>(pi)];
                if (isDynamicEnergyFactor(ep, source)) {
                    if (!appendDynamicEnergyTerm(coeff, ep, dynamicTerms)) {
                        issue(result, BngLoweringSeverity::Error, entity,
                              "dynamic energy expression could not be resolved to NFIR arithmetic");
                        return;
                    }
                } else {
                    deltaG += static_cast<double>(coeff) * energyFactorValue(ep, source);
                }
            }

            const double work = drivingWorkValue ? *drivingWorkValue : 0.0;
            const double phiEff = reverseDirection ? (1.0 - *phi) : *phi;
            const double constantPart = *ea + barrierContribution + phiEff * deltaG +
                                         (reverseDirection ? phiEff * work : -phiEff * work);
            if (!std::isfinite(constantPart)) {
                issue(result, BngLoweringSeverity::Error, entity, "expanded energy-modulated rate is invalid");
                return;
            }
            if (dynamicTerms.empty()) {
                const double rate = std::exp(-constantPart);
                if (!std::isfinite(rate) || rate < 0.0) {
                    issue(result, BngLoweringSeverity::Error, entity, "expanded energy-modulated rate is invalid");
                    return;
                }
                variant.rate = rate;
                std::ostringstream rateText;
                rateText.precision(17);
                rateText << rate;
                variant.rate_law.expression = rateText.str();
            } else {
                std::ostringstream dynamicDelta;
                for (std::size_t i = 0; i < dynamicTerms.size(); ++i) {
                    if (i != 0) dynamicDelta << '+';
                    dynamicDelta << dynamicTerms[i];
                }
                std::ostringstream rateText;
                rateText.precision(17);
                rateText << "exp(-(" << constantPart << " + (" << phiEff
                         << ")*(" << dynamicDelta.str() << ")))";
                variant.rate = 0.0;
                variant.rate_law.kind = RateLawKind::Function;
                variant.rate_law.expression = rateText.str();
            }
            result.model.expanded_rules.push_back(std::move(variant));
        }
        return;
    }

    result.model.expanded_rules.push_back(std::move(lowered));
}

TransformationIR buildRuleTransformation(const ExpandedRuleIR& rule) {
    TransformationIR transformation;
    const std::size_t reactant_node_count = rule.pattern.nodes.size();

    std::map<PatternNodeId, CreatedMoleculeId> node_to_created;
    std::map<PatternNodeId, TypeId> created_types;
    std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> created_states;
    std::map<PatternNodeId, CompartmentId> created_compartments;

    CreatedMoleculeId next_created = 0;
    for (const auto& action : rule.actions) {
        if (action.kind == ActionKind::Create) {
            PatternNodeId node = action.target_node;
            if (node_to_created.find(node) == node_to_created.end()) {
                CreatedMoleculeId cid = next_created++;
                node_to_created[node] = cid;
                created_types[node] = action.molecule_type;
            }
        } else if (action.kind == ActionKind::SetSiteState && action.target_node >= reactant_node_count) {
            created_states[action.target_node].push_back({action.site, action.value});
        } else if (action.kind == ActionKind::SetCompartment && action.target_node >= reactant_node_count) {
            created_compartments[action.target_node] = static_cast<CompartmentId>(action.value);
        }
    }

    // 1. Create all newly synthesized molecules with their initial site states and compartments
    for (const auto& [node, cid] : node_to_created) {
        CompartmentId comp = 0;
        const auto it = created_compartments.find(node);
        if (it != created_compartments.end()) comp = it->second;
        transformation.createMoleculeWithId(cid, created_types[node], created_states[node], comp);
    }

    // 2. Perform state updates and unbinding BEFORE binding (RULEHUB-05).
    std::vector<ActionIR> binds;
    std::vector<ActionIR> destructions;
    for (const auto& action : rule.actions) {
        switch (action.kind) {
        case ActionKind::Create:
            break;
        case ActionKind::SetSiteState:
            if (action.target_node < reactant_node_count) {
                transformation.setState(action.target_node, action.site, action.value);
            }
            break;
        case ActionKind::SetCompartment:
            break;
        case ActionKind::Unbind:
            transformation.deleteBond(action.target_node, action.site,
                                      action.partner_node, action.partner_site);
            break;
        case ActionKind::Bind:
            binds.push_back(action);
            break;
        case ActionKind::Destroy:
        case ActionKind::DestroyComplex:
            destructions.push_back(action);
            break;
        case ActionKind::MovePosition:
            throw std::runtime_error("NFnext MovePosition action not supported in standard BNG");
        }
    }

    // 2b. Perform bindings after all unbindings have freed their sites.
    for (const auto& action : binds) {
        const bool first_created = (action.target_node >= reactant_node_count);
        const bool second_created = (action.partner_node >= reactant_node_count);
        if (!first_created && !second_created) {
            transformation.addBond(action.target_node, action.site,
                                   action.partner_node, action.partner_site);
        } else if (!first_created && second_created) {
            transformation.addBondExistingToCreated(
                action.target_node, action.site,
                node_to_created.at(action.partner_node), action.partner_site);
        } else if (first_created && !second_created) {
            transformation.addBondExistingToCreated(
                action.partner_node, action.partner_site,
                node_to_created.at(action.target_node), action.site);
        } else {
            transformation.addBondCreated(
                node_to_created.at(action.target_node), action.site,
                node_to_created.at(action.partner_node), action.partner_site);
        }
    }

    // 3. Perform destructions
    for (const auto& action : destructions) {
        if (action.kind == ActionKind::Destroy) {
            transformation.destroyMolecule(action.target_node);
        } else if (action.kind == ActionKind::DestroyComplex) {
            transformation.destroyComplexContaining(action.target_node);
        }
    }

    return transformation;
}

} // namespace

bool BngLoweringResult::ok() const noexcept {
    for (const auto& current : issues)
        if (current.severity == BngLoweringSeverity::Error) return false;
    return true;
}

BngLoweringResult lowerFromBioNetGen(const bng::compile::CompiledModel& source) {
    BngLoweringResult result;
    result.model.model_name = source.metadata().name;

    if (!source.valid()) {
        issue(result, BngLoweringSeverity::Error, source.metadata().name,
              "BioNetGen compiled model contains semantic errors");
        return result;
    }
    if (source.metadata().hasNativeEvents) {
        issue(result, BngLoweringSeverity::Error, source.metadata().name,
              "native events are not executable by NFnext");
        return result;
    }
    if (const auto declaredTime = source.metadata().unitDefaults.find("timeUnits");
        declaredTime != source.metadata().unitDefaults.end()) {
        const auto resolved = source.metadata().resolvedUnitReferences.find(declaredTime->second);
        bng::units::UnitSystem unitSystem;
        const auto second = unitSystem.parse("second");
        if (resolved == source.metadata().resolvedUnitReferences.end() || !second) {
            issue(result, BngLoweringSeverity::Error, source.metadata().name,
                  "declared timeUnits cannot be resolved for NFnext's second clock");
            return result;
        }
        const auto conv = bng::units::conversionFactor(resolved->second.unit, *second.unit);
        if (!conv || !conv.factor.has_value() || !std::isfinite(*conv.factor) || *conv.factor <= 0.0) {
            issue(result, BngLoweringSeverity::Error, source.metadata().name,
                  "declared timeUnits cannot be converted to seconds");
            return result;
        }
    }
    if (!validateNFnextIdPacking(source, result)) return result;
    // Reject multi-bond single sites (e.g. A(b!1!2)) upfront across seeds and observables
    // so NFnext fails closed cleanly rather than crashing mid-simulation.
    for (const auto& seed : source.seeds()) {
        if (patternHasMultiBondSite(seed.pattern)) {
            issue(result, BngLoweringSeverity::Error, "seed_species",
                  "multi-bond single site in seed species is not supported in NFnext lowering");
            return result;
        }
    }
    for (const auto& obs : source.observables()) {
        for (const auto& term : obs.terms) {
            if (patternHasMultiBondSite(term.pattern)) {
                issue(result, BngLoweringSeverity::Error, obs.name,
                      "multi-bond single site in observable is not supported in NFnext lowering");
                return result;
            }
        }
    }
    // Lower compartment declarations into NFIR. Compartments are carried as
    // metadata; volume-dependent rate scaling is the responsibility of the
    // execution backend. When compartments are present the lowering produces a
    // warning that execution does not yet interpret compartment-specific volume
    // semantics, but all structural lowering proceeds normally.
    if (!source.compartments().empty()) {
        result.model.compartments.reserve(source.compartments().size());
        for (const auto& compartment : source.compartments()) {
            CompartmentIR irCompartment;
            irCompartment.id = static_cast<CompartmentId>(compartment.id.value());
            irCompartment.name = compartment.name;
            irCompartment.dimensions = compartment.dimension;
            irCompartment.volume = compartment.volume;
            if (compartment.parent)
                irCompartment.parent = static_cast<CompartmentId>(compartment.parent->value());
            result.model.compartments.push_back(std::move(irCompartment));
        }
    }
    // Lower energy patterns into NFIR. Energy patterns provide ground-state
    // free energy contributions that modify reaction rates through Boltzmann
    // factors. The pattern is lowered to the same PatternIR used for rules.
    if (!source.energyFactors().empty()) {
        result.model.energy_patterns.reserve(source.energyFactors().size());
        for (const auto& factor : source.energyFactors()) {
            EnergyPatternIR irEnergy;
            irEnergy.label = factor.label;
            irEnergy.expression = factor.energyExpression;
            if (factor.evaluatedValue) {
                irEnergy.energy = *factor.evaluatedValue;
            } else if (const auto value = constantExpression(factor.expression, source)) {
                irEnergy.energy = *value;
            } else {
                // A dynamic energy expression is representable as source text
                // in `expression`; only the static `energy` field is unset.
                // For an energy-modulated Arrhenius rate the expansion composes
                // the expression into a runtime Function rate law; energy
                // patterns with no modulating rule remain representation-only.
                irEnergy.energy = 0.0;
                issue(result, BngLoweringSeverity::Warning, factor.label,
                      "dynamic energy pattern has no static value; represented "
                      "by expression and evaluated at runtime when it modulates a rule");
            }
            BngLoweringResult patternValidation;
            const auto pattern = flattenReactants(
                {factor.pattern}, patternValidation, factor.label, true, &source);
            if (pattern && patternValidation.ok()) {
                irEnergy.pattern = pattern->pattern;
            } else {
                issue(result, BngLoweringSeverity::Error, factor.label,
                      "energy pattern could not be lowered to NFIR");
            }
            result.model.energy_patterns.push_back(std::move(irEnergy));
        }
    }
    // Lower population maps into NFIR. A map is always retained as metadata for
    // representation consumers. For the supported simple shape we additionally
    // synthesize an executable ExpandedRuleIR so NFnext can run the map
    // directly; anything outside that shape remains fail-closed at execution.
    struct ExecutablePopulationMap {
        std::size_t index{0};
        std::string name;
        PatternIR pattern;
        TypeId product_type{0};
        std::optional<CompartmentId> product_compartment;
        bool total_rate{false};
        bool rate_is_static{false};
        double static_rate{0.0};
        std::string rate_expression;
    };
    std::vector<ExecutablePopulationMap> executableMaps;
    if (!source.populationMaps().empty()) {
        result.model.population_maps.reserve(source.populationMaps().size());
        for (const auto& popMap : source.populationMaps()) {
            PopulationMapIR irPopMap;
            irPopMap.population_name = popMap.populationName;
            irPopMap.rate_expression = popMap.sourceRate + (popMap.totalRate ? " TotalRate" : "");
            BngLoweringResult patternValidation;
            const auto pattern = flattenReactants(
                {popMap.pattern}, patternValidation, popMap.populationName, false, &source);
            if (pattern && patternValidation.ok()) {
                irPopMap.pattern = pattern->pattern;
            } else {
                issue(result, BngLoweringSeverity::Error, popMap.populationName,
                      "population map pattern could not be lowered to NFIR");
            }
            std::set<std::size_t> activeRateFunctions;
            const auto expandedRate = expandZeroArgumentRateFunctions(
                source.expandFunctions(popMap.rate), source, activeRateFunctions);
            const auto rateValue = expandedRate
                ? constantExpression(*expandedRate, source) : std::nullopt;
            if (rateValue) {
                irPopMap.rate = *rateValue;
            } else {
                irPopMap.rate = 0.0;
                issue(result, BngLoweringSeverity::Warning, popMap.populationName,
                      "dynamic population map rate has no static value; lowered to a "
                      "runtime observable-dependent rate law when its dependency is supported");
            }

            // Decide whether this map has an exactly representable shape that
            // NFnext can execute. All other shapes stay fail-closed.
            std::string unsupported;
            if (!pattern || !patternValidation.ok()) {
                unsupported = "population map pattern could not be lowered";
            } else if (!expandedRate) {
                unsupported = "population map rate contains an unresolved function";
            } else {
                for (const auto& node : pattern->pattern.nodes) {
                    const auto* molType = source.moleculeType(
                        bng::compile::MoleculeTypeId::fromDenseIndex(
                            static_cast<std::size_t>(node.molecule_type)));
                    if (!molType) {
                        unsupported = "population map reactant references an unknown molecule type";
                        break;
                    }
                    if (molType->population) {
                        // A map reactant must be a particle pattern; bonds to
                        // population nodes are therefore outside this shape.
                        unsupported = "population map reactants must be particle molecules";
                        break;
                    }
                }
            }
            // The product must be a declared population type with no components.
            TypeId productType{0};
            if (unsupported.empty()) {
                bool found = false;
                for (const auto& molType : source.moleculeTypes()) {
                    if (!molType.population || molType.name != popMap.populationName) continue;
                    if (!molType.components.empty()) {
                        unsupported = "population map product must have no components";
                    } else {
                        productType = static_cast<TypeId>(molType.id.value());
                        found = true;
                    }
                    break;
                }
                if (unsupported.empty() && !found)
                    unsupported = "population map product is not a declared population type";
            }
            // The rate is either a finite non-negative constant or an
            // observable-only arithmetic expression evaluated at runtime.
            ExecutablePopulationMap executable;
            if (unsupported.empty()) {
                executable.index = popMap.index;
                executable.name = popMap.populationName;
                executable.pattern = pattern->pattern;
                executable.product_type = productType;
                executable.total_rate = popMap.totalRate;
                if (const auto compartment = popMap.pattern.compartmentId()) {
                    executable.product_compartment =
                        static_cast<CompartmentId>(compartment->value());
                } else {
                    std::optional<CompartmentId> molComp;
                    for (const auto& mol : popMap.pattern.molecules()) {
                        if (!mol.compartmentId.has_value()) continue;
                        const auto cid = static_cast<CompartmentId>(mol.compartmentId->value());
                        if (molComp && *molComp != cid) {
                            unsupported = "population map reactant spans multiple compartments";
                            break;
                        }
                        molComp = cid;
                    }
                    if (unsupported.empty() && molComp) {
                        executable.product_compartment = molComp;
                    }
                }
                if (rateValue) {
                    if (!std::isfinite(*rateValue) || *rateValue < 0.0) {
                        unsupported = "population map rate is not finite and non-negative";
                    } else {
                        executable.rate_is_static = true;
                        executable.static_rate = *rateValue;
                        std::ostringstream rateText;
                        rateText.precision(17);
                        rateText << *rateValue;
                        executable.rate_expression = rateText.str();
                    }
                } else {
                    std::set<std::size_t> observableIds;
                    const auto expression = observableRateExpression(
                        *expandedRate, source, observableIds);
                    if (!expression) {
                        unsupported = "population map rate cannot be evaluated from observables and static parameters";
                    } else {
                        executable.rate_is_static = false;
                        executable.rate_expression = *expression;
                    }
                }
            }
            if (!unsupported.empty()) {
                issue(result, BngLoweringSeverity::Warning, popMap.populationName,
                      "population map is not executable in NFnext (" + unsupported + ")");
            } else {
                executableMaps.push_back(std::move(executable));
            }
            result.model.population_maps.push_back(std::move(irPopMap));
        }
    }
    if (!result.ok()) return result;

    if (!source.barrierFactors().empty() && !bng::compile::energy::generalEnergyEnabled()) {
        issue(result, BngLoweringSeverity::Error, "barrier_patterns",
              std::string("model uses barrier patterns but ") +
                  bng::compile::energy::generalEnergyGateName() + " is not set");
        return result;
    }

    result.model.molecule_types.reserve(source.moleculeTypes().size());
    for (const auto& molecule : source.moleculeTypes()) {
        MoleculeTypeIR type;
        type.id = static_cast<TypeId>(molecule.id.value());
        type.name = molecule.name;
        type.is_population = molecule.population;
        type.sites.reserve(molecule.components.size());
        for (const auto& component : molecule.components)
            type.sites.push_back(SiteSpec{component.name, component.stateNames});
        result.model.molecule_types.push_back(std::move(type));
    }

    RuleId nextRule = 0;
    for (const auto& rule : source.rules()) {
        addDirection(rule, rule.forward(), nextRule++, "", false, source, result);
        if (rule.reverse()) addDirection(rule, *rule.reverse(), nextRule++, "__reverse", true, source, result);
    }

    // Synthesize one executable rule per accepted population map. It behaves
    // like an elementary rule whose reactant is the map pattern and whose only
    // product is the lumped population type: the SSA loop's population-aware
    // action path consumes the matched particles and increments the population
    // count. The map index annotation lets execution fail closed on any map
    // that was not accepted.
    for (const auto& accepted : executableMaps) {
        ExpandedRuleIR mapRule;
        mapRule.id = nextRule++;
        mapRule.name = "population_map_" + std::to_string(accepted.index) + ":" + accepted.name;
        mapRule.pattern = accepted.pattern;
        mapRule.total_rate = accepted.total_rate;
        addPredicates(mapRule.pattern, mapRule.predicates);
        mapRule.rate = accepted.rate_is_static ? accepted.static_rate : 0.0;
        mapRule.rate_law.kind = accepted.rate_is_static
            ? RateLawKind::Elementary : RateLawKind::Function;
        mapRule.rate_law.expression = accepted.rate_expression;

        // Destroy each matched particle reactant and create one lumped product.
        // Created nodes live in a second namespace starting after the matched
        // reactant nodes, matching ExpandedRuleIR action conventions.
        for (std::size_t node = 0; node < mapRule.pattern.nodes.size(); ++node) {
            ActionIR destroy;
            destroy.kind = ActionKind::Destroy;
            destroy.target_node = static_cast<PatternNodeId>(node);
            destroy.molecule_type = mapRule.pattern.nodes[node].molecule_type;
            mapRule.actions.push_back(destroy);
        }
        ActionIR create;
        create.kind = ActionKind::Create;
        create.molecule_type = accepted.product_type;
        create.target_node = static_cast<PatternNodeId>(mapRule.pattern.nodes.size());
        mapRule.actions.push_back(create);
        if (accepted.product_compartment) {
            ActionIR setCompartment;
            setCompartment.kind = ActionKind::SetCompartment;
            setCompartment.target_node = create.target_node;
            setCompartment.molecule_type = create.molecule_type;
            setCompartment.value = static_cast<std::int32_t>(*accepted.product_compartment);
            mapRule.actions.push_back(setCompartment);
        }

        mapRule.reactant_pattern_offsets = {0};
        mapRule.symmetry_divisor = computeWithinPatternSymmetry(
            mapRule.pattern, mapRule.actions, mapRule.reactant_pattern_offsets, {}, {}, source);
        mapRule.annotations["bng.population_map_index"] = std::to_string(accepted.index);
        result.model.expanded_rules.push_back(std::move(mapRule));
    }

    if (!result.ok()) {
        // Never expose a partially lowered executable rule set as valid NFIR.
        result.model.expanded_rules.clear();
        result.model.rule_families.clear();
        result.model.dependencies.feature_to_families.clear();
        return result;
    }

    ModelCompiler compiler;
    compiler.compile(result.model);
    return result;
}

using PopulationLocation = std::pair<TypeId, std::optional<CompartmentId>>;
using PopulationCounts = std::map<PopulationLocation, std::uint64_t>;

struct SequesteredParticle {
    TypeId type{0};
    CompartmentId compartment{0};
    std::vector<std::int32_t> site_states;
};

struct SequesteredBond {
    std::size_t p1{0};
    std::uint16_t s1{0};
    std::size_t p2{0};
    std::uint16_t s2{0};
};

struct PendingNfnextCompletion {
    std::size_t rule_index{0};
    bool non_consuming_synthesis{false};
    std::vector<SequesteredParticle> particles;
    std::vector<SequesteredBond> bonds;
    std::vector<std::size_t> match_node_to_particle;
    std::vector<std::vector<std::uint16_t>> match_site_maps;
    std::vector<std::pair<CreatedMoleculeId, CompartmentId>> inherited_compartments;
};

struct BngExecutionState {
    std::shared_ptr<const ModelIR> model;
    GenericGraphState graph;
    PopulationCounts populations;
    std::unordered_set<TypeId> compartmentalized_populations;
    double time;
    std::uint64_t seed;
    std::uint64_t stream;
    bng::compile::ObservableHistoryBuffer delay_history;
    bng::compile::PendingCompletionQueue<PendingNfnextCompletion> pending_completions;
    std::vector<double> delay_lags;
    std::vector<double> rule_delays;
    std::uint64_t rng_draw_counter{0};
};

BngExecutionResult executeFromBioNetGen(const bng::compile::CompiledModel& source,
                                      const BngExecutionRequest& request) {
    const auto refuse = [](const std::string& reason) {
        throw std::runtime_error("NFnext execution unsupported: " + reason);
    };
    if (request.sample_times.empty()) refuse("sample_times must not be empty");
    if (!std::isfinite(request.start_time) || request.start_time < 0.0)
        refuse("start_time must be finite and nonnegative");
    const auto& continuation = request.continuation;
    if (continuation && continuation->time != request.start_time)
        refuse("continuation start time must equal the previous end time");
    double previous = -1.0;
    for (double time : request.sample_times) {
        if (!std::isfinite(time) || time < 0.0 || time <= previous)
            refuse("sample_times must be finite, nonnegative and strictly increasing");
        if (time < request.start_time) refuse("sample_times must be at or after start_time");
        previous = time;
    }
    for (const auto& comp : source.compartments()) {
        if (!std::isfinite(comp.volume) || comp.volume <= 0.0) {
            refuse("compartments require positive finite volume");
        }
        if (comp.dimension < 1 || comp.dimension > 3) {
            refuse("compartment dimensions must be 1, 2, or 3");
        }
    }
    // Population-map support is decided after lowering, once the synthesized
    // executable map rules (if any) are known; see the check below.
    for (const auto& rule : source.rules()) {
        const auto checkRate = [&](const bng::compile::CompiledRuleDirection& direction) {
            if (!direction.rateLaw) refuse("missing rate law");
            using Kind = bng::compile::RateLawKind;
            switch (direction.rateLaw->kind) {
            case Kind::Expression:
            case Kind::ArrheniusEnergy:
                break;
            default:
                refuse("unsupported NFnext rate law kind");
            }
        };
        checkRate(rule.forward());
        if (rule.reverse()) checkRate(*rule.reverse());
    }
    // Constant delay(expr, tau) and constant delay=tau are validated and lowered
    // in lowerFromBioNetGen() below; state-dependent, negative, or unsupported
    // delay forms fail closed there.
    auto lowered = lowerFromBioNetGen(source);
    if (!lowered.ok()) {
        for (const auto& issue : lowered.issues)
            if (issue.severity == BngLoweringSeverity::Error) refuse(issue.message);
    }
    // The graph stores a pointer to the model describing its layout.
    // Keep that model alive for the returned state.
    auto modelOwner = request.retain_state
        ? std::make_shared<ModelIR>(std::move(lowered.model))
        : nullptr;
    const auto& model = modelOwner ? *modelOwner : lowered.model;
    // Physical rate units are converted during lowering for supported
    // constant elementary forms; execution refuses only if conversion failed.

    // A population map executes only when lowering synthesized an explicit
    // rule for it. Any map outside the supported simple shape (bonds to
    // population nodes, unresolved or time-dependent rates, undeclared
    // product types, ...) remains a
    // fail-closed refusal rather than an approximation.
    if (!source.populationMaps().empty()) {
        std::unordered_set<std::string> executableMapIndices;
        for (const auto& rule : model.expanded_rules) {
            const auto found = rule.annotations.find("bng.population_map_index");
            if (found != rule.annotations.end()) executableMapIndices.insert(found->second);
        }
        for (const auto& popMap : source.populationMaps()) {
            if (!executableMapIndices.count(std::to_string(popMap.index))) {
                refuse("un-lowered population maps: map '" + popMap.populationName +
                       "' has an unsupported shape or rate for NFnext execution");
            }
        }
    }
    if (!source.barrierFactors().empty() && !bng::compile::energy::generalEnergyEnabled()) {
        refuse(std::string("model uses barrier patterns but ") +
               bng::compile::energy::generalEnergyGateName() + " is not set");
    }
    bool has_energy_modulated_rate = false;
    for (const auto& rule : source.rules()) {
        auto check = [&](const bng::compile::CompiledRuleDirection& d) {
            const bool isArr = d.rateLaw &&
                (d.rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy ||
                 resolvedExpressionUsesArrhenius(d.rateLaw->resolvedExpression()));
            if (isArr && rule.hasDrivingWork() && !bng::compile::energy::generalEnergyEnabled()) {
                refuse(std::string("model uses driven_by() reservoir work on Arrhenius rule but ") +
                       bng::compile::energy::generalEnergyGateName() + " is not set");
            }
            if (d.rateLaw && d.rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy) {
                if (!source.energyFactors().empty() || !source.barrierFactors().empty() ||
                    rule.hasDrivingWork())
                    has_energy_modulated_rate = true;
            }
        };
        check(rule.forward());
        if (rule.reverse()) check(*rule.reverse());
    }
    if (has_energy_modulated_rate) {
        bool all_expanded = !model.expanded_rules.empty();
        for (const auto& er : model.expanded_rules) {
            // Dynamic energy factors lower to Function rate laws that the
            // observable-dependent rate executor evaluates at runtime.
            if (er.rate_law.kind != RateLawKind::Elementary &&
                er.rate_law.kind != RateLawKind::Function) { all_expanded = false; break; }
        }
        for (const auto& rule : source.rules()) {
            auto check = [&](const bng::compile::CompiledRuleDirection& d) {
                if (!d.rateLaw) { all_expanded = false; return; }
                if (d.rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy) {
                    const bool validStateChange =
                        d.mutations.size() == 1 && d.reactantPatterns.size() == 1 &&
                        d.mutations.front().kind == BngMutationKind::ChangeState;
                    const bool validBinding =
                        d.mutations.size() == 1 && d.reactantPatterns.size() == 2 &&
                        d.reactantPatterns[0].molecules().size() == 1 &&
                        d.reactantPatterns[1].molecules().size() == 1 &&
                        d.mutations.front().kind == BngMutationKind::AddBond;
                    const bool validUnbinding =
                        d.mutations.size() == 1 && d.reactantPatterns.size() == 1 &&
                        d.reactantPatterns[0].molecules().size() == 2 &&
                        d.mutations.front().kind == BngMutationKind::DeleteBond;
                    const bool validPureDrivenNoEnergy =
                        source.energyFactors().empty() && source.barrierFactors().empty() &&
                        rule.hasDrivingWork();
                    if ((!validStateChange && !validBinding && !validUnbinding && !validPureDrivenNoEnergy) ||
                        d.rateLaw->resolvedExpression().arguments.size() != 2)
                        all_expanded = false;
                }
            };
            check(rule.forward());
            if (rule.reverse()) check(*rule.reverse());
        }
        if (!all_expanded)
            refuse("energy-modulated Arrhenius rule form is not yet supported in NFnext lowering");
    }
    if (!source.barrierFactors().empty() && !has_energy_modulated_rate)
        refuse("barrier rate modulation not yet implemented in NFnext execution");
    if (request.max_particles > std::numeric_limits<std::uint32_t>::max())
        refuse("particle budget exceeds native index capacity");
    GenericGraphState state = continuation
        ? GenericGraphState(model, continuation->graph)
        : GenericGraphState(model);
    PopulationCounts population_counts = continuation
        ? continuation->populations : PopulationCounts{};
    auto compartmentalized_populations = continuation
        ? continuation->compartmentalized_populations : std::unordered_set<TypeId>{};
    if (state.liveCount() > request.max_particles)
        refuse("particle budget exceeded by the previous stage");
    const auto location = [](const PatternIR::Node& node) -> PopulationLocation {
        return {node.molecule_type, node.compartment};
    };
    const auto incrementPopulation = [&](const PopulationLocation& key, std::uint64_t amount) {
        auto& count = population_counts[key];
        if (amount > std::numeric_limits<std::uint64_t>::max() - count)
            refuse("population count exceeds native capacity");
        count += amount;
    };
    const auto populationCount = [&](const PopulationLocation& key) -> std::uint64_t {
        const auto found = population_counts.find(key);
        return found == population_counts.end() ? 0 : found->second;
    };
    const auto observedPopulation = [&](const PatternIR::Node& node) -> std::uint64_t {
        if (node.compartment) return populationCount(location(node));
        std::uint64_t total = 0;
        for (auto it = population_counts.lower_bound({node.molecule_type, std::nullopt});
             it != population_counts.end() && it->first.first == node.molecule_type; ++it) {
            if (it->second > std::numeric_limits<std::uint64_t>::max() - total)
                refuse("population observable exceeds native count capacity");
            total += it->second;
        }
        return total;
    };
    // Dynamic threshold transitions. When a population map declares a simple
    // particle<->population pair, keep at most ``population_threshold``
    // particles in the graph; the remainder is held in the lumped population.
    // Moving a copy between representations changes no reaction rate and
    // conserves total copies exactly. Shapes with sites, bonds, compartments or
    // filters are refused rather than approximated: silently dropping a bound
    // particle would lose complex state.
    const auto reconcilePopulationThresholds = [&]() {
        const std::uint64_t threshold = request.population_threshold;
        if (threshold == 0) return;
        if (!model.compartments.empty() && !model.population_maps.empty()) {
            refuse("population threshold is not supported on compartmentalized models");
        }
        for (const auto& map : model.population_maps) {
            const auto& pattern = map.pattern;
            bool simple = pattern.nodes.size() == 1 && pattern.bonds.empty() &&
                          pattern.molecularity.empty() && pattern.aliases.empty() &&
                          pattern.connected_to.empty() && pattern.interchangeable.empty() &&
                          pattern.species_compartments.empty();
            if (simple) {
                const auto& node = pattern.nodes.front();
                if (node.compartment || !node.constraints.empty()) simple = false;
                if (node.molecule_type >= model.molecule_types.size()) simple = false;
                if (simple && !model.molecule_types.at(node.molecule_type).sites.empty())
                    simple = false;
            }
            TypeId population_type = 0;
            bool found = false;
            for (const auto& type : model.molecule_types) {
                if (type.is_population && type.name == map.population_name) {
                    population_type = type.id;
                    found = true;
                    if (!type.sites.empty()) simple = false;
                    break;
                }
            }
            if (!simple || !found)
                refuse("population threshold requires a site-free, unbound particle map");
            const TypeId particle_type = pattern.nodes.front().molecule_type;
            std::vector<ParticleId> particles;
            for (const ParticleId id : state.liveParticles())
                if (state.type(id) == particle_type) particles.push_back(id);
            const PopulationLocation key{population_type, std::nullopt};
            if (particles.size() > threshold) {
                const std::uint64_t excess =
                    static_cast<std::uint64_t>(particles.size() - threshold);
                for (std::uint64_t i = 0; i < excess; ++i) state.destroy(particles[i]);
                incrementPopulation(key, excess);
            } else if (particles.size() < threshold) {
                const std::uint64_t available = populationCount(key);
                const std::uint64_t missing =
                    static_cast<std::uint64_t>(threshold - particles.size());
                const std::uint64_t moved = std::min(available, missing);
                if (moved > 0) {
                    population_counts.at(key) -= moved;
                    for (std::uint64_t i = 0; i < moved; ++i) state.create(particle_type, 0);
                }
            }
        }
    };
    reconcilePopulationThresholds();
    bng::units::ConversionContext seedUnitContext;
    {
        std::string npquError;
        const auto resolvedNpqu = bng::compile::resolveNumberPerQuantityUnit(source, &npquError);
        if (!npquError.empty()) refuse(npquError);
        if (resolvedNpqu) seedUnitContext.numberPerQuantityUnit = *resolvedNpqu;
    }
    const double numberPerQuantityUnit = seedUnitContext.numberPerQuantityUnit.value_or(1.0);

    struct ConstantSeedSpec {
        bool is_population{false};
        PopulationLocation pop_location{};
        PatternIR pattern;
        CompartmentId default_compartment{0};
        std::size_t target_count{0};
    };
    std::vector<ConstantSeedSpec> constantSeeds;
    struct PendingParticleSeed {
        PatternIR pattern;
        CompartmentId default_compartment{0};
        std::size_t copy_count{0};
    };
    std::vector<PendingParticleSeed> pendingParticleSeeds;
    std::size_t totalPendingParticles = 0;
    std::vector<std::size_t> pendingTypeCounts(model.molecule_types.size(), 0);

    for (const auto& seed : source.seeds()) {
        if (continuation && !seed.constant) continue;
        auto amount = constantExpression(seed.amount, source);
        if (!amount || !std::isfinite(*amount) || *amount < 0.0)
            refuse("seeds require bounded static integer particle counts");
        if (seed.declaredUnit.has_value()) {
            const auto& unit = *seed.declaredUnit;
            bng::units::ConversionResult converted;
            if (unit.dimension.length == -3 && unit.dimension.time == 0) {
                std::optional<bng::compile::CompartmentId> compId = seed.compartmentId;
                if (!compId.has_value()) compId = seed.pattern.compartmentId();
                if (!compId.has_value()) {
                    for (const auto& mol : seed.pattern.molecules()) {
                        if (!mol.compartmentId.has_value()) continue;
                        if (compId.has_value() && *compId != *mol.compartmentId)
                            refuse("concentration seed species spans multiple compartments");
                        compId = mol.compartmentId;
                    }
                }
                const auto* comp = compId.has_value() ? source.compartment(*compId) : nullptr;
                if (!comp || comp->dimension != 3 || comp->volumeTimeDependent ||
                    !std::isfinite(comp->volume) || comp->volume <= 0.0 ||
                    !comp->declaredUnit.has_value() ||
                    comp->declaredUnit->dimension.length != 3 ||
                    comp->declaredUnit->dimension.substance != 0 ||
                    comp->declaredUnit->dimension.time != 0) {
                    refuse("concentration seed requires a positive static declared 3D compartment");
                }
                converted = bng::units::concentrationToItemAmount(
                    *amount, unit, comp->volume, *comp->declaredUnit, seedUnitContext);
            } else if (unit.dimension.length == 0 && unit.dimension.time == 0 &&
                       unit.dimension.substance == 1) {
                bng::units::Unit item;
                item.name = "item";
                item.dimension.substance = 1;
                item.baseExponents[bng::units::BaseUnit::Item] = 1;
                converted = bng::units::convertValue(*amount, unit, item, seedUnitContext);
            } else {
                refuse("unit-bearing seed species must have amount or concentration units");
            }
            if (!converted || !converted.factor.has_value() ||
                !std::isfinite(*converted.factor) || *converted.factor < 0.0) {
                refuse("unit-bearing seed conversion failed: " + converted.error);
            }
            amount = std::floor(*converted.factor + 0.5);
        } else {
            if (*amount >= std::ldexp(1.0, std::numeric_limits<long long>::digits)) {
                if (*amount >= std::ldexp(1.0, std::numeric_limits<std::uint64_t>::digits) ||
                    std::floor(*amount) != *amount) {
                    refuse("seeds require bounded static integer particle counts");
                }
            } else {
                amount = static_cast<double>(std::llround(*amount));
            }
        }
        for (const auto& molecule : seed.pattern.molecules()) {
            for (const auto& site : molecule.sites) {
                const auto allowedBond = [](bng::compile::BondConstraintKind kind) {
                    return kind == bng::compile::BondConstraintKind::Unspecified ||
                           kind == bng::compile::BondConstraintKind::Unbound ||
                           kind == bng::compile::BondConstraintKind::Exact;
                };
                if (!allowedBond(site.bondKind)) refuse("seed bond wildcards");
                for (const auto& bond : site.bondConstraints)
                    if (!allowedBond(bond.kind)) refuse("seed bond wildcards");
            }
        }
        BngLoweringResult validation;
        const auto pattern = flattenReactants({seed.pattern}, validation, "seed", false, &source);
        if (!pattern || !validation.ok()) refuse("seeds require valid patterns");

        const auto& pat = pattern->pattern;
        const bool is_pure_population_seed =
            pat.nodes.size() == 1 && pat.bonds.empty() &&
            model.molecule_types.at(pat.nodes.front().molecule_type).is_population &&
            pat.nodes.front().constraints.empty();
        if (is_pure_population_seed) {
            if (*amount >= std::ldexp(1.0, std::numeric_limits<std::uint64_t>::digits))
                refuse("population seed count exceeds native capacity");
            const auto key = location(pat.nodes.front());
            if (!continuation) {
                if (key.second) compartmentalized_populations.insert(key.first);
                incrementPopulation(key, static_cast<std::uint64_t>(*amount));
            }
            if (seed.constant) {
                ConstantSeedSpec spec;
                spec.is_population = true;
                spec.pop_location = key;
                spec.target_count = continuation
                    ? static_cast<std::size_t>(populationCount(key))
                    : static_cast<std::size_t>(*amount);
                constantSeeds.push_back(std::move(spec));
            }
            continue;
        }

        for (std::size_t nodeIdx = 0; nodeIdx < pat.nodes.size(); ++nodeIdx) {
            const auto& node = pat.nodes[nodeIdx];
            const auto& type = model.molecule_types.at(node.molecule_type);
            std::vector<std::optional<std::int32_t>> states(type.sites.size());
            for (const auto& constraint : node.constraints) {
                if (constraint.kind == PatternIR::SiteConstraintKind::State)
                    states.at(constraint.site) = constraint.state;
                else if (constraint.kind != PatternIR::SiteConstraintKind::Free)
                    refuse("seeds require exact states and free sites");
            }
            for (std::size_t site = 0; site < type.sites.size(); ++site)
                if (!type.sites[site].states.empty() && !states[site])
                    refuse("seeds must explicitly initialize every stateful site");
        }

        const CompartmentId seedDefaultComp = seed.compartmentId
            ? static_cast<CompartmentId>(seed.compartmentId->value())
            : (seed.pattern.compartmentId()
                   ? static_cast<CompartmentId>(seed.pattern.compartmentId()->value())
                   : 0);

        std::size_t copy_count = 0;
        if (!continuation) {
            const std::size_t available_particles =
                request.max_particles - (state.liveCount() + totalPendingParticles);
            if (*amount > static_cast<double>(available_particles))
                refuse("particle budget exceeded by seeds");
            copy_count = static_cast<std::size_t>(*amount);
            if (pat.nodes.empty() ||
                copy_count > available_particles / pat.nodes.size())
                refuse("particle budget exceeded by seeds");

            totalPendingParticles += copy_count * pat.nodes.size();
            for (const auto& node : pat.nodes) {
                if (node.molecule_type >= pendingTypeCounts.size()) {
                    pendingTypeCounts.resize(static_cast<std::size_t>(node.molecule_type) + 1, 0);
                }
                pendingTypeCounts[node.molecule_type] += copy_count;
            }
            pendingParticleSeeds.push_back(PendingParticleSeed{pat, seedDefaultComp, copy_count});
        }

        // NFN-05: Track constant ($) particle seed species so their copy number is
        // preserved after every reaction event.
        if (seed.constant) {
            BngLoweringResult constVal;
            const auto constFlat = flattenReactants({seed.pattern}, constVal, "seed", true, &source);
            if (!constFlat || !constVal.ok()) refuse("constant seed pattern invalid");
            PatternIR exactPat = constFlat->pattern;
            exactPat.species_compartments.clear();
            for (std::size_t nodeIdx = 0; nodeIdx < exactPat.nodes.size(); ++nodeIdx) {
                auto& node = exactPat.nodes[nodeIdx];
                if (!model.compartments.empty()) {
                    node.compartment = node.compartment.value_or(seedDefaultComp);
                }
                const auto& type = model.molecule_types.at(node.molecule_type);
                for (std::size_t s = 0; s < type.sites.size(); ++s) {
                    bool isBoundInPat = false;
                    for (const auto& b : exactPat.bonds) {
                        if ((b.first == nodeIdx && b.first_site == s) ||
                            (b.second == nodeIdx && b.second_site == s)) {
                            isBoundInPat = true;
                            break;
                        }
                    }
                    if (isBoundInPat) continue;
                    bool hasFree = false;
                    for (const auto& c : node.constraints) {
                        if (c.site == s && c.kind == PatternIR::SiteConstraintKind::Free) {
                            hasFree = true;
                            break;
                        }
                    }
                    if (!hasFree) node.siteFree(static_cast<std::uint32_t>(s));
                }
            }
            ConstantSeedSpec spec;
            spec.is_population = false;
            spec.pattern = std::move(exactPat);
            spec.default_compartment = seedDefaultComp;
            spec.target_count = copy_count;
            constantSeeds.push_back(std::move(spec));
        }
    }
    if (!pendingParticleSeeds.empty()) {
        state.reserve(state.liveCount() + totalPendingParticles);
        for (TypeId t = 0; t < static_cast<TypeId>(pendingTypeCounts.size()); ++t) {
            if (pendingTypeCounts[t] > 0) {
                state.reserveType(t, state.liveSlotsOfType(t).size() + pendingTypeCounts[t]);
            }
        }
        std::vector<ParticleId> particles;
        std::vector<std::pair<std::uint16_t, std::int32_t>> monoStates;
        for (const auto& ps : pendingParticleSeeds) {
            if (ps.copy_count == 0) continue;
            const auto& pat = ps.pattern;
            if (pat.nodes.size() == 1 && pat.bonds.empty()) {
                const auto& node = pat.nodes.front();
                const CompartmentId comp = node.compartment.value_or(ps.default_compartment);
                monoStates.clear();
                for (const auto& constraint : node.constraints) {
                    if (constraint.kind == PatternIR::SiteConstraintKind::State) {
                        monoStates.emplace_back(
                            static_cast<std::uint16_t>(constraint.site), constraint.state);
                    }
                }
                state.createMonomerBatch(node.molecule_type, comp, ps.copy_count, monoStates);
                continue;
            }
            particles.reserve(pat.nodes.size());
            for (std::size_t count = 0; count < ps.copy_count; ++count) {
                particles.clear();
                for (std::size_t nodeIdx = 0; nodeIdx < pat.nodes.size(); ++nodeIdx) {
                    const auto& node = pat.nodes[nodeIdx];
                    const CompartmentId comp = node.compartment.value_or(ps.default_compartment);
                    const auto particle = state.create(node.molecule_type, comp);
                    particles.push_back(particle);
                    for (const auto& constraint : node.constraints) {
                        if (constraint.kind == PatternIR::SiteConstraintKind::State) {
                            state.setSiteStateUnchecked(
                                particle, static_cast<std::uint16_t>(constraint.site), constraint.state);
                        }
                    }
                }
                for (const auto& bond : pat.bonds) {
                    state.bind(particles.at(bond.first), static_cast<std::uint16_t>(bond.first_site),
                               particles.at(bond.second), static_cast<std::uint16_t>(bond.second_site));
                }
            }
        }
    }
    struct ObservableTermDef {
        PatternIR pattern;
        std::string relation;
        int quantity = 0;
        std::size_t automorphisms = 1;
        std::uint32_t incSingleListId = IncrementalRuleIndex::kNone;
        std::uint32_t incBondListId = IncrementalRuleIndex::kNone;
        std::uint32_t incConnListId = IncrementalRuleIndex::kNone;
    };
    struct ObservableDef {
        std::string name;
        bng::compile::ObservableKind kind;
        std::vector<ObservableTermDef> terms;
    };
    auto readCountUniqueOption = [&](const char* key) -> bool {
        const auto it = source.metadata().options.find(key);
        if (it == source.metadata().options.end() || it->second == "CountAll") return false;
        if (it->second == "CountUnique") return true;
        refuse(std::string("unsupported ") + key + " option '" + it->second + "'");
        return false;
    };
    const bool moleculesCountUnique = readCountUniqueOption("MoleculesObservables");
    const bool speciesCountUnique = readCountUniqueOption("SpeciesObservables");
    std::vector<ObservableDef> observables;
    BngExecutionResult output;
    output.columns.push_back("time");
    for (const auto& observable : source.observables()) {
        if (observable.kind != bng::compile::ObservableKind::Molecules &&
            observable.kind != bng::compile::ObservableKind::Species)
            refuse("only Molecules and Species observables");
        if (observable.terms.empty()) refuse("empty observable terms");
        std::vector<ObservableTermDef> terms;
        for (const auto& term : observable.terms) {
            BngLoweringResult validation;
            const auto pattern = flattenReactants({term.pattern}, validation,
                                                  observable.name, true, &source);
            if (!pattern || !validation.ok())
                refuse("invalid observable pattern");
            terms.push_back({pattern->pattern, term.relation, term.quantity, 1});
        }
        if (std::find(output.columns.begin(), output.columns.end(), observable.name) !=
            output.columns.end()) refuse("duplicate output column names");
        output.columns.push_back(observable.name);
        observables.push_back({observable.name, observable.kind, std::move(terms)});
    }

    std::unordered_map<ObservableId, std::size_t> observableIdToDefIndex;
    FunctionEnvironment functionEnvironment;
    for (std::size_t i = 0; i < source.observables().size(); ++i) {
        const auto obsId = static_cast<ObservableId>(source.observables()[i].id.value());
        observableIdToDefIndex[obsId] = i;
        functionEnvironment.addObservable("observable_" + std::to_string(obsId), 0.0, obsId);
    }
    // NFN-03: Register local observable slot parameters for rules with local functions.
    std::uint32_t maxLocalObsSlot = 0;
    bool hasAnyLocalObs = false;
    for (const auto& rule : model.expanded_rules) {
        for (const auto& binding : rule.local_observable_bindings) {
            hasAnyLocalObs = true;
            if (binding.slot > maxLocalObsSlot) maxLocalObsSlot = binding.slot;
        }
    }
    // Precompute local observable parameter keys and slot indices to avoid per-match string formatting.
    std::vector<std::string> localObsEnvNames;
    std::vector<std::uint32_t> localObsEnvSlots;
    if (hasAnyLocalObs) {
        localObsEnvNames.resize(static_cast<std::size_t>(maxLocalObsSlot) + 1);
        localObsEnvSlots.resize(static_cast<std::size_t>(maxLocalObsSlot) + 1, FunctionEnvironment::kInvalidSlot);
        for (std::uint32_t slot = 0; slot <= maxLocalObsSlot; ++slot) {
            localObsEnvNames[slot] = "local_obs_" + std::to_string(slot);
            functionEnvironment.addParameter(
                localObsEnvNames[slot], 0.0, static_cast<ParameterId>(slot));
            localObsEnvSlots[slot] = functionEnvironment.slotFor(localObsEnvNames[slot]);
        }
    }
    std::vector<std::uint32_t> obsEnvSlots;
    {
        ObservableId maxObsId = 0;
        for (const auto& [obsId, _] : observableIdToDefIndex) {
            if (obsId + 1 > maxObsId) maxObsId = obsId + 1;
        }
        obsEnvSlots.assign(maxObsId, FunctionEnvironment::kInvalidSlot);
        for (const auto& [obsId, _] : observableIdToDefIndex) {
            obsEnvSlots[obsId] = functionEnvironment.slotFor("observable_" + std::to_string(obsId));
        }
    }
    auto setObservableEnv = [&](ObservableId depId, double obsVal) {
        if (depId < obsEnvSlots.size() && obsEnvSlots[depId] != FunctionEnvironment::kInvalidSlot) {
            functionEnvironment.setSlot(obsEnvSlots[depId], obsVal);
        } else {
            functionEnvironment.set("observable_" + std::to_string(depId), obsVal);
        }
    };
    auto setLocalObsEnv = [&](std::uint32_t slotIdx, double val) {
        if (slotIdx < localObsEnvSlots.size() &&
            localObsEnvSlots[slotIdx] != FunctionEnvironment::kInvalidSlot) {
            functionEnvironment.setSlot(localObsEnvSlots[slotIdx], val);
        } else {
            functionEnvironment.set("local_obs_" + std::to_string(slotIdx), val);
        }
    };

    // Register expression-delay slot parameters (`delay_slot_<j>`) when present.
    const bool hasExpressionDelays = !model.delay_slots.empty();
    bool hasDelayedRules = false;
    std::vector<double> currentRuleDelays(model.expanded_rules.size(), 0.0);
    for (std::size_t ri = 0; ri < model.expanded_rules.size(); ++ri) {
        currentRuleDelays[ri] = model.expanded_rules[ri].delay_duration;
        if (model.expanded_rules[ri].delay_duration > 0.0) hasDelayedRules = true;
    }
    const bool hasDelays = hasExpressionDelays || hasDelayedRules;

    struct CompiledDelaySlot {
        std::uint32_t slot{0};
        double lag{0.0};
        std::size_t lagIndex{0};
        std::string paramName;
        std::vector<std::pair<ObservableId, std::size_t>> obsToTracked;
        std::optional<CompiledFunction> compiled;
    };
    std::vector<CompiledDelaySlot> compiledDelaySlots;
    std::vector<std::size_t> trackedDelayObsDefIndices;
    std::unordered_map<ObservableId, std::size_t> trackedDelayObsMap;
    FunctionEnvironment delaySlotEnv;
    std::vector<double> currentDelayLags;
    if (hasExpressionDelays) {
        for (std::size_t i = 0; i < source.observables().size(); ++i) {
            const auto obsId = static_cast<ObservableId>(source.observables()[i].id.value());
            delaySlotEnv.addObservable("observable_" + std::to_string(obsId), 0.0, obsId);
        }
        compiledDelaySlots.reserve(model.delay_slots.size());
        currentDelayLags.reserve(model.delay_slots.size());
        for (const auto& slot : model.delay_slots) {
            currentDelayLags.push_back(slot.lag);
            std::string pName = "delay_slot_" + std::to_string(slot.slot);
            functionEnvironment.addParameter(
                pName, 0.0, static_cast<ParameterId>(1'000'000u + slot.slot));
            CompiledDelaySlot compiledSlot;
            compiledSlot.slot = slot.slot;
            compiledSlot.lag = slot.lag;
            compiledSlot.paramName = std::move(pName);
            for (const auto oid : slot.observable_ids) {
                auto it = trackedDelayObsMap.find(oid);
                if (it == trackedDelayObsMap.end()) {
                    const auto defIt = observableIdToDefIndex.find(oid);
                    if (defIt == observableIdToDefIndex.end()) {
                        refuse("delay() references unresolved observable");
                    }
                    const std::size_t trackedIdx = trackedDelayObsDefIndices.size();
                    trackedDelayObsDefIndices.push_back(defIt->second);
                    it = trackedDelayObsMap.emplace(oid, trackedIdx).first;
                }
                compiledSlot.obsToTracked.emplace_back(oid, it->second);
            }
            try {
                compiledSlot.compiled = FunctionCompiler().compile(slot.expression, delaySlotEnv);
            } catch (const std::exception& e) {
                refuse("invalid delay() expression: " + std::string(e.what()));
            }
            compiledDelaySlots.push_back(std::move(compiledSlot));
        }
    }
    const bool continuationHadDelays = continuation && (
        !continuation->delay_lags.empty() ||
        !continuation->pending_completions.empty() ||
        std::any_of(continuation->rule_delays.begin(), continuation->rule_delays.end(),
                    [](double d) { return d > 0.0; }));
    if (continuation && (hasDelays || continuationHadDelays)) {
        if (continuation->delay_lags.size() != currentDelayLags.size() ||
            continuation->rule_delays.size() != currentRuleDelays.size()) {
            refuse("Continuation requires delays to remain constant across legs");
        }
        for (std::size_t i = 0; i < currentDelayLags.size(); ++i) {
            if (std::abs(currentDelayLags[i] - continuation->delay_lags[i]) >
                1e-12 * std::max(1.0, std::abs(continuation->delay_lags[i]))) {
                refuse("Continuation requires delays to remain constant across legs");
            }
        }
        for (std::size_t i = 0; i < currentRuleDelays.size(); ++i) {
            if (std::abs(currentRuleDelays[i] - continuation->rule_delays[i]) >
                1e-12 * std::max(1.0, std::abs(continuation->rule_delays[i]))) {
                refuse("Continuation requires delays to remain constant across legs");
            }
        }
    }

    struct PreparedRuleRate {
        bool isDynamic{false};
        double elementaryRate{0.0};
        std::optional<CompiledFunction> compiledFunction;
    };
    std::vector<PreparedRuleRate> preparedRates;
    preparedRates.reserve(model.expanded_rules.size());
    for (const auto& rule : model.expanded_rules) {
        if (rule.rate_law.kind == RateLawKind::Function) {
            try {
                preparedRates.push_back({
                    true,
                    0.0,
                    FunctionCompiler().compile(rule.rate_law.expression, functionEnvironment)
                });
            } catch (const std::exception& e) {
                refuse("invalid dynamic rate function: " + std::string(e.what()));
            }
        } else {
            preparedRates.push_back({false, rule.rate, std::nullopt});
        }
    }

    std::vector<CompiledTransformation> compiled_transformations;
    compiled_transformations.reserve(model.expanded_rules.size());
    std::vector<std::map<PatternNodeId, CreatedMoleculeId>> ruleCreatedIds(model.expanded_rules.size());
    for (std::size_t ri = 0; ri < model.expanded_rules.size(); ++ri) {
        const auto& rule = model.expanded_rules[ri];
        compiled_transformations.push_back(
            compileTransformation(buildRuleTransformation(rule), model));
        CreatedMoleculeId nextCid = 0;
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::Create &&
                !ruleCreatedIds[ri].count(action.target_node)) {
                ruleCreatedIds[ri][action.target_node] = nextCid++;
            }
        }
    }

    GenericMatcher matcher(model);
    if (moleculesCountUnique) {
        for (auto& obs : observables) {
            if (obs.kind != bng::compile::ObservableKind::Molecules) continue;
            for (auto& term : obs.terms) {
                const auto aut = matcher.fullAutomorphismCount(term.pattern);
                if (aut == 0) {
                    refuse("observable '" + obs.name +
                           "': pattern automorphism count cannot be established for CountUnique");
                }
                term.automorphisms = aut;
            }
        }
    }

    // Prepare exact runtime energy patterns when any rule uses runtime Arrhenius evaluation.
    struct PreparedEnergyPattern {
        PatternIR pattern;
        double aut{1.0};
        bool isDynamic{false};
        double staticEnergy{0.0};
        std::optional<CompiledFunction> compiledFunction;
        bool isLocalBondConnected{false};
        std::size_t radius{0};
        std::unordered_set<TypeId> nodeTypes;
    };
    std::vector<PreparedEnergyPattern> preparedEnergyPatterns;
    bool allEnergyPatternsLocal = true;
    bool allEnergyPatternsStatic = true;
    std::size_t maxEnergyPatternRadius = 0;
    const bool anyRuntimeArrhenius = std::any_of(
        model.expanded_rules.begin(), model.expanded_rules.end(),
        [](const ExpandedRuleIR& r) { return r.runtime_arrhenius.enabled; });
    if (anyRuntimeArrhenius) {
        preparedEnergyPatterns.reserve(source.energyFactors().size());
        for (const auto& ep : source.energyFactors()) {
            BngLoweringResult epVal;
            const auto epFlat = flattenReactants({ep.pattern}, epVal, ep.label, true, &source);
            if (!epFlat || !epVal.ok()) refuse("runtime energy pattern could not be lowered");
            PreparedEnergyPattern pep;
            pep.pattern = epFlat->pattern;
            pep.aut = static_cast<double>(std::max<std::size_t>(1, matcher.fullAutomorphismCount(pep.pattern)));
            for (const auto& nd : pep.pattern.nodes) {
                pep.nodeTypes.insert(nd.molecule_type);
            }
            const std::size_t pNodes = pep.pattern.nodes.size();
            pep.radius = pNodes > 0 ? (pNodes - 1) : 0;
            bool connectedByBonds = pNodes > 0 &&
                pep.pattern.species_compartments.empty() &&
                pep.pattern.aliases.empty() &&
                pep.pattern.connected_to.empty();
            if (connectedByBonds && pNodes > 1) {
                std::vector<std::vector<std::size_t>> adj(pNodes);
                for (const auto& b : pep.pattern.bonds) {
                    if (b.first < pNodes && b.second < pNodes) {
                        adj[b.first].push_back(b.second);
                        adj[b.second].push_back(b.first);
                    }
                }
                std::vector<bool> vis(pNodes, false);
                std::vector<std::size_t> q{0};
                vis[0] = true;
                for (std::size_t h = 0; h < q.size(); ++h) {
                    for (const auto nb : adj[q[h]]) {
                        if (!vis[nb]) { vis[nb] = true; q.push_back(nb); }
                    }
                }
                connectedByBonds = (q.size() == pNodes);
            }
            pep.isLocalBondConnected = connectedByBonds;
            if (!pep.isLocalBondConnected) {
                allEnergyPatternsLocal = false;
            } else {
                maxEnergyPatternRadius = std::max(maxEnergyPatternRadius, pep.radius);
            }
            if (isDynamicEnergyFactor(ep, source)) {
                std::set<std::size_t> activeFunctions;
                const auto expandedEp = expandZeroArgumentRateFunctions(
                    source.expandFunctions(ep.expression), source, activeFunctions);
                if (!expandedEp) refuse("dynamic energy expression could not be resolved");
                std::set<std::size_t> obsIds;
                const auto expr = observableRateExpression(*expandedEp, source, obsIds);
                if (!expr) refuse("dynamic energy expression could not be resolved");
                try {
                    pep.isDynamic = true;
                    allEnergyPatternsStatic = false;
                    pep.compiledFunction = FunctionCompiler().compile(*expr, functionEnvironment);
                } catch (const std::exception& e) {
                    refuse("invalid dynamic energy expression: " + std::string(e.what()));
                }
            } else {
                pep.staticEnergy = energyFactorValue(ep, source);
            }
            preparedEnergyPatterns.push_back(std::move(pep));
        }
    }

    const auto coversWholeComplex = [&](const Embedding& match) {
        const auto& particles = match.particles();
        // The matcher already requires one connected complex. A bond to
        // any particle outside the embedding makes the match incomplete.
        for (const auto particle : particles) {
            const auto siteCount = model.molecule_types.at(state.type(particle)).sites.size();
            for (std::size_t site = 0; site < siteCount; ++site) {
                const auto partner = state.bond(particle, static_cast<std::uint16_t>(site)).particle;
                if (state.alive(partner) &&
                    std::find(particles.begin(), particles.end(), partner) == particles.end()) {
                    return false;
                }
            }
        }
        return !particles.empty();
    };

    // On continuation, initialize particle constant seed targets from current state.
    if (continuation && !constantSeeds.empty()) {
        for (auto& spec : constantSeeds) {
            if (spec.is_population) continue;
            std::unordered_set<std::uint32_t> seenComplexes;
            for (const auto& m : matcher.enumerate(spec.pattern, state)) {
                if (!m.particles().empty() && coversWholeComplex(m)) {
                    seenComplexes.insert(state.complexId(m.particle(0)));
                }
            }
            spec.target_count = seenComplexes.size();
        }
    }

    auto isSimplePopulationObsTerm = [&](const PatternIR& pat) -> bool {
        if (pat.nodes.size() != 1 || !pat.bonds.empty() ||
            !pat.nodes.front().constraints.empty() || !pat.molecularity.empty() ||
            !pat.aliases.empty() || !pat.connected_to.empty()) {
            return false;
        }
        if (!model.molecule_types.at(pat.nodes.front().molecule_type).is_population) return false;
        if (pat.species_compartments.empty()) return true;
        return pat.species_compartments.size() == 1 && pat.species_compartments[0].first == 0;
    };
    auto observedPopTermLocation = [&](const PatternIR& pat) -> PatternIR::Node {
        PatternIR::Node n = pat.nodes.front();
        if (!n.compartment.has_value() && pat.species_compartments.size() == 1) {
            n.compartment = pat.species_compartments[0].second;
        }
        return n;
    };

    // GenericMatcher::enumerate() returns every ordered (node, duplicate-site) embedding.
    // Under CountAll, Molecules observables accumulate raw match counts; under CountUnique,
    // Molecules observables divide by |Aut(pattern)| and Species observables short-circuit
    // per complex matching canonical BNG2 / ObservableProjection semantics.
    IncrementalRuleIndex incIndex(model);
    bool incIndexInitialized = false;
    auto evaluateObservable = [&](const ObservableDef& obs) -> double {
        if (incIndexInitialized) incIndex.sync(state);
        double value = 0.0;
        if (obs.kind == bng::compile::ObservableKind::Molecules) {
            for (const auto& term : obs.terms) {
                if (isSimplePopulationObsTerm(term.pattern)) {
                    const auto count = observedPopulation(observedPopTermLocation(term.pattern));
                    value += static_cast<double>(count);
                    continue;
                }
                std::size_t count = 0;
                if (incIndexInitialized && term.incSingleListId != IncrementalRuleIndex::kNone) {
                    count = incIndex.singleList(term.incSingleListId).size();
                } else if (incIndexInitialized && term.incBondListId != IncrementalRuleIndex::kNone) {
                    count = incIndex.bondList(term.incBondListId).size();
                } else if (incIndexInitialized && term.incConnListId != IncrementalRuleIndex::kNone) {
                    count = incIndex.connectedList(term.incConnListId).size();
                } else {
                    count = matcher.countMatches(term.pattern, state);
                }
                if (moleculesCountUnique) {
                    if (count % term.automorphisms != 0) {
                        refuse("observable '" + obs.name + "': match count " +
                               std::to_string(count) + " is not divisible by automorphism count " +
                               std::to_string(term.automorphisms) + " for CountUnique");
                    }
                    value += static_cast<double>(count / term.automorphisms);
                } else {
                    value += static_cast<double>(count);
                }
            }
        } else if (obs.kind == bng::compile::ObservableKind::Species) {
            std::unordered_map<std::uint32_t, std::size_t> complex_counts;
            std::unordered_set<std::uint32_t> stoppedComplexes;
            std::map<PopulationLocation, bool> stoppedPopLocations;
            for (const auto& term : obs.terms) {
                const bool hasQuantifier = !term.relation.empty();
                const bool matchesZero =
                    hasQuantifier &&
                    bng::compile::observablePatternCountMatches(0, term.relation, term.quantity);
                if (isSimplePopulationObsTerm(term.pattern)) {
                    const auto popNode = observedPopTermLocation(term.pattern);
                    if (!speciesCountUnique) {
                        const auto matchedPop = observedPopulation(popNode);
                        if (bng::compile::observablePatternCountMatches(1, term.relation, term.quantity))
                            value += static_cast<double>(matchedPop);
                        if (matchesZero) {
                            std::unordered_set<std::uint32_t> liveComplexes;
                            for (const auto pid : state.liveParticles()) {
                                liveComplexes.insert(state.complexId(pid));
                            }
                            value += static_cast<double>(liveComplexes.size());
                            std::uint64_t totalPop = 0;
                            for (const auto& [_, cnt] : population_counts) totalPop += cnt;
                            if (totalPop > matchedPop) {
                                value += static_cast<double>(totalPop - matchedPop);
                            }
                        }
                    } else {
                        const bool matchesOne =
                            bng::compile::observablePatternCountMatches(1, term.relation, term.quantity);
                        for (const auto& [loc, cnt] : population_counts) {
                            if (cnt == 0 || stoppedPopLocations[loc]) continue;
                            const bool isTarget =
                                loc.first == popNode.molecule_type &&
                                (!popNode.compartment.has_value() || loc.second == popNode.compartment);
                            const bool matched = isTarget ? matchesOne : matchesZero;
                            if (matched) value += static_cast<double>(cnt);
                            if (hasQuantifier || matched) stoppedPopLocations[loc] = true;
                        }
                        if (hasQuantifier) {
                            std::unordered_set<std::uint32_t> liveComplexes;
                            for (const auto pid : state.liveParticles()) {
                                liveComplexes.insert(state.complexId(pid));
                            }
                            for (const auto cid : liveComplexes) {
                                if (stoppedComplexes.count(cid)) continue;
                                if (matchesZero) value += 1.0;
                                stoppedComplexes.insert(cid);
                            }
                        }
                    }
                    continue;
                }
                complex_counts.clear();
                for (const auto& match : matcher.enumerate(term.pattern, state)) {
                    if (!match.particles().empty())
                        ++complex_counts[state.complexId(match.particle(0))];
                }
                if (!speciesCountUnique) {
                    if (matchesZero) {
                        std::unordered_set<std::uint32_t> liveComplexes;
                        for (const auto pid : state.liveParticles()) {
                            liveComplexes.insert(state.complexId(pid));
                        }
                        for (const auto cid : liveComplexes) {
                            const auto it = complex_counts.find(cid);
                            const std::size_t c = (it == complex_counts.end()) ? 0 : it->second;
                            if (bng::compile::observablePatternCountMatches(c, term.relation, term.quantity))
                                value += 1.0;
                        }
                    } else {
                        for (const auto& [_, c] : complex_counts) {
                            if (bng::compile::observablePatternCountMatches(c, term.relation, term.quantity))
                                value += 1.0;
                        }
                    }
                } else {
                    if (hasQuantifier) {
                        std::unordered_set<std::uint32_t> liveComplexes;
                        for (const auto pid : state.liveParticles()) {
                            liveComplexes.insert(state.complexId(pid));
                        }
                        for (const auto cid : liveComplexes) {
                            if (stoppedComplexes.count(cid)) continue;
                            const auto it = complex_counts.find(cid);
                            const std::size_t c = (it == complex_counts.end()) ? 0 : it->second;
                            if (bng::compile::observablePatternCountMatches(c, term.relation, term.quantity))
                                value += 1.0;
                            stoppedComplexes.insert(cid);
                        }
                    } else {
                        for (const auto& [cid, c] : complex_counts) {
                            if (stoppedComplexes.count(cid)) continue;
                            if (c > 0) {
                                value += 1.0;
                                stoppedComplexes.insert(cid);
                            }
                        }
                    }
                }
            }
        }
        return value;
    };

    // Evaluate an observable locally over the connected complex of a matched particle
    // (or restricted to embeddings containing that particle when molecule-scoped).
    auto localNodeMatchesKnownType = [&](const PatternIR::Node& node, std::uint32_t slot) -> bool {
        if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) {
            return false;
        }
        if (node.constraints.empty()) return true;
        const std::size_t base = state.slotBase(slot);
        for (const auto& c : node.constraints) {
            const std::size_t off = base + c.site;
            switch (c.kind) {
                case PatternIR::SiteConstraintKind::State:
                    if (state.siteStateAtOffset(off) != c.state) return false;
                    break;
                case PatternIR::SiteConstraintKind::StateSet:
                    if (std::find(c.states.begin(), c.states.end(), state.siteStateAtOffset(off)) == c.states.end())
                        return false;
                    break;
                case PatternIR::SiteConstraintKind::Free:
                    if (state.boundAtOffset(off)) return false;
                    break;
                case PatternIR::SiteConstraintKind::Bound:
                    if (!state.boundAtOffset(off)) return false;
                    break;
            }
        }
        return true;
    };
    auto typeHasDupSitesLocal = [&](TypeId tid) -> bool {
        if (tid >= model.molecule_types.size()) return true;
        const auto& sites = model.molecule_types[tid].sites;
        for (std::size_t i = 0; i < sites.size(); ++i) {
            for (std::size_t j = i + 1; j < sites.size(); ++j) {
                if (sites[i].name == sites[j].name) return true;
            }
        }
        return false;
    };
    std::vector<std::uint8_t> modelTypeHasDup(model.molecule_types.size(), 0);
    for (const auto& mt : model.molecule_types) {
        if (mt.id >= modelTypeHasDup.size()) modelTypeHasDup.resize(static_cast<std::size_t>(mt.id) + 1, 0);
        modelTypeHasDup[mt.id] = typeHasDupSitesLocal(mt.id) ? 1 : 0;
    }

    auto evaluateObservableLocally = [&](const ObservableDef& obs,
                                         std::vector<ParticleId>& complexParts,
                                         ParticleId anchor,
                                         bool moleculeScope) -> double {
        double value = 0.0;
        for (const auto& term : obs.terms) {
            std::size_t count = 0;
            const auto& pat = term.pattern;
            bool handledFast = false;
            bool molOnlySame = true;
            for (const auto& mc : pat.molecularity) {
                if (mc.kind != MolecularityKind::SameComplex) { molOnlySame = false; break; }
            }
            if (molOnlySame && pat.aliases.empty() && pat.connected_to.empty() &&
                pat.species_compartments.empty() && pat.interchangeable.empty()) {
                if (pat.nodes.size() == 1 && pat.bonds.empty()) {
                    const auto& n0 = pat.nodes[0];
                    if (n0.molecule_type < modelTypeHasDup.size() && !modelTypeHasDup[n0.molecule_type]) {
                        if (moleculeScope) {
                            if (state.typeAtSlot(anchor.index) == n0.molecule_type &&
                                localNodeMatchesKnownType(n0, anchor.index)) {
                                count = 1;
                            }
                        } else {
                            for (const auto p : complexParts) {
                                if (state.typeAtSlot(p.index) == n0.molecule_type &&
                                    localNodeMatchesKnownType(n0, p.index)) {
                                    ++count;
                                }
                            }
                        }
                        handledFast = true;
                    }
                } else if (pat.nodes.size() == 2 && pat.bonds.size() == 1) {
                    const auto& b = pat.bonds[0];
                    const auto& n0 = pat.nodes[0];
                    const auto& n1 = pat.nodes[1];
                    if (b.first != b.second &&
                        n0.molecule_type < modelTypeHasDup.size() && !modelTypeHasDup[n0.molecule_type] &&
                        n1.molecule_type < modelTypeHasDup.size() && !modelTypeHasDup[n1.molecule_type]) {
                        const std::uint16_t s0 = static_cast<std::uint16_t>(b.first == 0 ? b.first_site : b.second_site);
                        const std::uint16_t s1 = static_cast<std::uint16_t>(b.first == 0 ? b.second_site : b.first_site);
                        if (moleculeScope) {
                            const std::uint32_t aSlot = anchor.index;
                            const TypeId aType = state.typeAtSlot(aSlot);
                            if (state.anySiteBoundAtSlot(aSlot)) {
                                const std::size_t aBase = state.slotBase(aSlot);
                                if (aType == n0.molecule_type && localNodeMatchesKnownType(n0, aSlot)) {
                                    const auto bi = state.bondAtOffset(aBase + s0);
                                    if (bi.particle.valid() && bi.particle.index != aSlot &&
                                        bi.site == s1 && state.alive(bi.particle) &&
                                        state.typeAtSlot(bi.particle.index) == n1.molecule_type &&
                                        localNodeMatchesKnownType(n1, bi.particle.index)) {
                                        ++count;
                                    }
                                }
                                if (aType == n1.molecule_type && localNodeMatchesKnownType(n1, aSlot)) {
                                    const auto bi = state.bondAtOffset(aBase + s1);
                                    if (bi.particle.valid() && bi.particle.index != aSlot &&
                                        bi.site == s0 && state.alive(bi.particle) &&
                                        state.typeAtSlot(bi.particle.index) == n0.molecule_type &&
                                        localNodeMatchesKnownType(n0, bi.particle.index)) {
                                        ++count;
                                    }
                                }
                            }
                        } else {
                            for (const auto p : complexParts) {
                                const std::uint32_t pSlot = p.index;
                                if (!state.anySiteBoundAtSlot(pSlot)) continue;
                                if (state.typeAtSlot(pSlot) != n0.molecule_type ||
                                    !localNodeMatchesKnownType(n0, pSlot)) continue;
                                const auto bi = state.bondAtOffset(state.slotBase(pSlot) + s0);
                                if (bi.particle.valid() && bi.particle.index != pSlot &&
                                    bi.site == s1 && state.alive(bi.particle) &&
                                    state.typeAtSlot(bi.particle.index) == n1.molecule_type &&
                                    localNodeMatchesKnownType(n1, bi.particle.index)) {
                                    ++count;
                                }
                            }
                        }
                        handledFast = true;
                    }
                }
            }
            if (!handledFast) {
                if (moleculeScope && complexParts.empty()) {
                    state.complexMembers(anchor, complexParts);
                }
                const auto localMatches = matcher.enumerateInParticles(pat, state, complexParts);
                if (moleculeScope) {
                    for (const auto& lm : localMatches) {
                        if (std::find(lm.particles().begin(), lm.particles().end(), anchor) != lm.particles().end()) {
                            ++count;
                        }
                    }
                } else {
                    count = localMatches.size();
                }
            }
            if (obs.kind == bng::compile::ObservableKind::Molecules) {
                if (moleculesCountUnique) {
                    if (count % term.automorphisms != 0) {
                        refuse("observable '" + obs.name + "': local match count " +
                               std::to_string(count) + " is not divisible by automorphism count " +
                               std::to_string(term.automorphisms) + " for CountUnique");
                    }
                    value += static_cast<double>(count / term.automorphisms);
                } else {
                    value += static_cast<double>(count);
                }
            } else if (obs.kind == bng::compile::ObservableKind::Species) {
                const bool matched = term.relation.empty()
                    ? (count > 0)
                    : bng::compile::observablePatternCountMatches(count, term.relation, term.quantity);
                if (matched) value += 1.0;
                if (speciesCountUnique && (!term.relation.empty() || matched)) {
                    break;
                }
            }
        }
        return value;
    };

    const auto seed = continuation && request.seed == 0 ? continuation->seed : request.seed;
    // Resample the waiting time after a stage boundary. Use a new stream
    // even if the previous waiting time was censored before any event fired.
    const auto stream = continuation ? continuation->stream + 1 : 0;
    CounterRng rng(seed, stream);
    auto isSimplePopNode = [&](const PatternIR& pattern, std::size_t nodeIndex) {
        const auto& node = pattern.nodes.at(nodeIndex);
        if (!model.molecule_types.at(node.molecule_type).is_population) return false;
        if (!node.constraints.empty()) return false;
        for (const auto& bond : pattern.bonds)
            if (bond.first == nodeIndex || bond.second == nodeIndex) return false;
        for (const auto& pair : pattern.aliases)
            if (pair.first == nodeIndex || pair.second == nodeIndex) return false;
        for (const auto& pair : pattern.connected_to)
            if (pair.first == nodeIndex || pair.second == nodeIndex) return false;
        // Molecularity constraints are allowed for lumped population reactants (e.g. DifferentComplex to particle reactants).
        return true;
    };
    auto isSimpleLumpedPopulationReactant = [&](const PatternIR& pattern, std::size_t nodeIndex) {
        if (!isSimplePopNode(pattern, nodeIndex)) return false;
        for (const auto& group : pattern.interchangeable) {
            if (std::find(group.begin(), group.end(), nodeIndex) != group.end()) {
                for (const auto other : group) {
                    if (!isSimplePopNode(pattern, other)) return false;
                }
            }
        }
        return true;
    };

    struct MixedLumpedInfo {
        bool enabled{false};
        std::vector<std::size_t> particleReactantNodes; // original reactant node indices
        PopulationCounts popReactantCounts;
        PatternIR particlePattern;
        double popSymmetryDivisor{1.0};
    };
    std::vector<MixedLumpedInfo> mixedLumped(model.expanded_rules.size());
    for (std::size_t ri = 0; ri < model.expanded_rules.size(); ++ri) {
        const auto& rule = model.expanded_rules[ri];
        bool hasPop = false, hasParticle = false, allPopSimple = true;
        for (std::size_t ni = 0; ni < rule.pattern.nodes.size(); ++ni) {
            if (model.molecule_types.at(rule.pattern.nodes[ni].molecule_type).is_population) {
                hasPop = true;
                if (!isSimpleLumpedPopulationReactant(rule.pattern, ni)) allPopSimple = false;
            } else {
                hasParticle = true;
            }
        }
        if (!hasPop || !hasParticle || !allPopSimple) continue;
        MixedLumpedInfo info;
        info.enabled = true;
        if (const auto it = rule.annotations.find("bng.pop_asymmetric_symmetry_divisor");
            it != rule.annotations.end()) {
            try {
                const double parsed = std::stod(it->second);
                if (std::isfinite(parsed) && parsed > 0.0) info.popSymmetryDivisor = parsed;
            } catch (...) {}
        }
        std::map<std::size_t, std::size_t> oldToNew;
        for (std::size_t ni = 0; ni < rule.pattern.nodes.size(); ++ni) {
            if (model.molecule_types.at(rule.pattern.nodes[ni].molecule_type).is_population) {
                info.popReactantCounts[location(rule.pattern.nodes[ni])] += 1;
            } else {
                oldToNew[ni] = info.particleReactantNodes.size();
                info.particleReactantNodes.push_back(ni);
                info.particlePattern.nodes.push_back(rule.pattern.nodes[ni]);
            }
        }
        for (const auto& bond : rule.pattern.bonds) {
            const bool fPop = model.molecule_types.at(rule.pattern.nodes[bond.first].molecule_type).is_population;
            const bool sPop = model.molecule_types.at(rule.pattern.nodes[bond.second].molecule_type).is_population;
            if (fPop || sPop) { info.enabled = false; break; }
            auto b = bond;
            b.first = oldToNew.at(bond.first);
            b.second = oldToNew.at(bond.second);
            info.particlePattern.bonds.push_back(b);
        }
        if (!info.enabled) continue;
        for (const auto& c : rule.pattern.molecularity) {
            const bool lPop = model.molecule_types.at(rule.pattern.nodes[c.left].molecule_type).is_population;
            const bool rPop = model.molecule_types.at(rule.pattern.nodes[c.right].molecule_type).is_population;
            if (lPop || rPop) continue;
            auto cc = c;
            cc.left = static_cast<std::uint16_t>(oldToNew.at(c.left));
            cc.right = static_cast<std::uint16_t>(oldToNew.at(c.right));
            info.particlePattern.molecularity.push_back(cc);
        }
        for (const auto& pair : rule.pattern.connected_to) {
            const bool fPop = model.molecule_types.at(rule.pattern.nodes[pair.first].molecule_type).is_population;
            const bool sPop = model.molecule_types.at(rule.pattern.nodes[pair.second].molecule_type).is_population;
            if (fPop || sPop) { info.enabled = false; break; }
            info.particlePattern.connected_to.push_back({oldToNew.at(pair.first), oldToNew.at(pair.second)});
        }
        if (!info.enabled) continue;
        for (const auto& sc : rule.pattern.species_compartments) {
            auto it = oldToNew.find(sc.first);
            if (it != oldToNew.end()) {
                info.particlePattern.species_compartments.emplace_back(it->second, sc.second);
            }
        }
        for (const auto& group : rule.pattern.interchangeable) {
            bool anyPop = false;
            bool anyParticle = false;
            std::vector<std::size_t> ng;
            for (auto n : group) {
                if (model.molecule_types.at(rule.pattern.nodes[n].molecule_type).is_population) {
                    anyPop = true;
                } else {
                    anyParticle = true;
                    ng.push_back(oldToNew.at(n));
                }
            }
            if (anyPop && anyParticle) { info.enabled = false; break; }
            if (anyPop) {
                // Population-only interchangeable groups are already combined unordered
                // by populationCombinationFactor() as C(N, m) = N*(N-1)*...*(N-m+1)/m!.
                continue;
            }
            if (ng.size() > 1) info.particlePattern.interchangeable.push_back(std::move(ng));
        }
        mixedLumped[ri] = std::move(info);
    }

    // A population reactant without a compartment needs assignment across
    // occupied compartments. Support explicit locations until that matching
    // and product-inheritance semantics are represented in the executor.
    for (const auto& rule : model.expanded_rules) {
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::SetCompartment &&
                action.target_node < rule.pattern.nodes.size()) {
                const auto type = rule.pattern.nodes[action.target_node].molecule_type;
                if (model.molecule_types.at(type).is_population)
                    compartmentalized_populations.insert(type);
            }
            if (action.kind != ActionKind::Create ||
                !model.molecule_types.at(action.molecule_type).is_population)
                continue;
            for (const auto& other : rule.actions) {
                if (other.kind == ActionKind::SetCompartment &&
                    other.target_node == action.target_node)
                    compartmentalized_populations.insert(action.molecule_type);
            }
        }
    }
    for (const auto& rule : model.expanded_rules) {
        for (const auto& node : rule.pattern.nodes) {
            if (!node.compartment && compartmentalized_populations.count(node.molecule_type))
                refuse("unqualified reactant for a compartmentalized population");
        }
    }

    // NFN-14a: Population-only rules support MatchOnce and filters too.
    auto populationOnlyReactants = [&](const ExpandedRuleIR& rule) {
        return !rule.pattern.nodes.empty() &&
               std::all_of(rule.pattern.nodes.begin(), rule.pattern.nodes.end(), [&](const auto& node) {
                   return model.molecule_types.at(node.molecule_type).is_population;
               }) && rule.pattern.bonds.empty();
    };
    auto populationCombinationFactor = [&](const PopulationCounts& required) {
        double comb = 1.0;
        for (const auto& [key, stoich] : required) {
            const std::uint64_t n = populationCount(key);
            if (n < stoich) return 0.0;
            double c = 1.0;
            for (std::uint64_t i = 0; i < stoich; ++i) {
                c *= static_cast<double>(n - i);
                c /= static_cast<double>(i + 1);
            }
            comb *= c;
        }
        return comb;
    };
    auto populationReactantPropensity = [&](const ExpandedRuleIR& rule) {
        PopulationCounts required;
        for (const auto& node : rule.pattern.nodes) ++required[location(node)];
        return populationCombinationFactor(required);
    };

    const auto restoreRetainedPopulations = [&](const ExpandedRuleIR& rule) {
        for (std::size_t i = 0; i < rule.pattern.nodes.size(); ++i) {
            const auto& node = rule.pattern.nodes[i];
            if (!model.molecule_types.at(node.molecule_type).is_population) continue;
            auto destination = location(node);
            bool destroyed = false;
            for (const auto& action : rule.actions) {
                if (action.target_node != i) continue;
                if (action.kind == ActionKind::Destroy || action.kind == ActionKind::DestroyComplex) {
                    destroyed = true;
                    break;
                }
                if (action.kind == ActionKind::SetCompartment)
                    destination.second = static_cast<CompartmentId>(action.value);
            }
            if (!destroyed) incrementPopulation(destination, 1);
        }
    };

    // NFN-05: Preserve constant ($) seed species counts after every reaction event.
    std::vector<ParticleId> scratchMembers;
    const auto enforceConstantSeeds = [&]() {
        if (constantSeeds.empty()) return;
        for (const auto& spec : constantSeeds) {
            if (spec.is_population) {
                population_counts[spec.pop_location] =
                    static_cast<std::uint64_t>(spec.target_count);
                continue;
            }
            std::map<std::uint32_t, ParticleId> matchedRoots;
            for (const auto& m : matcher.enumerate(spec.pattern, state)) {
                if (!m.particles().empty() && coversWholeComplex(m)) {
                    matchedRoots.emplace(state.complexId(m.particle(0)), m.particle(0));
                }
            }
            const std::size_t current = matchedRoots.size();
            if (current < spec.target_count) {
                const std::size_t missing = spec.target_count - current;
                const auto& pat = spec.pattern;
                if (pat.nodes.empty()) continue;
                if (state.liveCount() + missing * pat.nodes.size() > request.max_particles) {
                    refuse("particle budget exhausted");
                }
                for (std::size_t c = 0; c < missing; ++c) {
                    std::vector<ParticleId> created;
                    created.reserve(pat.nodes.size());
                    for (const auto& node : pat.nodes) {
                        const CompartmentId comp = node.compartment.value_or(spec.default_compartment);
                        const auto pid = state.create(node.molecule_type, comp);
                        created.push_back(pid);
                        for (const auto& constraint : node.constraints) {
                            if (constraint.kind == PatternIR::SiteConstraintKind::State) {
                                state.setSiteState(pid, static_cast<std::uint16_t>(constraint.site), constraint.state);
                            }
                        }
                    }
                    for (const auto& bond : pat.bonds) {
                        state.bind(created.at(bond.first), static_cast<std::uint16_t>(bond.first_site),
                                   created.at(bond.second), static_cast<std::uint16_t>(bond.second_site));
                    }
                }
            } else if (current > spec.target_count) {
                std::size_t excess = current - spec.target_count;
                for (const auto& [_, root] : matchedRoots) {
                    if (excess == 0) break;
                    if (!state.alive(root)) continue;
                    state.complexMembers(root, scratchMembers);
                    for (const auto p : scratchMembers) {
                        if (state.alive(p)) state.destroy(p);
                    }
                    --excess;
                }
            }
        }
    };

    // NFN-09b / NFN-09d: Compartment hierarchy & species-compartment helpers.
    auto complexSpeciesCompartmentLocal = [&](ParticleId root, std::vector<ParticleId>& buf) -> CompartmentId {
        if (model.compartments.empty()) return 0;
        state.complexMembers(root, buf);
        for (const auto p : buf) {
            const auto cid = state.compartment(p);
            if (cid < model.compartments.size() && model.compartments[cid].dimensions == 2) {
                return cid;
            }
        }
        return state.compartment(root);
    };

    auto compartmentsFormInteractingSetLocal = [&](const std::vector<CompartmentId>& comps) -> bool {
        if (model.compartments.empty() || comps.size() < 2) return true;
        // Mirror canonical cBNGL interacting-set rules (ReactionRule.cpp:138-163 / A03-02):
        // at most ONE distinct 2D surface and at most ONE distinct 3D volume may appear;
        // if both are present, the 3D volume must be adjacent to the 2D surface.
        std::optional<CompartmentId> surface;
        std::optional<CompartmentId> volume;
        for (const auto cid : comps) {
            if (cid >= model.compartments.size()) return false;
            const int dim = model.compartments[cid].dimensions;
            if (dim == 2) {
                if (surface.has_value() && *surface != cid) return false;
                surface = cid;
            } else if (dim == 3) {
                if (volume.has_value() && *volume != cid) return false;
                volume = cid;
            }
        }
        if (surface.has_value() && volume.has_value()) {
            const auto& surfDecl = model.compartments[*surface];
            const bool isOutside = surfDecl.parent.has_value() && *surfDecl.parent == *volume;
            const bool isInside = model.compartments[*volume].parent.has_value() &&
                                  *model.compartments[*volume].parent == *surface;
            if (!isOutside && !isInside) return false;
        }
        return true;
    };

    auto is3DSeparatedByHierarchy = [&](CompartmentId src, CompartmentId dst) -> bool {
        return src != dst &&
               src < model.compartments.size() && dst < model.compartments.size() &&
               model.compartments[src].dimensions == 3 && model.compartments[dst].dimensions == 3;
    };

    // Resolve inherited compartment for a created molecule using complex species compartment
    // with 2D surface priority across all reactant complexes for unbound creation (A03-06).
    auto resolveInheritedCompOn = [&](const GenericGraphState& targetState,
                                      const ExpandedRuleIR& rule,
                                      PatternNodeId createdNode,
                                      PatternNodeId donorNode,
                                      const auto& getParticle,
                                      std::size_t matchedCount,
                                      std::vector<ParticleId>& buf) -> std::optional<CompartmentId> {
        auto speciesCompOn = [&](ParticleId root) -> CompartmentId {
            if (model.compartments.empty()) return 0;
            targetState.complexMembers(root, buf);
            for (const auto p : buf) {
                const auto cid = targetState.compartment(p);
                if (cid < model.compartments.size() && model.compartments[cid].dimensions == 2) {
                    return cid;
                }
            }
            return targetState.compartment(root);
        };
        bool createdBoundToReactant = false;
        for (const auto& act : rule.actions) {
            if (act.kind == ActionKind::Bind &&
                ((act.target_node == createdNode && act.partner_node < rule.pattern.nodes.size()) ||
                 (act.partner_node == createdNode && act.target_node < rule.pattern.nodes.size()))) {
                createdBoundToReactant = true;
                break;
            }
        }
        if (!createdBoundToReactant && rule.reactant_pattern_offsets.size() >= 2) {
            for (const auto off : rule.reactant_pattern_offsets) {
                if (off >= matchedCount) continue;
                const auto cid = speciesCompOn(getParticle(off));
                if (cid < model.compartments.size() && model.compartments[cid].dimensions == 2) {
                    return cid;
                }
            }
        }
        if (donorNode < matchedCount) {
            return speciesCompOn(getParticle(donorNode));
        }
        return std::nullopt;
    };

    auto unqualifiedVolumeFactor = [&](const ExpandedRuleIR& rule,
                                       const Embedding& match,
                                       std::vector<ParticleId>& buf,
                                       const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) -> double {
        if (!rule.has_unqualified_compartments || rule.total_rate ||
            model.compartments.empty() || rule.reactant_pattern_offsets.size() < 2) {
            return 1.0;
        }
        std::vector<bng::compile::ReactantCompartment> rcList;
        rcList.reserve(rule.reactant_pattern_offsets.size());
        for (const auto offset : rule.reactant_pattern_offsets) {
            std::optional<CompartmentId> cidOpt;
            if (nodeRemap != nullptr) {
                const auto it = nodeRemap->find(offset);
                if (it != nodeRemap->end() && it->second < match.particles().size()) {
                    cidOpt = complexSpeciesCompartmentLocal(match.particle(it->second), buf);
                } else if (offset < rule.pattern.nodes.size() &&
                           rule.pattern.nodes[offset].compartment.has_value()) {
                    cidOpt = *rule.pattern.nodes[offset].compartment;
                }
            } else if (offset < match.particles().size()) {
                cidOpt = complexSpeciesCompartmentLocal(match.particle(offset), buf);
            }
            if (cidOpt.has_value() && *cidOpt < model.compartments.size()) {
                const auto& comp = model.compartments[*cidOpt];
                if (std::isfinite(comp.volume) && comp.volume > 0.0) {
                    rcList.push_back({comp.dimensions, comp.volume * numberPerQuantityUnit});
                }
            }
        }
        const auto factor = bng::compile::reactantUnitConversionFactor(rcList);
        return factor.value_or(1.0);
    };

    auto getOutsideComp = [&](CompartmentId cid) -> std::optional<CompartmentId> {
        if (cid < model.compartments.size()) return model.compartments[cid].parent;
        return std::nullopt;
    };
    auto getInsideComp = [&](CompartmentId cid) -> std::optional<CompartmentId> {
        for (const auto& c : model.compartments) {
            if (c.parent.has_value() && *c.parent == cid) return c.id;
        }
        return std::nullopt;
    };
    auto separatedByVolumeComp = [&](CompartmentId c1, CompartmentId c2) -> int {
        if (c1 >= model.compartments.size() || c2 >= model.compartments.size()) return 0;
        if (model.compartments[c1].dimensions != 2 || model.compartments[c2].dimensions != 2) return 0;
        const auto out1 = getOutsideComp(c1);
        const auto in1 = getInsideComp(c1);
        const auto out2 = getOutsideComp(c2);
        const auto in2 = getInsideComp(c2);
        if (out1 && out2 && *out1 == *out2 && in1 && in2) return -1;
        if (out2 && getOutsideComp(*out2) == c1 && in2 && out1) return 1;
        if (out1 && getOutsideComp(*out1) == c2 && in1 && out2) return 1;
        return 0;
    };
    auto buildSurfaceTransportMap = [&](CompartmentId srcSurf, CompartmentId dstSurf)
        -> std::unordered_map<CompartmentId, CompartmentId> {
        std::unordered_map<CompartmentId, CompartmentId> compMap;
        const int cytosis = separatedByVolumeComp(srcSurf, dstSurf);
        if (cytosis == 0) return compMap;
        compMap[srcSurf] = dstSurf;
        auto outR = getOutsideComp(srcSurf);
        auto inR = getInsideComp(srcSurf);
        auto outP = getOutsideComp(dstSurf);
        auto inP = getInsideComp(dstSurf);
        if (cytosis == 1) std::swap(outP, inP);
        if (outR && outP) compMap[*outR] = *outP;
        if (inR && inP) compMap[*inR] = *inP;
        return compMap;
    };
    auto isSurfaceAdjacentTo = [&](CompartmentId surf, CompartmentId other) -> bool {
        if (surf == other) return true;
        if (surf >= model.compartments.size() || other >= model.compartments.size()) return false;
        const auto& sDecl = model.compartments[surf];
        if (sDecl.parent.has_value() && *sDecl.parent == other) return true;
        const auto& oDecl = model.compartments[other];
        if (oDecl.parent.has_value() && *oDecl.parent == surf) return true;
        return false;
    };

    // Reject transport matches whose POST-reaction complex would span incompatible
    // compartments (3D-3D across a 2D membrane, multiple 2D surfaces, or 2D surface
    // bonded to a non-adjacent 3D compartment).
    auto violatesTransportHierarchy = [&](const ExpandedRuleIR& rule,
                                          const Embedding& match,
                                          const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) -> bool {
        if (model.compartments.empty()) {
            return false;
        }
        auto mappedIdx = [&](PatternNodeId node) -> std::optional<std::size_t> {
            if (node >= rule.pattern.nodes.size()) return std::nullopt;
            if (nodeRemap != nullptr) {
                const auto it = nodeRemap->find(node);
                if (it == nodeRemap->end() || it->second >= match.particles().size()) return std::nullopt;
                return it->second;
            }
            return node < match.particles().size()
                ? std::optional<std::size_t>(node)
                : std::nullopt;
        };

        std::unordered_map<std::uint32_t, CompartmentId> postComp;
        std::vector<std::pair<ParticleId, CompartmentId>> movedParticles;
        std::unordered_set<std::uint32_t> explicitParticles;
        std::unordered_set<std::uint32_t> explicitSetComp;
        std::unordered_set<std::uint32_t> deletedParticles;
        std::set<std::pair<std::uint32_t, std::uint16_t>> brokenBondEnds;
        std::unordered_map<std::uint32_t, std::vector<ParticleId>> addedAdj;

        for (const auto p : match.particles()) {
            explicitParticles.insert(p.index);
        }
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::SetCompartment &&
                action.target_node < rule.pattern.nodes.size()) {
                if (const auto mi = mappedIdx(action.target_node)) {
                    const auto pid = match.particle(*mi);
                    const auto dstComp = static_cast<CompartmentId>(action.value);
                    postComp[pid.index] = dstComp;
                    explicitSetComp.insert(pid.index);
                    movedParticles.emplace_back(pid, dstComp);
                }
            } else if (action.kind == ActionKind::Destroy &&
                       action.target_node < rule.pattern.nodes.size()) {
                if (const auto mi = mappedIdx(action.target_node)) {
                    deletedParticles.insert(match.particle(*mi).index);
                }
            } else if (action.kind == ActionKind::DestroyComplex &&
                       action.target_node < rule.pattern.nodes.size()) {
                if (const auto mi = mappedIdx(action.target_node)) {
                    std::vector<ParticleId> delBuf;
                    state.complexMembers(match.particle(*mi), delBuf);
                    for (const auto p : delBuf) deletedParticles.insert(p.index);
                }
            } else if (action.kind == ActionKind::Unbind &&
                       action.target_node < rule.pattern.nodes.size() &&
                       action.partner_node < rule.pattern.nodes.size()) {
                const auto mi1 = mappedIdx(action.target_node);
                const auto mi2 = mappedIdx(action.partner_node);
                if (mi1 && mi2) {
                    const auto p1 = match.particle(*mi1);
                    const auto p2 = match.particle(*mi2);
                    const auto s1 = match.mappedSite(*mi1, action.site);
                    const auto s2 = match.mappedSite(*mi2, action.partner_site);
                    brokenBondEnds.emplace(p1.index, s1);
                    brokenBondEnds.emplace(p2.index, s2);
                }
            } else if (action.kind == ActionKind::Bind &&
                       action.target_node < rule.pattern.nodes.size() &&
                       action.partner_node < rule.pattern.nodes.size()) {
                const auto mi1 = mappedIdx(action.target_node);
                const auto mi2 = mappedIdx(action.partner_node);
                if (mi1 && mi2) {
                    const auto p1 = match.particle(*mi1);
                    const auto p2 = match.particle(*mi2);
                    addedAdj[p1.index].push_back(p2);
                    addedAdj[p2.index].push_back(p1);
                }
            }
        }
        if (movedParticles.empty() && rule.surface_transports.empty()) {
            // A03-02: Still validate newly formed direct bonds against compartment adjacency
            // (rejecting illegal membrane-tunneling EC--CP bonds and non-adjacent 2D--3D bonds).
            for (const auto& [p1Idx, partners] : addedAdj) {
                if (deletedParticles.count(p1Idx)) continue;
                const ParticleId p1 = state.particleAtSlot(p1Idx);
                if (!state.alive(p1)) continue;
                const auto c1 = state.compartment(p1);
                for (const auto p2 : partners) {
                    if (!state.alive(p2) || deletedParticles.count(p2.index)) continue;
                    const auto c2 = state.compartment(p2);
                    if (c1 == c2) continue;
                    if (is3DSeparatedByHierarchy(c1, c2)) return true;
                    if (c1 < model.compartments.size() && model.compartments[c1].dimensions == 2 &&
                        !isSurfaceAdjacentTo(c1, c2)) {
                        return true;
                    }
                    if (c2 < model.compartments.size() && model.compartments[c2].dimensions == 2 &&
                        !isSurfaceAdjacentTo(c2, c1)) {
                        return true;
                    }
                }
            }
            return false;
        }

        std::vector<ParticleId> queue;
        std::unordered_set<std::uint32_t> visited;
        auto collectPostComponent = [&](ParticleId start) {
            queue.clear();
            visited.clear();
            queue.push_back(start);
            visited.insert(start.index);
            for (std::size_t head = 0; head < queue.size(); ++head) {
                const auto cur = queue[head];
                const auto siteCount = model.molecule_types.at(state.type(cur)).sites.size();
                for (std::size_t s = 0; s < siteCount; ++s) {
                    const auto site = static_cast<std::uint16_t>(s);
                    if (!state.bound(cur, site)) continue;
                    if (brokenBondEnds.count({cur.index, site})) continue;
                    const auto partner = state.bond(cur, site).particle;
                    if (!state.alive(partner) || deletedParticles.count(partner.index)) continue;
                    if (visited.insert(partner.index).second) queue.push_back(partner);
                }
                const auto ait = addedAdj.find(cur.index);
                if (ait != addedAdj.end()) {
                    for (const auto partner : ait->second) {
                        if (!state.alive(partner) || deletedParticles.count(partner.index)) continue;
                        if (visited.insert(partner.index).second) queue.push_back(partner);
                    }
                }
            }
        };

        if (rule.move_connected || rule.species_level_transport || !rule.surface_transports.empty()) {
            std::unordered_set<std::uint32_t> surfaceHandled;
            std::vector<ParticleId> transportRoots;
            for (const auto& [anchorNode, srcSurf, dstSurf] : rule.surface_transports) {
                const auto mi = mappedIdx(anchorNode);
                if (!mi) continue;
                const auto anchorPid = match.particle(*mi);
                if (deletedParticles.count(anchorPid.index)) continue;
                const auto compMap = buildSurfaceTransportMap(srcSurf, dstSurf);
                if (compMap.empty()) return true;
                collectPostComponent(anchorPid);
                for (const auto member : queue) {
                    surfaceHandled.insert(member.index);
                    if (explicitSetComp.count(member.index)) continue;
                    const auto it = compMap.find(state.compartment(member));
                    if (it != compMap.end()) {
                        postComp[member.index] = it->second;
                    }
                }
                transportRoots.push_back(anchorPid);
            }
            for (const auto& [pid, dstComp] : movedParticles) {
                if (deletedParticles.count(pid.index) || surfaceHandled.count(pid.index)) continue;
                const auto srcComp = state.compartment(pid);
                if (srcComp == dstComp) continue;
                transportRoots.push_back(pid);
                std::unordered_map<CompartmentId, CompartmentId> compMap;
                if (rule.species_level_transport &&
                    srcComp < model.compartments.size() && dstComp < model.compartments.size() &&
                    model.compartments[srcComp].dimensions == 2 &&
                    model.compartments[dstComp].dimensions == 2) {
                    compMap = buildSurfaceTransportMap(srcComp, dstComp);
                }
                if (compMap.empty()) {
                    compMap[srcComp] = dstComp;
                }
                std::vector<ParticleId> bfsQ{pid};
                std::unordered_set<std::uint32_t> bfsVis{pid.index};
                for (std::size_t head = 0; head < bfsQ.size(); ++head) {
                    const auto cur = bfsQ[head];
                    const auto siteCount = model.molecule_types.at(state.type(cur)).sites.size();
                    for (std::size_t s = 0; s < siteCount; ++s) {
                        const auto site = static_cast<std::uint16_t>(s);
                        if (!state.bound(cur, site)) continue;
                        if (brokenBondEnds.count({cur.index, site})) continue;
                        const auto partner = state.bond(cur, site).particle;
                        if (!bfsVis.insert(partner.index).second) continue;
                        if (!state.alive(partner) || deletedParticles.count(partner.index) ||
                            explicitParticles.count(partner.index)) {
                            continue;
                        }
                        const auto it = compMap.find(state.compartment(partner));
                        if (it != compMap.end()) {
                            postComp[partner.index] = it->second;
                            bfsQ.push_back(partner);
                        }
                    }
                }
            }
            auto postCompOf = [&](ParticleId p) -> CompartmentId {
                const auto it = postComp.find(p.index);
                return (it != postComp.end()) ? it->second : state.compartment(p);
            };
            for (const auto root : transportRoots) {
                if (deletedParticles.count(root.index)) continue;
                collectPostComponent(root);
                std::vector<CompartmentId> surfaces;
                std::vector<CompartmentId> volumes;
                for (const auto member : queue) {
                    const auto mc = postCompOf(member);
                    if (mc >= model.compartments.size()) continue;
                    if (model.compartments[mc].dimensions == 2) {
                        if (std::find(surfaces.begin(), surfaces.end(), mc) == surfaces.end()) {
                            surfaces.push_back(mc);
                        }
                    } else if (model.compartments[mc].dimensions == 3) {
                        if (std::find(volumes.begin(), volumes.end(), mc) == volumes.end()) {
                            volumes.push_back(mc);
                        }
                    }
                    const auto siteCount = model.molecule_types.at(state.type(member)).sites.size();
                    for (std::size_t s = 0; s < siteCount; ++s) {
                        const auto site = static_cast<std::uint16_t>(s);
                        if (!state.bound(member, site)) continue;
                        if (brokenBondEnds.count({member.index, site})) continue;
                        const auto partner = state.bond(member, site).particle;
                        if (!state.alive(partner) || deletedParticles.count(partner.index)) continue;
                        const auto pc = postCompOf(partner);
                        if (mc == pc) continue;
                        if (is3DSeparatedByHierarchy(mc, pc)) return true;
                        if (mc < model.compartments.size() && model.compartments[mc].dimensions == 2 &&
                            !isSurfaceAdjacentTo(mc, pc)) {
                            return true;
                        }
                        if (pc < model.compartments.size() && model.compartments[pc].dimensions == 2 &&
                            !isSurfaceAdjacentTo(pc, mc)) {
                            return true;
                        }
                    }
                    const auto ait = addedAdj.find(member.index);
                    if (ait != addedAdj.end()) {
                        for (const auto partner : ait->second) {
                            if (!state.alive(partner) || deletedParticles.count(partner.index)) continue;
                            const auto pc = postCompOf(partner);
                            if (mc == pc) continue;
                            if (is3DSeparatedByHierarchy(mc, pc)) return true;
                            if (mc < model.compartments.size() && model.compartments[mc].dimensions == 2 &&
                                !isSurfaceAdjacentTo(mc, pc)) {
                                return true;
                            }
                            if (pc < model.compartments.size() && model.compartments[pc].dimensions == 2 &&
                                !isSurfaceAdjacentTo(pc, mc)) {
                                return true;
                            }
                        }
                    }
                }
                if (surfaces.size() > 1) return true;
                if (surfaces.size() == 1) {
                    const auto surf = surfaces.front();
                    for (const auto vol : volumes) {
                        if (!isSurfaceAdjacentTo(surf, vol)) return true;
                    }
                }
            }
            return false;
        }

        for (const auto& [pid, dstComp] : movedParticles) {
            if (deletedParticles.count(pid.index)) continue;
            const auto srcComp = state.compartment(pid);
            if (srcComp == dstComp) continue;
            const bool is3DMove = is3DSeparatedByHierarchy(srcComp, dstComp);
            const bool is2DMove =
                srcComp < model.compartments.size() && dstComp < model.compartments.size() &&
                model.compartments[srcComp].dimensions == 2 &&
                model.compartments[dstComp].dimensions == 2;
            if (!is3DMove && !is2DMove) continue;

            collectPostComponent(pid);
            for (const auto member : queue) {
                const auto it = postComp.find(member.index);
                const auto memberAfter = (it != postComp.end()) ? it->second : state.compartment(member);
                if (is3DSeparatedByHierarchy(dstComp, memberAfter)) return true;
                if (dstComp < model.compartments.size() && model.compartments[dstComp].dimensions == 2 &&
                    !isSurfaceAdjacentTo(dstComp, memberAfter)) {
                    return true;
                }
                if (memberAfter < model.compartments.size() && model.compartments[memberAfter].dimensions == 2 &&
                    !isSurfaceAdjacentTo(memberAfter, dstComp)) {
                    return true;
                }
            }
        }
        return false;
    };

    // Determine whether any rule or initial complex in this model can ever contain a cycle.
    // When false, every complex is a tree forever and breaking a single bond always separates
    // its endpoints into two complexes (O(1) product-molecularity check).
    bool modelCanFormCycle = state.hasCycleInCurrentState();
    if (!modelCanFormCycle) {
        for (const auto& r : model.expanded_rules) {
            std::size_t maxNode = r.pattern.nodes.size();
            bool anyBind = false;
            for (const auto& act : r.actions) {
                if (act.kind == ActionKind::Bind) {
                    anyBind = true;
                    maxNode = std::max<std::size_t>(maxNode, static_cast<std::size_t>(act.target_node) + 1);
                    maxNode = std::max<std::size_t>(maxNode, static_cast<std::size_t>(act.partner_node) + 1);
                } else if (act.kind == ActionKind::Create) {
                    maxNode = std::max<std::size_t>(maxNode, static_cast<std::size_t>(act.target_node) + 1);
                }
            }
            if (!anyBind) continue;
            // Track connected components across all Bind actions in this rule via Union-Find.
            // Two reactant nodes start in different components iff a DifferentComplex constraint
            // guarantees their reactant complexes are disjoint; freshly created nodes start isolated.
            std::vector<std::size_t> uf(maxNode);
            std::iota(uf.begin(), uf.end(), 0);
            auto ufFind = [&](std::size_t x) {
                while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
                return x;
            };
            auto ufUnite = [&](std::size_t a, std::size_t b) {
                a = ufFind(a); b = ufFind(b);
                if (a != b) uf[b] = a;
            };
            const std::size_t nReact = r.pattern.nodes.size();
            auto patRepOf = [&](std::size_t node) -> std::size_t {
                std::size_t rep = 0;
                for (std::size_t pi = 0; pi < r.reactant_pattern_offsets.size(); ++pi) {
                    if (r.reactant_pattern_offsets[pi] <= node) rep = r.reactant_pattern_offsets[pi];
                }
                return rep;
            };
            auto guaranteedDiffComplex = [&](std::size_t u, std::size_t v) -> bool {
                const std::size_t ru = r.reactant_pattern_offsets.empty() ? u : patRepOf(u);
                const std::size_t rv = r.reactant_pattern_offsets.empty() ? v : patRepOf(v);
                if (ru == rv) return false;
                for (const auto& mc : r.pattern.molecularity) {
                    if (mc.kind == MolecularityKind::DifferentComplex &&
                        ((mc.left == ru && mc.right == rv) || (mc.left == rv && mc.right == ru) ||
                         (mc.left == u && mc.right == v) || (mc.left == v && mc.right == u))) {
                        return true;
                    }
                }
                return false;
            };
            for (std::size_t u = 0; u < nReact; ++u) {
                for (std::size_t v = u + 1; v < nReact; ++v) {
                    if (!guaranteedDiffComplex(u, v)) ufUnite(u, v);
                }
            }
            for (const auto& act : r.actions) {
                if (act.kind != ActionKind::Bind) continue;
                const std::size_t a = act.target_node;
                const std::size_t b = act.partner_node;
                if (ufFind(a) == ufFind(b)) {
                    modelCanFormCycle = true;
                    break;
                }
                ufUnite(a, b);
            }
            if (modelCanFormCycle) break;
        }
    }

    // Evaluate a reactant include/exclude filter against a single-molecule lumped population node.
    auto populationNodeMatchesFilter = [&](const PatternIR::Node& popNode,
                                           const FilterIR& filter) -> bool {
        bool anyMatched = false;
        for (const auto& fPat : filter.patterns) {
            if (fPat.nodes.size() != 1 || !fPat.bonds.empty() || !fPat.connected_to.empty()) continue;
            const auto& fNode = fPat.nodes.front();
            if (fNode.molecule_type != popNode.molecule_type) continue;
            bool siteCompat = true;
            for (const auto& c : fNode.constraints) {
                if (c.kind != PatternIR::SiteConstraintKind::Free) {
                    siteCompat = false;
                    break;
                }
            }
            if (!siteCompat) continue;
            if (fNode.compartment.has_value() && popNode.compartment.has_value() &&
                *fNode.compartment != *popNode.compartment) {
                continue;
            }
            if (!fPat.species_compartments.empty()) {
                if (fPat.species_compartments.size() != 1) continue;
                if (popNode.compartment.has_value() &&
                    fPat.species_compartments[0].second != *popNode.compartment) {
                    continue;
                }
            }
            anyMatched = true;
            break;
        }
        return filter.include ? anyMatched : !anyMatched;
    };

    // Unified surface-to-surface endocytosis/exocytosis & connected cargo transport propagation.
    auto applySurfaceAndConnectedTransportOn = [&](
        GenericGraphState& targetState,
        const ExpandedRuleIR& rule,
        const MatchEmbedding& emb,
        const std::vector<std::pair<ParticleId, CompartmentId>>& beforeComps,
        const std::set<ParticleId>& explicitParticles,
        std::vector<ParticleId>& membersBuf,
        const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) {
        std::unordered_set<std::uint32_t> surfaceHandledComplexes;
        if (!rule.surface_transports.empty()) {
            std::set<ParticleId> explicitSetComp;
            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::SetCompartment &&
                    action.target_node < rule.pattern.nodes.size()) {
                    PatternNodeId mappedNode = action.target_node;
                    if (nodeRemap != nullptr) {
                        const auto it = nodeRemap->find(action.target_node);
                        if (it == nodeRemap->end()) continue;
                        mappedNode = static_cast<PatternNodeId>(it->second);
                    }
                    try {
                        explicitSetComp.insert(emb.particle(mappedNode));
                    } catch (...) {}
                }
            }
            for (const auto& [anchorNode, srcSurf, dstSurf] : rule.surface_transports) {
                PatternNodeId mappedAnchor = anchorNode;
                if (nodeRemap != nullptr) {
                    const auto it = nodeRemap->find(anchorNode);
                    if (it == nodeRemap->end()) continue;
                    mappedAnchor = static_cast<PatternNodeId>(it->second);
                }
                ParticleId anchorPid{};
                try { anchorPid = emb.particle(mappedAnchor); } catch (...) { continue; }
                if (!targetState.alive(anchorPid)) continue;
                const auto compMap = buildSurfaceTransportMap(srcSurf, dstSurf);
                if (compMap.empty()) {
                    refuse("surface-to-surface transport between non-adjacent membranes");
                }
                surfaceHandledComplexes.insert(targetState.complexId(anchorPid));
                targetState.complexMembers(anchorPid, membersBuf);
                for (const auto member : membersBuf) {
                    if (!targetState.alive(member) || explicitSetComp.count(member)) continue;
                    const auto it = compMap.find(targetState.compartment(member));
                    if (it != compMap.end() && it->second != targetState.compartment(member)) {
                        targetState.setCompartment(member, it->second);
                    }
                }
            }
        }
        if (rule.move_connected || rule.species_level_transport) {
            for (const auto& [p, sourceComp] : beforeComps) {
                if (!targetState.alive(p)) continue;
                if (!surfaceHandledComplexes.empty() &&
                    surfaceHandledComplexes.count(targetState.complexId(p))) {
                    continue;
                }
                const auto targetComp = targetState.compartment(p);
                if (targetComp == sourceComp) continue;
                std::unordered_map<CompartmentId, CompartmentId> compMap;
                if (rule.species_level_transport &&
                    sourceComp < model.compartments.size() &&
                    targetComp < model.compartments.size() &&
                    model.compartments[sourceComp].dimensions == 2 &&
                    model.compartments[targetComp].dimensions == 2) {
                    compMap = buildSurfaceTransportMap(sourceComp, targetComp);
                }
                if (compMap.empty()) {
                    compMap[sourceComp] = targetComp;
                }
                std::queue<ParticleId> q;
                std::set<ParticleId> visited;
                q.push(p);
                visited.insert(p);
                while (!q.empty()) {
                    const auto curr = q.front();
                    q.pop();
                    const auto& type = model.molecule_types.at(targetState.type(curr));
                    for (std::size_t s = 0; s < type.sites.size(); ++s) {
                        const auto site = static_cast<std::uint16_t>(s);
                        if (!targetState.bound(curr, site)) continue;
                        const auto partner = targetState.bond(curr, site).particle;
                        if (!visited.insert(partner).second) continue;
                        if (!targetState.alive(partner) || explicitParticles.count(partner)) continue;
                        const auto it = compMap.find(targetState.compartment(partner));
                        if (it != compMap.end()) {
                            if (it->second != targetState.compartment(partner)) {
                                targetState.setCompartment(partner, it->second);
                            }
                            q.push(partner);
                        }
                    }
                }
            }
        }
    };
    auto applySurfaceAndConnectedTransport = [&](
        const ExpandedRuleIR& rule,
        const MatchEmbedding& emb,
        const std::vector<std::pair<ParticleId, CompartmentId>>& beforeComps,
        const std::set<ParticleId>& explicitParticles) {
        applySurfaceAndConnectedTransportOn(
            state, rule, emb, beforeComps, explicitParticles, scratchMembers, nullptr);
    };

    // Analyze whether a rule with a single Unbind action (and only state/compartment
    // updates otherwise) reduces all of its product_molecularity constraints to a single
    // connectivity check across the unbound bond (u, su)-(v, sv) via surviving pattern bonds.
    struct SingleUnbindProdMolInfo {
        bool applicable{false};
        bool alwaysSatisfied{false};
        bool wantDifferent{true};
        PatternNodeId u{0};
        PatternNodeId v{0};
        std::uint16_t su{0};
        std::uint16_t sv{0};
        std::array<std::uint8_t, 16> comp{};
        std::uint8_t compU{0};
        std::uint8_t compV{0};
    };
    auto analyzeSingleUnbindProductMolecularity = [&](const ExpandedRuleIR& rule) -> SingleUnbindProdMolInfo {
        SingleUnbindProdMolInfo info;
        const std::size_t nNodes = rule.pattern.nodes.size();
        if (rule.product_molecularity.empty() || nNodes < 2 || nNodes > info.comp.size()) {
            return info;
        }
        const ActionIR* singleUnbind = nullptr;
        for (const auto& act : rule.actions) {
            if (act.kind == ActionKind::Unbind) {
                if (singleUnbind != nullptr) return info;
                singleUnbind = &act;
            } else if (act.kind != ActionKind::SetSiteState &&
                       act.kind != ActionKind::SetCompartment) {
                return info;
            }
        }
        if (singleUnbind == nullptr ||
            singleUnbind->target_node >= nNodes ||
            singleUnbind->partner_node >= nNodes ||
            singleUnbind->target_node == singleUnbind->partner_node) {
            return info;
        }
        const PatternNodeId u = singleUnbind->target_node;
        const PatternNodeId v = singleUnbind->partner_node;
        const std::uint16_t su = static_cast<std::uint16_t>(singleUnbind->site);
        const std::uint16_t sv = static_cast<std::uint16_t>(singleUnbind->partner_site);

        // Compute connected components of surviving pattern bonds (excluding (u,su)-(v,sv)).
        std::array<std::uint8_t, 16> uf{};
        for (std::size_t i = 0; i < nNodes; ++i) uf[i] = static_cast<std::uint8_t>(i);
        auto ufFind = [&](std::uint8_t x) {
            while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
            return x;
        };
        for (const auto& b : rule.pattern.bonds) {
            if (b.first >= nNodes || b.second >= nNodes) continue;
            const bool isUnbound =
                (b.first == u && b.first_site == su && b.second == v && b.second_site == sv) ||
                (b.first == v && b.first_site == sv && b.second == u && b.second_site == su);
            if (isUnbound) continue;
            const std::uint8_t ra = ufFind(static_cast<std::uint8_t>(b.first));
            const std::uint8_t rb = ufFind(static_cast<std::uint8_t>(b.second));
            if (ra != rb) uf[rb] = ra;
        }
        for (std::size_t i = 0; i < nNodes; ++i) info.comp[i] = ufFind(static_cast<std::uint8_t>(i));
        const std::uint8_t cU = info.comp[u];
        const std::uint8_t cV = info.comp[v];
        if (cU == cV) return info;

        bool sawCross = false;
        bool wantDiff = true;
        for (const auto& pmc : rule.product_molecularity) {
            if (pmc.left >= nNodes || pmc.right >= nNodes) return info;
            const std::uint8_t cL = info.comp[pmc.left];
            const std::uint8_t cR = info.comp[pmc.right];
            if (cL == cR) {
                if (pmc.kind == MolecularityKind::SameComplex) continue;
                return info; // DifferentComplex within a surviving bonded component: let general check reject
            }
            const bool isCrossUV = (cL == cU && cR == cV) || (cL == cV && cR == cU);
            if (!isCrossUV) return info;
            if (pmc.kind != MolecularityKind::DifferentComplex &&
                pmc.kind != MolecularityKind::SameComplex) {
                return info;
            }
            const bool thisDiff = (pmc.kind == MolecularityKind::DifferentComplex);
            if (!sawCross) {
                sawCross = true;
                wantDiff = thisDiff;
            } else if (wantDiff != thisDiff) {
                return info; // contradictory cross-component constraints
            }
        }
        info.applicable = true;
        info.alwaysSatisfied = !sawCross;
        info.wantDifferent = wantDiff;
        info.u = u;
        info.v = v;
        info.su = su;
        info.sv = sv;
        info.compU = cU;
        info.compV = cV;
        return info;
    };

    // Verify post-transformation product molecularity ('+' vs '.') locally in O(|complex|).
    auto satisfiesProductMolecularity = [&](const ExpandedRuleIR& rule,
                                            const Embedding& match,
                                            const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) -> bool {
        if (rule.product_molecularity.empty()) return true;
        const std::size_t reactantCount = rule.pattern.nodes.size();
        auto mappedMatchIdx = [&](PatternNodeId node) -> std::optional<std::size_t> {
            if (node >= reactantCount) return std::nullopt;
            if (nodeRemap == nullptr) {
                return (node < match.particles().size())
                    ? std::optional<std::size_t>(node)
                    : std::nullopt;
            }
            const auto it = nodeRemap->find(node);
            if (it == nodeRemap->end() || it->second >= match.particles().size()) return std::nullopt;
            return it->second;
        };
        // Fast path for single-bond Unbind whose product_molecularity reduces to a
        // single connectivity check across the unbound bond (including multi-node complexes).
        if (const auto info = analyzeSingleUnbindProductMolecularity(rule); info.applicable) {
            if (info.alwaysSatisfied) return true;
            if (!modelCanFormCycle) return info.wantDifferent;
            const auto mi1 = mappedMatchIdx(info.u);
            const auto mi2 = mappedMatchIdx(info.v);
            if (mi1 && mi2) {
                const auto p1 = match.particle(*mi1);
                const auto p2 = match.particle(*mi2);
                const auto s1 = match.mappedSite(*mi1, info.su);
                const auto s2 = match.mappedSite(*mi2, info.sv);
                const bool stillConn = state.stillConnectedWithoutBond(p1, s1, p2, s2);
                return info.wantDifferent ? !stillConn : stillConn;
            }
        }
        auto isPopNode = [&](PatternNodeId node) -> bool {
            return nodeRemap != nullptr && node < reactantCount &&
                   model.molecule_types.at(rule.pattern.nodes[node].molecule_type).is_population;
        };

        std::vector<ParticleId> subParticles;
        std::unordered_map<std::uint32_t, std::size_t> slotToVertex;
        std::vector<ParticleId> buf;
        for (const auto root : match.particles()) {
            if (slotToVertex.count(root.index)) continue;
            state.complexMembers(root, buf);
            for (const auto p : buf) {
                if (slotToVertex.emplace(p.index, subParticles.size()).second) {
                    subParticles.push_back(p);
                }
            }
        }
        const std::size_t existingCount = subParticles.size();
        std::unordered_map<PatternNodeId, std::size_t> createdToVertex;
        std::size_t totalVertices = existingCount;
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::Create && !createdToVertex.count(action.target_node)) {
                createdToVertex[action.target_node] = totalVertices++;
            }
        }

        std::vector<std::uint8_t> dead(totalVertices, 0);
        using DirectedEnd = std::pair<std::uint32_t, std::uint16_t>;
        std::set<std::pair<DirectedEnd, DirectedEnd>> deletedBonds;
        auto normBondKey = [](std::uint32_t p1, std::uint16_t s1,
                              std::uint32_t p2, std::uint16_t s2) {
            DirectedEnd a{p1, s1};
            DirectedEnd b{p2, s2};
            if (b < a) std::swap(a, b);
            return std::make_pair(a, b);
        };
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::Destroy && action.target_node < reactantCount) {
                if (const auto mi = mappedMatchIdx(action.target_node)) {
                    const auto it = slotToVertex.find(match.particle(*mi).index);
                    if (it != slotToVertex.end()) dead[it->second] = 1;
                }
            } else if (action.kind == ActionKind::DestroyComplex && action.target_node < reactantCount) {
                if (const auto mi = mappedMatchIdx(action.target_node)) {
                    state.complexMembers(match.particle(*mi), buf);
                    for (const auto p : buf) {
                        const auto it = slotToVertex.find(p.index);
                        if (it != slotToVertex.end()) dead[it->second] = 1;
                    }
                }
            } else if (action.kind == ActionKind::Unbind &&
                       action.target_node < reactantCount && action.partner_node < reactantCount) {
                const auto mi1 = mappedMatchIdx(action.target_node);
                const auto mi2 = mappedMatchIdx(action.partner_node);
                if (mi1 && mi2) {
                    const auto p1 = match.particle(*mi1);
                    const auto p2 = match.particle(*mi2);
                    const auto s1 = match.mappedSite(*mi1, action.site);
                    const auto s2 = match.mappedSite(*mi2, action.partner_site);
                    deletedBonds.insert(normBondKey(p1.index, s1, p2.index, s2));
                }
            }
        }

        std::vector<std::vector<std::size_t>> adj(totalVertices);
        for (std::size_t u = 0; u < existingCount; ++u) {
            if (dead[u]) continue;
            const auto p = subParticles[u];
            const std::size_t siteCount = model.molecule_types.at(state.type(p)).sites.size();
            for (std::size_t si = 0; si < siteCount; ++si) {
                const auto site = static_cast<std::uint16_t>(si);
                if (!state.bound(p, site)) continue;
                const auto partner = state.bond(p, site);
                if (deletedBonds.count(normBondKey(p.index, site, partner.particle.index, partner.site))) {
                    continue;
                }
                const auto it = slotToVertex.find(partner.particle.index);
                if (it == slotToVertex.end() || dead[it->second]) continue;
                adj[u].push_back(it->second);
            }
        }
        auto resolveVertex = [&](PatternNodeId node) -> std::optional<std::size_t> {
            if (node < reactantCount) {
                const auto mi = mappedMatchIdx(node);
                if (!mi) return std::nullopt;
                const auto it = slotToVertex.find(match.particle(*mi).index);
                if (it == slotToVertex.end() || dead[it->second]) return std::nullopt;
                return it->second;
            }
            const auto it = createdToVertex.find(node);
            if (it == createdToVertex.end()) return std::nullopt;
            return it->second;
        };
        for (const auto& action : rule.actions) {
            if (action.kind != ActionKind::Bind) continue;
            const auto u = resolveVertex(action.target_node);
            const auto v = resolveVertex(action.partner_node);
            if (u && v) {
                adj[*u].push_back(*v);
                adj[*v].push_back(*u);
            }
        }

        std::vector<std::size_t> comp(totalVertices, totalVertices);
        std::size_t nextComp = 0;
        std::vector<std::size_t> q;
        for (std::size_t start = 0; start < totalVertices; ++start) {
            if (dead[start] || comp[start] != totalVertices) continue;
            comp[start] = nextComp;
            q.clear();
            q.push_back(start);
            for (std::size_t head = 0; head < q.size(); ++head) {
                for (const auto nb : adj[q[head]]) {
                    if (!dead[nb] && comp[nb] == totalVertices) {
                        comp[nb] = nextComp;
                        q.push_back(nb);
                    }
                }
            }
            ++nextComp;
        }

        for (const auto& mc : rule.product_molecularity) {
            const bool lPop = isPopNode(mc.left);
            const bool rPop = isPopNode(mc.right);
            if (lPop || rPop) {
                // Standalone lumped population species are distinct complexes from
                // all particle species and from other population reactants.
                const bool same = (mc.left == mc.right);
                if (mc.kind == MolecularityKind::DifferentComplex && same) return false;
                if (mc.kind == MolecularityKind::SameComplex && !same) return false;
                continue;
            }
            const auto u = resolveVertex(mc.left);
            const auto v = resolveVertex(mc.right);
            if (!u || !v) return false;
            const bool same = (comp[*u] == comp[*v]);
            if (mc.kind == MolecularityKind::DifferentComplex && same) return false;
            if (mc.kind == MolecularityKind::SameComplex && !same) return false;
        }
        return true;
    };

    // Extract a tiny local GenericGraphState containing only the connected complex(es)
    // participating in `match`, shared by product filters (NFN-06) and runtime Arrhenius (NFN-10).
    auto extractLocalSubState = [&](const Embedding& match,
                                    GenericGraphState& subState,
                                    MatchEmbedding& subEmb,
                                    std::vector<ParticleId>& subParticles) {
        std::vector<ParticleId> origParticles;
        std::unordered_map<std::uint32_t, ParticleId> origToSub;
        std::vector<ParticleId> buf;
        for (const auto root : match.particles()) {
            if (origToSub.count(root.index)) continue;
            state.complexMembers(root, buf);
            for (const auto p : buf) {
                if (origToSub.count(p.index)) continue;
                const auto sp = subState.create(state.type(p), state.compartment(p));
                const std::size_t siteCount = model.molecule_types.at(state.type(p)).sites.size();
                for (std::size_t si = 0; si < siteCount; ++si) {
                    const auto site = static_cast<std::uint16_t>(si);
                    if (!model.molecule_types.at(state.type(p)).sites[si].states.empty()) {
                        subState.setSiteState(sp, site, state.siteState(p, site));
                    }
                }
                origToSub.emplace(p.index, sp);
                origParticles.push_back(p);
                subParticles.push_back(sp);
            }
        }
        for (const auto p : origParticles) {
            const auto sp = origToSub.at(p.index);
            const std::size_t siteCount = model.molecule_types.at(state.type(p)).sites.size();
            for (std::size_t si = 0; si < siteCount; ++si) {
                const auto site = static_cast<std::uint16_t>(si);
                if (!state.bound(p, site)) continue;
                const auto partner = state.bond(p, site);
                if (partner.particle.index < p.index ||
                    (partner.particle.index == p.index && partner.site < site)) {
                    continue;
                }
                const auto it = origToSub.find(partner.particle.index);
                if (it != origToSub.end() && !subState.bound(sp, site) &&
                    !subState.bound(it->second, partner.site)) {
                    subState.bind(sp, site, it->second, partner.site);
                }
            }
        }
        for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
            subEmb.bindNode(ni, origToSub.at(match.particle(ni).index));
        }
        if (match.hasSiteMaps()) {
            subEmb.setSiteMaps(match.siteMaps());
        }
    };

    // Helper: apply particle-side actions of a mixed-lumped rule to a local subState
    // (used for mixed-lumped product filters and runtime Arrhenius evaluation).
    auto applyMixedActionsToSubState = [&](const ExpandedRuleIR& rule,
                                           const std::map<std::size_t, std::size_t>& oldToNew,
                                           GenericGraphState& subState,
                                           const MatchEmbedding& subEmb,
                                           std::map<PatternNodeId, ParticleId>& createdOut) -> bool {
        auto isPopReactant = [&](PatternNodeId node) {
            return node < rule.pattern.nodes.size() &&
                   model.molecule_types.at(rule.pattern.nodes[node].molecule_type).is_population;
        };
        std::map<PatternNodeId, TypeId> createdTypes;
        std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> createdStates;
        std::map<PatternNodeId, CompartmentId> createdComps;
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::Create) {
                createdTypes.emplace(action.target_node, action.molecule_type);
            } else if (action.kind == ActionKind::SetSiteState && action.target_node >= rule.pattern.nodes.size()) {
                createdStates[action.target_node].push_back({action.site, action.value});
            } else if (action.kind == ActionKind::SetCompartment && action.target_node >= rule.pattern.nodes.size()) {
                createdComps[action.target_node] = static_cast<CompartmentId>(action.value);
            }
        }
        for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
            if (createdComps.count(createdNode) || donorNode >= rule.pattern.nodes.size()) continue;
            if (isPopReactant(donorNode)) {
                if (rule.pattern.nodes[donorNode].compartment.has_value()) {
                    createdComps[createdNode] = *rule.pattern.nodes[donorNode].compartment;
                }
            } else {
                const auto it = oldToNew.find(donorNode);
                if (it != oldToNew.end()) {
                    const auto dp = subEmb.particle(it->second);
                    if (subState.alive(dp)) createdComps[createdNode] = subState.compartment(dp);
                }
            }
        }
        for (const auto& [node, type] : createdTypes) {
            if (model.molecule_types.at(type).is_population) continue;
            const auto cit = createdComps.find(node);
            const CompartmentId comp = (cit != createdComps.end()) ? cit->second : 0;
            const auto pid = subState.create(type, comp);
            createdOut[node] = pid;
            const auto sit = createdStates.find(node);
            if (sit != createdStates.end()) {
                for (const auto& [s, v] : sit->second) {
                    subState.setSiteState(pid, static_cast<std::uint16_t>(s), v);
                }
            }
        }
        auto resolveSubEndpoint = [&](PatternNodeId node, std::uint16_t site,
                                      ParticleId& pid, std::uint16_t& outSite) -> bool {
            if (node < rule.pattern.nodes.size()) {
                if (isPopReactant(node)) return false;
                const auto it = oldToNew.find(node);
                if (it == oldToNew.end()) return false;
                pid = subEmb.particle(it->second);
                outSite = subEmb.mappedSite(it->second, site);
                return subState.alive(pid);
            }
            const auto cit = createdOut.find(node);
            if (cit == createdOut.end()) return false;
            pid = cit->second;
            outSite = site;
            return subState.alive(pid);
        };
        std::vector<ParticleId> subBuf;
        for (const auto& action : rule.actions) {
            switch (action.kind) {
            case ActionKind::Create:
            case ActionKind::SetCompartment:
                break;
            case ActionKind::SetSiteState: {
                if (action.target_node < rule.pattern.nodes.size()) {
                    if (isPopReactant(action.target_node)) return false;
                    const auto it = oldToNew.find(action.target_node);
                    if (it == oldToNew.end()) return false;
                    const auto pid = subEmb.particle(it->second);
                    if (subState.alive(pid)) {
                        subState.setSiteState(pid, subEmb.mappedSite(it->second, action.site), action.value);
                    }
                } else {
                    const auto cit = createdOut.find(action.target_node);
                    if (cit != createdOut.end() && subState.alive(cit->second)) {
                        subState.setSiteState(cit->second, action.site, action.value);
                    }
                }
                break;
            }
            case ActionKind::Unbind: {
                ParticleId a, b; std::uint16_t sa, sb;
                if (!resolveSubEndpoint(action.target_node, action.site, a, sa) ||
                    !resolveSubEndpoint(action.partner_node, action.partner_site, b, sb)) {
                    return false;
                }
                if (subState.bound(a, sa)) subState.unbind(a, sa);
                break;
            }
            case ActionKind::Bind: {
                ParticleId a, b; std::uint16_t sa, sb;
                if (!resolveSubEndpoint(action.target_node, action.site, a, sa) ||
                    !resolveSubEndpoint(action.partner_node, action.partner_site, b, sb)) {
                    return false;
                }
                subState.bind(a, sa, b, sb);
                break;
            }
            case ActionKind::Destroy: {
                if (isPopReactant(action.target_node)) break;
                const auto it = oldToNew.find(action.target_node);
                if (it != oldToNew.end()) {
                    const auto pid = subEmb.particle(it->second);
                    if (subState.alive(pid)) subState.destroy(pid);
                }
                break;
            }
            case ActionKind::DestroyComplex: {
                if (isPopReactant(action.target_node)) break;
                const auto it = oldToNew.find(action.target_node);
                if (it != oldToNew.end()) {
                    const auto root = subEmb.particle(it->second);
                    if (subState.alive(root)) {
                        subState.complexMembers(root, subBuf);
                        for (const auto p : subBuf) if (subState.alive(p)) subState.destroy(p);
                    }
                }
                break;
            }
            case ActionKind::MovePosition:
                return false;
            }
        }
        for (const auto& action : rule.actions) {
            if (action.kind == ActionKind::SetCompartment && action.target_node < rule.pattern.nodes.size()) {
                if (isPopReactant(action.target_node)) return false;
                const auto it = oldToNew.find(action.target_node);
                if (it != oldToNew.end()) {
                    const auto pid = subEmb.particle(it->second);
                    if (subState.alive(pid)) subState.setCompartment(pid, static_cast<CompartmentId>(action.value));
                }
            }
        }
        return true;
    };

    // NFN-06 / L2-06-12: Evaluate include_products / exclude_products on post-transformation product complexes.
    auto passesProductFilters = [&](const ExpandedRuleIR& rule,
                                    std::size_t ruleIdx,
                                    const Embedding& match,
                                    const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) -> bool {
        bool hasProductFilter = false;
        for (const auto& f : rule.filters) {
            if (f.products) { hasProductFilter = true; break; }
        }
        if (!hasProductFilter) return true;

        GenericGraphState subState(model);
        MatchEmbedding subEmb;
        std::vector<ParticleId> subParticles;
        extractLocalSubState(match, subState, subEmb, subParticles);

        std::vector<std::pair<ParticleId, CompartmentId>> subBeforeComps;
        std::set<ParticleId> subExplicit;
        if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
            subBeforeComps.reserve(match.particles().size());
            for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
                const auto sp = subEmb.particle(ni);
                subBeforeComps.emplace_back(sp, subState.compartment(sp));
                subExplicit.insert(sp);
            }
        }

        TransformationResult txRes;
        std::map<PatternNodeId, ParticleId> mixedCreated;
        if (nodeRemap != nullptr) {
            if (!applyMixedActionsToSubState(rule, *nodeRemap, subState, subEmb, mixedCreated)) {
                return false;
            }
        } else {
            std::vector<std::pair<CreatedMoleculeId, CompartmentId>> inheritedComps;
            std::vector<ParticleId> inhBuf;
            for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                auto cidIt = ruleCreatedIds[ruleIdx].find(createdNode);
                if (cidIt != ruleCreatedIds[ruleIdx].end()) {
                    const auto resolved = resolveInheritedCompOn(
                        subState, rule, createdNode, donorNode,
                        [&](std::size_t idx) { return subEmb.particle(idx); },
                        match.particles().size(), inhBuf);
                    if (resolved) inheritedComps.emplace_back(cidIt->second, *resolved);
                }
            }
            try {
                txRes = applyTransformation(compiled_transformations[ruleIdx], subEmb, subState);
            } catch (...) {
                return false;
            }
            for (const auto& [cid, comp] : inheritedComps) {
                const auto cp = txRes.created(cid);
                if (subState.alive(cp)) subState.setCompartment(cp, comp);
            }
            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::SetCompartment && action.target_node < match.particles().size()) {
                    const auto sp = subEmb.particle(action.target_node);
                    if (subState.alive(sp)) subState.setCompartment(sp, static_cast<CompartmentId>(action.value));
                }
            }
        }
        if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
            std::vector<ParticleId> subMembers;
            applySurfaceAndConnectedTransportOn(
                subState, rule, subEmb, subBeforeComps, subExplicit, subMembers, nodeRemap);
        }

        std::vector<ParticleId> prodMembers;
        for (const auto& filter : rule.filters) {
            if (!filter.products) continue;
            ParticleId targetPid{};
            bool hasTarget = false;
            if (filter.reactant_node_offset < rule.pattern.nodes.size()) {
                if (nodeRemap != nullptr) {
                    const auto it = nodeRemap->find(filter.reactant_node_offset);
                    if (it != nodeRemap->end()) {
                        targetPid = subEmb.particle(it->second);
                        hasTarget = subState.alive(targetPid);
                    }
                } else {
                    targetPid = subEmb.particle(filter.reactant_node_offset);
                    hasTarget = subState.alive(targetPid);
                }
            } else if (nodeRemap != nullptr) {
                const auto cit = mixedCreated.find(static_cast<PatternNodeId>(filter.reactant_node_offset));
                if (cit != mixedCreated.end()) {
                    targetPid = cit->second;
                    hasTarget = subState.alive(targetPid);
                }
            } else {
                const auto cidIt = ruleCreatedIds[ruleIdx].find(static_cast<PatternNodeId>(filter.reactant_node_offset));
                if (cidIt != ruleCreatedIds[ruleIdx].end()) {
                    try {
                        targetPid = txRes.created(cidIt->second);
                        hasTarget = subState.alive(targetPid);
                    } catch (...) {
                        hasTarget = false;
                    }
                }
            }
            bool anyMatched = false;
            if (hasTarget) {
                subState.complexMembers(targetPid, prodMembers);
                for (const auto& fPat : filter.patterns) {
                    if (matcher.hasMatchInParticles(fPat, subState, prodMembers)) {
                        anyMatched = true;
                        break;
                    }
                }
            }
            if (filter.include && !anyMatched) return false;
            if (!filter.include && anyMatched) return false;
        }
        return true;
    };

    // NFN-10 / ETH-08..11 / ETH-13 / L2-08-02 / R2-CORE-11: Exact per-match Arrhenius rate
    // via local-neighborhood deltaG with per-step canonical neighborhood memoization and in-place
    // state mutation (falling back to full-complex extractLocalSubState for transport/nonlocal rules).
    struct VecU32Hash {
        std::size_t operator()(const std::vector<std::uint32_t>& v) const noexcept {
            std::size_t h = 14695981039346656037ULL;
            for (const std::uint32_t x : v) {
                h ^= x;
                h *= 1099511628211ULL;
            }
            return h;
        }
    };
    std::vector<double> stepEpValues;
    bool stepEpValuesReady = false;
    std::vector<std::uint32_t> arrVisitEpoch;
    std::vector<std::uint32_t> arrVisitLocalId;
    std::uint32_t arrCurrentEpoch = 0;
    std::vector<ParticleId> arrNeighbors;
    std::vector<std::size_t> arrDepths;
    // Precompute per-type site-has-states flags to avoid inner-loop vector empty() checks in Arrhenius key build.
    std::vector<std::vector<std::uint8_t>> typeSiteHasStates(model.molecule_types.size());
    for (const auto& mt : model.molecule_types) {
        if (mt.id >= typeSiteHasStates.size()) typeSiteHasStates.resize(static_cast<std::size_t>(mt.id) + 1);
        typeSiteHasStates[mt.id].resize(mt.sites.size(), 0);
        for (std::size_t s = 0; s < mt.sites.size(); ++s) {
            typeSiteHasStates[mt.id][s] = mt.sites[s].states.empty() ? 0 : 1;
        }
    }
    std::vector<std::uint32_t> arrKeyBuf;
    arrKeyBuf.reserve(128);
    // Flat contiguous-buffer open-addressed hash map for Arrhenius local-subgraph deltaG cache
    // (zero per-entry std::vector heap allocations and cache-friendly linear probing).
    struct FlatArrCache {
        enum : std::uint32_t { kEmpty = 0xFFFFFFFFu };
        std::vector<std::uint32_t> keyPool;
        std::vector<std::uint32_t> entryOff;
        std::vector<std::uint32_t> entryLen;
        std::vector<std::uint64_t> entryHash;
        std::vector<double> entryVal;
        std::vector<std::uint32_t> table;

        std::size_t size() const noexcept { return entryVal.size(); }
        void clear() {
            keyPool.clear();
            entryOff.clear();
            entryLen.clear();
            entryHash.clear();
            entryVal.clear();
            table.clear();
        }
        static std::uint64_t hashKey(const std::vector<std::uint32_t>& k) noexcept {
            std::uint64_t h = 14695981039346656037ULL;
            for (const std::uint32_t v : k) {
                h ^= v;
                h *= 1099511628211ULL;
            }
            return h;
        }
        bool find(const std::vector<std::uint32_t>& k, double& outVal, std::uint64_t& outHash) const noexcept {
            outHash = hashKey(k);
            if (table.empty()) return false;
            const std::size_t mask = table.size() - 1;
            const std::uint32_t kLen = static_cast<std::uint32_t>(k.size());
            const std::uint32_t* kData = k.data();
            const std::uint32_t* pool = keyPool.data();
            std::size_t pos = static_cast<std::size_t>(outHash) & mask;
            while (table[pos] != kEmpty) {
                const std::uint32_t eid = table[pos];
                if (entryHash[eid] == outHash && entryLen[eid] == kLen) {
                    const std::uint32_t off = entryOff[eid];
                    if (std::memcmp(pool + off, kData, kLen * sizeof(std::uint32_t)) == 0) {
                        outVal = entryVal[eid];
                        return true;
                    }
                }
                pos = (pos + 1) & mask;
            }
            return false;
        }
        void insert(const std::vector<std::uint32_t>& k, std::uint64_t h, double val) {
            if (table.empty() || (entryVal.size() + 1) * 2 >= table.size()) {
                const std::size_t newCap = table.empty() ? 256 : (table.size() * 2);
                table.assign(newCap, kEmpty);
                const std::size_t mask = newCap - 1;
                for (std::uint32_t eid = 0; eid < static_cast<std::uint32_t>(entryVal.size()); ++eid) {
                    std::size_t pos = static_cast<std::size_t>(entryHash[eid]) & mask;
                    while (table[pos] != kEmpty) pos = (pos + 1) & mask;
                    table[pos] = eid;
                }
            }
            const std::uint32_t eid = static_cast<std::uint32_t>(entryVal.size());
            const std::uint32_t off = static_cast<std::uint32_t>(keyPool.size());
            keyPool.insert(keyPool.end(), k.begin(), k.end());
            entryOff.push_back(off);
            entryLen.push_back(static_cast<std::uint32_t>(k.size()));
            entryHash.push_back(h);
            entryVal.push_back(val);
            const std::size_t mask = table.size() - 1;
            std::size_t pos = static_cast<std::size_t>(h) & mask;
            while (table[pos] != kEmpty) pos = (pos + 1) & mask;
            table[pos] = eid;
        }
    };
    FlatArrCache arrDeltaGCache;
    struct CompiledSimpleEnergyPattern {
        std::uint8_t kind{0}; // 1 = single-node, 2 = two-node single-bond
        const PatternIR::Node* n0{nullptr};
        const PatternIR::Node* n1{nullptr};
        std::uint16_t s0{0};
        std::uint16_t s1{0};
        std::uint64_t n0StateMask{0};
        std::uint64_t n1StateMask{0};
        double unitEnergy{0.0};
    };
    std::vector<CompiledSimpleEnergyPattern> compiledSimpleEnergyPatterns;
    bool allEnergyPatternsCompiledSimple = false;
    if (anyRuntimeArrhenius && allEnergyPatternsLocal && allEnergyPatternsStatic &&
        !preparedEnergyPatterns.empty()) {
        allEnergyPatternsCompiledSimple = true;
        compiledSimpleEnergyPatterns.reserve(preparedEnergyPatterns.size());
        auto buildStateMask = [](const PatternIR::Node& nd) -> std::uint64_t {
            std::uint64_t m = 0;
            for (const auto& c : nd.constraints) {
                if (c.kind == PatternIR::SiteConstraintKind::State ||
                    c.kind == PatternIR::SiteConstraintKind::StateSet) {
                    m |= (c.site < 63) ? (1ULL << c.site) : (1ULL << 63);
                }
            }
            return m;
        };
        for (const auto& pep : preparedEnergyPatterns) {
            if (pep.staticEnergy == 0.0) continue;
            const auto& pat = pep.pattern;
            bool ok = pat.aliases.empty() && pat.connected_to.empty() &&
                      pat.species_compartments.empty() && pat.interchangeable.empty();
            if (ok) {
                for (const auto& mc : pat.molecularity) {
                    if (mc.kind != MolecularityKind::SameComplex) { ok = false; break; }
                }
            }
            if (ok) {
                for (const auto& nd : pat.nodes) {
                    if (nd.molecule_type >= modelTypeHasDup.size() || modelTypeHasDup[nd.molecule_type]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && pat.nodes.size() == 1 && pat.bonds.empty()) {
                CompiledSimpleEnergyPattern cep;
                cep.kind = 1;
                cep.n0 = &pat.nodes[0];
                cep.n0StateMask = buildStateMask(pat.nodes[0]);
                cep.unitEnergy = pep.staticEnergy / pep.aut;
                compiledSimpleEnergyPatterns.push_back(cep);
            } else if (ok && pat.nodes.size() == 2 && pat.bonds.size() == 1 &&
                       pat.bonds[0].first != pat.bonds[0].second) {
                const auto& b = pat.bonds[0];
                CompiledSimpleEnergyPattern cep;
                cep.kind = 2;
                cep.n0 = &pat.nodes[0];
                cep.n1 = &pat.nodes[1];
                cep.s0 = static_cast<std::uint16_t>(b.first == 0 ? b.first_site : b.second_site);
                cep.s1 = static_cast<std::uint16_t>(b.first == 0 ? b.second_site : b.first_site);
                cep.n0StateMask = buildStateMask(pat.nodes[0]);
                cep.n1StateMask = buildStateMask(pat.nodes[1]);
                cep.unitEnergy = pep.staticEnergy / pep.aut;
                compiledSimpleEnergyPatterns.push_back(cep);
            } else {
                allEnergyPatternsCompiledSimple = false;
                compiledSimpleEnergyPatterns.clear();
                break;
            }
        }
    }
    struct ArrRateCacheSlot {
        std::uint64_t deltaGBits{0};
        double rate{0.0};
        bool valid{false};
    };
    std::vector<std::array<ArrRateCacheSlot, 64>> arrRuleExpCache;
    if (anyRuntimeArrhenius) {
        arrRuleExpCache.resize(model.expanded_rules.size());
    }
    auto localNodeMatchesWithStateOverride = [&](const PatternIR::Node& node,
                                                 std::uint32_t slot,
                                                 std::uint16_t ovSite,
                                                 std::int32_t ovVal) -> bool {
        if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) {
            return false;
        }
        if (node.constraints.empty()) return true;
        const std::size_t base = state.slotBase(slot);
        for (const auto& c : node.constraints) {
            const std::size_t off = base + c.site;
            switch (c.kind) {
                case PatternIR::SiteConstraintKind::State: {
                    const std::int32_t cur = (c.site == ovSite) ? ovVal : state.siteStateAtOffset(off);
                    if (cur != c.state) return false;
                    break;
                }
                case PatternIR::SiteConstraintKind::StateSet: {
                    const std::int32_t cur = (c.site == ovSite) ? ovVal : state.siteStateAtOffset(off);
                    if (std::find(c.states.begin(), c.states.end(), cur) == c.states.end())
                        return false;
                    break;
                }
                case PatternIR::SiteConstraintKind::Free:
                    if (state.boundAtOffset(off)) return false;
                    break;
                case PatternIR::SiteConstraintKind::Bound:
                    if (!state.boundAtOffset(off)) return false;
                    break;
            }
        }
        return true;
    };
    std::vector<std::uint32_t> arrRuleSingleList(model.expanded_rules.size(), IncrementalRuleIndex::kNone);
    std::vector<std::vector<double>> arrSlotRateCache;
    std::vector<std::vector<std::uint8_t>> arrSlotRateValid;
    std::vector<std::uint32_t> arrInvStamp;
    std::uint32_t arrInvEpoch = 0;
    std::vector<std::pair<std::uint32_t, std::size_t>> arrInvQueue;
    Embedding arrScratchEmb({ParticleId{}}, {TypeId{0}});
    bool anyArrSlotCached = false;

    // Per-slot radius-bounded / complex-epoch rate cache and exact local-observable tuple
    // cache for SingleNodePerMatch pure local function rules (e.g. lattice local functions).
    struct LocalTupleCacheSlot {
        std::array<std::uint64_t, 8> valBits{};
        double weight{0.0};
        std::uint8_t count{0};
    };
    struct LocalComplexCacheEntry {
        std::uint32_t epoch{0};
        double weight{0.0};
    };
    std::vector<std::uint8_t> localRuleCacheMode(model.expanded_rules.size(), 0); // 1=radius, 2=complex-epoch
    std::vector<std::size_t> localRuleRadius(model.expanded_rules.size(), 0);
    std::vector<std::vector<double>> localSlotRateCache;
    std::vector<std::vector<std::uint8_t>> localSlotRateValid;
    std::vector<std::vector<LocalComplexCacheEntry>> localComplexRateCache;
    std::vector<std::array<LocalTupleCacheSlot, 64>> localRuleTupleCache;
    bool anyLocalRadiusCached = false;
    bool anyLocalComplexCached = false;
    std::size_t maxLocalRuleRadius = 0;

    auto ensureStepEpValues = [&](std::unordered_map<ObservableId, double>& currentObservableValues) {
        if (stepEpValuesReady) return;
        stepEpValues.resize(preparedEnergyPatterns.size(), 0.0);
        for (std::size_t epi = 0; epi < preparedEnergyPatterns.size(); ++epi) {
            const auto& pep = preparedEnergyPatterns[epi];
            if (pep.isDynamic) {
                for (const auto depId : pep.compiledFunction->observableDependencies()) {
                    auto obsIt = currentObservableValues.find(depId);
                    if (obsIt == currentObservableValues.end()) {
                        const auto def = observableIdToDefIndex.find(depId);
                        if (def == observableIdToDefIndex.end())
                            refuse("unresolved observable dependency in energy pattern");
                        obsIt = currentObservableValues.emplace(
                            depId, evaluateObservable(observables[def->second])).first;
                    }
                    setObservableEnv(depId, obsIt->second);
                }
                stepEpValues[epi] = pep.compiledFunction->evaluate(functionEnvironment);
            } else {
                stepEpValues[epi] = pep.staticEnergy;
            }
        }
        stepEpValuesReady = true;
    };

    auto evaluateRuntimeArrheniusRate = [&](const ExpandedRuleIR& rule,
                                            std::size_t ruleIdx,
                                            const Embedding& match,
                                            std::unordered_map<ObservableId, double>& currentObservableValues,
                                            const std::map<std::size_t, std::size_t>* nodeRemap = nullptr) -> double {
        ensureStepEpValues(currentObservableValues);

        bool canUseLocalFast = allEnergyPatternsLocal && nodeRemap == nullptr &&
                               !rule.move_connected && !rule.species_level_transport &&
                               !rule.actions.empty();
        if (canUseLocalFast) {
            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::SetSiteState) {
                    if (action.target_node >= match.particles().size()) {
                        canUseLocalFast = false;
                        break;
                    }
                } else if (action.kind == ActionKind::Bind || action.kind == ActionKind::Unbind) {
                    if (action.target_node >= match.particles().size() ||
                        action.partner_node >= match.particles().size()) {
                        canUseLocalFast = false;
                        break;
                    }
                } else {
                    canUseLocalFast = false;
                    break;
                }
            }
        }

        double deltaG = 0.0;
        if (allEnergyPatternsCompiledSimple && canUseLocalFast &&
            rule.actions.size() == 1 && rule.actions[0].kind == ActionKind::SetSiteState) {
            const auto& act = rule.actions[0];
            const auto p = match.particle(act.target_node);
            const std::uint32_t slot = p.index;
            const TypeId pType = state.typeAtSlot(slot);
            const std::uint16_t actSite = match.mappedSite(act.target_node, act.site);
            const std::int32_t oldVal = state.siteStateAtSlot(slot, actSite);
            const std::int32_t newVal = act.value;
            if (oldVal != newVal) {
                const std::uint64_t siteBit = (actSite < 63) ? (1ULL << actSite) : (1ULL << 63);
                const bool anyBound = state.anySiteBoundAtSlot(slot);
                const std::size_t base = state.slotBase(slot);
                double gBeforeDelta = 0.0;
                double gAfterDelta = 0.0;
                for (const auto& cep : compiledSimpleEnergyPatterns) {
                    if (cep.kind == 1) {
                        if (cep.n0->molecule_type == pType && (cep.n0StateMask & siteBit) != 0) {
                            const bool b = localNodeMatchesKnownType(*cep.n0, slot);
                            const bool a = localNodeMatchesWithStateOverride(*cep.n0, slot, actSite, newVal);
                            if (b != a) {
                                if (b) gBeforeDelta += cep.unitEnergy;
                                else gAfterDelta += cep.unitEnergy;
                            }
                        }
                    } else if (anyBound) {
                        if (cep.n0->molecule_type == pType && (cep.n0StateMask & siteBit) != 0) {
                            const auto bi = state.bondAtOffset(base + cep.s0);
                            if (bi.particle.valid() && bi.particle.index != slot &&
                                bi.site == cep.s1 && state.alive(bi.particle) &&
                                state.typeAtSlot(bi.particle.index) == cep.n1->molecule_type) {
                                const bool b = localNodeMatchesKnownType(*cep.n0, slot);
                                const bool a = localNodeMatchesWithStateOverride(*cep.n0, slot, actSite, newVal);
                                if (b != a && localNodeMatchesKnownType(*cep.n1, bi.particle.index)) {
                                    if (b) gBeforeDelta += cep.unitEnergy;
                                    else gAfterDelta += cep.unitEnergy;
                                }
                            }
                        }
                        if (cep.n1->molecule_type == pType && (cep.n1StateMask & siteBit) != 0) {
                            const auto bi = state.bondAtOffset(base + cep.s1);
                            if (bi.particle.valid() && bi.particle.index != slot &&
                                bi.site == cep.s0 && state.alive(bi.particle) &&
                                state.typeAtSlot(bi.particle.index) == cep.n0->molecule_type) {
                                const bool b = localNodeMatchesKnownType(*cep.n1, slot);
                                const bool a = localNodeMatchesWithStateOverride(*cep.n1, slot, actSite, newVal);
                                if (b != a && localNodeMatchesKnownType(*cep.n0, bi.particle.index)) {
                                    if (b) gBeforeDelta += cep.unitEnergy;
                                    else gAfterDelta += cep.unitEnergy;
                                }
                            }
                        }
                    }
                }
                deltaG = gAfterDelta - gBeforeDelta;
            }
        } else if (canUseLocalFast) {
            const std::size_t cap = state.capacity();
            if (arrVisitEpoch.size() < cap) {
                arrVisitEpoch.resize(cap, 0);
                arrVisitLocalId.resize(cap, 0);
            }
            if (++arrCurrentEpoch == 0) {
                std::fill(arrVisitEpoch.begin(), arrVisitEpoch.end(), 0);
                arrCurrentEpoch = 1;
            }
            arrNeighbors.clear();
            arrDepths.clear();
            for (const auto& action : rule.actions) {
                auto addCenter = [&](PatternNodeId n) {
                    const auto p = match.particle(n);
                    if (arrVisitEpoch[p.index] != arrCurrentEpoch) {
                        arrVisitEpoch[p.index] = arrCurrentEpoch;
                        arrVisitLocalId[p.index] = static_cast<std::uint32_t>(arrNeighbors.size());
                        arrNeighbors.push_back(p);
                        arrDepths.push_back(0);
                    }
                };
                addCenter(action.target_node);
                if (action.kind == ActionKind::Bind || action.kind == ActionKind::Unbind) {
                    addCenter(action.partner_node);
                }
            }
            const std::size_t centerCount = arrNeighbors.size();
            for (std::size_t head = 0; head < arrNeighbors.size(); ++head) {
                const std::size_t d = arrDepths[head];
                if (d >= maxEnergyPatternRadius) continue;
                const auto cur = arrNeighbors[head];
                const std::uint32_t curSlot = cur.index;
                if (!state.anySiteBoundAtSlot(curSlot)) continue;
                const std::size_t siteCount = model.molecule_types[state.typeAtSlot(curSlot)].sites.size();
                const std::size_t base = state.slotBase(curSlot);
                for (std::size_t s = 0; s < siteCount; ++s) {
                    const auto bi = state.bondAtOffset(base + s);
                    if (!bi.particle.valid() || !state.alive(bi.particle) ||
                        arrVisitEpoch[bi.particle.index] == arrCurrentEpoch) continue;
                    arrVisitEpoch[bi.particle.index] = arrCurrentEpoch;
                    arrVisitLocalId[bi.particle.index] = static_cast<std::uint32_t>(arrNeighbors.size());
                    arrNeighbors.push_back(bi.particle);
                    arrDepths.push_back(d + 1);
                }
            }

            arrKeyBuf.clear();
            arrKeyBuf.push_back(static_cast<std::uint32_t>(arrNeighbors.size()));
            for (const auto p : arrNeighbors) {
                const std::uint32_t pSlot = p.index;
                const auto t = state.typeAtSlot(pSlot);
                const auto& hasSt = typeSiteHasStates[t];
                const std::size_t nS = hasSt.size();
                const std::size_t base = state.slotBase(pSlot);
                arrKeyBuf.push_back((t << 16) ^ state.compartmentAtSlot(pSlot));
                for (std::size_t s = 0; s < nS; ++s) {
                    const std::uint32_t stVal = hasSt[s]
                        ? static_cast<std::uint32_t>(state.siteStateAtOffset(base + s) + 1)
                        : 0u;
                    const auto b = state.bondAtOffset(base + s);
                    if (!b.particle.valid()) {
                        arrKeyBuf.push_back(stVal << 2);
                    } else if (arrVisitEpoch[b.particle.index] == arrCurrentEpoch) {
                        arrKeyBuf.push_back((stVal << 2) | 1u);
                        arrKeyBuf.push_back((arrVisitLocalId[b.particle.index] << 16) | b.site);
                    } else {
                        arrKeyBuf.push_back((stVal << 2) | 2u);
                    }
                }
            }
            for (const auto& action : rule.actions) {
                arrKeyBuf.push_back(static_cast<std::uint32_t>(action.kind));
                const auto p0 = match.particle(action.target_node);
                const auto s0 = match.mappedSite(action.target_node, action.site);
                arrKeyBuf.push_back(arrVisitLocalId[p0.index]);
                arrKeyBuf.push_back(s0);
                if (action.kind == ActionKind::SetSiteState) {
                    arrKeyBuf.push_back(static_cast<std::uint32_t>(action.value));
                } else {
                    const auto p1 = match.particle(action.partner_node);
                    const auto s1 = match.mappedSite(action.partner_node, action.partner_site);
                    arrKeyBuf.push_back(arrVisitLocalId[p1.index]);
                    arrKeyBuf.push_back(s1);
                }
            }

            std::uint64_t arrKeyHash = 0;
            if (!arrDeltaGCache.find(arrKeyBuf, deltaG, arrKeyHash)) {
                std::vector<std::size_t> relEpIndices;
                relEpIndices.reserve(preparedEnergyPatterns.size());
                for (std::size_t epi = 0; epi < preparedEnergyPatterns.size(); ++epi) {
                    if (stepEpValues[epi] == 0.0) continue;
                    const auto& pep = preparedEnergyPatterns[epi];
                    bool touchesCenterType = false;
                    for (std::size_t ci = 0; ci < centerCount; ++ci) {
                        if (pep.nodeTypes.count(state.type(arrNeighbors[ci])) != 0) {
                            touchesCenterType = true;
                            break;
                        }
                    }
                    if (touchesCenterType) relEpIndices.push_back(epi);
                }

                double gBefore = 0.0;
                for (const std::size_t epi : relEpIndices) {
                    const auto& pep = preparedEnergyPatterns[epi];
                    const auto cnt = matcher.enumerateInParticles(pep.pattern, state, arrNeighbors).size();
                    if (cnt > 0) gBefore += (static_cast<double>(cnt) / pep.aut) * stepEpValues[epi];
                }

                struct UndoAction {
                    ActionKind kind;
                    ParticleId p0{};
                    std::uint16_t s0{0};
                    ParticleId p1{};
                    std::uint16_t s1{0};
                    std::int32_t prevState{0};
                    bool didMutate{false};
                };
                std::vector<UndoAction> undos;
                undos.reserve(rule.actions.size());
                for (const auto& action : rule.actions) {
                    UndoAction u{};
                    u.kind = action.kind;
                    u.p0 = match.particle(action.target_node);
                    u.s0 = match.mappedSite(action.target_node, action.site);
                    if (action.kind == ActionKind::SetSiteState) {
                        u.prevState = state.siteState(u.p0, u.s0);
                        state.setSiteState(u.p0, u.s0, action.value);
                        u.didMutate = true;
                    } else if (action.kind == ActionKind::Bind) {
                        u.p1 = match.particle(action.partner_node);
                        u.s1 = match.mappedSite(action.partner_node, action.partner_site);
                        state.bind(u.p0, u.s0, u.p1, u.s1);
                        u.didMutate = true;
                    } else if (action.kind == ActionKind::Unbind) {
                        if (state.bound(u.p0, u.s0)) {
                            const auto b = state.bond(u.p0, u.s0);
                            u.p1 = b.particle;
                            u.s1 = b.site;
                            state.unbind(u.p0, u.s0);
                            u.didMutate = true;
                        }
                    }
                    undos.push_back(u);
                }

                double gAfter = 0.0;
                for (const std::size_t epi : relEpIndices) {
                    const auto& pep = preparedEnergyPatterns[epi];
                    const auto cnt = matcher.enumerateInParticles(pep.pattern, state, arrNeighbors).size();
                    if (cnt > 0) gAfter += (static_cast<double>(cnt) / pep.aut) * stepEpValues[epi];
                }

                for (auto it = undos.rbegin(); it != undos.rend(); ++it) {
                    if (!it->didMutate) continue;
                    if (it->kind == ActionKind::SetSiteState) {
                        state.setSiteState(it->p0, it->s0, it->prevState);
                    } else if (it->kind == ActionKind::Bind) {
                        state.unbind(it->p0, it->s0);
                    } else if (it->kind == ActionKind::Unbind) {
                        state.bind(it->p0, it->s0, it->p1, it->s1);
                    }
                }

                deltaG = gAfter - gBefore;
                arrDeltaGCache.insert(arrKeyBuf, arrKeyHash, deltaG);
            }
        } else {
            // Canonical full-complex memoization for non-local energy patterns (e.g. @PM:C(x), A04-11)
            // avoids re-cloning GenericGraphState for isomorphic complexes.
            bool hasFullKey = false;
            if (nodeRemap == nullptr && !match.particles().empty()) {
                const std::size_t cap = state.capacity();
                if (arrVisitEpoch.size() < cap) {
                    arrVisitEpoch.resize(cap, 0);
                    arrVisitLocalId.resize(cap, 0);
                }
                if (++arrCurrentEpoch == 0) {
                    std::fill(arrVisitEpoch.begin(), arrVisitEpoch.end(), 0);
                    arrCurrentEpoch = 1;
                }
                arrNeighbors.clear();
                bool withinCap = true;
                for (const auto p : match.particles()) {
                    if (arrVisitEpoch[p.index] != arrCurrentEpoch) {
                        arrVisitEpoch[p.index] = arrCurrentEpoch;
                        arrVisitLocalId[p.index] = static_cast<std::uint32_t>(arrNeighbors.size());
                        arrNeighbors.push_back(p);
                    }
                }
                for (std::size_t head = 0; head < arrNeighbors.size(); ++head) {
                    if (arrNeighbors.size() > 64) { withinCap = false; break; }
                    const auto cur = arrNeighbors[head];
                    const std::size_t siteCount = model.molecule_types.at(state.type(cur)).sites.size();
                    for (std::size_t s = 0; s < siteCount; ++s) {
                        const auto site = static_cast<std::uint16_t>(s);
                        if (!state.bound(cur, site)) continue;
                        const auto partner = state.bond(cur, site).particle;
                        if (!state.alive(partner) || arrVisitEpoch[partner.index] == arrCurrentEpoch) continue;
                        arrVisitEpoch[partner.index] = arrCurrentEpoch;
                        arrVisitLocalId[partner.index] = static_cast<std::uint32_t>(arrNeighbors.size());
                        arrNeighbors.push_back(partner);
                        if (arrNeighbors.size() > 64) { withinCap = false; break; }
                    }
                    if (!withinCap) break;
                }
                if (withinCap) {
                    arrKeyBuf.clear();
                    arrKeyBuf.push_back(0xFFFFFFFFu);
                    arrKeyBuf.push_back(static_cast<std::uint32_t>(ruleIdx));
                    arrKeyBuf.push_back(static_cast<std::uint32_t>(match.particles().size()));
                    for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
                        arrKeyBuf.push_back(arrVisitLocalId[match.particle(ni).index]);
                        if (match.hasSiteMaps() && ni < match.siteMaps().size()) {
                            arrKeyBuf.push_back(static_cast<std::uint32_t>(match.siteMaps()[ni].size()));
                            for (const auto sm : match.siteMaps()[ni]) arrKeyBuf.push_back(sm);
                        } else {
                            arrKeyBuf.push_back(0u);
                        }
                    }
                    arrKeyBuf.push_back(static_cast<std::uint32_t>(arrNeighbors.size()));
                    for (const auto p : arrNeighbors) {
                        const auto t = state.type(p);
                        const auto& mt = model.molecule_types.at(t);
                        arrKeyBuf.push_back(t);
                        arrKeyBuf.push_back(state.compartment(p));
                        for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                            const auto site = static_cast<std::uint16_t>(s);
                            arrKeyBuf.push_back(mt.sites[s].states.empty()
                                ? 0u
                                : static_cast<std::uint32_t>(state.siteState(p, site) + 1));
                            if (!state.bound(p, site)) {
                                arrKeyBuf.push_back(0u);
                            } else {
                                const auto b = state.bond(p, site);
                                arrKeyBuf.push_back(1u);
                                arrKeyBuf.push_back(arrVisitLocalId[b.particle.index]);
                                arrKeyBuf.push_back(b.site);
                            }
                        }
                    }
                    hasFullKey = true;
                }
            }
            std::uint64_t fullKeyHash = 0ull;
            if (hasFullKey && arrDeltaGCache.find(arrKeyBuf, deltaG, fullKeyHash)) {
            } else {
            GenericGraphState subState(model);
            MatchEmbedding subEmb;
            std::vector<ParticleId> beforeParticles;
            extractLocalSubState(match, subState, subEmb, beforeParticles);

            double gBefore = 0.0;
            for (std::size_t epi = 0; epi < preparedEnergyPatterns.size(); ++epi) {
                const auto& pep = preparedEnergyPatterns[epi];
                if (stepEpValues[epi] == 0.0) continue;
                const auto cnt = matcher.enumerateInParticles(pep.pattern, subState, beforeParticles).size();
                if (cnt > 0) gBefore += (static_cast<double>(cnt) / pep.aut) * stepEpValues[epi];
            }

            std::vector<std::pair<ParticleId, CompartmentId>> subBeforeComps;
            std::set<ParticleId> subExplicit;
            if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                subBeforeComps.reserve(match.particles().size());
                for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
                    const auto sp = subEmb.particle(ni);
                    subBeforeComps.emplace_back(sp, subState.compartment(sp));
                    subExplicit.insert(sp);
                }
            }
            std::vector<std::pair<CreatedMoleculeId, CompartmentId>> subInherited;
            if (nodeRemap == nullptr && !rule.created_compartment_inherit.empty()) {
                subInherited.reserve(rule.created_compartment_inherit.size());
                std::vector<ParticleId> inhBuf;
                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                    const auto cidIt = ruleCreatedIds[ruleIdx].find(createdNode);
                    if (cidIt != ruleCreatedIds[ruleIdx].end()) {
                        const auto resolved = resolveInheritedCompOn(
                            subState, rule, createdNode, donorNode,
                            [&](std::size_t idx) { return subEmb.particle(idx); },
                            match.particles().size(), inhBuf);
                        if (resolved) subInherited.emplace_back(cidIt->second, *resolved);
                    }
                }
            }
            if (nodeRemap != nullptr) {
                std::map<PatternNodeId, ParticleId> mixedCreated;
                if (!applyMixedActionsToSubState(rule, *nodeRemap, subState, subEmb, mixedCreated)) {
                    refuse("runtime Arrhenius action failed on mixed-lumped substate");
                }
            } else {
                const auto txRes = applyTransformation(compiled_transformations[ruleIdx], subEmb, subState);
                for (const auto& [cid, comp] : subInherited) {
                    const auto createdPid = txRes.created(cid);
                    if (subState.alive(createdPid)) subState.setCompartment(createdPid, comp);
                }
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::SetCompartment && action.target_node < match.particles().size()) {
                        const auto sp = subEmb.particle(action.target_node);
                        if (subState.alive(sp)) subState.setCompartment(sp, static_cast<CompartmentId>(action.value));
                    }
                }
            }
            if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                std::vector<ParticleId> subMembers;
                applySurfaceAndConnectedTransportOn(
                    subState, rule, subEmb, subBeforeComps, subExplicit, subMembers, nodeRemap);
            }
            const auto afterParticles = subState.liveParticles();
            double gAfter = 0.0;
            for (std::size_t epi = 0; epi < preparedEnergyPatterns.size(); ++epi) {
                const auto& pep = preparedEnergyPatterns[epi];
                if (stepEpValues[epi] == 0.0) continue;
                const auto cnt = matcher.enumerateInParticles(pep.pattern, subState, afterParticles).size();
                if (cnt > 0) gAfter += (static_cast<double>(cnt) / pep.aut) * stepEpValues[epi];
            }
            deltaG = gAfter - gBefore;
            if (hasFullKey) arrDeltaGCache.insert(arrKeyBuf, fullKeyHash, deltaG);
            }
        }

        std::uint64_t dgBits = 0;
        std::memcpy(&dgBits, &deltaG, sizeof(double));
        const std::size_t cacheSlot =
            static_cast<std::size_t>(dgBits ^ (dgBits >> 32) ^ (dgBits >> 17)) & 63u;
        auto& expSlot = arrRuleExpCache[ruleIdx][cacheSlot];
        if (expSlot.valid && expSlot.deltaGBits == dgBits) {
            return expSlot.rate;
        }
        const auto& info = rule.runtime_arrhenius;
        const double phiEff = info.reverse ? (1.0 - info.phi) : info.phi;
        const double exponent = info.ea + info.barrier + phiEff * deltaG +
                                (info.reverse ? phiEff * info.work : -phiEff * info.work);
        if (!std::isfinite(exponent)) refuse("runtime Arrhenius rate exponent is nonfinite");
        const double k = std::exp(-exponent);
        if (!std::isfinite(k) || k < 0.0) refuse("runtime Arrhenius rate is invalid");
        expSlot.deltaGBits = dgBits;
        expSlot.rate = k;
        expSlot.valid = true;
        return k;
    };

    // Helper: canonical MatchOnce key supporting per-pattern reactant_match_once (NFN-12 / L2-06-14).
    auto matchOnceKeyFor = [&](const ExpandedRuleIR& rule,
                               const std::vector<std::vector<std::size_t>>& interchangeable,
                               const std::vector<std::size_t>& offsets,
                               const Embedding& match,
                               const std::vector<bool>* patMatchOnceOverride = nullptr) -> std::vector<std::uint32_t> {
        std::vector<std::uint32_t> key;
        if (offsets.empty()) {
            if (!match.particles().empty()) key.push_back(state.complexId(match.particle(0)));
            return key;
        }
        auto isPatMatchOnce = [&](std::size_t pi) -> bool {
            if (patMatchOnceOverride != nullptr) {
                return pi < patMatchOnceOverride->size() ? (*patMatchOnceOverride)[pi] : rule.match_once;
            }
            return pi < rule.reactant_match_once.size() ? rule.reactant_match_once[pi] : rule.match_once;
        };
        auto findPatSlotForNode = [&](std::size_t nodeIdx) -> std::optional<std::size_t> {
            for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
                const std::size_t start = offsets[pi];
                const std::size_t end = (pi + 1 < offsets.size()) ? offsets[pi + 1] : match.particles().size();
                if (nodeIdx >= start && nodeIdx < end) return pi;
            }
            return std::nullopt;
        };
        auto sortInterchangeableComplexIds = [&](auto& getSlotVal, auto& setSlotVal, auto& slotEligible) {
            for (const auto& group : interchangeable) {
                std::vector<std::size_t> patSlots;
                for (const auto nodeIdx : group) {
                    if (const auto slot = findPatSlotForNode(nodeIdx)) {
                        if (slotEligible(*slot) &&
                            std::find(patSlots.begin(), patSlots.end(), *slot) == patSlots.end()) {
                            patSlots.push_back(*slot);
                        }
                    }
                }
                if (patSlots.size() > 1) {
                    std::sort(patSlots.begin(), patSlots.end());
                    std::vector<std::uint32_t> vals;
                    vals.reserve(patSlots.size());
                    for (const auto s : patSlots) vals.push_back(getSlotVal(s));
                    std::sort(vals.begin(), vals.end());
                    for (std::size_t k = 0; k < vals.size(); ++k) setSlotVal(patSlots[k], vals[k]);
                }
            }
        };
        bool allPatternsMatchOnce = true;
        for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
            if (!isPatMatchOnce(pi)) { allPatternsMatchOnce = false; break; }
        }
        if (allPatternsMatchOnce) {
            key.reserve(offsets.size());
            for (const auto off : offsets) {
                if (off < match.particles().size()) key.push_back(state.complexId(match.particle(off)));
            }
            // Sort interchangeable reactant pattern slots so swapped complex pairs deduplicate.
            auto slotEligible = [&](std::size_t s) { return s < key.size(); };
            auto getSlotVal = [&](std::size_t s) { return key[s]; };
            auto setSlotVal = [&](std::size_t s, std::uint32_t v) { key[s] = v; };
            sortInterchangeableComplexIds(getSlotVal, setSlotVal, slotEligible);
            return key;
        }
        // Per-pattern MatchOnce: collapse complexId ONLY on annotated patterns
        // (canonicalizing interchangeable MatchOnce complex slots); preserve exact
        // particle ID + site map on non-MatchOnce patterns.
        std::vector<std::optional<std::uint32_t>> patComplexIds(offsets.size());
        for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
            if (isPatMatchOnce(pi) && offsets[pi] < match.particles().size()) {
                patComplexIds[pi] = state.complexId(match.particle(offsets[pi]));
            }
        }
        {
            auto slotEligible = [&](std::size_t s) {
                return isPatMatchOnce(s) && patComplexIds[s].has_value();
            };
            auto getSlotVal = [&](std::size_t s) { return *patComplexIds[s]; };
            auto setSlotVal = [&](std::size_t s, std::uint32_t v) { patComplexIds[s] = v; };
            sortInterchangeableComplexIds(getSlotVal, setSlotVal, slotEligible);
        }
        for (std::size_t pi = 0; pi < offsets.size(); ++pi) {
            const std::size_t start = offsets[pi];
            const std::size_t end = (pi + 1 < offsets.size()) ? offsets[pi + 1] : match.particles().size();
            if (isPatMatchOnce(pi)) {
                key.push_back(0xFFFFFFFFu);
                if (patComplexIds[pi].has_value()) {
                    key.push_back(*patComplexIds[pi]);
                }
            } else {
                key.push_back(0xFFFFFFFEu);
                for (std::size_t ni = start; ni < end && ni < match.particles().size(); ++ni) {
                    key.push_back(match.particle(ni).index);
                    if (match.hasSiteMaps() && ni < match.siteMaps().size()) {
                        key.push_back(static_cast<std::uint32_t>(match.siteMaps()[ni].size()));
                        for (const auto s : match.siteMaps()[ni]) key.push_back(s);
                    }
                }
            }
        }
        return key;
    };

    // R1-NFNEXT-03 / NF-8: Precompute reaction-center nodes and sites per rule so
    // unmodified context molecules, context bonds, and unmodified duplicate sites
    // inside the same reactant pattern collapse deterministically to 1 per outcome.
    std::vector<std::vector<bool>> ruleRelevantNodes(model.expanded_rules.size());
    std::vector<std::vector<std::vector<std::uint16_t>>> ruleRelevantSites(model.expanded_rules.size());
    std::vector<bool> ruleNeedsUnmodDedup(model.expanded_rules.size(), false);
    for (std::size_t ri = 0; ri < model.expanded_rules.size(); ++ri) {
        const auto& rule = model.expanded_rules[ri];
        const std::size_t n = rule.pattern.nodes.size();
        auto center = computeRuleRelevantCenter(
            rule.pattern, rule.actions, rule.reactant_pattern_offsets,
            rule.local_observable_bindings, rule.created_compartment_inherit,
            rule.surface_transports);
        ruleRelevantNodes[ri] = std::move(center.relevantNodes);
        ruleRelevantSites[ri] = std::move(center.relevantSites);
        if (center.hasContextNode) {
            ruleNeedsUnmodDedup[ri] = true;
        }
        for (std::size_t u = 0; u < n; ++u) {
            if (!ruleRelevantNodes[ri][u]) continue;
            const auto& mt = model.molecule_types.at(rule.pattern.nodes[u].molecule_type);
            std::unordered_set<std::string> seenNames;
            bool hasDupNames = false;
            for (const auto& s : mt.sites) {
                if (!seenNames.insert(s.name).second) {
                    hasDupNames = true;
                    break;
                }
            }
            if (hasDupNames && ruleRelevantSites[ri][u].size() < mt.sites.size()) {
                ruleNeedsUnmodDedup[ri] = true;
            }
        }
    }

    struct RelDedupScratch {
        std::vector<std::uint32_t> flatKeys;
        std::vector<std::uint32_t> bucketHead;
        std::vector<std::uint32_t> entryNext;
        std::vector<std::uint32_t> entryOff;
        std::vector<std::uint32_t> entryLen;
        std::vector<std::uint64_t> entryHash;
    } relDedupScratch;
    auto deduplicateByRelevantSites = [&relDedupScratch](const std::vector<bool>& relNodes,
                                         const std::vector<std::vector<std::uint16_t>>& relSites,
                                         std::vector<Embedding>& rawMatches) {
        if (rawMatches.size() <= 1) return;
        const bool hasContextNode = std::any_of(
            relNodes.begin(), relNodes.end(), [](bool v) { return !v; });
        if (!hasContextNode && !rawMatches.front().hasSiteMaps()) return;

        // Open-addressed / chained flat-buffer hash dedup: zero per-match heap allocations.
        constexpr std::uint32_t kEmpty = std::numeric_limits<std::uint32_t>::max();
        std::size_t buckets = 16;
        while (buckets < rawMatches.size() * 2) buckets <<= 1;
        const std::size_t mask = buckets - 1;
        relDedupScratch.flatKeys.clear();
        relDedupScratch.bucketHead.assign(buckets, kEmpty);
        relDedupScratch.entryNext.clear();
        relDedupScratch.entryOff.clear();
        relDedupScratch.entryLen.clear();
        relDedupScratch.entryHash.clear();

        std::size_t write = 0;
        for (std::size_t mi = 0; mi < rawMatches.size(); ++mi) {
            auto& m = rawMatches[mi];
            const std::uint32_t off = static_cast<std::uint32_t>(relDedupScratch.flatKeys.size());
            std::uint64_t h = 14695981039346656037ULL;
            const auto& parts = m.particles();
            for (std::size_t u = 0; u < parts.size(); ++u) {
                if (u < relNodes.size() && !relNodes[u]) continue;
                const std::uint32_t v = parts[u].index;
                relDedupScratch.flatKeys.push_back(v);
                h ^= v;
                h *= 1099511628211ULL;
            }
            if (m.hasSiteMaps()) {
                const auto& smaps = m.siteMaps();
                for (std::size_t u = 0; u < relSites.size() && u < smaps.size(); ++u) {
                    if (u < relNodes.size() && !relNodes[u]) continue;
                    for (const auto rs : relSites[u]) {
                        if (rs < smaps[u].size()) {
                            const std::uint32_t sv = smaps[u][rs];
                            relDedupScratch.flatKeys.push_back(sv);
                            h ^= sv;
                            h *= 1099511628211ULL;
                        }
                    }
                }
            }
            const std::uint32_t len = static_cast<std::uint32_t>(relDedupScratch.flatKeys.size()) - off;
            const std::size_t b = static_cast<std::size_t>(h) & mask;
            bool dup = false;
            const std::uint32_t* keyData = relDedupScratch.flatKeys.data();
            for (std::uint32_t e = relDedupScratch.bucketHead[b]; e != kEmpty; e = relDedupScratch.entryNext[e]) {
                if (relDedupScratch.entryHash[e] == h && relDedupScratch.entryLen[e] == len) {
                    const std::uint32_t eOff = relDedupScratch.entryOff[e];
                    bool eq = true;
                    for (std::uint32_t k = 0; k < len; ++k) {
                        if (keyData[eOff + k] != keyData[off + k]) { eq = false; break; }
                    }
                    if (eq) { dup = true; break; }
                }
            }
            if (dup) {
                relDedupScratch.flatKeys.resize(off);
            } else {
                const std::uint32_t eid = static_cast<std::uint32_t>(relDedupScratch.entryOff.size());
                relDedupScratch.entryOff.push_back(off);
                relDedupScratch.entryLen.push_back(len);
                relDedupScratch.entryHash.push_back(h);
                relDedupScratch.entryNext.push_back(relDedupScratch.bucketHead[b]);
                relDedupScratch.bucketHead[b] = eid;
                if (write != mi) rawMatches[write] = std::move(m);
                ++write;
            }
        }
        rawMatches.resize(write);
    };

    const auto layout = RngLayout::exactSSA();
    // Precompute observable environment keys to avoid per-event string formatting.
    std::unordered_map<ObservableId, std::string> obsEnvNames;
    obsEnvNames.reserve(observableIdToDefIndex.size());
    for (const auto& [obsId, _] : observableIdToDefIndex) {
        obsEnvNames.emplace(obsId, "observable_" + std::to_string(obsId));
    }
    // Hoisted per-event scratch containers to eliminate per-event heap allocation churn.
    const std::size_t nExpandedRules = model.expanded_rules.size();
    std::vector<std::vector<Embedding>> matches;
    matches.reserve(nExpandedRules);
    std::vector<std::vector<double>> matchWeights(nExpandedRules);
    std::vector<double> rulePropensities(nExpandedRules, 0.0);
    std::vector<double> currentRates(nExpandedRules, 0.0);
    std::vector<double> populationFactors(nExpandedRules, 1.0);
    std::unordered_map<ObservableId, double> currentObservableValues;
    currentObservableValues.reserve(observables.size());
    IndependentMatchCount indepScratch;
    std::vector<NodeCandidatePool> rawPoolsScratch;
    struct DedupPool {
        std::vector<std::size_t> repRaw;
        std::vector<std::uint32_t> keys; // complexId or particle.index
        // Flat intrusive linked list per collapsed group (avoids per-group std::vector allocs).
        bool collapsed{false};
        std::vector<std::size_t> groupHead;
        std::vector<std::size_t> groupTail;
        std::vector<std::size_t> groupCount;
        std::vector<std::size_t> nextInGroup;
    };
    std::vector<DedupPool> dedupPoolsScratch;
    std::vector<std::uint32_t> factStamp;
    std::vector<std::size_t> factVal;
    std::vector<std::uint32_t> factTouched;
    std::uint32_t factEpoch = 0;
    auto nextFactEpoch = [&]() -> std::uint32_t {
        const std::size_t cap = state.capacity();
        if (factStamp.size() < cap) {
            factStamp.resize(cap, 0);
            factVal.resize(cap, 0);
        }
        if (++factEpoch == 0) {
            std::fill(factStamp.begin(), factStamp.end(), 0);
            factEpoch = 1;
        }
        return factEpoch;
    };

    // Identify observables evaluated dynamically on every event (rate functions, delays,
    // or dynamic energy expressions) so connected observable indexing is strictly demand-driven.
    std::vector<std::uint8_t> obsHot(observables.size(), 0);
    for (const auto& prep : preparedRates) {
        if (prep.isDynamic && prep.compiledFunction) {
            for (const auto depId : prep.compiledFunction->observableDependencies()) {
                const auto it = observableIdToDefIndex.find(depId);
                if (it != observableIdToDefIndex.end()) obsHot[it->second] = 1;
            }
        }
    }
    for (const auto idx : trackedDelayObsDefIndices) {
        if (idx < obsHot.size()) obsHot[idx] = 1;
    }
    for (const auto& pep : preparedEnergyPatterns) {
        if (pep.isDynamic && pep.compiledFunction) {
            for (const auto depId : pep.compiledFunction->observableDependencies()) {
                const auto it = observableIdToDefIndex.find(depId);
                if (it != observableIdToDefIndex.end()) obsHot[it->second] = 1;
            }
        }
    }

    // Register O(1) incremental lists for observables (single-node always; connected on demand).
    for (std::size_t oi = 0; oi < observables.size(); ++oi) {
        auto& obs = observables[oi];
        if (obs.kind != bng::compile::ObservableKind::Molecules) continue;
        for (auto& term : obs.terms) {
            if (isSimplePopulationObsTerm(term.pattern)) continue;
            const auto& pat = term.pattern;
            if (pat.nodes.size() == 1 && pat.bonds.empty() && pat.aliases.empty() &&
                pat.connected_to.empty() && pat.species_compartments.empty() &&
                pat.molecularity.empty() && pat.interchangeable.empty()) {
                term.incSingleListId = incIndex.registerSingleNode(pat, 0, nullptr);
            } else if (obsHot[oi] && pat.nodes.size() >= 2 && !pat.bonds.empty() &&
                       pat.aliases.empty() && pat.connected_to.empty() &&
                       pat.species_compartments.empty() && pat.interchangeable.empty()) {
                if (pat.nodes.size() == 2 && pat.bonds.size() == 1) {
                    const auto bid = incIndex.registerSimpleBond(pat);
                    if (bid != IncrementalRuleIndex::kNone) {
                        term.incBondListId = bid;
                        continue;
                    }
                }
                term.incConnListId = incIndex.registerConnectedPattern(pat, nullptr, nullptr);
            }
        }
    }

    // Precompute which (molecule_type, site) pairs can ever participate in a bond in the
    // initial state or any expanded rule. Used to prove statically that unbinding a bond
    // whose endpoint has no other bondable (or non-Free) sites is always a bridge cut.
    std::vector<std::vector<std::uint8_t>> siteCanBeBound(model.molecule_types.size());
    for (const auto& mt : model.molecule_types) {
        if (mt.id >= siteCanBeBound.size()) siteCanBeBound.resize(static_cast<std::size_t>(mt.id) + 1);
        siteCanBeBound[mt.id].assign(mt.sites.size(), 0);
    }
    for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(state.capacity()); ++slot) {
        if (!state.slotAlive(slot) || !state.anySiteBoundAtSlot(slot)) continue;
        const TypeId tid = state.typeAtSlot(slot);
        if (tid >= siteCanBeBound.size()) continue;
        const std::size_t base = state.slotBase(slot);
        for (std::uint16_t s = 0; s < static_cast<std::uint16_t>(siteCanBeBound[tid].size()); ++s) {
            if (state.boundAtOffset(base + s)) siteCanBeBound[tid][s] = 1;
        }
    }
    for (const auto& r : model.expanded_rules) {
        for (const auto& b : r.pattern.bonds) {
            if (b.first < r.pattern.nodes.size()) {
                const TypeId t = r.pattern.nodes[b.first].molecule_type;
                if (t < siteCanBeBound.size() && b.first_site < siteCanBeBound[t].size()) {
                    const auto& mt = model.molecule_types[t];
                    const auto& sname = mt.sites[b.first_site].name;
                    for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                        if (mt.sites[s].name == sname) siteCanBeBound[t][s] = 1;
                    }
                }
            }
            if (b.second < r.pattern.nodes.size()) {
                const TypeId t = r.pattern.nodes[b.second].molecule_type;
                if (t < siteCanBeBound.size() && b.second_site < siteCanBeBound[t].size()) {
                    const auto& mt = model.molecule_types[t];
                    const auto& sname = mt.sites[b.second_site].name;
                    for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                        if (mt.sites[s].name == sname) siteCanBeBound[t][s] = 1;
                    }
                }
            }
        }
        for (const auto& act : r.actions) {
            if (act.kind != ActionKind::Bind) continue;
            auto markNodeSite = [&](PatternNodeId nid, std::uint32_t siteIdx) {
                TypeId t = 0;
                bool found = false;
                if (nid < r.pattern.nodes.size()) {
                    t = r.pattern.nodes[nid].molecule_type;
                    found = true;
                } else {
                    for (const auto& ca : r.actions) {
                        if (ca.kind == ActionKind::Create && ca.target_node == nid) {
                            t = ca.molecule_type;
                            found = true;
                            break;
                        }
                    }
                }
                if (found && t < siteCanBeBound.size() && siteIdx < siteCanBeBound[t].size()) {
                    const auto& mt = model.molecule_types[t];
                    const auto& sname = mt.sites[siteIdx].name;
                    for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                        if (mt.sites[s].name == sname) siteCanBeBound[t][s] = 1;
                    }
                }
            };
            markNodeSite(act.target_node, act.site);
            markNodeSite(act.partner_node, act.partner_site);
        }
    }
    auto isComponentExternalDegreeZero = [&](const ExpandedRuleIR& rule,
                                             const SingleUnbindProdMolInfo& info,
                                             std::uint8_t targetComp) -> bool {
        const std::size_t nNodes = rule.pattern.nodes.size();
        for (std::size_t w = 0; w < nNodes; ++w) {
            if (info.comp[w] != targetComp) continue;
            const auto& node = rule.pattern.nodes[w];
            const TypeId t = node.molecule_type;
            if (t >= siteCanBeBound.size()) return false;
            const auto& mt = model.molecule_types[t];
            for (std::size_t i = 0; i < mt.sites.size(); ++i) {
                for (std::size_t j = i + 1; j < mt.sites.size(); ++j) {
                    if (mt.sites[i].name == mt.sites[j].name &&
                        (siteCanBeBound[t][i] || siteCanBeBound[t][j])) {
                        return false;
                    }
                }
            }
            for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                if (!siteCanBeBound[t][s]) continue;
                if ((w == info.u && s == info.su) || (w == info.v && s == info.sv)) continue;
                bool accounted = false;
                for (const auto& c : node.constraints) {
                    if (c.site == s && c.kind == PatternIR::SiteConstraintKind::Free) {
                        accounted = true;
                        break;
                    }
                }
                if (!accounted) {
                    for (const auto& b : rule.pattern.bonds) {
                        if ((b.first == w && b.first_site == s && b.second < nNodes &&
                             info.comp[b.second] == targetComp) ||
                            (b.second == w && b.second_site == s && b.first < nNodes &&
                             info.comp[b.first] == targetComp)) {
                            accounted = true;
                            break;
                        }
                    }
                }
                if (!accounted) return false;
            }
        }
        return true;
    };
    auto singleUnbindProdMolGuaranteed = [&](const ExpandedRuleIR& rule) -> bool {
        if (rule.product_molecularity.empty()) return true;
        const auto info = analyzeSingleUnbindProductMolecularity(rule);
        if (!info.applicable) return false;
        if (info.alwaysSatisfied) return true;
        if (!info.wantDifferent) return false;
        if (!modelCanFormCycle) return true;
        return isComponentExternalDegreeZero(rule, info, info.compU) ||
               isComponentExternalDegreeZero(rule, info, info.compV);
    };

    struct RuleIncPlan {
        enum class Kind : std::uint8_t {
            None = 0,
            SingleNodeIndep,
            TwoNodeIndep,
            TwoNodeSameComplex,
            SingleNodeFactored,
            TwoNodeFactoredUnbound,
            SimpleBond,
            ConnectedPattern,
            TwoCompIndep,
            SingleNodePerMatch
        };
        Kind kind{Kind::None};
        std::uint32_t list0{IncrementalRuleIndex::kNone};
        std::uint32_t list1{IncrementalRuleIndex::kNone};
        std::uint32_t bondList{IncrementalRuleIndex::kNone};
        std::uint32_t connList{IncrementalRuleIndex::kNone};
        bool comp0IsConn{false};
        bool comp1IsConn{false};
        bool disjointComplexes{false};
        bool disjointNodes{false};
        std::uint32_t complexPair{IncrementalRuleIndex::kNone};
        bool differentComplex{false};
        bool sameTypePair{false};
        bool interchangeablePair{false};
        bool collapse0{false};
        double extraVolFactor{1.0};
    };
    const bool trivialCompartments = model.compartments.size() <= 1;
    auto singleCompUnqualFactor = [&](const ExpandedRuleIR& rule) -> double {
        if (!rule.has_unqualified_compartments || rule.total_rate ||
            model.compartments.size() != 1 || rule.reactant_pattern_offsets.size() < 2) {
            return 1.0;
        }
        const auto& comp = model.compartments[0];
        if (!std::isfinite(comp.volume) || comp.volume <= 0.0) return 1.0;
        std::vector<bng::compile::ReactantCompartment> rcList(
            rule.reactant_pattern_offsets.size(),
            {comp.dimensions, comp.volume * numberPerQuantityUnit});
        return bng::compile::reactantUnitConversionFactor(rcList).value_or(1.0);
    };
    // Any SingleNodeList whose molecule type has zero bindable sites unconstrained-Free can never
    // contain bound particles, making DifferentComplex statically satisfied (zero overhead).
    auto nodeCanEverBeBound = [&](const PatternIR::Node& node) -> bool {
        if (node.molecule_type >= model.molecule_types.size() ||
            node.molecule_type >= siteCanBeBound.size()) return true;
        const auto& mt = model.molecule_types[node.molecule_type];
        const auto& bindable = siteCanBeBound[node.molecule_type];
        std::vector<std::uint8_t> siteFree(mt.sites.size(), 0);
        for (const auto& c : node.constraints) {
            if (c.kind == PatternIR::SiteConstraintKind::Free && c.site < mt.sites.size()) {
                siteFree[c.site] = 1;
            }
        }
        for (std::size_t s = 0; s < mt.sites.size(); ++s) {
            if (!bindable[s]) continue;
            const auto& sname = mt.sites[s].name;
            std::size_t totalWithName = 0;
            std::size_t freeWithName = 0;
            for (std::size_t j = 0; j < mt.sites.size(); ++j) {
                if (mt.sites[j].name == sname) {
                    ++totalWithName;
                    if (siteFree[j]) ++freeWithName;
                }
            }
            if (freeWithName < totalWithName) return true;
        }
        return false;
    };
    // Prove whether two non-dup PatternIR::Nodes can never match the same particle
    // (different types, distinct explicit compartments, or contradictory Free/Bound / State
    // constraints on the same site).
    auto nodesAreStaticallyDisjoint = [&](const PatternIR::Node& a, const PatternIR::Node& b,
                                          bool isDup) -> bool {
        if (a.molecule_type != b.molecule_type) return true;
        if (a.compartment.has_value() && b.compartment.has_value() &&
            *a.compartment != *b.compartment) {
            return true;
        }
        if (isDup) return false;
        for (const auto& ca : a.constraints) {
            for (const auto& cb : b.constraints) {
                if (ca.site != cb.site) continue;
                if ((ca.kind == PatternIR::SiteConstraintKind::Free &&
                     cb.kind == PatternIR::SiteConstraintKind::Bound) ||
                    (ca.kind == PatternIR::SiteConstraintKind::Bound &&
                     cb.kind == PatternIR::SiteConstraintKind::Free)) {
                    return true;
                }
                if (ca.kind == PatternIR::SiteConstraintKind::State &&
                    cb.kind == PatternIR::SiteConstraintKind::State &&
                    ca.state != cb.state) {
                    return true;
                }
                if (ca.kind == PatternIR::SiteConstraintKind::State &&
                    cb.kind == PatternIR::SiteConstraintKind::StateSet &&
                    std::find(cb.states.begin(), cb.states.end(), ca.state) == cb.states.end()) {
                    return true;
                }
                if (cb.kind == PatternIR::SiteConstraintKind::State &&
                    ca.kind == PatternIR::SiteConstraintKind::StateSet &&
                    std::find(ca.states.begin(), ca.states.end(), cb.state) == ca.states.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    std::vector<RuleIncPlan> ruleIncPlans(nExpandedRules);
    std::vector<std::uint32_t> ruleFallbackConnList(nExpandedRules, IncrementalRuleIndex::kNone);
    for (std::size_t index = 0; index < nExpandedRules; ++index) {
        const auto& rule = model.expanded_rules[index];
        if (populationOnlyReactants(rule) || mixedLumped[index].enabled) continue;
        const bool hasLocalFuncs = !rule.local_observable_bindings.empty();
        const bool populationMap = rule.annotations.count("bng.population_map_index") != 0;
        bool hasHierarchyCheckedTransport =
            !model.compartments.empty() && !rule.surface_transports.empty();
        if (!model.compartments.empty() && !hasHierarchyCheckedTransport) {
            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::SetCompartment &&
                    action.target_node < rule.pattern.nodes.size()) {
                    hasHierarchyCheckedTransport = true;
                    break;
                }
            }
        }
        auto relPtrFor = [&](std::size_t ni) -> const std::vector<std::uint16_t>* {
            return (ruleNeedsUnmodDedup[index] && ni < ruleRelevantSites[index].size())
                ? &ruleRelevantSites[index][ni]
                : nullptr;
        };

        const std::size_t nNodes = rule.pattern.nodes.size();
        const bool canUseIndep =
            !populationMap && !rule.match_once && rule.filters.empty() &&
            rule.product_molecularity.empty() &&
            (!rule.has_unqualified_compartments || trivialCompartments) &&
            rule.destroy_complex_patterns.empty() && !hasLocalFuncs &&
            !rule.runtime_arrhenius.enabled && !hasHierarchyCheckedTransport &&
            nNodes >= 1 && nNodes <= 2 &&
            (trivialCompartments || nNodes <= 1) &&
            rule.pattern.bonds.empty() && rule.pattern.aliases.empty() &&
            rule.pattern.connected_to.empty() && rule.pattern.species_compartments.empty();
        bool allMolDiff = true;
        bool allMolSame = !rule.pattern.molecularity.empty();
        for (const auto& mc : rule.pattern.molecularity) {
            if (mc.kind != MolecularityKind::DifferentComplex) allMolDiff = false;
            if (mc.kind != MolecularityKind::SameComplex) allMolSame = false;
        }
        if (canUseIndep && allMolDiff) {
            if (nNodes == 1 && rule.pattern.interchangeable.empty()) {
                const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
                if (l0 != IncrementalRuleIndex::kNone) {
                    ruleIncPlans[index].kind = RuleIncPlan::Kind::SingleNodeIndep;
                    ruleIncPlans[index].list0 = l0;
                    ruleIncPlans[index].extraVolFactor = singleCompUnqualFactor(rule);
                    continue;
                }
            } else if (nNodes == 2) {
                const bool hasInter = !rule.pattern.interchangeable.empty();
                bool interOk = !hasInter;
                if (hasInter && rule.pattern.interchangeable.size() == 1 &&
                    rule.pattern.interchangeable[0].size() == 2) {
                    const auto a = rule.pattern.interchangeable[0][0];
                    const auto b = rule.pattern.interchangeable[0][1];
                    interOk = (a == 0 && b == 1) || (a == 1 && b == 0);
                }
                if (interOk) {
                    const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
                    const auto l1 = hasInter ? l0 : incIndex.registerSingleNode(rule.pattern, 1, relPtrFor(1));
                    if (l0 != IncrementalRuleIndex::kNone && l1 != IncrementalRuleIndex::kNone) {
                        auto& p = ruleIncPlans[index];
                        p.kind = RuleIncPlan::Kind::TwoNodeIndep;
                        p.list0 = l0;
                        p.list1 = l1;
                        const bool canBothBound = nodeCanEverBeBound(rule.pattern.nodes[0]) &&
                                                  nodeCanEverBeBound(rule.pattern.nodes[1]);
                        p.differentComplex = !rule.pattern.molecularity.empty() && canBothBound;
                        p.sameTypePair = (rule.pattern.nodes[0].molecule_type ==
                                          rule.pattern.nodes[1].molecule_type);
                        p.interchangeablePair = hasInter;
                        p.disjointNodes = p.sameTypePair && !hasInter &&
                            nodesAreStaticallyDisjoint(
                                rule.pattern.nodes[0], rule.pattern.nodes[1],
                                incIndex.singleList(l0).isDupSites());
                        p.extraVolFactor = singleCompUnqualFactor(rule);
                        if (p.differentComplex &&
                            (!p.sameTypePair || p.disjointNodes ||
                             (p.interchangeablePair && !incIndex.singleList(l0).isDupSites()))) {
                            p.complexPair = incIndex.registerComplexPair(l0, l1, false);
                        }
                        continue;
                    }
                }
            }
        }
        if (canUseIndep && allMolSame && nNodes == 2 && rule.pattern.interchangeable.empty() &&
            rule.pattern.nodes[0].molecule_type != rule.pattern.nodes[1].molecule_type) {
            const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
            const auto l1 = incIndex.registerSingleNode(rule.pattern, 1, relPtrFor(1));
            if (l0 != IncrementalRuleIndex::kNone && l1 != IncrementalRuleIndex::kNone) {
                auto& p = ruleIncPlans[index];
                p.kind = RuleIncPlan::Kind::TwoNodeSameComplex;
                p.list0 = l0;
                p.list1 = l1;
                p.complexPair = incIndex.registerComplexPair(l0, l1, true);
                p.extraVolFactor = singleCompUnqualFactor(rule);
                continue;
            }
        }

        // 1-node or distinct-type unbound 2-node factored disconnected (e.g. DestroyComplex / MatchOnce).
        bool prodMolTrivial = rule.product_molecularity.empty();
        if (!prodMolTrivial) {
            bool modifiesConn = false;
            for (const auto& act : rule.actions) {
                if (act.kind == ActionKind::Bind || act.kind == ActionKind::Unbind ||
                    act.kind == ActionKind::Destroy || act.kind == ActionKind::DestroyComplex) {
                    modifiesConn = true;
                    break;
                }
            }
            if (!modifiesConn) {
                prodMolTrivial = true;
                for (const auto& pmc : rule.product_molecularity) {
                    if (pmc.kind != MolecularityKind::DifferentComplex) { prodMolTrivial = false; break; }
                    bool inReact = false;
                    for (const auto& rmc : rule.pattern.molecularity) {
                        if (rmc.kind == MolecularityKind::DifferentComplex &&
                            ((rmc.left == pmc.left && rmc.right == pmc.right) ||
                             (rmc.left == pmc.right && rmc.right == pmc.left))) {
                            inReact = true;
                            break;
                        }
                    }
                    if (!inReact) { prodMolTrivial = false; break; }
                }
            }
        }
        if (!populationMap && !hasLocalFuncs && rule.filters.empty() &&
            !hasHierarchyCheckedTransport && prodMolTrivial && allMolDiff &&
            !rule.runtime_arrhenius.enabled && rule.reactant_pattern_offsets.size() == nNodes &&
            rule.pattern.bonds.empty() && rule.pattern.aliases.empty() &&
            rule.pattern.connected_to.empty() && rule.pattern.species_compartments.empty() &&
            rule.pattern.interchangeable.empty()) {
            if (nNodes == 1) {
                const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
                if (l0 != IncrementalRuleIndex::kNone) {
                    auto& p = ruleIncPlans[index];
                    p.kind = RuleIncPlan::Kind::SingleNodeFactored;
                    p.list0 = l0;
                    p.collapse0 = rule.match_once || !rule.destroy_complex_patterns.empty();
                    continue;
                }
            } else if (nNodes == 2 && trivialCompartments &&
                       (!rule.has_unqualified_compartments || trivialCompartments) &&
                       rule.pattern.nodes[0].molecule_type != rule.pattern.nodes[1].molecule_type) {
                const bool hasDiff = !rule.pattern.molecularity.empty();
                const bool anyCollapse = rule.match_once || !rule.destroy_complex_patterns.empty();
                if (hasDiff || !anyCollapse) {
                    const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
                    const auto l1 = incIndex.registerSingleNode(rule.pattern, 1, relPtrFor(1));
                    if (l0 != IncrementalRuleIndex::kNone && l1 != IncrementalRuleIndex::kNone) {
                        auto& p = ruleIncPlans[index];
                        p.kind = RuleIncPlan::Kind::TwoNodeFactoredUnbound;
                        p.list0 = l0;
                        p.list1 = l1;
                        p.differentComplex = hasDiff;
                        p.extraVolFactor = singleCompUnqualFactor(rule);
                        continue;
                    }
                }
            }
        }

        // Simple 2-node 1-bond rules (unbinding, intra-dimer phos, etc.).
        const bool simpleBondBothRelevant =
            nNodes == 2 && rule.pattern.bonds.size() == 1 &&
            ruleRelevantNodes[index].size() == 2 &&
            ruleRelevantNodes[index][0] && ruleRelevantNodes[index][1] &&
            std::binary_search(
                ruleRelevantSites[index][rule.pattern.bonds[0].first].begin(),
                ruleRelevantSites[index][rule.pattern.bonds[0].first].end(),
                static_cast<std::uint16_t>(rule.pattern.bonds[0].first_site)) &&
            std::binary_search(
                ruleRelevantSites[index][rule.pattern.bonds[0].second].begin(),
                ruleRelevantSites[index][rule.pattern.bonds[0].second].end(),
                static_cast<std::uint16_t>(rule.pattern.bonds[0].second_site));
        if (!populationMap && !rule.match_once && rule.filters.empty() &&
            (!rule.has_unqualified_compartments || trivialCompartments) &&
            rule.destroy_complex_patterns.empty() &&
            !hasLocalFuncs && !rule.runtime_arrhenius.enabled &&
            !hasHierarchyCheckedTransport && trivialCompartments &&
            simpleBondBothRelevant) {
            if (singleUnbindProdMolGuaranteed(rule)) {
                const auto blId = incIndex.registerSimpleBond(rule.pattern);
                if (blId != IncrementalRuleIndex::kNone) {
                    ruleIncPlans[index].kind = RuleIncPlan::Kind::SimpleBond;
                    ruleIncPlans[index].bondList = blId;
                    continue;
                }
            }
        }

        // General k-node connected bond patterns (k >= 2, including multi-mentioned dup-site
        // bonds like TLBR/TLMR and 3-5 node signaling complexes like FceRI / ANx).
        if (!populationMap && !rule.match_once && rule.filters.empty() &&
            (!rule.has_unqualified_compartments || trivialCompartments) &&
            rule.destroy_complex_patterns.empty() &&
            !hasLocalFuncs && !rule.runtime_arrhenius.enabled &&
            !hasHierarchyCheckedTransport && trivialCompartments &&
            nNodes >= 2 && !rule.pattern.bonds.empty()) {
            if (singleUnbindProdMolGuaranteed(rule)) {
                const std::vector<bool>* rnPtr =
                    ruleNeedsUnmodDedup[index] ? &ruleRelevantNodes[index] : nullptr;
                const std::vector<std::vector<std::uint16_t>>* rsPtr =
                    ruleNeedsUnmodDedup[index] ? &ruleRelevantSites[index] : nullptr;
                const auto clId = incIndex.registerConnectedPattern(rule.pattern, rnPtr, rsPtr);
                if (clId != IncrementalRuleIndex::kNone) {
                    ruleIncPlans[index].kind = RuleIncPlan::Kind::ConnectedPattern;
                    ruleIncPlans[index].connList = clId;
                    continue;
                }
            }
        }

        // Two-component disconnected rule where at least one component is a connected
        // multi-node pattern (e.g., two multi-molecule signaling complexes binding).
        if (!populationMap && !rule.match_once && rule.filters.empty() &&
            rule.product_molecularity.empty() &&
            (!rule.has_unqualified_compartments || trivialCompartments) &&
            rule.destroy_complex_patterns.empty() &&
            !hasLocalFuncs && !rule.runtime_arrhenius.enabled &&
            !hasHierarchyCheckedTransport && trivialCompartments &&
            rule.reactant_pattern_offsets.size() == 2 &&
            rule.pattern.aliases.empty() && rule.pattern.connected_to.empty() &&
            rule.pattern.species_compartments.empty() && rule.pattern.interchangeable.empty()) {
            const std::size_t off1 = rule.reactant_pattern_offsets[1];
            const std::size_t k0 = off1;
            const std::size_t k1 = nNodes - off1;
            if (k0 >= 1 && k1 >= 1 && (k0 >= 2 || k1 >= 2)) {
                bool crossBond = false;
                for (const auto& b : rule.pattern.bonds) {
                    if ((b.first < off1) != (b.second < off1)) { crossBond = true; break; }
                }
                bool crossDiff = false;
                bool molOk = true;
                for (const auto& mc : rule.pattern.molecularity) {
                    const bool leftIn0 = (mc.left < off1);
                    const bool rightIn0 = (mc.right < off1);
                    if (leftIn0 != rightIn0) {
                        if (mc.kind == MolecularityKind::DifferentComplex) crossDiff = true;
                        else { molOk = false; break; }
                    } else if (mc.kind != MolecularityKind::SameComplex) {
                        molOk = false;
                        break;
                    }
                }
                if (!crossBond && crossDiff && molOk) {
                    PatternIR pat0, pat1;
                    for (std::size_t u = 0; u < k0; ++u) pat0.nodes.push_back(rule.pattern.nodes[u]);
                    for (std::size_t u = 0; u < k1; ++u) pat1.nodes.push_back(rule.pattern.nodes[off1 + u]);
                    for (const auto& b : rule.pattern.bonds) {
                        if (b.first < off1) {
                            pat0.bonds.push_back(b);
                        } else {
                            auto shifted = b;
                            shifted.first -= off1;
                            shifted.second -= off1;
                            pat1.bonds.push_back(shifted);
                        }
                    }
                    bool relOk = true;
                    std::vector<bool> rn0, rn1;
                    std::vector<std::vector<std::uint16_t>> rs0, rs1;
                    if (ruleNeedsUnmodDedup[index]) {
                        bool anyRel0 = false, anyRel1 = false;
                        rn0.resize(k0, true);
                        rs0.resize(k0);
                        for (std::size_t u = 0; u < k0; ++u) {
                            if (u < ruleRelevantNodes[index].size()) rn0[u] = ruleRelevantNodes[index][u];
                            if (u < ruleRelevantSites[index].size()) rs0[u] = ruleRelevantSites[index][u];
                            if (rn0[u]) anyRel0 = true;
                        }
                        rn1.resize(k1, true);
                        rs1.resize(k1);
                        for (std::size_t u = 0; u < k1; ++u) {
                            const std::size_t g = off1 + u;
                            if (g < ruleRelevantNodes[index].size()) rn1[u] = ruleRelevantNodes[index][g];
                            if (g < ruleRelevantSites[index].size()) rs1[u] = ruleRelevantSites[index][g];
                            if (rn1[u]) anyRel1 = true;
                        }
                        if (!anyRel0 || !anyRel1) relOk = false;
                    }
                    if (relOk) {
                        const std::uint32_t id0 = (k0 == 1)
                            ? incIndex.registerSingleNode(pat0, 0, ruleNeedsUnmodDedup[index] ? &rs0[0] : nullptr)
                            : incIndex.registerConnectedPattern(
                                  pat0,
                                  ruleNeedsUnmodDedup[index] ? &rn0 : nullptr,
                                  ruleNeedsUnmodDedup[index] ? &rs0 : nullptr);
                        const std::uint32_t id1 = (k1 == 1)
                            ? incIndex.registerSingleNode(pat1, 0, ruleNeedsUnmodDedup[index] ? &rs1[0] : nullptr)
                            : incIndex.registerConnectedPattern(
                                  pat1,
                                  ruleNeedsUnmodDedup[index] ? &rn1 : nullptr,
                                  ruleNeedsUnmodDedup[index] ? &rs1 : nullptr);
                        if (id0 != IncrementalRuleIndex::kNone && id1 != IncrementalRuleIndex::kNone) {
                            auto& p = ruleIncPlans[index];
                            p.kind = RuleIncPlan::Kind::TwoCompIndep;
                            p.list0 = id0;
                            p.list1 = id1;
                            p.comp0IsConn = (k0 >= 2);
                            p.comp1IsConn = (k1 >= 2);
                            p.differentComplex = true;
                            const bool closed0 = p.comp0IsConn
                                ? incIndex.connectedList(id0).isClosedComplex()
                                : incIndex.singleList(id0).allSitesFree();
                            const bool closed1 = p.comp1IsConn
                                ? incIndex.connectedList(id1).isClosedComplex()
                                : incIndex.singleList(id1).allSitesFree();
                            if (closed0 || closed1) {
                                bool typesOverlap = false;
                                for (const auto& nd0 : pat0.nodes) {
                                    for (const auto& nd1 : pat1.nodes) {
                                        if (nd0.molecule_type == nd1.molecule_type) {
                                            typesOverlap = true;
                                            break;
                                        }
                                    }
                                    if (typesOverlap) break;
                                }
                                p.disjointComplexes = !typesOverlap;
                            }
                            p.extraVolFactor = singleCompUnqualFactor(rule);
                            continue;
                        }
                    }
                }
            }
        }

        // 1-node non-dup local function per-match rate rules (e.g. lattice local functions).
        // (1-node static local Arrhenius rules are handled below by arrRuleSingleList + per-slot cache.)
        if (!populationMap && !rule.match_once && rule.filters.empty() &&
            rule.product_molecularity.empty() && !rule.has_unqualified_compartments &&
            rule.destroy_complex_patterns.empty() && !hasHierarchyCheckedTransport &&
            !rule.total_rate && hasLocalFuncs && !rule.runtime_arrhenius.enabled &&
            nNodes == 1 && rule.pattern.bonds.empty() && rule.pattern.aliases.empty() &&
            rule.pattern.connected_to.empty() && rule.pattern.species_compartments.empty() &&
            rule.pattern.interchangeable.empty() && rule.pattern.molecularity.empty() &&
            rule.pattern.nodes[0].molecule_type < modelTypeHasDup.size() &&
            !modelTypeHasDup[rule.pattern.nodes[0].molecule_type]) {
            const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, nullptr);
            if (l0 != IncrementalRuleIndex::kNone) {
                ruleIncPlans[index].kind = RuleIncPlan::Kind::SingleNodePerMatch;
                ruleIncPlans[index].list0 = l0;
                const auto& prep = preparedRates[index];
                if (prep.isDynamic && !hasExpressionDelays &&
                    prep.compiledFunction->observableDependencies().empty() &&
                    !rule.local_observable_bindings.empty()) {
                    bool allMolScope = true;
                    bool allCompScope = true;
                    bool radiusBounded = true;
                    std::size_t ruleRad = 0;
                    for (const auto& lb : rule.local_observable_bindings) {
                        if (lb.reactant_node != 0 || lb.observable_index >= observables.size()) {
                            allMolScope = false;
                            allCompScope = false;
                            break;
                        }
                        if (lb.molecule_scope) {
                            allCompScope = false;
                            const auto& obsDef = observables[lb.observable_index];
                            for (const auto& term : obsDef.terms) {
                                const auto& pat = term.pattern;
                                const std::size_t pn = pat.nodes.size();
                                bool conn = pn > 0 && pat.species_compartments.empty() &&
                                            pat.aliases.empty() && pat.connected_to.empty();
                                if (conn) {
                                    for (const auto& mc : pat.molecularity) {
                                        if (mc.kind != MolecularityKind::SameComplex) { conn = false; break; }
                                    }
                                }
                                if (conn && pn > 1) {
                                    std::vector<std::vector<std::size_t>> adj(pn);
                                    for (const auto& b : pat.bonds) {
                                        if (b.first < pn && b.second < pn) {
                                            adj[b.first].push_back(b.second);
                                            adj[b.second].push_back(b.first);
                                        }
                                    }
                                    std::vector<std::uint8_t> vis(pn, 0);
                                    std::vector<std::size_t> q{0};
                                    vis[0] = 1;
                                    for (std::size_t h = 0; h < q.size(); ++h) {
                                        for (const auto nb : adj[q[h]]) {
                                            if (!vis[nb]) { vis[nb] = 1; q.push_back(nb); }
                                        }
                                    }
                                    conn = (q.size() == pn);
                                }
                                if (!conn) {
                                    radiusBounded = false;
                                    break;
                                }
                                ruleRad = std::max(ruleRad, pn - 1);
                            }
                        } else {
                            allMolScope = false;
                        }
                    }
                    if (allMolScope && radiusBounded) {
                        localRuleCacheMode[index] = 1;
                        localRuleRadius[index] = ruleRad;
                        anyLocalRadiusCached = true;
                        maxLocalRuleRadius = std::max(maxLocalRuleRadius, ruleRad);
                    } else if (allCompScope) {
                        localRuleCacheMode[index] = 2;
                        anyLocalComplexCached = true;
                    }
                }
                continue;
            }
        }

        // Incremental SingleNodeList + per-slot cached local Arrhenius rates for 1-node
        // static-energy rules (e.g. Ising spin lattices), invalidated only within radius maxEnergyPatternRadius.
        if (allEnergyPatternsLocal && allEnergyPatternsStatic &&
            !populationMap && !rule.match_once && rule.filters.empty() &&
            !rule.has_unqualified_compartments && rule.destroy_complex_patterns.empty() &&
            !hasLocalFuncs && rule.runtime_arrhenius.enabled && !rule.total_rate &&
            !hasHierarchyCheckedTransport && nNodes == 1 &&
            rule.pattern.bonds.empty() && rule.pattern.aliases.empty() &&
            rule.pattern.connected_to.empty() && rule.pattern.species_compartments.empty() &&
            rule.pattern.interchangeable.empty() && rule.pattern.molecularity.empty() &&
            !rule.move_connected && !rule.species_level_transport && !rule.actions.empty() &&
            std::all_of(rule.actions.begin(), rule.actions.end(), [](const ActionIR& a) {
                return a.kind == ActionKind::SetSiteState && a.target_node == 0;
            })) {
            const auto l0 = incIndex.registerSingleNode(rule.pattern, 0, relPtrFor(0));
            if (l0 != IncrementalRuleIndex::kNone && !incIndex.singleList(l0).isDupSites()) {
                arrRuleSingleList[index] = l0;
                anyArrSlotCached = true;
                continue;
            }
        }

        // Incremental ConnectedPatternList backing for general connected fallback rules
        // (e.g. multi-node scoped-observable rules or cyclic product-molecularity rules).
        if (nNodes >= 2 && !rule.pattern.bonds.empty()) {
            const std::vector<bool>* rnPtr =
                ruleNeedsUnmodDedup[index] ? &ruleRelevantNodes[index] : nullptr;
            const std::vector<std::vector<std::uint16_t>>* rsPtr =
                ruleNeedsUnmodDedup[index] ? &ruleRelevantSites[index] : nullptr;
            ruleFallbackConnList[index] = incIndex.registerConnectedPattern(rule.pattern, rnPtr, rsPtr);
        }
    }
    if (anyArrSlotCached) {
        arrSlotRateCache.resize(nExpandedRules);
        arrSlotRateValid.resize(nExpandedRules);
    }
    if (anyLocalRadiusCached) {
        localSlotRateCache.resize(nExpandedRules);
        localSlotRateValid.resize(nExpandedRules);
    }
    if (anyLocalComplexCached) {
        localComplexRateCache.resize(nExpandedRules);
        state.enableComplexEpochTracking(true);
    }
    if (anyLocalRadiusCached || anyLocalComplexCached) {
        localRuleTupleCache.resize(nExpandedRules);
    }

    // Disable bound-subset tracking on SingleNodeLists never queried for boundParticles().
    {
        std::vector<std::uint8_t> needsBound(incIndex.singleListCount(), 0);
        for (std::size_t index = 0; index < nExpandedRules; ++index) {
            const auto& p = ruleIncPlans[index];
            if ((p.kind == RuleIncPlan::Kind::TwoNodeIndep && p.differentComplex) ||
                p.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
                if (p.list0 < needsBound.size()) needsBound[p.list0] = 1;
                if (p.list1 < needsBound.size()) needsBound[p.list1] = 1;
            } else if (p.kind == RuleIncPlan::Kind::SingleNodeFactored && p.collapse0) {
                if (p.list0 < needsBound.size()) needsBound[p.list0] = 1;
            } else if (p.kind == RuleIncPlan::Kind::TwoNodeFactoredUnbound) {
                if (p.list0 < needsBound.size()) needsBound[p.list0] = 1;
                if (p.list1 < needsBound.size()) needsBound[p.list1] = 1;
            } else if (p.kind == RuleIncPlan::Kind::TwoCompIndep) {
                if (!p.comp0IsConn && p.list0 < needsBound.size()) needsBound[p.list0] = 1;
                if (!p.comp1IsConn && p.list1 < needsBound.size()) needsBound[p.list1] = 1;
            }
        }
        for (std::uint32_t id = 0; id < static_cast<std::uint32_t>(needsBound.size()); ++id) {
            incIndex.setTrackBound(id, needsBound[id] != 0);
        }
    }
    // Share already-registered rule SimpleBond / ConnectedPattern lists with non-hot
    // Molecules observables at zero extra sync cost.
    for (auto& obs : observables) {
        if (obs.kind != bng::compile::ObservableKind::Molecules) continue;
        for (auto& term : obs.terms) {
            if (term.incSingleListId != IncrementalRuleIndex::kNone ||
                term.incBondListId != IncrementalRuleIndex::kNone ||
                term.incConnListId != IncrementalRuleIndex::kNone ||
                isSimplePopulationObsTerm(term.pattern)) {
                continue;
            }
            const auto& pat = term.pattern;
            if (pat.nodes.size() == 2 && pat.bonds.size() == 1) {
                const auto bid = incIndex.findExistingSimpleBond(pat, true);
                if (bid != IncrementalRuleIndex::kNone) {
                    term.incBondListId = bid;
                    continue;
                }
            }
            if (pat.nodes.size() >= 2 && !pat.bonds.empty()) {
                const auto cid = incIndex.findExistingConnectedPattern(pat);
                if (cid != IncrementalRuleIndex::kNone) {
                    term.incConnListId = cid;
                }
            }
        }
    }

    incIndex.initialize(state);
    incIndexInitialized = true;

    std::vector<std::size_t> ruleIncCounts(nExpandedRules, 0);
    std::vector<std::uint8_t> ruleUsedInc(nExpandedRules, 0);

    // Precompute whether every rule is an incremental rule eligible for the
    // zero-allocation dirty-rule propensity maintenance fast loop (including
    // global functional rates whose observable dependencies are backed by incIndex).
    bool hasAnyPopulationType = false;
    for (const auto& mt : model.molecule_types) {
        if (mt.is_population) { hasAnyPopulationType = true; break; }
    }
    bool allRulesStaticInc = !hasDelays && constantSeeds.empty() &&
                             request.population_threshold == 0 && !hasAnyPopulationType &&
                             nExpandedRules > 0;
    bool hasAnyDynamicInc = false;
    struct DynObsDep {
        ObservableId obsId{0};
        std::size_t defIdx{0};
    };
    std::vector<std::vector<DynObsDep>> dynRuleObsDeps(nExpandedRules);
    std::vector<double> staticEffRate(nExpandedRules, 0.0);
    std::vector<std::uint8_t> ruleDirectAction(nExpandedRules, 0);
    std::vector<std::uint8_t> ruleCreatesParticles(nExpandedRules, 0);
    std::vector<std::uint8_t> ruleChangesTopology(nExpandedRules, 0);
    std::vector<std::vector<std::size_t>> singleListToRules(incIndex.singleListCount());
    std::vector<std::vector<std::size_t>> bondListToRules(incIndex.bondListCount());
    std::vector<std::vector<std::size_t>> connListToRules(incIndex.connectedListCount());
    std::vector<std::size_t> topoSensitiveRules;
    if (allRulesStaticInc) {
        for (std::size_t index = 0; index < nExpandedRules; ++index) {
            const auto& rule = model.expanded_rules[index];
            const auto& prep = preparedRates[index];
            const auto& plan = ruleIncPlans[index];
            if (!rule.local_observable_bindings.empty() ||
                rule.runtime_arrhenius.enabled || !rule.surface_transports.empty() ||
                rule.move_connected || rule.species_level_transport) {
                allRulesStaticInc = false;
                break;
            }
            const bool factoredOk =
                (plan.kind == RuleIncPlan::Kind::SingleNodeFactored &&
                 (!plan.collapse0 ||
                  (!incIndex.singleList(plan.list0).isDupSites() &&
                   incIndex.singleList(plan.list0).allSitesFree()))) ||
                (plan.kind == RuleIncPlan::Kind::TwoNodeFactoredUnbound &&
                 !incIndex.singleList(plan.list0).isDupSites() &&
                 !incIndex.singleList(plan.list1).isDupSites() &&
                 incIndex.singleList(plan.list0).allSitesFree() &&
                 incIndex.singleList(plan.list1).allSitesFree());
            if (plan.kind != RuleIncPlan::Kind::SingleNodeIndep &&
                plan.kind != RuleIncPlan::Kind::TwoNodeIndep &&
                plan.kind != RuleIncPlan::Kind::TwoNodeSameComplex &&
                plan.kind != RuleIncPlan::Kind::SimpleBond &&
                plan.kind != RuleIncPlan::Kind::ConnectedPattern &&
                plan.kind != RuleIncPlan::Kind::TwoCompIndep &&
                !factoredOk) {
                allRulesStaticInc = false;
                break;
            }
            if (prep.isDynamic) {
                if (!prep.compiledFunction) {
                    allRulesStaticInc = false;
                    break;
                }
                bool depsOk = true;
                for (const auto depId : prep.compiledFunction->observableDependencies()) {
                    const auto defIt = observableIdToDefIndex.find(depId);
                    if (defIt == observableIdToDefIndex.end()) { depsOk = false; break; }
                    const auto& obsDef = observables[defIt->second];
                    if (obsDef.kind != bng::compile::ObservableKind::Molecules) {
                        depsOk = false;
                        break;
                    }
                    for (const auto& term : obsDef.terms) {
                        if (isSimplePopulationObsTerm(term.pattern) ||
                            (term.incSingleListId == IncrementalRuleIndex::kNone &&
                             term.incBondListId == IncrementalRuleIndex::kNone &&
                             term.incConnListId == IncrementalRuleIndex::kNone)) {
                            depsOk = false;
                            break;
                        }
                    }
                    if (!depsOk) break;
                    dynRuleObsDeps[index].push_back({depId, defIt->second});
                }
                if (!depsOk) {
                    allRulesStaticInc = false;
                    break;
                }
                hasAnyDynamicInc = true;
                for (const auto& dep : dynRuleObsDeps[index]) {
                    for (const auto& term : observables[dep.defIdx].terms) {
                        if (term.incSingleListId != IncrementalRuleIndex::kNone) {
                            singleListToRules[term.incSingleListId].push_back(index);
                        } else if (term.incBondListId != IncrementalRuleIndex::kNone) {
                            bondListToRules[term.incBondListId].push_back(index);
                        } else if (term.incConnListId != IncrementalRuleIndex::kNone) {
                            connListToRules[term.incConnListId].push_back(index);
                        }
                    }
                }
            } else {
                double r = prep.elementaryRate;
                if (!rule.total_rate || rule.reactant_pattern_offsets.empty()) {
                    r *= rule.volume_factor;
                }
                r *= plan.extraVolFactor;
                staticEffRate[index] = rule.total_rate ? r : (r / rule.symmetry_divisor);
            }

            if (plan.kind == RuleIncPlan::Kind::SingleNodeIndep ||
                plan.kind == RuleIncPlan::Kind::SingleNodeFactored) {
                singleListToRules[plan.list0].push_back(index);
            } else if (plan.kind == RuleIncPlan::Kind::TwoNodeIndep ||
                       plan.kind == RuleIncPlan::Kind::TwoNodeFactoredUnbound) {
                singleListToRules[plan.list0].push_back(index);
                if (plan.list1 != plan.list0) singleListToRules[plan.list1].push_back(index);
                if (plan.kind == RuleIncPlan::Kind::TwoNodeIndep && plan.differentComplex &&
                    !incIndex.singleList(plan.list0).allSitesFree() &&
                    !incIndex.singleList(plan.list1).allSitesFree()) {
                    topoSensitiveRules.push_back(index);
                }
            } else if (plan.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
                singleListToRules[plan.list0].push_back(index);
                if (plan.list1 != plan.list0) singleListToRules[plan.list1].push_back(index);
                topoSensitiveRules.push_back(index);
            } else if (plan.kind == RuleIncPlan::Kind::SimpleBond) {
                bondListToRules[plan.bondList].push_back(index);
            } else if (plan.kind == RuleIncPlan::Kind::ConnectedPattern) {
                connListToRules[plan.connList].push_back(index);
            } else if (plan.kind == RuleIncPlan::Kind::TwoCompIndep) {
                if (plan.comp0IsConn) connListToRules[plan.list0].push_back(index);
                else singleListToRules[plan.list0].push_back(index);
                if (plan.comp1IsConn) {
                    if (!plan.comp0IsConn || plan.list1 != plan.list0) connListToRules[plan.list1].push_back(index);
                } else {
                    if (plan.comp0IsConn || plan.list1 != plan.list0) singleListToRules[plan.list1].push_back(index);
                }
                if (!plan.disjointComplexes) topoSensitiveRules.push_back(index);
            }

            bool direct = rule.created_compartment_inherit.empty() && !rule.actions.empty();
            bool topoMod = false;
            bool creates = false;
            for (const auto& act : rule.actions) {
                if (act.kind == ActionKind::Bind || act.kind == ActionKind::Unbind) {
                    topoMod = true;
                    if (act.target_node >= rule.pattern.nodes.size() ||
                        act.partner_node >= rule.pattern.nodes.size()) {
                        direct = false;
                    }
                } else if (act.kind == ActionKind::SetSiteState) {
                    if (act.target_node >= rule.pattern.nodes.size()) direct = false;
                } else if (act.kind == ActionKind::Create) {
                    topoMod = true;
                    creates = true;
                    if (!model.compartments.empty()) direct = false;
                } else if (act.kind == ActionKind::Destroy || act.kind == ActionKind::DestroyComplex) {
                    topoMod = true;
                    if (act.target_node >= rule.pattern.nodes.size()) direct = false;
                } else {
                    topoMod = true;
                    direct = false;
                }
            }
            ruleDirectAction[index] = direct ? 1 : 0;
            ruleCreatesParticles[index] = creates ? 1 : 0;
            ruleChangesTopology[index] = topoMod ? 1 : 0;
        }
    }

    auto sampleIncMatch = [&](std::size_t ruleIdx) -> Embedding {
        const auto& plan = ruleIncPlans[ruleIdx];
        const auto& rule = model.expanded_rules[ruleIdx];
        std::uint64_t auxWord = output.event_count * 65536ULL +
                                static_cast<std::uint64_t>(ruleIdx) * 128ULL;
        auto drawIndex = [&](std::size_t bound) -> std::size_t {
            const double u = rng.uniformOpen01(layout.word(RngPurpose::Auxiliary, auxWord++));
            std::size_t pick = static_cast<std::size_t>(u * static_cast<double>(bound));
            if (pick >= bound) pick = bound - 1;
            return pick;
        };
        if (plan.kind == RuleIncPlan::Kind::SimpleBond) {
            const auto& bl = incIndex.bondList(plan.bondList);
            const double uBond = rng.uniformOpen01(layout.word(RngPurpose::Auxiliary, auxWord));
            std::size_t pick = 0;
            if (uBond >= 1.0) pick = bl.size() - 1;
            else if (uBond >= 0.0) {
                pick = static_cast<std::size_t>(uBond * static_cast<double>(bl.size()));
                if (pick >= bl.size()) pick = bl.size() - 1;
            }
            return bl.buildEmbeddingAt(pick);
        }
        if (plan.kind == RuleIncPlan::Kind::ConnectedPattern) {
            const auto& cl = incIndex.connectedList(plan.connList);
            const std::size_t pick = drawIndex(cl.size());
            return cl.buildEmbeddingAt(pick);
        }
        if (plan.kind == RuleIncPlan::Kind::TwoCompIndep) {
            const std::size_t c0 = plan.comp0IsConn
                ? incIndex.connectedList(plan.list0).size()
                : incIndex.singleList(plan.list0).size();
            const std::size_t c1 = plan.comp1IsConn
                ? incIndex.connectedList(plan.list1).size()
                : incIndex.singleList(plan.list1).size();
            auto cidOf0 = [&](std::size_t i) -> std::uint32_t {
                return plan.comp0IsConn
                    ? state.complexIdAtSlot(incIndex.connectedList(plan.list0).entry_slot[i])
                    : state.complexIdAtSlot(incIndex.singleList(plan.list0).particles()[i].index);
            };
            auto cidOf1 = [&](std::size_t j) -> std::uint32_t {
                return plan.comp1IsConn
                    ? state.complexIdAtSlot(incIndex.connectedList(plan.list1).entry_slot[j])
                    : state.complexIdAtSlot(incIndex.singleList(plan.list1).particles()[j].index);
            };
            std::size_t p0Idx = 0, p1Idx = 0;
            if (plan.disjointComplexes) {
                p0Idx = drawIndex(c0);
                p1Idx = drawIndex(c1);
            } else {
            bool picked = false;
            for (int attempt = 0; attempt < 32; ++attempt) {
                const std::size_t i0 = drawIndex(c0);
                const std::size_t i1 = drawIndex(c1);
                if (cidOf0(i0) != cidOf1(i1)) {
                    p0Idx = i0; p1Idx = i1; picked = true; break;
                }
            }
            if (!picked) {
                const std::uint32_t ep = nextFactEpoch();
                for (std::size_t j = 0; j < c1; ++j) {
                    const std::uint32_t k = cidOf1(j);
                    if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                    else ++factVal[k];
                }
                std::size_t target = drawIndex(ruleIncCounts[ruleIdx]);
                for (std::size_t i = 0; i < c0; ++i) {
                    const std::uint32_t k = cidOf0(i);
                    const std::size_t f1 = (factStamp[k] == ep) ? factVal[k] : 0;
                    const std::size_t validPartners = c1 - f1;
                    if (target < validPartners) { p0Idx = i; break; }
                    target -= validPartners;
                }
                const std::uint32_t k0Cid = cidOf0(p0Idx);
                for (std::size_t j = 0; j < c1; ++j) {
                    if (cidOf1(j) == k0Cid) continue;
                    if (target == 0) { p1Idx = j; break; }
                    --target;
                }
            }
            }
            const std::size_t nTotal = rule.pattern.nodes.size();
            std::vector<ParticleId> parts;
            std::vector<TypeId> types;
            parts.reserve(nTotal);
            types.reserve(nTotal);
            const bool hasMaps0 = plan.comp0IsConn
                ? incIndex.connectedList(plan.list0).use_site_maps
                : incIndex.singleList(plan.list0).hasSiteMaps();
            const bool hasMaps1 = plan.comp1IsConn
                ? incIndex.connectedList(plan.list1).use_site_maps
                : incIndex.singleList(plan.list1).hasSiteMaps();
            const bool anyMaps = hasMaps0 || hasMaps1;
            std::vector<std::vector<std::uint16_t>> smaps;
            if (anyMaps) smaps.reserve(nTotal);
            auto appendComp = [&](bool isConn, std::uint32_t lid, std::size_t idx) {
                if (isConn) {
                    const auto emb = incIndex.connectedList(lid).buildEmbeddingAt(idx);
                    for (std::size_t u = 0; u < emb.particles().size(); ++u) {
                        const auto p = emb.particle(u);
                        const TypeId t = state.typeAtSlot(p.index);
                        parts.push_back(p);
                        types.push_back(t);
                        if (anyMaps) {
                            if (emb.hasSiteMaps() && u < emb.siteMaps().size()) {
                                smaps.push_back(emb.siteMaps()[u]);
                            } else {
                                std::vector<std::uint16_t> idMap(model.molecule_types.at(t).sites.size());
                                std::iota(idMap.begin(), idMap.end(), static_cast<std::uint16_t>(0));
                                smaps.push_back(std::move(idMap));
                            }
                        }
                    }
                } else {
                    const auto& lst = incIndex.singleList(lid);
                    const auto p = lst.particles()[idx];
                    const TypeId t = state.typeAtSlot(p.index);
                    parts.push_back(p);
                    types.push_back(t);
                    if (anyMaps) {
                        std::vector<std::uint16_t> sm;
                        lst.appendSiteMapAt(idx, model.molecule_types.at(t), sm);
                        smaps.push_back(std::move(sm));
                    }
                }
            };
            appendComp(plan.comp0IsConn, plan.list0, p0Idx);
            appendComp(plan.comp1IsConn, plan.list1, p1Idx);
            if (anyMaps) return Embedding(std::move(parts), std::move(types), std::move(smaps));
            return Embedding(std::move(parts), std::move(types));
        }
        if (plan.kind == RuleIncPlan::Kind::SingleNodeIndep ||
            plan.kind == RuleIncPlan::Kind::SingleNodeFactored) {
            const auto& l0 = incIndex.singleList(plan.list0);
            const std::size_t pick = drawIndex(l0.size());
            const auto p0 = l0.particles()[pick];
            const TypeId t0 = state.typeAtSlot(p0.index);
            if (!l0.hasSiteMaps()) {
                return Embedding({p0}, {t0});
            }
            std::vector<std::vector<std::uint16_t>> smaps(1);
            l0.appendSiteMapAt(pick, model.molecule_types.at(t0), smaps[0]);
            return Embedding({p0}, {t0}, std::move(smaps));
        }
        // TwoNodeIndep, TwoNodeSameComplex, or TwoNodeFactoredUnbound
        const auto& l0 = incIndex.singleList(plan.list0);
        const auto& l1 = incIndex.singleList(plan.list1);
        const auto& c0 = l0.particles();
        const auto& c1 = l1.particles();
        std::size_t p0Idx = 0;
        std::size_t p1Idx = 0;
        if (plan.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
            const std::uint64_t target = drawIndex(static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair)));
            const auto [e0, e1] = incIndex.sampleComplexPair(plan.complexPair, plan.list0, plan.list1, target, state);
            p0Idx = e0;
            p1Idx = e1;
        } else if (plan.kind == RuleIncPlan::Kind::TwoNodeIndep &&
            ((plan.sameTypePair && !plan.disjointNodes) ||
             (plan.differentComplex && !l0.allSitesFree() && !l1.allSitesFree()))) {
            auto pairKey = [&](ParticleId p) -> std::uint32_t {
                return plan.differentComplex ? state.complexIdAtSlot(p.index) : p.index;
            };
            bool picked = false;
            for (int attempt = 0; attempt < 32; ++attempt) {
                const std::size_t i0 = drawIndex(c0.size());
                const std::size_t i1 = drawIndex(c1.size());
                if (pairKey(c0[i0]) != pairKey(c1[i1])) {
                    p0Idx = i0;
                    p1Idx = i1;
                    picked = true;
                    break;
                }
            }
            if (!picked) {
                const std::uint32_t ep = nextFactEpoch();
                for (const auto p : c1) {
                    const std::uint32_t k = pairKey(p);
                    if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                    else ++factVal[k];
                }
                const std::size_t orderedTotal = plan.interchangeablePair
                    ? (ruleIncCounts[ruleIdx] * 2) : ruleIncCounts[ruleIdx];
                std::size_t target = drawIndex(orderedTotal);
                for (std::size_t i = 0; i < c0.size(); ++i) {
                    const std::uint32_t k = pairKey(c0[i]);
                    const std::size_t f1 = (factStamp[k] == ep) ? factVal[k] : 0;
                    const std::size_t validPartners = c1.size() - f1;
                    if (target < validPartners) { p0Idx = i; break; }
                    target -= validPartners;
                }
                const auto key0 = pairKey(c0[p0Idx]);
                for (std::size_t j = 0; j < c1.size(); ++j) {
                    if (pairKey(c1[j]) == key0) continue;
                    if (target == 0) { p1Idx = j; break; }
                    --target;
                }
            }
        } else {
            p0Idx = drawIndex(c0.size());
            p1Idx = drawIndex(c1.size());
        }
        const auto part0 = c0[p0Idx];
        const auto part1 = c1[p1Idx];
        const TypeId t0 = state.typeAtSlot(part0.index);
        const TypeId t1 = state.typeAtSlot(part1.index);
        if (!l0.hasSiteMaps() && !l1.hasSiteMaps()) {
            return Embedding({part0, part1}, {t0, t1});
        }
        std::vector<std::vector<std::uint16_t>> smaps(2);
        l0.appendSiteMapAt(p0Idx, model.molecule_types.at(t0), smaps[0]);
        l1.appendSiteMapAt(p1Idx, model.molecule_types.at(t1), smaps[1]);
        return Embedding({part0, part1}, {t0, t1}, std::move(smaps));
    };

    // Initialize or restore expression-delay history and pending completions.
    bng::compile::ObservableHistoryBuffer delayHistory;
    bng::compile::PendingCompletionQueue<PendingNfnextCompletion> pendingCompletions;
    std::vector<double> delayObsScratch(trackedDelayObsDefIndices.size(), 0.0);
    auto refreshDelaySlots = [&]() {
        if (!hasExpressionDelays) return;
        for (const auto& slot : compiledDelaySlots) {
            const auto& vals = delayHistory.valuesAtLagIndex(slot.lagIndex);
            for (const auto& [oid, trackedIdx] : slot.obsToTracked) {
                delaySlotEnv.set("observable_" + std::to_string(oid), vals[trackedIdx]);
            }
            const double val = slot.compiled->evaluate(delaySlotEnv);
            functionEnvironment.set(slot.paramName, val);
        }
    };
    auto recordDelayHistory = [&](double absTime) {
        if (!hasExpressionDelays) return;
        for (std::size_t i = 0; i < trackedDelayObsDefIndices.size(); ++i) {
            delayObsScratch[i] = evaluateObservable(observables[trackedDelayObsDefIndices[i]]);
        }
        delayHistory.recordIfChanged(absTime, delayObsScratch);
    };
    if (hasExpressionDelays) {
        if (continuation && !continuation->delay_history.empty()) {
            delayHistory = continuation->delay_history;
            for (auto& slot : compiledDelaySlots) {
                slot.lagIndex = delayHistory.findLagIndex(slot.lag);
            }
        } else {
            delayHistory.configure(trackedDelayObsDefIndices.size(), currentDelayLags);
            for (auto& slot : compiledDelaySlots) {
                slot.lagIndex = delayHistory.findLagIndex(slot.lag);
            }
            for (std::size_t i = 0; i < trackedDelayObsDefIndices.size(); ++i) {
                delayObsScratch[i] = evaluateObservable(observables[trackedDelayObsDefIndices[i]]);
            }
            delayHistory.recordInitial(request.start_time, delayObsScratch);
        }
        refreshDelaySlots();
    }
    if (hasDelayedRules && continuation) {
        pendingCompletions = continuation->pending_completions;
    }

    auto applyPendingCompletion = [&](const PendingNfnextCompletion& comp) {
        const auto& crule = model.expanded_rules[comp.rule_index];
        if (comp.non_consuming_synthesis) {
            // Synthesize newly created products only (never touch reactant particles).
            std::map<PatternNodeId, CreatedMoleculeId> node_to_created;
            std::map<PatternNodeId, TypeId> created_types;
            std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> created_states;
            std::map<PatternNodeId, CompartmentId> created_compartments;
            CreatedMoleculeId next_created = 0;
            for (const auto& action : crule.actions) {
                if (action.kind == ActionKind::Create) {
                    if (!node_to_created.count(action.target_node)) {
                        node_to_created[action.target_node] = next_created++;
                        created_types[action.target_node] = action.molecule_type;
                    }
                } else if (action.kind == ActionKind::SetSiteState && action.target_node >= crule.pattern.nodes.size()) {
                    created_states[action.target_node].push_back({action.site, action.value});
                } else if (action.kind == ActionKind::SetCompartment && action.target_node >= crule.pattern.nodes.size()) {
                    created_compartments[action.target_node] = static_cast<CompartmentId>(action.value);
                }
            }
            std::map<CreatedMoleculeId, CompartmentId> inheritedMap(
                comp.inherited_compartments.begin(), comp.inherited_compartments.end());
            std::map<CreatedMoleculeId, ParticleId> created_particles;
            for (const auto& [node, cid] : node_to_created) {
                CompartmentId c = 0;
                if (auto cit = created_compartments.find(node); cit != created_compartments.end()) {
                    c = cit->second;
                } else if (auto iit = inheritedMap.find(cid); iit != inheritedMap.end()) {
                    c = iit->second;
                }
                const auto pid = state.create(created_types[node], c);
                created_particles[cid] = pid;
                if (auto sit = created_states.find(node); sit != created_states.end()) {
                    for (const auto& [site, val] : sit->second) {
                        state.setSiteState(pid, static_cast<std::uint16_t>(site), val);
                    }
                }
            }
            for (const auto& action : crule.actions) {
                if (action.kind == ActionKind::Bind) {
                    const auto c1 = node_to_created.at(action.target_node);
                    const auto c2 = node_to_created.at(action.partner_node);
                    state.bind(created_particles.at(c1), static_cast<std::uint16_t>(action.site),
                               created_particles.at(c2), static_cast<std::uint16_t>(action.partner_site));
                }
            }
            enforceConstantSeeds();
            if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
            return;
        }
        // Recreate sequestered complexes (if any) with all spectator states & bonds intact.
        std::vector<ParticleId> recreated;
        recreated.reserve(comp.particles.size());
        for (const auto& sp : comp.particles) {
            const auto pid = state.create(sp.type, sp.compartment);
            for (std::uint16_t s = 0; s < static_cast<std::uint16_t>(sp.site_states.size()); ++s) {
                state.setSiteState(pid, s, sp.site_states[s]);
            }
            recreated.push_back(pid);
        }
        for (const auto& sb : comp.bonds) {
            state.bind(recreated[sb.p1], sb.s1, recreated[sb.p2], sb.s2);
        }
        MatchEmbedding match_embedding;
        for (std::size_t node = 0; node < comp.match_node_to_particle.size(); ++node) {
            match_embedding.bindNode(node, recreated[comp.match_node_to_particle[node]]);
        }
        if (!comp.match_site_maps.empty()) {
            match_embedding.setSiteMaps(comp.match_site_maps);
        }
        std::vector<std::pair<ParticleId, CompartmentId>> beforeComps;
        std::set<ParticleId> explicitParticles;
        const bool needsTransport = !crule.surface_transports.empty() ||
            crule.move_connected || crule.species_level_transport;
        if (needsTransport) {
            beforeComps.reserve(comp.match_node_to_particle.size());
            for (std::size_t node = 0; node < comp.match_node_to_particle.size(); ++node) {
                const auto p = recreated[comp.match_node_to_particle[node]];
                beforeComps.emplace_back(p, state.compartment(p));
                explicitParticles.insert(p);
            }
        }
        const auto txResult = applyTransformation(
            compiled_transformations[comp.rule_index], match_embedding, state);
        for (const auto& [cid, cidComp] : comp.inherited_compartments) {
            const auto createdPid = txResult.created(cid);
            if (state.alive(createdPid)) state.setCompartment(createdPid, cidComp);
        }
        for (const auto& action : crule.actions) {
            if (action.kind == ActionKind::SetCompartment &&
                action.target_node < comp.match_node_to_particle.size()) {
                const auto p = recreated[comp.match_node_to_particle[action.target_node]];
                if (state.alive(p)) state.setCompartment(p, static_cast<CompartmentId>(action.value));
            }
        }
        if (needsTransport) {
            applySurfaceAndConnectedTransport(crule, match_embedding, beforeComps, explicitParticles);
        }
        enforceConstantSeeds();
        if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
    };

    // Track reaction waiting times and sample comparisons in elapsed
    // coordinates relative to request.start_time so large clock origins
    // cannot round a future waiting time down onto an earlier sample.
    double elapsed = 0.0;
    double next_elapsed = std::numeric_limits<double>::infinity();
    std::uint64_t rng_draw_counter = continuation ? continuation->rng_draw_counter : 0;
    std::size_t selected_rule = 0;
    Embedding selected_match;
    bool selected_population_rule = false;
    bool selected_mixed_lumped_rule = false;
    bool pending = false;

    auto computeTwoNodeIncCount = [&](const RuleIncPlan& plan) -> std::size_t {
        const auto& l0 = incIndex.singleList(plan.list0);
        const auto& l1 = incIndex.singleList(plan.list1);
        const std::size_t c0 = l0.size();
        const std::size_t c1 = l1.size();
        if (c0 == 0 || c1 == 0) return 0;
        std::size_t invalidPairs = 0;
        if (plan.differentComplex || plan.sameTypePair) {
            if (plan.sameTypePair && plan.disjointNodes) {
                if (plan.differentComplex && !l0.allSitesFree() && !l1.allSitesFree()) {
                    if (plan.complexPair != IncrementalRuleIndex::kNone) {
                        invalidPairs = static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair));
                    } else {
                        const auto& b0 = l0.boundParticles();
                        const auto& b1 = l1.boundParticles();
                        if (!b0.empty() && !b1.empty()) {
                            state.ensureComplexTrackingReady();
                            const auto& buildVec = (b1.size() < b0.size()) ? b1 : b0;
                            const auto& probeVec = (b1.size() < b0.size()) ? b0 : b1;
                            const std::uint32_t ep = nextFactEpoch();
                            for (const auto p : buildVec) {
                                const std::uint32_t k = state.complexIdAtSlot(p.index);
                                if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                                else ++factVal[k];
                            }
                            for (const auto p : probeVec) {
                                const std::uint32_t k = state.complexIdAtSlot(p.index);
                                if (factStamp[k] == ep) invalidPairs += factVal[k];
                            }
                        }
                    }
                }
            } else if (plan.differentComplex && !plan.sameTypePair) {
                if (plan.complexPair != IncrementalRuleIndex::kNone) {
                    invalidPairs = static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair));
                } else {
                    const auto& b0 = l0.boundParticles();
                    const auto& b1 = l1.boundParticles();
                    if (!b0.empty() && !b1.empty()) {
                        state.ensureComplexTrackingReady();
                        const auto& buildVec = (b1.size() < b0.size()) ? b1 : b0;
                        const auto& probeVec = (b1.size() < b0.size()) ? b0 : b1;
                        const std::uint32_t ep = nextFactEpoch();
                        for (const auto p : buildVec) {
                            const std::uint32_t k = state.complexIdAtSlot(p.index);
                            if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                            else ++factVal[k];
                        }
                        for (const auto p : probeVec) {
                            const std::uint32_t k = state.complexIdAtSlot(p.index);
                            if (factStamp[k] == ep) invalidPairs += factVal[k];
                        }
                    }
                }
            } else if (plan.interchangeablePair) {
                if (!plan.differentComplex && !l0.isDupSites()) {
                    invalidPairs = c0;
                } else if (plan.differentComplex && !l0.isDupSites()) {
                    const auto& b0 = l0.boundParticles();
                    invalidPairs = c0 - b0.size();
                    if (plan.complexPair != IncrementalRuleIndex::kNone) {
                        invalidPairs += static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair));
                    } else if (!b0.empty()) {
                        state.ensureComplexTrackingReady();
                        const std::uint32_t ep = nextFactEpoch();
                        factTouched.clear();
                        for (const auto p : b0) {
                            const std::uint32_t k = state.complexIdAtSlot(p.index);
                            if (factStamp[k] != ep) {
                                factStamp[k] = ep;
                                factVal[k] = 1;
                                factTouched.push_back(k);
                            } else {
                                ++factVal[k];
                            }
                        }
                        for (const auto k : factTouched) {
                            const std::size_t f = factVal[k];
                            invalidPairs += f * f;
                        }
                    }
                } else {
                    if (plan.differentComplex) state.ensureComplexTrackingReady();
                    const std::uint32_t ep = nextFactEpoch();
                    factTouched.clear();
                    for (const auto p : l0.particles()) {
                        const std::uint32_t k = plan.differentComplex
                            ? state.complexIdAtSlot(p.index) : p.index;
                        if (factStamp[k] != ep) {
                            factStamp[k] = ep;
                            factVal[k] = 1;
                            factTouched.push_back(k);
                        } else {
                            ++factVal[k];
                        }
                    }
                    for (const auto k : factTouched) {
                        const std::size_t f = factVal[k];
                        invalidPairs += f * f;
                    }
                }
            } else if (plan.differentComplex && !l0.isDupSites() && !l1.isDupSites()) {
                const auto& b0 = l0.boundParticles();
                const auto& b1 = l1.boundParticles();
                if (!b0.empty() && !b1.empty()) {
                    state.ensureComplexTrackingReady();
                    const auto& buildVec = (b1.size() < b0.size()) ? b1 : b0;
                    const auto& probeVec = (b1.size() < b0.size()) ? b0 : b1;
                    const std::uint32_t ep = nextFactEpoch();
                    for (const auto p : buildVec) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                    for (const auto p : probeVec) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] == ep) invalidPairs += factVal[k];
                    }
                }
                if (b0.size() < c0 && b1.size() < c1) {
                    const auto& smallLst = (c0 <= c1) ? l0 : l1;
                    const auto& bigLst = (c0 <= c1) ? l1 : l0;
                    for (const auto p : smallLst.fast_particles) {
                        if (state.anySiteBoundAtSlot(p.index)) continue;
                        if (p.index < bigLst.fast_pos.size() &&
                            bigLst.fast_pos[p.index] != IncrementalRuleIndex::kNone) {
                            ++invalidPairs;
                        }
                    }
                }
            } else {
                if (plan.differentComplex) state.ensureComplexTrackingReady();
                const auto& p0 = l0.particles();
                const auto& p1 = l1.particles();
                const auto& buildVec = (c1 < c0) ? p1 : p0;
                const auto& probeVec = (c1 < c0) ? p0 : p1;
                const std::uint32_t ep = nextFactEpoch();
                for (const auto p : buildVec) {
                    const std::uint32_t k = plan.differentComplex
                        ? state.complexIdAtSlot(p.index) : p.index;
                    if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                    else ++factVal[k];
                }
                for (const auto p : probeVec) {
                    const std::uint32_t k = plan.differentComplex
                        ? state.complexIdAtSlot(p.index) : p.index;
                    if (factStamp[k] == ep) invalidPairs += factVal[k];
                }
            }
        }
        const std::size_t ordered = (c0 * c1 >= invalidPairs) ? (c0 * c1 - invalidPairs) : 0;
        return plan.interchangeablePair ? (ordered / 2) : ordered;
    };

    auto computeTwoCompIncCount = [&](const RuleIncPlan& plan) -> std::size_t {
        const std::size_t c0 = plan.comp0IsConn
            ? incIndex.connectedList(plan.list0).size()
            : incIndex.singleList(plan.list0).size();
        const std::size_t c1 = plan.comp1IsConn
            ? incIndex.connectedList(plan.list1).size()
            : incIndex.singleList(plan.list1).size();
        if (c0 == 0 || c1 == 0) return 0;
        if (c1 > std::numeric_limits<std::size_t>::max() / c0) return 0;
        if (plan.disjointComplexes) return c0 * c1;
        std::size_t invalidPairs = 0;
        const std::size_t bsz0 = plan.comp0IsConn
            ? c0 : incIndex.singleList(plan.list0).boundParticles().size();
        const std::size_t bsz1 = plan.comp1IsConn
            ? c1 : incIndex.singleList(plan.list1).boundParticles().size();
        if (bsz0 > 0 && bsz1 > 0) {
            const std::uint32_t ep = nextFactEpoch();
            if (bsz0 <= bsz1) {
                if (plan.comp0IsConn) {
                    for (const auto s : incIndex.connectedList(plan.list0).entry_slot) {
                        const std::uint32_t k = state.complexIdAtSlot(s);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                } else {
                    for (const auto p : incIndex.singleList(plan.list0).boundParticles()) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                }
                if (plan.comp1IsConn) {
                    for (const auto s : incIndex.connectedList(plan.list1).entry_slot) {
                        const std::uint32_t k = state.complexIdAtSlot(s);
                        if (factStamp[k] == ep) invalidPairs += factVal[k];
                    }
                } else {
                    for (const auto p : incIndex.singleList(plan.list1).boundParticles()) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] == ep) invalidPairs += factVal[k];
                    }
                }
            } else {
                if (plan.comp1IsConn) {
                    for (const auto s : incIndex.connectedList(plan.list1).entry_slot) {
                        const std::uint32_t k = state.complexIdAtSlot(s);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                } else {
                    for (const auto p : incIndex.singleList(plan.list1).boundParticles()) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                }
                if (plan.comp0IsConn) {
                    for (const auto s : incIndex.connectedList(plan.list0).entry_slot) {
                        const std::uint32_t k = state.complexIdAtSlot(s);
                        if (factStamp[k] == ep) invalidPairs += factVal[k];
                    }
                } else {
                    for (const auto p : incIndex.singleList(plan.list0).boundParticles()) {
                        const std::uint32_t k = state.complexIdAtSlot(p.index);
                        if (factStamp[k] == ep) invalidPairs += factVal[k];
                    }
                }
            }
        }
        return (c0 * c1 >= invalidPairs) ? (c0 * c1 - invalidPairs) : 0;
    };

    struct UnbindConnCacheEntry {
        ParticleId p1{};
        ParticleId p2{};
        std::uint16_t s1{0};
        std::uint16_t s2{0};
        std::uint32_t epoch{0};
        std::uint8_t stillConn{0};
    };
    struct LocalRateCacheEntry {
        ParticleId p[3]{};
        std::uint32_t epoch{0};
        double rate{0.0};
    };
    struct FallbackConnRuleCache {
        bool valid{false};
        std::uint64_t clVersion{0};
        double prop{0.0};
        std::vector<double> entryWeights;
        std::vector<std::uint8_t> entryPass;
        std::size_t validCount{0};
        std::uint64_t auxWord{0};
        std::size_t pickedCi{0};
    };
    std::vector<std::vector<UnbindConnCacheEntry>> ruleUnbindConnCache;
    std::vector<std::vector<LocalRateCacheEntry>> ruleLocalRateCache;
    std::vector<FallbackConnRuleCache> ruleFallbackCache;
    if (!allRulesStaticInc) {
        ruleUnbindConnCache.resize(nExpandedRules);
        ruleLocalRateCache.resize(nExpandedRules);
        ruleFallbackCache.resize(nExpandedRules);
    }
    std::vector<std::pair<std::size_t, double>> scratchValidW;
    std::vector<std::size_t> scratchValidCis;

    // Precompute whether every rule is a 1-node cached local Arrhenius or SingleNodePerMatch
    // pure SetSiteState rule eligible for a zero-allocation per-match fast loop.
    bool allRulesSingleNodePerMatch = !allRulesStaticInc && !hasDelays && constantSeeds.empty() &&
                                      request.population_threshold == 0 && !hasAnyPopulationType &&
                                      nExpandedRules > 0;
    if (allRulesSingleNodePerMatch) {
        for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
            const auto& rule = model.expanded_rules[ri];
            const bool isArrFast =
                arrRuleSingleList[ri] != IncrementalRuleIndex::kNone &&
                allEnergyPatternsCompiledSimple &&
                rule.actions.size() == 1 &&
                rule.actions[0].kind == ActionKind::SetSiteState &&
                rule.created_compartment_inherit.empty();
            const bool isLocalFast =
                ruleIncPlans[ri].kind == RuleIncPlan::Kind::SingleNodePerMatch &&
                (localRuleCacheMode[ri] == 1 || localRuleCacheMode[ri] == 2) &&
                rule.created_compartment_inherit.empty() &&
                !rule.actions.empty() &&
                std::all_of(rule.actions.begin(), rule.actions.end(), [](const ActionIR& a) {
                    return a.kind == ActionKind::SetSiteState && a.target_node == 0;
                });
            if (!isArrFast && !isLocalFast) {
                allRulesSingleNodePerMatch = false;
                break;
            }
        }
    }

    if (allRulesStaticInc) {
        auto evalIncObsFast = [&](std::size_t defIdx) -> double {
            const auto& obsDef = observables[defIdx];
            double val = 0.0;
            for (const auto& term : obsDef.terms) {
                std::size_t count = 0;
                if (term.incSingleListId != IncrementalRuleIndex::kNone) {
                    count = incIndex.singleList(term.incSingleListId).size();
                } else if (term.incBondListId != IncrementalRuleIndex::kNone) {
                    count = incIndex.bondList(term.incBondListId).size();
                } else {
                    count = incIndex.connectedList(term.incConnListId).size();
                }
                if (moleculesCountUnique) {
                    if (count % term.automorphisms != 0) {
                        refuse("observable '" + obsDef.name + "': match count " +
                               std::to_string(count) + " is not divisible by automorphism count " +
                               std::to_string(term.automorphisms) + " for CountUnique");
                    }
                    val += static_cast<double>(count / term.automorphisms);
                } else {
                    val += static_cast<double>(count);
                }
            }
            return val;
        };
        auto computeStaticIncRule = [&](std::size_t index) {
            const auto& plan = ruleIncPlans[index];
            const auto& rule = model.expanded_rules[index];
            std::size_t incCount = 0;
            if (plan.kind == RuleIncPlan::Kind::SingleNodeIndep ||
                plan.kind == RuleIncPlan::Kind::SingleNodeFactored) {
                incCount = incIndex.singleList(plan.list0).size();
            } else if (plan.kind == RuleIncPlan::Kind::SimpleBond) {
                incCount = incIndex.bondList(plan.bondList).size();
            } else if (plan.kind == RuleIncPlan::Kind::ConnectedPattern) {
                incCount = incIndex.connectedList(plan.connList).size();
            } else if (plan.kind == RuleIncPlan::Kind::TwoCompIndep) {
                incCount = computeTwoCompIncCount(plan);
            } else if (plan.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
                incCount = static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair));
            } else if (plan.kind == RuleIncPlan::Kind::TwoNodeFactoredUnbound) {
                const std::size_t c0 = incIndex.singleList(plan.list0).size();
                const std::size_t c1 = incIndex.singleList(plan.list1).size();
                incCount = (c0 == 0 || c1 > std::numeric_limits<std::size_t>::max() / c0) ? 0 : (c0 * c1);
            } else {
                incCount = computeTwoNodeIncCount(plan);
            }
            ruleIncCounts[index] = incCount;
            if (!hasAnyDynamicInc || !preparedRates[index].isDynamic) {
                rulePropensities[index] = rule.total_rate
                    ? (incCount > 0 ? staticEffRate[index] : 0.0)
                    : (staticEffRate[index] * static_cast<double>(incCount));
            } else if (incCount == 0) {
                rulePropensities[index] = 0.0;
            } else {
                for (const auto& dep : dynRuleObsDeps[index]) {
                    setObservableEnv(dep.obsId, evalIncObsFast(dep.defIdx));
                }
                double rate = preparedRates[index].compiledFunction->evaluate(functionEnvironment);
                if (!std::isfinite(rate) || rate < 0.0) {
                    refuse("dynamic rate must be finite and non-negative");
                }
                if (!rule.total_rate || rule.reactant_pattern_offsets.empty()) {
                    rate *= rule.volume_factor;
                }
                const double effRate = rate * plan.extraVolFactor;
                rulePropensities[index] = rule.total_rate
                    ? effRate
                    : (effRate * static_cast<double>(incCount) / rule.symmetry_divisor);
            }
        };

        std::vector<std::uint32_t> ruleDirtyStamp(nExpandedRules, 0);
        std::uint32_t ruleDirtyEpoch = 0;
        bool needFullInit = true;
        bool lastEventChangedTopo = true;

        auto sampleAndApplyDirect = [&](std::size_t ruleIdx) -> bool {
            if (!ruleDirectAction[ruleIdx]) return false;
            const auto& plan = ruleIncPlans[ruleIdx];
            const auto& rule = model.expanded_rules[ruleIdx];
            std::uint64_t auxWord = output.event_count * 65536ULL +
                                    static_cast<std::uint64_t>(ruleIdx) * 128ULL;
            auto drawIdx = [&](std::size_t bound) -> std::size_t {
                const double u = rng.uniformOpen01(layout.word(RngPurpose::Auxiliary, auxWord++));
                std::size_t pick = static_cast<std::size_t>(u * static_cast<double>(bound));
                if (pick >= bound) pick = bound - 1;
                return pick;
            };

            auto applyDirectActions = [&](const ParticleId* parts, auto&& mapSiteFn) {
                for (const auto& act : rule.actions) {
                    if (act.kind == ActionKind::SetSiteState) {
                        state.setSiteStateUnchecked(parts[act.target_node], mapSiteFn(act.target_node, act.site), act.value);
                    } else if (act.kind == ActionKind::Bind) {
                        state.bindUnchecked(parts[act.target_node], mapSiteFn(act.target_node, act.site),
                                            parts[act.partner_node], mapSiteFn(act.partner_node, act.partner_site));
                    } else if (act.kind == ActionKind::Unbind) {
                        state.unbindUnchecked(parts[act.target_node], mapSiteFn(act.target_node, act.site));
                    } else if (act.kind == ActionKind::Create) {
                        (void)state.create(act.molecule_type, 0);
                    } else if (act.kind == ActionKind::Destroy) {
                        const ParticleId tp = parts[act.target_node];
                        if (state.alive(tp)) state.destroy(tp);
                    } else if (act.kind == ActionKind::DestroyComplex) {
                        const ParticleId tp = parts[act.target_node];
                        if (state.alive(tp)) {
                            if (!state.anySiteBoundAtSlot(tp.index)) {
                                state.destroy(tp);
                            } else {
                                state.complexMembers(tp, scratchMembers);
                                for (const auto mp : scratchMembers) {
                                    if (state.alive(mp)) state.destroy(mp);
                                }
                            }
                        }
                    }
                }
                if (ruleCreatesParticles[ruleIdx] && state.liveCount() > request.max_particles) {
                    refuse("particle budget exhausted");
                }
            };

            if (plan.kind == RuleIncPlan::Kind::ConnectedPattern) {
                const auto& cl = incIndex.connectedList(plan.connList);
                const std::size_t pick = drawIdx(cl.size());
                const ParticleId* parts = cl.flat_particles.data() + pick * cl.n_nodes;
                const std::uint16_t* smapBase = cl.use_site_maps
                    ? (cl.flat_site_maps.data() + pick * cl.total_smap_len)
                    : nullptr;
                applyDirectActions(parts, [&](std::size_t node, std::uint32_t s) -> std::uint16_t {
                    if (!smapBase) return static_cast<std::uint16_t>(s);
                    return smapBase[cl.smap_offsets[node] + s];
                });
                return true;
            }

            if (plan.kind == RuleIncPlan::Kind::SimpleBond) {
                const auto& bl = incIndex.bondList(plan.bondList);
                const double uBond = rng.uniformOpen01(layout.word(RngPurpose::Auxiliary, auxWord));
                std::size_t pick = 0;
                if (uBond >= 1.0) pick = bl.size() - 1;
                else if (uBond >= 0.0) {
                    pick = static_cast<std::size_t>(uBond * static_cast<double>(bl.size()));
                    if (pick >= bl.size()) pick = bl.size() - 1;
                }
                const auto& h = bl.hits[pick];
                const std::array<ParticleId, 2> parts{h.pA, h.pB};
                applyDirectActions(parts.data(), [&](std::size_t node, std::uint32_t s) -> std::uint16_t {
                    if (node == 0 && bl.dupA && s == bl.aPatSite) return h.sA;
                    if (node == 1 && bl.dupB && s == bl.bPatSite) return h.sB;
                    return static_cast<std::uint16_t>(s);
                });
                return true;
            }

            if (plan.kind == RuleIncPlan::Kind::SingleNodeIndep ||
                plan.kind == RuleIncPlan::Kind::SingleNodeFactored) {
                const auto& l0 = incIndex.singleList(plan.list0);
                if (l0.hasSiteMaps()) return false;
                const ParticleId p0 = l0.particles()[drawIdx(l0.size())];
                applyDirectActions(&p0, [](std::size_t, std::uint32_t s) -> std::uint16_t {
                    return static_cast<std::uint16_t>(s);
                });
                return true;
            }

            if (plan.kind == RuleIncPlan::Kind::TwoCompIndep) {
                return false;
            }

            // TwoNodeIndep, TwoNodeSameComplex, or TwoNodeFactoredUnbound.
            const auto& l0 = incIndex.singleList(plan.list0);
            const auto& l1 = incIndex.singleList(plan.list1);
            const auto& c0 = l0.particles();
            const auto& c1 = l1.particles();
            std::size_t p0Idx = 0, p1Idx = 0;
            if (plan.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
                const std::uint64_t target = drawIdx(static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair)));
                const auto [e0, e1] = incIndex.sampleComplexPair(plan.complexPair, plan.list0, plan.list1, target, state);
                p0Idx = e0;
                p1Idx = e1;
            } else if (plan.kind == RuleIncPlan::Kind::TwoNodeIndep &&
                       ((plan.sameTypePair && !plan.disjointNodes) ||
                        (plan.differentComplex && !l0.allSitesFree() && !l1.allSitesFree()))) {
                if (plan.differentComplex) state.ensureComplexTrackingReady();
                auto pairKey = [&](ParticleId p) -> std::uint32_t {
                    return plan.differentComplex ? state.complexIdAtSlot(p.index) : p.index;
                };
                bool picked = false;
                for (int attempt = 0; attempt < 32; ++attempt) {
                    const std::size_t i0 = drawIdx(c0.size());
                    const std::size_t i1 = drawIdx(c1.size());
                    if (pairKey(c0[i0]) != pairKey(c1[i1])) {
                        p0Idx = i0; p1Idx = i1; picked = true; break;
                    }
                }
                if (!picked) {
                    const std::uint32_t ep = nextFactEpoch();
                    for (const auto p : c1) {
                        const std::uint32_t k = pairKey(p);
                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                        else ++factVal[k];
                    }
                    const std::size_t orderedTotal = plan.interchangeablePair
                        ? (ruleIncCounts[ruleIdx] * 2) : ruleIncCounts[ruleIdx];
                    std::size_t target = drawIdx(orderedTotal);
                    for (std::size_t i = 0; i < c0.size(); ++i) {
                        const std::uint32_t k = pairKey(c0[i]);
                        const std::size_t f1 = (factStamp[k] == ep) ? factVal[k] : 0;
                        const std::size_t validPartners = c1.size() - f1;
                        if (target < validPartners) { p0Idx = i; break; }
                        target -= validPartners;
                    }
                    const auto key0 = pairKey(c0[p0Idx]);
                    for (std::size_t j = 0; j < c1.size(); ++j) {
                        if (pairKey(c1[j]) == key0) continue;
                        if (target == 0) { p1Idx = j; break; }
                        --target;
                    }
                }
            } else {
                p0Idx = drawIdx(c0.size());
                p1Idx = drawIdx(c1.size());
            }
            const std::array<ParticleId, 2> parts{c0[p0Idx], c1[p1Idx]};
            auto mapSingleSite = [](const IncrementalRuleIndex::SingleNodeList& lst,
                                    std::size_t idx, std::uint32_t s) -> std::uint16_t {
                if (!lst.hasSiteMaps()) return static_cast<std::uint16_t>(s);
                if (lst.dup_pool.hasFlatSiteMaps()) {
                    return lst.dup_pool.flat_site_maps[idx * lst.dup_pool.site_map_stride + s];
                }
                if (s == lst.dup_pool.single_mentioned_site) return lst.dup_pool.concrete_sites[idx];
                return static_cast<std::uint16_t>(s);
            };
            applyDirectActions(parts.data(), [&](std::size_t node, std::uint32_t s) -> std::uint16_t {
                return (node == 0) ? mapSingleSite(l0, p0Idx, s) : mapSingleSite(l1, p1Idx, s);
            });
            return true;
        };

        for (const double sample : request.sample_times) {
            const double sample_elapsed = sample - request.start_time;
            for (;;) {
                if (!pending) {
                    if (needFullInit) {
                        for (std::size_t r = 0; r < nExpandedRules; ++r) computeStaticIncRule(r);
                        needFullInit = false;
                    } else {
                        incIndex.sync(state);
                        if (++ruleDirtyEpoch == 0) {
                            std::fill(ruleDirtyStamp.begin(), ruleDirtyStamp.end(), 0);
                            ruleDirtyEpoch = 1;
                        }
                        const std::uint32_t ep = ruleDirtyEpoch;
                        for (const std::uint32_t lid : incIndex.lastDirtySingleLists()) {
                            for (const std::size_t r : singleListToRules[lid]) {
                                if (ruleDirtyStamp[r] != ep) {
                                    ruleDirtyStamp[r] = ep;
                                    computeStaticIncRule(r);
                                }
                            }
                        }
                        for (const std::uint32_t bid : incIndex.lastDirtyBondLists()) {
                            for (const std::size_t r : bondListToRules[bid]) {
                                if (ruleDirtyStamp[r] != ep) {
                                    ruleDirtyStamp[r] = ep;
                                    computeStaticIncRule(r);
                                }
                            }
                        }
                        for (const std::uint32_t cid : incIndex.lastDirtyConnectedLists()) {
                            for (const std::size_t r : connListToRules[cid]) {
                                if (ruleDirtyStamp[r] != ep) {
                                    ruleDirtyStamp[r] = ep;
                                    computeStaticIncRule(r);
                                }
                            }
                        }
                        if (lastEventChangedTopo) {
                            for (const std::size_t r : topoSensitiveRules) {
                                if (ruleDirtyStamp[r] != ep) {
                                    const auto& p = ruleIncPlans[r];
                                    bool mayOverlap = false;
                                    if (p.kind == RuleIncPlan::Kind::TwoCompIndep) {
                                        const bool has0 = p.comp0IsConn
                                            ? !incIndex.connectedList(p.list0).empty()
                                            : !incIndex.singleList(p.list0).boundParticles().empty();
                                        const bool has1 = p.comp1IsConn
                                            ? !incIndex.connectedList(p.list1).empty()
                                            : !incIndex.singleList(p.list1).boundParticles().empty();
                                        mayOverlap = has0 && has1;
                                    } else {
                                        const auto& l0 = incIndex.singleList(p.list0);
                                        const auto& l1 = incIndex.singleList(p.list1);
                                        mayOverlap = !l0.boundParticles().empty() &&
                                            (p.interchangeablePair || !l1.boundParticles().empty());
                                    }
                                    if (mayOverlap) {
                                        ruleDirtyStamp[r] = ep;
                                        computeStaticIncRule(r);
                                    }
                                }
                            }
                        }
                    }
                    double total = 0.0;
                    for (std::size_t r = 0; r < nExpandedRules; ++r) total += rulePropensities[r];
                    if (!std::isfinite(total)) refuse("nonfinite total propensity");
                    const std::uint64_t drawIndex = output.event_count;
                    next_elapsed = total > 0.0
                        ? elapsed + rng.exponential(layout.word(RngPurpose::WaitingTime, drawIndex), total)
                        : std::numeric_limits<double>::infinity();
                    if (total > 0.0) {
                        double choice = rng.uniformOpen01(
                            layout.word(RngPurpose::FamilyChoice, drawIndex)) * total;
                        bool found = false;
                        std::size_t lastPos = nExpandedRules;
                        for (std::size_t r = 0; r < nExpandedRules; ++r) {
                            const double rp = rulePropensities[r];
                            if (rp <= 0.0) continue;
                            lastPos = r;
                            if (choice < rp) {
                                selected_rule = r;
                                found = true;
                                break;
                            }
                            choice -= rp;
                        }
                        if (!found && lastPos < nExpandedRules) {
                            selected_rule = lastPos;
                            found = true;
                        }
                        if (!found) refuse("reaction selection lost floating-point mass");
                    }
                    pending = true;
                }
                if (next_elapsed > sample_elapsed) break;
                if (output.event_count >= request.max_events) refuse("event budget exhausted");
                if (!(next_elapsed > elapsed)) refuse("event clock cannot advance");
                elapsed = next_elapsed;

                if (!sampleAndApplyDirect(selected_rule)) {
                    const auto& rule = model.expanded_rules[selected_rule];
                    selected_match = sampleIncMatch(selected_rule);
                    std::vector<std::pair<CreatedMoleculeId, CompartmentId>> inheritedCompartments;
                    if (!rule.created_compartment_inherit.empty()) {
                        for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                            const auto cidIt = ruleCreatedIds[selected_rule].find(createdNode);
                            if (cidIt != ruleCreatedIds[selected_rule].end()) {
                                const auto resolved = resolveInheritedCompOn(
                                    state, rule, createdNode, donorNode,
                                    [&](std::size_t idx) { return selected_match.particle(idx); },
                                    selected_match.particles().size(), scratchMembers);
                                if (resolved) inheritedCompartments.emplace_back(cidIt->second, *resolved);
                            }
                        }
                    }
                    std::vector<std::pair<CreatedMoleculeId, ParticleId>> createdOut;
                    applyTransformationDirect(
                        compiled_transformations[selected_rule],
                        selected_match.particles().data(),
                        selected_match.particles().size(),
                        selected_match.hasSiteMaps() ? &selected_match.siteMaps() : nullptr,
                        state,
                        inheritedCompartments.empty() ? nullptr : &createdOut);
                    for (const auto& [cid, cidComp] : inheritedCompartments) {
                        for (const auto& [createdCid, createdPid] : createdOut) {
                            if (createdCid == cid && state.alive(createdPid)) {
                                state.setCompartment(createdPid, cidComp);
                                break;
                            }
                        }
                    }
                    for (const auto& action : rule.actions) {
                        if (action.kind == ActionKind::SetCompartment &&
                            action.target_node < selected_match.particles().size()) {
                            const auto p = selected_match.particle(action.target_node);
                            if (state.alive(p)) state.setCompartment(p, static_cast<CompartmentId>(action.value));
                        }
                    }
                    if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
                }
                lastEventChangedTopo = (ruleChangesTopology[selected_rule] != 0);
                ++output.event_count;
                pending = false;
            }
            std::vector<double> row;
            row.reserve(output.columns.size());
            row.push_back(sample);
            for (const auto& observable : observables) row.push_back(evaluateObservable(observable));
            output.rows.push_back(std::move(row));
        }
    } else if (allRulesSingleNodePerMatch) {
        // Precompile flat per-rule Arrhenius energy checks (eliminating vector chasing,
        // Embedding construction, and per-call metadata scans in the hot loop).
        struct CompactArrSideTerm {
            bool isSingleNode{false};
            bool fastBondPair{false};
            bool fastPartnerHasState{false};
            TypeId partnerType{0};
            std::uint16_t selfBondSite{0};
            std::uint16_t partnerBondSite{0};
            std::uint16_t fastPartnerSite{0};
            std::int32_t fastSelfState{0};
            std::int32_t fastPartnerState{0};
            IncrementalRuleIndex::CompactNodeMatcher selfMatcher;
            IncrementalRuleIndex::CompactNodeMatcher partnerMatcher;
            const PatternIR::Node* selfFallback{nullptr};
            const PatternIR::Node* partnerFallback{nullptr};
            double unitEnergy{0.0};
        };
        struct CompactArrRulePlan {
            bool active{false};
            std::uint32_t listId{IncrementalRuleIndex::kNone};
            std::uint16_t actSite{0};
            std::int32_t newVal{0};
            double phiEff{0.0};
            double baseExp{0.0};
            double invDiv{1.0};
            std::vector<CompactArrSideTerm> terms;
        };
        std::vector<CompactArrRulePlan> compactArrPlans(nExpandedRules);
        for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
            if (arrRuleSingleList[ri] == IncrementalRuleIndex::kNone) continue;
            const auto& rule = model.expanded_rules[ri];
            const auto& act = rule.actions[0];
            const TypeId pType = rule.pattern.nodes[0].molecule_type;
            const std::uint16_t actSite = static_cast<std::uint16_t>(act.site);
            const std::uint64_t siteBit = (actSite < 63) ? (1ULL << actSite) : (1ULL << 63);
            auto& plan = compactArrPlans[ri];
            plan.active = true;
            plan.listId = arrRuleSingleList[ri];
            plan.actSite = actSite;
            plan.newVal = act.value;
            const auto& info = rule.runtime_arrhenius;
            plan.phiEff = info.reverse ? (1.0 - info.phi) : info.phi;
            plan.baseExp = info.ea + info.barrier +
                           (info.reverse ? plan.phiEff * info.work : -plan.phiEff * info.work);
            plan.invDiv = rule.volume_factor / rule.symmetry_divisor;
            for (const auto& cep : compiledSimpleEnergyPatterns) {
                if (cep.kind == 1) {
                    if (cep.n0->molecule_type == pType && (cep.n0StateMask & siteBit) != 0) {
                        CompactArrSideTerm t{};
                        t.isSingleNode = true;
                        t.selfMatcher.init(*cep.n0);
                        t.selfFallback = cep.n0;
                        t.unitEnergy = cep.unitEnergy;
                        plan.terms.push_back(t);
                    }
                } else {
                    auto initFastBondPair = [&](CompactArrSideTerm& t,
                                                const PatternIR::Node& selfNode,
                                                const PatternIR::Node& partNode) {
                        if (selfNode.compartment.has_value() || partNode.compartment.has_value()) return;
                        int selfActCount = 0;
                        std::int32_t selfReq = 0;
                        for (const auto& c : selfNode.constraints) {
                            if (c.kind == PatternIR::SiteConstraintKind::Bound && c.site == t.selfBondSite) continue;
                            if (c.kind == PatternIR::SiteConstraintKind::State && c.site == actSite) {
                                if (selfActCount > 0 && selfReq != c.state) return;
                                selfReq = c.state;
                                ++selfActCount;
                                continue;
                            }
                            return;
                        }
                        if (selfActCount != 1) return;
                        int partStateCount = 0;
                        std::uint16_t partSite = 0;
                        std::int32_t partReq = 0;
                        for (const auto& c : partNode.constraints) {
                            if (c.kind == PatternIR::SiteConstraintKind::Bound && c.site == t.partnerBondSite) continue;
                            if (c.kind == PatternIR::SiteConstraintKind::State) {
                                if (partStateCount > 0) return;
                                partSite = static_cast<std::uint16_t>(c.site);
                                partReq = c.state;
                                ++partStateCount;
                                continue;
                            }
                            return;
                        }
                        t.fastBondPair = true;
                        t.fastSelfState = selfReq;
                        t.fastPartnerHasState = (partStateCount == 1);
                        t.fastPartnerSite = partSite;
                        t.fastPartnerState = partReq;
                    };
                    if (cep.n0->molecule_type == pType && (cep.n0StateMask & siteBit) != 0) {
                        CompactArrSideTerm t{};
                        t.isSingleNode = false;
                        t.partnerType = cep.n1->molecule_type;
                        t.selfBondSite = cep.s0;
                        t.partnerBondSite = cep.s1;
                        t.selfMatcher.init(*cep.n0);
                        t.partnerMatcher.init(*cep.n1);
                        t.selfFallback = cep.n0;
                        t.partnerFallback = cep.n1;
                        t.unitEnergy = cep.unitEnergy;
                        initFastBondPair(t, *cep.n0, *cep.n1);
                        plan.terms.push_back(t);
                    }
                    if (cep.n1->molecule_type == pType && (cep.n1StateMask & siteBit) != 0) {
                        CompactArrSideTerm t{};
                        t.isSingleNode = false;
                        t.partnerType = cep.n0->molecule_type;
                        t.selfBondSite = cep.s1;
                        t.partnerBondSite = cep.s0;
                        t.selfMatcher.init(*cep.n1);
                        t.partnerMatcher.init(*cep.n0);
                        t.selfFallback = cep.n1;
                        t.partnerFallback = cep.n0;
                        t.unitEnergy = cep.unitEnergy;
                        initFastBondPair(t, *cep.n1, *cep.n0);
                        plan.terms.push_back(t);
                    }
                }
            }
        }
        auto compactMatchesSlot = [&](const IncrementalRuleIndex::CompactNodeMatcher& cm,
                                      const PatternIR::Node& fallback,
                                      std::uint32_t slot) noexcept -> bool {
            if (cm.has_comp && state.compartmentAtSlot(slot) != cm.req_comp) return false;
            if (cm.overflow) return localNodeMatchesKnownType(fallback, slot);
            const std::uint8_t n = cm.count;
            if (n == 0) return true;
            const std::size_t base = state.slotBase(slot);
            for (std::uint8_t i = 0; i < n; ++i) {
                const auto& c = cm.inline_c[i];
                const std::size_t off = base + c.site;
                if (c.kind == 0) {
                    if (state.siteStateAtOffset(off) != c.state) return false;
                } else if (c.kind == 1) {
                    if (state.boundAtOffset(off)) return false;
                } else if (c.kind == 2) {
                    if (!state.boundAtOffset(off)) return false;
                } else {
                    const auto& sv = fallback.constraints[c.fallback_idx].states;
                    if (std::find(sv.begin(), sv.end(), state.siteStateAtOffset(off)) == sv.end()) {
                        return false;
                    }
                }
            }
            return true;
        };
        auto compactMatchesSlotOverride = [&](const IncrementalRuleIndex::CompactNodeMatcher& cm,
                                              const PatternIR::Node& fallback,
                                              std::uint32_t slot,
                                              std::uint16_t ovSite,
                                              std::int32_t ovVal) noexcept -> bool {
            if (cm.has_comp && state.compartmentAtSlot(slot) != cm.req_comp) return false;
            if (cm.overflow) return localNodeMatchesWithStateOverride(fallback, slot, ovSite, ovVal);
            const std::uint8_t n = cm.count;
            if (n == 0) return true;
            const std::size_t base = state.slotBase(slot);
            for (std::uint8_t i = 0; i < n; ++i) {
                const auto& c = cm.inline_c[i];
                const std::size_t off = base + c.site;
                if (c.kind == 0) {
                    const std::int32_t cur = (c.site == ovSite) ? ovVal : state.siteStateAtOffset(off);
                    if (cur != c.state) return false;
                } else if (c.kind == 1) {
                    if (state.boundAtOffset(off)) return false;
                } else if (c.kind == 2) {
                    if (!state.boundAtOffset(off)) return false;
                } else {
                    const std::int32_t cur = (c.site == ovSite) ? ovVal : state.siteStateAtOffset(off);
                    const auto& sv = fallback.constraints[c.fallback_idx].states;
                    if (std::find(sv.begin(), sv.end(), cur) == sv.end()) return false;
                }
            }
            return true;
        };

        const std::size_t maxInvRadius = std::max(
            anyArrSlotCached ? maxEnergyPatternRadius : 0,
            anyLocalRadiusCached ? maxLocalRuleRadius : 0);
        const std::size_t initCap = state.capacity();
        if (anyArrSlotCached) {
            for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                if (arrRuleSingleList[ri] != IncrementalRuleIndex::kNone) {
                    arrSlotRateCache[ri].assign(initCap, 0.0);
                    arrSlotRateValid[ri].assign(initCap, 0);
                }
            }
        }
        if (anyLocalRadiusCached) {
            for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                if (localRuleCacheMode[ri] == 1) {
                    localSlotRateCache[ri].assign(initCap, 0.0);
                    localSlotRateValid[ri].assign(initCap, 0);
                }
            }
        }
        ParticleId selected_particle{};
        for (const double sample : request.sample_times) {
            const double sample_elapsed = sample - request.start_time;
            for (;;) {
                if (!pending) {
                    if (anyArrSlotCached || anyLocalRadiusCached) {
                        const auto& dirtyBeforeSync = state.dirtySlots();
                        if (!dirtyBeforeSync.empty()) {
                            if (maxInvRadius <= 1) {
                                // Fast direct 1-hop invalidation without BFS queue or stamp arrays.
                                auto invalidateSlot = [&](std::uint32_t s, std::size_t dist) {
                                    if (anyArrSlotCached && dist <= maxEnergyPatternRadius) {
                                        for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                            if (compactArrPlans[ri].active && s < arrSlotRateValid[ri].size()) {
                                                arrSlotRateValid[ri][s] = 0;
                                            }
                                        }
                                    }
                                    if (anyLocalRadiusCached) {
                                        for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                            if (localRuleCacheMode[ri] == 1 && dist <= localRuleRadius[ri] &&
                                                s < localSlotRateValid[ri].size()) {
                                                localSlotRateValid[ri][s] = 0;
                                            }
                                        }
                                    }
                                };
                                for (const std::uint32_t s : dirtyBeforeSync) {
                                    invalidateSlot(s, 0);
                                    if (maxInvRadius == 1 && state.slotAlive(s) && state.anySiteBoundAtSlot(s)) {
                                        const std::size_t sc = model.molecule_types[state.typeAtSlot(s)].sites.size();
                                        const std::size_t base = state.slotBase(s);
                                        for (std::size_t si = 0; si < sc; ++si) {
                                            const auto bi = state.bondAtOffset(base + si);
                                            if (bi.particle.valid() && state.alive(bi.particle)) {
                                                invalidateSlot(bi.particle.index, 1);
                                            }
                                        }
                                    }
                                }
                            } else {
                                const std::size_t cap = state.capacity();
                                if (arrInvStamp.size() < cap) arrInvStamp.resize(cap, 0);
                                if (++arrInvEpoch == 0) {
                                    std::fill(arrInvStamp.begin(), arrInvStamp.end(), 0);
                                    arrInvEpoch = 1;
                                }
                                arrInvQueue.clear();
                                for (const std::uint32_t s : dirtyBeforeSync) {
                                    arrInvStamp[s] = arrInvEpoch;
                                    arrInvQueue.push_back({s, 0});
                                }
                                for (std::size_t h = 0; h < arrInvQueue.size(); ++h) {
                                    const auto [cur, d] = arrInvQueue[h];
                                    if (d >= maxInvRadius) continue;
                                    if (!state.slotAlive(cur) || !state.anySiteBoundAtSlot(cur)) continue;
                                    const std::size_t sc = model.molecule_types[state.typeAtSlot(cur)].sites.size();
                                    const std::size_t base = state.slotBase(cur);
                                    for (std::size_t si = 0; si < sc; ++si) {
                                        const auto bi = state.bondAtOffset(base + si);
                                        if (!bi.particle.valid() || !state.alive(bi.particle)) continue;
                                        const std::uint32_t nb = bi.particle.index;
                                        if (arrInvStamp[nb] != arrInvEpoch) {
                                            arrInvStamp[nb] = arrInvEpoch;
                                            arrInvQueue.push_back({nb, d + 1});
                                        }
                                    }
                                }
                                if (anyArrSlotCached) {
                                    for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                        if (!compactArrPlans[ri].active) continue;
                                        auto& valVec = arrSlotRateValid[ri];
                                        for (const auto& [s, d] : arrInvQueue) {
                                            if (d <= maxEnergyPatternRadius && s < valVec.size()) valVec[s] = 0;
                                        }
                                    }
                                }
                                if (anyLocalRadiusCached) {
                                    for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                        if (localRuleCacheMode[ri] != 1) continue;
                                        const std::size_t rRad = localRuleRadius[ri];
                                        auto& valVec = localSlotRateValid[ri];
                                        for (const auto& [s, d] : arrInvQueue) {
                                            if (d <= rRad && s < valVec.size()) valVec[s] = 0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    incIndex.sync(state);
                    double total = 0.0;
                    for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                        auto& weights = matchWeights[ri];
                        weights.clear();
                        if (compactArrPlans[ri].active) {
                            const auto& aplan = compactArrPlans[ri];
                            const auto& parts = incIndex.singleList(aplan.listId).particles();
                            if (parts.empty()) {
                                rulePropensities[ri] = 0.0;
                                continue;
                            }
                            auto& rCache = arrSlotRateCache[ri];
                            auto& rValid = arrSlotRateValid[ri];
                            auto& expTbl = arrRuleExpCache[ri];
                            double prop = 0.0;
                            for (const auto p : parts) {
                                const std::uint32_t slot = p.index;
                                double w;
                                if (rValid[slot]) {
                                    w = rCache[slot];
                                } else {
                                    const std::size_t base = state.slotBase(slot);
                                    const std::int32_t oldVal = state.siteStateAtOffset(base + aplan.actSite);
                                    double deltaG = 0.0;
                                    if (oldVal != aplan.newVal) {
                                        const bool anyBound = state.anySiteBoundAtSlot(slot);
                                        double gBefore = 0.0;
                                        double gAfter = 0.0;
                                        for (const auto& term : aplan.terms) {
                                            if (term.fastBondPair) {
                                                if (!anyBound) continue;
                                                const bool b = (oldVal == term.fastSelfState);
                                                const bool a = (aplan.newVal == term.fastSelfState);
                                                if (b == a) continue;
                                                const auto bi = state.bondAtOffset(base + term.selfBondSite);
                                                if (bi.particle.valid() && bi.particle.index != slot &&
                                                    bi.site == term.partnerBondSite && state.alive(bi.particle) &&
                                                    state.typeAtSlot(bi.particle.index) == term.partnerType &&
                                                    (!term.fastPartnerHasState ||
                                                     state.siteStateAtSlot(bi.particle.index, term.fastPartnerSite) == term.fastPartnerState)) {
                                                    if (b) gBefore += term.unitEnergy;
                                                    else gAfter += term.unitEnergy;
                                                }
                                            } else if (term.isSingleNode) {
                                                const bool b = compactMatchesSlot(term.selfMatcher, *term.selfFallback, slot);
                                                const bool a = compactMatchesSlotOverride(term.selfMatcher, *term.selfFallback, slot, aplan.actSite, aplan.newVal);
                                                if (b != a) {
                                                    if (b) gBefore += term.unitEnergy;
                                                    else gAfter += term.unitEnergy;
                                                }
                                            } else if (anyBound) {
                                                const auto bi = state.bondAtOffset(base + term.selfBondSite);
                                                if (bi.particle.valid() && bi.particle.index != slot &&
                                                    bi.site == term.partnerBondSite && state.alive(bi.particle) &&
                                                    state.typeAtSlot(bi.particle.index) == term.partnerType) {
                                                    const bool b = compactMatchesSlot(term.selfMatcher, *term.selfFallback, slot);
                                                    const bool a = compactMatchesSlotOverride(term.selfMatcher, *term.selfFallback, slot, aplan.actSite, aplan.newVal);
                                                    if (b != a && compactMatchesSlot(term.partnerMatcher, *term.partnerFallback, bi.particle.index)) {
                                                        if (b) gBefore += term.unitEnergy;
                                                        else gAfter += term.unitEnergy;
                                                    }
                                                }
                                            }
                                        }
                                        deltaG = gAfter - gBefore;
                                    }
                                    std::uint64_t dgBits = 0;
                                    std::memcpy(&dgBits, &deltaG, sizeof(double));
                                    const std::size_t cSlot =
                                        static_cast<std::size_t>(dgBits ^ (dgBits >> 32) ^ (dgBits >> 17)) & 63u;
                                    auto& expSlot = expTbl[cSlot];
                                    double k;
                                    if (expSlot.valid && expSlot.deltaGBits == dgBits) {
                                        k = expSlot.rate;
                                    } else {
                                        const double exponent = aplan.baseExp + aplan.phiEff * deltaG;
                                        if (!std::isfinite(exponent)) refuse("runtime Arrhenius rate exponent is nonfinite");
                                        k = std::exp(-exponent);
                                        if (!std::isfinite(k) || k < 0.0) refuse("runtime Arrhenius rate is invalid");
                                        expSlot.deltaGBits = dgBits;
                                        expSlot.rate = k;
                                        expSlot.valid = true;
                                    }
                                    w = k * aplan.invDiv;
                                    rCache[slot] = w;
                                    rValid[slot] = 1;
                                }
                                weights.push_back(w);
                                prop += w;
                            }
                            rulePropensities[ri] = prop;
                            total += prop;
                        } else {
                            // SingleNodePerMatch mode 1 (radius-bounded) or mode 2 (complex-epoch)
                            const auto& rule = model.expanded_rules[ri];
                            const auto& prep = preparedRates[ri];
                            const auto& l0 = incIndex.singleList(ruleIncPlans[ri].list0);
                            const auto& parts = l0.particles();
                            if (parts.empty()) {
                                rulePropensities[ri] = 0.0;
                                continue;
                            }
                            const std::uint8_t cacheMode = localRuleCacheMode[ri];
                            const std::size_t nBindings = rule.local_observable_bindings.size();
                            const bool useTupleCache = (nBindings <= 8);
                            auto& tupleTbl = localRuleTupleCache[ri];
                            double prop = 0.0;
                            if (cacheMode == 1) {
                                auto& rCache = localSlotRateCache[ri];
                                auto& rValid = localSlotRateValid[ri];
                                for (const auto p : parts) {
                                    double w;
                                    if (rValid[p.index]) {
                                        w = rCache[p.index];
                                    } else {
                                        std::array<std::uint64_t, 8> bits{};
                                        std::uint64_t h = 14695981039346656037ULL;
                                        for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                            const auto& lb = rule.local_observable_bindings[bi];
                                            const auto& obsDef = observables[lb.observable_index];
                                            scratchMembers.clear();
                                            const double localVal = evaluateObservableLocally(
                                                obsDef, scratchMembers, p, true);
                                            setLocalObsEnv(lb.slot, localVal);
                                            if (useTupleCache) {
                                                std::uint64_t b = 0;
                                                std::memcpy(&b, &localVal, sizeof(double));
                                                bits[bi] = b;
                                                h ^= b;
                                                h *= 1099511628211ULL;
                                            }
                                        }
                                        bool tupleHit = false;
                                        if (useTupleCache) {
                                            const auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                            if (slot.count == nBindings) {
                                                tupleHit = true;
                                                for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                                    if (slot.valBits[bi] != bits[bi]) { tupleHit = false; break; }
                                                }
                                                if (tupleHit) w = slot.weight;
                                            }
                                        }
                                        if (!tupleHit) {
                                            const double mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                            if (!std::isfinite(mRate) || mRate < 0.0) {
                                                refuse("scoped function rate must be finite and non-negative");
                                            }
                                            w = (mRate * rule.volume_factor) / rule.symmetry_divisor;
                                            if (useTupleCache) {
                                                auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                                slot.valBits = bits;
                                                slot.weight = w;
                                                slot.count = static_cast<std::uint8_t>(nBindings);
                                            }
                                        }
                                        rCache[p.index] = w;
                                        rValid[p.index] = 1;
                                    }
                                    weights.push_back(w);
                                    prop += w;
                                }
                            } else {
                                const std::size_t cidCap = state.complexIdCapacity();
                                auto& cCache = localComplexRateCache[ri];
                                if (cCache.size() < cidCap) cCache.resize(cidCap);
                                for (const auto p : parts) {
                                    const std::uint32_t cid = state.complexIdAtSlot(p.index);
                                    const std::uint32_t ep = state.complexMutEpochAtSlot(p.index);
                                    if (cCache.size() <= cid) cCache.resize(static_cast<std::size_t>(cid) + 1);
                                    double w;
                                    if (cCache[cid].epoch == ep && ep != 0) {
                                        w = cCache[cid].weight;
                                    } else {
                                        state.complexMembers(p, scratchMembers);
                                        std::array<std::uint64_t, 8> bits{};
                                        std::uint64_t h = 14695981039346656037ULL;
                                        for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                            const auto& lb = rule.local_observable_bindings[bi];
                                            const auto& obsDef = observables[lb.observable_index];
                                            const double localVal = evaluateObservableLocally(
                                                obsDef, scratchMembers, p, false);
                                            setLocalObsEnv(lb.slot, localVal);
                                            if (useTupleCache) {
                                                std::uint64_t b = 0;
                                                std::memcpy(&b, &localVal, sizeof(double));
                                                bits[bi] = b;
                                                h ^= b;
                                                h *= 1099511628211ULL;
                                            }
                                        }
                                        bool tupleHit = false;
                                        if (useTupleCache) {
                                            const auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                            if (slot.count == nBindings) {
                                                tupleHit = true;
                                                for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                                    if (slot.valBits[bi] != bits[bi]) { tupleHit = false; break; }
                                                }
                                                if (tupleHit) w = slot.weight;
                                            }
                                        }
                                        if (!tupleHit) {
                                            const double mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                            if (!std::isfinite(mRate) || mRate < 0.0) {
                                                refuse("scoped function rate must be finite and non-negative");
                                            }
                                            w = (mRate * rule.volume_factor) / rule.symmetry_divisor;
                                            if (useTupleCache) {
                                                auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                                slot.valBits = bits;
                                                slot.weight = w;
                                                slot.count = static_cast<std::uint8_t>(nBindings);
                                            }
                                        }
                                        cCache[cid] = LocalComplexCacheEntry{ep, w};
                                    }
                                    weights.push_back(w);
                                    prop += w;
                                }
                            }
                            rulePropensities[ri] = prop;
                            total += prop;
                        }
                    }
                    if (state.complexEpochTrackingEnabled()) state.clearDirtyComplexEpochs();
                    if (!std::isfinite(total)) refuse("nonfinite total propensity");
                    const std::uint64_t drawIndex = output.event_count;
                    next_elapsed = total > 0.0
                        ? elapsed + rng.exponential(layout.word(RngPurpose::WaitingTime, drawIndex), total)
                        : std::numeric_limits<double>::infinity();
                    if (total > 0.0) {
                        double choice = rng.uniformOpen01(
                            layout.word(RngPurpose::FamilyChoice, drawIndex)) * total;
                        bool found = false;
                        std::size_t lastPos = nExpandedRules;
                        for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                            const double rProp = rulePropensities[ri];
                            if (rProp <= 0.0) continue;
                            lastPos = ri;
                            if (choice < rProp) {
                                selected_rule = ri;
                                const auto& wVec = matchWeights[ri];
                                std::size_t pick = wVec.size() - 1;
                                for (std::size_t k = 0; k < wVec.size(); ++k) {
                                    if (choice < wVec[k]) { pick = k; break; }
                                    choice -= wVec[k];
                                }
                                const std::uint32_t listId = compactArrPlans[ri].active
                                    ? compactArrPlans[ri].listId
                                    : ruleIncPlans[ri].list0;
                                selected_particle = incIndex.singleList(listId).particles()[pick];
                                found = true;
                                break;
                            }
                            choice -= rProp;
                        }
                        if (!found && lastPos < nExpandedRules) {
                            selected_rule = lastPos;
                            const std::uint32_t listId = compactArrPlans[lastPos].active
                                ? compactArrPlans[lastPos].listId
                                : ruleIncPlans[lastPos].list0;
                            selected_particle = incIndex.singleList(listId).particles().back();
                            found = true;
                        }
                        if (!found) refuse("reaction selection lost floating-point mass");
                    }
                    pending = true;
                }
                if (next_elapsed > sample_elapsed) break;
                if (output.event_count >= request.max_events) refuse("event budget exhausted");
                if (!(next_elapsed > elapsed)) refuse("event clock cannot advance");
                elapsed = next_elapsed;
                for (const auto& act : model.expanded_rules[selected_rule].actions) {
                    state.setSiteStateUnchecked(selected_particle, static_cast<std::uint16_t>(act.site), act.value);
                }
                ++output.event_count;
                pending = false;
            }
            std::vector<double> row;
            row.reserve(output.columns.size());
            row.push_back(sample);
            for (const auto& observable : observables) row.push_back(evaluateObservable(observable));
            output.rows.push_back(std::move(row));
        }
    } else
    for (const double sample : request.sample_times) {
        const double sample_elapsed = sample - request.start_time;
        for (;;) {
            if (!pending) reconcilePopulationThresholds();
            if (!pending) {
                if (anyArrSlotCached || anyLocalRadiusCached) {
                    const auto& dirtyBeforeSync = state.dirtySlots();
                    if (!dirtyBeforeSync.empty()) {
                        const std::size_t maxInvRadius = std::max(
                            anyArrSlotCached ? maxEnergyPatternRadius : 0,
                            anyLocalRadiusCached ? maxLocalRuleRadius : 0);
                        const std::size_t cap = state.capacity();
                        if (arrInvStamp.size() < cap) arrInvStamp.resize(cap, 0);
                        if (++arrInvEpoch == 0) {
                            std::fill(arrInvStamp.begin(), arrInvStamp.end(), 0);
                            arrInvEpoch = 1;
                        }
                        arrInvQueue.clear();
                        for (const std::uint32_t s : dirtyBeforeSync) {
                            arrInvStamp[s] = arrInvEpoch;
                            arrInvQueue.push_back({s, 0});
                        }
                        for (std::size_t h = 0; h < arrInvQueue.size(); ++h) {
                            const auto [cur, d] = arrInvQueue[h];
                            if (d >= maxInvRadius) continue;
                            if (!state.slotAlive(cur) || !state.anySiteBoundAtSlot(cur)) continue;
                            const std::size_t sc = model.molecule_types[state.typeAtSlot(cur)].sites.size();
                            const std::size_t base = state.slotBase(cur);
                            for (std::size_t si = 0; si < sc; ++si) {
                                const auto bi = state.bondAtOffset(base + si);
                                if (!bi.particle.valid() || !state.alive(bi.particle)) continue;
                                const std::uint32_t nb = bi.particle.index;
                                if (arrInvStamp[nb] != arrInvEpoch) {
                                    arrInvStamp[nb] = arrInvEpoch;
                                    arrInvQueue.push_back({nb, d + 1});
                                }
                            }
                        }
                        if (anyArrSlotCached) {
                            for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                if (arrRuleSingleList[ri] == IncrementalRuleIndex::kNone) continue;
                                auto& valVec = arrSlotRateValid[ri];
                                for (const auto& [s, d] : arrInvQueue) {
                                    if (d <= maxEnergyPatternRadius && s < valVec.size()) valVec[s] = 0;
                                }
                            }
                        }
                        if (anyLocalRadiusCached) {
                            for (std::size_t ri = 0; ri < nExpandedRules; ++ri) {
                                if (localRuleCacheMode[ri] != 1) continue;
                                const std::size_t rRad = localRuleRadius[ri];
                                auto& valVec = localSlotRateValid[ri];
                                for (const auto& [s, d] : arrInvQueue) {
                                    if (d <= rRad && s < valVec.size()) valVec[s] = 0;
                                }
                            }
                        }
                    }
                }
                incIndex.sync(state);
                matches.clear();
                for (auto& w : matchWeights) w.clear();
                rulePropensities.assign(nExpandedRules, 0.0);
                currentRates.assign(nExpandedRules, 0.0);
                populationFactors.assign(nExpandedRules, 1.0);
                ruleIncCounts.assign(nExpandedRules, 0);
                ruleUsedInc.assign(nExpandedRules, 0);
                currentObservableValues.clear();
                stepEpValuesReady = false;
                std::uint64_t matchOnceAuxSeq = 0;
                double total = 0.0;
                for (std::size_t index = 0; index < nExpandedRules; ++index) {
                    const auto& rule = model.expanded_rules[index];
                    const auto& prep = preparedRates[index];
                    const bool hasLocalFuncs = !rule.local_observable_bindings.empty();
                    // NFN-BUG-04: Evaluate global functional rates lazily ONLY when a non-zero-order
                    // rule has > 0 reactant matches (prevents 0/0 division-by-zero crashes like Xp/Xtot
                    // once reactants are depleted, matching Native NFsim semantics).
                    bool rateEvaluated = !(prep.isDynamic && !hasLocalFuncs);
                    double rate = prep.elementaryRate;
                    // NFN-13 / A09-01: Authored 0th-order TotalRate preserves compartment volume
                    // scaling (V), while bimolecular+ TotalRate uses total macroscopic propensity
                    // without 1/V scaling (and Atomizer absolute-flux rules set volume_factor=1.0).
                    if (rateEvaluated && (!rule.total_rate || rule.reactant_pattern_offsets.empty())) {
                        rate *= rule.volume_factor;
                    }
                    auto evalGlobalRate = [&]() -> double {
                        if (!rateEvaluated) {
                            for (const auto depId : prep.compiledFunction->observableDependencies()) {
                                auto obsIt = currentObservableValues.find(depId);
                                if (obsIt == currentObservableValues.end()) {
                                    const auto definition = observableIdToDefIndex.find(depId);
                                    if (definition == observableIdToDefIndex.end())
                                        refuse("unresolved observable dependency");
                                    obsIt = currentObservableValues.emplace(
                                        depId, evaluateObservable(observables[definition->second])).first;
                                }
                                setObservableEnv(depId, obsIt->second);
                            }
                            rate = prep.compiledFunction->evaluate(functionEnvironment);
                            if (!std::isfinite(rate) || rate < 0.0) {
                                refuse("dynamic rate must be finite and non-negative");
                            }
                            if (!rule.total_rate || rule.reactant_pattern_offsets.empty()) {
                                rate *= rule.volume_factor;
                            }
                            rateEvaluated = true;
                            currentRates[index] = rate;
                        }
                        return rate;
                    };
                    if (rule.pattern.nodes.empty()) {
                        (void)evalGlobalRate();
                    } else if (rateEvaluated) {
                        currentRates[index] = rate;
                    }
                    if (populationOnlyReactants(rule)) {
                        matches.emplace_back();
                        double popFactor = populationReactantPropensity(rule);
                        if (popFactor > 0.0 && !rule.filters.empty()) {
                            bool hasProductFilters = false;
                            for (const auto& filter : rule.filters) {
                                if (filter.products) {
                                    hasProductFilters = true;
                                    continue;
                                }
                                if (filter.reactant_node_offset < rule.pattern.nodes.size() &&
                                    !populationNodeMatchesFilter(
                                        rule.pattern.nodes[filter.reactant_node_offset], filter)) {
                                    popFactor = 0.0;
                                    break;
                                }
                            }
                            if (popFactor > 0.0 && hasProductFilters) {
                                std::vector<bool> destroyedReactant(rule.pattern.nodes.size(), false);
                                std::vector<std::optional<CompartmentId>> reactantComp(rule.pattern.nodes.size());
                                for (std::size_t ni = 0; ni < rule.pattern.nodes.size(); ++ni) {
                                    reactantComp[ni] = rule.pattern.nodes[ni].compartment;
                                }
                                std::map<PatternNodeId, TypeId> createdTypes;
                                std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> createdStates;
                                std::map<PatternNodeId, CompartmentId> createdComps;
                                for (const auto& action : rule.actions) {
                                    if (action.kind == ActionKind::Create) {
                                        createdTypes.emplace(action.target_node, action.molecule_type);
                                    } else if (action.kind == ActionKind::SetSiteState &&
                                               action.target_node >= rule.pattern.nodes.size()) {
                                        createdStates[action.target_node].push_back({action.site, action.value});
                                    } else if (action.kind == ActionKind::SetCompartment) {
                                        if (action.target_node < rule.pattern.nodes.size()) {
                                            reactantComp[action.target_node] = static_cast<CompartmentId>(action.value);
                                        } else {
                                            createdComps[action.target_node] = static_cast<CompartmentId>(action.value);
                                        }
                                    } else if ((action.kind == ActionKind::Destroy ||
                                                action.kind == ActionKind::DestroyComplex) &&
                                               action.target_node < rule.pattern.nodes.size()) {
                                        destroyedReactant[action.target_node] = true;
                                    }
                                }
                                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                                    if (!createdComps.count(createdNode) &&
                                        donorNode < rule.pattern.nodes.size() &&
                                        rule.pattern.nodes[donorNode].compartment.has_value()) {
                                        createdComps[createdNode] = *rule.pattern.nodes[donorNode].compartment;
                                    }
                                }
                                GenericGraphState subState(model);
                                std::map<PatternNodeId, ParticleId> createdParticles;
                                for (const auto& [cNode, cType] : createdTypes) {
                                    if (model.molecule_types.at(cType).is_population) continue;
                                    const auto compIt = createdComps.find(cNode);
                                    const CompartmentId comp = (compIt != createdComps.end()) ? compIt->second : 0;
                                    const auto pid = subState.create(cType, comp);
                                    createdParticles[cNode] = pid;
                                    const auto sit = createdStates.find(cNode);
                                    if (sit != createdStates.end()) {
                                        for (const auto& [site, val] : sit->second) {
                                            subState.setSiteState(pid, static_cast<std::uint16_t>(site), val);
                                        }
                                    }
                                }
                                for (const auto& action : rule.actions) {
                                    if (action.kind == ActionKind::Bind) {
                                        const auto it1 = createdParticles.find(action.target_node);
                                        const auto it2 = createdParticles.find(action.partner_node);
                                        if (it1 != createdParticles.end() && it2 != createdParticles.end()) {
                                            subState.bind(it1->second, action.site, it2->second, action.partner_site);
                                        }
                                    }
                                }
                                std::vector<ParticleId> prodMembers;
                                for (const auto& filter : rule.filters) {
                                    if (!filter.products) continue;
                                    bool ok = true;
                                    if (filter.reactant_node_offset < rule.pattern.nodes.size()) {
                                        if (destroyedReactant[filter.reactant_node_offset]) {
                                            ok = !filter.include;
                                        } else {
                                            PatternIR::Node postNode = rule.pattern.nodes[filter.reactant_node_offset];
                                            postNode.compartment = reactantComp[filter.reactant_node_offset];
                                            ok = populationNodeMatchesFilter(postNode, filter);
                                        }
                                    } else {
                                        const auto cNode = static_cast<PatternNodeId>(filter.reactant_node_offset);
                                        const auto typeIt = createdTypes.find(cNode);
                                        if (typeIt == createdTypes.end()) {
                                            ok = !filter.include;
                                        } else if (model.molecule_types.at(typeIt->second).is_population) {
                                            PatternIR::Node postNode;
                                            postNode.molecule_type = typeIt->second;
                                            const auto compIt = createdComps.find(cNode);
                                            if (compIt != createdComps.end()) postNode.compartment = compIt->second;
                                            ok = populationNodeMatchesFilter(postNode, filter);
                                        } else {
                                            const auto pIt = createdParticles.find(cNode);
                                            bool anyMatched = false;
                                            if (pIt != createdParticles.end() && subState.alive(pIt->second)) {
                                                subState.complexMembers(pIt->second, prodMembers);
                                                for (const auto& fPat : filter.patterns) {
                                                    if (matcher.hasMatchInParticles(fPat, subState, prodMembers)) {
                                                        anyMatched = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            ok = filter.include ? anyMatched : !anyMatched;
                                        }
                                    }
                                    if (!ok) {
                                        popFactor = 0.0;
                                        break;
                                    }
                                }
                            }
                        }
                        populationFactors[index] = popFactor;
                        const double effRate = (popFactor > 0.0) ? evalGlobalRate() : 0.0;
                        const double prop = rule.total_rate
                            ? (popFactor > 0.0 ? effRate : 0.0)
                            : effRate * popFactor;
                        rulePropensities[index] = prop;
                        total += prop;
                        continue;
                    }
                    if (mixedLumped[index].enabled) {
                        const auto& info = mixedLumped[index];
                        const double popFactor = populationCombinationFactor(info.popReactantCounts);
                        populationFactors[index] = popFactor;
                        if (popFactor <= 0.0) {
                            matches.emplace_back();
                            rulePropensities[index] = 0.0;
                            continue;
                        }
                        std::map<std::size_t, std::size_t> oldToNewParticle;
                        for (std::size_t pi = 0; pi < info.particleReactantNodes.size(); ++pi)
                            oldToNewParticle[info.particleReactantNodes[pi]] = pi;
                        auto rawMatches = matcher.enumerate(info.particlePattern, state);
                        if (ruleNeedsUnmodDedup[index] && !rawMatches.empty()) {
                            std::vector<bool> mixedRelNodes(info.particleReactantNodes.size(), true);
                            std::vector<std::vector<std::uint16_t>> mixedRelSites(
                                info.particleReactantNodes.size());
                            for (const auto& [oldNode, newNode] : oldToNewParticle) {
                                if (oldNode < ruleRelevantNodes[index].size() &&
                                    newNode < mixedRelNodes.size()) {
                                    mixedRelNodes[newNode] = ruleRelevantNodes[index][oldNode];
                                }
                                if (oldNode < ruleRelevantSites[index].size() &&
                                    newNode < mixedRelSites.size()) {
                                    mixedRelSites[newNode] = ruleRelevantSites[index][oldNode];
                                }
                            }
                            deduplicateByRelevantSites(mixedRelNodes, mixedRelSites, rawMatches);
                        }
                        // NFN-09b / L2-06-12: Enforce cBNGL compartment adjacency across particle and lumped reactants.
                        if (!model.compartments.empty() && rule.reactant_pattern_offsets.size() >= 2 &&
                            !rawMatches.empty()) {
                            std::vector<CompartmentId> reactantComps;
                            reactantComps.reserve(rule.reactant_pattern_offsets.size());
                            const auto endIt = std::remove_if(
                                rawMatches.begin(), rawMatches.end(),
                                [&](const Embedding& match) {
                                    reactantComps.clear();
                                    for (const auto offset : rule.reactant_pattern_offsets) {
                                        const auto itNode = oldToNewParticle.find(offset);
                                        if (itNode != oldToNewParticle.end() &&
                                            itNode->second < match.particles().size()) {
                                            reactantComps.push_back(
                                                complexSpeciesCompartmentLocal(match.particle(itNode->second), scratchMembers));
                                        } else if (offset < rule.pattern.nodes.size() &&
                                                   rule.pattern.nodes[offset].compartment.has_value()) {
                                            reactantComps.push_back(*rule.pattern.nodes[offset].compartment);
                                        }
                                    }
                                    return !compartmentsFormInteractingSetLocal(reactantComps);
                                });
                            rawMatches.erase(endIt, rawMatches.end());
                        }
                        // L2-06-16: Reject molecule-level 3D-to-3D transport splitting a bound complex across a 2D membrane.
                        if (!rawMatches.empty()) {
                            const auto endIt = std::remove_if(
                                rawMatches.begin(), rawMatches.end(),
                                [&](const Embedding& match) {
                                    return violatesTransportHierarchy(rule, match, &oldToNewParticle);
                                });
                            rawMatches.erase(endIt, rawMatches.end());
                        }
                        // NFN-02 / L2-06-12: Enforce post-transformation product molecularity ('+' vs '.') BEFORE propensity.
                        if (!rule.product_molecularity.empty() && !rawMatches.empty()) {
                            const auto endIt = std::remove_if(
                                rawMatches.begin(), rawMatches.end(),
                                [&](const Embedding& match) {
                                    return !satisfiesProductMolecularity(rule, match, &oldToNewParticle);
                                });
                            rawMatches.erase(endIt, rawMatches.end());
                        }
                        // Apply include/exclude reactant AND product filters (PERF-05 / L2-06-12).
                        if (!rule.filters.empty() && !rawMatches.empty()) {
                            std::vector<std::unordered_map<std::uint32_t, bool>> filterCache(rule.filters.size());
                            bool hasProductFilters = false;
                            for (const auto& f : rule.filters) {
                                if (f.products) { hasProductFilters = true; break; }
                            }
                            std::vector<Embedding> passedMatches;
                            passedMatches.reserve(rawMatches.size());
                            for (const auto& match : rawMatches) {
                                bool matchPassed = true;
                                for (std::size_t fi = 0; fi < rule.filters.size(); ++fi) {
                                    const auto& filter = rule.filters[fi];
                                    if (filter.products) continue;
                                    auto itNode = oldToNewParticle.find(filter.reactant_node_offset);
                                    if (itNode == oldToNewParticle.end()) {
                                        if (filter.reactant_node_offset < rule.pattern.nodes.size() &&
                                            !populationNodeMatchesFilter(
                                                rule.pattern.nodes[filter.reactant_node_offset], filter)) {
                                            matchPassed = false;
                                            break;
                                        }
                                        continue;
                                    }
                                    const auto partId = match.particle(itNode->second);
                                    const auto compId = state.complexId(partId);
                                    auto cit = filterCache[fi].find(compId);
                                    bool ok = true;
                                    if (cit != filterCache[fi].end()) {
                                        ok = cit->second;
                                    } else {
                                        state.complexMembers(partId, scratchMembers);
                                        bool anyMatched = false;
                                        for (const auto& fPat : filter.patterns) {
                                            if (matcher.hasMatchInParticles(fPat, state, scratchMembers)) {
                                                anyMatched = true;
                                                break;
                                            }
                                        }
                                        ok = filter.include ? anyMatched : !anyMatched;
                                        filterCache[fi].emplace(compId, ok);
                                    }
                                    if (!ok) { matchPassed = false; break; }
                                }
                                if (matchPassed && hasProductFilters) {
                                    matchPassed = passesProductFilters(rule, index, match, &oldToNewParticle);
                                }
                                if (matchPassed) passedMatches.push_back(match);
                            }
                            rawMatches = std::move(passedMatches);
                        }
                        // NFN-04 #5 / L2-06-12: Deduplicate whole-species deletion (DestroyComplex) per deleted complex.
                        if (!rule.destroy_complex_patterns.empty() && !rawMatches.empty()) {
                            std::vector<bool> nodeInDeletedPat(info.particleReactantNodes.size(), false);
                            std::unordered_set<std::size_t> delPatSet(
                                rule.destroy_complex_patterns.begin(), rule.destroy_complex_patterns.end());
                            const auto& offs = rule.reactant_pattern_offsets;
                            for (std::size_t pi = 0; pi < offs.size(); ++pi) {
                                if (!delPatSet.count(pi)) continue;
                                const std::size_t start = offs[pi];
                                const std::size_t end = (pi + 1 < offs.size()) ? offs[pi + 1] : rule.pattern.nodes.size();
                                for (std::size_t u = start; u < end; ++u) {
                                    const auto itNode = oldToNewParticle.find(u);
                                    if (itNode != oldToNewParticle.end() && itNode->second < nodeInDeletedPat.size()) {
                                        nodeInDeletedPat[itNode->second] = true;
                                    }
                                }
                            }
                            std::vector<Embedding> uniqueMatches;
                            uniqueMatches.reserve(rawMatches.size());
                            using DelKey = std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>;
                            std::set<DelKey> seenDelKeys;
                            for (const auto& match : rawMatches) {
                                std::vector<std::uint32_t> keptKey;
                                for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
                                    if (ni < nodeInDeletedPat.size() && nodeInDeletedPat[ni]) continue;
                                    keptKey.push_back(match.particle(ni).index);
                                    if (match.hasSiteMaps() && ni < match.siteMaps().size()) {
                                        keptKey.push_back(static_cast<std::uint32_t>(match.siteMaps()[ni].size()));
                                        for (const auto s : match.siteMaps()[ni]) keptKey.push_back(s);
                                    }
                                }
                                std::vector<std::uint32_t> delCompKey;
                                delCompKey.reserve(rule.destroy_complex_patterns.size());
                                for (const auto pi : rule.destroy_complex_patterns) {
                                    const std::size_t off = (pi < offs.size()) ? offs[pi] : 0;
                                    const auto itNode = oldToNewParticle.find(off);
                                    if (itNode != oldToNewParticle.end() && itNode->second < match.particles().size()) {
                                        delCompKey.push_back(state.complexId(match.particle(itNode->second)));
                                    }
                                }
                                if (!info.particlePattern.interchangeable.empty() && delCompKey.size() > 1) {
                                    std::sort(delCompKey.begin(), delCompKey.end());
                                }
                                if (seenDelKeys.emplace(std::move(keptKey), std::move(delCompKey)).second) {
                                    uniqueMatches.push_back(match);
                                }
                            }
                            rawMatches = std::move(uniqueMatches);
                        }
                        // NFN-12 / L2-06-14: Per-pattern MatchOnce deduplication with unbiased reservoir sampling.
                        if (rule.match_once && !rawMatches.empty()) {
                            std::vector<std::size_t> partOffsets;
                            std::vector<bool> partMatchOnce;
                            for (std::size_t pi = 0; pi < rule.reactant_pattern_offsets.size(); ++pi) {
                                const auto off = rule.reactant_pattern_offsets[pi];
                                const auto it = oldToNewParticle.find(off);
                                if (it != oldToNewParticle.end()) {
                                    partOffsets.push_back(it->second);
                                    partMatchOnce.push_back(
                                        pi < rule.reactant_match_once.size() ? rule.reactant_match_once[pi] : true);
                                }
                            }
                            if (partOffsets.empty()) {
                                partOffsets.push_back(0);
                                partMatchOnce.push_back(true);
                            }
                            std::vector<Embedding> uniqueMatches;
                            uniqueMatches.reserve(rawMatches.size());
                            std::map<std::vector<std::uint32_t>, std::pair<std::size_t, std::size_t>> keySlotAndCount;
                            for (const auto& match : rawMatches) {
                                auto key = matchOnceKeyFor(
                                    rule, info.particlePattern.interchangeable, partOffsets, match, &partMatchOnce);
                                auto it = keySlotAndCount.find(key);
                                if (it == keySlotAndCount.end()) {
                                    keySlotAndCount.emplace(
                                        std::move(key),
                                        std::pair<std::size_t, std::size_t>{uniqueMatches.size(), 1});
                                    uniqueMatches.push_back(match);
                                } else {
                                    auto& slotCount = it->second;
                                    ++slotCount.second;
                                    const double u = rng.uniformOpen01(layout.word(
                                        RngPurpose::Auxiliary,
                                        (1ULL << 63) | (output.event_count << 32) | (matchOnceAuxSeq++)));
                                    if (u * static_cast<double>(slotCount.second) < 1.0) {
                                        uniqueMatches[slotCount.first] = match;
                                    }
                                }
                            }
                            rawMatches = std::move(uniqueMatches);
                        }
                        // computeWithinPatternSymmetry already excludes MatchOnce-deduplicated patterns,
                        // and populationCombinationFactor() already divides by m! for identical lumped
                        // population reactants; divide out any population m! folded into rule.symmetry_divisor.
                        const double effDiv = rule.symmetry_divisor / info.popSymmetryDivisor;
                        const bool hasPerMatchRate =
                            rule.runtime_arrhenius.enabled || hasLocalFuncs ||
                            (rule.has_unqualified_compartments && !rule.total_rate);
                        if (hasPerMatchRate && !rawMatches.empty()) {
                            if (rule.total_rate) {
                                refuse("TotalRate is not compatible with per-match scoped or Arrhenius rates");
                            }
                            if (hasLocalFuncs && prep.isDynamic) {
                                for (const auto depId : prep.compiledFunction->observableDependencies()) {
                                    auto obsIt = currentObservableValues.find(depId);
                                    if (obsIt == currentObservableValues.end()) {
                                        const auto def = observableIdToDefIndex.find(depId);
                                        if (def == observableIdToDefIndex.end())
                                            refuse("unresolved observable dependency");
                                        obsIt = currentObservableValues.emplace(
                                            depId, evaluateObservable(observables[def->second])).first;
                                    }
                                    setObservableEnv(depId, obsIt->second);
                                }
                            }
                            auto& weights = matchWeights[index];
                            weights.reserve(rawMatches.size());
                            if (rule.runtime_arrhenius.enabled &&
                                (!allEnergyPatternsStatic || arrDeltaGCache.size() > 65536)) {
                                arrDeltaGCache.clear();
                            }
                            const double baseRate = (!rule.runtime_arrhenius.enabled && !hasLocalFuncs)
                                ? evalGlobalRate() : rate;
                            double prop = 0.0;
                            for (const auto& match : rawMatches) {
                                double mRate = baseRate;
                                if (rule.runtime_arrhenius.enabled) {
                                    mRate = evaluateRuntimeArrheniusRate(
                                        rule, index, match, currentObservableValues, &oldToNewParticle);
                                    mRate *= rule.volume_factor;
                                } else if (hasLocalFuncs && prep.isDynamic) {
                                    for (const auto& lb : rule.local_observable_bindings) {
                                        const auto itNode = oldToNewParticle.find(lb.reactant_node);
                                        if (itNode == oldToNewParticle.end()) {
                                            refuse("scoped observable anchor on lumped population reactant is not supported");
                                        }
                                        if (itNode->second >= match.particles().size() ||
                                            lb.observable_index >= observables.size()) {
                                            refuse("invalid scoped observable binding");
                                        }
                                        const auto anchor = match.particle(itNode->second);
                                        if (!lb.molecule_scope) state.complexMembers(anchor, scratchMembers);
                                        else scratchMembers.clear();
                                        const double localVal = evaluateObservableLocally(
                                            observables[lb.observable_index], scratchMembers, anchor, lb.molecule_scope);
                                        setLocalObsEnv(lb.slot, localVal);
                                    }
                                    mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                    if (!std::isfinite(mRate) || mRate < 0.0) {
                                        refuse("scoped function rate must be finite and non-negative");
                                    }
                                    mRate *= rule.volume_factor;
                                }
                                if (rule.has_unqualified_compartments) {
                                    mRate *= unqualifiedVolumeFactor(rule, match, scratchMembers, &oldToNewParticle);
                                }
                                const double w = mRate * popFactor / effDiv;
                                weights.push_back(w);
                                prop += w;
                            }
                            matches.push_back(std::move(rawMatches));
                            rulePropensities[index] = prop;
                            total += prop;
                            continue;
                        }
                        matches.push_back(std::move(rawMatches));
                        // NFN-14b: TotalRate must NOT be multiplied by popFactor!
                        double prop = 0.0;
                        if (!matches.back().empty()) {
                            const double effRate = evalGlobalRate();
                            if (rule.total_rate) {
                                prop = effRate;
                            } else {
                                prop = effRate * popFactor * static_cast<double>(matches.back().size()) / effDiv;
                            }
                        }
                        rulePropensities[index] = prop;
                        total += prop;
                        continue;
                    }
                    // Fast cached per-particle Arrhenius fast path for 1-node static-energy rules
                    // with deferred Embedding construction (zero per-particle heap allocs on cache hit).
                    if (arrRuleSingleList[index] != IncrementalRuleIndex::kNone) {
                        const auto& l0 = incIndex.singleList(arrRuleSingleList[index]);
                        const auto& parts = l0.particles();
                        auto& weights = matchWeights[index];
                        weights.reserve(parts.size());
                        const std::size_t cap = state.capacity();
                        auto& rCache = arrSlotRateCache[index];
                        auto& rValid = arrSlotRateValid[index];
                        if (rCache.size() < cap) {
                            rCache.resize(cap, 0.0);
                            rValid.resize(cap, 0);
                        }
                        if (arrDeltaGCache.size() > 65536) arrDeltaGCache.clear();
                        const double invDiv = rule.volume_factor / rule.symmetry_divisor;
                        double prop = 0.0;
                        for (const auto p : parts) {
                            double w;
                            if (rValid[p.index]) {
                                w = rCache[p.index];
                            } else {
                                arrScratchEmb.setNode(0, p, state.typeAtSlot(p.index));
                                w = evaluateRuntimeArrheniusRate(
                                        rule, index, arrScratchEmb, currentObservableValues) *
                                    invDiv;
                                rCache[p.index] = w;
                                rValid[p.index] = 1;
                            }
                            weights.push_back(w);
                            prop += w;
                        }
                        matches.emplace_back();
                        rulePropensities[index] = prop;
                        total += prop;
                        continue;
                    }
                    // O(1) incremental fast paths (with deferred winning-rule sampling).
                    if (ruleIncPlans[index].kind != RuleIncPlan::Kind::None) {
                        const auto& plan = ruleIncPlans[index];
                        bool handledInc = false;
                        std::size_t incCount = 0;
                        if (plan.kind == RuleIncPlan::Kind::SingleNodeIndep) {
                            incCount = incIndex.singleList(plan.list0).size();
                            handledInc = true;
                        } else if (plan.kind == RuleIncPlan::Kind::SimpleBond) {
                            incCount = incIndex.bondList(plan.bondList).size();
                            handledInc = true;
                        } else if (plan.kind == RuleIncPlan::Kind::ConnectedPattern) {
                            incCount = incIndex.connectedList(plan.connList).size();
                            handledInc = true;
                        } else if (plan.kind == RuleIncPlan::Kind::TwoCompIndep) {
                            incCount = computeTwoCompIncCount(plan);
                            handledInc = true;
                        } else if (plan.kind == RuleIncPlan::Kind::SingleNodePerMatch) {
                            const auto& l0 = incIndex.singleList(plan.list0);
                            const auto& parts = l0.particles();
                            if (parts.empty()) {
                                matches.emplace_back();
                                rulePropensities[index] = 0.0;
                                continue;
                            }
                            if (hasLocalFuncs && prep.isDynamic) {
                                for (const auto depId : prep.compiledFunction->observableDependencies()) {
                                    auto obsIt = currentObservableValues.find(depId);
                                    if (obsIt == currentObservableValues.end()) {
                                        const auto def = observableIdToDefIndex.find(depId);
                                        if (def == observableIdToDefIndex.end())
                                            refuse("unresolved observable dependency");
                                        obsIt = currentObservableValues.emplace(
                                            depId, evaluateObservable(observables[def->second])).first;
                                    }
                                    setObservableEnv(depId, obsIt->second);
                                }
                            }
                            auto& weights = matchWeights[index];
                            weights.reserve(parts.size());
                            const std::uint8_t cacheMode = localRuleCacheMode[index];
                            double prop = 0.0;
                            if (cacheMode == 1) {
                                const std::size_t cap = state.capacity();
                                auto& rCache = localSlotRateCache[index];
                                auto& rValid = localSlotRateValid[index];
                                if (rCache.size() < cap) {
                                    rCache.resize(cap, 0.0);
                                    rValid.resize(cap, 0);
                                }
                                const std::size_t nBindings = rule.local_observable_bindings.size();
                                const bool useTupleCache = (nBindings <= 8);
                                auto& tupleTbl = localRuleTupleCache[index];
                                for (const auto p : parts) {
                                    double w;
                                    if (rValid[p.index]) {
                                        w = rCache[p.index];
                                    } else {
                                        std::array<std::uint64_t, 8> bits{};
                                        std::uint64_t h = 14695981039346656037ULL;
                                        for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                            const auto& lb = rule.local_observable_bindings[bi];
                                            const auto& obsDef = observables[lb.observable_index];
                                            scratchMembers.clear();
                                            const double localVal = evaluateObservableLocally(
                                                obsDef, scratchMembers, p, true);
                                            setLocalObsEnv(lb.slot, localVal);
                                            if (useTupleCache) {
                                                std::uint64_t b = 0;
                                                std::memcpy(&b, &localVal, sizeof(double));
                                                bits[bi] = b;
                                                h ^= b;
                                                h *= 1099511628211ULL;
                                            }
                                        }
                                        bool tupleHit = false;
                                        if (useTupleCache) {
                                            const auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                            if (slot.count == nBindings) {
                                                tupleHit = true;
                                                for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                                    if (slot.valBits[bi] != bits[bi]) { tupleHit = false; break; }
                                                }
                                                if (tupleHit) w = slot.weight;
                                            }
                                        }
                                        if (!tupleHit) {
                                            const double mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                            if (!std::isfinite(mRate) || mRate < 0.0) {
                                                refuse("scoped function rate must be finite and non-negative");
                                            }
                                            w = (mRate * rule.volume_factor) / rule.symmetry_divisor;
                                            if (useTupleCache) {
                                                auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                                slot.valBits = bits;
                                                slot.weight = w;
                                                slot.count = static_cast<std::uint8_t>(nBindings);
                                            }
                                        }
                                        rCache[p.index] = w;
                                        rValid[p.index] = 1;
                                    }
                                    weights.push_back(w);
                                    prop += w;
                                }
                            } else if (cacheMode == 2) {
                                const std::size_t cidCap = state.complexIdCapacity();
                                auto& cCache = localComplexRateCache[index];
                                if (cCache.size() < cidCap) cCache.resize(cidCap);
                                const std::size_t nBindings = rule.local_observable_bindings.size();
                                const bool useTupleCache = (nBindings <= 8);
                                auto& tupleTbl = localRuleTupleCache[index];
                                for (const auto p : parts) {
                                    const std::uint32_t cid = state.complexIdAtSlot(p.index);
                                    const std::uint32_t ep = state.complexMutEpochAtSlot(p.index);
                                    if (cCache.size() <= cid) cCache.resize(static_cast<std::size_t>(cid) + 1);
                                    double w;
                                    if (cCache[cid].epoch == ep && ep != 0) {
                                        w = cCache[cid].weight;
                                    } else {
                                        state.complexMembers(p, scratchMembers);
                                        std::array<std::uint64_t, 8> bits{};
                                        std::uint64_t h = 14695981039346656037ULL;
                                        for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                            const auto& lb = rule.local_observable_bindings[bi];
                                            const auto& obsDef = observables[lb.observable_index];
                                            const double localVal = evaluateObservableLocally(
                                                obsDef, scratchMembers, p, false);
                                            setLocalObsEnv(lb.slot, localVal);
                                            if (useTupleCache) {
                                                std::uint64_t b = 0;
                                                std::memcpy(&b, &localVal, sizeof(double));
                                                bits[bi] = b;
                                                h ^= b;
                                                h *= 1099511628211ULL;
                                            }
                                        }
                                        bool tupleHit = false;
                                        if (useTupleCache) {
                                            const auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                            if (slot.count == nBindings) {
                                                tupleHit = true;
                                                for (std::size_t bi = 0; bi < nBindings; ++bi) {
                                                    if (slot.valBits[bi] != bits[bi]) { tupleHit = false; break; }
                                                }
                                                if (tupleHit) w = slot.weight;
                                            }
                                        }
                                        if (!tupleHit) {
                                            const double mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                            if (!std::isfinite(mRate) || mRate < 0.0) {
                                                refuse("scoped function rate must be finite and non-negative");
                                            }
                                            w = (mRate * rule.volume_factor) / rule.symmetry_divisor;
                                            if (useTupleCache) {
                                                auto& slot = tupleTbl[static_cast<std::size_t>(h) & 63u];
                                                slot.valBits = bits;
                                                slot.weight = w;
                                                slot.count = static_cast<std::uint8_t>(nBindings);
                                            }
                                        }
                                        cCache[cid] = LocalComplexCacheEntry{ep, w};
                                    }
                                    weights.push_back(w);
                                    prop += w;
                                }
                            } else {
                            const double baseRate = (!hasLocalFuncs) ? evalGlobalRate() : rate;
                            for (const auto p : parts) {
                                double mRate = baseRate;
                                if (hasLocalFuncs && prep.isDynamic) {
                                    ParticleId cachedComplexAnchor{};
                                    for (const auto& lb : rule.local_observable_bindings) {
                                        if (lb.reactant_node != 0 || lb.observable_index >= observables.size()) {
                                            refuse("invalid scoped observable binding");
                                        }
                                        const auto& obsDef = observables[lb.observable_index];
                                        if (!lb.molecule_scope && p != cachedComplexAnchor) {
                                            state.complexMembers(p, scratchMembers);
                                            cachedComplexAnchor = p;
                                        } else if (lb.molecule_scope) {
                                            scratchMembers.clear();
                                        }
                                        const double localVal = evaluateObservableLocally(
                                            obsDef, scratchMembers, p, lb.molecule_scope);
                                        setLocalObsEnv(lb.slot, localVal);
                                    }
                                    mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                    if (!std::isfinite(mRate) || mRate < 0.0) {
                                        refuse("scoped function rate must be finite and non-negative");
                                    }
                                    mRate *= rule.volume_factor;
                                }
                                const double w = mRate / rule.symmetry_divisor;
                                weights.push_back(w);
                                prop += w;
                            }
                            }
                            ruleUsedInc[index] = 2;
                            matches.emplace_back();
                            rulePropensities[index] = prop;
                            total += prop;
                            continue;
                        } else if (plan.kind == RuleIncPlan::Kind::SingleNodeFactored) {
                            const auto& l0 = incIndex.singleList(plan.list0);
                            if (!plan.collapse0 || (!l0.isDupSites() && l0.boundParticles().empty())) {
                                incCount = l0.size();
                                handledInc = true;
                            }
                        } else if (plan.kind == RuleIncPlan::Kind::TwoNodeFactoredUnbound) {
                            const auto& l0 = incIndex.singleList(plan.list0);
                            const auto& l1 = incIndex.singleList(plan.list1);
                            if (!l0.isDupSites() && !l1.isDupSites() &&
                                l0.boundParticles().empty() && l1.boundParticles().empty()) {
                                const std::size_t c0 = l0.size();
                                const std::size_t c1 = l1.size();
                                if (c0 == 0 || c1 <= std::numeric_limits<std::size_t>::max() / c0) {
                                    incCount = c0 * c1;
                                    handledInc = true;
                                }
                            }
                        } else if (plan.kind == RuleIncPlan::Kind::TwoNodeSameComplex) {
                            incCount = static_cast<std::size_t>(incIndex.complexPairSum(plan.complexPair));
                            handledInc = true;
                        } else if (plan.kind == RuleIncPlan::Kind::TwoNodeIndep) {
                            const auto& l0 = incIndex.singleList(plan.list0);
                            const auto& l1 = incIndex.singleList(plan.list1);
                            const std::size_t c0 = l0.size();
                            const std::size_t c1 = l1.size();
                            if (c0 == 0 || c1 <= std::numeric_limits<std::size_t>::max() / c0) {
                                incCount = computeTwoNodeIncCount(plan);
                                handledInc = true;
                            }
                        }
                        if (handledInc) {
                            const double effRate = (incCount > 0) ? (evalGlobalRate() * plan.extraVolFactor) : 0.0;
                            const double prop = rule.total_rate
                                ? (incCount > 0 ? effRate : 0.0)
                                : (effRate * static_cast<double>(incCount) / rule.symmetry_divisor);
                            currentRates[index] = prop;
                            ruleIncCounts[index] = incCount;
                            ruleUsedInc[index] = 1;
                            matches.emplace_back();
                            rulePropensities[index] = prop;
                            total += prop;
                            continue;
                        }
                    }
                    // PERF-01 / RULEHUB-06: O(N) independent counting & exact uniform
                    // sampling for disconnected single-molecule reactants (including
                    // same-type pairs, interchangeable pairs, duplicate sites, and
                    // DifferentComplex molecularity).
                    const bool populationMap = rule.annotations.count("bng.population_map_index") != 0;
                    bool hasHierarchyCheckedTransport =
                        !model.compartments.empty() && !rule.surface_transports.empty();
                    if (!model.compartments.empty() && !hasHierarchyCheckedTransport) {
                        for (const auto& action : rule.actions) {
                            if (action.kind == ActionKind::SetCompartment &&
                                action.target_node < rule.pattern.nodes.size()) {
                                hasHierarchyCheckedTransport = true;
                                break;
                            }
                        }
                    }
                    const bool canUseIndependent =
                        !populationMap && !rule.match_once && rule.filters.empty() &&
                        rule.product_molecularity.empty() && !rule.has_unqualified_compartments &&
                        rule.destroy_complex_patterns.empty() && !hasLocalFuncs &&
                        !rule.runtime_arrhenius.enabled && !hasHierarchyCheckedTransport &&
                        rule.pattern.nodes.size() <= 2 &&
                        (model.compartments.empty() || rule.pattern.nodes.size() <= 1);
                    if (canUseIndependent) {
                        const auto* relPtr =
                            ruleNeedsUnmodDedup[index] ? &ruleRelevantSites[index] : nullptr;
                        if (matcher.countIndependentInto(rule.pattern, state, relPtr, indepScratch)) {
                            const auto& independent = indepScratch;
                            std::vector<Embedding> sampled;
                            if (independent.count > 0) {
                                std::uint64_t auxWord = output.event_count * 65536ULL +
                                                        static_cast<std::uint64_t>(index) * 128ULL;
                                auto drawIndex = [&](std::size_t bound) -> std::size_t {
                                    const double u = rng.uniformOpen01(
                                        layout.word(RngPurpose::Auxiliary, auxWord++));
                                    std::size_t pick = static_cast<std::size_t>(
                                        u * static_cast<double>(bound));
                                    if (pick >= bound) pick = bound - 1;
                                    return pick;
                                };
                                const std::size_t nNodes = rule.pattern.nodes.size();
                                std::array<std::size_t, 4> picksStack{0, 0, 0, 0};
                                std::vector<std::size_t> picksHeap;
                                std::size_t* picks = picksStack.data();
                                if (nNodes > picksStack.size()) {
                                    picksHeap.assign(nNodes, 0);
                                    picks = picksHeap.data();
                                }
                                if (nNodes == 2 &&
                                    (independent.different_complex || independent.same_type_pair)) {
                                    const auto& c0 = independent.pools[0].particles;
                                    const auto& c1 = independent.pools[1].particles;
                                    auto pairKey = [&](ParticleId p) -> std::uint32_t {
                                        return independent.different_complex
                                            ? state.complexIdAtSlot(p.index) : p.index;
                                    };
                                    bool picked = false;
                                    for (int attempt = 0; attempt < 32; ++attempt) {
                                        const std::size_t i0 = drawIndex(c0.size());
                                        const std::size_t i1 = drawIndex(c1.size());
                                        if (pairKey(c0[i0]) != pairKey(c1[i1])) {
                                            picks[0] = i0;
                                            picks[1] = i1;
                                            picked = true;
                                            break;
                                        }
                                    }
                                    if (!picked) {
                                        // Exact O(N) bucket-weighted fallback (zero bias even near gelation).
                                        const std::uint32_t ep = nextFactEpoch();
                                        for (const auto p : c1) {
                                            const std::uint32_t k = pairKey(p);
                                            if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                                            else ++factVal[k];
                                        }
                                        const std::size_t orderedTotal = independent.interchangeable_pair
                                            ? (independent.count * 2) : independent.count;
                                        std::size_t target = drawIndex(orderedTotal);
                                        std::size_t chosen0 = 0;
                                        for (std::size_t i = 0; i < c0.size(); ++i) {
                                            const std::uint32_t k = pairKey(c0[i]);
                                            const std::size_t f1 = (factStamp[k] == ep) ? factVal[k] : 0;
                                            const std::size_t validPartners = c1.size() - f1;
                                            if (target < validPartners) {
                                                chosen0 = i;
                                                break;
                                            }
                                            target -= validPartners;
                                        }
                                        const auto key0 = pairKey(c0[chosen0]);
                                        std::size_t chosen1 = 0;
                                        for (std::size_t j = 0; j < c1.size(); ++j) {
                                            if (pairKey(c1[j]) == key0) continue;
                                            if (target == 0) {
                                                chosen1 = j;
                                                break;
                                            }
                                            --target;
                                        }
                                        picks[0] = chosen0;
                                        picks[1] = chosen1;
                                    }
                                } else {
                                    for (std::size_t node = 0; node < nNodes; ++node) {
                                        picks[node] = drawIndex(independent.pools[node].particles.size());
                                    }
                                }
                                std::vector<ParticleId> selected;
                                std::vector<TypeId> types;
                                selected.reserve(nNodes);
                                types.reserve(nNodes);
                                bool anyMaps = false;
                                for (std::size_t node = 0; node < nNodes; ++node) {
                                    const auto& pool = independent.pools[node];
                                    const auto particle = pool.particles[picks[node]];
                                    selected.push_back(particle);
                                    types.push_back(state.typeAtSlot(particle.index));
                                    if (pool.hasFlatSiteMaps() || pool.single_mentioned_site != 0xFFFFu) {
                                        anyMaps = true;
                                    }
                                }
                                if (anyMaps) {
                                    std::vector<std::vector<std::uint16_t>> smaps(nNodes);
                                    for (std::size_t node = 0; node < nNodes; ++node) {
                                        const auto& pool = independent.pools[node];
                                        if (pool.hasFlatSiteMaps()) {
                                            const std::size_t stride = pool.site_map_stride;
                                            const std::size_t off = picks[node] * stride;
                                            smaps[node].assign(
                                                pool.flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off),
                                                pool.flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off + stride));
                                        } else if (pool.single_mentioned_site != 0xFFFFu) {
                                            const auto& mt = model.molecule_types.at(types[node]);
                                            smaps[node].resize(mt.sites.size());
                                            std::iota(smaps[node].begin(), smaps[node].end(), static_cast<std::uint16_t>(0));
                                            smaps[node][pool.single_mentioned_site] =
                                                pool.concrete_sites[picks[node]];
                                        }
                                    }
                                    sampled.emplace_back(std::move(selected), std::move(types), std::move(smaps));
                                } else {
                                    sampled.emplace_back(std::move(selected), std::move(types));
                                }
                            }
                            const double effRate = (independent.count > 0) ? evalGlobalRate() : 0.0;
                            const double prop = rule.total_rate
                                ? (independent.count > 0 ? effRate : 0.0)
                                : (effRate * static_cast<double>(independent.count) / rule.symmetry_divisor);
                            currentRates[index] = prop;
                            matches.push_back(std::move(sampled));
                            rulePropensities[index] = prop;
                            total += prop;
                            continue;
                        }
                    }

                    // O(N) Factored Disconnected Multi-Reactant Fast Path (A02-10, NFN-BUG-03,
                    // A19-BUG-04, BUG-A20-04, A04-11): handles 2-body and 3-body disconnected
                    // single-molecule rules with MatchOnce/catalysts, DestroyComplex, reactant-only
                    // filters, compartments/has_unqualified_compartments, and signature-grouped
                    // runtime_arrhenius without ever materializing O(N^2) or O(N^3) Cartesian products.
                    const std::size_t nReactNodes = rule.pattern.nodes.size();
                    bool hasProductFiltersForFast = false;
                    for (const auto& f : rule.filters) {
                        if (f.products) { hasProductFiltersForFast = true; break; }
                    }
                    bool prodMolTrivialForFast = rule.product_molecularity.empty();
                    if (!prodMolTrivialForFast) {
                        bool modifiesConn = false;
                        for (const auto& act : rule.actions) {
                            if (act.kind == ActionKind::Bind || act.kind == ActionKind::Unbind ||
                                act.kind == ActionKind::Destroy || act.kind == ActionKind::DestroyComplex) {
                                modifiesConn = true;
                                break;
                            }
                        }
                        if (!modifiesConn) {
                            prodMolTrivialForFast = true;
                            for (const auto& pmc : rule.product_molecularity) {
                                if (pmc.kind != MolecularityKind::DifferentComplex) {
                                    prodMolTrivialForFast = false;
                                    break;
                                }
                                bool inReact = false;
                                for (const auto& rmc : rule.pattern.molecularity) {
                                    if (rmc.kind == MolecularityKind::DifferentComplex &&
                                        ((rmc.left == pmc.left && rmc.right == pmc.right) ||
                                         (rmc.left == pmc.right && rmc.right == pmc.left))) {
                                        inReact = true;
                                        break;
                                    }
                                }
                                if (!inReact) { prodMolTrivialForFast = false; break; }
                            }
                        }
                    }
                    bool allMolDiffComplex = true;
                    for (const auto& mc : rule.pattern.molecularity) {
                        if (mc.kind != MolecularityKind::DifferentComplex) {
                            allMolDiffComplex = false;
                            break;
                        }
                    }
                    const bool tryFactoredDisconnected =
                        !populationMap && !hasLocalFuncs && !hasProductFiltersForFast &&
                        !hasHierarchyCheckedTransport && prodMolTrivialForFast && allMolDiffComplex &&
                        ((nReactNodes == 1 && !rule.runtime_arrhenius.enabled) ||
                         nReactNodes == 2 ||
                         (nReactNodes == 3 && !rule.runtime_arrhenius.enabled)) &&
                        rule.reactant_pattern_offsets.size() == nReactNodes &&
                        rule.pattern.bonds.empty() && rule.pattern.aliases.empty() &&
                        rule.pattern.connected_to.empty() &&
                        !(rule.runtime_arrhenius.enabled && rule.total_rate);
                    if (tryFactoredDisconnected) {
                        auto hasDiffPairFast = [&](std::size_t a, std::size_t b) -> bool {
                            for (const auto& mc : rule.pattern.molecularity) {
                                if (mc.kind == MolecularityKind::DifferentComplex &&
                                    ((mc.left == a && mc.right == b) || (mc.left == b && mc.right == a))) {
                                    return true;
                                }
                            }
                            return false;
                        };
                        bool pairwiseOk = true;
                        bool allPairwiseDiff = true;
                        for (std::size_t a = 0; a < nReactNodes; ++a) {
                            for (std::size_t b = a + 1; b < nReactNodes; ++b) {
                                if (!hasDiffPairFast(a, b)) allPairwiseDiff = false;
                            }
                        }
                        bool anySameType = false;
                        bool allSameType = true;
                        for (std::size_t a = 0; a < nReactNodes; ++a) {
                            for (std::size_t b = a + 1; b < nReactNodes; ++b) {
                                if (rule.pattern.nodes[a].molecule_type == rule.pattern.nodes[b].molecule_type)
                                    anySameType = true;
                                else
                                    allSameType = false;
                            }
                        }
                        if (!allPairwiseDiff &&
                            (!rule.pattern.molecularity.empty() || (anySameType && !allSameType))) {
                            pairwiseOk = false;
                        }
                        std::size_t interDiv = 1;
                        std::vector<std::size_t> copyFromNode(nReactNodes, nReactNodes);
                        if (pairwiseOk && !rule.pattern.interchangeable.empty()) {
                            std::vector<bool> seen(nReactNodes, false);
                            for (const auto& grp : rule.pattern.interchangeable) {
                                if (grp.size() < 2 || grp.size() > nReactNodes) { pairwiseOk = false; break; }
                                std::size_t rep = nReactNodes;
                                for (const auto idx : grp) {
                                    if (idx >= nReactNodes || seen[idx]) { pairwiseOk = false; break; }
                                    seen[idx] = true;
                                    if (rep == nReactNodes) rep = idx;
                                    else copyFromNode[idx] = rep;
                                }
                                if (!pairwiseOk) break;
                                for (std::size_t f = 2; f <= grp.size(); ++f) interDiv *= f;
                            }
                        }
                        std::vector<bool> collapseByComplex(nReactNodes, false);
                        for (std::size_t ni = 0; ni < nReactNodes; ++ni) {
                            if (rule.match_once &&
                                (rule.reactant_match_once.empty() ||
                                 (ni < rule.reactant_match_once.size() && rule.reactant_match_once[ni]))) {
                                collapseByComplex[ni] = true;
                            }
                        }
                        for (const auto pi : rule.destroy_complex_patterns) {
                            if (pi < nReactNodes) collapseByComplex[pi] = true;
                        }
                        // Only allow collapseByComplex when all pairs have DifferentComplex
                        // (so per-reactant complex deduplication commutes with tuple validity).
                        if (!allPairwiseDiff) {
                            for (bool c : collapseByComplex) {
                                if (c) { pairwiseOk = false; break; }
                            }
                        }
                        // For signature-grouped runtime_arrhenius, require no per-complex collapse.
                        if (rule.runtime_arrhenius.enabled) {
                            for (bool c : collapseByComplex) {
                                if (c) { pairwiseOk = false; break; }
                            }
                        }

                        if (pairwiseOk) {
                            if (rawPoolsScratch.size() < nReactNodes) rawPoolsScratch.resize(nReactNodes);
                            auto& rawPools = rawPoolsScratch;
                            bool collectedOk = true;
                            bool anyPoolEmpty = false;
                            for (std::size_t ni = 0; ni < nReactNodes; ++ni) {
                                if (copyFromNode[ni] < ni) {
                                    rawPools[ni] = rawPools[copyFromNode[ni]];
                                    if (rawPools[ni].particles.empty()) { anyPoolEmpty = true; break; }
                                    continue;
                                }
                                const std::vector<std::uint16_t>* relSitesPtr =
                                    (ruleNeedsUnmodDedup[index] && ni < ruleRelevantSites[index].size())
                                        ? &ruleRelevantSites[index][ni]
                                        : nullptr;
                                if (!matcher.collectSingleNodeCandidates(
                                        rule.pattern, ni, state, relSitesPtr, rawPools[ni])) {
                                    collectedOk = false;
                                    break;
                                }
                                // Apply species-level compartment constraint for this single-molecule node.
                                for (const auto& [scNode, reqSc] : rule.pattern.species_compartments) {
                                    if (scNode != ni) continue;
                                    auto& pool = rawPools[ni];
                                    const std::size_t smStride = pool.site_map_stride;
                                    const bool hasFlat = pool.hasFlatSiteMaps();
                                    std::size_t write = 0;
                                    for (std::size_t k = 0; k < pool.particles.size(); ++k) {
                                        if (complexSpeciesCompartmentLocal(pool.particles[k], scratchMembers) != reqSc) {
                                            continue;
                                        }
                                        if (write != k) {
                                            pool.particles[write] = pool.particles[k];
                                            if (hasFlat) {
                                                std::copy_n(
                                                    pool.flat_site_maps.data() + k * smStride,
                                                    smStride,
                                                    pool.flat_site_maps.data() + write * smStride);
                                            }
                                            if (!pool.concrete_sites.empty()) pool.concrete_sites[write] = pool.concrete_sites[k];
                                        }
                                        ++write;
                                    }
                                    pool.particles.resize(write);
                                    if (hasFlat) pool.flat_site_maps.resize(write * smStride);
                                    if (!pool.concrete_sites.empty()) pool.concrete_sites.resize(write);
                                }
                                // Apply reactant-scoped include/exclude filters in O(N_i) with complexId memoization.
                                for (const auto& filter : rule.filters) {
                                    if (filter.products || filter.reactant_node_offset != ni) continue;
                                    auto& pool = rawPools[ni];
                                    const std::size_t smStride = pool.site_map_stride;
                                    const bool hasFlat = pool.hasFlatSiteMaps();
                                    const std::uint32_t fEp = nextFactEpoch();
                                    std::size_t write = 0;
                                    for (std::size_t k = 0; k < pool.particles.size(); ++k) {
                                        const auto pid = pool.particles[k];
                                        const auto cid = state.complexIdAtSlot(pid.index);
                                        bool ok = true;
                                        if (factStamp[cid] == fEp) {
                                            ok = (factVal[cid] != 0);
                                        } else {
                                            state.complexMembers(pid, scratchMembers);
                                            bool anyM = false;
                                            for (const auto& fPat : filter.patterns) {
                                                if (matcher.hasMatchInParticles(fPat, state, scratchMembers)) {
                                                    anyM = true;
                                                    break;
                                                }
                                            }
                                            ok = filter.include ? anyM : !anyM;
                                            factStamp[cid] = fEp;
                                            factVal[cid] = ok ? 1 : 0;
                                        }
                                        if (!ok) continue;
                                        if (write != k) {
                                            pool.particles[write] = pool.particles[k];
                                            if (hasFlat) {
                                                std::copy_n(
                                                    pool.flat_site_maps.data() + k * smStride,
                                                    smStride,
                                                    pool.flat_site_maps.data() + write * smStride);
                                            }
                                            if (!pool.concrete_sites.empty()) pool.concrete_sites[write] = pool.concrete_sites[k];
                                        }
                                        ++write;
                                    }
                                    pool.particles.resize(write);
                                    if (hasFlat) pool.flat_site_maps.resize(write * smStride);
                                    if (!pool.concrete_sites.empty()) pool.concrete_sites.resize(write);
                                }
                                if (rawPools[ni].particles.empty()) { anyPoolEmpty = true; break; }
                            }

                            if (collectedOk && anyPoolEmpty) {
                                matches.emplace_back();
                                rulePropensities[index] = 0.0;
                                continue;
                            }

                            if (collectedOk) {
                                // Build deduplicated index lists per node (zero per-group heap allocs).
                                if (dedupPoolsScratch.size() < nReactNodes) dedupPoolsScratch.resize(nReactNodes);
                                auto& pools = dedupPoolsScratch;
                                const bool useComplexKey = allPairwiseDiff;
                                for (std::size_t ni = 0; ni < nReactNodes; ++ni) {
                                    if (copyFromNode[ni] < ni) {
                                        pools[ni] = pools[copyFromNode[ni]];
                                        continue;
                                    }
                                    const auto& rp = rawPools[ni];
                                    auto& dp = pools[ni];
                                    dp.repRaw.clear();
                                    dp.keys.clear();
                                    dp.collapsed = false;
                                    const std::size_t rpSz = rp.particles.size();
                                    if (collapseByComplex[ni]) {
                                        dp.collapsed = true;
                                        dp.repRaw.reserve(rpSz);
                                        dp.keys.reserve(rpSz);
                                        dp.groupHead.clear();
                                        dp.groupTail.clear();
                                        dp.groupCount.clear();
                                        dp.groupHead.reserve(rpSz);
                                        dp.groupTail.reserve(rpSz);
                                        dp.groupCount.reserve(rpSz);
                                        dp.nextInGroup.assign(rpSz, std::numeric_limits<std::size_t>::max());
                                        const std::uint32_t ep = nextFactEpoch();
                                        for (std::size_t k = 0; k < rpSz; ++k) {
                                            const std::uint32_t cid = state.complexIdAtSlot(rp.particles[k].index);
                                            if (factStamp[cid] != ep) {
                                                const std::size_t slot = dp.repRaw.size();
                                                factStamp[cid] = ep;
                                                factVal[cid] = slot;
                                                dp.repRaw.push_back(k);
                                                dp.keys.push_back(cid);
                                                dp.groupHead.push_back(k);
                                                dp.groupTail.push_back(k);
                                                dp.groupCount.push_back(1);
                                            } else {
                                                const std::size_t slot = factVal[cid];
                                                dp.nextInGroup[dp.groupTail[slot]] = k;
                                                dp.groupTail[slot] = k;
                                                ++dp.groupCount[slot];
                                            }
                                        }
                                    } else {
                                        dp.repRaw.resize(rpSz);
                                        dp.keys.resize(rpSz);
                                        for (std::size_t k = 0; k < rpSz; ++k) {
                                            dp.repRaw[k] = k;
                                            dp.keys[k] = useComplexKey
                                                ? state.complexIdAtSlot(rp.particles[k].index)
                                                : rp.particles[k].index;
                                        }
                                    }
                                }

                                std::uint64_t auxWord = output.event_count * 65536ULL +
                                                        static_cast<std::uint64_t>(index) * 128ULL;
                                auto drawIndex = [&](std::size_t bound) -> std::size_t {
                                    const double u = rng.uniformOpen01(
                                        layout.word(RngPurpose::Auxiliary, auxWord++));
                                    std::size_t pick = static_cast<std::size_t>(
                                        u * static_cast<double>(bound));
                                    if (pick >= bound) pick = bound - 1;
                                    return pick;
                                };
                                auto buildEmbeddingFromRaw = [&](const std::vector<std::size_t>& rawIdx) -> Embedding {
                                    std::vector<ParticleId> sel;
                                    std::vector<TypeId> types;
                                    sel.reserve(nReactNodes);
                                    types.reserve(nReactNodes);
                                    bool anyMaps = false;
                                    for (std::size_t ni = 0; ni < nReactNodes; ++ni) {
                                        const auto p = rawPools[ni].particles[rawIdx[ni]];
                                        sel.push_back(p);
                                        types.push_back(state.typeAtSlot(p.index));
                                        if (rawPools[ni].hasFlatSiteMaps() ||
                                            rawPools[ni].single_mentioned_site != 0xFFFFu) {
                                            anyMaps = true;
                                        }
                                    }
                                    if (!anyMaps) {
                                        return Embedding(std::move(sel), std::move(types));
                                    }
                                    std::vector<std::vector<std::uint16_t>> smaps(nReactNodes);
                                    for (std::size_t ni = 0; ni < nReactNodes; ++ni) {
                                        if (rawPools[ni].hasFlatSiteMaps()) {
                                            const std::size_t stride = rawPools[ni].site_map_stride;
                                            const std::size_t off = rawIdx[ni] * stride;
                                            smaps[ni].assign(
                                                rawPools[ni].flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off),
                                                rawPools[ni].flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off + stride));
                                        } else {
                                            const auto& mt = model.molecule_types.at(types[ni]);
                                            smaps[ni].resize(mt.sites.size());
                                            std::iota(smaps[ni].begin(), smaps[ni].end(), static_cast<std::uint16_t>(0));
                                            if (rawPools[ni].single_mentioned_site != 0xFFFFu) {
                                                smaps[ni][rawPools[ni].single_mentioned_site] =
                                                    rawPools[ni].concrete_sites[rawIdx[ni]];
                                            }
                                        }
                                    }
                                    return Embedding(std::move(sel), std::move(types), std::move(smaps));
                                };
                                auto resolveDedupToRaw = [&](std::size_t ni, std::size_t dedupIdx) -> std::size_t {
                                    const auto& dp = pools[ni];
                                    if (!dp.collapsed) return dp.repRaw[dedupIdx];
                                    const std::size_t cnt = dp.groupCount[dedupIdx];
                                    if (cnt <= 1) return dp.repRaw[dedupIdx];
                                    std::size_t step = drawIndex(cnt);
                                    std::size_t cur = dp.groupHead[dedupIdx];
                                    while (step-- > 0) cur = dp.nextInGroup[cur];
                                    return cur;
                                };

                                bool binds01 = false;
                                for (const auto& act : rule.actions) {
                                    if (act.kind == ActionKind::Bind &&
                                        ((act.target_node == 0 && act.partner_node == 1) ||
                                         (act.target_node == 1 && act.partner_node == 0))) {
                                        binds01 = true;
                                        break;
                                    }
                                }
                                auto directBondCompValid = [&](CompartmentId c0, CompartmentId c1) -> bool {
                                    if (model.compartments.empty() || c0 == c1) return true;
                                    if (is3DSeparatedByHierarchy(c0, c1)) return false;
                                    if (c0 < model.compartments.size() && model.compartments[c0].dimensions == 2 &&
                                        !isSurfaceAdjacentTo(c0, c1)) return false;
                                    if (c1 < model.compartments.size() && model.compartments[c1].dimensions == 2 &&
                                        !isSurfaceAdjacentTo(c1, c0)) return false;
                                    return true;
                                };
                                auto countDistinctPairs = [&](const std::vector<std::size_t>& idxA,
                                                              const std::vector<std::uint32_t>& keysA,
                                                              const std::vector<std::size_t>& idxB,
                                                              const std::vector<std::uint32_t>& keysB,
                                                              bool sameListHalf) -> std::size_t {
                                    const std::size_t szA = idxA.size();
                                    const std::size_t szB = idxB.size();
                                    if (szA == 0 || szB == 0) return 0;
                                    if (!allPairwiseDiff && !anySameType) {
                                        return sameListHalf ? (szA * szB / 2) : (szA * szB);
                                    }
                                    const std::uint32_t ep = nextFactEpoch();
                                    std::size_t invalid = 0;
                                    if (sameListHalf) {
                                        factTouched.clear();
                                        for (const auto i : idxA) {
                                            const std::uint32_t k = keysA[i];
                                            if (factStamp[k] != ep) {
                                                factStamp[k] = ep;
                                                factVal[k] = 1;
                                                factTouched.push_back(k);
                                            } else {
                                                ++factVal[k];
                                            }
                                        }
                                        for (const auto k : factTouched) {
                                            const std::size_t f = factVal[k];
                                            invalid += f * f;
                                        }
                                        const std::size_t ord = (szA * szA >= invalid) ? (szA * szA - invalid) : 0;
                                        return ord / 2;
                                    }
                                    if (szA <= szB) {
                                        for (const auto i : idxA) {
                                            const std::uint32_t k = keysA[i];
                                            if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                                            else ++factVal[k];
                                        }
                                        for (const auto j : idxB) {
                                            const std::uint32_t k = keysB[j];
                                            if (factStamp[k] == ep) invalid += factVal[k];
                                        }
                                    } else {
                                        for (const auto j : idxB) {
                                            const std::uint32_t k = keysB[j];
                                            if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                                            else ++factVal[k];
                                        }
                                        for (const auto i : idxA) {
                                            const std::uint32_t k = keysA[i];
                                            if (factStamp[k] == ep) invalid += factVal[k];
                                        }
                                    }
                                    return (szA * szB >= invalid) ? (szA * szB - invalid) : 0;
                                };
                                auto sampleDistinctPair = [&](const std::vector<std::size_t>& idxA,
                                                              const std::vector<std::uint32_t>& keysA,
                                                              const std::vector<std::size_t>& idxB,
                                                              const std::vector<std::uint32_t>& keysB,
                                                              std::size_t orderedTotal) -> std::pair<std::size_t, std::size_t> {
                                    if (!allPairwiseDiff && !anySameType) {
                                        return {idxA[drawIndex(idxA.size())], idxB[drawIndex(idxB.size())]};
                                    }
                                    for (int attempt = 0; attempt < 32; ++attempt) {
                                        const std::size_t iA = idxA[drawIndex(idxA.size())];
                                        const std::size_t iB = idxB[drawIndex(idxB.size())];
                                        if (keysA[iA] != keysB[iB]) return {iA, iB};
                                    }
                                    const std::uint32_t ep = nextFactEpoch();
                                    for (const auto j : idxB) {
                                        const std::uint32_t k = keysB[j];
                                        if (factStamp[k] != ep) { factStamp[k] = ep; factVal[k] = 1; }
                                        else ++factVal[k];
                                    }
                                    std::size_t target = drawIndex(orderedTotal);
                                    std::size_t chosenA = idxA.front();
                                    for (const auto i : idxA) {
                                        const std::uint32_t k = keysA[i];
                                        const std::size_t f = (factStamp[k] == ep) ? factVal[k] : 0;
                                        const std::size_t validB = idxB.size() - f;
                                        if (target < validB) { chosenA = i; break; }
                                        target -= validB;
                                    }
                                    const std::uint32_t kA = keysA[chosenA];
                                    std::size_t chosenB = idxB.front();
                                    for (const auto j : idxB) {
                                        if (keysB[j] == kA) continue;
                                        if (target == 0) { chosenB = j; break; }
                                        --target;
                                    }
                                    return {chosenA, chosenB};
                                };

                                bool handledFactored = false;
                                if (nReactNodes == 1) {
                                    const std::size_t validCount = pools[0].repRaw.size();
                                    std::vector<Embedding> sampled;
                                    double prop = 0.0;
                                    if (validCount > 0) {
                                        const double effRate = evalGlobalRate();
                                        prop = rule.total_rate
                                            ? effRate
                                            : (effRate * static_cast<double>(validCount) / rule.symmetry_divisor);
                                        if (prop > 0.0) {
                                            const std::size_t d0 = drawIndex(validCount);
                                            sampled.push_back(buildEmbeddingFromRaw({resolveDedupToRaw(0, d0)}));
                                        }
                                    }
                                    currentRates[index] = prop;
                                    matches.push_back(std::move(sampled));
                                    rulePropensities[index] = prop;
                                    total += prop;
                                    handledFactored = true;
                                } else if (nReactNodes == 2 && rule.runtime_arrhenius.enabled) {
                                    // A04-11: Signature-grouped O(N) runtime Arrhenius for bimolecular rules!
                                    if (!allEnergyPatternsStatic || arrDeltaGCache.size() > 65536) {
                                        arrDeltaGCache.clear();
                                    }
                                    struct SigGroup {
                                        CompartmentId speciesComp{0};
                                        CompartmentId molComp{0};
                                        std::vector<std::size_t> indices;
                                    };
                                    bool sigOk = true;
                                    std::vector<std::vector<SigGroup>> nodeGroups(2);
                                    const bool interPair = (interDiv == 2);
                                    auto buildParticleSig = [&](std::size_t ni, std::size_t rawIdx,
                                                                std::vector<std::uint32_t>& outSig,
                                                                CompartmentId& outSpeciesComp,
                                                                CompartmentId& outMolComp) -> bool {
                                        outSig.clear();
                                        const ParticleId root = rawPools[ni].particles[rawIdx];
                                        outMolComp = model.compartments.empty() ? 0 : state.compartmentAtSlot(root.index);
                                        outSpeciesComp = model.compartments.empty()
                                            ? 0 : complexSpeciesCompartmentLocal(root, scratchMembers);
                                        outSig.push_back(outSpeciesComp);
                                        outSig.push_back(outMolComp);
                                        if (rawPools[ni].hasFlatSiteMaps()) {
                                            const std::size_t stride = rawPools[ni].site_map_stride;
                                            const std::size_t off = rawIdx * stride;
                                            outSig.push_back(static_cast<std::uint32_t>(stride));
                                            for (std::size_t si = 0; si < stride; ++si) {
                                                outSig.push_back(rawPools[ni].flat_site_maps[off + si]);
                                            }
                                        } else if (rawPools[ni].single_mentioned_site != 0xFFFFu) {
                                            outSig.push_back(1u);
                                            outSig.push_back(rawPools[ni].concrete_sites[rawIdx]);
                                        } else {
                                            outSig.push_back(0u);
                                        }
                                        const std::size_t cap = state.capacity();
                                        if (arrVisitEpoch.size() < cap) {
                                            arrVisitEpoch.resize(cap, 0);
                                            arrVisitLocalId.resize(cap, 0);
                                        }
                                        if (++arrCurrentEpoch == 0) {
                                            std::fill(arrVisitEpoch.begin(), arrVisitEpoch.end(), 0);
                                            arrCurrentEpoch = 1;
                                        }
                                        arrNeighbors.clear();
                                        arrDepths.clear();
                                        arrVisitEpoch[root.index] = arrCurrentEpoch;
                                        arrVisitLocalId[root.index] = 0;
                                        arrNeighbors.push_back(root);
                                        arrDepths.push_back(0);
                                        const std::size_t maxR = allEnergyPatternsLocal
                                            ? maxEnergyPatternRadius : static_cast<std::size_t>(64);
                                        for (std::size_t h = 0; h < arrNeighbors.size(); ++h) {
                                            if (!allEnergyPatternsLocal && arrNeighbors.size() > 64) return false;
                                            const std::size_t d = arrDepths[h];
                                            if (allEnergyPatternsLocal && d >= maxR) continue;
                                            const auto cur = arrNeighbors[h];
                                            const std::size_t sc = model.molecule_types.at(state.type(cur)).sites.size();
                                            for (std::size_t s = 0; s < sc; ++s) {
                                                const auto site = static_cast<std::uint16_t>(s);
                                                if (!state.bound(cur, site)) continue;
                                                const auto partner = state.bond(cur, site).particle;
                                                if (!state.alive(partner) || arrVisitEpoch[partner.index] == arrCurrentEpoch) continue;
                                                arrVisitEpoch[partner.index] = arrCurrentEpoch;
                                                arrVisitLocalId[partner.index] = static_cast<std::uint32_t>(arrNeighbors.size());
                                                arrNeighbors.push_back(partner);
                                                arrDepths.push_back(d + 1);
                                                if (!allEnergyPatternsLocal && arrNeighbors.size() > 64) return false;
                                            }
                                        }
                                        outSig.push_back(static_cast<std::uint32_t>(arrNeighbors.size()));
                                        for (const auto p : arrNeighbors) {
                                            const auto t = state.type(p);
                                            const auto& mt = model.molecule_types.at(t);
                                            outSig.push_back(t);
                                            outSig.push_back(state.compartment(p));
                                            for (std::size_t s = 0; s < mt.sites.size(); ++s) {
                                                const auto site = static_cast<std::uint16_t>(s);
                                                outSig.push_back(mt.sites[s].states.empty()
                                                    ? 0u : static_cast<std::uint32_t>(state.siteState(p, site) + 1));
                                                if (!state.bound(p, site)) {
                                                    outSig.push_back(0u);
                                                } else {
                                                    const auto b = state.bond(p, site);
                                                    if (arrVisitEpoch[b.particle.index] == arrCurrentEpoch) {
                                                        outSig.push_back(1u);
                                                        outSig.push_back(arrVisitLocalId[b.particle.index]);
                                                        outSig.push_back(b.site);
                                                    } else {
                                                        outSig.push_back(2u);
                                                    }
                                                }
                                            }
                                        }
                                        return true;
                                    };
                                    std::vector<std::uint32_t> tmpSig;
                                    for (std::size_t ni = 0; ni < 2 && sigOk; ++ni) {
                                        if (ni == 1 && interPair) {
                                            nodeGroups[1] = nodeGroups[0];
                                            break;
                                        }
                                        std::unordered_map<std::vector<std::uint32_t>, std::size_t, VecU32Hash> sigToIdx;
                                        for (std::size_t k = 0; k < pools[ni].repRaw.size(); ++k) {
                                            CompartmentId sc = 0, mc = 0;
                                            if (!buildParticleSig(ni, pools[ni].repRaw[k], tmpSig, sc, mc)) {
                                                sigOk = false;
                                                break;
                                            }
                                            auto it = sigToIdx.find(tmpSig);
                                            if (it == sigToIdx.end()) {
                                                const std::size_t gIdx = nodeGroups[ni].size();
                                                sigToIdx.emplace(tmpSig, gIdx);
                                                nodeGroups[ni].push_back(SigGroup{sc, mc, {k}});
                                            } else {
                                                nodeGroups[ni][it->second].indices.push_back(k);
                                            }
                                        }
                                    }
                                    if (sigOk && nodeGroups[0].size() * nodeGroups[1].size() <= 4096) {
                                        struct ArrBucketPair {
                                            std::size_t g0{0};
                                            std::size_t g1{0};
                                            std::size_t count{0};
                                            bool sameHalf{false};
                                            double weight{0.0};
                                        };
                                        std::vector<ArrBucketPair> pairs;
                                        double totalProp = 0.0;
                                        for (std::size_t g0 = 0; g0 < nodeGroups[0].size(); ++g0) {
                                            const std::size_t g1Start = interPair ? g0 : 0;
                                            for (std::size_t g1 = g1Start; g1 < nodeGroups[1].size(); ++g1) {
                                                const auto& grp0 = nodeGroups[0][g0];
                                                const auto& grp1 = nodeGroups[1][g1];
                                                if (!model.compartments.empty()) {
                                                    if (!compartmentsFormInteractingSetLocal({grp0.speciesComp, grp1.speciesComp}))
                                                        continue;
                                                    if (binds01 && !directBondCompValid(grp0.molComp, grp1.molComp))
                                                        continue;
                                                }
                                                const bool sameHalf = interPair && (g0 == g1);
                                                const std::size_t cnt = countDistinctPairs(
                                                    grp0.indices, pools[0].keys, grp1.indices, pools[1].keys, sameHalf);
                                                if (cnt == 0) continue;
                                                // Find one valid witness pair to evaluate exact Arrhenius rate once.
                                                std::size_t w0 = grp0.indices.front();
                                                std::size_t w1 = grp1.indices.front();
                                                if (allPairwiseDiff || anySameType) {
                                                    bool foundW = false;
                                                    for (const auto i : grp0.indices) {
                                                        for (const auto j : grp1.indices) {
                                                            if (pools[0].keys[i] != pools[1].keys[j]) {
                                                                w0 = i; w1 = j; foundW = true; break;
                                                            }
                                                        }
                                                        if (foundW) break;
                                                    }
                                                }
                                                const Embedding repEmb = buildEmbeddingFromRaw(
                                                    {pools[0].repRaw[w0], pools[1].repRaw[w1]});
                                                double mRate = evaluateRuntimeArrheniusRate(
                                                    rule, index, repEmb, currentObservableValues);
                                                mRate *= rule.volume_factor;
                                                if (rule.has_unqualified_compartments) {
                                                    mRate *= unqualifiedVolumeFactor(rule, repEmb, scratchMembers);
                                                }
                                                const double w = static_cast<double>(cnt) * mRate / rule.symmetry_divisor;
                                                if (w > 0.0) {
                                                    pairs.push_back({g0, g1, cnt, sameHalf, w});
                                                    totalProp += w;
                                                }
                                            }
                                        }
                                        std::vector<Embedding> sampled;
                                        if (totalProp > 0.0 && !pairs.empty()) {
                                            double draw = rng.uniformOpen01(
                                                layout.word(RngPurpose::Auxiliary, auxWord++)) * totalProp;
                                            std::size_t chosenPair = pairs.size() - 1;
                                            for (std::size_t pi = 0; pi < pairs.size(); ++pi) {
                                                if (draw < pairs[pi].weight) { chosenPair = pi; break; }
                                                draw -= pairs[pi].weight;
                                            }
                                            const auto& bp = pairs[chosenPair];
                                            const std::size_t ordTot = bp.sameHalf ? (bp.count * 2) : bp.count;
                                            const auto [d0, d1] = sampleDistinctPair(
                                                nodeGroups[0][bp.g0].indices, pools[0].keys,
                                                nodeGroups[1][bp.g1].indices, pools[1].keys, ordTot);
                                            sampled.push_back(buildEmbeddingFromRaw(
                                                {pools[0].repRaw[d0], pools[1].repRaw[d1]}));
                                        }
                                        currentRates[index] = totalProp;
                                        matches.push_back(std::move(sampled));
                                        rulePropensities[index] = totalProp;
                                        total += totalProp;
                                        handledFactored = true;
                                    }
                                } else if (nReactNodes == 2) {
                                    // O(N) bucketed bimolecular fast path (compartments, has_unqualified_compartments,
                                    // MatchOnce/catalysts, DestroyComplex, filters, direct-bond adjacency).
                                    struct CompBucket {
                                        CompartmentId speciesComp{0};
                                        CompartmentId molComp{0};
                                        std::vector<std::size_t> indices;
                                    };
                                    const bool interPair = (interDiv == 2);
                                    std::vector<std::vector<CompBucket>> buckets(2);
                                    for (std::size_t ni = 0; ni < 2; ++ni) {
                                        if (ni == 1 && interPair) {
                                            buckets[1] = buckets[0];
                                            break;
                                        }
                                        if (model.compartments.empty()) {
                                            CompBucket b;
                                            b.indices.resize(pools[ni].repRaw.size());
                                            std::iota(b.indices.begin(), b.indices.end(), std::size_t{0});
                                            buckets[ni].push_back(std::move(b));
                                        } else {
                                            std::map<std::pair<CompartmentId, CompartmentId>, std::size_t> bMap;
                                            for (std::size_t k = 0; k < pools[ni].repRaw.size(); ++k) {
                                                const auto p = rawPools[ni].particles[pools[ni].repRaw[k]];
                                                const CompartmentId sc = complexSpeciesCompartmentLocal(p, scratchMembers);
                                                const CompartmentId mc = binds01 ? state.compartment(p) : sc;
                                                const auto [it, ins] = bMap.emplace(
                                                    std::make_pair(sc, mc), buckets[ni].size());
                                                if (ins) {
                                                    buckets[ni].push_back(CompBucket{sc, mc, {k}});
                                                } else {
                                                    buckets[ni][it->second].indices.push_back(k);
                                                }
                                            }
                                        }
                                    }
                                    struct BucketPairEntry {
                                        std::size_t b0{0};
                                        std::size_t b1{0};
                                        std::size_t count{0};
                                        bool sameHalf{false};
                                        double weight{0.0};
                                    };
                                    std::vector<BucketPairEntry> validPairs;
                                    std::size_t totalValidCount = 0;
                                    double totalWeightedCount = 0.0;
                                    for (std::size_t b0 = 0; b0 < buckets[0].size(); ++b0) {
                                        const std::size_t b1Start = interPair ? b0 : 0;
                                        for (std::size_t b1 = b1Start; b1 < buckets[1].size(); ++b1) {
                                            const auto& bk0 = buckets[0][b0];
                                            const auto& bk1 = buckets[1][b1];
                                            if (!model.compartments.empty()) {
                                                if (!compartmentsFormInteractingSetLocal({bk0.speciesComp, bk1.speciesComp}))
                                                    continue;
                                                if (binds01 && !directBondCompValid(bk0.molComp, bk1.molComp))
                                                    continue;
                                            }
                                            const bool sameHalf = interPair && (b0 == b1);
                                            const std::size_t cnt = countDistinctPairs(
                                                bk0.indices, pools[0].keys, bk1.indices, pools[1].keys, sameHalf);
                                            if (cnt == 0) continue;
                                            double volMult = 1.0;
                                            if (rule.has_unqualified_compartments && !rule.total_rate &&
                                                !model.compartments.empty()) {
                                                std::vector<bng::compile::ReactantCompartment> rcList;
                                                rcList.reserve(2);
                                                for (const CompartmentId cid : {bk0.speciesComp, bk1.speciesComp}) {
                                                    if (cid < model.compartments.size()) {
                                                        const auto& c = model.compartments[cid];
                                                        if (std::isfinite(c.volume) && c.volume > 0.0) {
                                                            rcList.push_back({c.dimensions, c.volume * numberPerQuantityUnit});
                                                        }
                                                    }
                                                }
                                                volMult = bng::compile::reactantUnitConversionFactor(rcList).value_or(1.0);
                                            }
                                            const double w = static_cast<double>(cnt) * volMult;
                                            validPairs.push_back({b0, b1, cnt, sameHalf, w});
                                            totalValidCount += cnt;
                                            totalWeightedCount += w;
                                        }
                                    }
                                    std::vector<Embedding> sampled;
                                    double prop = 0.0;
                                    if (totalValidCount > 0) {
                                        const double effRate = evalGlobalRate();
                                        prop = rule.total_rate
                                            ? effRate
                                            : (effRate * totalWeightedCount / rule.symmetry_divisor);
                                        if (prop > 0.0 && !validPairs.empty()) {
                                            std::size_t chosenIdx = validPairs.size() - 1;
                                            if (rule.total_rate) {
                                                std::size_t target = drawIndex(totalValidCount);
                                                for (std::size_t vi = 0; vi < validPairs.size(); ++vi) {
                                                    if (target < validPairs[vi].count) { chosenIdx = vi; break; }
                                                    target -= validPairs[vi].count;
                                                }
                                            } else {
                                                double draw = rng.uniformOpen01(
                                                    layout.word(RngPurpose::Auxiliary, auxWord++)) * totalWeightedCount;
                                                for (std::size_t vi = 0; vi < validPairs.size(); ++vi) {
                                                    if (draw < validPairs[vi].weight) { chosenIdx = vi; break; }
                                                    draw -= validPairs[vi].weight;
                                                }
                                            }
                                            const auto& vp = validPairs[chosenIdx];
                                            const std::size_t ordTot = vp.sameHalf ? (vp.count * 2) : vp.count;
                                            const auto [d0, d1] = sampleDistinctPair(
                                                buckets[0][vp.b0].indices, pools[0].keys,
                                                buckets[1][vp.b1].indices, pools[1].keys, ordTot);
                                            sampled.push_back(buildEmbeddingFromRaw(
                                                {resolveDedupToRaw(0, d0), resolveDedupToRaw(1, d1)}));
                                        }
                                    }
                                    currentRates[index] = prop;
                                    matches.push_back(std::move(sampled));
                                    rulePropensities[index] = prop;
                                    total += prop;
                                    handledFactored = true;
                                } else if (nReactNodes == 3) {
                                    // A02-10 / BUG-A20-04: Exact O(N) 3-body inclusion-exclusion & sampling!
                                    bool singleCompOk = true;
                                    if (!model.compartments.empty()) {
                                        if (rule.has_unqualified_compartments) {
                                            singleCompOk = false;
                                        } else {
                                            const CompartmentId refC =
                                                complexSpeciesCompartmentLocal(
                                                    rawPools[0].particles[pools[0].repRaw.front()], scratchMembers);
                                            for (std::size_t ni = 0; ni < 3 && singleCompOk; ++ni) {
                                                for (const auto rIdx : pools[ni].repRaw) {
                                                    if (complexSpeciesCompartmentLocal(
                                                            rawPools[ni].particles[rIdx], scratchMembers) != refC ||
                                                        state.compartment(rawPools[ni].particles[rIdx]) != refC) {
                                                        singleCompOk = false;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    const std::size_t n0 = pools[0].keys.size();
                                    const std::size_t n1 = pools[1].keys.size();
                                    const std::size_t n2 = pools[2].keys.size();
                                    if (singleCompOk && detail::ternaryMatchCountFits(n0, n1, n2)) {
                                        TernaryMatchCount orderedCount = 0;
                                        std::unordered_map<std::uint32_t, std::array<std::size_t, 3>> freq;
                                        TernaryMatchCount sum12 = 0;
                                        if (!allPairwiseDiff && !anySameType) {
                                            orderedCount = static_cast<TernaryMatchCount>(n0) * n1 * n2;
                                        } else {
                                            freq.reserve(std::max({n0, n1, n2}));
                                            for (std::size_t ni = 0; ni < 3; ++ni) {
                                                for (const auto k : pools[ni].keys) ++freq[k][ni];
                                            }
                                            TernaryMatchCount sum01 = 0, sum02 = 0, sum012 = 0;
                                            for (const auto& [_, f] : freq) {
                                                const auto f0 = static_cast<TernaryMatchCount>(f[0]);
                                                const auto f1 = static_cast<TernaryMatchCount>(f[1]);
                                                const auto f2 = static_cast<TernaryMatchCount>(f[2]);
                                                sum01 += f0 * f1;
                                                sum02 += f0 * f2;
                                                sum12 += f1 * f2;
                                                sum012 += f0 * f1 * f2;
                                            }
                                            const TernaryMatchCount pos =
                                                static_cast<TernaryMatchCount>(n0) * n1 * n2 + 2 * sum012;
                                            const TernaryMatchCount neg =
                                                static_cast<TernaryMatchCount>(n2) * sum01 +
                                                static_cast<TernaryMatchCount>(n1) * sum02 +
                                                static_cast<TernaryMatchCount>(n0) * sum12;
                                            orderedCount = (pos >= neg) ? (pos - neg) : 0;
                                        }
                                        const TernaryMatchCount validCount =
                                            orderedCount / static_cast<TernaryMatchCount>(interDiv);
                                        std::vector<Embedding> sampled;
                                        double prop = 0.0;
                                        if (validCount > 0) {
                                            const double effRate = evalGlobalRate();
                                            prop = rule.total_rate
                                                ? effRate
                                                : (effRate * static_cast<double>(validCount) / rule.symmetry_divisor);
                                            if (prop > 0.0) {
                                                std::size_t d0 = 0, d1 = 0, d2 = 0;
                                                if (!allPairwiseDiff && !anySameType) {
                                                    d0 = drawIndex(n0);
                                                    d1 = drawIndex(n1);
                                                    d2 = drawIndex(n2);
                                                } else {
                                                    bool picked = false;
                                                    for (int attempt = 0; attempt < 64; ++attempt) {
                                                        const std::size_t i0 = drawIndex(n0);
                                                        const std::size_t i1 = drawIndex(n1);
                                                        const std::size_t i2 = drawIndex(n2);
                                                        const auto k0 = pools[0].keys[i0];
                                                        const auto k1 = pools[1].keys[i1];
                                                        const auto k2 = pools[2].keys[i2];
                                                        if (k0 != k1 && k0 != k2 && k1 != k2) {
                                                            d0 = i0; d1 = i1; d2 = i2;
                                                            picked = true;
                                                            break;
                                                        }
                                                    }
                                                    if (!picked) {
                                                        // Exact O(N) 3-stage weighted fallback (zero bias even near gelation).
                                                        const double u0 = rng.uniformOpen01(
                                                            layout.word(RngPurpose::Auxiliary, auxWord++));
                                                        double target0 = u0 * static_cast<double>(orderedCount);
                                                        for (std::size_t i = 0; i < n0; ++i) {
                                                            const auto& f = freq[pools[0].keys[i]];
                                                            const TernaryMatchCount r1 = n1 - f[1];
                                                            const TernaryMatchCount r2 = n2 - f[2];
                                                            const TernaryMatchCount remSum12 =
                                                                sum12 - static_cast<TernaryMatchCount>(f[1]) * f[2];
                                                            const TernaryMatchCount v =
                                                                (r1 * r2 >= remSum12) ? (r1 * r2 - remSum12) : 0;
                                                            const double vd = static_cast<double>(v);
                                                            if (target0 < vd) { d0 = i; break; }
                                                            target0 -= vd;
                                                            d0 = i;
                                                        }
                                                        const auto k0 = pools[0].keys[d0];
                                                        const std::size_t f2k0 = freq[k0][2];
                                                        TernaryMatchCount total1 = 0;
                                                        for (std::size_t j = 0; j < n1; ++j) {
                                                            const auto k1 = pools[1].keys[j];
                                                            if (k1 == k0) continue;
                                                            const std::size_t excl = f2k0 + freq[k1][2];
                                                            if (n2 > excl) total1 += (n2 - excl);
                                                        }
                                                        const double u1 = rng.uniformOpen01(
                                                            layout.word(RngPurpose::Auxiliary, auxWord++));
                                                        double target1 = u1 * static_cast<double>(total1);
                                                        for (std::size_t j = 0; j < n1; ++j) {
                                                            const auto k1 = pools[1].keys[j];
                                                            if (k1 == k0) continue;
                                                            const std::size_t excl = f2k0 + freq[k1][2];
                                                            const double v = (n2 > excl) ? static_cast<double>(n2 - excl) : 0.0;
                                                            if (target1 < v) { d1 = j; break; }
                                                            target1 -= v;
                                                            d1 = j;
                                                        }
                                                        const auto k1 = pools[1].keys[d1];
                                                        const std::size_t valid2 =
                                                            n2 - f2k0 - freq[k1][2];
                                                        std::size_t target2 = drawIndex(std::max<std::size_t>(1, valid2));
                                                        for (std::size_t m = 0; m < n2; ++m) {
                                                            const auto k2 = pools[2].keys[m];
                                                            if (k2 == k0 || k2 == k1) continue;
                                                            if (target2 == 0) { d2 = m; break; }
                                                            --target2;
                                                        }
                                                    }
                                                }
                                                sampled.push_back(buildEmbeddingFromRaw({
                                                    resolveDedupToRaw(0, d0),
                                                    resolveDedupToRaw(1, d1),
                                                    resolveDedupToRaw(2, d2)}));
                                            }
                                        }
                                        currentRates[index] = prop;
                                        matches.push_back(std::move(sampled));
                                        rulePropensities[index] = prop;
                                        total += prop;
                                        handledFactored = true;
                                    }
                                }
                                if (handledFactored) continue;
                            }
                        }
                    }

                    // Fast exact count + uniform single sample for 2-node 1-bond rules
                    // (e.g. unbinding in duplicate-site polymerization models like TLBR/BLBR).
                    // Skip when either node or the bond itself is unmodified context (NF-8).
                    const bool simpleBondBothRelevant =
                        rule.pattern.nodes.size() == 2 && rule.pattern.bonds.size() == 1 &&
                        ruleRelevantNodes[index].size() == 2 &&
                        ruleRelevantNodes[index][0] && ruleRelevantNodes[index][1] &&
                        std::binary_search(
                            ruleRelevantSites[index][rule.pattern.bonds[0].first].begin(),
                            ruleRelevantSites[index][rule.pattern.bonds[0].first].end(),
                            static_cast<std::uint16_t>(rule.pattern.bonds[0].first_site)) &&
                        std::binary_search(
                            ruleRelevantSites[index][rule.pattern.bonds[0].second].begin(),
                            ruleRelevantSites[index][rule.pattern.bonds[0].second].end(),
                            static_cast<std::uint16_t>(rule.pattern.bonds[0].second_site));
                    if (!populationMap && !rule.match_once && rule.filters.empty() &&
                        !rule.has_unqualified_compartments && rule.destroy_complex_patterns.empty() &&
                        !hasLocalFuncs && !rule.runtime_arrhenius.enabled &&
                        !hasHierarchyCheckedTransport && model.compartments.empty() &&
                        simpleBondBothRelevant) {
                        bool productMolTrivial = rule.product_molecularity.empty();
                        if (!productMolTrivial && !modelCanFormCycle &&
                            rule.product_molecularity.size() == 1 &&
                            rule.product_molecularity.front().kind == MolecularityKind::DifferentComplex) {
                            const ActionIR* singleUnbind = nullptr;
                            bool onlyUnbindAndState = true;
                            for (const auto& act : rule.actions) {
                                if (act.kind == ActionKind::Unbind) {
                                    if (singleUnbind != nullptr) { onlyUnbindAndState = false; break; }
                                    singleUnbind = &act;
                                } else if (act.kind != ActionKind::SetSiteState &&
                                           act.kind != ActionKind::SetCompartment) {
                                    onlyUnbindAndState = false;
                                    break;
                                }
                            }
                            const auto& pmc = rule.product_molecularity.front();
                            if (onlyUnbindAndState && singleUnbind != nullptr &&
                                ((singleUnbind->target_node == pmc.left && singleUnbind->partner_node == pmc.right) ||
                                 (singleUnbind->target_node == pmc.right && singleUnbind->partner_node == pmc.left))) {
                                productMolTrivial = true;
                            }
                        }
                        if (productMolTrivial) {
                            const double uBond = rng.uniformOpen01(layout.word(
                                RngPurpose::Auxiliary,
                                output.event_count * 65536ULL + static_cast<std::uint64_t>(index) * 128ULL));
                            if (auto simpleBond = matcher.countAndSampleSimpleBond(rule.pattern, state, uBond)) {
                                std::vector<Embedding> sampled;
                                if (simpleBond->first > 0) sampled.push_back(std::move(simpleBond->second));
                                const double effRate = (simpleBond->first > 0) ? evalGlobalRate() : 0.0;
                                const double prop = rule.total_rate
                                    ? (simpleBond->first > 0 ? effRate : 0.0)
                                    : (effRate * static_cast<double>(simpleBond->first) / rule.symmetry_divisor);
                                currentRates[index] = prop;
                                matches.push_back(std::move(sampled));
                                rulePropensities[index] = prop;
                                total += prop;
                                continue;
                            }
                        }
                    }

                    // Zero-alloc fast path for ConnectedPatternList-backed fallback rules (e.g.
                    // multi-node scoped-observable rules and cyclic product-molecularity rules):
                    // evaluates filtering & scoped rates directly over cl.flat_particles
                    // and materializes at most 1 sampled Embedding per active rule.
                    if (ruleFallbackConnList[index] != IncrementalRuleIndex::kNone &&
                        !populationMap && !rule.match_once && rule.filters.empty() &&
                        rule.destroy_complex_patterns.empty() && !rule.runtime_arrhenius.enabled &&
                        trivialCompartments && !hasHierarchyCheckedTransport &&
                        !rule.has_unqualified_compartments) {
                        bool singleUnbindCheck = false;
                        bool wantDifferent = true;
                        PatternNodeId ubN1 = 0, ubN2 = 0;
                        std::uint16_t ubS1 = 0, ubS2 = 0;
                        bool prodMolOk = rule.product_molecularity.empty();
                        if (!prodMolOk) {
                            if (const auto info = analyzeSingleUnbindProductMolecularity(rule); info.applicable) {
                                prodMolOk = true;
                                if (!info.alwaysSatisfied) {
                                    singleUnbindCheck = true;
                                    wantDifferent = info.wantDifferent;
                                    ubN1 = info.u;
                                    ubN2 = info.v;
                                    ubS1 = info.su;
                                    ubS2 = info.sv;
                                }
                            }
                        }
                        if (prodMolOk && !(hasLocalFuncs && rule.total_rate)) {
                            const auto& cl = incIndex.connectedList(ruleFallbackConnList[index]);
                            const std::size_t nConn = cl.size();
                            const double effectiveDiv = rule.symmetry_divisor;
                            auto& fbCache = ruleFallbackCache[index];
                            double prop = 0.0;
                            if (nConn == 0) {
                                fbCache.valid = false;
                            } else {
                                const bool useUnbindCache = singleUnbindCheck && modelCanFormCycle;
                                std::vector<UnbindConnCacheEntry>* unbindCache = nullptr;
                                if (useUnbindCache) {
                                    state.enableComplexEpochTracking(true);
                                    unbindCache = &ruleUnbindConnCache[index];
                                    if (unbindCache->size() < nConn) unbindCache->resize(nConn);
                                }
                                auto passesUnbind = [&](std::size_t ci, const ParticleId* parts) -> bool {
                                    if (!singleUnbindCheck) return true;
                                    if (!modelCanFormCycle) return wantDifferent;
                                    const ParticleId p1 = parts[ubN1];
                                    const ParticleId p2 = parts[ubN2];
                                    if (state.boundSiteCountAtSlot(p1.index) <= 1 ||
                                        state.boundSiteCountAtSlot(p2.index) <= 1) {
                                        return wantDifferent;
                                    }
                                    std::uint16_t s1 = ubS1;
                                    std::uint16_t s2 = ubS2;
                                    if (cl.use_site_maps) {
                                        const std::uint16_t* sm = cl.flat_site_maps.data() + ci * cl.total_smap_len;
                                        s1 = sm[cl.smap_offsets[ubN1] + ubS1];
                                        s2 = sm[cl.smap_offsets[ubN2] + ubS2];
                                    }
                                    const std::uint32_t cEpoch = state.complexTopoEpochAtSlot(p1.index);
                                    auto& entry = (*unbindCache)[ci];
                                    if (entry.epoch == cEpoch && entry.p1 == p1 && entry.p2 == p2 &&
                                        entry.s1 == s1 && entry.s2 == s2) {
                                        const bool stillConn = (entry.stillConn != 0);
                                        return wantDifferent ? !stillConn : stillConn;
                                    }
                                    const bool stillConn = state.stillConnectedWithoutBond(p1, s1, p2, s2);
                                    entry = UnbindConnCacheEntry{
                                        p1, p2, s1, s2, cEpoch, static_cast<std::uint8_t>(stillConn ? 1 : 0)};
                                    return wantDifferent ? !stillConn : stillConn;
                                };
                                const std::uint64_t auxWord = output.event_count * 65536ULL +
                                                              static_cast<std::uint64_t>(index) * 128ULL;
                                fbCache.auxWord = auxWord;
                                if (hasLocalFuncs) {
                                    if (prep.isDynamic) {
                                        for (const auto depId : prep.compiledFunction->observableDependencies()) {
                                            auto obsIt = currentObservableValues.find(depId);
                                            if (obsIt == currentObservableValues.end()) {
                                                const auto def = observableIdToDefIndex.find(depId);
                                                if (def == observableIdToDefIndex.end())
                                                    refuse("unresolved observable dependency");
                                                obsIt = currentObservableValues.emplace(
                                                    depId, evaluateObservable(observables[def->second])).first;
                                            }
                                            setObservableEnv(depId, obsIt->second);
                                        }
                                    }
                                    const bool useLocalRateCache =
                                        prep.isDynamic && !hasExpressionDelays &&
                                        prep.compiledFunction->observableDependencies().empty() &&
                                        cl.n_nodes > 0 && cl.n_nodes <= 3;
                                    std::vector<LocalRateCacheEntry>* localRateCache = nullptr;
                                    if (useLocalRateCache) {
                                        state.enableComplexEpochTracking(true);
                                        localRateCache = &ruleLocalRateCache[index];
                                        if (localRateCache->size() < nConn) localRateCache->resize(nConn);
                                    }
                                    auto evalEntryWeight = [&](std::size_t ci) -> double {
                                        const ParticleId* parts = cl.flat_particles.data() + ci * cl.n_nodes;
                                        if (singleUnbindCheck && !passesUnbind(ci, parts)) return 0.0;
                                        double mRate = rate;
                                        if (prep.isDynamic) {
                                            bool rateHit = false;
                                            std::uint32_t mEpoch = 0;
                                            if (useLocalRateCache) {
                                                mEpoch = state.complexMutEpochAtSlot(parts[0].index);
                                                const auto& lr = (*localRateCache)[ci];
                                                if (lr.epoch == mEpoch && lr.p[0] == parts[0] &&
                                                    (cl.n_nodes < 2 || lr.p[1] == parts[1]) &&
                                                    (cl.n_nodes < 3 || lr.p[2] == parts[2])) {
                                                    mRate = lr.rate;
                                                    rateHit = true;
                                                }
                                            }
                                            if (!rateHit) {
                                                ParticleId lastComplexAnchor{};
                                                for (const auto& lb : rule.local_observable_bindings) {
                                                    if (lb.reactant_node >= cl.n_nodes ||
                                                        lb.observable_index >= observables.size()) {
                                                        refuse("invalid scoped observable binding");
                                                    }
                                                    const auto anchor = parts[lb.reactant_node];
                                                    if (!lb.molecule_scope) {
                                                        if (anchor != lastComplexAnchor) {
                                                            state.complexMembers(anchor, scratchMembers);
                                                            lastComplexAnchor = anchor;
                                                        }
                                                    } else if (lastComplexAnchor.valid() || !scratchMembers.empty()) {
                                                        scratchMembers.clear();
                                                        lastComplexAnchor = {};
                                                    }
                                                    const double localVal = evaluateObservableLocally(
                                                        observables[lb.observable_index], scratchMembers,
                                                        anchor, lb.molecule_scope);
                                                    const auto envSlot = localObsEnvSlots[lb.slot];
                                                    if (envSlot != FunctionEnvironment::kInvalidSlot) {
                                                        functionEnvironment.setSlot(envSlot, localVal);
                                                    } else {
                                                        functionEnvironment.set(localObsEnvNames[lb.slot], localVal);
                                                    }
                                                }
                                                mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                                if (!std::isfinite(mRate) || mRate < 0.0) {
                                                    refuse("scoped function rate must be finite and non-negative");
                                                }
                                                mRate *= rule.volume_factor;
                                                if (useLocalRateCache) {
                                                    auto& lr = (*localRateCache)[ci];
                                                    lr.p[0] = parts[0];
                                                    lr.p[1] = (cl.n_nodes >= 2) ? parts[1] : ParticleId{};
                                                    lr.p[2] = (cl.n_nodes >= 3) ? parts[2] : ParticleId{};
                                                    lr.epoch = mEpoch;
                                                    lr.rate = mRate;
                                                }
                                            }
                                        }
                                        const double w = mRate / effectiveDiv;
                                        return (w > 0.0) ? w : 0.0;
                                    };
                                    if (useLocalRateCache) {
                                        if (fbCache.valid && fbCache.clVersion == cl.version &&
                                            fbCache.entryWeights.size() == nConn) {
                                            bool anyChanged = false;
                                            const std::size_t cidCap = state.complexIdCapacity();
                                            const std::size_t shSz = cl.slot_head.size();
                                            for (const std::uint32_t cid : state.dirtyMutComplexIds()) {
                                                if (cid >= cidCap) continue;
                                                const std::uint32_t head = state.complexHead(cid);
                                                if (head == GenericGraphState::kNoSlot) continue;
                                                std::uint32_t cur = head;
                                                do {
                                                    if (cur < shSz) {
                                                        std::uint32_t ci = cl.slot_head[cur];
                                                        while (ci != IncrementalRuleIndex::kNone) {
                                                            const double newW = evalEntryWeight(ci);
                                                            if (newW != fbCache.entryWeights[ci]) {
                                                                fbCache.entryWeights[ci] = newW;
                                                                anyChanged = true;
                                                            }
                                                            ci = cl.entry_next[ci];
                                                        }
                                                    }
                                                    cur = state.complexNext(cur);
                                                } while (cur != head);
                                            }
                                            if (anyChanged) {
                                                double sum = 0.0;
                                                for (const double w : fbCache.entryWeights) sum += w;
                                                fbCache.prop = sum;
                                            }
                                            prop = fbCache.prop;
                                        } else {
                                            fbCache.entryWeights.resize(nConn);
                                            double sum = 0.0;
                                            for (std::size_t ci = 0; ci < nConn; ++ci) {
                                                const double w = evalEntryWeight(ci);
                                                fbCache.entryWeights[ci] = w;
                                                sum += w;
                                            }
                                            fbCache.prop = sum;
                                            fbCache.clVersion = cl.version;
                                            fbCache.valid = true;
                                            prop = sum;
                                        }
                                        if (prop > 0.0) ruleUsedInc[index] = 3;
                                    } else {
                                        fbCache.valid = false;
                                        scratchValidW.clear();
                                        if (scratchValidW.capacity() < nConn) scratchValidW.reserve(nConn);
                                        for (std::size_t ci = 0; ci < nConn; ++ci) {
                                            const double w = evalEntryWeight(ci);
                                            if (w > 0.0) {
                                                scratchValidW.emplace_back(ci, w);
                                                prop += w;
                                            }
                                        }
                                        if (prop > 0.0 && !scratchValidW.empty()) {
                                            double draw = rng.uniformOpen01(
                                                layout.word(RngPurpose::Auxiliary, auxWord)) * prop;
                                            std::size_t chosenCi = scratchValidW.back().first;
                                            for (const auto& [ci, w] : scratchValidW) {
                                                if (draw < w) { chosenCi = ci; break; }
                                                draw -= w;
                                            }
                                            fbCache.pickedCi = chosenCi;
                                            ruleUsedInc[index] = 6;
                                        }
                                    }
                                } else if (!singleUnbindCheck) {
                                    const double effRate = evalGlobalRate();
                                    prop = rule.total_rate
                                        ? effRate
                                        : (effRate * static_cast<double>(nConn) / effectiveDiv);
                                    if (prop > 0.0) ruleUsedInc[index] = 5;
                                } else if (useUnbindCache && !prep.isDynamic && !hasExpressionDelays) {
                                    if (fbCache.valid && fbCache.clVersion == cl.version &&
                                        fbCache.entryPass.size() == nConn) {
                                        const std::size_t cidCap = state.complexIdCapacity();
                                        const std::size_t shSz = cl.slot_head.size();
                                        for (const std::uint32_t cid : state.dirtyTopoComplexIds()) {
                                            if (cid >= cidCap) continue;
                                            const std::uint32_t head = state.complexHead(cid);
                                            if (head == GenericGraphState::kNoSlot) continue;
                                            std::uint32_t cur = head;
                                            do {
                                                if (cur < shSz) {
                                                    std::uint32_t ci = cl.slot_head[cur];
                                                    while (ci != IncrementalRuleIndex::kNone) {
                                                        const ParticleId* parts =
                                                            cl.flat_particles.data() + ci * cl.n_nodes;
                                                        const std::uint8_t newP =
                                                            passesUnbind(ci, parts) ? 1 : 0;
                                                        const std::uint8_t oldP = fbCache.entryPass[ci];
                                                        if (newP != oldP) {
                                                            fbCache.entryPass[ci] = newP;
                                                            if (newP) ++fbCache.validCount;
                                                            else --fbCache.validCount;
                                                        }
                                                        ci = cl.entry_next[ci];
                                                    }
                                                }
                                                cur = state.complexNext(cur);
                                            } while (cur != head);
                                        }
                                    } else {
                                        fbCache.entryPass.resize(nConn);
                                        std::size_t vc = 0;
                                        for (std::size_t ci = 0; ci < nConn; ++ci) {
                                            const ParticleId* parts =
                                                cl.flat_particles.data() + ci * cl.n_nodes;
                                            const std::uint8_t p = passesUnbind(ci, parts) ? 1 : 0;
                                            fbCache.entryPass[ci] = p;
                                            vc += p;
                                        }
                                        fbCache.validCount = vc;
                                        fbCache.clVersion = cl.version;
                                        fbCache.valid = true;
                                    }
                                    if (fbCache.validCount > 0) {
                                        const double effRate = evalGlobalRate();
                                        prop = rule.total_rate
                                            ? effRate
                                            : (effRate * static_cast<double>(fbCache.validCount) / effectiveDiv);
                                        if (prop > 0.0) ruleUsedInc[index] = 4;
                                    }
                                } else {
                                    fbCache.valid = false;
                                    scratchValidCis.clear();
                                    if (scratchValidCis.capacity() < nConn) scratchValidCis.reserve(nConn);
                                    for (std::size_t ci = 0; ci < nConn; ++ci) {
                                        const ParticleId* parts = cl.flat_particles.data() + ci * cl.n_nodes;
                                        if (passesUnbind(ci, parts)) scratchValidCis.push_back(ci);
                                    }
                                    if (!scratchValidCis.empty()) {
                                        const double effRate = evalGlobalRate();
                                        prop = rule.total_rate
                                            ? effRate
                                            : (effRate * static_cast<double>(scratchValidCis.size()) / effectiveDiv);
                                        if (prop > 0.0) {
                                            const double u = rng.uniformOpen01(
                                                layout.word(RngPurpose::Auxiliary, auxWord));
                                            std::size_t pick = static_cast<std::size_t>(
                                                u * static_cast<double>(scratchValidCis.size()));
                                            if (pick >= scratchValidCis.size()) pick = scratchValidCis.size() - 1;
                                            fbCache.pickedCi = scratchValidCis[pick];
                                            ruleUsedInc[index] = 6;
                                        }
                                    }
                                }
                            }
                            currentRates[index] = prop;
                            matches.emplace_back();
                            rulePropensities[index] = prop;
                            total += prop;
                            continue;
                        }
                    }

                    std::vector<Embedding> rawMatches;
                    if (ruleFallbackConnList[index] != IncrementalRuleIndex::kNone) {
                        const auto& cl = incIndex.connectedList(ruleFallbackConnList[index]);
                        rawMatches.reserve(cl.size());
                        for (std::size_t ci = 0; ci < cl.size(); ++ci) {
                            rawMatches.push_back(cl.buildEmbeddingAt(ci));
                        }
                    } else {
                        rawMatches = matcher.enumerate(rule.pattern, state);
                        if (ruleNeedsUnmodDedup[index] && !rawMatches.empty()) {
                            deduplicateByRelevantSites(
                                ruleRelevantNodes[index], ruleRelevantSites[index], rawMatches);
                        }
                    }
                    if (populationMap) {
                        const auto firstPartialMatch = std::remove_if(
                            rawMatches.begin(), rawMatches.end(),
                            [&](const auto& match) { return !coversWholeComplex(match); });
                        rawMatches.erase(firstPartialMatch, rawMatches.end());
                    }
                    // NFN-09b: Enforce cBNGL compartment adjacency across multi-reactant complexes.
                    if (!model.compartments.empty() && rule.reactant_pattern_offsets.size() >= 2 &&
                        !rawMatches.empty()) {
                        std::vector<CompartmentId> reactantComps;
                        reactantComps.reserve(rule.reactant_pattern_offsets.size());
                        const auto endIt = std::remove_if(
                            rawMatches.begin(), rawMatches.end(),
                            [&](const Embedding& match) {
                                reactantComps.clear();
                                for (const auto offset : rule.reactant_pattern_offsets) {
                                    if (offset < match.particles().size()) {
                                        reactantComps.push_back(
                                            complexSpeciesCompartmentLocal(match.particle(offset), scratchMembers));
                                    }
                                }
                                return !compartmentsFormInteractingSetLocal(reactantComps);
                            });
                        rawMatches.erase(endIt, rawMatches.end());
                    }
                    // L2-06-16: Reject molecule-level 3D-to-3D transport splitting a bound complex across a 2D membrane.
                    if (!rawMatches.empty()) {
                        const auto endIt = std::remove_if(
                            rawMatches.begin(), rawMatches.end(),
                            [&](const Embedding& match) {
                                return violatesTransportHierarchy(rule, match);
                            });
                        rawMatches.erase(endIt, rawMatches.end());
                    }
                    // NFN-02: Filter out matches violating product molecularity ('+' vs '.') BEFORE propensity!
                    if (!rule.product_molecularity.empty() && !rawMatches.empty()) {
                        const auto endIt = std::remove_if(
                            rawMatches.begin(), rawMatches.end(),
                            [&](const Embedding& match) {
                                return !satisfiesProductMolecularity(rule, match);
                            });
                        rawMatches.erase(endIt, rawMatches.end());
                    }
                    // NFN-06 / NFN-07 / PERF-05: Evaluate reactant filters (scoped to matched complex)
                    // AND product filters (evaluated on post-transformation product complexes).
                    if (!rule.filters.empty() && !rawMatches.empty()) {
                        std::vector<std::unordered_map<std::uint32_t, bool>> filterCache(rule.filters.size());
                        bool hasProductFilters = false;
                        for (const auto& f : rule.filters) {
                            if (f.products) { hasProductFilters = true; break; }
                        }
                        std::vector<Embedding> passedMatches;
                        passedMatches.reserve(rawMatches.size());
                        for (const auto& match : rawMatches) {
                            bool matchPassed = true;
                            for (std::size_t fi = 0; fi < rule.filters.size(); ++fi) {
                                const auto& filter = rule.filters[fi];
                                if (filter.products) continue;
                                const auto nodeIdx = filter.reactant_node_offset;
                                if (nodeIdx >= match.particles().size()) continue;
                                const auto partId = match.particle(nodeIdx);
                                const auto compId = state.complexId(partId);
                                auto cit = filterCache[fi].find(compId);
                                bool ok = true;
                                if (cit != filterCache[fi].end()) {
                                    ok = cit->second;
                                } else {
                                    state.complexMembers(partId, scratchMembers);
                                    bool anyMatched = false;
                                    for (const auto& fPat : filter.patterns) {
                                        if (matcher.hasMatchInParticles(fPat, state, scratchMembers)) {
                                            anyMatched = true;
                                            break;
                                        }
                                    }
                                    ok = filter.include ? anyMatched : !anyMatched;
                                    filterCache[fi].emplace(compId, ok);
                                }
                                if (!ok) {
                                    matchPassed = false;
                                    break;
                                }
                            }
                            if (matchPassed && hasProductFilters) {
                                matchPassed = passesProductFilters(rule, index, match);
                            }
                            if (matchPassed) passedMatches.push_back(match);
                        }
                        rawMatches = std::move(passedMatches);
                    }
                    // NFN-04 #5: Whole-species deletion (DestroyComplex) deduplicates matches
                    // per deleted target complex (preserving non-deleted reactant embeddings).
                    if (!rule.destroy_complex_patterns.empty() && !rawMatches.empty()) {
                        std::vector<bool> nodeInDeletedPat(rule.pattern.nodes.size(), false);
                        std::unordered_set<std::size_t> delPatSet(
                            rule.destroy_complex_patterns.begin(), rule.destroy_complex_patterns.end());
                        const auto& offs = rule.reactant_pattern_offsets;
                        for (std::size_t pi = 0; pi < offs.size(); ++pi) {
                            if (!delPatSet.count(pi)) continue;
                            const std::size_t start = offs[pi];
                            const std::size_t end = (pi + 1 < offs.size()) ? offs[pi + 1] : rule.pattern.nodes.size();
                            for (std::size_t u = start; u < end && u < nodeInDeletedPat.size(); ++u) {
                                nodeInDeletedPat[u] = true;
                            }
                        }
                        std::vector<Embedding> uniqueMatches;
                        uniqueMatches.reserve(rawMatches.size());
                        using DelKey = std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>>;
                        std::set<DelKey> seenDelKeys;
                        for (const auto& match : rawMatches) {
                            std::vector<std::uint32_t> keptKey;
                            for (std::size_t ni = 0; ni < match.particles().size(); ++ni) {
                                if (ni < nodeInDeletedPat.size() && nodeInDeletedPat[ni]) continue;
                                keptKey.push_back(match.particle(ni).index);
                                if (match.hasSiteMaps() && ni < match.siteMaps().size()) {
                                    keptKey.push_back(static_cast<std::uint32_t>(match.siteMaps()[ni].size()));
                                    for (const auto s : match.siteMaps()[ni]) keptKey.push_back(s);
                                }
                            }
                            std::vector<std::uint32_t> delCompKey;
                            delCompKey.reserve(rule.destroy_complex_patterns.size());
                            for (const auto pi : rule.destroy_complex_patterns) {
                                const std::size_t off = (pi < offs.size()) ? offs[pi] : 0;
                                if (off < match.particles().size()) {
                                    delCompKey.push_back(state.complexId(match.particle(off)));
                                }
                            }
                            if (!rule.pattern.interchangeable.empty() && delCompKey.size() > 1) {
                                std::sort(delCompKey.begin(), delCompKey.end());
                            }
                            if (seenDelKeys.emplace(std::move(keptKey), std::move(delCompKey)).second) {
                                uniqueMatches.push_back(match);
                            }
                        }
                        rawMatches = std::move(uniqueMatches);
                    }
                    // NFN-12 / L2-06-14: Per-pattern MatchOnce deduplication with unbiased reservoir sampling.
                    if (rule.match_once && !rawMatches.empty()) {
                        std::vector<Embedding> uniqueMatches;
                        uniqueMatches.reserve(rawMatches.size());
                        std::map<std::vector<std::uint32_t>, std::pair<std::size_t, std::size_t>> keySlotAndCount;
                        for (const auto& match : rawMatches) {
                            auto key = matchOnceKeyFor(
                                rule, rule.pattern.interchangeable, rule.reactant_pattern_offsets, match);
                            auto it = keySlotAndCount.find(key);
                            if (it == keySlotAndCount.end()) {
                                keySlotAndCount.emplace(
                                    std::move(key),
                                    std::pair<std::size_t, std::size_t>{uniqueMatches.size(), 1});
                                uniqueMatches.push_back(match);
                            } else {
                                auto& slotCount = it->second;
                                ++slotCount.second;
                                const double u = rng.uniformOpen01(layout.word(
                                    RngPurpose::Auxiliary,
                                    (1ULL << 63) | (output.event_count << 32) | (matchOnceAuxSeq++)));
                                if (u * static_cast<double>(slotCount.second) < 1.0) {
                                    uniqueMatches[slotCount.first] = match;
                                }
                            }
                        }
                        rawMatches = std::move(uniqueMatches);
                    }

                    const bool hasPerMatchRate =
                        rule.runtime_arrhenius.enabled || hasLocalFuncs ||
                        (rule.has_unqualified_compartments && !rule.total_rate);
                    const double effectiveDiv = rule.symmetry_divisor;

                    if (hasPerMatchRate && !rawMatches.empty()) {
                        if (rule.total_rate) {
                            refuse("TotalRate is not compatible with per-match scoped or Arrhenius rates");
                        }
                        // Refresh any global observable dependencies once before per-match evaluation.
                        if (hasLocalFuncs && prep.isDynamic) {
                            for (const auto depId : prep.compiledFunction->observableDependencies()) {
                                auto obsIt = currentObservableValues.find(depId);
                                if (obsIt == currentObservableValues.end()) {
                                    const auto def = observableIdToDefIndex.find(depId);
                                    if (def == observableIdToDefIndex.end())
                                        refuse("unresolved observable dependency");
                                    obsIt = currentObservableValues.emplace(
                                        depId, evaluateObservable(observables[def->second])).first;
                                }
                                setObservableEnv(depId, obsIt->second);
                            }
                        }
                        auto& weights = matchWeights[index];
                        weights.reserve(rawMatches.size());
                        if (rule.runtime_arrhenius.enabled &&
                            (!allEnergyPatternsStatic || arrDeltaGCache.size() > 65536)) {
                            arrDeltaGCache.clear();
                        }
                        const double baseRate = (!rule.runtime_arrhenius.enabled && !hasLocalFuncs)
                            ? evalGlobalRate() : rate;
                        double prop = 0.0;
                        for (const auto& match : rawMatches) {
                            double mRate = baseRate;
                            if (rule.runtime_arrhenius.enabled) {
                                mRate = evaluateRuntimeArrheniusRate(
                                    rule, index, match, currentObservableValues);
                                mRate *= rule.volume_factor;
                            } else if (hasLocalFuncs && prep.isDynamic) {
                                ParticleId lastComplexAnchor{};
                                for (const auto& lb : rule.local_observable_bindings) {
                                    if (lb.reactant_node >= match.particles().size() ||
                                        lb.observable_index >= observables.size()) {
                                        refuse("invalid scoped observable binding");
                                    }
                                    const auto anchor = match.particle(lb.reactant_node);
                                    if (!lb.molecule_scope) {
                                        if (anchor != lastComplexAnchor) {
                                            state.complexMembers(anchor, scratchMembers);
                                            lastComplexAnchor = anchor;
                                        }
                                    } else if (lastComplexAnchor.valid() || !scratchMembers.empty()) {
                                        scratchMembers.clear();
                                        lastComplexAnchor = {};
                                    }
                                    const double localVal = evaluateObservableLocally(
                                        observables[lb.observable_index], scratchMembers, anchor, lb.molecule_scope);
                                    setLocalObsEnv(lb.slot, localVal);
                                }
                                mRate = prep.compiledFunction->evaluate(functionEnvironment);
                                if (!std::isfinite(mRate) || mRate < 0.0) {
                                    refuse("scoped function rate must be finite and non-negative");
                                }
                                mRate *= rule.volume_factor;
                            }
                            if (rule.has_unqualified_compartments) {
                                mRate *= unqualifiedVolumeFactor(rule, match, scratchMembers);
                            }
                            const double w = mRate / effectiveDiv;
                            weights.push_back(w);
                            prop += w;
                        }
                        matches.push_back(std::move(rawMatches));
                        rulePropensities[index] = prop;
                        total += prop;
                    } else {
                        matches.push_back(std::move(rawMatches));
                        double prop = 0.0;
                        if (!matches.back().empty()) {
                            const double effRate = evalGlobalRate();
                            if (rule.total_rate) {
                                prop = effRate;
                            } else {
                                prop = effRate * static_cast<double>(matches.back().size()) / effectiveDiv;
                            }
                        }
                        rulePropensities[index] = prop;
                        total += prop;
                    }
                }
                if (state.complexEpochTrackingEnabled()) state.clearDirtyComplexEpochs();
                if (!std::isfinite(total)) refuse("nonfinite total propensity");
                auto sampleFallbackConnMatch = [&](std::size_t ruleIdx) -> Embedding {
                    const auto& cl = incIndex.connectedList(ruleFallbackConnList[ruleIdx]);
                    const auto& fbCache = ruleFallbackCache[ruleIdx];
                    const std::uint8_t mode = ruleUsedInc[ruleIdx];
                    if (mode == 3) {
                        double draw = rng.uniformOpen01(
                            layout.word(RngPurpose::Auxiliary, fbCache.auxWord)) * fbCache.prop;
                        std::size_t chosenCi = 0;
                        const auto& ew = fbCache.entryWeights;
                        for (std::size_t ci = 0; ci < ew.size(); ++ci) {
                            const double w = ew[ci];
                            if (!(w > 0.0)) continue;
                            chosenCi = ci;
                            if (draw < w) break;
                            draw -= w;
                        }
                        return cl.buildEmbeddingAt(chosenCi);
                    }
                    if (mode == 4) {
                        const double u = rng.uniformOpen01(
                            layout.word(RngPurpose::Auxiliary, fbCache.auxWord));
                        std::size_t target = static_cast<std::size_t>(
                            u * static_cast<double>(fbCache.validCount));
                        if (target >= fbCache.validCount) target = fbCache.validCount - 1;
                        std::size_t chosenCi = 0;
                        const auto& ep = fbCache.entryPass;
                        for (std::size_t ci = 0; ci < ep.size(); ++ci) {
                            if (ep[ci] == 0) continue;
                            chosenCi = ci;
                            if (target == 0) break;
                            --target;
                        }
                        return cl.buildEmbeddingAt(chosenCi);
                    }
                    if (mode == 5) {
                        const double u = rng.uniformOpen01(
                            layout.word(RngPurpose::Auxiliary, fbCache.auxWord));
                        std::size_t pick = static_cast<std::size_t>(
                            u * static_cast<double>(cl.size()));
                        if (pick >= cl.size()) pick = cl.size() - 1;
                        return cl.buildEmbeddingAt(pick);
                    }
                    return cl.buildEmbeddingAt(fbCache.pickedCi);
                };
                const std::uint64_t drawIndex = hasDelays ? rng_draw_counter++ : output.event_count;
                next_elapsed = total > 0.0
                    ? elapsed + rng.exponential(layout.word(RngPurpose::WaitingTime, drawIndex), total)
                    : std::numeric_limits<double>::infinity();
                if (total > 0.0) {
                    // PERF-01 / NFN-14b: O(R) reaction selection with O(1) uniform match pick
                    // (eliminating matches.front() bias and O(total matches) linear scan).
                    double choice = rng.uniformOpen01(
                        layout.word(RngPurpose::FamilyChoice, drawIndex)) * total;
                    bool found = false;
                    std::optional<std::size_t> lastPositive;
                    for (std::size_t index = 0; index < model.expanded_rules.size(); ++index) {
                        const double rProp = rulePropensities[index];
                        if (rProp <= 0.0) continue;
                        lastPositive = index;
                        if (choice < rProp) {
                            const auto& rule = model.expanded_rules[index];
                            selected_rule = index;
                            if (populationOnlyReactants(rule)) {
                                selected_population_rule = true;
                                selected_mixed_lumped_rule = false;
                                found = true;
                                break;
                            }
                            selected_population_rule = false;
                            selected_mixed_lumped_rule = mixedLumped[index].enabled;
                            if (ruleUsedInc[index] == 1) {
                                if (ruleIncCounts[index] == 0) refuse("selected rule has no candidate match");
                                selected_match = sampleIncMatch(index);
                            } else if (ruleUsedInc[index] >= 3) {
                                selected_match = sampleFallbackConnMatch(index);
                            } else if (!matchWeights[index].empty()) {
                                std::size_t pick = matchWeights[index].size() - 1;
                                for (std::size_t k = 0; k < matchWeights[index].size(); ++k) {
                                    if (choice < matchWeights[index][k]) {
                                        pick = k;
                                        break;
                                    }
                                    choice -= matchWeights[index][k];
                                }
                                if (arrRuleSingleList[index] != IncrementalRuleIndex::kNone) {
                                    const auto p = incIndex.singleList(arrRuleSingleList[index]).particles()[pick];
                                    selected_match = Embedding({p}, {state.typeAtSlot(p.index)});
                                } else if (ruleUsedInc[index] == 2) {
                                    const auto& l0 = incIndex.singleList(ruleIncPlans[index].list0);
                                    selected_match = Embedding({l0.particles()[pick]}, {l0.node.molecule_type});
                                } else {
                                    selected_match = matches[index][pick];
                                }
                            } else {
                                const std::size_t mCount = matches[index].size();
                                if (mCount == 0) refuse("selected rule has no candidate match");
                                std::size_t pick = static_cast<std::size_t>(
                                    (choice / rProp) * static_cast<double>(mCount));
                                if (pick >= mCount) pick = mCount - 1;
                                selected_match = matches[index][pick];
                            }
                            found = true;
                            break;
                        }
                        choice -= rProp;
                    }
                    if (!found && lastPositive.has_value()) {
                        const std::size_t index = *lastPositive;
                        const auto& rule = model.expanded_rules[index];
                        selected_rule = index;
                        selected_population_rule = populationOnlyReactants(rule);
                        selected_mixed_lumped_rule = !selected_population_rule && mixedLumped[index].enabled;
                        if (!selected_population_rule) {
                            if (ruleUsedInc[index] == 1) {
                                if (ruleIncCounts[index] == 0) refuse("selected rule has no candidate match");
                                selected_match = sampleIncMatch(index);
                            } else if (ruleUsedInc[index] >= 3) {
                                selected_match = sampleFallbackConnMatch(index);
                            } else if (arrRuleSingleList[index] != IncrementalRuleIndex::kNone) {
                                const auto& parts = incIndex.singleList(arrRuleSingleList[index]).particles();
                                if (parts.empty()) refuse("selected rule has no candidate match");
                                const auto p = parts.back();
                                selected_match = Embedding({p}, {state.typeAtSlot(p.index)});
                            } else if (ruleUsedInc[index] == 2) {
                                const auto& l0 = incIndex.singleList(ruleIncPlans[index].list0);
                                if (l0.empty()) refuse("selected rule has no candidate match");
                                selected_match = Embedding({l0.particles().back()}, {l0.node.molecule_type});
                            } else {
                                if (matches[index].empty()) refuse("selected rule has no candidate match");
                                selected_match = matches[index].back();
                            }
                        }
                        found = true;
                    }
                    if (!found) refuse("reaction selection lost floating-point mass");
                }
                pending = true;
            }
            if (hasDelays) {
                const double absNow = request.start_time + elapsed;
                const double nextKnotAbs = hasExpressionDelays
                    ? delayHistory.nextKnotTime(absNow)
                    : std::numeric_limits<double>::infinity();
                const double nextCompAbs = hasDelayedRules
                    ? pendingCompletions.nextTime()
                    : std::numeric_limits<double>::infinity();
                const double nextDetAbs = std::min(nextKnotAbs, nextCompAbs);
                const double nextDetElapsed = std::isfinite(nextDetAbs)
                    ? (nextDetAbs - request.start_time)
                    : std::numeric_limits<double>::infinity();
                if (nextDetElapsed <= sample_elapsed && nextDetElapsed <= next_elapsed) {
                    elapsed = std::max(elapsed, nextDetElapsed);
                    pending = false;
                    const double curAbs = request.start_time + elapsed;
                    bool compApplied = false;
                    if (hasDelayedRules) {
                        const double tol = 1e-15 * std::max(1.0, std::abs(curAbs));
                        while (!pendingCompletions.empty() &&
                               pendingCompletions.nextTime() <= curAbs + tol) {
                            auto entry = pendingCompletions.pop();
                            applyPendingCompletion(entry.payload);
                            compApplied = true;
                        }
                    }
                    if (compApplied && hasExpressionDelays) {
                        recordDelayHistory(curAbs);
                    }
                    if (hasExpressionDelays && delayHistory.advanceTo(curAbs)) {
                        refreshDelaySlots();
                    }
                    continue;
                }
            }
            if (next_elapsed > sample_elapsed) break;
            if (output.event_count >= request.max_events) refuse("event budget exhausted");
            if (!(next_elapsed > elapsed)) refuse("event clock cannot advance");
            elapsed = next_elapsed;

            const auto& rule = model.expanded_rules[selected_rule];
            if (rule.delay_duration > 0.0 && !selected_population_rule && !selected_mixed_lumped_rule) {
                // Only whole-complex deletion (DestroyComplex) has zero surviving
                // products; DeleteMolecules (Destroy) on a bonded complex leaves
                // partner molecules that must stay sequestered until t + tau.
                const bool isPureDeg = !rule.pattern.nodes.empty() &&
                    !rule.non_consuming_delay &&
                    !rule.actions.empty() &&
                    std::all_of(rule.actions.begin(), rule.actions.end(), [](const ActionIR& a) {
                        return a.kind == ActionKind::DestroyComplex;
                    });
                if (!isPureDeg) {
                    PendingNfnextCompletion comp;
                    comp.rule_index = selected_rule;
                    comp.non_consuming_synthesis = rule.non_consuming_delay;
                    if (!rule.created_compartment_inherit.empty()) {
                        for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                            const auto cidIt = ruleCreatedIds[selected_rule].find(createdNode);
                            if (cidIt != ruleCreatedIds[selected_rule].end()) {
                                const auto resolved = resolveInheritedCompOn(
                                    state, rule, createdNode, donorNode,
                                    [&](std::size_t idx) { return selected_match.particle(idx); },
                                    selected_match.particles().size(), scratchMembers);
                                if (resolved) comp.inherited_compartments.emplace_back(cidIt->second, *resolved);
                            }
                        }
                    }
                    if (!rule.pattern.nodes.empty() && !rule.non_consuming_delay) {
                        // Consuming delayed rule: snapshot and sequester full connected complexes.
                        std::unordered_map<std::uint32_t, std::size_t> slotToSeqIdx;
                        std::vector<ParticleId> seqPids;
                        for (const auto rootPid : selected_match.particles()) {
                            if (!state.alive(rootPid)) continue;
                            state.complexMembers(rootPid, scratchMembers);
                            for (const auto memberPid : scratchMembers) {
                                if (!state.alive(memberPid)) continue;
                                if (slotToSeqIdx.emplace(memberPid.index, seqPids.size()).second) {
                                    seqPids.push_back(memberPid);
                                }
                            }
                        }
                        comp.particles.reserve(seqPids.size());
                        for (std::size_t i = 0; i < seqPids.size(); ++i) {
                            const auto pid = seqPids[i];
                            const TypeId tid = state.type(pid);
                            const auto nSites = static_cast<std::uint16_t>(model.molecule_types.at(tid).sites.size());
                            SequesteredParticle sp;
                            sp.type = tid;
                            sp.compartment = state.compartment(pid);
                            sp.site_states.resize(nSites);
                            for (std::uint16_t s = 0; s < nSites; ++s) {
                                sp.site_states[s] = state.siteState(pid, s);
                                if (state.bound(pid, s)) {
                                    const auto b = state.bond(pid, s);
                                    const auto otherIt = slotToSeqIdx.find(b.particle.index);
                                    if (otherIt != slotToSeqIdx.end() &&
                                        (i < otherIt->second || (i == otherIt->second && s < b.site))) {
                                        comp.bonds.push_back(SequesteredBond{i, s, otherIt->second, b.site});
                                    }
                                }
                            }
                            comp.particles.push_back(std::move(sp));
                        }
                        comp.match_node_to_particle.reserve(selected_match.particles().size());
                        for (const auto pid : selected_match.particles()) {
                            comp.match_node_to_particle.push_back(slotToSeqIdx.at(pid.index));
                        }
                        if (selected_match.hasSiteMaps()) {
                            comp.match_site_maps = selected_match.siteMaps();
                        }
                        for (const auto pid : seqPids) {
                            if (state.alive(pid)) state.destroy(pid);
                        }
                        enforceConstantSeeds();
                    }
                    const double absNow = request.start_time + elapsed;
                    pendingCompletions.push(absNow + rule.delay_duration, std::move(comp));
                    if (hasExpressionDelays) {
                        recordDelayHistory(absNow);
                    }
                    ++output.event_count;
                    pending = false;
                    continue;
                }
            }
            if (selected_population_rule) {
                PopulationCounts required;
                for (const auto& node : rule.pattern.nodes) ++required[location(node)];
                for (const auto& [key, stoich] : required) {
                    if (populationCount(key) < stoich) refuse("population underflow");
                }
                for (const auto& [key, stoich] : required) {
                    population_counts.at(key) -= stoich;
                }
                std::map<PatternNodeId, CreatedMoleculeId> node_to_created;
                std::map<PatternNodeId, TypeId> created_types;
                std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> created_states;
                std::map<PatternNodeId, CompartmentId> created_compartments;
                CreatedMoleculeId next_created = 0;
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::Create) {
                        if (!node_to_created.count(action.target_node)) {
                            node_to_created[action.target_node] = next_created++;
                            created_types[action.target_node] = action.molecule_type;
                        }
                    } else if (action.kind == ActionKind::SetSiteState && action.target_node >= rule.pattern.nodes.size()) {
                        created_states[action.target_node].push_back({action.site, action.value});
                    } else if (action.kind == ActionKind::SetCompartment && action.target_node >= rule.pattern.nodes.size()) {
                        created_compartments[action.target_node] = static_cast<CompartmentId>(action.value);
                    }
                }
                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                    if (!created_compartments.count(createdNode) &&
                        donorNode < rule.pattern.nodes.size() &&
                        rule.pattern.nodes[donorNode].compartment.has_value()) {
                        created_compartments[createdNode] = *rule.pattern.nodes[donorNode].compartment;
                    }
                }
                std::map<CreatedMoleculeId, ParticleId> created_particles;
                for (const auto& [node, cid] : node_to_created) {
                    const TypeId type = created_types[node];
                    if (model.molecule_types.at(type).is_population) {
                        if (created_states.count(node)) refuse("stateful population products are not supported");
                        const auto location = created_compartments.find(node);
                        incrementPopulation(
                            {type, location == created_compartments.end()
                                       ? std::nullopt
                                       : std::make_optional(location->second)},
                            1);
                        continue;
                    }
                    CompartmentId comp = 0;
                    auto cit = created_compartments.find(node);
                    if (cit != created_compartments.end()) comp = cit->second;
                    const auto pid = state.create(type, comp);
                    created_particles[cid] = pid;
                    auto sit = created_states.find(node);
                    if (sit != created_states.end()) {
                        for (const auto& [site, val] : sit->second)
                            state.setSiteState(pid, static_cast<std::uint16_t>(site), val);
                    }
                }
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::Bind) {
                        const bool first_created = action.target_node >= rule.pattern.nodes.size();
                        const bool second_created = action.partner_node >= rule.pattern.nodes.size();
                        if (!(first_created && second_created))
                            refuse("unsupported mixed population-reactant binding in lumped rule");
                        const auto c1 = node_to_created.at(action.target_node);
                        const auto c2 = node_to_created.at(action.partner_node);
                        if (!created_particles.count(c1) || !created_particles.count(c2))
                            refuse("population-particle binding in lumped rule is not supported");
                        state.bind(created_particles.at(c1), static_cast<std::uint16_t>(action.site),
                                   created_particles.at(c2), static_cast<std::uint16_t>(action.partner_site));
                    } else if (action.kind == ActionKind::Destroy || action.kind == ActionKind::DestroyComplex ||
                               action.kind == ActionKind::Create || action.kind == ActionKind::SetSiteState ||
                               action.kind == ActionKind::SetCompartment) {
                    } else {
                        refuse("unsupported action in population-only lumped rule");
                    }
                }
                restoreRetainedPopulations(rule);
                enforceConstantSeeds();
                if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
                if (hasExpressionDelays) {
                    recordDelayHistory(request.start_time + elapsed);
                }
                ++output.event_count;
                pending = false;
                continue;
            }
            if (selected_mixed_lumped_rule) {
                const auto& info = mixedLumped[selected_rule];
                for (const auto& [key, stoich] : info.popReactantCounts) {
                    if (populationCount(key) < stoich) refuse("population underflow");
                }
                for (const auto& [key, stoich] : info.popReactantCounts) {
                    population_counts.at(key) -= stoich;
                }

                MatchEmbedding full_embedding;
                std::vector<std::vector<std::uint16_t>> fullSiteMaps;
                if (selected_match.hasSiteMaps()) fullSiteMaps.resize(rule.pattern.nodes.size());
                for (std::size_t pi = 0; pi < info.particleReactantNodes.size() && pi < selected_match.particles().size(); ++pi) {
                    const auto origNode = info.particleReactantNodes[pi];
                    full_embedding.bindNode(origNode, selected_match.particle(pi));
                    if (selected_match.hasSiteMaps() && pi < selected_match.siteMaps().size()) {
                        fullSiteMaps[origNode] = selected_match.siteMaps()[pi];
                    }
                }
                if (!fullSiteMaps.empty()) full_embedding.setSiteMaps(std::move(fullSiteMaps));

                // NFN-14c / L2-06-16: Capture beforeCompartments BEFORE SetCompartment runs!
                std::vector<CompartmentId> beforeCompartments;
                std::set<ParticleId> explicitParticles;
                if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                    beforeCompartments.assign(info.particleReactantNodes.size(), 0);
                    for (std::size_t i = 0; i < info.particleReactantNodes.size(); ++i) {
                        try {
                            const auto p = full_embedding.particle(info.particleReactantNodes[i]);
                            explicitParticles.insert(p);
                            if (state.alive(p)) beforeCompartments[i] = state.compartment(p);
                        } catch (...) {}
                    }
                }

                std::map<PatternNodeId, CreatedMoleculeId> node_to_created;
                std::map<PatternNodeId, TypeId> created_types;
                std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> created_states;
                std::map<PatternNodeId, CompartmentId> created_compartments;
                CreatedMoleculeId next_created = 0;
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::Create) {
                        if (!node_to_created.count(action.target_node)) {
                            node_to_created[action.target_node] = next_created++;
                            created_types[action.target_node] = action.molecule_type;
                        }
                    } else if (action.kind == ActionKind::SetSiteState && action.target_node >= rule.pattern.nodes.size()) {
                        created_states[action.target_node].push_back({action.site, action.value});
                    } else if (action.kind == ActionKind::SetCompartment && action.target_node >= rule.pattern.nodes.size()) {
                        created_compartments[action.target_node] = static_cast<CompartmentId>(action.value);
                    }
                }
                auto isPopReactant = [&](PatternNodeId node) {
                    return node < rule.pattern.nodes.size() &&
                           model.molecule_types.at(rule.pattern.nodes[node].molecule_type).is_population;
                };
                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                    if (created_compartments.count(createdNode) || donorNode >= rule.pattern.nodes.size()) continue;
                    if (isPopReactant(donorNode)) {
                        if (rule.pattern.nodes[donorNode].compartment.has_value()) {
                            created_compartments[createdNode] = *rule.pattern.nodes[donorNode].compartment;
                        }
                    } else {
                        try {
                            const auto dp = full_embedding.particle(donorNode);
                            if (state.alive(dp)) created_compartments[createdNode] = state.compartment(dp);
                        } catch (...) {}
                    }
                }
                std::map<CreatedMoleculeId, ParticleId> created_particles;
                for (const auto& [node, cid] : node_to_created) {
                    const TypeId type = created_types[node];
                    if (model.molecule_types.at(type).is_population) {
                        if (created_states.count(node)) refuse("stateful population products are not supported");
                        const auto location = created_compartments.find(node);
                        incrementPopulation(
                            {type, location == created_compartments.end()
                                       ? std::nullopt
                                       : std::make_optional(location->second)},
                            1);
                        continue;
                    }
                    CompartmentId comp = 0;
                    auto cit = created_compartments.find(node);
                    if (cit != created_compartments.end()) comp = cit->second;
                    const auto pid = state.create(type, comp);
                    created_particles[cid] = pid;
                    auto sit = created_states.find(node);
                    if (sit != created_states.end()) {
                        for (const auto& [site, val] : sit->second)
                            state.setSiteState(pid, static_cast<std::uint16_t>(site), val);
                    }
                }

                auto resolveEndpoint = [&](PatternNodeId node, std::uint16_t site, ParticleId& pid, std::uint16_t& outSite) -> bool {
                    if (node < rule.pattern.nodes.size()) {
                        if (isPopReactant(node)) return false;
                        try { pid = full_embedding.particle(node); } catch (...) { return false; }
                        outSite = full_embedding.mappedSite(node, site);
                        return state.alive(pid);
                    }
                    auto it = node_to_created.find(node);
                    if (it == node_to_created.end()) return false;
                    auto pit = created_particles.find(it->second);
                    if (pit == created_particles.end()) return false; // population product
                    pid = pit->second;
                    outSite = site;
                    return state.alive(pid);
                };

                for (const auto& action : rule.actions) {
                    switch (action.kind) {
                    case ActionKind::Create:
                    case ActionKind::SetCompartment:
                        break;
                    case ActionKind::SetSiteState: {
                        if (action.target_node < rule.pattern.nodes.size()) {
                            if (isPopReactant(action.target_node)) refuse("state changes on population reactants are not supported");
                            try {
                                const auto pid = full_embedding.particle(action.target_node);
                                const auto mapped = full_embedding.mappedSite(action.target_node, action.site);
                                if (state.alive(pid)) state.setSiteState(pid, mapped, action.value);
                            } catch (...) { refuse("invalid embedding for SetSiteState"); }
                        } else {
                            auto it = node_to_created.find(action.target_node);
                            if (it != node_to_created.end()) {
                                auto pit = created_particles.find(it->second);
                                if (pit != created_particles.end() && state.alive(pit->second))
                                    state.setSiteState(pit->second, action.site, action.value);
                            }
                        }
                        break;
                    }
                    case ActionKind::Unbind: {
                        ParticleId a,b; std::uint16_t sa,sb;
                        if (!resolveEndpoint(action.target_node, action.site, a, sa) ||
                            !resolveEndpoint(action.partner_node, action.partner_site, b, sb)) {
                            if (isPopReactant(action.target_node) || isPopReactant(action.partner_node))
                                refuse("bonds involving lumped population reactants are not supported");
                            refuse("invalid endpoints for Unbind");
                        }
                        if (state.bound(a, sa)) state.unbind(a, sa);
                        break;
                    }
                    case ActionKind::Bind: {
                        ParticleId a,b; std::uint16_t sa,sb;
                        if (!resolveEndpoint(action.target_node, action.site, a, sa) ||
                            !resolveEndpoint(action.partner_node, action.partner_site, b, sb)) {
                            if (isPopReactant(action.target_node) || isPopReactant(action.partner_node))
                                refuse("bonds involving lumped population reactants are not supported");
                            refuse("invalid endpoints for Bind");
                        }
                        state.bind(a, sa, b, sb);
                        break;
                    }
                    case ActionKind::Destroy: {
                        if (isPopReactant(action.target_node)) break;
                        try {
                            const auto pid = full_embedding.particle(action.target_node);
                            if (state.alive(pid)) state.destroy(pid);
                        } catch (...) { refuse("invalid embedding for Destroy"); }
                        break;
                    }
                    case ActionKind::DestroyComplex: {
                        if (isPopReactant(action.target_node)) break; // lumped count consumed above
                        try {
                            const auto root = full_embedding.particle(action.target_node);
                            if (state.alive(root)) {
                                state.complexMembers(root, scratchMembers);
                                for (const auto particle : scratchMembers)
                                    if (state.alive(particle)) state.destroy(particle);
                            }
                        } catch (...) { refuse("invalid embedding for DestroyComplex"); }
                        break;
                    }
                    case ActionKind::MovePosition:
                        refuse("MovePosition not supported");
                    }
                }
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::SetCompartment && action.target_node < rule.pattern.nodes.size()) {
                        if (isPopReactant(action.target_node)) refuse("compartment changes on population reactants are not supported");
                        try {
                            const auto pid = full_embedding.particle(action.target_node);
                            if (state.alive(pid)) state.setCompartment(pid, static_cast<CompartmentId>(action.value));
                        } catch (...) {}
                    }
                }

                if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                    std::vector<std::pair<ParticleId, CompartmentId>> beforeComps;
                    beforeComps.reserve(info.particleReactantNodes.size());
                    for (std::size_t i = 0; i < info.particleReactantNodes.size() && i < beforeCompartments.size(); ++i) {
                        try {
                            beforeComps.emplace_back(
                                full_embedding.particle(info.particleReactantNodes[i]),
                                beforeCompartments[i]);
                        } catch (...) {}
                    }
                    applySurfaceAndConnectedTransport(rule, full_embedding, beforeComps, explicitParticles);
                }

                restoreRetainedPopulations(rule);
                enforceConstantSeeds();
                if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
                if (hasExpressionDelays) {
                    recordDelayHistory(request.start_time + elapsed);
                }
                ++output.event_count;
                pending = false;
                continue;
            }
            // Zero-allocation direct apply for 1-node pure SetSiteState cached Arrhenius rules.
            if (arrRuleSingleList[selected_rule] != IncrementalRuleIndex::kNone &&
                !hasDelays && constantSeeds.empty() && !hasAnyPopulationType &&
                rule.created_compartment_inherit.empty()) {
                const ParticleId p0 = selected_match.particle(0);
                for (const auto& act : rule.actions) {
                    state.setSiteStateUnchecked(p0, static_cast<std::uint16_t>(act.site), act.value);
                }
                ++output.event_count;
                pending = false;
                continue;
            }
            // Handle rules with simple lumped population molecule creates/destroys in normal path
            // (e.g. particle->population map rules). applyTransformation operates on particle graph
            // and would create population types as particles; convert to lumped counts instead.
            bool hasSimplePopulationActionEffect = false;
            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::Create &&
                    model.molecule_types.at(action.molecule_type).is_population) {
                    hasSimplePopulationActionEffect = true;
                    break;
                }
                if ((action.kind == ActionKind::Destroy || action.kind == ActionKind::DestroyComplex) &&
                    action.target_node < rule.pattern.nodes.size() &&
                    model.molecule_types.at(rule.pattern.nodes[action.target_node].molecule_type).is_population) {
                    // simple standalone pop reactant consumed in a rule not classified as pop-only/mixed-lumped
                    hasSimplePopulationActionEffect = true;
                    break;
                }
            }
            if (hasSimplePopulationActionEffect) {
                std::vector<std::pair<ParticleId, CompartmentId>> beforeComps;
                std::set<ParticleId> explicitParticles;
                if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                    beforeComps.reserve(selected_match.particles().size());
                    for (const auto& p : selected_match.particles()) {
                        beforeComps.emplace_back(p, state.compartment(p));
                        explicitParticles.insert(p);
                    }
                }
                MatchEmbedding match_embedding;
                for (std::size_t node = 0; node < selected_match.particles().size(); ++node) {
                    match_embedding.bindNode(node, selected_match.particle(node));
                }
                if (selected_match.hasSiteMaps()) {
                    match_embedding.setSiteMaps(selected_match.siteMaps());
                }

                // Manual action interpretation with lumped population handling.
                std::map<PatternNodeId, CreatedMoleculeId> node_to_created;
                std::map<PatternNodeId, TypeId> created_types;
                std::map<PatternNodeId, std::vector<std::pair<std::uint32_t, std::int32_t>>> created_states;
                std::map<PatternNodeId, CompartmentId> created_compartments;
                CreatedMoleculeId next_created = 0;
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::Create) {
                        if (!node_to_created.count(action.target_node)) {
                            node_to_created[action.target_node] = next_created++;
                            created_types[action.target_node] = action.molecule_type;
                        }
                    } else if (action.kind == ActionKind::SetSiteState && action.target_node >= rule.pattern.nodes.size()) {
                        created_states[action.target_node].push_back({action.site, action.value});
                    } else if (action.kind == ActionKind::SetCompartment && action.target_node >= rule.pattern.nodes.size()) {
                        created_compartments[action.target_node] = static_cast<CompartmentId>(action.value);
                    }
                }
                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                    if (!created_compartments.count(createdNode) &&
                        donorNode < selected_match.particles().size()) {
                        const auto dp = selected_match.particle(donorNode);
                        if (state.alive(dp)) created_compartments[createdNode] = state.compartment(dp);
                    }
                }
                std::map<CreatedMoleculeId, ParticleId> created_particles;
                for (const auto& [node, cid] : node_to_created) {
                    const TypeId type = created_types[node];
                    if (model.molecule_types.at(type).is_population) {
                        if (created_states.count(node)) refuse("stateful population products are not supported");
                        const auto location = created_compartments.find(node);
                        incrementPopulation(
                            {type, location == created_compartments.end()
                                       ? std::nullopt
                                       : std::make_optional(location->second)},
                            1);
                        continue;
                    }
                    CompartmentId comp = 0;
                    auto cit = created_compartments.find(node);
                    if (cit != created_compartments.end()) comp = cit->second;
                    const auto pid = state.create(type, comp);
                    created_particles[cid] = pid;
                    auto sit = created_states.find(node);
                    if (sit != created_states.end()) {
                        for (const auto& [site, val] : sit->second)
                            state.setSiteState(pid, static_cast<std::uint16_t>(site), val);
                    }
                }

                auto isPopReactantType = [&](PatternNodeId node) {
                    return node < rule.pattern.nodes.size() &&
                           model.molecule_types.at(rule.pattern.nodes[node].molecule_type).is_population;
                };
                auto resolveEndpoint = [&](PatternNodeId node, std::uint16_t site, ParticleId& pid, std::uint16_t& outSite) -> bool {
                    if (node < rule.pattern.nodes.size()) {
                        if (isPopReactantType(node)) return false;
                        try { pid = match_embedding.particle(node); } catch (...) { return false; }
                        outSite = match_embedding.mappedSite(node, site);
                        return state.alive(pid);
                    }
                    auto it = node_to_created.find(node);
                    if (it == node_to_created.end()) return false;
                    auto pit = created_particles.find(it->second);
                    if (pit == created_particles.end()) return false;
                    pid = pit->second;
                    outSite = site;
                    return state.alive(pid);
                };

                for (const auto& action : rule.actions) {
                    switch (action.kind) {
                    case ActionKind::Create:
                    case ActionKind::SetCompartment:
                        break;
                    case ActionKind::SetSiteState: {
                        if (action.target_node < rule.pattern.nodes.size()) {
                            if (isPopReactantType(action.target_node)) refuse("state changes on population reactants are not supported");
                            try {
                                const auto pid = match_embedding.particle(action.target_node);
                                const auto mapped = match_embedding.mappedSite(action.target_node, action.site);
                                if (state.alive(pid)) state.setSiteState(pid, mapped, action.value);
                            } catch (...) { refuse("invalid embedding for SetSiteState"); }
                        } else {
                            auto it = node_to_created.find(action.target_node);
                            if (it != node_to_created.end()) {
                                auto pit = created_particles.find(it->second);
                                if (pit != created_particles.end() && state.alive(pit->second))
                                    state.setSiteState(pit->second, action.site, action.value);
                            }
                        }
                        break;
                    }
                    case ActionKind::Unbind: {
                        ParticleId a,b; std::uint16_t sa,sb;
                        if (!resolveEndpoint(action.target_node, action.site, a, sa) ||
                            !resolveEndpoint(action.partner_node, action.partner_site, b, sb)) {
                            refuse("invalid endpoints for Unbind in lumped-population rule");
                        }
                        if (state.bound(a, sa)) state.unbind(a, sa);
                        break;
                    }
                    case ActionKind::Bind: {
                        ParticleId a,b; std::uint16_t sa,sb;
                        if (!resolveEndpoint(action.target_node, action.site, a, sa) ||
                            !resolveEndpoint(action.partner_node, action.partner_site, b, sb)) {
                            refuse("invalid endpoints for Bind in lumped-population rule");
                        }
                        state.bind(a, sa, b, sb);
                        break;
                    }
                    case ActionKind::Destroy: {
                        if (action.target_node < rule.pattern.nodes.size() &&
                            model.molecule_types.at(rule.pattern.nodes[action.target_node].molecule_type).is_population) {
                            const auto key = location(rule.pattern.nodes[action.target_node]);
                            if (populationCount(key) == 0) refuse("population underflow");
                            --population_counts.at(key);
                            break;
                        }
                        try {
                            const auto pid = match_embedding.particle(action.target_node);
                            if (state.alive(pid)) state.destroy(pid);
                        } catch (...) { refuse("invalid embedding for Destroy"); }
                        break;
                    }
                    case ActionKind::DestroyComplex: {
                        if (action.target_node < rule.pattern.nodes.size() &&
                            model.molecule_types.at(rule.pattern.nodes[action.target_node].molecule_type).is_population) {
                            const auto key = location(rule.pattern.nodes[action.target_node]);
                            if (populationCount(key) == 0) refuse("population underflow");
                            --population_counts.at(key);
                            break;
                        }
                        try {
                            const auto root = match_embedding.particle(action.target_node);
                            if (state.alive(root)) {
                                state.complexMembers(root, scratchMembers);
                                for (const auto particle : scratchMembers)
                                    if (state.alive(particle)) state.destroy(particle);
                            }
                        } catch (...) { refuse("invalid embedding for DestroyComplex"); }
                        break;
                    }
                    case ActionKind::MovePosition:
                        refuse("MovePosition not supported");
                    }
                }
                for (const auto& action : rule.actions) {
                    if (action.kind == ActionKind::SetCompartment && action.target_node < rule.pattern.nodes.size()) {
                        if (isPopReactantType(action.target_node)) refuse("compartment changes on population reactants are not supported");
                        try {
                            const auto pid = match_embedding.particle(action.target_node);
                            if (state.alive(pid)) state.setCompartment(pid, static_cast<CompartmentId>(action.value));
                        } catch (...) {}
                    }
                }
                if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                    applySurfaceAndConnectedTransport(rule, match_embedding, beforeComps, explicitParticles);
                }

                enforceConstantSeeds();
                if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
                if (hasExpressionDelays) {
                    recordDelayHistory(request.start_time + elapsed);
                }
                ++output.event_count;
                pending = false;
                continue;
            }

            std::vector<CompartmentId> beforeCompartments;
            std::set<ParticleId> explicitParticles;
            if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                beforeCompartments.reserve(selected_match.particles().size());
                for (const auto& p : selected_match.particles()) {
                    beforeCompartments.push_back(state.compartment(p));
                    explicitParticles.insert(p);
                }
            }
            // NFN-09a / A03-06: Capture donor compartments for created molecules BEFORE transformation.
            std::vector<std::pair<CreatedMoleculeId, CompartmentId>> inheritedCompartments;
            if (!rule.created_compartment_inherit.empty()) {
                inheritedCompartments.reserve(rule.created_compartment_inherit.size());
                for (const auto& [createdNode, donorNode] : rule.created_compartment_inherit) {
                    const auto cidIt = ruleCreatedIds[selected_rule].find(createdNode);
                    if (cidIt != ruleCreatedIds[selected_rule].end()) {
                        const auto resolved = resolveInheritedCompOn(
                            state, rule, createdNode, donorNode,
                            [&](std::size_t idx) { return selected_match.particle(idx); },
                            selected_match.particles().size(), scratchMembers);
                        if (resolved) inheritedCompartments.emplace_back(cidIt->second, *resolved);
                    }
                }
            }

            std::vector<std::pair<CreatedMoleculeId, ParticleId>> createdOut;
            applyTransformationDirect(
                compiled_transformations[selected_rule],
                selected_match.particles().data(),
                selected_match.particles().size(),
                selected_match.hasSiteMaps() ? &selected_match.siteMaps() : nullptr,
                state,
                inheritedCompartments.empty() ? nullptr : &createdOut);

            for (const auto& [cid, comp] : inheritedCompartments) {
                for (const auto& [createdCid, createdPid] : createdOut) {
                    if (createdCid == cid && state.alive(createdPid)) {
                        state.setCompartment(createdPid, comp);
                        break;
                    }
                }
            }

            for (const auto& action : rule.actions) {
                if (action.kind == ActionKind::SetCompartment) {
                    if (action.target_node < selected_match.particles().size()) {
                        const auto p = selected_match.particle(action.target_node);
                        if (state.alive(p)) {
                            state.setCompartment(p, static_cast<CompartmentId>(action.value));
                        }
                    }
                }
            }

            if (!rule.surface_transports.empty() || rule.move_connected || rule.species_level_transport) {
                MatchEmbedding match_embedding;
                for (std::size_t node = 0; node < selected_match.particles().size(); ++node) {
                    match_embedding.bindNode(node, selected_match.particle(node));
                }
                if (selected_match.hasSiteMaps()) {
                    match_embedding.setSiteMaps(selected_match.siteMaps());
                }
                std::vector<std::pair<ParticleId, CompartmentId>> beforeComps;
                beforeComps.reserve(beforeCompartments.size());
                for (std::size_t node = 0; node < beforeCompartments.size() && node < selected_match.particles().size(); ++node) {
                    beforeComps.emplace_back(selected_match.particle(node), beforeCompartments[node]);
                }
                applySurfaceAndConnectedTransport(rule, match_embedding, beforeComps, explicitParticles);
            }

            enforceConstantSeeds();
            if (state.liveCount() > request.max_particles) refuse("particle budget exhausted");
            if (hasExpressionDelays) {
                recordDelayHistory(request.start_time + elapsed);
            }
            ++output.event_count;
            pending = false;
        }
        std::vector<double> row{sample};
        for (const auto& obs : observables)
            row.push_back(evaluateObservable(obs));
        output.rows.push_back(std::move(row));
    }
    if (modelOwner) {
        state.enableDirtyTracking(false);
        output.final_state = std::make_shared<BngExecutionState>(BngExecutionState{
            std::move(modelOwner), std::move(state), std::move(population_counts),
            std::move(compartmentalized_populations), request.sample_times.back(), seed, stream,
            std::move(delayHistory), std::move(pendingCompletions),
            std::move(currentDelayLags), std::move(currentRuleDelays), rng_draw_counter});
    }
    return output;
}

std::string formatFinalSpecies(const BngExecutionState& state) {
    if (!state.model) return {};
    const auto& model = *state.model;
    const auto& graph = state.graph;

    std::map<std::uint32_t, std::vector<ParticleId>> complexes;
    for (const auto p : graph.liveParticles()) {
        complexes[graph.complexId(p)].push_back(p);
    }

    const auto compartmentName = [&](CompartmentId cid) -> std::string {
        if (cid < model.compartments.size()) return model.compartments[cid].name;
        return {};
    };

    auto siteStateString = [&](ParticleId p, std::size_t si) -> std::string {
        const auto& type = model.molecule_types.at(graph.type(p));
        if (si >= type.sites.size() || type.sites[si].states.empty()) return {};
        const auto st = graph.siteState(p, static_cast<std::uint16_t>(si));
        if (st >= 0 && static_cast<std::size_t>(st) < type.sites[si].states.size()) {
            return type.sites[si].states[static_cast<std::size_t>(st)];
        }
        return {};
    };

    // NFN-15: Canonicalize complex molecule order & duplicate-site order via
    // Weisfeiler-Lehman color refinement + exact tie-breaking so isomorphic
    // species always format identically and merge into one .species line.
    std::map<std::string, std::uint64_t> speciesCounts;
    for (auto& complexEntry : complexes) {
        auto& members = complexEntry.second;
        const std::size_t k = members.size();
        if (k == 0) continue;
        std::unordered_map<std::uint32_t, std::size_t> slotToLocal;
        slotToLocal.reserve(k * 2);
        for (std::size_t i = 0; i < k; ++i) slotToLocal[members[i].index] = i;

        auto formatOrder = [&](const std::vector<std::size_t>& order) -> std::string {
            std::vector<std::size_t> posOf(k, k);
            for (std::size_t pos = 0; pos < k; ++pos) posOf[order[pos]] = pos;

            using EndpointKey = std::pair<std::uint32_t, std::uint16_t>;
            std::map<std::pair<EndpointKey, EndpointKey>, std::size_t> bondIds;
            std::size_t nextBond = 1;
            auto bondIdFor = [&](ParticleId a, std::uint16_t sa, ParticleId b, std::uint16_t sb) {
                EndpointKey k1{a.index, sa};
                EndpointKey k2{b.index, sb};
                if (k2 < k1) std::swap(k1, k2);
                auto [it, inserted] = bondIds.emplace(std::make_pair(k1, k2), nextBond);
                if (inserted) ++nextBond;
                return it->second;
            };

            std::ostringstream complexText;
            for (std::size_t pos = 0; pos < k; ++pos) {
                if (pos != 0) complexText << '.';
                const auto p = members[order[pos]];
                const auto& type = model.molecule_types.at(graph.type(p));
                // Group sites by name preserving declaration order of distinct names,
                // and sort duplicate-named sites canonically.
                std::vector<std::string> nameOrder;
                std::map<std::string, std::vector<std::size_t>> byName;
                for (std::size_t si = 0; si < type.sites.size(); ++si) {
                    const auto& sname = type.sites[si].name;
                    if (!byName.count(sname)) nameOrder.push_back(sname);
                    byName[sname].push_back(si);
                }
                std::vector<std::size_t> siteOrder;
                siteOrder.reserve(type.sites.size());
                for (const auto& sname : nameOrder) {
                    auto& group = byName[sname];
                    if (group.size() > 1) {
                        std::sort(group.begin(), group.end(), [&](std::size_t a, std::size_t b) {
                            const auto sa = siteStateString(p, a);
                            const auto sb = siteStateString(p, b);
                            if (sa != sb) return sa < sb;
                            const bool ba = graph.bound(p, static_cast<std::uint16_t>(a));
                            const bool bb = graph.bound(p, static_cast<std::uint16_t>(b));
                            if (ba != bb) return ba < bb;
                            if (ba && bb) {
                                const auto pa = graph.bond(p, static_cast<std::uint16_t>(a));
                                const auto pb = graph.bond(p, static_cast<std::uint16_t>(b));
                                const auto posA = posOf[slotToLocal.at(pa.particle.index)];
                                const auto posB = posOf[slotToLocal.at(pb.particle.index)];
                                if (posA != posB) return posA < posB;
                                const auto& tpa = model.molecule_types.at(graph.type(pa.particle));
                                const auto& tpb = model.molecule_types.at(graph.type(pb.particle));
                                const std::string psa = pa.site < tpa.sites.size() ? tpa.sites[pa.site].name : "";
                                const std::string psb = pb.site < tpb.sites.size() ? tpb.sites[pb.site].name : "";
                                if (psa != psb) return psa < psb;
                            }
                            return a < b;
                        });
                    }
                    for (const auto si : group) siteOrder.push_back(si);
                }

                complexText << type.name << '(';
                for (std::size_t oi = 0; oi < siteOrder.size(); ++oi) {
                    if (oi != 0) complexText << ',';
                    const std::size_t si = siteOrder[oi];
                    const auto site = static_cast<std::uint16_t>(si);
                    complexText << type.sites[si].name;
                    const auto stStr = siteStateString(p, si);
                    if (!stStr.empty()) complexText << '~' << stStr;
                    if (graph.bound(p, site)) {
                        const auto partner = graph.bond(p, site);
                        complexText << '!' << bondIdFor(p, site, partner.particle, partner.site);
                    }
                }
                complexText << ')';
                if (!model.compartments.empty()) {
                    const auto cname = compartmentName(graph.compartment(p));
                    if (!cname.empty()) complexText << '@' << cname;
                }
            }
            return complexText.str();
        };

        if (k == 1) {
            ++speciesCounts[formatOrder({0})];
            continue;
        }

        // Initial local color per molecule (invariant under ParticleId and duplicate-site order).
        std::vector<std::string> color(k);
        for (std::size_t i = 0; i < k; ++i) {
            const auto p = members[i];
            const auto& type = model.molecule_types.at(graph.type(p));
            std::vector<std::string> siteTokens;
            siteTokens.reserve(type.sites.size());
            for (std::size_t si = 0; si < type.sites.size(); ++si) {
                std::string tok = type.sites[si].name;
                const auto stStr = siteStateString(p, si);
                if (!stStr.empty()) tok += "~" + stStr;
                tok += graph.bound(p, static_cast<std::uint16_t>(si)) ? "!1" : "!0";
                siteTokens.push_back(std::move(tok));
            }
            std::sort(siteTokens.begin(), siteTokens.end());
            std::ostringstream sig;
            sig << type.name;
            if (!model.compartments.empty()) sig << '@' << compartmentName(graph.compartment(p));
            sig << '(';
            for (std::size_t si = 0; si < siteTokens.size(); ++si) {
                if (si != 0) sig << ',';
                sig << siteTokens[si];
            }
            sig << ')';
            color[i] = sig.str();
        }

        std::vector<std::size_t> rank(k, 0);
        auto compressColors = [&]() {
            std::vector<std::string> sortedUnique = color;
            std::sort(sortedUnique.begin(), sortedUnique.end());
            sortedUnique.erase(std::unique(sortedUnique.begin(), sortedUnique.end()), sortedUnique.end());
            for (std::size_t i = 0; i < k; ++i) {
                rank[i] = static_cast<std::size_t>(
                    std::lower_bound(sortedUnique.begin(), sortedUnique.end(), color[i]) -
                    sortedUnique.begin());
            }
        };
        compressColors();
        for (int round = 0; round < 3; ++round) {
            std::vector<std::string> nextColor(k);
            for (std::size_t i = 0; i < k; ++i) {
                const auto p = members[i];
                const auto& type = model.molecule_types.at(graph.type(p));
                std::vector<std::string> nbTokens;
                for (std::size_t si = 0; si < type.sites.size(); ++si) {
                    const auto site = static_cast<std::uint16_t>(si);
                    if (!graph.bound(p, site)) continue;
                    const auto partner = graph.bond(p, site);
                    const auto nb = slotToLocal.at(partner.particle.index);
                    const auto& nbType = model.molecule_types.at(graph.type(partner.particle));
                    std::ostringstream nt;
                    nt << type.sites[si].name << '~' << siteStateString(p, si) << '-'
                       << (partner.site < nbType.sites.size() ? nbType.sites[partner.site].name : "")
                       << ':' << rank[nb];
                    nbTokens.push_back(nt.str());
                }
                std::sort(nbTokens.begin(), nbTokens.end());
                std::ostringstream nc;
                nc << rank[i] << '|';
                for (const auto& t : nbTokens) nc << t << ';';
                nextColor[i] = nc.str();
            }
            color = std::move(nextColor);
            compressColors();
        }

        std::vector<std::size_t> baseOrder(k);
        for (std::size_t i = 0; i < k; ++i) baseOrder[i] = i;
        std::sort(baseOrder.begin(), baseOrder.end(), [&](std::size_t a, std::size_t b) {
            if (rank[a] != rank[b]) return rank[a] < rank[b];
            return a < b;
        });

        // Partition into tied rank groups and count exact within-group permutations.
        std::vector<std::pair<std::size_t, std::size_t>> groups;
        std::size_t permBudget = 1;
        for (std::size_t i = 0; i < k;) {
            std::size_t j = i + 1;
            while (j < k && rank[baseOrder[j]] == rank[baseOrder[i]]) ++j;
            groups.emplace_back(i, j);
            const std::size_t gSize = j - i;
            for (std::size_t f = 2; f <= gSize && permBudget <= 64; ++f) permBudget *= f;
            i = j;
        }

        std::string best;
        if (permBudget <= 64) {
            std::vector<std::size_t> cur = baseOrder;
            std::function<void(std::size_t)> enumGroups = [&](std::size_t gIdx) {
                if (gIdx == groups.size()) {
                    std::string formatted = formatOrder(cur);
                    if (best.empty() || formatted < best) best = std::move(formatted);
                    return;
                }
                const auto [gs, ge] = groups[gIdx];
                if (ge - gs <= 1) {
                    enumGroups(gIdx + 1);
                    return;
                }
                std::sort(cur.begin() + static_cast<std::ptrdiff_t>(gs),
                          cur.begin() + static_cast<std::ptrdiff_t>(ge));
                do {
                    enumGroups(gIdx + 1);
                } while (std::next_permutation(cur.begin() + static_cast<std::ptrdiff_t>(gs),
                                               cur.begin() + static_cast<std::ptrdiff_t>(ge)));
            };
            enumGroups(0);
        } else {
            // Large symmetric polymer: canonical BFS from up to 16 rank-0 roots.
            const auto [g0s, g0e] = groups.front();
            const std::size_t rootLimit = std::min<std::size_t>(g0e - g0s, 16);
            for (std::size_t ri = 0; ri < rootLimit; ++ri) {
                const std::size_t root = baseOrder[g0s + ri];
                std::vector<std::uint8_t> visited(k, 0);
                std::vector<std::size_t> order;
                order.reserve(k);
                visited[root] = 1;
                order.push_back(root);
                for (std::size_t head = 0; head < order.size(); ++head) {
                    const std::size_t u = order[head];
                    const auto p = members[u];
                    const auto& type = model.molecule_types.at(graph.type(p));
                    struct EdgeCand {
                        std::size_t nbRank;
                        std::string mySite;
                        std::string nbSite;
                        std::size_t nb;
                    };
                    std::vector<EdgeCand> cands;
                    for (std::size_t si = 0; si < type.sites.size(); ++si) {
                        const auto site = static_cast<std::uint16_t>(si);
                        if (!graph.bound(p, site)) continue;
                        const auto partner = graph.bond(p, site);
                        const auto nb = slotToLocal.at(partner.particle.index);
                        if (visited[nb]) continue;
                        const auto& nbType = model.molecule_types.at(graph.type(partner.particle));
                        cands.push_back({
                            rank[nb], type.sites[si].name,
                            partner.site < nbType.sites.size() ? nbType.sites[partner.site].name : "",
                            nb
                        });
                    }
                    std::sort(cands.begin(), cands.end(), [](const EdgeCand& a, const EdgeCand& b) {
                        return std::tie(a.nbRank, a.mySite, a.nbSite, a.nb) <
                               std::tie(b.nbRank, b.mySite, b.nbSite, b.nb);
                    });
                    for (const auto& c : cands) {
                        if (!visited[c.nb]) {
                            visited[c.nb] = 1;
                            order.push_back(c.nb);
                        }
                    }
                }
                for (const auto idx : baseOrder) {
                    if (!visited[idx]) {
                        visited[idx] = 1;
                        order.push_back(idx);
                    }
                }
                std::string formatted = formatOrder(order);
                if (best.empty() || formatted < best) best = std::move(formatted);
            }
        }
        ++speciesCounts[best];
    }

    for (const auto& [loc, count] : state.populations) {
        if (count == 0) continue;
        const auto& type = model.molecule_types.at(loc.first);
        std::string label;
        if (loc.second.has_value()) {
            const auto cname = compartmentName(*loc.second);
            if (!cname.empty()) label = "@" + cname + "::";
        }
        label += type.name + "()";
        speciesCounts[label] += count;
    }

    std::ostringstream out;
    for (const auto& [species, count] : speciesCounts) {
        out << species << ' ' << count << '\n';
    }
    return out.str();
}

} // namespace nfnext
