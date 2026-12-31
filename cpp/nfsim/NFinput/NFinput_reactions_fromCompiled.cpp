#include "NFinput_fromCompiled.hh"

#include "compile/Capabilities.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/energy/DrivenEnergy.hpp"
#include "NFcore/NFcore.hh"
#include "NFcore/compartment.hh"
#include "nfsim_pattern_lowering.hh"
#include "NFinput_energy.hh"
#include "NFfunction/NFfunction.hh"
#include "NFreactions/reactions/reaction.hh"
#include "NFreactions/transformations/moleculeCreator.hh"
#include "NFreactions/transformations/transformation.hh"
#include "NFreactions/transformations/transformationSet.hh"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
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

namespace NFinput {
namespace {

using bng::compile::BinaryOp;
using bng::compile::BondConstraintKind;
using bng::compile::CompiledFilter;
using bng::compile::CompiledModel;
using bng::compile::CompiledRule;
using bng::compile::CompiledRuleDirection;
using bng::compile::ModifierKind;
using bng::compile::MutationKind;
using bng::compile::Pattern;
using bng::compile::PatternMoleculeRef;
using bng::compile::PatternSide;
using bng::compile::PatternSiteRef;
using bng::compile::ResolvedExpression;
using bng::compile::ResolvedExpressionKind;
using bng::compile::UnaryOp;

bool hasModifier(const CompiledRule& rule, ModifierKind kind) {
    return std::any_of(rule.modifiers().begin(), rule.modifiers().end(),
                       [&](const auto& modifier) { return modifier.kind == kind; });
}

const Pattern* referencedPattern(const CompiledRuleDirection& direction,
                                 PatternSide side,
                                 std::size_t patternIndex) {
    const auto& patterns = side == PatternSide::Reactant
                               ? direction.reactantPatterns
                               : direction.productPatterns;
    return patternIndex < patterns.size() ? &patterns[patternIndex] : nullptr;
}

const bng::compile::PatternMoleculeDescriptor* referencedMolecule(
    const CompiledRuleDirection& direction, const PatternMoleculeRef& ref) {
    const auto* pattern = referencedPattern(direction, ref.side, ref.patternIndex);
    if (pattern == nullptr || ref.moleculeIndex >= pattern->molecules().size()) return nullptr;
    return &pattern->molecules()[ref.moleculeIndex];
}

const bng::compile::PatternSiteDescriptor* referencedSite(
    const CompiledRuleDirection& direction, const PatternSiteRef& ref) {
    const auto* molecule = referencedMolecule(
        direction, PatternMoleculeRef{ref.side, ref.patternIndex, ref.moleculeIndex});
    if (molecule == nullptr || ref.siteIndex >= molecule->sites.size()) return nullptr;
    return &molecule->sites[ref.siteIndex];
}

std::string runtimeComponentName(const CompiledModel& model,
                                 bng::compile::ComponentTypeId id) {
    const auto* molecule = model.moleculeType(id.moleculeType);
    const auto* component = model.component(id);
    if (molecule == nullptr || component == nullptr) return {};
    std::size_t total = 0;
    std::size_t ordinal = 0;
    for (std::size_t index = 0; index < molecule->components.size(); ++index) {
        if (molecule->components[index].name != component->name) continue;
        ++total;
        if (index <= id.index) ordinal = total;
    }
    if (total <= 1) return component->name;
    return component->name + std::to_string(ordinal);
}

bool isSymmetricComponent(const CompiledModel& model,
                          bng::compile::ComponentTypeId id) {
    const auto* molecule = model.moleculeType(id.moleculeType);
    const auto* component = model.component(id);
    if (molecule == nullptr || component == nullptr) return false;
    return std::count_if(molecule->components.begin(), molecule->components.end(),
                         [&](const auto& candidate) {
                             return candidate.name == component->name;
                         }) > 1;
}

std::vector<std::string> equivalentRuntimeNames(
    const CompiledModel& model, bng::compile::ComponentTypeId id) {
    const auto* molecule = model.moleculeType(id.moleculeType);
    const auto* component = model.component(id);
    if (molecule == nullptr || component == nullptr) return {};

    std::size_t count = 0;
    for (const auto& candidate : molecule->components) {
        if (candidate.name == component->name) ++count;
    }
    if (count <= 1) return {component->name};

    std::vector<std::string> names;
    names.reserve(count);
    for (std::size_t ordinal = 1; ordinal <= count; ++ordinal) {
        names.push_back(component->name + std::to_string(ordinal));
    }
    return names;
}

std::string compartmentName(const CompiledModel& model,
                            const Pattern& pattern,
                            const bng::compile::PatternMoleculeDescriptor& molecule) {
    if (!molecule.compartment.empty()) return molecule.compartment;
    if (molecule.compartmentId.has_value()) {
        if (const auto* declaration = model.compartment(*molecule.compartmentId))
            return declaration->name;
    }
    if (!pattern.compartment().empty()) return pattern.compartment();
    if (pattern.compartmentId().has_value()) {
        if (const auto* declaration = model.compartment(*pattern.compartmentId()))
            return declaration->name;
    }
    return {};
}

NFcore::Compartment* resolveCompartment(NFcore::System& system,
                                        const std::string& name,
                                        std::string& diagnostic) {
    if (name.empty()) return nullptr;
    auto* compartment = system.getCompartment(name);
    if (compartment == nullptr) diagnostic = "unknown compartment '" + name + "'";
    return compartment;
}
// Resolve a reactant pattern's declaration so the shared count-rate helper can
// read its dimension and volume. Prefer the typed compartment id (canonical
// for compiled patterns) and fall back to the human-readable name.
const bng::compile::CompiledCompartment* reactantCompartmentDeclaration(
    const CompiledModel& model, const Pattern& pattern) {
    for (const auto& molecule : pattern.molecules()) {
        if (molecule.compartmentId.has_value()) {
            if (const auto* declaration = model.compartment(*molecule.compartmentId))
                return declaration;
        }
    }
    if (pattern.compartmentId().has_value()) {
        if (const auto* declaration = model.compartment(*pattern.compartmentId()))
            return declaration;
    }

    const auto byName = [&](const std::string& name) -> const bng::compile::CompiledCompartment* {
        if (name.empty()) return nullptr;
        for (const auto& declaration : model.compartments()) {
            if (declaration.name == name) return &declaration;
        }
        return nullptr;
    };
    for (const auto& molecule : pattern.molecules()) {
        if (const auto* declaration =
                byName(compartmentName(model, pattern, molecule)))
            return declaration;
    }
    return byName(pattern.compartment());
}

std::optional<double> evaluateStatic(const CompiledModel& model,
                                     const ResolvedExpression& expression,
                                     std::unordered_set<std::size_t>& activeFunctions,
                                     std::string& diagnostic);

std::optional<double> evaluateBuiltin(const CompiledModel& model,
                                      const ResolvedExpression& expression,
                                      std::unordered_set<std::size_t>& activeFunctions,
                                      std::string& diagnostic) {
    using Fn = bng::compile::BuiltinFunction;
    if (!expression.builtin.has_value()) return std::nullopt;
    const auto finiteOpt = [](double v) -> std::optional<double> {
        return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
    };
    const auto isTruthy = [](double v) -> bool {
        return v != 0.0 && !std::isnan(v);
    };
    if (*expression.builtin == Fn::If) {
        if (expression.arguments.size() != 3) return std::nullopt;
        const auto cond = evaluateStatic(model, expression.arguments[0],
                                         activeFunctions, diagnostic);
        if (!cond.has_value()) return std::nullopt;
        return evaluateStatic(model, expression.arguments[isTruthy(*cond) ? 1 : 2],
                              activeFunctions, diagnostic);
    }
    std::vector<double> args;
    for (const auto& argument : expression.arguments) {
        const auto value = evaluateStatic(model, argument, activeFunctions, diagnostic);
        if (!value.has_value()) return std::nullopt;
        args.push_back(*value);
    }
    const auto unary = [&](auto fn) -> std::optional<double> {
        return args.size() == 1 ? finiteOpt(fn(args[0])) : std::nullopt;
    };
    switch (*expression.builtin) {
    case Fn::Abs: return unary([](double x) { return std::fabs(x); });
    case Fn::Acos: return unary([](double x) { return std::acos(x); });
    case Fn::Acosh: return unary([](double x) { return std::acosh(x); });
    case Fn::Asin: return unary([](double x) { return std::asin(x); });
    case Fn::Asinh: return unary([](double x) { return std::asinh(x); });
    case Fn::Atan: return unary([](double x) { return std::atan(x); });
    case Fn::Atanh: return unary([](double x) { return std::atanh(x); });
    case Fn::Ceil: return unary([](double x) { return std::ceil(x); });
    case Fn::Cos: return unary([](double x) { return std::cos(x); });
    case Fn::Cosh: return unary([](double x) { return std::cosh(x); });
    case Fn::Exp: return unary([](double x) { return std::exp(x); });
    case Fn::Factorial: return unary([](double x) { return bng::compile::evaluateFactorial(x); });
    case Fn::Floor: return unary([](double x) { return std::floor(x); });
    case Fn::MRatio:
        if (args.size() != 3) return std::nullopt;
        return finiteOpt(bng::compile::evaluateMratio(args[0], args[1], args[2]));
    case Fn::Quotient:
        if (args.size() != 2) return std::nullopt;
        return finiteOpt(bng::compile::evaluateQuotient(args[0], args[1]));
    case Fn::Rem:
        if (args.size() != 2) return std::nullopt;
        return finiteOpt(bng::compile::evaluateRemainder(args[0], args[1]));
    case Fn::Ln: return unary([](double x) { return std::log(x); });
    case Fn::Log10: return unary([](double x) { return std::log10(x); });
    case Fn::Log2: return unary([](double x) { return std::log2(x); });
    case Fn::Rint: return unary([](double x) { return bng::compile::evaluateRintHalfUp(x); });
    case Fn::Sin: return unary([](double x) { return std::sin(x); });
    case Fn::Sinh: return unary([](double x) { return std::sinh(x); });
    case Fn::Sqrt: return unary([](double x) { return std::sqrt(x); });
    case Fn::Tan: return unary([](double x) { return std::tan(x); });
    case Fn::Tanh: return unary([](double x) { return std::tanh(x); });
    case Fn::Min: {
        if (args.empty()) return std::nullopt;
        double result = args.front();
        for (double v : args) {
            if (std::isnan(result) || std::isnan(v)) return std::nullopt;
            result = std::min(result, v);
        }
        return finiteOpt(result);
    }
    case Fn::Max: {
        if (args.empty()) return std::nullopt;
        double result = args.front();
        for (double v : args) {
            if (std::isnan(result) || std::isnan(v)) return std::nullopt;
            result = std::max(result, v);
        }
        return finiteOpt(result);
    }
    case Fn::Sum: {
        double total = 0.0;
        for (const auto value : args) total += value;
        return finiteOpt(total);
    }
    case Fn::Avg: {
        if (args.empty()) return std::nullopt;
        const double invCount = 1.0 / static_cast<double>(args.size());
        double total = 0.0;
        for (const auto value : args) total += value * invCount;
        return finiteOpt(total);
    }
    case Fn::If:
        return std::nullopt;
    case Fn::E: return 2.71828182845904523536;
    case Fn::Pi: return 3.14159265358979323846;
    default:
        diagnostic = "rate expression requires runtime or specialized builtin evaluation";
        return std::nullopt;
    }
}

std::optional<double> evaluateStatic(const CompiledModel& model,
                                     const ResolvedExpression& expression,
                                     std::unordered_set<std::size_t>& activeFunctions,
                                     std::string& diagnostic) {
    const auto finiteOpt = [](double v) -> std::optional<double> {
        return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
    };
    const auto isTruthy = [](double v) -> bool {
        return v != 0.0 && !std::isnan(v);
    };
    switch (expression.kind) {
    case ResolvedExpressionKind::Number:
        return finiteOpt(expression.numberValue);
    case ResolvedExpressionKind::ParameterRef: {
        if (!expression.symbol.has_value()) return std::nullopt;
        const auto* parameter = model.parameter(
            bng::compile::ParameterId::fromDenseIndex(expression.symbol->index));
        return (parameter == nullptr || !parameter->constantValue.has_value())
                   ? std::nullopt
                   : finiteOpt(*parameter->constantValue);
    }
    case ResolvedExpressionKind::FunctionRef: {
        if (!expression.symbol.has_value() || !expression.arguments.empty()) return std::nullopt;
        const auto index = expression.symbol->index;
        if (!activeFunctions.insert(index).second) {
            diagnostic = "cyclic model function in static rate";
            return std::nullopt;
        }
        const auto* function = model.function(
            bng::compile::FunctionId::fromDenseIndex(index));
        const auto value = function == nullptr
                               ? std::optional<double>{}
                               : evaluateStatic(model, function->expression,
                                                activeFunctions, diagnostic);
        activeFunctions.erase(index);
        return value;
    }
    case ResolvedExpressionKind::Unary: {
        if (!expression.unaryOp.has_value() || expression.arguments.size() != 1)
            return std::nullopt;
        const auto value = evaluateStatic(model, expression.arguments[0],
                                          activeFunctions, diagnostic);
        if (!value.has_value()) return std::nullopt;
        switch (*expression.unaryOp) {
        case UnaryOp::Plus: return finiteOpt(*value);
        case UnaryOp::Negate: return finiteOpt(-*value);
        case UnaryOp::LogicalNot: return isTruthy(*value) ? 0.0 : 1.0;
        case UnaryOp::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case ResolvedExpressionKind::Binary: {
        if (!expression.binaryOp.has_value() || expression.arguments.size() != 2)
            return std::nullopt;
        const auto lhs = evaluateStatic(model, expression.arguments[0],
                                        activeFunctions, diagnostic);
        if (!lhs.has_value()) return std::nullopt;
        if (*expression.binaryOp == BinaryOp::LogicalAnd) {
            if (!isTruthy(*lhs)) return 0.0;
            const auto rhs = evaluateStatic(model, expression.arguments[1],
                                            activeFunctions, diagnostic);
            return rhs.has_value() ? std::optional<double>(isTruthy(*rhs) ? 1.0 : 0.0) : std::nullopt;
        }
        if (*expression.binaryOp == BinaryOp::LogicalOr) {
            if (isTruthy(*lhs)) return 1.0;
            const auto rhs = evaluateStatic(model, expression.arguments[1],
                                            activeFunctions, diagnostic);
            return rhs.has_value() ? std::optional<double>(isTruthy(*rhs) ? 1.0 : 0.0) : std::nullopt;
        }
        const auto rhs = evaluateStatic(model, expression.arguments[1],
                                        activeFunctions, diagnostic);
        if (!rhs.has_value()) return std::nullopt;
        switch (*expression.binaryOp) {
        case BinaryOp::Add: return finiteOpt(*lhs + *rhs);
        case BinaryOp::Subtract: return finiteOpt(*lhs - *rhs);
        case BinaryOp::Multiply: return finiteOpt(*lhs * *rhs);
        case BinaryOp::Divide: return *rhs == 0.0 ? std::nullopt : finiteOpt(*lhs / *rhs);
        case BinaryOp::Modulo: return *rhs == 0.0 ? std::nullopt : finiteOpt(std::fmod(*lhs, *rhs));
        case BinaryOp::Power: return finiteOpt(std::pow(*lhs, *rhs));
        case BinaryOp::Less: return *lhs < *rhs ? 1.0 : 0.0;
        case BinaryOp::LessEqual: return *lhs <= *rhs ? 1.0 : 0.0;
        case BinaryOp::Greater: return *lhs > *rhs ? 1.0 : 0.0;
        case BinaryOp::GreaterEqual: return *lhs >= *rhs ? 1.0 : 0.0;
        case BinaryOp::Equal: return *lhs == *rhs ? 1.0 : 0.0;
        case BinaryOp::NotEqual: return *lhs != *rhs ? 1.0 : 0.0;
        case BinaryOp::LogicalAnd:
        case BinaryOp::LogicalOr:
            return std::nullopt;
        case BinaryOp::LogicalXor: return (isTruthy(*lhs) != isTruthy(*rhs)) ? 1.0 : 0.0;
        case BinaryOp::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case ResolvedExpressionKind::BuiltinCall:
        return evaluateBuiltin(model, expression, activeFunctions, diagnostic);
    case ResolvedExpressionKind::ObservableRef:
    case ResolvedExpressionKind::LocalRef:
    case ResolvedExpressionKind::ReactantCountRef:
    case ResolvedExpressionKind::TimeRef:
    case ResolvedExpressionKind::TableFunction:
    case ResolvedExpressionKind::Unresolved:
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<double> evaluateStatic(const CompiledModel& model,
                                     const ResolvedExpression& expression,
                                     std::string& diagnostic) {
    std::unordered_set<std::size_t> active;
    const auto value = evaluateStatic(model, expression, active, diagnostic);
    if (value.has_value() && !std::isfinite(*value)) return std::nullopt;
    return value;
}

struct DirectProductMolecule {
    NFcore::TemplateMolecule* templateMolecule = nullptr;
    NFcore::MoleculeCreator* creator = nullptr;
    std::vector<std::string> runtimeComponentNames;
};

bool buildDirectProductMolecule(const CompiledModel& model,
                                const Pattern& pattern,
                                std::size_t moleculeIndex,
                                NFcore::System& system,
                                DirectProductMolecule& result,
                                std::string& diagnostic) {
    if (moleculeIndex >= pattern.molecules().size()) {
        diagnostic = "AddMolecule refers to an unknown product molecule";
        return false;
    }
    const auto& molecule = pattern.molecules()[moleculeIndex];
    if (!molecule.moleculeTypeId.has_value()) {
        diagnostic = "product molecule has no resolved molecule-type ID";
        return false;
    }
    const auto* declaration = model.moleculeType(*molecule.moleculeTypeId);
    if (declaration == nullptr) {
        diagnostic = "product molecule type ID is invalid";
        return false;
    }
    const std::string lowerName = [&]() {
        std::string value = declaration->name;
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }();
    if (lowerName == "null" || lowerName == "trash") return true;

    auto* moleculeType = system.getMoleculeTypeByName(declaration->name);
    if (moleculeType == nullptr) {
        diagnostic = "product molecule type cannot be materialized directly";
        return false;
    }
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    const auto compName = compartmentName(model, pattern, molecule);
    auto* compartment = resolveCompartment(system, compName, diagnostic);
    if (!compName.empty() && compartment == nullptr) {
        delete templateMolecule;
        return false;
    }
    templateMolecule->setCompartment(compartment);
    if (moleculeType->isPopulationType()) {
        if (!molecule.sites.empty()) {
            diagnostic = "population product molecule cannot specify component constraints";
            delete templateMolecule;
            return false;
        }
        int seedMatches = 0;
        for (int im = 0; im < moleculeType->getMoleculeCount(); ++im) {
            NFcore::Molecule* existing = moleculeType->getMolecule(im);
            if (existing != nullptr && existing->isAlive() &&
                templateMolecule->compare(existing)) {
                ++seedMatches;
            }
        }
        if (seedMatches == 0 && compartment != nullptr) {
            auto* popMol = moleculeType->genDefaultMolecule(compartment);
            popMol->setPopulation(0);
            seedMatches = 1;
        }
        if (seedMatches != 1) {
            diagnostic = "population product molecule requires a unique seeded population species";
            delete templateMolecule;
            return false;
        }
        result.templateMolecule = templateMolecule;
        std::vector<std::pair<int, int>> componentStates;
        result.creator = new NFcore::MoleculeCreator(
            templateMolecule, moleculeType, componentStates, compartment);
        return true;
    }
    for (int component = 0; component < moleculeType->getNumOfComponents(); ++component)
        templateMolecule->addEmptyComponent(moleculeType->getComponentName(component));

    std::vector<std::pair<int, int>> componentStates;
    result.runtimeComponentNames.reserve(molecule.sites.size());
    for (const auto& site : molecule.sites) {
        if (!site.componentType.has_value()) {
            diagnostic = "product site has no resolved component-type ID";
            delete templateMolecule;
            return false;
        }
        const auto runtimeName = runtimeComponentName(model, *site.componentType);
        if (runtimeName.empty()) {
            diagnostic = "product site cannot be mapped to an NFsim component";
            delete templateMolecule;
            return false;
        }
        result.runtimeComponentNames.push_back(runtimeName);
        if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set) {
            diagnostic = "new product molecule has a state-set constraint";
            delete templateMolecule;
            return false;
        }
        if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact) {
            if (!site.stateConstraintResolved.exact.has_value()) {
                diagnostic = "product state constraint is unresolved";
                delete templateMolecule;
                return false;
            }
            const auto* state = model.stateName(*site.stateConstraintResolved.exact);
            if (state == nullptr) {
                diagnostic = "product state ID is invalid";
                delete templateMolecule;
                return false;
            }
            try {
                const int componentIndex = moleculeType->getCompIndexFromName(runtimeName);
                const int stateValue = moleculeType->getStateValueFromName(componentIndex, *state);
                componentStates.emplace_back(componentIndex, stateValue);
                templateMolecule->addComponentConstraint(runtimeName, stateValue);
            } catch (const std::exception& error) {
                diagnostic = error.what();
                delete templateMolecule;
                return false;
            }
        }
        if (site.bondKind == BondConstraintKind::Bound ||
            site.bondKind == BondConstraintKind::Any) {
            diagnostic = "new product molecule has a non-concrete bond constraint";
            delete templateMolecule;
            return false;
        }
    }
    result.templateMolecule = templateMolecule;
    result.creator = new NFcore::MoleculeCreator(templateMolecule, moleculeType,
                                                  componentStates, compartment);
    return true;
}

struct MoleculeRefLess {
    bool operator()(const PatternMoleculeRef& a, const PatternMoleculeRef& b) const noexcept {
        if (a.side != b.side) return a.side < b.side;
        if (a.patternIndex != b.patternIndex) return a.patternIndex < b.patternIndex;
        return a.moleculeIndex < b.moleculeIndex;
    }
};
using MoleculeMap = std::map<PatternMoleculeRef, PatternMoleculeRef, MoleculeRefLess>;
using SiteMap = std::map<PatternSiteRef, PatternSiteRef>;

void directionMappings(const CompiledRule& rule, bool reverse,
                       MoleculeMap& molecules, SiteMap& sites) {
    molecules.clear();
    sites.clear();
    if (!reverse) {
        for (const auto& mapping : rule.moleculeMappings()) molecules.emplace(mapping);
        for (const auto& mapping : rule.componentMappings()) sites.emplace(mapping);
        return;
    }
    for (const auto& [product, reactant] : rule.moleculeMappings()) {
        molecules.emplace(
            PatternMoleculeRef{PatternSide::Product, reactant.patternIndex, reactant.moleculeIndex},
            PatternMoleculeRef{PatternSide::Reactant, product.patternIndex, product.moleculeIndex});
    }
    for (const auto& [product, reactant] : rule.componentMappings()) {
        sites.emplace(
            PatternSiteRef{PatternSide::Product, reactant.patternIndex,
                           reactant.moleculeIndex, reactant.siteIndex},
            PatternSiteRef{PatternSide::Reactant, product.patternIndex,
                           product.moleculeIndex, product.siteIndex});
    }
}

std::pair<bool, bool> unbindingProductRelation(
    const MoleculeMap& mappings, const PatternSiteRef& first, const PatternSiteRef& second) {
    const auto productPattern = [&mappings](const PatternSiteRef& ref) -> std::optional<std::size_t> {
        for (const auto& [product, reactant] : mappings) {
            if (reactant.patternIndex == ref.patternIndex &&
                reactant.moleculeIndex == ref.moleculeIndex)
                return product.patternIndex;
        }
        return std::nullopt;
    };
    const auto lhs = productPattern(first);
    const auto rhs = productPattern(second);
    if (!lhs || !rhs) return {};
    return {*lhs != *rhs, *lhs == *rhs};
}

bool templateForRef(const PatternMoleculeRef& ref,
                    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
                    NFcore::TemplateMolecule*& result,
                    std::string& diagnostic) {
    if (ref.side != PatternSide::Reactant || ref.patternIndex >= templates.size() ||
        ref.moleculeIndex >= templates[ref.patternIndex].size()) {
        diagnostic = "reaction mapping refers outside reactant templates";
        return false;
    }
    result = templates[ref.patternIndex][ref.moleculeIndex];
    return result != nullptr;
}

bool componentForRef(const CompiledModel& model,
                     const CompiledRuleDirection& direction,
                     const PatternSiteRef& ref,
                     const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
                     NFcore::TemplateMolecule*& molecule,
                     std::string& component,
                     std::string& diagnostic) {
    if (ref.side != PatternSide::Reactant) {
        diagnostic = "transformation endpoint is not on the reactant side";
        return false;
    }
    const auto* site = referencedSite(direction, ref);
    if (site == nullptr || !site->componentType.has_value()) {
        diagnostic = "transformation endpoint has no resolved component";
        return false;
    }
    if (isSymmetricComponent(model, *site->componentType)) {
        diagnostic = "symmetric reaction-center component requires permutation lowering";
        return false;
    }
    component = runtimeComponentName(model, *site->componentType);
    return !component.empty() && templateForRef(
        PatternMoleculeRef{PatternSide::Reactant, ref.patternIndex, ref.moleculeIndex},
        templates, molecule, diagnostic);
}

bool addFilters(const CompiledRuleDirection& direction,
                NFcore::System& system,
                NFcore::TransformationSet& transformations,
                const std::vector<NFcore::TemplateMolecule*>& roots,
                const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
                const MoleculeMap& moleculeMappings,
                const std::map<PatternMoleculeRef, std::size_t, MoleculeRefLess>& added,
                bool& hasDisjointSets,
                int& suggestedTraversalLimit,
                std::string& diagnostic) {
    std::size_t ordinal = 0;
    int clauseOrdinal = 0;
    for (const auto& filter : direction.filters) {
        const int clauseId = clauseOrdinal++;
        if (filter.products) {
            if (filter.patternIndex >= direction.productPatterns.size()) {
                diagnostic = "product filter pattern index is out of range";
                return false;
            }
            const auto& product = direction.productPatterns[filter.patternIndex];

            // Resolve a runtime anchor molecule belonging to product pattern `filter.patternIndex`.
            NFcore::TemplateMolecule* anchorTemplate = nullptr;
            int anchorAddIndex = -1;
            for (const auto& [prodRef, reactRef] : moleculeMappings) {
                if (prodRef.side != PatternSide::Product ||
                    prodRef.patternIndex != filter.patternIndex) continue;
                if (reactRef.side != PatternSide::Reactant ||
                    reactRef.patternIndex >= templates.size() ||
                    reactRef.moleculeIndex >= templates[reactRef.patternIndex].size()) continue;
                NFcore::TemplateMolecule* candidate =
                    templates[reactRef.patternIndex][reactRef.moleculeIndex];
                if (candidate == nullptr) continue;
                if (anchorTemplate == nullptr || reactRef.moleculeIndex == 0) {
                    anchorTemplate = candidate;
                    if (reactRef.moleculeIndex == 0) break;
                }
            }
            if (anchorTemplate == nullptr) {
                for (const auto& [prodRef, addIdx] : added) {
                    if (prodRef.side == PatternSide::Product &&
                        prodRef.patternIndex == filter.patternIndex) {
                        anchorAddIndex = static_cast<int>(addIdx);
                        break;
                    }
                }
            }

            // For an OR include_products clause, if any bare-molecule pattern
            // is statically guaranteed present in the RHS product pattern, the
            // entire include clause is satisfied.
            if (filter.include) {
                bool clauseStaticallySatisfied = false;
                for (const auto& wanted : filter.patterns) {
                    const bool isBareMolecule =
                        wanted.molecules().size() == 1 &&
                        wanted.molecules().front().sites.empty() &&
                        wanted.compartment().empty() &&
                        wanted.molecules().front().compartment.empty();
                    if (!isBareMolecule) continue;
                    const auto& type = wanted.molecules().front().moleculeType;
                    if (std::any_of(product.molecules().begin(), product.molecules().end(),
                                    [&](const auto& molecule) { return molecule.moleculeType == type; })) {
                        clauseStaticallySatisfied = true;
                        break;
                    }
                }
                if (clauseStaticallySatisfied) continue;
            }

            for (const auto& wanted : filter.patterns) {
                // Exact static elimination for bare-molecule exclude_products.
                const bool isBareMolecule =
                    wanted.molecules().size() == 1 &&
                    wanted.molecules().front().sites.empty() &&
                    wanted.compartment().empty() &&
                    wanted.molecules().front().compartment.empty();
                if (!filter.include && isBareMolecule) {
                    const auto& type = wanted.molecules().front().moleculeType;
                    const bool staticallyGuaranteedPresent = std::any_of(
                        product.molecules().begin(), product.molecules().end(),
                        [&](const auto& molecule) { return molecule.moleculeType == type; });
                    if (staticallyGuaranteedPresent) {
                        diagnostic = "__BNG_STATIC_PRODUCT_FILTER_REJECT__";
                        return false;
                    }
                }

                if (anchorTemplate == nullptr && anchorAddIndex < 0) {
                    diagnostic = "product filter refers to a product pattern with no runtime molecule anchor";
                    return false;
                }

                std::vector<NFcore::TemplateMolecule*> filterTemplates;
                bool disjoint = false;
                if (!NFcore2::lowerPatternToNFsim(wanted, system, filterTemplates,
                                                  disjoint, suggestedTraversalLimit,
                                                  diagnostic) || filterTemplates.empty()) {
                    return false;
                }
                if (wanted.compartmentIsPrefix() && !wanted.compartment().empty() &&
                    wanted.molecules().size() == 1 &&
                    wanted.molecules().front().compartment.empty()) {
                    if (auto* filterComp = system.getCompartment(wanted.compartment())) {
                        filterTemplates.front()->setCompartment(filterComp);
                    }
                }
                std::map<std::string, NFcore::TemplateMolecule*> named;
                for (std::size_t index = 0; index < filterTemplates.size(); ++index)
                    named.emplace("prod_filter_" + std::to_string(ordinal) + "_M" +
                                      std::to_string(index + 1), filterTemplates[index]);
                if (filter.include)
                    transformations.addIncludeProduct(
                        static_cast<int>(filter.patternIndex), filterTemplates.front(),
                        named, anchorTemplate, anchorAddIndex, clauseId);
                else
                    transformations.addExcludeProduct(
                        static_cast<int>(filter.patternIndex), filterTemplates.front(),
                        named, anchorTemplate, anchorAddIndex);
                hasDisjointSets = hasDisjointSets || disjoint;
                ++ordinal;
            }
            continue;
        }
        if (filter.patternIndex >= roots.size()) {
            diagnostic = "reactant filter pattern index is out of range";
            return false;
        }
        for (const auto& filterPattern : filter.patterns) {
            std::vector<NFcore::TemplateMolecule*> filterTemplates;
            bool disjoint = false;
            if (!NFcore2::lowerPatternToNFsim(filterPattern, system, filterTemplates,
                                              disjoint, suggestedTraversalLimit,
                                              diagnostic) || filterTemplates.empty()) {
                return false;
            }
            std::map<std::string, NFcore::TemplateMolecule*> named;
            for (std::size_t index = 0; index < filterTemplates.size(); ++index)
                named.emplace("filter_" + std::to_string(ordinal) + "_M" +
                                  std::to_string(index + 1), filterTemplates[index]);
            if (filter.include)
                transformations.addIncludeReactant(
                    static_cast<int>(filter.patternIndex), filterTemplates.front(), named, clauseId);
            else
                transformations.addExcludeReactant(
                    static_cast<int>(filter.patternIndex), filterTemplates.front(), named);
            hasDisjointSets = hasDisjointSets || disjoint;
            ++ordinal;
        }
    }
    return true;
}

struct ProductBondEndpoint {
    PatternSiteRef ref;
    const bng::compile::PatternSiteDescriptor* site = nullptr;
};

std::map<std::pair<std::size_t, std::size_t>, std::vector<ProductBondEndpoint>>
patternBondGroups(const std::vector<Pattern>& patterns,
                  PatternSide side) {
    std::map<std::pair<std::size_t, std::size_t>, std::vector<ProductBondEndpoint>> result;
    for (std::size_t patternIndex = 0; patternIndex < patterns.size(); ++patternIndex) {
        const auto& pattern = patterns[patternIndex];
        for (std::size_t moleculeIndex = 0; moleculeIndex < pattern.molecules().size(); ++moleculeIndex) {
            const auto& molecule = pattern.molecules()[moleculeIndex];
            for (std::size_t siteIndex = 0; siteIndex < molecule.sites.size(); ++siteIndex) {
                const auto& site = molecule.sites[siteIndex];
                const auto collect = [&](const bng::compile::PatternBondDescriptor& bond) {
                    if (bond.kind != BondConstraintKind::Exact || bond.group.value == 0) return;
                    result[{patternIndex, bond.group.value}].push_back(
                        ProductBondEndpoint{
                            PatternSiteRef{side, patternIndex,
                                           moleculeIndex, siteIndex}, &site});
                };
                if (site.bondConstraints.empty())
                    collect({site.bondConstraint, site.bondKind, site.bondGroup});
                else
                    for (const auto& bond : site.bondConstraints) collect(bond);
            }
        }
    }
    return result;
}

bool registerProductMolecularity(
    const CompiledRuleDirection& direction,
    const MoleculeMap& mappings,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::TransformationSet& transformations) {
    // Product molecules initially share a complex only if they came from
    // the same reactant pattern. Product bonds join the groups they connect.
    const auto productBonds = patternBondGroups(direction.productPatterns, PatternSide::Product);
    for (std::size_t p = 0; p < direction.productPatterns.size(); ++p) {
        const auto count = direction.productPatterns[p].molecules().size();
        if (count < 2) continue;
        std::vector<std::size_t> groups(count);
        for (std::size_t i = 0; i < count; ++i)
            groups[i] = direction.reactantPatterns.size() + i;
        for (const auto& [product, reactant] : mappings)
            if (product.patternIndex == p) groups.at(product.moleculeIndex) = reactant.patternIndex;
        for (const auto& [key, endpoints] : productBonds) {
            if (key.first != p || endpoints.size() != 2) continue;
            const auto lhs = groups.at(endpoints[0].ref.moleculeIndex);
            const auto rhs = groups.at(endpoints[1].ref.moleculeIndex);
            std::replace(groups.begin(), groups.end(), rhs, lhs);
        }
        if (std::any_of(groups.begin(), groups.end(),
                        [&](std::size_t group) { return group != groups.front(); })) {
            transformations.setProductsCannotForm(true);
            break;
        }
    }

    // Explicit bonds to the same deleted cluster induce product-side
    // connectivity checks between the surviving mapped neighbors.
    const auto reactantBonds = patternBondGroups(direction.reactantPatterns, PatternSide::Reactant);
    std::size_t nextCluster = 0;
    for (std::size_t p = 0; p < templates.size(); ++p) {
        std::vector<std::optional<std::size_t>> survivorProducts(templates[p].size());
        for (const auto& [product, reactant] : mappings)
            if (reactant.patternIndex == p)
                survivorProducts.at(reactant.moleculeIndex) = product.patternIndex;
        std::vector<std::size_t> deletedGroups(templates[p].size());
        for (auto& group : deletedGroups) group = nextCluster++;
        for (const auto& [key, endpoints] : reactantBonds) {
            if (key.first != p || endpoints.size() != 2) continue;
            auto lhs = endpoints[0].ref.moleculeIndex;
            auto rhs = endpoints[1].ref.moleculeIndex;
            if (!survivorProducts.at(lhs) && !survivorProducts.at(rhs)) {
                const auto source = deletedGroups.at(rhs);
                const auto target = deletedGroups.at(lhs);
                std::replace(deletedGroups.begin(), deletedGroups.end(), source, target);
            }
        }
        for (const auto& [key, endpoints] : reactantBonds) {
            if (key.first != p || endpoints.size() != 2) continue;
            auto lhs = endpoints[0].ref.moleculeIndex;
            auto rhs = endpoints[1].ref.moleculeIndex;
            if (survivorProducts.at(rhs)) std::swap(lhs, rhs);
            if (!survivorProducts.at(lhs) || survivorProducts.at(rhs)) continue;
            if (!transformations.addSurvivorOfDeletedMolecule(
                    templates[p].at(lhs), static_cast<int>(deletedGroups.at(rhs)),
                    static_cast<int>(*survivorProducts.at(lhs)))) return false;
        }
    }
    return true;
}

bool placeCompiledProductPatterns(
    const CompiledRuleDirection& direction,
    const MoleculeMap& mappings,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::TransformationSet& transformations) {
    if (direction.productPatterns.size() < 2 || mappings.empty()) return true;

    using ProdKey = std::pair<std::size_t, std::size_t>;
    std::map<ProdKey, PatternMoleculeRef> sourceOfProduct;
    for (const auto& [prodRef, reactRef] : mappings) {
        sourceOfProduct.emplace(ProdKey{prodRef.patternIndex, prodRef.moleculeIndex}, reactRef);
    }

    std::vector<ProdKey> productMolecules;
    std::map<ProdKey, ProdKey> partParent, groupParent;
    for (std::size_t p = 0; p < direction.productPatterns.size(); ++p) {
        const auto& pattern = direction.productPatterns[p];
        for (std::size_t m = 0; m < pattern.molecules().size(); ++m) {
            ProdKey key{p, m};
            productMolecules.push_back(key);
            partParent[key] = key;
            groupParent[key] = key;
        }
    }
    auto findRoot = [](std::map<ProdKey, ProdKey>& parent, ProdKey x) {
        while (parent[x] != x) x = parent[x];
        return x;
    };
    const auto productBonds = patternBondGroups(direction.productPatterns, PatternSide::Product);
    for (const auto& [key, endpoints] : productBonds) {
        (void)key;
        if (endpoints.size() != 2) continue;
        ProdKey m1{endpoints[0].ref.patternIndex, endpoints[0].ref.moleculeIndex};
        ProdKey m2{endpoints[1].ref.patternIndex, endpoints[1].ref.moleculeIndex};
        auto g1 = findRoot(groupParent, m1), g2 = findRoot(groupParent, m2);
        if (g1 != g2) groupParent[g2] = g1;
        if (sourceOfProduct.count(m1) && sourceOfProduct.count(m2)) {
            auto p1 = findRoot(partParent, m1), p2 = findRoot(partParent, m2);
            if (p1 != p2) partParent[p2] = p1;
        }
    }

    std::set<std::size_t> touched;
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind == MutationKind::DeleteBond || mutation.kind == MutationKind::AddBond) {
            touched.insert(mutation.source.patternIndex);
            touched.insert(mutation.partner.patternIndex);
        } else if (mutation.kind == MutationKind::DeleteMolecule) {
            touched.insert(mutation.molecule.patternIndex);
        }
    }

    std::map<ProdKey, int> groupNumber;
    std::set<ProdKey> partsDone;
    for (std::size_t m = 0; m < productMolecules.size(); ++m) {
        const auto& prodKey = productMolecules[m];
        if (!sourceOfProduct.count(prodKey)) continue;
        const auto part = findRoot(partParent, prodKey);
        if (!partsDone.insert(part).second) continue;

        std::vector<PatternMoleculeRef> members;
        std::set<std::size_t> memberPatterns;
        for (std::size_t k = m; k < productMolecules.size(); ++k) {
            if (!sourceOfProduct.count(productMolecules[k])) continue;
            if (findRoot(partParent, productMolecules[k]) != part) continue;
            const auto& source = sourceOfProduct.at(productMolecules[k]);
            members.push_back(source);
            memberPatterns.insert(source.patternIndex);
        }
        if (memberPatterns.size() == 1) {
            const auto r = *memberPatterns.begin();
            if (!touched.count(r) && members.size() == templates.at(r).size()) continue;
        }

        NFcore::TemplateMolecule* placedTemplate = nullptr;
        for (const auto& source : members) {
            auto* tm = templates.at(source.patternIndex).at(source.moleculeIndex);
            if (tm == nullptr || tm->getMoleculeType()->isPopulationType()) continue;
            if (tm->getN_mapGenerators() > 0) {
                placedTemplate = tm;
                break;
            }
        }
        if (placedTemplate == nullptr) continue;

        const auto group = findRoot(groupParent, prodKey);
        if (!groupNumber.count(group)) {
            const int next = static_cast<int>(groupNumber.size());
            groupNumber[group] = next;
        }
        if (!transformations.addProductPlacement(
                placedTemplate, static_cast<int>(prodKey.first), groupNumber[group])) {
            return false;
        }
    }
    return true;
}

bool renderExpression(const CompiledModel& model,
                      const ResolvedExpression& expression,
                      std::string& result,
                      std::set<std::string>& parameters,
                      std::set<std::string>& observables,
                      std::set<std::string>& functions,
                      std::set<std::string>& localNames,
                      bool& usesTime,
                      std::string& diagnostic,
                      std::map<std::string, std::string>* scopedObservableAliases = nullptr,
                      NFcore::System* system = nullptr,
                      bool* usesDelay = nullptr) {
    const auto child = [&](const ResolvedExpression& value, std::string& text) {
        return renderExpression(model, value, text, parameters, observables,
                                functions, localNames, usesTime, diagnostic,
                                scopedObservableAliases, system, usesDelay);
    };
    switch (expression.kind) {
    case ResolvedExpressionKind::Number: {
        std::ostringstream output; output.precision(17); output << expression.numberValue;
        result = output.str(); return true;
    }
    case ResolvedExpressionKind::ParameterRef: {
        if (!expression.symbol.has_value()) return false;
        const auto* parameter = model.parameter(
            bng::compile::ParameterId::fromDenseIndex(expression.symbol->index));
        if (parameter == nullptr) return false;
        parameters.insert(parameter->name); result = parameter->name; return true;
    }
    case ResolvedExpressionKind::ObservableRef: {
        if (!expression.symbol.has_value()) return false;
        const auto* observable = model.observable(
            bng::compile::ObservableId::fromDenseIndex(expression.symbol->index));
        if (observable == nullptr) return false;
        if (!expression.arguments.empty()) {
            if (scopedObservableAliases != nullptr &&
                expression.arguments.size() == 1 &&
                expression.arguments.front().kind == ResolvedExpressionKind::LocalRef) {
                const auto& argName = expression.arguments.front().localName;
                const std::string wrapperName = "__bng3_local_obs_" + observable->name;
                scopedObservableAliases->emplace(observable->name, wrapperName);
                functions.insert(wrapperName);
                localNames.insert(argName);
                result = wrapperName + "(" + argName + ")";
                return true;
            }
            return false;
        }
        observables.insert(observable->name); result = observable->name; return true;
    }
    case ResolvedExpressionKind::FunctionRef: {
        if (!expression.symbol.has_value()) return false;
        const auto* function = model.function(
            bng::compile::FunctionId::fromDenseIndex(expression.symbol->index));
        if (function == nullptr) return false;
        functions.insert(function->name);
        result = function->name;
        if (!expression.arguments.empty()) {
            result += '(';
            for (std::size_t index = 0; index < expression.arguments.size(); ++index) {
                if (index != 0) result += ',';
                std::string arg;
                if (!child(expression.arguments[index], arg)) return false;
                result += arg;
            }
            result += ')';
        } else {
            result += "()";
        }
        return true;
    }
    case ResolvedExpressionKind::LocalRef:
        localNames.insert(expression.localName); result = expression.localName; return true;
    case ResolvedExpressionKind::ReactantCountRef:
        result = "reactant_" + std::to_string(expression.reactantIndex + 1);
        functions.insert(result); return true;
    case ResolvedExpressionKind::TimeRef:
        usesTime = true; result = "time"; return true;
    case ResolvedExpressionKind::Unary: {
        if (!expression.unaryOp.has_value() || expression.arguments.size() != 1) return false;
        std::string arg; if (!child(expression.arguments[0], arg)) return false;
        const char* op = *expression.unaryOp == UnaryOp::Plus ? "+" :
                         *expression.unaryOp == UnaryOp::Negate ? "-" :
                         *expression.unaryOp == UnaryOp::LogicalNot ? "!" : nullptr;
        if (op == nullptr) return false; result = std::string(op) + arg; return true;
    }
    case ResolvedExpressionKind::Binary: {
        if (!expression.binaryOp.has_value() || expression.arguments.size() != 2) return false;
        std::string lhs, rhs; if (!child(expression.arguments[0], lhs) || !child(expression.arguments[1], rhs)) return false;
        const char* op = nullptr;
        switch (*expression.binaryOp) {
        case BinaryOp::Add: op = "+"; break; case BinaryOp::Subtract: op = "-"; break;
        case BinaryOp::Multiply: op = "*"; break; case BinaryOp::Divide: op = "/"; break;
        case BinaryOp::Power: op = "^"; break; case BinaryOp::Less: op = "<"; break;
        case BinaryOp::LessEqual: op = "<="; break; case BinaryOp::Greater: op = ">"; break;
        case BinaryOp::GreaterEqual: op = ">="; break; case BinaryOp::Equal: op = "=="; break;
        case BinaryOp::NotEqual: op = "!="; break; case BinaryOp::LogicalAnd: op = "&&"; break;
        case BinaryOp::LogicalOr: op = "||"; break;
        case BinaryOp::Modulo: op = "%"; break;
        case BinaryOp::LogicalXor: op = "^^"; break;
        case BinaryOp::Unknown: break;
        }
        if (op == nullptr) return false; result = "(" + lhs + " " + op + " " + rhs + ")"; return true;
    }
    case ResolvedExpressionKind::BuiltinCall: {
        if (!expression.builtin.has_value()) return false;
        using Fn = bng::compile::BuiltinFunction;
        if (*expression.builtin == Fn::Delay) {
            std::string slotName;
            bool isZeroLag = false;
            if (!NFinput::registerCompiledDelayCall(model, expression, system,
                                                    slotName, isZeroLag, diagnostic)) {
                return false;
            }
            if (isZeroLag) {
                std::string inner;
                if (!child(expression.arguments[0], inner)) return false;
                result = "(" + inner + ")";
                return true;
            }
            if (usesDelay != nullptr) *usesDelay = true;
            result = slotName;
            return true;
        }
        const char* name = nullptr;
        switch (*expression.builtin) {
        case Fn::Abs: name="abs"; break; case Fn::Acos: name="acos"; break;
        case Fn::Acosh: name="acosh"; break; case Fn::Asin: name="asin"; break;
        case Fn::Asinh: name="asinh"; break; case Fn::Atan: name="atan"; break;
        case Fn::Atanh: name="atanh"; break; case Fn::Ceil: name="ceil"; break;
        case Fn::Cos: name="cos"; break; case Fn::Cosh: name="cosh"; break;
        case Fn::Exp: name="exp"; break; case Fn::Floor: name="floor"; break;
        case Fn::If: name="if"; break; case Fn::Ln: name="ln"; break;
        case Fn::Log10: name="log10"; break; case Fn::Log2: name="log2"; break;
        case Fn::Max: name="max"; break; case Fn::Min: name="min"; break;
        case Fn::PiecewiseUndefined: name="piecewise_undefined"; break;
        case Fn::Quotient: name="quotient"; break;
        case Fn::Rem: name="rem"; break;
        case Fn::Rint: name="rint"; break; case Fn::Sin: name="sin"; break;
        case Fn::Sinh: name="sinh"; break; case Fn::Sqrt: name="sqrt"; break;
        case Fn::Sum: name="sum"; break; case Fn::Tan: name="tan"; break;
        case Fn::Tanh: name="tanh"; break;
        case Fn::Time:
            // The legacy NFsim parser accepts time() at the source boundary,
            // but the live runtime binding is a variable named time.
            usesTime = true;
            result = "time";
            return true;
        default: diagnostic = "specialized rate builtin cannot be rendered as a generic function"; return false;
        }
        result = std::string(name) + '(';
        for (std::size_t index = 0; index < expression.arguments.size(); ++index) {
            if (index != 0) result += ',';
            std::string arg; if (!child(expression.arguments[index], arg)) return false; result += arg;
        }
        result += ')'; return true;
    }
    case ResolvedExpressionKind::TableFunction:
        result = "__TFUN_VAL__";
        return true;
    case ResolvedExpressionKind::Unresolved:
        diagnostic = "unresolved expression requires the compatibility backend";
        return false;
    }
    return false;
}

void collectTableFunctions(
    const ResolvedExpression& expression,
    std::vector<const ResolvedExpression*>& tables) {
    if (expression.kind == ResolvedExpressionKind::TableFunction)
        tables.push_back(&expression);
    for (const auto& argument : expression.arguments)
        collectTableFunctions(argument, tables);
}

bool tableCounterUsesTime(const ResolvedExpression& table) {
    return table.kind == ResolvedExpressionKind::TableFunction &&
           table.arguments.size() == 1 &&
           table.arguments.front().kind == ResolvedExpressionKind::TimeRef;
}

std::string replaceNamedReferences(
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
        const auto replacement = replacements.find(token);
        if (replacement == replacements.end()) {
            result.append(expression, start, index - start);
            continue;
        }

        std::size_t lookahead = index;
        while (lookahead < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[lookahead]))) {
            ++lookahead;
        }
        if (lookahead < expression.size() && expression[lookahead] == '(') {
            std::size_t close = lookahead + 1;
            while (close < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[close]))) {
                ++close;
            }
            if (close < expression.size() && expression[close] == ')') {
                result += replacement->second;
                result += "()";
                index = close + 1;
                continue;
            }
        }
        result += replacement->second;
    }
    return result;
}

struct LocalRateOperand {
    const bng::compile::CompiledFunction* function = nullptr;
    std::string argument;
    const bng::compile::CompiledLocalScope* scope = nullptr;
};

bool resolveLocalScopeTemplate(
    const bng::compile::CompiledLocalScope& scope,
    const std::vector<NFcore::TemplateMolecule*>& roots,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::TemplateMolecule*& result,
    std::string& diagnostic) {
    result = nullptr;
    if (scope.patternIndex >= roots.size() || scope.patternIndex >= templates.size()) {
        diagnostic = "local-function scope is outside the reactant list";
        return false;
    }

    auto* root = roots[scope.patternIndex];
    if (root == nullptr || root->getMoleculeType()->isPopulationType()) {
        diagnostic = "local functions cannot scope population reactants";
        return false;
    }

    switch (scope.kind) {
    case bng::compile::LocalScopeKind::Species:
        result = roots[scope.patternIndex];
        break;
    case bng::compile::LocalScopeKind::Molecule:
        if (!scope.moleculeOccurrence.has_value() ||
            *scope.moleculeOccurrence >= templates[scope.patternIndex].size()) {
            diagnostic = "molecule-scoped local-function occurrence is outside the reactant pattern";
            return false;
        }
        result = templates[scope.patternIndex][*scope.moleculeOccurrence];
        break;
    default:
        diagnostic = "unsupported local-function scope kind";
        return false;
    }

    if (result == nullptr || result->getMoleculeType()->isPopulationType()) {
        diagnostic = "local functions cannot scope population reactants";
        return false;
    }
    return true;
}

bool localRateOperand(const CompiledModel& model,
                      const CompiledRuleDirection& direction,
                      const ResolvedExpression& expression,
                      LocalRateOperand& operand) {
    if (expression.kind != ResolvedExpressionKind::FunctionRef ||
        !expression.symbol.has_value() || expression.arguments.size() != 1 ||
        expression.arguments.front().kind != ResolvedExpressionKind::LocalRef) {
        return false;
    }
    const auto* function = model.function(
        bng::compile::FunctionId::fromDenseIndex(expression.symbol->index));
    if (function == nullptr || function->arguments.size() != 1) return false;
    const auto& argument = expression.arguments.front().localName;
    const auto* scope = direction.findLocalScope(argument);
    if (scope == nullptr) return false;
    operand = LocalRateOperand{function, argument, scope};
    return true;
}

struct MultiArgLocalRateCall {
    const bng::compile::CompiledFunction* function = nullptr;
    std::vector<std::string> arguments;
    std::vector<const bng::compile::CompiledLocalScope*> scopes;
};

bool localRateCall(const CompiledModel& model,
                   const CompiledRuleDirection& direction,
                   const ResolvedExpression& expression,
                   MultiArgLocalRateCall& call) {
    if (expression.kind != ResolvedExpressionKind::FunctionRef ||
        !expression.symbol.has_value() || expression.arguments.empty()) {
        return false;
    }
    const auto* function = model.function(
        bng::compile::FunctionId::fromDenseIndex(expression.symbol->index));
    if (function == nullptr ||
        function->arguments.size() != expression.arguments.size()) {
        return false;
    }
    call.function = function;
    call.arguments.clear();
    call.scopes.clear();
    for (const auto& arg : expression.arguments) {
        if (arg.kind != ResolvedExpressionKind::LocalRef) return false;
        const auto* scope = direction.findLocalScope(arg.localName);
        if (scope == nullptr) return false;
        call.arguments.push_back(arg.localName);
        call.scopes.push_back(scope);
    }
    return true;
}

bool addLocalRateReference(const LocalRateOperand& operand,
                           const std::vector<NFcore::TemplateMolecule*>& roots,
                           const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
                           NFcore::TransformationSet& transformations,
                           std::string& diagnostic) {
    if (operand.scope == nullptr) {
        diagnostic = "local-function scope is outside the reactant list";
        return false;
    }
    if (operand.scope->side != PatternSide::Reactant) {
        diagnostic = "product-side local-function scopes are unsupported by direct NFsim";
        return false;
    }
    NFcore::TemplateMolecule* target = nullptr;
    if (!resolveLocalScopeTemplate(*operand.scope, roots, templates,
                                   target, diagnostic)) return false;
    const int scope = operand.scope->kind == bng::compile::LocalScopeKind::Species
                          ? NFcore::LocalFunction::SPECIES
                          : NFcore::LocalFunction::MOLECULE;
    if (!transformations.addLocalFunctionReference(target, operand.argument, scope)) {
        diagnostic = "could not add local-function scope reference";
        return false;
    }
    return true;
}

bool addLocalScopeReferences(
    const CompiledRuleDirection& direction,
    const std::set<std::string>& localNames,
    const std::vector<NFcore::TemplateMolecule*>& roots,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::TransformationSet& transformations,
    std::vector<std::string>& argumentNames,
    std::string& diagnostic) {
    argumentNames.clear();
    std::optional<std::size_t> commonPattern;
    for (const auto& name : localNames) {
        const auto* scope = direction.findLocalScope(name);
        if (scope == nullptr || scope->side != PatternSide::Reactant ||
            scope->patternIndex >= roots.size()) {
            if (scope != nullptr && scope->side == PatternSide::Product) {
                diagnostic = "product-side local-function scopes are unsupported by direct NFsim";
                return false;
            }
            diagnostic = "local-function scope identifier '" + name +
                         "' has no matching compiled reactant";
            return false;
        }
        if (commonPattern.has_value() && *commonPattern != scope->patternIndex) {
            diagnostic = "local-function scope identifiers must refer to one reactant";
            return false;
        }
        commonPattern = scope->patternIndex;
        NFcore::TemplateMolecule* target = nullptr;
        if (!resolveLocalScopeTemplate(*scope, roots, templates,
                                       target, diagnostic)) return false;
        const int nfScope = scope->kind == bng::compile::LocalScopeKind::Species
                                ? NFcore::LocalFunction::SPECIES
                                : NFcore::LocalFunction::MOLECULE;
        if (!transformations.addLocalFunctionReference(target, name, nfScope)) {
            diagnostic = "could not add local-function scope reference '" + name + "'";
            return false;
        }
        argumentNames.push_back(name);
    }
    return true;
}

bool isReactantCountFunctionName(const std::string& name) {
    return name.size() == 10 && name.compare(0, 9, "reactant_") == 0 &&
           name.back() >= '1' && name.back() <= '9';
}

bool addDynamicCompiledRateFunction(
    const CompiledModel& model,
    const CompiledRuleDirection& direction,
    const ResolvedExpression& expression,
    NFcore::System& system,
    const std::filesystem::path& sourcePath,
    std::size_t ordinal,
    NFcore::TransformationSet& transformations,
    const std::vector<NFcore::TemplateMolecule*>& roots,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::GlobalFunction*& global,
    NFcore::CompositeFunction*& composite,
    std::vector<std::string>& localArguments,
    std::string& diagnostic) {
    global = nullptr;
    composite = nullptr;
    localArguments.clear();

    std::string text;
    std::set<std::string> parameters, observables, functions, localNames;
    std::map<std::string, std::string> scopedObservableAliases;
    bool usesTime = false;
    bool usesDelay = false;
    if (!renderExpression(model, expression, text, parameters, observables,
                          functions, localNames, usesTime, diagnostic,
                          &scopedObservableAliases, &system, &usesDelay)) {
        return false;
    }

    std::vector<const ResolvedExpression*> tables;
    collectTableFunctions(expression, tables);
    if (tables.size() > 1) {
        diagnostic = "dynamic reaction rates support at most one TFUN expression";
        return false;
    }
    if (usesTime && !tables.empty() && !tableCounterUsesTime(*tables.front())) {
        diagnostic = "dynamic reaction rates cannot combine a non-time TFUN counter "
                     "with a time-dependent expression";
        return false;
    }
    if (!usesTime && !usesDelay && observables.empty() && functions.empty() && localNames.empty() &&
        tables.empty()) {
        diagnostic = "rate expression is not a supported dynamic function";
        return false;
    }

    // Keep the generated names identical to the direct AST adapter's public
    // NFsim contract.  Callers and the XML bridge both use these names when
    // inspecting or wrapping reaction-owned rate functions.
    std::string name = "__bng3_reaction_rate_" + std::to_string(ordinal + 1);
    std::size_t suffix = 1;
    while (system.getGlobalFunctionByName(name) != nullptr ||
           system.getCompositeFunctionByName(name) != nullptr ||
           system.getLocalFunctionByName(name) != nullptr) {
        name = "__bng3_reaction_rate_" + std::to_string(ordinal + 1) +
               "_" + std::to_string(suffix++);
    }

    std::vector<std::string> parameterNames(parameters.begin(), parameters.end());
    const bool needsComposite = !functions.empty() || !localNames.empty();
    if (!needsComposite) {
        std::vector<std::string> refs(observables.begin(), observables.end());
        std::vector<std::string> refTypes(refs.size(), "Observable");
        auto candidate = std::make_unique<NFcore::GlobalFunction>(
            name, text, refs, refTypes, parameterNames, &system);
        if (!tables.empty() &&
            !NFinput::configureTableFunctionFromCompiled(
                model, *tables.front(), sourcePath, &system,
                candidate.get(), nullptr, nullptr, diagnostic)) {
            return false;
        }
        if (!system.addGlobalFunction(candidate.get())) {
            diagnostic = "failed to register generated compiled reaction-rate global";
            return false;
        }
        global = candidate.release();
        if (usesDelay) {
            global->setUsesExpressionDelay(true);
        }
        if (usesTime && tables.empty()) {
            global->setCounterFromTime(&system);
            system.setHasTimeDependentFunctions(true);
        }
        return true;
    }

    for (const auto& [obsName, wrapperName] : scopedObservableAliases) {
        if (system.getLocalFunctionByName(wrapperName) != nullptr) continue;
        std::vector<std::pair<std::string, std::string>> refs{
            {obsName, "Observable"},
            {"__arg", "Local"},
        };
        std::stable_sort(refs.begin(), refs.end(),
                         [](const auto& lhs, const auto& rhs) {
                             return lhs.first.size() > rhs.first.size();
                         });
        std::vector<std::string> argNames{"__arg"};
        std::vector<std::string> refNames, refTypes;
        for (const auto& [rName, rType] : refs) {
            refNames.push_back(rName);
            refTypes.push_back(rType);
        }
        std::map<std::string, double> emptyParams;
        std::map<std::string, int> emptyStates;
        if (!::createLocalFunction(wrapperName, obsName + "(__arg)", argNames,
                                   refNames, refTypes, &system, emptyParams,
                                   nullptr, emptyStates, false) ||
            system.getLocalFunctionByName(wrapperName) == nullptr) {
            diagnostic = "failed to register scoped observable wrapper '" + wrapperName + "'";
            return false;
        }
    }

    for (const auto& dependency : functions) {
        if (isReactantCountFunctionName(dependency)) continue;
        if (system.getGlobalFunctionByName(dependency) == nullptr &&
            system.getLocalFunctionByName(dependency) == nullptr &&
            system.getCompositeFunctionByName(dependency) == nullptr) {
            diagnostic = "dynamic reaction rate refers to an unavailable function '" +
                         dependency + "'";
            return false;
        }
    }
    if (!addLocalScopeReferences(direction, localNames, roots, templates, transformations,
                                 localArguments, diagnostic)) {
        return false;
    }

    // CompositeFunction cannot bind observables directly.  Mirror the native
    // NFsim adapter by generating zero-argument GlobalFunction aliases, then
    // rewrite the semantic expression to call those aliases instead.
    std::map<std::string, std::string> observableAliases;
    std::size_t aliasIndex = 1;
    for (const auto& observableName : observables) {
        std::string aliasName = "__bng3_reaction_observable_" +
                                std::to_string(ordinal + 1) + "_" +
                                std::to_string(aliasIndex++);
        std::size_t aliasSuffix = 1;
        while (system.getGlobalFunctionByName(aliasName) != nullptr ||
               system.getCompositeFunctionByName(aliasName) != nullptr ||
               system.getLocalFunctionByName(aliasName) != nullptr) {
            aliasName = "__bng3_reaction_observable_" +
                        std::to_string(ordinal + 1) + "_" +
                        std::to_string(aliasIndex - 1) + "_" +
                        std::to_string(aliasSuffix++);
        }
        std::vector<std::string> refs{observableName};
        std::vector<std::string> refTypes{"Observable"};
        std::vector<std::string> noParameters;
        auto* alias = new NFcore::GlobalFunction(
            aliasName, observableName, refs, refTypes, noParameters, &system);
        if (!system.addGlobalFunction(alias)) {
            delete alias;
            diagnostic = "failed to register generated compiled observable alias '" +
                         aliasName + "'";
            return false;
        }
        observableAliases.emplace(observableName, std::move(aliasName));
    }

    std::vector<std::string> functionsCalled(functions.begin(), functions.end());
    for (const auto& [observableName, aliasName] : observableAliases) {
        (void)observableName;
        functionsCalled.push_back(aliasName);
    }
    const auto compositeExpression = replaceNamedReferences(text, observableAliases);
    auto candidate = std::make_unique<NFcore::CompositeFunction>(
        &system, name, compositeExpression, functionsCalled,
        localArguments, parameterNames);
    if (!tables.empty() &&
        !NFinput::configureTableFunctionFromCompiled(
            model, *tables.front(), sourcePath, &system,
            nullptr, candidate.get(), nullptr, diagnostic)) {
        return false;
    }
    if (!system.addCompositeFunction(candidate.get())) {
        diagnostic = "failed to register generated compiled reaction-rate composite";
        return false;
    }
    for (const auto& callee : functionsCalled) {
        system.addFunctionReference(name, callee);
    }
    composite = candidate.release();
    composite->finalizeInitialization(&system);
    if (usesDelay) {
        composite->setUsesExpressionDelay(true);
    }
    if (usesTime && tables.empty()) {
        composite->setCounterFromTime(&system);
        system.setHasTimeDependentFunctions(true);
    }
    return true;
}

struct ScopedCompositeRate {
    std::string expression;
    std::vector<std::string> functionNames;
    std::vector<std::string> argumentNames;
    std::vector<std::string> parameterNames;
    std::vector<LocalRateOperand> localOperands;
    bool usesTime = false;
};

bool collectScopedRateOperands(
    const CompiledModel& model,
    const CompiledRuleDirection& direction,
    const ResolvedExpression& expression,
    std::map<std::string, LocalRateOperand>& locals,
    std::set<std::string>& globals,
    std::set<std::string>& scopedFunctions,
    std::string& diagnostic) {
    if (expression.kind == ResolvedExpressionKind::FunctionRef) {
        if (!expression.symbol.has_value()) {
            diagnostic = "function rate reference has no resolved symbol";
            return false;
        }
        const auto* function = model.function(
            bng::compile::FunctionId::fromDenseIndex(expression.symbol->index));
        if (function == nullptr) {
            diagnostic = "function rate reference does not resolve to a compiled function";
            return false;
        }
        if (function->arguments.empty()) {
            if (!expression.arguments.empty()) {
                diagnostic = "zero-argument model function was called with arguments";
                return false;
            }
            globals.insert(function->name);
            return true;
        }
        MultiArgLocalRateCall call;
        if (!localRateCall(model, direction, expression, call)) {
            diagnostic = "mapping-local rate functions must pass declared local scopes as arguments";
            return false;
        }
        scopedFunctions.insert(call.function->name);
        for (std::size_t i = 0; i < call.arguments.size(); ++i) {
            LocalRateOperand operand{call.function, call.arguments[i], call.scopes[i]};
            const auto found = locals.find(operand.argument);
            if (found != locals.end() &&
                found->second.scope->patternIndex != operand.scope->patternIndex) {
                diagnostic = "local pointer name resolves to more than one reactant";
                return false;
            }
            locals.emplace(operand.argument, operand);
        }
        return true;
    }
    if (expression.kind == ResolvedExpressionKind::LocalRef) {
        diagnostic = "bare local-scope names are not valid rate values";
        return false;
    }
    if (expression.kind == ResolvedExpressionKind::TableFunction ||
        expression.kind == ResolvedExpressionKind::Unresolved) {
        diagnostic = "table/unresolved rate expression requires compatibility lowering";
        return false;
    }
    for (const auto& child : expression.arguments) {
        if (!collectScopedRateOperands(model, direction, child, locals, globals, scopedFunctions, diagnostic))
            return false;
    }
    return true;
}

bool prepareScopedCompositeRate(const CompiledModel& model,
                                const CompiledRuleDirection& direction,
                                const ResolvedExpression& expression,
                                NFcore::System& system,
                                ScopedCompositeRate& rate,
                                std::string& diagnostic) {
    std::set<std::string> parameters, observables, functions, localNames;
    bool usesTime = false;
    if (!renderExpression(model, expression, rate.expression, parameters, observables,
                          functions, localNames, usesTime, diagnostic)) {
        return false;
    }
    if (!observables.empty()) {
        diagnostic = "rates mixing mapping-local functions with direct observable references require compatibility lowering";
        return false;
    }

    std::map<std::string, LocalRateOperand> locals;
    std::set<std::string> globals;
    std::set<std::string> scopedFunctions;
    if (!collectScopedRateOperands(model, direction, expression, locals, globals, scopedFunctions, diagnostic))
        return false;
    if (locals.empty()) return false;

    std::optional<std::size_t> dorReactant;
    for (const auto& [argument, operand] : locals) {
        (void)argument;
        if (operand.scope == nullptr) return false;
        if (!dorReactant.has_value()) dorReactant = operand.scope->patternIndex;
        else if (*dorReactant != operand.scope->patternIndex) {
            diagnostic = "NFsim generic DOR rates can reference local functions on only one reactant";
            return false;
        }
        rate.localOperands.push_back(operand);
        rate.argumentNames.push_back(operand.argument);
    }
    for (const auto& fnName : scopedFunctions) {
        if (system.getLocalFunctionByName(fnName) == nullptr &&
            system.getCompositeFunctionByName(fnName) == nullptr) {
            diagnostic = "compiled scoped rate refers to an unregistered local function '" +
                         fnName + "'";
            return false;
        }
        rate.functionNames.push_back(fnName);
    }
    for (const auto& name : globals) {
        if (system.getGlobalFunctionByName(name) == nullptr) {
            diagnostic = "compiled scoped rate refers to a non-global zero-argument function '" + name + "'";
            return false;
        }
        rate.functionNames.push_back(name);
    }
    std::sort(rate.functionNames.begin(), rate.functionNames.end());
    rate.functionNames.erase(std::unique(rate.functionNames.begin(), rate.functionNames.end()),
                             rate.functionNames.end());
    rate.parameterNames.assign(parameters.begin(), parameters.end());
    rate.usesTime = usesTime;
    return true;
}

bool expressionHasLocalRef(const ResolvedExpression& expression) {
    if (expression.kind == ResolvedExpressionKind::LocalRef) return true;
    return std::any_of(expression.arguments.begin(), expression.arguments.end(),
                       expressionHasLocalRef);
}

bool expressionHasBareLocalRef(const ResolvedExpression& expression,
                               bool allowDirectLocalRef = false) {
    if (expression.kind == ResolvedExpressionKind::LocalRef) {
        return !allowDirectLocalRef;
    }
    const bool directArgAllowed =
        expression.kind == ResolvedExpressionKind::FunctionRef ||
        expression.kind == ResolvedExpressionKind::ObservableRef;
    for (const auto& child : expression.arguments) {
        if (expressionHasBareLocalRef(child, directArgAllowed)) return true;
    }
    return false;
}

bool collectOperandReactantPatterns(const CompiledRuleDirection& direction,
                                    const ResolvedExpression& expression,
                                    std::set<std::size_t>& reactantPatterns,
                                    bool& hasNonReactantScope) {
    if (expression.kind == ResolvedExpressionKind::LocalRef) {
        const auto* scope = direction.findLocalScope(expression.localName);
        if (scope == nullptr || scope->side != PatternSide::Reactant) {
            hasNonReactantScope = true;
            return false;
        }
        reactantPatterns.insert(scope->patternIndex);
        return true;
    }
    bool ok = true;
    for (const auto& child : expression.arguments) {
        if (!collectOperandReactantPatterns(direction, child, reactantPatterns,
                                            hasNonReactantScope)) {
            ok = false;
        }
    }
    return ok;
}

struct FunctionProductFactor {
    NFcore::CompositeFunction* composite = nullptr;
    std::vector<std::string> arguments;
    std::size_t patternIndex = 0;
};

bool prepareFunctionProductFactor(
    const CompiledModel& model,
    const CompiledRuleDirection& direction,
    const ResolvedExpression& operandExpr,
    const std::vector<NFcore::TemplateMolecule*>& roots,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::TransformationSet& transformations,
    NFcore::System& system,
    const std::filesystem::path& sourcePath,
    std::size_t ordinal,
    FunctionProductFactor& factorOut,
    std::string& diagnostic) {
    factorOut = FunctionProductFactor{};
    if (expressionHasBareLocalRef(operandExpr)) {
        diagnostic = "bare local-scope names are not valid rate values";
        return false;
    }

    LocalRateOperand simpleOperand;
    if (localRateOperand(model, direction, operandExpr, simpleOperand)) {
        auto* composite = system.getCompositeFunctionByName(simpleOperand.function->name);
        if (composite == nullptr) {
            diagnostic = "FunctionProduct refers to an unregistered compiled local function";
            return false;
        }
        if (!addLocalRateReference(simpleOperand, roots, templates, transformations, diagnostic)) {
            return false;
        }
        factorOut.composite = composite;
        factorOut.arguments = {simpleOperand.argument};
        factorOut.patternIndex = simpleOperand.scope->patternIndex;
        return true;
    }

    NFcore::GlobalFunction* dynamicGlobal = nullptr;
    NFcore::CompositeFunction* dynamicComposite = nullptr;
    std::vector<std::string> dynamicLocalArguments;
    if (!addDynamicCompiledRateFunction(
            model, direction, operandExpr, system, sourcePath, ordinal,
            transformations, roots, templates, dynamicGlobal, dynamicComposite,
            dynamicLocalArguments, diagnostic)) {
        return false;
    }
    if (dynamicComposite == nullptr || dynamicLocalArguments.empty()) {
        diagnostic = "FunctionProduct operand must depend on a scoped reactant";
        return false;
    }
    const auto* scope = direction.findLocalScope(dynamicLocalArguments.front());
    if (scope == nullptr || scope->side != PatternSide::Reactant) {
        diagnostic = "FunctionProduct operand scope is outside the reactant list";
        return false;
    }
    factorOut.composite = dynamicComposite;
    factorOut.arguments = std::move(dynamicLocalArguments);
    factorOut.patternIndex = scope->patternIndex;
    return true;
}

bool functionProductOperands(const CompiledModel& model,
                             const CompiledRuleDirection& direction,
                             const ResolvedExpression& expression,
                             LocalRateOperand& first,
                             LocalRateOperand& second) {
    const bool explicitProduct =
        expression.kind == ResolvedExpressionKind::BuiltinCall &&
        expression.builtin.has_value() &&
        *expression.builtin == bng::compile::BuiltinFunction::FunctionProduct;
    const bool rawProduct =
        expression.kind == ResolvedExpressionKind::Binary &&
        expression.binaryOp.has_value() && *expression.binaryOp == BinaryOp::Multiply;
    if ((!explicitProduct && !rawProduct) || expression.arguments.size() != 2) return false;
    return localRateOperand(model, direction, expression.arguments[0], first) &&
           localRateOperand(model, direction, expression.arguments[1], second);
}

bool rejectIncompatibleTotalRate(const CompiledRule& rule,
                                 const char* rateDescription,
                                 std::string& diagnostic,
                                 bool& semanticRejection) {
    if (!hasModifier(rule, ModifierKind::TotalRate)) return false;
    diagnostic = std::string("TotalRate keyword is not compatible with ") +
                 rateDescription + " for ReactionRule " + rule.name() + ".";
    semanticRejection = true;
    return true;
}

bool patternCanAnchorToAdjacentSurface(const CompiledModel& model,
                                       const Pattern& pattern,
                                       NFcore::System& system) {
    // A species-level @VOL: prefix excludes membrane-anchored complexes (whose
    // species compartment is 2D). Only a molecule-level 3D pattern without any
    // 2D molecule in the pattern can match a surface-anchored runtime complex.
    if (pattern.compartmentIsPrefix()) return false;
    const auto* decl = reactantCompartmentDeclaration(model, pattern);
    if (decl == nullptr || decl->dimension != 3) return false;
    auto* volComp = system.getCompartment(decl->name);
    if (volComp == nullptr || volComp->getSpatialDimensions() != 3) return false;
    for (const auto& entry : system.getCompartments()) {
        NFcore::Compartment* cand = entry.second;
        if (cand != nullptr && cand->getSpatialDimensions() == 2 &&
            cand->adjacent(volComp)) {
            return true;
        }
    }
    return false;
}

bool directionNeedsDynamicCompartmentVolume(const CompiledModel& model,
                                            const CompiledRuleDirection& direction,
                                            NFcore::System& system) {
    if (direction.reactantPatterns.size() <= 1 || model.compartments().empty()) {
        return false;
    }
    for (const auto& pattern : direction.reactantPatterns) {
        if (patternCanAnchorToAdjacentSurface(model, pattern, system)) {
            return true;
        }
    }
    return false;
}

bool shouldSkipPrefixBindingMove(const CompiledModel& model,
                                 const CompiledRuleDirection& direction,
                                 const MoleculeMap& moleculeMappings,
                                 const PatternMoleculeRef& productRef,
                                 const Pattern& productPattern,
                                 const bng::compile::PatternMoleculeDescriptor& productMolecule,
                                 NFcore::Compartment* sourceComp,
                                 NFcore::Compartment* destComp) {
    // In cBNGL (e.g. @EC:L(r) + @PM:R(l) -> @PM:L(r!1).R(l!1)), a 3D ligand
    // binding a 2D receptor does NOT teleport into the 2D membrane: the product
    // species prefix @PM: denotes the complex's species compartment, while L
    // remains in its adjacent 3D volume @EC.
    if (!productMolecule.compartment.empty()) return false;
    if (!productPattern.compartmentIsPrefix()) return false;
    if (sourceComp == nullptr || destComp == nullptr) return false;
    if (destComp->getSpatialDimensions() != 2 || sourceComp->getSpatialDimensions() != 3) return false;
    if (!sourceComp->adjacent(destComp)) return false;

    for (const auto& [otherProdRef, otherReactRef] : moleculeMappings) {
        if (otherProdRef.side != PatternSide::Product ||
            otherProdRef.patternIndex != productRef.patternIndex ||
            otherProdRef.moleculeIndex == productRef.moleculeIndex) {
            continue;
        }
        const auto* otherReactMol = referencedMolecule(direction, otherReactRef);
        const auto* otherReactPat =
            referencedPattern(direction, PatternSide::Reactant, otherReactRef.patternIndex);
        if (otherReactMol == nullptr || otherReactPat == nullptr) continue;
        const auto otherSrcName = compartmentName(model, *otherReactPat, *otherReactMol);
        if (otherSrcName == destComp->getId()) {
            return true;
        }
    }
    return false;
}

bool resolveReactantVolumeCompartments(
    const CompiledModel& model,
    const CompiledRuleDirection& direction,
    NFcore::System& system,
    std::vector<NFcore::Compartment*>& converted,
    std::string& diagnostic) {
    converted.clear();
    if (direction.reactantPatterns.size() <= 1 || model.compartments().empty()) {
        return true;
    }
    std::vector<NFcore::Compartment*> runtimeCompartments;
    bool hasWildcardCompartment = false;
    for (const auto& pattern : direction.reactantPatterns) {
        const auto* declaration = reactantCompartmentDeclaration(model, pattern);
        if (declaration == nullptr) {
            hasWildcardCompartment = true;
            continue;
        }
        auto* runtimeCompartment = system.getCompartment(declaration->name);
        if (runtimeCompartment == nullptr) {
            diagnostic = "reactant compartment '" + declaration->name + "' is unavailable in NFsim";
            return false;
        }
        runtimeCompartments.push_back(runtimeCompartment);
    }
    if (hasWildcardCompartment) {
        double uniformSize = 0.0;
        int uniformDimension = 0;
        if (!system.hasPlacementIndependentCompartmentSizes(uniformSize, uniformDimension)) {
            diagnostic = "bare multi-reactant rule has a wildcard reactant compartment; "
                         "NFsim requires a single compartment or one shared static size to "
                         "preserve its rate conversion";
            return false;
        }
        NFcore::Compartment* representative = system.getCompartments().begin()->second;
        converted.assign(direction.reactantPatterns.size() - 1, representative);
    } else if (!runtimeCompartments.empty()) {
        std::vector<NFcore::Compartment*> surfaces, volumes, others;
        for (auto* compartment : runtimeCompartments) {
            if (compartment->getSpatialDimensions() == 2) surfaces.push_back(compartment);
            else if (compartment->getSpatialDimensions() == 3) volumes.push_back(compartment);
            else others.push_back(compartment);
        }
        if (!surfaces.empty()) {
            converted.insert(converted.end(), surfaces.begin() + 1, surfaces.end());
            converted.insert(converted.end(), volumes.begin(), volumes.end());
            converted.insert(converted.end(), others.begin(), others.end());
        } else if (!volumes.empty()) {
            converted.insert(converted.end(), volumes.begin() + 1, volumes.end());
            converted.insert(converted.end(), others.begin(), others.end());
        } else {
            converted.insert(converted.end(), others.begin() + 1, others.end());
        }
    }
    for (auto* compartment : converted) {
        double size = compartment->getSize();
        if (system.getNumberPerQuantityUnit() > 0.0)
            size *= system.getNumberPerQuantityUnit();
        if (!std::isfinite(size) || size <= 0.0) {
            diagnostic = "reactant compartment '" + compartment->getId() +
                         "' has a non-positive or non-finite volume";
            return false;
        }
    }
    return true;
}

bool collectArrheniusMoleculeContext(
    const CompiledModel& model,
    const Pattern& pattern,
    const bng::compile::PatternMoleculeDescriptor& molecule,
    std::size_t centerSiteIndex,
    int reactantIdx,
    NFcore::System& system,
    ArrheniusRuleContext& ruleContext,
    std::string& diagnostic,
    bool allowCenterBondConstraints = false,
    std::size_t centerMolIndex = 0,
    std::set<std::size_t>* visitedMols = nullptr) {
    if (visitedMols != nullptr) visitedMols->insert(centerMolIndex);
    const auto compNameStr = compartmentName(model, pattern, molecule);
    if (!compNameStr.empty()) {
        auto* comp = system.getCompartment(compNameStr);
        if (comp == nullptr) {
            diagnostic = "Arrhenius rule compartment '" + compNameStr + "' is unavailable in NFsim";
            return false;
        }
        ruleContext.reactantCompartments[reactantIdx] = comp;
    }
    for (std::size_t siteIdx = 0; siteIdx < molecule.sites.size(); ++siteIdx) {
        const bool isCenter = (siteIdx == centerSiteIndex);
        if (isCenter && !allowCenterBondConstraints) continue;
        const auto& site = molecule.sites[siteIdx];
        if (!site.componentType.has_value()) {
            diagnostic = "Arrhenius rule context site is unresolved";
            return false;
        }
        if (!isCenter && isSymmetricComponent(model, *site.componentType)) {
            diagnostic = "Arrhenius rule context on symmetric component is unsupported";
            return false;
        }
        ArrheniusRuleSiteConstraint sc;
        sc.reactantIdx = reactantIdx;
        sc.compName = runtimeComponentName(model, *site.componentType);
        if (!isCenter) {
            if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact) {
                if (!site.stateConstraintResolved.exact.has_value()) return false;
                const auto* stName = model.stateName(*site.stateConstraintResolved.exact);
                if (stName == nullptr) return false;
                sc.stateName = *stName;
            } else if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set) {
                diagnostic = "Arrhenius rule state-set context is unsupported";
                return false;
            }
        }

        const auto handleBond = [&](const bng::compile::PatternBondDescriptor& bond) -> bool {
            if (bond.kind == BondConstraintKind::Unbound) {
                sc.requireEmpty = true;
            } else if (bond.kind == BondConstraintKind::Bound) {
                sc.requireBound = true;
            } else if (bond.kind == BondConstraintKind::Exact && bond.group.value != 0) {
                if (isCenter) {
                    diagnostic = "Arrhenius rule explicit center bond context is unsupported";
                    return false;
                }
                if (!sc.partnerType.empty()) {
                    diagnostic = "Arrhenius rule site has multiple explicit spectator bonds";
                    return false;
                }
                // Resolve a 1-hop leaf spectator molecule bonded to this non-center site.
                const auto& patMols = pattern.molecules();
                std::size_t partnerMolIdx = patMols.size();
                std::size_t partnerSiteIdx = 0;
                for (std::size_t pm = 0; pm < patMols.size(); ++pm) {
                    if (pm == centerMolIndex) continue;
                    const auto& cand = patMols[pm];
                    for (std::size_t ps = 0; ps < cand.sites.size(); ++ps) {
                        const auto& pSite = cand.sites[ps];
                        bool matched = false;
                        if (pSite.bondConstraints.empty()) {
                            matched = (pSite.bondKind == BondConstraintKind::Exact &&
                                       pSite.bondGroup.value == bond.group.value);
                        } else {
                            for (const auto& pb : pSite.bondConstraints) {
                                if (pb.kind == BondConstraintKind::Exact &&
                                    pb.group.value == bond.group.value) {
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        if (matched) {
                            if (partnerMolIdx != patMols.size()) {
                                diagnostic = "Arrhenius rule spectator bond has multiple partners";
                                return false;
                            }
                            partnerMolIdx = pm;
                            partnerSiteIdx = ps;
                        }
                    }
                }
                if (partnerMolIdx == patMols.size()) {
                    diagnostic = "Arrhenius rule explicit non-center bond partner not found";
                    return false;
                }
                const auto& pMol = patMols[partnerMolIdx];
                if (!pMol.moleculeTypeId.has_value()) return false;
                const auto* pDecl = model.moleculeType(*pMol.moleculeTypeId);
                const auto& pBondSite = pMol.sites[partnerSiteIdx];
                if (pDecl == nullptr || !pBondSite.componentType.has_value()) return false;
                const auto* pBondCompDecl = model.component(*pBondSite.componentType);
                if (pBondCompDecl == nullptr) return false;
                sc.partnerType = pDecl->name;
                sc.partnerComp = pBondCompDecl->name;
                sc.partnerCompartment = compartmentName(model, pattern, pMol);
                for (std::size_t ps = 0; ps < pMol.sites.size(); ++ps) {
                    const auto& sInfo = pMol.sites[ps];
                    if (!sInfo.componentType.has_value()) return false;
                    // Reject multi-hop chains or extra bond constraints on the spectator.
                    const auto checkSpectatorBond = [&](const bng::compile::PatternBondDescriptor& pb) -> bool {
                        if (ps == partnerSiteIdx && pb.kind == BondConstraintKind::Exact &&
                            pb.group.value == bond.group.value) {
                            return true;
                        }
                        return pb.kind == BondConstraintKind::Any;
                    };
                    if (sInfo.bondConstraints.empty()) {
                        if (!checkSpectatorBond({sInfo.bondConstraint, sInfo.bondKind, sInfo.bondGroup})) {
                            diagnostic = "Arrhenius rule spectator molecule has unsupported extra bond context";
                            return false;
                        }
                    } else {
                        for (const auto& pb : sInfo.bondConstraints) {
                            if (!checkSpectatorBond(pb)) {
                                diagnostic = "Arrhenius rule spectator molecule has unsupported extra bond context";
                                return false;
                            }
                        }
                    }
                    if (sInfo.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact) {
                        if (!sInfo.stateConstraintResolved.exact.has_value()) return false;
                        const auto* stName = model.stateName(*sInfo.stateConstraintResolved.exact);
                        if (stName == nullptr) return false;
                        sc.partnerStates.emplace_back(runtimeComponentName(model, *sInfo.componentType), *stName);
                    } else if (sInfo.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set) {
                        diagnostic = "Arrhenius rule spectator state-set context is unsupported";
                        return false;
                    }
                }
                if (visitedMols != nullptr) visitedMols->insert(partnerMolIdx);
            }
            return true;
        };
        if (site.bondConstraints.empty()) {
            if (!handleBond({site.bondConstraint, site.bondKind, site.bondGroup})) return false;
        } else {
            for (const auto& bond : site.bondConstraints) {
                if (!handleBond(bond)) return false;
            }
        }
        if (sc.requireEmpty && (sc.requireBound || !sc.partnerType.empty())) {
            diagnostic = "Arrhenius rule site constraint cannot require both empty and bound";
            return false;
        }
        if (!sc.stateName.empty() || sc.requireEmpty || sc.requireBound || !sc.partnerType.empty()) {
            ruleContext.siteConstraints.push_back(std::move(sc));
        }
    }
    return true;
}

bool addCompiledArrheniusDirection(const CompiledModel& model,
                                   const CompiledRule& rule,
                                   const CompiledRuleDirection& direction,
                                   NFcore::System& system,
                                   bool blockSameComplexBinding,
                                   bool verbose,
                                   int& suggestedTraversalLimit,
                                   std::string& diagnostic,
                                   bool& semanticRejection) {
    if (!direction.rateLaw.has_value() ||
        direction.rateLaw->kind != bng::compile::RateLawKind::ArrheniusEnergy) {
        return false;
    }
    if (rejectIncompatibleTotalRate(rule, "Arrhenius type RateLaw", diagnostic, semanticRejection)) {
        return false;
    }
    if (!direction.filters.empty()) {
        diagnostic = "Arrhenius rules with include/exclude filters require compatibility lowering";
        return false;
    }
    for (const auto& modifier : rule.modifiers()) {
        if (modifier.kind != ModifierKind::TotalRate &&
            modifier.kind != ModifierKind::MatchOnce) {
            diagnostic = "Arrhenius rule uses a modifier unsupported by structural energy lowering";
            return false;
        }
    }
    const auto& expression = direction.rateLaw->resolvedExpression();
    if (expression.arguments.size() != 2) {
        diagnostic = "Arrhenius requires phi and activation-energy arguments";
        return false;
    }
    const auto phi = evaluateStatic(model, expression.arguments[0], diagnostic);
    const auto activationEnergy = evaluateStatic(model, expression.arguments[1], diagnostic);
    if (!phi.has_value() || !activationEnergy.has_value()) {
        if (diagnostic.empty()) diagnostic = "Arrhenius arguments are not statically resolvable";
        return false;
    }
    if (system.getEnergyFunction() == nullptr) {
        // Arrhenius rate laws without energy patterns have dG = 0 and k = exp(-Ea0)
        // (matching BioNetGen ODE / RuleWorld/nfsim#202).
        system.setEnergyFunction(new NFcore::EnergyFunction(0.5, 1.0));
    }
    if (direction.mutations.size() != 1) {
        diagnostic = "compiled Arrhenius lowering supports one reaction-center edit";
        return false;
    }
    // The caller skips lowering the reverse half because the expansion below
    // generates both traversal directions from this forward center (with the
    // reverse gated on rule.isBidirectional()). That skip is only valid when
    // the reverse half is the genuine mirror of this forward edit: a
    // bidirectional AddBond/ChangeState pair, or no reverse half at all for a
    // one-way rule. Anything else (e.g. a one-way DeleteBond unbind, or a
    // mismatched reverse program) fails closed here rather than silently
    // dropping or duplicating a direction.
    if (rule.isBidirectional() != rule.reverse().has_value()) {
        diagnostic = "Arrhenius rule directionality is inconsistent";
        return false;
    }
    if (rule.isBidirectional()) {
        const auto& reverseMutations = rule.reverse()->mutations;
        const auto forwardKind = direction.mutations.front().kind;
        const bool mirrored =
            reverseMutations.size() == 1 &&
            ((forwardKind == MutationKind::AddBond &&
              reverseMutations.front().kind == MutationKind::DeleteBond) ||
             (forwardKind == MutationKind::ChangeState &&
              reverseMutations.front().kind == MutationKind::ChangeState));
        if (!mirrored) {
            diagnostic = "Arrhenius reverse half is not the mirror of its forward center";
            return false;
        }
    }

    // Reservoir work is signed per traversal direction: the direction being
    // built here is always the rule's forward direction (the reverse is
    // generated inside createExpanded*Reactions from the same forward dG and
    // W, using phi - 1 instead of phi), so no sign flip belongs here.
    double drivingWork = 0.0;
    if (rule.hasDrivingWork()) {
        if (!bng::compile::energy::generalEnergyEnabled()) {
            diagnostic = std::string("driven_by() requires ") +
                         bng::compile::energy::generalEnergyGateName() + " to be set";
            return false;
        }
        if (!rule.drivingWorkValue().has_value()) {
            diagnostic = "driven_by() work expression '" + rule.drivingWorkExpression() +
                         "' is not statically resolvable";
            return false;
        }
        drivingWork = *rule.drivingWorkValue();
        if (!std::isfinite(drivingWork)) {
            diagnostic = "driven_by() work expression is not finite";
            return false;
        }
    }

    double arrheniusDelayVal = 0.0;
    std::unordered_map<std::string, bng::compile::ResolvedExpression> arrheniusDelayHelperFuncs;
    bool arrheniusHasDelay = false;
    if (rule.resolvedDelayExpression().has_value()) {
        if (!NFinput::evaluateConstantNonNegativeDelay(
                model, *rule.resolvedDelayExpression(), arrheniusDelayVal,
                diagnostic, &arrheniusDelayHelperFuncs)) {
            semanticRejection = true;
            return false;
        }
        if (arrheniusDelayVal > 0.0) {
            auto hasPopulation = [&](const std::vector<bng::compile::Pattern>& patterns) {
                for (const auto& pat : patterns) {
                    for (const auto& mol : pat.molecules()) {
                        if (mol.moleculeTypeId.has_value()) {
                            const auto* mt = model.moleculeType(*mol.moleculeTypeId);
                            if (mt != nullptr && mt->population) return true;
                        }
                    }
                }
                return false;
            };
            if (hasPopulation(direction.reactantPatterns) ||
                hasPopulation(direction.productPatterns)) {
                diagnostic = "NFsim does not support delayed reactions (delay=tau) involving population species";
                semanticRejection = true;
                return false;
            }
            if (rule.isNonConsuming()) {
                diagnostic = "NFsim does not support NonConsuming delayed rules that mutate or delete reactants";
                semanticRejection = true;
                return false;
            }
            arrheniusHasDelay = true;
        }
    }

    const std::size_t firstReaction = system.getAllReactions().size();
    int reactionCount = 0;
    bool ok = false;
    ArrheniusRuleContext ruleContext;
    ruleContext.phiExpr = makeLiveCompiledSystemEvaluator(model, expression.arguments[0], &system);
    ruleContext.ea0Expr = makeLiveCompiledSystemEvaluator(model, expression.arguments[1], &system);
    if (rule.hasDrivingWork() && !rule.drivingWorkExpression().empty()) {
        const std::string workExprStr = rule.drivingWorkExpression();
        ruleContext.drivingWorkExpr = [&system, workExprStr]() -> double {
            std::map<std::string, double> params = system.getParameterMap();
            return NFinput::evaluateEnergyExpression(workExprStr, params);
        };
    }

    const auto& mutation = direction.mutations.front();
    if (mutation.kind == MutationKind::AddBond) {
        if (direction.reactantPatterns.size() != 2 ||
            direction.reactantPatterns[0].molecules().size() != 1 ||
            direction.reactantPatterns[1].molecules().size() != 1 ||
            mutation.source.side != PatternSide::Reactant ||
            mutation.partner.side != PatternSide::Reactant) {
            diagnostic = "Arrhenius binding requires two one-molecule reactants";
            return false;
        }
        const auto* lhsMol = referencedMolecule(
            direction, PatternMoleculeRef{PatternSide::Reactant,
                                          mutation.source.patternIndex,
                                          mutation.source.moleculeIndex});
        const auto* rhsMol = referencedMolecule(
            direction, PatternMoleculeRef{PatternSide::Reactant,
                                          mutation.partner.patternIndex,
                                          mutation.partner.moleculeIndex});
        const auto* lhsSite = referencedSite(direction, mutation.source);
        const auto* rhsSite = referencedSite(direction, mutation.partner);
        if (lhsMol == nullptr || rhsMol == nullptr || lhsSite == nullptr || rhsSite == nullptr ||
            !lhsMol->moleculeTypeId.has_value() || !rhsMol->moleculeTypeId.has_value() ||
            !lhsSite->componentType.has_value() || !rhsSite->componentType.has_value()) {
            diagnostic = "Arrhenius binding has unresolved typed reaction-center references";
            return false;
        }
        const auto* lhsDecl = model.moleculeType(*lhsMol->moleculeTypeId);
        const auto* rhsDecl = model.moleculeType(*rhsMol->moleculeTypeId);
        if (lhsDecl == nullptr || rhsDecl == nullptr) return false;
        NFcore::MoleculeType* lhsType = nullptr;
        NFcore::MoleculeType* rhsType = nullptr;
        try {
            lhsType = system.getMoleculeTypeByName(lhsDecl->name);
            rhsType = system.getMoleculeTypeByName(rhsDecl->name);
        } catch (const std::exception& error) {
            diagnostic = error.what();
            return false;
        }
        if (!collectArrheniusMoleculeContext(
                model, direction.reactantPatterns[mutation.source.patternIndex],
                *lhsMol, mutation.source.siteIndex, 0, system, ruleContext, diagnostic) ||
            !collectArrheniusMoleculeContext(
                model, direction.reactantPatterns[mutation.partner.patternIndex],
                *rhsMol, mutation.partner.siteIndex, 1, system, ruleContext, diagnostic)) {
            return false;
        }
        if (!resolveReactantVolumeCompartments(
                model, direction, system, ruleContext.volumeCompartments, diagnostic)) {
            return false;
        }
        std::map<std::string, double> parameters;
        std::map<std::string, int> states;
        const auto lhsSiteName = runtimeComponentName(model, *lhsSite->componentType);
        const auto rhsSiteName = runtimeComponentName(model, *rhsSite->componentType);
        const auto lhsEquivalentNames = equivalentRuntimeNames(
            model, *lhsSite->componentType);
        const auto rhsEquivalentNames = equivalentRuntimeNames(
            model, *rhsSite->componentType);
        if (lhsSiteName.empty() || rhsSiteName.empty() ||
            lhsEquivalentNames.empty() || rhsEquivalentNames.empty()) {
            diagnostic = "Arrhenius binding has invalid reaction-center component names";
            return false;
        }
        for (const auto& lhsName : lhsEquivalentNames) {
            for (const auto& rhsName : rhsEquivalentNames) {
                try {
                    ok = NFinput::createExpandedBindingReactions(
                        rule.name(), *phi, *activationEnergy, lhsType, lhsName,
                        rhsType, rhsName, &system, parameters, states,
                        blockSameComplexBinding, verbose, reactionCount,
                        rule.isBidirectional(), lhsName, rhsName, drivingWork,
                        true, ruleContext);
                } catch (const std::exception& error) {
                    diagnostic = error.what();
                    semanticRejection = true;
                    return false;
                }
                if (!ok) return false;
            }
        }
        suggestedTraversalLimit = std::max(suggestedTraversalLimit, 2);
    } else if (mutation.kind == MutationKind::DeleteBond && !rule.isBidirectional()) {
        if (direction.reactantPatterns.size() != 1 ||
            direction.reactantPatterns[0].molecules().size() != 2 ||
            mutation.source.side != PatternSide::Reactant ||
            mutation.partner.side != PatternSide::Reactant) {
            diagnostic = "one-way Arrhenius unbinding requires one two-molecule reactant";
            return false;
        }
        const auto* lhsMol = referencedMolecule(
            direction, PatternMoleculeRef{PatternSide::Reactant,
                                          mutation.source.patternIndex,
                                          mutation.source.moleculeIndex});
        const auto* rhsMol = referencedMolecule(
            direction, PatternMoleculeRef{PatternSide::Reactant,
                                          mutation.partner.patternIndex,
                                          mutation.partner.moleculeIndex});
        const auto* lhsSite = referencedSite(direction, mutation.source);
        const auto* rhsSite = referencedSite(direction, mutation.partner);
        if (lhsMol == nullptr || rhsMol == nullptr || lhsSite == nullptr || rhsSite == nullptr ||
            !lhsMol->moleculeTypeId.has_value() || !rhsMol->moleculeTypeId.has_value() ||
            !lhsSite->componentType.has_value() || !rhsSite->componentType.has_value()) {
            diagnostic = "Arrhenius unbinding has unresolved typed reaction-center references";
            return false;
        }
        const auto* lhsDecl = model.moleculeType(*lhsMol->moleculeTypeId);
        const auto* rhsDecl = model.moleculeType(*rhsMol->moleculeTypeId);
        if (lhsDecl == nullptr || rhsDecl == nullptr) return false;
        NFcore::MoleculeType* lhsType = nullptr;
        NFcore::MoleculeType* rhsType = nullptr;
        try {
            lhsType = system.getMoleculeTypeByName(lhsDecl->name);
            rhsType = system.getMoleculeTypeByName(rhsDecl->name);
        } catch (const std::exception& error) {
            diagnostic = error.what();
            return false;
        }
        if (!collectArrheniusMoleculeContext(
                model, direction.reactantPatterns[0], *lhsMol,
                mutation.source.siteIndex, 0, system, ruleContext, diagnostic) ||
            !collectArrheniusMoleculeContext(
                model, direction.reactantPatterns[0], *rhsMol,
                mutation.partner.siteIndex, 1, system, ruleContext, diagnostic)) {
            return false;
        }
        const double unbindPhi = 1.0 - *phi;
        if (ruleContext.phiExpr) {
            auto origPhi = ruleContext.phiExpr;
            ruleContext.phiExpr = [origPhi]() -> double { return 1.0 - origPhi(); };
        }
        const double unbindWork = -drivingWork;
        if (ruleContext.drivingWorkExpr) {
            auto origWork = ruleContext.drivingWorkExpr;
            ruleContext.drivingWorkExpr = [origWork]() -> double { return -origWork(); };
        }
        std::map<std::string, double> parameters;
        std::map<std::string, int> states;
        const auto lhsSiteName = runtimeComponentName(model, *lhsSite->componentType);
        const auto rhsSiteName = runtimeComponentName(model, *rhsSite->componentType);
        const auto lhsEquivalentNames = equivalentRuntimeNames(
            model, *lhsSite->componentType);
        const auto rhsEquivalentNames = equivalentRuntimeNames(
            model, *rhsSite->componentType);
        if (lhsSiteName.empty() || rhsSiteName.empty() ||
            lhsEquivalentNames.empty() || rhsEquivalentNames.empty()) {
            diagnostic = "Arrhenius unbinding has invalid reaction-center component names";
            return false;
        }
        for (const auto& lhsName : lhsEquivalentNames) {
            for (const auto& rhsName : rhsEquivalentNames) {
                try {
                    ok = NFinput::createExpandedBindingReactions(
                        rule.name(), unbindPhi, *activationEnergy, lhsType, lhsName,
                        rhsType, rhsName, &system, parameters, states,
                        blockSameComplexBinding, verbose, reactionCount,
                        true, lhsName, rhsName, unbindWork,
                        false, ruleContext);
                } catch (const std::exception& error) {
                    diagnostic = error.what();
                    semanticRejection = true;
                    return false;
                }
                if (!ok) return false;
            }
        }
        suggestedTraversalLimit = std::max(suggestedTraversalLimit, 2);
    } else if (mutation.kind == MutationKind::ChangeState) {
        if (direction.reactantPatterns.size() != 1 ||
            direction.reactantPatterns.front().molecules().empty() ||
            mutation.source.side != PatternSide::Reactant ||
            mutation.newState == "PLUS" || mutation.newState == "MINUS") {
            diagnostic = "Arrhenius state change requires one reactant pattern and an exact target state";
            return false;
        }
        const auto* molecule = referencedMolecule(
            direction, PatternMoleculeRef{PatternSide::Reactant,
                                          mutation.source.patternIndex,
                                          mutation.source.moleculeIndex});
        const auto* site = referencedSite(direction, mutation.source);
        if (molecule == nullptr || site == nullptr ||
            !molecule->moleculeTypeId.has_value() || !site->componentType.has_value() ||
            site->stateConstraintResolved.kind != bng::compile::StateConstraintKind::Exact ||
            !site->stateConstraintResolved.exact.has_value()) {
            diagnostic = "Arrhenius state change requires an exact typed source state";
            return false;
        }
        const auto* sourceState = model.stateName(*site->stateConstraintResolved.exact);
        const auto* moleculeDecl = model.moleculeType(*molecule->moleculeTypeId);
        if (sourceState == nullptr || moleculeDecl == nullptr) return false;
        NFcore::MoleculeType* moleculeType = nullptr;
        try {
            moleculeType = system.getMoleculeTypeByName(moleculeDecl->name);
        } catch (const std::exception& error) {
            diagnostic = error.what();
            return false;
        }
        std::set<std::size_t> visitedMols;
        if (!collectArrheniusMoleculeContext(
                model, direction.reactantPatterns.front(), *molecule,
                mutation.source.siteIndex, 0, system, ruleContext, diagnostic, true,
                mutation.source.moleculeIndex, &visitedMols)) {
            return false;
        }
        if (visitedMols.size() != direction.reactantPatterns.front().molecules().size()) {
            diagnostic = "Arrhenius state change has non-adjacent or disconnected spectator molecules";
            return false;
        }
        const auto componentName = runtimeComponentName(model, *site->componentType);
        const auto equivalentNames = equivalentRuntimeNames(
            model, *site->componentType);
        if (componentName.empty() || equivalentNames.empty()) {
            diagnostic = "Arrhenius state change has an invalid reaction-center component name";
            return false;
        }
        for (const auto& concreteName : equivalentNames) {
            try {
                ok = NFinput::createExpandedStateChangeReactions(
                    rule.name(), *phi, *activationEnergy, moleculeType,
                    concreteName, *sourceState, mutation.newState, &system,
                    blockSameComplexBinding, verbose, reactionCount,
                    rule.isBidirectional(), concreteName, drivingWork, ruleContext);
            } catch (const std::exception& error) {
                diagnostic = error.what();
                semanticRejection = true;
                return false;
            }
            if (!ok) return false;
        }
        suggestedTraversalLimit = std::max(suggestedTraversalLimit, 2);
    } else {
        diagnostic = "Arrhenius structural lowering supports binding or state-change centers";
        return false;
    }
    if (!ok) return false;

    const auto reactions = system.getAllReactions();
    for (std::size_t index = firstReaction; index < reactions.size(); ++index) {
        auto* reaction = reactions[index];
        reaction->setTotalRateFlag(hasModifier(rule, ModifierKind::TotalRate));
        const bool isRev = reaction->getName().find("_rev") != std::string::npos;
        const auto& matchDir =
            (isRev && rule.reverse().has_value()) ? *rule.reverse() : direction;
        const bool ruleMatchOnce = hasModifier(rule, ModifierKind::MatchOnce);
        for (int reactant = 0; reactant < reaction->getNumOfReactants(); ++reactant) {
            if (matchDir.isReactantMatchOnce(static_cast<std::size_t>(reactant), ruleMatchOnce)) {
                reaction->setMatchOnce(static_cast<unsigned int>(reactant), true);
            }
        }
        if (arrheniusHasDelay) {
            reaction->setDelay(
                arrheniusDelayVal,
                NFcore::System::DelayedRxnKind::ConsumingTransform,
                *rule.resolvedDelayExpression(),
                arrheniusDelayHelperFuncs);
        }
    }
    if (arrheniusHasDelay && reactions.size() > firstReaction) {
        system.setUsingComplex(true);
        system.setHasDelayedRules(true);
    }
    return true;
}

std::string compiledParameterName(const CompiledModel& model,
                                    const ResolvedExpression& expression) {
    if (expression.kind == ResolvedExpressionKind::ParameterRef &&
        expression.symbol.has_value()) {
        if (const auto* parameter = model.parameter(
                bng::compile::ParameterId::fromDenseIndex(expression.symbol->index)))
            return parameter->name;
    }
    return {};
}

bool patternInvolvesPopulationMolecule(const CompiledModel& model,
                                       const bng::compile::Pattern& pattern) {
    for (const auto& mol : pattern.molecules()) {
        if (!mol.moleculeTypeId.has_value()) continue;
        const auto* mt = model.moleculeType(*mol.moleculeTypeId);
        if (mt != nullptr && mt->population) return true;
    }
    return false;
}

bool directionInvolvesPopulationMolecule(const CompiledModel& model,
                                         const CompiledRuleDirection& direction) {
    for (const auto& pat : direction.reactantPatterns) {
        if (patternInvolvesPopulationMolecule(model, pat)) return true;
    }
    for (const auto& pat : direction.productPatterns) {
        if (patternInvolvesPopulationMolecule(model, pat)) return true;
    }
    return false;
}

bool ruleInvolvesPopulationMolecule(const CompiledModel& model,
                                    const CompiledRule& rule) {
    if (directionInvolvesPopulationMolecule(model, rule.forward())) return true;
    if (rule.reverse().has_value() &&
        directionInvolvesPopulationMolecule(model, *rule.reverse())) {
        return true;
    }
    return false;
}

struct ExpandedEnergyPatSite {
    std::string componentName;
    std::optional<std::string> exactState;
    bool stateWildcard = false;
    bool bondAmbiguous = false;
    bool isUnbound = false;
    bool isWildcardBound = false;
    std::size_t bondGroup = 0;
};

struct ExpandedEnergyPatMol {
    bng::compile::MoleculeTypeId moleculeTypeId;
    std::string compartment;
    bool completeSpecies = false;
    std::vector<ExpandedEnergyPatSite> sites;
};

bool buildExpandedEnergyPattern(
    const CompiledModel& model,
    const bng::compile::Pattern& pattern,
    const std::unordered_map<std::string, const bng::compile::CompiledPopulationMap*>& popMapByName,
    const std::unordered_set<std::string>& directEnergyPopTypes,
    std::vector<ExpandedEnergyPatMol>& outMols,
    std::string& diagnostic) {
    outMols.clear();
    std::size_t nextBondGroup = 1;
    auto appendMol = [&](const bng::compile::PatternMoleculeDescriptor& mol,
                         const std::string& patComp,
                         bool isCompleteSpecies,
                         std::unordered_map<std::size_t, std::size_t>& groupRemap) -> bool {
        if (!mol.moleculeTypeId.has_value()) {
            diagnostic = "population-mapped Arrhenius pattern molecule has unresolved type";
            return false;
        }
        ExpandedEnergyPatMol out;
        out.moleculeTypeId = *mol.moleculeTypeId;
        out.compartment = !mol.compartment.empty() ? mol.compartment : patComp;
        out.completeSpecies = isCompleteSpecies;
        for (const auto& site : mol.sites) {
            ExpandedEnergyPatSite os;
            os.componentName = site.componentName;
            if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact &&
                site.stateConstraintResolved.exact.has_value()) {
                const auto* st = model.stateName(*site.stateConstraintResolved.exact);
                if (st != nullptr) os.exactState = *st;
                else os.stateWildcard = true;
            } else if (site.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set) {
                os.stateWildcard = true;
                out.completeSpecies = false;
            } else {
                const auto* mt = model.moleculeType(*mol.moleculeTypeId);
                if (site.componentType.has_value()) {
                    const auto* ct = model.component(*site.componentType);
                    if (ct != nullptr && !ct->stateNames.empty()) {
                        os.stateWildcard = true;
                        if (isCompleteSpecies) out.completeSpecies = false;
                    }
                } else if (mt != nullptr) {
                    for (const auto& comp : mt->components) {
                        if (comp.name == site.componentName && !comp.stateNames.empty()) {
                            os.stateWildcard = true;
                            if (isCompleteSpecies) out.completeSpecies = false;
                            break;
                        }
                    }
                }
            }
            const auto applyBond = [&](const bng::compile::PatternBondDescriptor& bond) {
                if (bond.kind == BondConstraintKind::Unbound ||
                    bond.kind == BondConstraintKind::Unspecified) {
                    os.isUnbound = true;
                } else if (bond.kind == BondConstraintKind::Bound) {
                    os.isWildcardBound = true;
                    os.bondAmbiguous = true;
                    out.completeSpecies = false;
                } else if (bond.kind == BondConstraintKind::Any) {
                    os.bondAmbiguous = true;
                    out.completeSpecies = false;
                } else if (bond.kind == BondConstraintKind::Exact && bond.group.value != 0) {
                    auto it = groupRemap.find(bond.group.value);
                    if (it == groupRemap.end()) {
                        it = groupRemap.emplace(bond.group.value, nextBondGroup++).first;
                    }
                    os.bondGroup = it->second;
                }
            };
            if (site.bondConstraints.empty()) {
                applyBond({site.bondConstraint, site.bondKind, site.bondGroup});
            } else if (site.bondConstraints.size() > 1) {
                os.bondAmbiguous = true;
                out.completeSpecies = false;
            } else {
                applyBond(site.bondConstraints.front());
            }
            out.sites.push_back(std::move(os));
        }
        outMols.push_back(std::move(out));
        return true;
    };

    std::unordered_map<std::size_t, std::size_t> ruleGroupRemap;
    for (const auto& mol : pattern.molecules()) {
        if (!mol.moleculeTypeId.has_value()) {
            diagnostic = "population-mapped Arrhenius pattern molecule has unresolved type";
            return false;
        }
        const auto* mt = model.moleculeType(*mol.moleculeTypeId);
        auto popIt = (mt != nullptr && mt->population && directEnergyPopTypes.count(mt->name) == 0)
            ? popMapByName.find(mt->name)
            : popMapByName.end();
        if (popIt != popMapByName.end() && popIt->second != nullptr) {
            std::unordered_map<std::size_t, std::size_t> popGroupRemap;
            for (const auto& popMol : popIt->second->pattern.molecules()) {
                if (!appendMol(popMol, popIt->second->pattern.compartment(), true, popGroupRemap)) {
                    return false;
                }
            }
        } else {
            if (!appendMol(mol, pattern.compartment(), mt != nullptr && mt->population, ruleGroupRemap)) {
                return false;
            }
        }
    }
    return true;
}

std::optional<int> countEnergyFactorMatchesOnExpanded(
    const CompiledModel& model,
    const bng::compile::CompiledEnergyFactor& factor,
    const bng::compile::Pattern& rulePattern,
    const std::vector<ExpandedEnergyPatMol>& targetMols,
    std::string& diagnostic) {
    const auto& epPat = factor.pattern;
    if (!epPat.compartment().empty()) {
        if (!rulePattern.compartment().empty() &&
            rulePattern.compartment() != epPat.compartment()) {
            return 0;
        }
        bool anyMatchedComp = false;
        bool anyAmbiguousComp = false;
        for (const auto& tm : targetMols) {
            if (tm.compartment.empty()) anyAmbiguousComp = true;
            else if (tm.compartment == epPat.compartment()) anyMatchedComp = true;
        }
        if (anyAmbiguousComp) {
            diagnostic = "population-mapped Arrhenius rule has compartment-dependent energy pattern";
            return std::nullopt;
        }
        if (!anyMatchedComp && rulePattern.compartment().empty()) {
            return 0;
        }
    }

    const std::size_t nU = epPat.molecules().size();
    const std::size_t nV = targetMols.size();
    if (nU > nV) return 0;

    std::vector<int> molMap(nU, -1);
    std::vector<bool> molUsed(nV, false);
    std::vector<std::vector<int>> siteMap(nU);
    std::vector<std::vector<bool>> siteUsed(nV);
    for (std::size_t u = 0; u < nU; ++u) siteMap[u].assign(epPat.molecules()[u].sites.size(), -1);
    for (std::size_t v = 0; v < nV; ++v) siteUsed[v].assign(targetMols[v].sites.size(), false);

    // Precompute bond partner lookup on factor pattern: (mol, siteIdx) -> (partnerMol, partnerSiteIdx)
    struct EpEndpoint { std::size_t mol; std::size_t site; };
    std::unordered_map<std::size_t, std::vector<EpEndpoint>> epBondGroups;
    std::vector<std::vector<std::vector<EpEndpoint>>> epAdj(nU);
    for (std::size_t u = 0; u < nU; ++u) {
        const auto& uSites = epPat.molecules()[u].sites;
        epAdj[u].resize(uSites.size());
        for (std::size_t s = 0; s < uSites.size(); ++s) {
            const auto& site = uSites[s];
            auto rec = [&](const bng::compile::PatternBondDescriptor& bond) {
                if (bond.kind == BondConstraintKind::Exact && bond.group.value != 0) {
                    epBondGroups[bond.group.value].push_back({u, s});
                }
            };
            if (site.bondConstraints.empty()) rec({site.bondConstraint, site.bondKind, site.bondGroup});
            else for (const auto& b : site.bondConstraints) rec(b);
        }
    }
    for (const auto& [grp, eps] : epBondGroups) {
        (void)grp;
        if (eps.size() != 2) {
            diagnostic = "energy pattern bond topology unsupported on population-mapped Arrhenius rule";
            return std::nullopt;
        }
        epAdj[eps[0].mol][eps[0].site].push_back(eps[1]);
        epAdj[eps[1].mol][eps[1].site].push_back(eps[0]);
    }

    std::set<std::vector<std::pair<int, std::vector<int>>>> uniqueMatches;
    bool ambiguous = false;

    std::function<void(std::size_t, std::size_t)> dfsSite;
    std::function<void(std::size_t)> dfsMol;

    dfsSite = [&](std::size_t u, std::size_t sIdx) {
        if (ambiguous) return;
        const auto& uMol = epPat.molecules()[u];
        if (sIdx == uMol.sites.size()) {
            dfsMol(u + 1);
            return;
        }
        const int v = molMap[u];
        const auto& vMol = targetMols[static_cast<std::size_t>(v)];
        const auto& su = uMol.sites[sIdx];

        const bool suNeedsExactState =
            (su.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact &&
             su.stateConstraintResolved.exact.has_value());
        const bool suNeedsSetState =
            (su.stateConstraintResolved.kind == bng::compile::StateConstraintKind::Set);
        std::string suState;
        if (suNeedsExactState) {
            const auto* st = model.stateName(*su.stateConstraintResolved.exact);
            if (st != nullptr) suState = *st;
        }

        bool suReqUnbound = false;
        bool suReqWildBound = false;
        std::size_t suReqBondGroup = 0;
        auto parseSuBond = [&](const bng::compile::PatternBondDescriptor& bond) {
            if (bond.kind == BondConstraintKind::Unbound) suReqUnbound = true;
            else if (bond.kind == BondConstraintKind::Bound) suReqWildBound = true;
            else if (bond.kind == BondConstraintKind::Exact && bond.group.value != 0) suReqBondGroup = bond.group.value;
        };
        if (su.bondConstraints.empty()) parseSuBond({su.bondConstraint, su.bondKind, su.bondGroup});
        else for (const auto& b : su.bondConstraints) parseSuBond(b);

        bool matchedAnySite = false;
        bool sawExplicitMismatch = false;
        for (std::size_t svIdx = 0; svIdx < vMol.sites.size(); ++svIdx) {
            if (siteUsed[static_cast<std::size_t>(v)][svIdx]) continue;
            const auto& sv = vMol.sites[svIdx];
            if (sv.componentName != su.componentName) continue;

            if (suNeedsSetState) {
                ambiguous = true;
                return;
            }
            if (suNeedsExactState) {
                if (sv.stateWildcard || !sv.exactState.has_value()) {
                    if (!vMol.completeSpecies) { ambiguous = true; return; }
                    continue;
                }
                if (*sv.exactState != suState) {
                    sawExplicitMismatch = true;
                    continue;
                }
            }
            if (suReqUnbound) {
                if (sv.bondAmbiguous || sv.isWildcardBound || sv.bondGroup != 0) {
                    if (sv.bondAmbiguous && !vMol.completeSpecies) { ambiguous = true; return; }
                    sawExplicitMismatch = true;
                    continue;
                }
            } else if (suReqWildBound) {
                if (sv.bondAmbiguous && !vMol.completeSpecies) { ambiguous = true; return; }
                if (sv.isUnbound || (!sv.isWildcardBound && sv.bondGroup == 0)) {
                    sawExplicitMismatch = true;
                    continue;
                }
            } else if (suReqBondGroup != 0) {
                if (sv.bondAmbiguous && !vMol.completeSpecies) { ambiguous = true; return; }
                if (sv.bondGroup == 0) {
                    sawExplicitMismatch = true;
                    continue;
                }
                bool bondOk = true;
                for (const auto& nb : epAdj[u][sIdx]) {
                    if (nb.mol < u || (nb.mol == u && nb.site < sIdx)) {
                        const int nv = molMap[nb.mol];
                        const int nsv = siteMap[nb.mol][nb.site];
                        if (nv < 0 || nsv < 0) { bondOk = false; break; }
                        const auto& nsvObj = targetMols[static_cast<std::size_t>(nv)].sites[static_cast<std::size_t>(nsv)];
                        if (nsvObj.bondGroup != sv.bondGroup) { bondOk = false; break; }
                    }
                }
                if (!bondOk) {
                    sawExplicitMismatch = true;
                    continue;
                }
            }

            matchedAnySite = true;
            siteMap[u][sIdx] = static_cast<int>(svIdx);
            siteUsed[static_cast<std::size_t>(v)][svIdx] = true;
            dfsSite(u, sIdx + 1);
            siteUsed[static_cast<std::size_t>(v)][svIdx] = false;
            siteMap[u][sIdx] = -1;
            if (ambiguous) return;
        }
        // If completeSpecies (from a population map), an unmentioned component is unbound/absent.
        // On a particle reactant (!completeSpecies), an explicit mismatch on all declared sites
        // of that component name is a definite 0-match rather than ambiguity; only omitted or
        // wildcard-constrained sites are ambiguous.
        const auto* vMt = model.moleculeType(vMol.moleculeTypeId);
        std::size_t declaredCount = 0;
        if (vMt != nullptr) {
            for (const auto& c : vMt->components) {
                if (c.name == su.componentName) ++declaredCount;
            }
        }
        std::size_t vSiteCount = 0;
        for (const auto& sv : vMol.sites) {
            if (sv.componentName == su.componentName) ++vSiteCount;
        }
        const bool allNamedSitesExplicit = (declaredCount > 0 && vSiteCount >= declaredCount);
        if (!matchedAnySite && !vMol.completeSpecies &&
            !(sawExplicitMismatch && allNamedSitesExplicit) &&
            (suNeedsExactState || suNeedsSetState || suReqUnbound || suReqWildBound || suReqBondGroup != 0)) {
            ambiguous = true;
        }
    };

    dfsMol = [&](std::size_t u) {
        if (ambiguous) return;
        if (u == nU) {
            std::vector<std::pair<int, std::vector<int>>> key;
            key.reserve(nU);
            for (std::size_t i = 0; i < nU; ++i) {
                std::vector<int> sites = siteMap[i];
                std::sort(sites.begin(), sites.end());
                key.emplace_back(molMap[i], std::move(sites));
            }
            std::sort(key.begin(), key.end());
            uniqueMatches.insert(std::move(key));
            return;
        }
        const auto& uMol = epPat.molecules()[u];
        if (!uMol.moleculeTypeId.has_value()) { ambiguous = true; return; }
        for (std::size_t v = 0; v < nV; ++v) {
            if (molUsed[v]) continue;
            const auto& vMol = targetMols[v];
            if (vMol.moleculeTypeId != *uMol.moleculeTypeId) continue;
            if (!uMol.compartment.empty()) {
                if (vMol.compartment.empty()) {
                    if (!model.compartments().empty() && !vMol.completeSpecies) {
                        ambiguous = true;
                        return;
                    }
                    continue;
                }
                if (vMol.compartment != uMol.compartment) continue;
            }
            molMap[u] = static_cast<int>(v);
            molUsed[v] = true;
            dfsSite(u, 0);
            molUsed[v] = false;
            molMap[u] = -1;
            if (ambiguous) return;
        }
    };

    dfsMol(0);
    if (ambiguous) {
        diagnostic = "population-mapped Arrhenius rule has context-dependent energy pattern on particle reactant";
        return std::nullopt;
    }
    return static_cast<int>(uniqueMatches.size());
}

NFcore::ReactionClass* makePopulationArrheniusReaction(
    const CompiledModel& model,
    const CompiledRule& rule,
    const CompiledRuleDirection& direction,
    bool reverse,
    const std::string& reactionName,
    NFcore::TransformationSet* transformations,
    NFcore::System& system,
    std::string& diagnostic,
    bool& semanticRejection) {
    if (!directionInvolvesPopulationMolecule(model, direction)) {
        diagnostic = "specialized compiled rate requires dedicated NFsim lowering";
        return nullptr;
    }
    if (rejectIncompatibleTotalRate(rule, "Arrhenius type RateLaw", diagnostic, semanticRejection)) {
        return nullptr;
    }
    if (system.getEnergyFunction() == nullptr) {
        // Arrhenius rate laws without energy patterns have dG = 0 and k = exp(-Ea0)
        // (matching BioNetGen ODE / RuleWorld/nfsim#202).
        system.setEnergyFunction(new NFcore::EnergyFunction(0.5, 1.0));
    }
    const auto& expression = direction.rateLaw->resolvedExpression();
    if (expression.arguments.size() != 2) {
        diagnostic = "Arrhenius requires phi and activation-energy arguments";
        return nullptr;
    }
    const auto phi = evaluateStatic(model, expression.arguments[0], diagnostic);
    const auto activationEnergy = evaluateStatic(model, expression.arguments[1], diagnostic);
    if (!phi.has_value() || !activationEnergy.has_value() ||
        !std::isfinite(*phi) || !std::isfinite(*activationEnergy)) {
        if (diagnostic.empty()) diagnostic = "Arrhenius arguments are not statically resolvable";
        return nullptr;
    }

    double drivingWork = 0.0;
    std::function<double()> workFn;
    if (rule.hasDrivingWork()) {
        if (!bng::compile::energy::generalEnergyEnabled()) {
            diagnostic = std::string("driven_by() requires ") +
                         bng::compile::energy::generalEnergyGateName() + " to be set";
            return nullptr;
        }
        if (!rule.drivingWorkValue().has_value() || !std::isfinite(*rule.drivingWorkValue())) {
            diagnostic = "driven_by() work expression is not statically resolvable";
            return nullptr;
        }
        drivingWork = *rule.drivingWorkValue();
        if (!rule.drivingWorkExpression().empty()) {
            const std::string workExprStr = rule.drivingWorkExpression();
            workFn = [&system, workExprStr]() -> double {
                std::map<std::string, double> params = system.getParameterMap();
                return NFinput::evaluateEnergyExpression(workExprStr, params);
            };
        }
    }

    std::unordered_map<std::string, const bng::compile::CompiledPopulationMap*> popMapByName;
    for (const auto& pm : model.populationMaps()) {
        popMapByName.emplace(pm.populationName, &pm);
    }
    std::unordered_set<std::string> directEnergyPopTypes;
    for (const auto& factor : model.energyFactors()) {
        for (const auto& fMol : factor.pattern.molecules()) {
            if (!fMol.moleculeTypeId.has_value()) continue;
            const auto* mt = model.moleculeType(*fMol.moleculeTypeId);
            if (mt != nullptr && mt->population) {
                directEnergyPopTypes.insert(mt->name);
            }
        }
    }

    std::vector<std::vector<ExpandedEnergyPatMol>> lhsExpanded(direction.reactantPatterns.size());
    for (std::size_t i = 0; i < direction.reactantPatterns.size(); ++i) {
        if (!buildExpandedEnergyPattern(model, direction.reactantPatterns[i], popMapByName,
                                        directEnergyPopTypes, lhsExpanded[i], diagnostic)) {
            return nullptr;
        }
    }
    std::vector<std::vector<ExpandedEnergyPatMol>> rhsExpanded(direction.productPatterns.size());
    for (std::size_t i = 0; i < direction.productPatterns.size(); ++i) {
        if (!buildExpandedEnergyPattern(model, direction.productPatterns[i], popMapByName,
                                        directEnergyPopTypes, rhsExpanded[i], diagnostic)) {
            return nullptr;
        }
    }

    std::vector<std::pair<int, double>> contribs;
    for (std::size_t fi = 0; fi < model.energyFactors().size(); ++fi) {
        const auto& factor = model.energyFactors()[fi];
        int lhsCount = 0;
        for (std::size_t i = 0; i < direction.reactantPatterns.size(); ++i) {
            const auto cnt = countEnergyFactorMatchesOnExpanded(
                model, factor, direction.reactantPatterns[i], lhsExpanded[i], diagnostic);
            if (!cnt.has_value()) return nullptr;
            lhsCount += *cnt;
        }
        int rhsCount = 0;
        for (std::size_t i = 0; i < direction.productPatterns.size(); ++i) {
            const auto cnt = countEnergyFactorMatchesOnExpanded(
                model, factor, direction.productPatterns[i], rhsExpanded[i], diagnostic);
            if (!cnt.has_value()) return nullptr;
            rhsCount += *cnt;
        }
        const double coeff = static_cast<double>(rhsCount - lhsCount);
        if (coeff != 0.0) {
            contribs.emplace_back(static_cast<int>(fi), coeff);
        }
    }

    std::function<double(NFcore::EnergyFunction*)> barrierLookup;
    if (direction.mutations.size() == 1) {
        const auto& mutation = direction.mutations.front();
        if (mutation.kind == MutationKind::ChangeState &&
            mutation.source.side == PatternSide::Reactant &&
            mutation.newState != "PLUS" && mutation.newState != "MINUS") {
            const auto* mol = referencedMolecule(
                direction, PatternMoleculeRef{PatternSide::Reactant,
                                              mutation.source.patternIndex,
                                              mutation.source.moleculeIndex});
            const auto* site = referencedSite(direction, mutation.source);
            if (mol != nullptr && site != nullptr &&
                mol->moleculeTypeId.has_value() && site->componentType.has_value() &&
                site->stateConstraintResolved.kind == bng::compile::StateConstraintKind::Exact &&
                site->stateConstraintResolved.exact.has_value()) {
                const auto* molDecl = model.moleculeType(*mol->moleculeTypeId);
                const auto* compDecl = model.component(*site->componentType);
                const auto* fromState = model.stateName(*site->stateConstraintResolved.exact);
                if (molDecl != nullptr && compDecl != nullptr && fromState != nullptr) {
                    const std::string mtName = molDecl->name;
                    const std::string compName = compDecl->name;
                    const std::string srcState = *fromState;
                    const std::string dstState = mutation.newState;
                    barrierLookup = [mtName, compName, srcState, dstState](
                                        NFcore::EnergyFunction* curEf) -> double {
                        return curEf ? curEf->barrierForStateChange(
                                           mtName, compName, srcState, dstState)
                                     : 0.0;
                    };
                }
            }
        } else if ((mutation.kind == MutationKind::AddBond ||
                    mutation.kind == MutationKind::DeleteBond) &&
                   mutation.source.side == PatternSide::Reactant &&
                   mutation.partner.side == PatternSide::Reactant) {
            const auto* lhsMol = referencedMolecule(
                direction, PatternMoleculeRef{PatternSide::Reactant,
                                              mutation.source.patternIndex,
                                              mutation.source.moleculeIndex});
            const auto* rhsMol = referencedMolecule(
                direction, PatternMoleculeRef{PatternSide::Reactant,
                                              mutation.partner.patternIndex,
                                              mutation.partner.moleculeIndex});
            const auto* lhsSite = referencedSite(direction, mutation.source);
            const auto* rhsSite = referencedSite(direction, mutation.partner);
            if (lhsMol != nullptr && rhsMol != nullptr && lhsSite != nullptr && rhsSite != nullptr &&
                lhsMol->moleculeTypeId.has_value() && rhsMol->moleculeTypeId.has_value() &&
                lhsSite->componentType.has_value() && rhsSite->componentType.has_value()) {
                const auto* lhsDecl = model.moleculeType(*lhsMol->moleculeTypeId);
                const auto* rhsDecl = model.moleculeType(*rhsMol->moleculeTypeId);
                const auto* lhsComp = model.component(*lhsSite->componentType);
                const auto* rhsComp = model.component(*rhsSite->componentType);
                if (lhsDecl != nullptr && rhsDecl != nullptr && lhsComp != nullptr && rhsComp != nullptr) {
                    const std::string mt1 = lhsDecl->name;
                    const std::string s1 = lhsComp->name;
                    const std::string mt2 = rhsDecl->name;
                    const std::string s2 = rhsComp->name;
                    barrierLookup = [mt1, s1, mt2, s2](NFcore::EnergyFunction* curEf) -> double {
                        return curEf ? curEf->barrierForBinding(mt1, s1, mt2, s2) : 0.0;
                    };
                }
            }
        }
    }

    auto phiFn = makeLiveCompiledSystemEvaluator(model, expression.arguments[0], &system);
    auto ea0Fn = makeLiveCompiledSystemEvaluator(model, expression.arguments[1], &system);
    const double staticPhi = *phi;
    const double staticEa0 = *activationEnergy;
    const bool dirIsForward = !reverse;
    const bool hasLiveBarrier =
        system.getEnergyFunction()->hasBarriers() && static_cast<bool>(barrierLookup);

    auto computeRate = [&system, phiFn, ea0Fn, workFn, staticPhi, staticEa0,
                        drivingWork, contribs, barrierLookup, dirIsForward]() -> double {
        const double curPhi = phiFn ? phiFn() : staticPhi;
        const double curEa0 = ea0Fn ? ea0Fn() : staticEa0;
        const double curWork = workFn ? workFn() : drivingWork;
        double dirDeltaG = 0.0;
        double curBarrier = 0.0;
        NFcore::EnergyFunction* curEf = system.getEnergyFunction();
        if (curEf != nullptr) {
            for (const auto& entry : contribs) {
                if (entry.first >= 0 && entry.first < curEf->getNumPatterns()) {
                    dirDeltaG += entry.second * curEf->getPattern(entry.first).energyValue;
                }
            }
            if (barrierLookup) {
                curBarrier = barrierLookup(curEf);
            }
        }
        const double fwdDeltaG = dirIsForward ? dirDeltaG : -dirDeltaG;
        return bng::compile::energy::drivenArrheniusRate(
            curEa0, curBarrier, fwdDeltaG, curWork, curPhi, 1.0, dirIsForward);
    };

    const double initialRate = computeRate();
    if (!std::isfinite(initialRate) || initialRate < 0.0) {
        diagnostic = "population-mapped Arrhenius reaction rate is not finite and non-negative";
        return nullptr;
    }
    transformations->finalize();
    auto* reaction = new NFcore::BasicRxnClass(reactionName, initialRate, "", transformations, &system);
    if (phiFn || ea0Fn || workFn || !contribs.empty() || hasLiveBarrier) {
        reaction->setBaseRateExpression(computeRate);
    }
    return reaction;
}

NFcore::ReactionClass* makeReactionForRate(
    const CompiledModel& model,
    const CompiledRule& rule,
    const CompiledRuleDirection& direction,
    bool reverse,
    const std::string& reactionName,
    NFcore::TransformationSet* transformations,
    const std::vector<NFcore::TemplateMolecule*>& roots,
    const std::vector<std::vector<NFcore::TemplateMolecule*>>& templates,
    NFcore::System& system,
    const std::filesystem::path& sourcePath,
    std::size_t ordinal,
    std::string& diagnostic,
    bool& semanticRejection) {
    if (!direction.rateLaw.has_value()) { diagnostic = "reaction has no rate law"; return nullptr; }
    const auto& rate = *direction.rateLaw;
    const auto& expression = rate.resolvedExpression();
    using RateKind = bng::compile::RateLawKind;

    if ((rate.kind == RateKind::MichaelisMenten || rate.kind == RateKind::Saturation ||
         rate.kind == RateKind::Hill) &&
        rejectIncompatibleTotalRate(rule, "built-in saturating rates", diagnostic,
                                    semanticRejection)) {
        return nullptr;
    }

    if (rate.kind == RateKind::MichaelisMenten) {
        if (direction.reactantPatterns.size() != 2 || expression.arguments.size() != 2) {
            diagnostic = "MM requires exactly two reactants and two constants"; return nullptr;
        }
        const auto kcat = evaluateStatic(model, expression.arguments[0], diagnostic);
        const auto km = evaluateStatic(model, expression.arguments[1], diagnostic);
        if (!kcat.has_value() || !km.has_value() || *km < 0.0) return nullptr;
        transformations->finalize();
        auto* mmReaction = new NFcore::MMRxnClass(reactionName, *kcat, *km, transformations, &system);
        mmReaction->setRateParameterNames(
            compiledParameterName(model, expression.arguments[0]),
            compiledParameterName(model, expression.arguments[1]));
        mmReaction->setRateExpressions(
            makeLiveCompiledSystemEvaluator(model, expression.arguments[0], &system),
            makeLiveCompiledSystemEvaluator(model, expression.arguments[1], &system));
        return mmReaction;
    }
    if (rate.kind == RateKind::Saturation || rate.kind == RateKind::Hill) {
        std::vector<double> constants;
        std::vector<std::string> constantParameterNames;
        std::vector<std::function<double()>> constantExpressions;
        for (const auto& argument : expression.arguments) {
            const auto value = evaluateStatic(model, argument, diagnostic);
            if (!value.has_value()) return nullptr;
            constants.push_back(*value);
            constantParameterNames.push_back(compiledParameterName(model, argument));
            constantExpressions.push_back(makeLiveCompiledSystemEvaluator(model, argument, &system));
        }
        if (rate.kind == RateKind::Saturation) {
            if (constants.size() < 2 || constants.size() > direction.reactantPatterns.size() + 1) {
                diagnostic = "Sat has invalid constant count"; return nullptr;
            }
            transformations->finalize();
            auto* satReaction = new NFcore::SatRxnClass(reactionName, std::move(constants), transformations, &system);
            satReaction->setConstantParameterNames(constantParameterNames);
            satReaction->setConstantExpressions(std::move(constantExpressions));
            return satReaction;
        }
        if (constants.size() != 3) { diagnostic = "Hill requires three constants"; return nullptr; }
        transformations->finalize();
        auto* hillReaction = new NFcore::HillRxnClass(reactionName, constants[0], constants[1], constants[2], transformations, &system);
        hillReaction->setConstantParameterNames(constantParameterNames);
        hillReaction->setConstantExpressions(std::move(constantExpressions));
        return hillReaction;
    }
    if (rate.kind == RateKind::ArrheniusEnergy) {
        return makePopulationArrheniusReaction(
            model, rule, direction, reverse, reactionName, transformations,
            system, diagnostic, semanticRejection);
    }
    if (rate.kind == RateKind::Hybrid) {
        diagnostic = "specialized compiled rate requires dedicated NFsim lowering";
        return nullptr;
    }


    const bool isExplicitFunctionProduct =
        expression.kind == ResolvedExpressionKind::BuiltinCall &&
        expression.builtin.has_value() &&
        *expression.builtin == bng::compile::BuiltinFunction::FunctionProduct &&
        expression.arguments.size() == 2;
    const bool isRawMultiplyProduct =
        expression.kind == ResolvedExpressionKind::Binary &&
        expression.binaryOp.has_value() &&
        *expression.binaryOp == BinaryOp::Multiply &&
        expression.arguments.size() == 2;

    if (isExplicitFunctionProduct) {
        if (rejectIncompatibleTotalRate(rule, "local functions", diagnostic, semanticRejection)) {
            return nullptr;
        }
        const auto& arg0 = expression.arguments[0];
        const auto& arg1 = expression.arguments[1];
        const bool arg0Local = expressionHasLocalRef(arg0);
        const bool arg1Local = expressionHasLocalRef(arg1);
        if (arg0Local && arg1Local) {
            FunctionProductFactor firstFactor, secondFactor;
            if (!prepareFunctionProductFactor(
                    model, direction, arg0, roots, templates, *transformations,
                    system, sourcePath, ordinal, firstFactor, diagnostic) ||
                !prepareFunctionProductFactor(
                    model, direction, arg1, roots, templates, *transformations,
                    system, sourcePath, ordinal, secondFactor, diagnostic)) {
                return nullptr;
            }
            if (firstFactor.patternIndex == secondFactor.patternIndex) {
                diagnostic = "FunctionProduct requires two different scoped reactants";
                return nullptr;
            }
            if (firstFactor.patternIndex > secondFactor.patternIndex) {
                std::swap(firstFactor, secondFactor);
            }
            system.useTimeTablesReadBy(firstFactor.composite->getName());
            system.useTimeTablesReadBy(secondFactor.composite->getName());
            transformations->finalize();
            return new NFcore::DOR2RxnClass(
                reactionName, 1.0, "", transformations,
                firstFactor.composite, secondFactor.composite,
                firstFactor.arguments, secondFactor.arguments, &system);
        }
        // Explicit FunctionProduct where at most one operand references local scopes
        // is semantically equivalent to the standard product arg0 * arg1.
        ResolvedExpression productExpr;
        productExpr.kind = ResolvedExpressionKind::Binary;
        productExpr.binaryOp = BinaryOp::Multiply;
        productExpr.arguments = {arg0, arg1};
        if (arg0Local || arg1Local) {
            ScopedCompositeRate scopedRate;
            if (prepareScopedCompositeRate(model, direction, productExpr, system,
                                           scopedRate, diagnostic)) {
                for (const auto& operand : scopedRate.localOperands) {
                    if (!addLocalRateReference(operand, roots, templates,
                                               *transformations, diagnostic))
                        return nullptr;
                }
                std::string compositeName =
                    "__bng3_reaction_rate_" + std::to_string(ordinal + 1);
                std::size_t compositeSuffix = 1;
                while (system.getGlobalFunctionByName(compositeName) != nullptr ||
                       system.getCompositeFunctionByName(compositeName) != nullptr ||
                       system.getLocalFunctionByName(compositeName) != nullptr) {
                    compositeName = "__bng3_reaction_rate_" + std::to_string(ordinal + 1) +
                                    "_" + std::to_string(compositeSuffix++);
                }
                auto* composite = new NFcore::CompositeFunction(
                    &system, compositeName, scopedRate.expression, scopedRate.functionNames,
                    scopedRate.argumentNames, scopedRate.parameterNames);
                if (scopedRate.usesTime) {
                    composite->setCounterFromTime(&system);
                    system.setHasTimeDependentFunctions(true);
                }
                if (!system.addCompositeFunction(composite)) {
                    delete composite;
                    diagnostic = "could not register compiled FunctionProduct rate function";
                    return nullptr;
                }
                for (const auto& callee : scopedRate.functionNames) {
                    system.addFunctionReference(compositeName, callee);
                }
                composite->finalizeInitialization(&system);
                system.useTimeTablesReadBy(compositeName);
                transformations->finalize();
                return new NFcore::DORRxnClass(
                    reactionName, 1.0, "", transformations, composite,
                    scopedRate.argumentNames, &system);
            }
            diagnostic.clear();
        }
        NFcore::GlobalFunction* dynamicGlobal = nullptr;
        NFcore::CompositeFunction* dynamicComposite = nullptr;
        std::vector<std::string> dynamicLocalArguments;
        if (!addDynamicCompiledRateFunction(
                model, direction, productExpr, system, sourcePath, ordinal,
                *transformations, roots, templates, dynamicGlobal, dynamicComposite,
                dynamicLocalArguments, diagnostic)) {
            if (const auto value = evaluateStatic(model, productExpr, diagnostic)) {
                if (*value < 0.0) { diagnostic = "reaction rate must be nonnegative"; return nullptr; }
                transformations->finalize();
                auto* reaction = new NFcore::BasicRxnClass(reactionName, 0.0, "", transformations, &system);
                reaction->setBaseRate(*value, "");
                if (auto liveExpr = makeLiveCompiledSystemEvaluator(model, productExpr, &system)) {
                    reaction->setBaseRateExpression(std::move(liveExpr));
                }
                return reaction;
            }
            return nullptr;
        }
        transformations->finalize();
        if (dynamicGlobal != nullptr) {
            system.useTimeTablesReadBy(dynamicGlobal->getName());
            return new NFcore::FunctionalRxnClass(
                reactionName, dynamicGlobal, transformations, &system);
        }
        if (dynamicComposite != nullptr) {
            system.useTimeTablesReadBy(dynamicComposite->getName());
            if (dynamicLocalArguments.empty()) {
                return new NFcore::FunctionalRxnClass(
                    reactionName, dynamicComposite, transformations, &system);
            }
            auto* reaction = new NFcore::DORRxnClass(
                reactionName, 1.0, "", transformations, dynamicComposite,
                dynamicLocalArguments, &system);
            dynamicComposite->setGlobalObservableDependency(reaction, &system);
            return reaction;
        }
        return nullptr;
    }

    if (isRawMultiplyProduct &&
        expressionHasLocalRef(expression.arguments[0]) &&
        expressionHasLocalRef(expression.arguments[1])) {
        std::set<std::size_t> lhsPatterns, rhsPatterns;
        bool lhsNonReactant = false, rhsNonReactant = false;
        collectOperandReactantPatterns(direction, expression.arguments[0], lhsPatterns, lhsNonReactant);
        collectOperandReactantPatterns(direction, expression.arguments[1], rhsPatterns, rhsNonReactant);
        const bool disjointReactants =
            !lhsNonReactant && !rhsNonReactant &&
            lhsPatterns.size() == 1 && rhsPatterns.size() == 1 &&
            *lhsPatterns.begin() != *rhsPatterns.begin();
        LocalRateOperand productFirst, productSecond;
        if (disjointReactants ||
            functionProductOperands(model, direction, expression, productFirst, productSecond)) {
            if (rejectIncompatibleTotalRate(rule, "local functions", diagnostic, semanticRejection)) {
                return nullptr;
            }
            FunctionProductFactor firstFactor, secondFactor;
            if (!prepareFunctionProductFactor(
                    model, direction, expression.arguments[0], roots, templates, *transformations,
                    system, sourcePath, ordinal, firstFactor, diagnostic) ||
                !prepareFunctionProductFactor(
                    model, direction, expression.arguments[1], roots, templates, *transformations,
                    system, sourcePath, ordinal, secondFactor, diagnostic)) {
                return nullptr;
            }
            if (firstFactor.patternIndex == secondFactor.patternIndex) {
                diagnostic = "FunctionProduct requires two different scoped reactants";
                return nullptr;
            }
            if (firstFactor.patternIndex > secondFactor.patternIndex) {
                std::swap(firstFactor, secondFactor);
            }
            system.useTimeTablesReadBy(firstFactor.composite->getName());
            system.useTimeTablesReadBy(secondFactor.composite->getName());
            transformations->finalize();
            return new NFcore::DOR2RxnClass(
                reactionName, 1.0, "", transformations,
                firstFactor.composite, secondFactor.composite,
                firstFactor.arguments, secondFactor.arguments, &system);
        }
    }

    MultiArgLocalRateCall localCall;
    if (localRateCall(model, direction, expression, localCall)) {
        if (rejectIncompatibleTotalRate(rule, "local functions", diagnostic, semanticRejection)) {
            return nullptr;
        }
        auto* composite = system.getCompositeFunctionByName(localCall.function->name);
        if (composite == nullptr) {
            diagnostic = "local-function rate refers to an unregistered compiled function";
            return nullptr;
        }
        std::set<std::string> uniqueLocalNames(localCall.arguments.begin(), localCall.arguments.end());
        std::vector<std::string> resolvedArgs;
        if (!addLocalScopeReferences(direction, uniqueLocalNames, roots, templates,
                                     *transformations, resolvedArgs, diagnostic)) {
            return nullptr;
        }
        std::vector<std::string> arguments = localCall.arguments;
        system.useTimeTablesReadBy(localCall.function->name);
        transformations->finalize();
        return new NFcore::DORRxnClass(
            reactionName, 1.0, "", transformations, composite, arguments, &system);
    }

    // General mapping-local arithmetic, e.g. k*(1-f(x)), is represented by
    // a reaction-owned CompositeFunction over the already-registered local
    // functions.  This is the same evaluator DORRxnClass consumes on the XML
    // path, but the expression and scopes come from the resolved compile IR.
    ScopedCompositeRate scopedRate;
    if (prepareScopedCompositeRate(model, direction, expression, system,
                                   scopedRate, diagnostic)) {
        if (rejectIncompatibleTotalRate(rule, "local functions", diagnostic, semanticRejection)) {
            return nullptr;
        }
        for (const auto& operand : scopedRate.localOperands) {
            if (!addLocalRateReference(operand, roots, templates,
                                       *transformations, diagnostic))
                return nullptr;
        }
        std::string compositeName =
            "__bng3_reaction_rate_" + std::to_string(ordinal + 1);
        std::size_t compositeSuffix = 1;
        while (system.getGlobalFunctionByName(compositeName) != nullptr ||
               system.getCompositeFunctionByName(compositeName) != nullptr ||
               system.getLocalFunctionByName(compositeName) != nullptr) {
            compositeName = "__bng3_reaction_rate_" + std::to_string(ordinal + 1) +
                            "_" + std::to_string(compositeSuffix++);
        }
        auto* composite = new NFcore::CompositeFunction(
            &system, compositeName, scopedRate.expression, scopedRate.functionNames,
            scopedRate.argumentNames, scopedRate.parameterNames);
        if (scopedRate.usesTime) {
            composite->setCounterFromTime(&system);
            system.setHasTimeDependentFunctions(true);
        }
        if (!system.addCompositeFunction(composite)) {
            delete composite;
            diagnostic = "could not register compiled scoped rate function";
            return nullptr;
        }
        for (const auto& callee : scopedRate.functionNames) {
            system.addFunctionReference(compositeName, callee);
        }
        // Model functions were finalized before reaction construction.  This
        // generated composite is intentionally late-bound and must be finalized
        // exactly once here before DORRxnClass starts using it.
        composite->finalizeInitialization(&system);
        system.useTimeTablesReadBy(compositeName);
        transformations->finalize();
        return new NFcore::DORRxnClass(
            reactionName, 1.0, "", transformations, composite,
            scopedRate.argumentNames, &system);
    }

    if (expression.kind == ResolvedExpressionKind::FunctionRef &&
        expression.symbol.has_value() && expression.arguments.empty()) {
        const auto* function = model.function(
            bng::compile::FunctionId::fromDenseIndex(expression.symbol->index));
        if (function != nullptr) {
            if (auto* global = system.getGlobalFunctionByName(function->name)) {
                system.useTimeTablesReadBy(function->name);
                transformations->finalize();
                return new NFcore::FunctionalRxnClass(reactionName, global, transformations, &system);
            }
            if (auto* composite = system.getCompositeFunctionByName(function->name)) {
                system.useTimeTablesReadBy(function->name);
                transformations->finalize();
                return new NFcore::FunctionalRxnClass(reactionName, composite, transformations, &system);
            }
        }
    }

    if (const auto value = evaluateStatic(model, expression, diagnostic)) {
        if (*value < 0.0) { diagnostic = "reaction rate must be nonnegative"; return nullptr; }
        transformations->finalize();
        auto* reaction = new NFcore::BasicRxnClass(reactionName, 0.0, "", transformations, &system);
        std::string parameterName;
        if (expression.kind == ResolvedExpressionKind::ParameterRef && expression.symbol.has_value()) {
            if (const auto* parameter = model.parameter(
                    bng::compile::ParameterId::fromDenseIndex(expression.symbol->index)))
                parameterName = parameter->name;
        }
        reaction->setBaseRate(*value, parameterName);
        if (parameterName.empty()) {
            if (auto liveExpr = makeLiveCompiledSystemEvaluator(model, expression, &system)) {
                reaction->setBaseRateExpression(std::move(liveExpr));
            }
        }
        return reaction;
    }

    NFcore::GlobalFunction* dynamicGlobal = nullptr;
    NFcore::CompositeFunction* dynamicComposite = nullptr;
    std::vector<std::string> dynamicLocalArguments;
    if (!addDynamicCompiledRateFunction(
            model, direction, expression, system, sourcePath, ordinal,
            *transformations, roots, templates, dynamicGlobal, dynamicComposite,
            dynamicLocalArguments, diagnostic)) {
        return nullptr;
    }
    transformations->finalize();
    if (dynamicGlobal != nullptr) {
        system.useTimeTablesReadBy(dynamicGlobal->getName());
        return new NFcore::FunctionalRxnClass(
            reactionName, dynamicGlobal, transformations, &system);
    }
    if (dynamicComposite != nullptr) {
        if (dynamicLocalArguments.empty()) {
            system.useTimeTablesReadBy(dynamicComposite->getName());
            return new NFcore::FunctionalRxnClass(
                reactionName, dynamicComposite, transformations, &system);
        }
        if (rejectIncompatibleTotalRate(rule, "local functions", diagnostic, semanticRejection)) {
            return nullptr;
        }
        system.useTimeTablesReadBy(dynamicComposite->getName());
        auto* reaction = new NFcore::DORRxnClass(
            reactionName, 1.0, "", transformations, dynamicComposite,
            dynamicLocalArguments, &system);
        dynamicComposite->setGlobalObservableDependency(reaction, &system);
        return reaction;
    }
    diagnostic = "dynamic compiled reaction rate produced no NFsim function";
    return nullptr;
}


enum class SymmetricCompiledExpansionResult {
    NotApplicable,
    Added,
    Error,
};

struct ExpandedCompiledReactantPattern {
    std::vector<std::vector<NFcore::TemplateMolecule*>> builds;
    std::vector<NFcore2::RuntimeComponentNames> assignments;
};

bool hasOnlySymmetricPermutationModifiers(const CompiledRule& rule) {
    return std::all_of(
        rule.modifiers().begin(), rule.modifiers().end(), [](const auto& modifier) {
            return modifier.kind != ModifierKind::Unknown;
        });
}

bool sitesSymmetricForIntraBond(const CompiledRuleDirection& direction,
                                const PatternSiteRef& first,
                                const PatternSiteRef& second) {
    if (first.side != PatternSide::Reactant || second.side != PatternSide::Reactant) return false;
    if (first.patternIndex != second.patternIndex ||
        first.moleculeIndex != second.moleculeIndex ||
        first.siteIndex == second.siteIndex) return false;
    const auto* siteA = referencedSite(direction, first);
    const auto* siteB = referencedSite(direction, second);
    if (siteA == nullptr || siteB == nullptr) return false;
    return siteA->componentName == siteB->componentName &&
           siteA->stateConstraint == siteB->stateConstraint &&
           siteA->bondKind == siteB->bondKind;
}

bool isPureSpeciesLevelPrefixTransport(
    const CompiledModel& model,
    const CompiledRuleDirection& direction,
    const MoleculeMap& moleculeMappings,
    const SiteMap* siteMappings,
    std::size_t patIdx) {
    if (patIdx >= direction.reactantPatterns.size()) return false;
    const auto& reactPat = direction.reactantPatterns[patIdx];
    if (!reactPat.compartmentIsPrefix() || reactPat.compartment().empty()) return false;
    for (const auto& mol : reactPat.molecules()) {
        if (mol.moleculeTypeId.has_value()) {
            const auto* mt = model.moleculeType(*mol.moleculeTypeId);
            if (mt != nullptr && mt->population) return false;
        }
    }
    for (const auto& scope : direction.localScopes) {
        if (scope.side == PatternSide::Reactant && scope.patternIndex == patIdx) {
            return false;
        }
    }
    for (const auto& mut : direction.mutations) {
        switch (mut.kind) {
            case MutationKind::ChangeState:
                if (mut.source.side == PatternSide::Reactant &&
                    mut.source.patternIndex == patIdx) {
                    return false;
                }
                break;
            case MutationKind::AddBond:
            case MutationKind::DeleteBond:
                if ((mut.source.side == PatternSide::Reactant &&
                     mut.source.patternIndex == patIdx) ||
                    (mut.partner.side == PatternSide::Reactant &&
                     mut.partner.patternIndex == patIdx)) {
                    return false;
                }
                break;
            case MutationKind::DeleteMolecule:
                if (mut.molecule.side == PatternSide::Reactant &&
                    mut.molecule.patternIndex == patIdx) {
                    return false;
                }
                break;
            case MutationKind::AddMolecule:
                break;
        }
    }
    if (siteMappings != nullptr) {
        std::set<PatternMoleculeRef, MoleculeRefLess> addedProdMols;
        for (const auto& mut : direction.mutations) {
            if (mut.kind == MutationKind::AddMolecule &&
                mut.molecule.side == PatternSide::Product) {
                addedProdMols.insert(mut.molecule);
            }
        }
        if (!addedProdMols.empty()) {
            for (const auto& [_, endpoints] :
                 patternBondGroups(direction.productPatterns, PatternSide::Product)) {
                if (endpoints.size() != 2) continue;
                const bool aAdded = addedProdMols.count(PatternMoleculeRef{
                    PatternSide::Product, endpoints[0].ref.patternIndex,
                    endpoints[0].ref.moleculeIndex}) != 0;
                const bool bAdded = addedProdMols.count(PatternMoleculeRef{
                    PatternSide::Product, endpoints[1].ref.patternIndex,
                    endpoints[1].ref.moleculeIndex}) != 0;
                if (aAdded == bAdded) continue;
                const auto& existingProd = aAdded ? endpoints[1].ref : endpoints[0].ref;
                const auto sit = siteMappings->find(existingProd);
                if (sit != siteMappings->end() &&
                    sit->second.side == PatternSide::Reactant &&
                    sit->second.patternIndex == patIdx) {
                    return false;
                }
            }
        }
    }
    std::optional<std::size_t> targetProdPat;
    std::size_t mappedCount = 0;
    for (const auto& [prodRef, reactRef] : moleculeMappings) {
        if (reactRef.patternIndex != patIdx) continue;
        if (prodRef.patternIndex >= direction.productPatterns.size() ||
            reactRef.moleculeIndex >= reactPat.molecules().size()) {
            return false;
        }
        const auto& prodPat = direction.productPatterns[prodRef.patternIndex];
        if (prodRef.moleculeIndex >= prodPat.molecules().size()) return false;
        if (!prodPat.compartmentIsPrefix() || prodPat.compartment().empty() ||
            prodPat.compartment() == reactPat.compartment()) {
            return false;
        }
        if (targetProdPat.has_value() && *targetProdPat != prodRef.patternIndex) {
            return false;
        }
        targetProdPat = prodRef.patternIndex;
        const auto& reactMol = reactPat.molecules()[reactRef.moleculeIndex];
        const auto& prodMol = prodPat.molecules()[prodRef.moleculeIndex];
        if (!reactMol.compartment.empty() || !prodMol.compartment.empty()) {
            return false;
        }
        ++mappedCount;
    }
    return targetProdPat.has_value() && mappedCount == reactPat.molecules().size();
}

double withinPatternSymmetryFactor(
    const CompiledModel& model,
    const CompiledRule& rule,
    const CompiledRuleDirection& direction,
    const MoleculeMap& moleculeMappings,
    const SiteMap& siteMappings,
    const std::set<PatternSiteRef>& reactionCenter,
    const std::optional<std::pair<PatternSiteRef, PatternSiteRef>>& symmetricIntraBond,
    bool symmetricExpanded,
    std::vector<double>* perReactantWithinSym = nullptr) {
    if (perReactantWithinSym != nullptr) {
        perReactantWithinSym->assign(direction.reactantPatterns.size(), 1.0);
    }
    const bool ruleMatchOnce = hasModifier(rule, ModifierKind::MatchOnce);

    // Collect product bonds involving newly created molecules so any existing
    // reactant site bonded to an added product molecule is distinguished.
    std::set<PatternMoleculeRef, MoleculeRefLess> addedProductMols;
    for (const auto& mut : direction.mutations) {
        if (mut.kind == MutationKind::AddMolecule &&
            mut.molecule.side == PatternSide::Product) {
            addedProductMols.insert(mut.molecule);
        }
    }
    std::map<PatternSiteRef, std::vector<PatternSiteRef>> addedBondTargets;
    if (!addedProductMols.empty()) {
        for (const auto& [group, endpoints] :
             patternBondGroups(direction.productPatterns, PatternSide::Product)) {
            (void)group;
            if (endpoints.size() != 2) continue;
            const bool aAdded = addedProductMols.count(PatternMoleculeRef{
                PatternSide::Product, endpoints[0].ref.patternIndex, endpoints[0].ref.moleculeIndex}) != 0;
            const bool bAdded = addedProductMols.count(PatternMoleculeRef{
                PatternSide::Product, endpoints[1].ref.patternIndex, endpoints[1].ref.moleculeIndex}) != 0;
            if (aAdded == bAdded) continue;
            const auto& existingProd = aAdded ? endpoints[1].ref : endpoints[0].ref;
            const auto& addedProd = aAdded ? endpoints[0].ref : endpoints[1].ref;
            const auto sit = siteMappings.find(existingProd);
            if (sit != siteMappings.end() && sit->second.side == PatternSide::Reactant) {
                addedBondTargets[sit->second].push_back(addedProd);
            }
        }
        for (auto& [_, targets] : addedBondTargets) {
            std::sort(targets.begin(), targets.end());
        }
    }

    // Invert moleculeMappings (Product -> Reactant) to Reactant -> Product.
    std::map<PatternMoleculeRef, PatternMoleculeRef, MoleculeRefLess> reactantToProduct;
    for (const auto& [prodRef, reactRef] : moleculeMappings) {
        reactantToProduct[reactRef] = prodRef;
    }

    // Product filters (include_products / exclude_products) filter individual
    // matched embeddings dynamically without altering reaction-center symmetry
    // (matching BNG2.pl, NetworkGenerator, and NFnext).

    const auto isWholeSpeciesDeleted = [&](std::size_t patIdx) {
        if (direction.productPatterns.empty() && direction.mutations.empty()) {
            return !hasModifier(rule, ModifierKind::DeleteMolecules);
        }
        return std::find(direction.wholeSpeciesDeletions.begin(),
                         direction.wholeSpeciesDeletions.end(), patIdx) !=
               direction.wholeSpeciesDeletions.end();
    };

    double factor = 1.0;
    for (std::size_t p = 0; p < direction.reactantPatterns.size(); ++p) {
        if (isWholeSpeciesDeleted(p)) continue;
        if (direction.isReactantMatchOnce(p, ruleMatchOnce)) continue;
        if (isPureSpeciesLevelPrefixTransport(model, direction, moleculeMappings, &siteMappings, p)) {
            continue;
        }
        const auto& pattern = direction.reactantPatterns[p];
        const auto& mols = pattern.molecules();
        const std::size_t nMols = mols.size();
        if (nMols == 0 || nMols > 12) continue;
        if (nMols == 1 && !symmetricExpanded) continue;

        struct SitePos { std::size_t mol = 0; std::size_t site = 0; };
        using EdgeTarget = std::pair<std::size_t, std::size_t>;

        // Per-molecule invariants: deletion, move destination, local scope tags.
        std::vector<bool> molDeleted(nMols, false);
        std::vector<std::string> molMoveDest(nMols);
        std::vector<std::vector<std::string>> molScopes(nMols);
        bool patternHasActivity = false;

        for (std::size_t m = 0; m < nMols; ++m) {
            const PatternMoleculeRef rRef{PatternSide::Reactant, p, m};
            const auto pit = reactantToProduct.find(rRef);
            if (pit != reactantToProduct.end()) {
                const auto* prodMol = referencedMolecule(direction, pit->second);
                const auto* prodPat = referencedPattern(direction, PatternSide::Product, pit->second.patternIndex);
                if (prodMol != nullptr && prodPat != nullptr) {
                    const auto dst = compartmentName(model, *prodPat, *prodMol);
                    const auto src = compartmentName(model, pattern, mols[m]);
                    if (!dst.empty() && dst != src) {
                        molMoveDest[m] = dst;
                        patternHasActivity = true;
                    }
                }
            }
        }
        for (const auto& scope : direction.localScopes) {
            if (scope.side == PatternSide::Reactant && scope.patternIndex == p) {
                patternHasActivity = true;
                if (scope.moleculeOccurrence.has_value() && *scope.moleculeOccurrence < nMols) {
                    molScopes[*scope.moleculeOccurrence].push_back(scope.name);
                }
            }
        }
        for (auto& sc : molScopes) std::sort(sc.begin(), sc.end());

        // Per-site invariants: ChangeState, external bond partners, product bonds to added molecules.
        std::map<EdgeTarget, std::string> stateEdits;
        std::map<EdgeTarget, std::vector<std::tuple<int, std::size_t, std::size_t, std::size_t>>> extBondMuts;
        std::vector<std::vector<std::vector<SitePos>>> addBondAdj(nMols);
        std::vector<std::vector<std::vector<SitePos>>> delBondAdj(nMols);
        for (std::size_t m = 0; m < nMols; ++m) {
            addBondAdj[m].resize(mols[m].sites.size());
            delBondAdj[m].resize(mols[m].sites.size());
        }
        for (const auto& mut : direction.mutations) {
            if (mut.kind == MutationKind::DeleteMolecule &&
                mut.molecule.side == PatternSide::Reactant &&
                mut.molecule.patternIndex == p &&
                mut.molecule.moleculeIndex < nMols) {
                molDeleted[mut.molecule.moleculeIndex] = true;
                patternHasActivity = true;
            } else if (mut.kind == MutationKind::ChangeState &&
                       mut.source.side == PatternSide::Reactant &&
                       mut.source.patternIndex == p &&
                       mut.source.moleculeIndex < nMols) {
                stateEdits[{mut.source.moleculeIndex, mut.source.siteIndex}] = mut.newState;
                patternHasActivity = true;
            } else if (mut.kind == MutationKind::AddBond || mut.kind == MutationKind::DeleteBond) {
                const bool srcIn = mut.source.side == PatternSide::Reactant &&
                                   mut.source.patternIndex == p &&
                                   mut.source.moleculeIndex < nMols;
                const bool dstIn = mut.partner.side == PatternSide::Reactant &&
                                   mut.partner.patternIndex == p &&
                                   mut.partner.moleculeIndex < nMols;
                if (srcIn && dstIn) {
                    patternHasActivity = true;
                    auto& mutAdj = (mut.kind == MutationKind::AddBond) ? addBondAdj : delBondAdj;
                    if (mut.source.siteIndex < mutAdj[mut.source.moleculeIndex].size() &&
                        mut.partner.siteIndex < mutAdj[mut.partner.moleculeIndex].size()) {
                        mutAdj[mut.source.moleculeIndex][mut.source.siteIndex].push_back(
                            {mut.partner.moleculeIndex, mut.partner.siteIndex});
                        mutAdj[mut.partner.moleculeIndex][mut.partner.siteIndex].push_back(
                            {mut.source.moleculeIndex, mut.source.siteIndex});
                    }
                } else if (srcIn) {
                    patternHasActivity = true;
                    extBondMuts[{mut.source.moleculeIndex, mut.source.siteIndex}].emplace_back(
                        static_cast<int>(mut.kind), mut.partner.patternIndex,
                        mut.partner.moleculeIndex, mut.partner.siteIndex);
                } else if (dstIn) {
                    patternHasActivity = true;
                    extBondMuts[{mut.partner.moleculeIndex, mut.partner.siteIndex}].emplace_back(
                        static_cast<int>(mut.kind), mut.source.patternIndex,
                        mut.source.moleculeIndex, mut.source.siteIndex);
                }
            }
        }
        for (const auto& [ref, _] : addedBondTargets) {
            if (ref.patternIndex == p) patternHasActivity = true;
        }
        // Pure-context reactant patterns are counted once per complex (contextCountsPerComplex).
        if (!patternHasActivity) continue;
        for (auto& [_, v] : extBondMuts) std::sort(v.begin(), v.end());

        // Build exact existing bond adjacency within pattern p.
        std::map<std::uint64_t, std::vector<SitePos>> bondGroups;
        for (std::size_t m = 0; m < nMols; ++m) {
            for (std::size_t s = 0; s < mols[m].sites.size(); ++s) {
                const auto& site = mols[m].sites[s];
                if (!site.bondConstraints.empty()) {
                    for (const auto& bc : site.bondConstraints) {
                        if (bc.kind == BondConstraintKind::Exact && bc.group.value != 0) {
                            bondGroups[bc.group.value].push_back({m, s});
                        }
                    }
                } else if (site.bondKind == BondConstraintKind::Exact && site.bondGroup.value != 0) {
                    bondGroups[site.bondGroup.value].push_back({m, s});
                }
            }
        }
        std::vector<std::vector<std::vector<SitePos>>> adj(nMols);
        for (std::size_t m = 0; m < nMols; ++m) adj[m].resize(mols[m].sites.size());
        for (const auto& [group, endpoints] : bondGroups) {
            (void)group;
            if (endpoints.size() == 2) {
                adj[endpoints[0].mol][endpoints[0].site].push_back(endpoints[1]);
                adj[endpoints[1].mol][endpoints[1].site].push_back(endpoints[0]);
            }
        }

        // Find connected component roots (matching lowerPatternToNFsim root selection).
        std::vector<std::size_t> compRoots;
        std::vector<bool> visited(nMols, false);
        for (std::size_t m = 0; m < nMols; ++m) {
            if (visited[m]) continue;
            compRoots.push_back(m);
            std::vector<std::size_t> q{m};
            visited[m] = true;
            for (std::size_t h = 0; h < q.size(); ++h) {
                const std::size_t cur = q[h];
                for (std::size_t s = 0; s < adj[cur].size(); ++s) {
                    for (const auto& nb : adj[cur][s]) {
                        if (!visited[nb.mol]) {
                            visited[nb.mol] = true;
                            q.push_back(nb.mol);
                        }
                    }
                }
            }
        }

        // Collect reaction-center sites within pattern p (needed when symmetricExpanded).
        std::vector<EdgeTarget> localRcSites;
        const bool hasIntraBond =
            symmetricExpanded && symmetricIntraBond.has_value() &&
            symmetricIntraBond->first.side == PatternSide::Reactant &&
            symmetricIntraBond->first.patternIndex == p;
        if (symmetricExpanded) {
            for (const auto& ref : reactionCenter) {
                if (ref.side == PatternSide::Reactant && ref.patternIndex == p) {
                    if (hasIntraBond &&
                        (ref == symmetricIntraBond->first || ref == symmetricIntraBond->second)) {
                        continue;
                    }
                    localRcSites.emplace_back(ref.moleculeIndex, ref.siteIndex);
                }
            }
        }

        auto molCompatible = [&](std::size_t u, std::size_t v) -> bool {
            const auto& mu = mols[u];
            const auto& mv = mols[v];
            return mu.moleculeTypeId == mv.moleculeTypeId &&
                   mu.moleculeType == mv.moleculeType &&
                   mu.compartment == mv.compartment &&
                   mu.compartmentId == mv.compartmentId &&
                   mu.sites.size() == mv.sites.size() &&
                   molDeleted[u] == molDeleted[v] &&
                   molMoveDest[u] == molMoveDest[v] &&
                   molScopes[u] == molScopes[v];
        };
        auto siteEdit = [&](std::size_t m, std::size_t s) -> std::string {
            auto it = stateEdits.find({m, s});
            return it == stateEdits.end() ? std::string() : it->second;
        };
        auto siteExtMuts = [&](std::size_t m, std::size_t s) {
            auto it = extBondMuts.find({m, s});
            static const std::vector<std::tuple<int, std::size_t, std::size_t, std::size_t>> empty;
            return it == extBondMuts.end() ? empty : it->second;
        };
        auto siteAddedTargets = [&](std::size_t m, std::size_t s) {
            auto it = addedBondTargets.find(PatternSiteRef{PatternSide::Reactant, p, m, s});
            static const std::vector<PatternSiteRef> empty;
            return it == addedBondTargets.end() ? empty : it->second;
        };
        auto siteCompatible = [&](std::size_t mu, std::size_t su, std::size_t mv, std::size_t sv) -> bool {
            const auto& a = mols[mu].sites[su];
            const auto& b = mols[mv].sites[sv];
            return a.componentName == b.componentName &&
                   a.stateConstraint == b.stateConstraint &&
                   a.bondKind == b.bondKind &&
                   adj[mu][su].size() == adj[mv][sv].size() &&
                   addBondAdj[mu][su].size() == addBondAdj[mv][sv].size() &&
                   delBondAdj[mu][su].size() == delBondAdj[mv][sv].size() &&
                   siteEdit(mu, su) == siteEdit(mv, sv) &&
                   siteExtMuts(mu, su) == siteExtMuts(mv, sv) &&
                   siteAddedTargets(mu, su) == siteAddedTargets(mv, sv);
        };

        auto checkEdgeList = [&](const std::vector<std::vector<std::vector<SitePos>>>& edgeAdj,
                                 const std::vector<std::size_t>& molPerm,
                                 const std::vector<std::vector<std::size_t>>& sitePerm,
                                 std::size_t m, std::size_t s, std::size_t tm, std::size_t ts) -> bool {
            for (const auto& nb : edgeAdj[m][s]) {
                if (nb.mol < m || (nb.mol == m && nb.site < s)) {
                    const std::size_t mappedNbMol = molPerm[nb.mol];
                    const std::size_t mappedNbSite = sitePerm[nb.mol][nb.site];
                    const auto& targetAdj = edgeAdj[tm][ts];
                    const bool found = std::any_of(
                        targetAdj.begin(), targetAdj.end(),
                        [&](const SitePos& pos) {
                            return pos.mol == mappedNbMol && pos.site == mappedNbSite;
                        });
                    if (!found) return false;
                }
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

        std::set<std::vector<std::size_t>> distinctSigs;
        constexpr std::size_t kMaxAutomorphisms = 4096;
        std::size_t totalAutsVisited = 0;

        std::function<void(std::size_t, std::size_t)> searchSites =
            [&](std::size_t m, std::size_t s) {
                if (totalAutsVisited >= kMaxAutomorphisms) return;
                while (m < nMols && s >= mols[m].sites.size()) {
                    ++m;
                    s = 0;
                }
                if (m == nMols) {
                    ++totalAutsVisited;
                    std::vector<std::size_t> sig;
                    sig.reserve(compRoots.size() + 2 * localRcSites.size() + (hasIntraBond ? 4 : 0));
                    for (const std::size_t root : compRoots) {
                        sig.push_back(molPerm[root]);
                    }
                    if (symmetricExpanded) {
                        if (hasIntraBond) {
                            const auto& refA = symmetricIntraBond->first;
                            const auto& refB = symmetricIntraBond->second;
                            EdgeTarget imgA{molPerm[refA.moleculeIndex], sitePerm[refA.moleculeIndex][refA.siteIndex]};
                            EdgeTarget imgB{molPerm[refB.moleculeIndex], sitePerm[refB.moleculeIndex][refB.siteIndex]};
                            if (imgB < imgA) std::swap(imgA, imgB);
                            sig.push_back(imgA.first);
                            sig.push_back(imgA.second);
                            sig.push_back(imgB.first);
                            sig.push_back(imgB.second);
                        }
                        for (const auto& [rm, rs] : localRcSites) {
                            sig.push_back(molPerm[rm]);
                            sig.push_back(sitePerm[rm][rs]);
                        }
                    }
                    distinctSigs.insert(std::move(sig));
                    return;
                }
                const std::size_t tm = molPerm[m];
                const std::size_t nSites = mols[m].sites.size();
                for (std::size_t ts = 0; ts < nSites; ++ts) {
                    if (siteUsed[tm][ts]) continue;
                    if (!siteCompatible(m, s, tm, ts)) continue;
                    if (!checkEdgeList(adj, molPerm, sitePerm, m, s, tm, ts)) continue;
                    if (!checkEdgeList(addBondAdj, molPerm, sitePerm, m, s, tm, ts)) continue;
                    if (!checkEdgeList(delBondAdj, molPerm, sitePerm, m, s, tm, ts)) continue;

                    siteUsed[tm][ts] = true;
                    sitePerm[m][s] = ts;
                    searchSites(m, s + 1);
                    sitePerm[m][s] = nSites;
                    siteUsed[tm][ts] = false;
                    if (totalAutsVisited >= kMaxAutomorphisms) return;
                }
            };

        std::function<void(std::size_t)> searchMols = [&](std::size_t m) {
            if (totalAutsVisited >= kMaxAutomorphisms) return;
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
                if (totalAutsVisited >= kMaxAutomorphisms) return;
            }
        };

        searchMols(0);
        if (distinctSigs.size() > 1) {
            const double pFactor = 1.0 / static_cast<double>(distinctSigs.size());
            factor *= pFactor;
            if (perReactantWithinSym != nullptr && p < perReactantWithinSym->size()) {
                (*perReactantWithinSym)[p] = pFactor;
            }
        }
    }
    return factor;
}

bool buildExpandedCompiledReactants(
    const CompiledRuleDirection& direction,
    NFcore::System& system,
    const std::set<PatternSiteRef>& reactionCenter,
    const std::optional<std::pair<PatternSiteRef, PatternSiteRef>>& symmetricIntraBond,
    int& suggestedTraversalLimit,
    std::vector<ExpandedCompiledReactantPattern>& expandedPatterns,
    bool& hasDisjointSets,
    std::string& diagnostic) {
    expandedPatterns.clear();
    expandedPatterns.reserve(direction.reactantPatterns.size());
    hasDisjointSets = false;
    for (std::size_t patternIndex = 0;
         patternIndex < direction.reactantPatterns.size(); ++patternIndex) {
        std::set<std::pair<std::size_t, std::size_t>> localReactionCenter;
        for (const auto& ref : reactionCenter) {
            if (ref.side == PatternSide::Reactant && ref.patternIndex == patternIndex) {
                localReactionCenter.emplace(ref.moleculeIndex, ref.siteIndex);
            }
        }

        ExpandedCompiledReactantPattern expanded;
        bool disjoint = false;
        if (!NFcore2::lowerPatternToNFsimPermutations(
                direction.reactantPatterns[patternIndex], system,
                localReactionCenter, expanded.builds, expanded.assignments,
                disjoint, suggestedTraversalLimit, diagnostic,
                /*applyPrefixCompartmentToMolecules=*/true,
                /*expandConcreteOnly=*/true) ||
            expanded.builds.empty() ||
            expanded.builds.size() != expanded.assignments.size()) {
            if (diagnostic.empty()) diagnostic = "invalid symmetric reactant pattern";
            return false;
        }
        hasDisjointSets = hasDisjointSets || disjoint;

        // Context-only symmetric sites constrain matching but do not identify a
        // distinct reaction class.  Keep one build for every unique assignment
        // of reaction-center sites, canonicalizing unordered intra-molecule
        // self-bond pairs (L2-07-02 / L2-01-09) so {b1,b2} is not double-counted.
        std::set<std::vector<std::string>> seen;
        std::vector<std::vector<NFcore::TemplateMolecule*>> uniqueBuilds;
        std::vector<NFcore2::RuntimeComponentNames> uniqueAssignments;
        const bool hasIntraBond =
            symmetricIntraBond.has_value() &&
            symmetricIntraBond->first.patternIndex == patternIndex;
        for (std::size_t buildIndex = 0;
             buildIndex < expanded.builds.size(); ++buildIndex) {
            std::vector<std::string> key;
            if (hasIntraBond) {
                const auto& refA = symmetricIntraBond->first;
                const auto& refB = symmetricIntraBond->second;
                if (refA.moleculeIndex >= expanded.assignments[buildIndex].size() ||
                    refA.siteIndex >= expanded.assignments[buildIndex][refA.moleculeIndex].size() ||
                    refB.moleculeIndex >= expanded.assignments[buildIndex].size() ||
                    refB.siteIndex >= expanded.assignments[buildIndex][refB.moleculeIndex].size()) {
                    diagnostic = "reaction-center site is outside symmetric assignment";
                    return false;
                }
                std::string nameA = expanded.assignments[buildIndex][refA.moleculeIndex][refA.siteIndex];
                std::string nameB = expanded.assignments[buildIndex][refB.moleculeIndex][refB.siteIndex];
                if (nameB < nameA) std::swap(nameA, nameB);
                key.push_back(std::move(nameA));
                key.push_back(std::move(nameB));
            }
            for (const auto& ref : reactionCenter) {
                if (ref.side != PatternSide::Reactant ||
                    ref.patternIndex != patternIndex) continue;
                if (hasIntraBond &&
                    (ref == symmetricIntraBond->first || ref == symmetricIntraBond->second)) {
                    continue;
                }
                if (ref.moleculeIndex >= expanded.assignments[buildIndex].size() ||
                    ref.siteIndex >=
                        expanded.assignments[buildIndex][ref.moleculeIndex].size()) {
                    diagnostic = "reaction-center site is outside symmetric assignment";
                    return false;
                }
                key.push_back(
                    expanded.assignments[buildIndex][ref.moleculeIndex][ref.siteIndex]);
            }
            if (!seen.insert(key).second) {
                // TemplateMolecules are owned by MoleculeType::allTemplates and freed in ~MoleculeType().
                continue;
            }
            uniqueBuilds.push_back(std::move(expanded.builds[buildIndex]));
            uniqueAssignments.push_back(std::move(expanded.assignments[buildIndex]));
        }
        expanded.builds = std::move(uniqueBuilds);
        expanded.assignments = std::move(uniqueAssignments);
        expandedPatterns.push_back(std::move(expanded));
    }
    return !expandedPatterns.empty();
}

bool configureCompiledReactionDelay(
    const CompiledModel& model,
    const CompiledRule& rule,
    const CompiledRuleDirection& direction,
    NFcore::ReactionClass* reaction,
    NFcore::TransformationSet* transformations,
    NFcore::System& system,
    std::string& diagnostic,
    bool& semanticRejection) {
    if (!rule.resolvedDelayExpression().has_value()) {
        return true;
    }
    double delayVal = 0.0;
    std::unordered_map<std::string, bng::compile::ResolvedExpression> delayHelperFuncs;
    if (!NFinput::evaluateConstantNonNegativeDelay(
            model, *rule.resolvedDelayExpression(), delayVal, diagnostic, &delayHelperFuncs)) {
        semanticRejection = true;
        return false;
    }
    if (delayVal <= 0.0) {
        return true;
    }
    auto hasPopulationPattern = [&](const std::vector<bng::compile::Pattern>& patterns) {
        for (const auto& pat : patterns) {
            for (const auto& mol : pat.molecules()) {
                if (mol.moleculeTypeId.has_value()) {
                    const auto* mt = model.moleculeType(*mol.moleculeTypeId);
                    if (mt != nullptr && mt->population) return true;
                }
            }
        }
        return false;
    };
    if (hasPopulationPattern(direction.reactantPatterns) ||
        hasPopulationPattern(direction.productPatterns)) {
        diagnostic = "NFsim does not support delayed reactions (delay=tau) involving population species";
        semanticRejection = true;
        return false;
    }
    NFcore::System::DelayedRxnKind kind = NFcore::System::DelayedRxnKind::None;
    if (rule.isNonConsuming()) {
        if (transformations->hasReactantMutations()) {
            diagnostic = "NFsim does not support NonConsuming delayed rules that mutate or delete reactants";
            semanticRejection = true;
            return false;
        }
        kind = NFcore::System::DelayedRxnKind::NonConsumingSynthesis;
    } else if (reaction->getNumOfReactants() == 0) {
        kind = NFcore::System::DelayedRxnKind::Synthesis;
    } else if (transformations->isPureDegradation()) {
        kind = NFcore::System::DelayedRxnKind::ConsumingDegradation;
    } else {
        kind = NFcore::System::DelayedRxnKind::ConsumingTransform;
        system.setUsingComplex(true);
    }
    reaction->setDelay(
        delayVal, kind, *rule.resolvedDelayExpression(), std::move(delayHelperFuncs));
    system.setHasDelayedRules(true);
    return true;
}

SymmetricCompiledExpansionResult addSymmetricCompiledDirection(
    const CompiledModel& model,
    const CompiledRule& rule,
    const CompiledRuleDirection& direction,
    bool reverse,
    NFcore::System& system,
    bool blockSameComplexBinding,
    bool verbose,
    int& suggestedTraversalLimit,
    const std::filesystem::path& sourcePath,
    std::size_t rateOrdinal,
    std::string& diagnostic,
    bool& semanticRejection) {
    if (direction.reactantPatterns.empty() ||
        !direction.rateLaw.has_value() ||
        !hasOnlySymmetricPermutationModifiers(rule)) {
        return SymmetricCompiledExpansionResult::NotApplicable;
    }
    const auto rateKind = direction.rateLaw->kind;
    if (rateKind != bng::compile::RateLawKind::Expression &&
        rateKind != bng::compile::RateLawKind::Saturation &&
        rateKind != bng::compile::RateLawKind::MichaelisMenten &&
        rateKind != bng::compile::RateLawKind::Hill &&
        rateKind != bng::compile::RateLawKind::FunctionProduct) {
        return SymmetricCompiledExpansionResult::NotApplicable;
    }

    MoleculeMap moleculeMappings;
    SiteMap siteMappings;
    directionMappings(rule, reverse, moleculeMappings, siteMappings);

    const bool removeIndividualMolecules = hasModifier(rule, ModifierKind::DeleteMolecules);
    const auto wholeSpeciesDeletion = [&](std::size_t patternIndex) {
        return std::find(direction.wholeSpeciesDeletions.begin(),
                         direction.wholeSpeciesDeletions.end(), patternIndex) !=
               direction.wholeSpeciesDeletions.end();
    };

    std::vector<const bng::compile::MutationSignature*> stateMutations;
    std::vector<const bng::compile::MutationSignature*> bondMutations;
    std::vector<const bng::compile::MutationSignature*> deleteMutations;
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind == MutationKind::DeleteMolecule) {
            deleteMutations.push_back(&mutation);
        } else if (mutation.kind == MutationKind::AddMolecule) {
            return SymmetricCompiledExpansionResult::NotApplicable;
        } else if (mutation.kind == MutationKind::ChangeState) {
            stateMutations.push_back(&mutation);
        } else if (mutation.kind == MutationKind::AddBond ||
                   mutation.kind == MutationKind::DeleteBond) {
            bondMutations.push_back(&mutation);
        } else {
            return SymmetricCompiledExpansionResult::NotApplicable;
        }
    }

    std::set<PatternSiteRef> reactionCenter;
    std::optional<std::pair<PatternSiteRef, PatternSiteRef>> symmetricIntraBond;
    const bng::compile::MutationSignature* singleBondMutation = nullptr;
    for (const bng::compile::MutationSignature* mutation : stateMutations) {
        if (mutation->source.side != PatternSide::Reactant) {
            return SymmetricCompiledExpansionResult::NotApplicable;
        }
        reactionCenter.insert(mutation->source);
    }
    for (const bng::compile::MutationSignature* mutation : bondMutations) {
        if (mutation->source.side != PatternSide::Reactant ||
            mutation->partner.side != PatternSide::Reactant) {
            return SymmetricCompiledExpansionResult::NotApplicable;
        }
        reactionCenter.insert(mutation->source);
        reactionCenter.insert(mutation->partner);
    }
    if (bondMutations.size() == 1) {
        singleBondMutation = bondMutations.front();
        if (sitesSymmetricForIntraBond(direction, singleBondMutation->source, singleBondMutation->partner)) {
            symmetricIntraBond = std::make_pair(singleBondMutation->source, singleBondMutation->partner);
        }
    }
    if (reactionCenter.empty()) return SymmetricCompiledExpansionResult::NotApplicable;

    bool hasSymmetricCenter = false;
    for (const auto& ref : reactionCenter) {
        const auto* site = referencedSite(direction, ref);
        if (site == nullptr || !site->componentType.has_value()) {
            diagnostic = "reaction-center site has no resolved component";
            return SymmetricCompiledExpansionResult::Error;
        }
        if (isSymmetricComponent(model, *site->componentType)) {
            hasSymmetricCenter = true;
        }
    }
    if (!hasSymmetricCenter) return SymmetricCompiledExpansionResult::NotApplicable;

    std::vector<ExpandedCompiledReactantPattern> expandedPatterns;
    bool hasDisjointSets = false;
    if (!buildExpandedCompiledReactants(
            direction, system, reactionCenter, symmetricIntraBond,
            suggestedTraversalLimit, expandedPatterns, hasDisjointSets, diagnostic)) {
        return SymmetricCompiledExpansionResult::Error;
    }

    // Compute exact reaction-center symmetry factor across cross-reactant and
    // within-pattern automorphisms (L2-07-01, NF-3).
    double orbitSymmetryFactor = 1.0;
    std::vector<double> withinPerReactant;
    if (!hasModifier(rule, ModifierKind::TotalRate)) {
        orbitSymmetryFactor *= direction.wholeReactantPermutationFactor(/*reactionCenterOnly=*/true);
        orbitSymmetryFactor *= withinPatternSymmetryFactor(
            model, rule, direction, moleculeMappings, siteMappings,
            reactionCenter, symmetricIntraBond, /*symmetricExpanded=*/true,
            &withinPerReactant);
    }

    const std::map<PatternMoleculeRef, std::size_t, MoleculeRefLess> emptyAdded;
    std::vector<std::size_t> selected(expandedPatterns.size(), 0);
    std::vector<std::pair<NFcore::ReactionClass*, std::vector<std::size_t>>> createdReactions;
    std::size_t reactionOrdinal = 0;
    std::function<bool(std::size_t)> addCombination = [&](std::size_t patternIndex) {
        if (patternIndex < expandedPatterns.size()) {
            for (std::size_t buildIndex = 0;
                 buildIndex < expandedPatterns[patternIndex].builds.size(); ++buildIndex) {
                selected[patternIndex] = buildIndex;
                if (!addCombination(patternIndex + 1)) return false;
            }
            return true;
        }

        std::vector<std::vector<NFcore::TemplateMolecule*>> templates;
        std::vector<NFcore::TemplateMolecule*> roots;
        templates.reserve(expandedPatterns.size());
        roots.reserve(expandedPatterns.size());
        for (std::size_t index = 0; index < expandedPatterns.size(); ++index) {
            const auto& build = expandedPatterns[index].builds[selected[index]];
            if (build.empty()) {
                diagnostic = "symmetric reactant pattern produced no template";
                return false;
            }
            roots.push_back(build.front());
            templates.push_back(build);
        }
        auto* transformations = new NFcore::TransformationSet(roots);
        bool localDisjointSets = hasDisjointSets;
        transformations->setComplexBookkeeping(
            blockSameComplexBinding || localDisjointSets);
        transformations->setNumProductPatterns(
            static_cast<unsigned int>(direction.productPatterns.size()));
        if (!hasModifier(rule, ModifierKind::TotalRate)) {
            // Always set explicit symmetry_factor (including 1.0) so NFsim's legacy
            // hasSymBindingTransform()/hasSymUnbindingTransform() heuristic cannot
            // override the compiler's exact symmetry calculation.
            transformations->setSymmetryFactor(orbitSymmetryFactor);
            transformations->setWithinPatternSymmetryFactors(withinPerReactant);
        }

        if (!addFilters(direction, system, *transformations, roots, templates,
                        moleculeMappings, emptyAdded, localDisjointSets,
                        suggestedTraversalLimit, diagnostic)) {
            if (diagnostic == "__BNG_STATIC_PRODUCT_FILTER_REJECT__") {
                diagnostic.clear();
                delete transformations;
                return true;
            }
            delete transformations;
            return false;
        }
        transformations->setComplexBookkeeping(
            blockSameComplexBinding || localDisjointSets);

        if (blockSameComplexBinding &&
            !registerProductMolecularity(direction, moleculeMappings, templates, *transformations)) {
            diagnostic = "could not register product molecularity constraints";
            delete transformations;
            return false;
        }

        // Compartment transport (including MoveConnected) on symmetric rules (L2-07-12).
        for (const auto& [productRef, reactantRef] : moleculeMappings) {
            const auto* productMolecule = referencedMolecule(direction, productRef);
            const auto* reactantMolecule = referencedMolecule(direction, reactantRef);
            const auto* productPattern = referencedPattern(direction, PatternSide::Product, productRef.patternIndex);
            const auto* reactantPattern = referencedPattern(direction, PatternSide::Reactant, reactantRef.patternIndex);
            if (productMolecule == nullptr || reactantMolecule == nullptr ||
                productPattern == nullptr || reactantPattern == nullptr) {
                diagnostic = "molecule mapping is outside the compiled direction";
                delete transformations;
                return false;
            }
            const auto destinationName = compartmentName(model, *productPattern, *productMolecule);
            const auto sourceName = compartmentName(model, *reactantPattern, *reactantMolecule);
            if (destinationName.empty() || destinationName == sourceName) continue;
            auto* destination = resolveCompartment(system, destinationName, diagnostic);
            if (destination == nullptr) { delete transformations; return false; }
            auto* sourceComp = sourceName.empty() ? nullptr : system.getCompartment(sourceName);
            if (shouldSkipPrefixBindingMove(
                    model, direction, moleculeMappings, productRef,
                    *productPattern, *productMolecule, sourceComp, destination)) {
                continue;
            }
            NFcore::TemplateMolecule* target = nullptr;
            const bool speciesLevelMove =
                productPattern->compartmentIsPrefix() &&
                reactantPattern->compartmentIsPrefix() &&
                !productPattern->compartment().empty() &&
                !reactantPattern->compartment().empty() &&
                productPattern->compartment() != reactantPattern->compartment() &&
                productMolecule->compartment.empty();
            const bool moveConnected =
                hasModifier(rule, ModifierKind::MoveConnected) || speciesLevelMove;
            if (!templateForRef(reactantRef, templates, target, diagnostic) ||
                !transformations->addMoveTransform(target, destination, moveConnected, speciesLevelMove)) {
                if (diagnostic.empty()) diagnostic = "could not lower compartment transport";
                delete transformations;
                return false;
            }
            system.setUsingComplex(true);
        }

        const auto runtimeComponent = [&](const PatternSiteRef& ref,
                                          NFcore::TemplateMolecule*& molecule,
                                          std::string& component) {
            if (ref.side != PatternSide::Reactant ||
                ref.patternIndex >= expandedPatterns.size()) {
                diagnostic = "reaction-center endpoint is outside expanded reactants";
                return false;
            }
            const auto& expanded = expandedPatterns[ref.patternIndex];
            const auto buildIndex = selected[ref.patternIndex];
            if (ref.moleculeIndex >= expanded.builds[buildIndex].size() ||
                ref.moleculeIndex >= expanded.assignments[buildIndex].size() ||
                ref.siteIndex >=
                    expanded.assignments[buildIndex][ref.moleculeIndex].size()) {
                diagnostic = "reaction-center endpoint is outside symmetric assignment";
                return false;
            }
            molecule = expanded.builds[buildIndex][ref.moleculeIndex];
            component = expanded.assignments[buildIndex][ref.moleculeIndex][ref.siteIndex];
            return molecule != nullptr && !component.empty();
        };

        bool applied = true;
        for (const bng::compile::MutationSignature* mutation : stateMutations) {
            NFcore::TemplateMolecule* target = nullptr;
            std::string component;
            if (!runtimeComponent(mutation->source, target, component)) {
                applied = false;
                break;
            }
            try {
                if (mutation->newState == "PLUS") {
                    applied = transformations->addIncrementStateTransform(
                        target, component);
                } else if (mutation->newState == "MINUS") {
                    applied = transformations->addDecrementStateTransform(
                        target, component);
                } else {
                    applied = transformations->addStateChangeTransform(
                        target, component, mutation->newState);
                }
            } catch (const std::exception& error) {
                diagnostic = error.what();
                applied = false;
            }
            if (!applied) break;
        }
        // Emit DeleteBond mutations before AddBond mutations so bond swaps and
        // symmetric-site reconnections always release old bonds before binding.
        for (int pass = 0; pass < 2 && applied; ++pass) {
            const MutationKind wantedKind =
                (pass == 0) ? MutationKind::DeleteBond : MutationKind::AddBond;
            for (const bng::compile::MutationSignature* bondMutation : bondMutations) {
                if (!applied) break;
                if (bondMutation->kind != wantedKind) continue;
                NFcore::TemplateMolecule* lhs = nullptr;
                NFcore::TemplateMolecule* rhs = nullptr;
                std::string lhsName, rhsName;
                if (bondMutation->kind == MutationKind::DeleteBond &&
                    (wholeSpeciesDeletion(bondMutation->source.patternIndex) ||
                     wholeSpeciesDeletion(bondMutation->partner.patternIndex))) {
                    continue;
                }
                if (!runtimeComponent(bondMutation->source, lhs, lhsName) ||
                    !runtimeComponent(bondMutation->partner, rhs, rhsName)) {
                    applied = false;
                    break;
                }
                try {
                    const auto [separates, staysConnected] =
                        unbindingProductRelation(moleculeMappings, bondMutation->source, bondMutation->partner);
                    applied = bondMutation->kind == MutationKind::AddBond
                        ? transformations->addBindingTransform(
                              lhs, lhsName, rhs, rhsName)
                        : transformations->addUnbindingTransform(
                              lhs, lhsName, rhs, rhsName, separates, staysConnected);
                } catch (const std::exception& error) {
                    diagnostic = error.what();
                    applied = false;
                }
            }
        }
        if (applied && !deleteMutations.empty()) {
            std::vector<bool> deletedPattern(templates.size(), false);
            for (const bng::compile::MutationSignature* mutation : deleteMutations) {
                NFcore::TemplateMolecule* target = nullptr;
                if (!templateForRef(mutation->molecule, templates, target, diagnostic)) {
                    applied = false;
                    break;
                }
                const auto pIdx = mutation->molecule.patternIndex;
                const bool wholeSpecies = wholeSpeciesDeletion(pIdx);
                if (wholeSpecies && deletedPattern.at(pIdx)) continue;
                if (wholeSpecies) deletedPattern.at(pIdx) = true;
                const bool ok = target->getMoleculeType()->isPopulationType()
                    ? transformations->addDecrementPopulation(target)
                    : transformations->addDeleteMolecule(
                        target,
                        (removeIndividualMolecules && !wholeSpecies)
                            ? NFcore::TransformationFactory::DELETE_MOLECULES
                            : NFcore::TransformationFactory::COMPLETE_SPECIES_REMOVAL);
                if (!ok) {
                    applied = false;
                    break;
                }
            }
        }
        if (!applied) {
            if (diagnostic.empty()) diagnostic = "could not add symmetric reaction-center transformation";
            delete transformations;
            return false;
        }

        const auto reactionName = rule.name() +
            (reverse ? "_reverse_sym" : "_sym") +
            std::to_string(reactionOrdinal + 1);
        auto* reaction = makeReactionForRate(
            model, rule, direction, reverse, reactionName, transformations, roots, templates,
            system, sourcePath, rateOrdinal, diagnostic, semanticRejection);
        if (reaction == nullptr) {
            delete transformations;
            return false;
        }
        reaction->setTotalRateFlag(hasModifier(rule, ModifierKind::TotalRate));
        const bool ruleMatchOnce = hasModifier(rule, ModifierKind::MatchOnce);
        for (std::size_t index = 0; index < roots.size(); ++index) {
            if (direction.isReactantMatchOnce(index, ruleMatchOnce) ||
                isPureSpeciesLevelPrefixTransport(
                    model, direction, moleculeMappings, nullptr, index)) {
                reaction->setMatchOnce(static_cast<unsigned int>(index), true);
            }
        }
        if (!roots.empty() && direction.rateLaw.has_value() &&
            !direction.rateLaw->unit.has_value() &&
            !hasModifier(rule, ModifierKind::TotalRate) &&
            direction.reactantPatterns.size() > 1 &&
            !model.compartments().empty()) {
            if (directionNeedsDynamicCompartmentVolume(model, direction, system)) {
                if (reaction->getRxnType() == NFcore::ReactionClass::BASIC_RXN &&
                    !reaction->isNonlinearRateLaw() &&
                    direction.reactantPatterns.size() == 2) {
                    reaction->setDynamicCompartmentVolumeScaling(true);
                    system.setUsingComplex(true);
                } else {
                    diagnostic = "NFcore dynamic compartment volume scaling requires a bimolecular basic reaction";
                    semanticRejection = true;
                    delete reaction;
                    return false;
                }
            } else {
                std::vector<NFcore::Compartment*> converted;
                if (!resolveReactantVolumeCompartments(model, direction, system, converted, diagnostic)) {
                    delete reaction;
                    return false;
                }
                reaction->setReactantVolumeCompartments(converted);
            }
        }
        if (!configureCompiledReactionDelay(
                model, rule, direction, reaction, transformations, system,
                diagnostic, semanticRejection)) {
            delete reaction;
            return false;
        }
        ++reactionOrdinal;
        if (reaction->getRxnType() == NFcore::ReactionClass::BASIC_RXN &&
            reaction->getBaseRate() <= 0.0 &&
            !reaction->hasLiveBaseRate()) {
            delete reaction;
            return true;
        }
        system.addReaction(reaction);
        createdReactions.emplace_back(reaction, selected);
        if (verbose) {
            std::cerr << "[nfsim/compiled] reaction " << reaction->getName()
                      << " (compiled symmetric permutation)\n";
        }
        return true;
    };

    if (!addCombination(0)) return SymmetricCompiledExpansionResult::Error;

    // Wire permutation siblings across expanded reactions so MatchOnce / whole-species
    // deletion counts matches across all symmetric site permutations of each reactant slot.
    if (createdReactions.size() > 1) {
        const std::size_t nSlots = expandedPatterns.size();
        for (std::size_t p = 0; p < createdReactions.size(); ++p) {
            std::vector<std::vector<NFcore::ReactionClass*>> siblings(nSlots);
            for (std::size_t r = 0; r < nSlots; ++r) {
                for (std::size_t q = 0; q < createdReactions.size(); ++q) {
                    if (q == p || createdReactions[q].second[r] == createdReactions[p].second[r]) continue;
                    bool othersAlike = true;
                    for (std::size_t r2 = 0; r2 < nSlots; ++r2) {
                        if (r2 != r && createdReactions[q].second[r2] != createdReactions[p].second[r2]) {
                            othersAlike = false;
                            break;
                        }
                    }
                    if (othersAlike) siblings[r].push_back(createdReactions[q].first);
                }
            }
            createdReactions[p].first->setPermutationSiblings(siblings);
        }
    }

    return SymmetricCompiledExpansionResult::Added;
}

bool lowerDirection(const CompiledModel& model,
                    const CompiledRule& rule,
                    const CompiledRuleDirection& direction,
                    bool reverse,
                    NFcore::System& system,
                    bool blockSameComplexBinding,
                    bool verbose,
                    int& suggestedTraversalLimit,
                    const std::filesystem::path& sourcePath,
                    std::size_t ordinal,
                    std::string& diagnostic,
                    bool& semanticRejection) {
    if (!direction.transformationsComplete) {
        diagnostic = "compiled transformation program is incomplete";
        return false;
    }
    for (const auto& modifier : rule.modifiers()) {
        if (modifier.kind == ModifierKind::Unknown) {
            diagnostic = "unknown reaction modifier requires compatibility lowering";
            return false;
        }
    }

    const bool deleteMolecules = hasModifier(rule, ModifierKind::DeleteMolecules);
    const auto wholeSpeciesDeletion = [&](std::size_t patternIndex) {
        return std::find(direction.wholeSpeciesDeletions.begin(),
                         direction.wholeSpeciesDeletions.end(), patternIndex) !=
               direction.wholeSpeciesDeletions.end();
    };
    if (!deleteMolecules) {
        for (const auto& mutation : direction.mutations) {
            if (mutation.kind == MutationKind::DeleteMolecule &&
                !wholeSpeciesDeletion(mutation.molecule.patternIndex)) {
                diagnostic = "conditional partial pattern deletion is unsupported; "
                             "requires DeleteMolecules";
                return false;
            }
        }
    }

    const auto symmetric = addSymmetricCompiledDirection(
        model, rule, direction, reverse, system, blockSameComplexBinding, verbose,
        suggestedTraversalLimit, sourcePath, ordinal, diagnostic, semanticRejection);
    if (symmetric == SymmetricCompiledExpansionResult::Added) return true;
    if (symmetric == SymmetricCompiledExpansionResult::Error) return false;

    std::vector<std::vector<NFcore::TemplateMolecule*>> templates;
    std::vector<NFcore::TemplateMolecule*> roots;
    bool hasDisjointSets = false;
    for (const auto& pattern : direction.reactantPatterns) {
        std::vector<NFcore::TemplateMolecule*> lowered;
        bool disjoint = false;
        if (!NFcore2::lowerPatternToNFsim(pattern, system, lowered, disjoint,
                                          suggestedTraversalLimit, diagnostic) ||
            lowered.empty()) return false;
        roots.push_back(lowered.front());
        templates.push_back(std::move(lowered));
        hasDisjointSets = hasDisjointSets || disjoint;
    }

    std::vector<DirectProductMolecule> directProducts;
    std::vector<NFcore::TemplateMolecule*> addTemplates;
    std::vector<NFcore::MoleculeCreator*> creators;
    std::map<PatternMoleculeRef, std::size_t, MoleculeRefLess> added;
    auto addProduct = [&](const PatternMoleculeRef& ref) -> bool {
        if (ref.side != PatternSide::Product || ref.patternIndex >= direction.productPatterns.size()) {
            diagnostic = "AddMolecule has invalid product reference"; return false;
        }
        if (added.count(ref)) { diagnostic = "duplicate AddMolecule"; return false; }
        DirectProductMolecule product;
        if (!buildDirectProductMolecule(model, direction.productPatterns[ref.patternIndex],
                                        ref.moleculeIndex, system, product, diagnostic)) return false;
        if (product.creator == nullptr) return true; // Null/Trash sink
        added.emplace(ref, directProducts.size());
        addTemplates.push_back(product.templateMolecule);
        creators.push_back(product.creator);
        directProducts.push_back(std::move(product));
        return true;
    };

    MoleculeMap moleculeMappings;
    SiteMap siteMappings;
    directionMappings(rule, reverse, moleculeMappings, siteMappings);

    for (const auto& mutation : direction.mutations)
        if (mutation.kind == MutationKind::AddMolecule && !addProduct(mutation.molecule)) return false;
    if (roots.empty() && addTemplates.empty()) {
        for (std::size_t pattern = 0; pattern < direction.productPatterns.size(); ++pattern)
            for (std::size_t molecule = 0; molecule < direction.productPatterns[pattern].molecules().size(); ++molecule)
                if (!addProduct(PatternMoleculeRef{PatternSide::Product, pattern, molecule})) return false;
    }

    // Population compartment transport (@EC:Pop() -> @CP:Pop()) must decrement
    // the source population by 1 and increment the destination population by 1,
    // rather than moving the single population Molecule object with all count.
    std::set<PatternMoleculeRef, MoleculeRefLess> populationTransports;
    for (const auto& [productRef, reactantRef] : moleculeMappings) {
        const auto* productMolecule = referencedMolecule(direction, productRef);
        const auto* reactantMolecule = referencedMolecule(direction, reactantRef);
        const auto* productPattern = referencedPattern(direction, PatternSide::Product, productRef.patternIndex);
        const auto* reactantPattern = referencedPattern(direction, PatternSide::Reactant, reactantRef.patternIndex);
        if (productMolecule == nullptr || reactantMolecule == nullptr ||
            productPattern == nullptr || reactantPattern == nullptr) {
            continue;
        }
        const auto destinationName = compartmentName(model, *productPattern, *productMolecule);
        const auto sourceName = compartmentName(model, *reactantPattern, *reactantMolecule);
        if (destinationName.empty() || destinationName == sourceName) continue;
        NFcore::TemplateMolecule* target = nullptr;
        if (templateForRef(reactantRef, templates, target, diagnostic) &&
            target != nullptr && target->getMoleculeType()->isPopulationType()) {
            if (!addProduct(productRef)) return false;
            populationTransports.insert(productRef);
        }
    }

    auto* transformations = addTemplates.empty()
                                ? new NFcore::TransformationSet(roots)
                                : new NFcore::TransformationSet(roots, addTemplates);
    transformations->setComplexBookkeeping(blockSameComplexBinding || hasDisjointSets);
    transformations->setNumProductPatterns(static_cast<unsigned int>(direction.productPatterns.size()));
    for (auto* creator : creators)
        if (!transformations->addAddMolecule(creator)) { delete transformations; return false; }

    if (!hasModifier(rule, ModifierKind::TotalRate)) {
        static const std::set<PatternSiteRef> emptyRc;
        std::vector<double> withinPerReactant;
        const double totalSymmetryFactor =
            direction.wholeReactantPermutationFactor(/*reactionCenterOnly=*/true) *
            withinPatternSymmetryFactor(
                model, rule, direction, moleculeMappings, siteMappings,
                emptyRc, std::nullopt, /*symmetricExpanded=*/false,
                &withinPerReactant);
        // Always set explicit symmetry_factor (including 1.0) so NFsim's legacy
        // checkForSymmetry() heuristic cannot override the compiler's calculation
        // on asymmetric-wildcard homodimerization rules (e.g. A(a) + A(a,b!?)).
        transformations->setSymmetryFactor(totalSymmetryFactor);
        transformations->setWithinPatternSymmetryFactors(std::move(withinPerReactant));
    }

    if (!addFilters(direction, system, *transformations, roots, templates,
                    moleculeMappings, added, hasDisjointSets,
                    suggestedTraversalLimit, diagnostic)) {
        if (diagnostic == "__BNG_STATIC_PRODUCT_FILTER_REJECT__") {
            delete transformations;
            return true; // valid rule, statically excluded
        }
        delete transformations; return false;
    }
    transformations->setComplexBookkeeping(blockSameComplexBinding || hasDisjointSets);

    if (blockSameComplexBinding &&
        !registerProductMolecularity(direction, moleculeMappings, templates, *transformations)) {
        diagnostic = "could not register product molecularity constraints";
        delete transformations;
        return false;
    }

    // Compartment transport is derived from the already-resolved molecule map.
    for (const auto& [productRef, reactantRef] : moleculeMappings) {
        const auto* productMolecule = referencedMolecule(direction, productRef);
        const auto* reactantMolecule = referencedMolecule(direction, reactantRef);
        const auto* productPattern = referencedPattern(direction, PatternSide::Product, productRef.patternIndex);
        const auto* reactantPattern = referencedPattern(direction, PatternSide::Reactant, reactantRef.patternIndex);
        if (productMolecule == nullptr || reactantMolecule == nullptr ||
            productPattern == nullptr || reactantPattern == nullptr) {
            diagnostic = "molecule mapping is outside the compiled direction";
            delete transformations; return false;
        }
        const auto destinationName = compartmentName(model, *productPattern, *productMolecule);
        const auto sourceName = compartmentName(model, *reactantPattern, *reactantMolecule);
        if (destinationName.empty() || destinationName == sourceName) continue;
        auto* destination = resolveCompartment(system, destinationName, diagnostic);
        if (destination == nullptr) { delete transformations; return false; }
        auto* sourceComp = sourceName.empty() ? nullptr : system.getCompartment(sourceName);
        if (shouldSkipPrefixBindingMove(
                model, direction, moleculeMappings, productRef,
                *productPattern, *productMolecule, sourceComp, destination)) {
            continue;
        }
        NFcore::TemplateMolecule* target = nullptr;
        if (!templateForRef(reactantRef, templates, target, diagnostic)) {
            if (diagnostic.empty()) diagnostic = "could not lower compartment transport";
            delete transformations; return false;
        }
        if (populationTransports.count(productRef) != 0) {
            if (!transformations->addDecrementPopulation(target)) {
                diagnostic = "could not lower population compartment transport";
                delete transformations; return false;
            }
            continue;
        }
        const bool speciesLevelMove =
            productPattern->compartmentIsPrefix() &&
            reactantPattern->compartmentIsPrefix() &&
            !productPattern->compartment().empty() &&
            !reactantPattern->compartment().empty() &&
            productPattern->compartment() != reactantPattern->compartment() &&
            productMolecule->compartment.empty();
        const bool moveConnected =
            hasModifier(rule, ModifierKind::MoveConnected) || speciesLevelMove;
        if (!transformations->addMoveTransform(target, destination, moveConnected, speciesLevelMove)) {
            if (diagnostic.empty()) diagnostic = "could not lower compartment transport";
            delete transformations; return false;
        }
        system.setUsingComplex(true);
    }

    // Add creator transformations before edits; then unbind, bind, state-change.
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind != MutationKind::DeleteBond) continue;
        if (wholeSpeciesDeletion(mutation.source.patternIndex) ||
            wholeSpeciesDeletion(mutation.partner.patternIndex)) continue;
        NFcore::TemplateMolecule *lhs=nullptr, *rhs=nullptr; std::string lhsName, rhsName;
        const auto [separates, staysConnected] =
            unbindingProductRelation(moleculeMappings, mutation.source, mutation.partner);
        if (!componentForRef(model, direction, mutation.source, templates, lhs, lhsName, diagnostic) ||
            !componentForRef(model, direction, mutation.partner, templates, rhs, rhsName, diagnostic) ||
            !transformations->addUnbindingTransform(lhs, lhsName, rhs, rhsName,
                                                     separates, staysConnected)) {
            delete transformations; return false;
        }
    }
    for (const auto& mutation : direction.mutations) {
        if (mutation.kind != MutationKind::AddBond) continue;
        NFcore::TemplateMolecule *lhs=nullptr, *rhs=nullptr; std::string lhsName, rhsName;
        if (!componentForRef(model, direction, mutation.source, templates, lhs, lhsName, diagnostic) ||
            !componentForRef(model, direction, mutation.partner, templates, rhs, rhsName, diagnostic) ||
            !transformations->addBindingTransform(lhs, lhsName, rhs, rhsName)) {
            delete transformations; return false;
        }
    }

    // Product bonds involving newly created molecules do not appear as ordinary
    // two-reactant AddBond mutations. Recover them structurally from product
    // bond groups and the resolved component mapping.
    std::map<PatternSiteRef, std::pair<NFcore::TemplateMolecule*, std::string>> addedSites;
    for (const auto& [moleculeRef, index] : added) {
        const auto* molecule = referencedMolecule(direction, moleculeRef);
        if (molecule == nullptr) { delete transformations; return false; }
        for (std::size_t site = 0; site < molecule->sites.size(); ++site) {
            if (site >= directProducts[index].runtimeComponentNames.size()) {
                diagnostic = "created molecule site mapping is incomplete";
                delete transformations; return false;
            }
            addedSites.emplace(
                PatternSiteRef{PatternSide::Product, moleculeRef.patternIndex,
                               moleculeRef.moleculeIndex, site},
                std::make_pair(directProducts[index].templateMolecule,
                               directProducts[index].runtimeComponentNames[site]));
        }
    }
    for (const auto& [group, endpoints] : patternBondGroups(direction.productPatterns, PatternSide::Product)) {
        (void)group;
        if (endpoints.size() != 2) { diagnostic = "product bond group has invalid arity"; delete transformations; return false; }
        const auto firstAdded = addedSites.find(endpoints[0].ref);
        const auto secondAdded = addedSites.find(endpoints[1].ref);
        if (firstAdded == addedSites.end() && secondAdded == addedSites.end()) continue;
        if (firstAdded != addedSites.end() && secondAdded != addedSites.end()) {
            if (!transformations->addNewMoleculeBindingTransform(
                    firstAdded->second.first, firstAdded->second.second,
                    secondAdded->second.first, secondAdded->second.second)) {
                diagnostic = "could not bind two created product molecules";
                delete transformations; return false;
            }
            continue;
        }
        const auto addedSite = firstAdded != addedSites.end() ? firstAdded : secondAdded;
        const auto existing = firstAdded != addedSites.end() ? endpoints[1].ref : endpoints[0].ref;
        const auto mapping = siteMappings.find(existing);
        if (mapping == siteMappings.end()) {
            diagnostic = "product bond refers to an unmapped existing component";
            delete transformations; return false;
        }
        NFcore::TemplateMolecule* existingTemplate = nullptr; std::string existingName;
        if (!componentForRef(model, direction, mapping->second, templates,
                             existingTemplate, existingName, diagnostic)) {
            delete transformations; return false;
        }
        const auto* existingSite = referencedSite(direction, mapping->second);
        const bool existingAlreadyBoundInReactant = [&]() {
            if (existingSite == nullptr) return false;
            if (!existingSite->bondConstraints.empty()) {
                return std::any_of(existingSite->bondConstraints.begin(),
                                   existingSite->bondConstraints.end(),
                                   [](const auto& bond) {
                                       return bond.kind == BondConstraintKind::Exact ||
                                              bond.kind == BondConstraintKind::Bound;
                                   });
            }
            return existingSite->bondKind == BondConstraintKind::Exact ||
                   existingSite->bondKind == BondConstraintKind::Bound;
        }();
        if (!existingAlreadyBoundInReactant) {
            existingTemplate->addEmptyComponent(existingName);
        }
        if (!transformations->addNewMoleculeBindingTransform(
                existingTemplate, existingName,
                addedSite->second.first, addedSite->second.second)) {
            diagnostic = "could not bind existing and created product molecules";
            delete transformations; return false;
        }
    }

    for (const auto& mutation : direction.mutations) {
        if (mutation.kind != MutationKind::ChangeState) continue;
        NFcore::TemplateMolecule* target = nullptr; std::string component;
        if (!componentForRef(model, direction, mutation.source, templates,
                             target, component, diagnostic)) {
            delete transformations; return false;
        }
        bool applied = false;
        if (mutation.newState == "PLUS") applied = transformations->addIncrementStateTransform(target, component);
        else if (mutation.newState == "MINUS") applied = transformations->addDecrementStateTransform(target, component);
        else applied = transformations->addStateChangeTransform(target, component, mutation.newState);
        if (!applied) { diagnostic = "could not lower state change"; delete transformations; return false; }
    }

    if (direction.productPatterns.empty() && direction.mutations.empty()) {
        for (const auto& pattern : templates) {
            const auto count = deleteMolecules ? pattern.size() : std::size_t{1};
            for (std::size_t index = 0; index < count; ++index) {
                auto* target = pattern.at(index);
                const bool ok = target->getMoleculeType()->isPopulationType()
                    ? transformations->addDecrementPopulation(target)
                    : transformations->addDeleteMolecule(
                        target, deleteMolecules ? NFcore::TransformationFactory::DELETE_MOLECULES
                                               : NFcore::TransformationFactory::COMPLETE_SPECIES_REMOVAL);
                if (!ok) { delete transformations; return false; }
            }
        }
    } else {
        std::vector<bool> deletedPattern(templates.size(), false);
        for (const auto& mutation : direction.mutations) {
            if (mutation.kind != MutationKind::DeleteMolecule) continue;
            NFcore::TemplateMolecule* target = nullptr;
            if (!templateForRef(mutation.molecule, templates, target, diagnostic)) {
                delete transformations; return false;
            }
            const auto patternIndex = mutation.molecule.patternIndex;
            const bool wholeSpecies = wholeSpeciesDeletion(patternIndex);
            if (wholeSpecies && deletedPattern.at(patternIndex)) continue;
            if (wholeSpecies) deletedPattern.at(patternIndex) = true;
            const bool ok = target->getMoleculeType()->isPopulationType()
                ? transformations->addDecrementPopulation(target)
                : transformations->addDeleteMolecule(
                    target, wholeSpecies ? NFcore::TransformationFactory::COMPLETE_SPECIES_REMOVAL
                                         : NFcore::TransformationFactory::DELETE_MOLECULES);
            if (!ok) { delete transformations; return false; }
        }
    }

    if (blockSameComplexBinding &&
        !placeCompiledProductPatterns(direction, moleculeMappings, templates, *transformations)) {
        diagnostic = "could not register product pattern placements";
        delete transformations;
        return false;
    }

    auto* reaction = makeReactionForRate(model, rule, direction, reverse,
        reverse ? rule.name() + "_reverse" : rule.name(), transformations, roots, templates,
        system, sourcePath, ordinal, diagnostic, semanticRejection);
    if (reaction == nullptr) { delete transformations; return false; }
    reaction->setTotalRateFlag(hasModifier(rule, ModifierKind::TotalRate));
    const bool ruleMatchOnce = hasModifier(rule, ModifierKind::MatchOnce);
    for (std::size_t index = 0; index < roots.size(); ++index) {
        if (direction.isReactantMatchOnce(index, ruleMatchOnce) ||
            isPureSpeciesLevelPrefixTransport(
                model, direction, moleculeMappings, &siteMappings, index)) {
            reaction->setMatchOnce(static_cast<unsigned int>(index), true);
        }
    }

    const auto& compiledRate = *direction.rateLaw;
    if (roots.empty()) {
        // Per BNG2.pl (Rxn.pm) and BNG3 NetWriter, 0th-order synthesis scales
        // by compartment size ONLY when every product species resolves to the
        // exact same species compartment (anchored to a 2D surface if a single
        // product complex spans 3D+2D).
        NFcore::Compartment* productCompartment = nullptr;
        std::optional<bng::compile::CompartmentId> productCompartmentId;
        bool same = !direction.productPatterns.empty();
        for (const auto& pattern : direction.productPatterns) {
            NFcore::Compartment* patComp = nullptr;
            std::optional<bng::compile::CompartmentId> patCompId;
            for (const auto& molecule : pattern.molecules()) {
                const auto name = compartmentName(model, pattern, molecule);
                if (name.empty()) continue;
                auto* compartment = resolveCompartment(system, name, diagnostic);
                if (compartment == nullptr) { delete reaction; return false; }
                auto compartmentId = molecule.compartmentId;
                if (!compartmentId.has_value()) compartmentId = pattern.compartmentId();
                if (patComp == nullptr ||
                    compartment->getSpatialDimensions() < patComp->getSpatialDimensions()) {
                    patComp = compartment;
                    patCompId = compartmentId;
                }
            }
            if (patComp == nullptr) {
                same = false;
            } else if (productCompartment == nullptr) {
                productCompartment = patComp;
                productCompartmentId = patCompId;
            } else if (productCompartment != patComp) {
                same = false;
            }
        }
        double factor = 1.0;
        if (compiledRate.unit.has_value()) {
            if (productCompartment == nullptr || !same ||
                !productCompartmentId.has_value()) {
                diagnostic = "physical zero-order rate requires one declared product compartment";
                delete reaction;
                return false;
            }
            const auto* declaration = model.compartment(*productCompartmentId);
            if (declaration == nullptr || declaration->volumeTimeDependent ||
                !declaration->declaredUnit.has_value()) {
                diagnostic = "physical zero-order rate requires a static declared product volume unit";
                delete reaction;
                return false;
            }
            bng::units::ConversionContext context;
            if (system.getNumberPerQuantityUnit() > 0.0)
                context.numberPerQuantityUnit = system.getNumberPerQuantityUnit();
            context.compartmentVolume = declaration->volume;
            context.volumeUnit = declaration->declaredUnit;
            const auto conversion = bng::units::stochasticRateFactor(
                *compiledRate.unit, direction.reactantPatterns.size(), context);
            if (!conversion) {
                diagnostic = "physical zero-order rate unit cannot be converted to a count rate: " +
                             conversion.error;
                delete reaction;
                return false;
            }
            factor = *conversion.factor;
            // The typed conversion already includes volume and any required
            // mole-to-item bridge. Do not apply NFsim's legacy synthesis scale
            // on top of it.
            reaction->volumeConversionFactor = 1.0;
            if (reaction->getRxnType() != NFcore::ReactionClass::OBS_DEPENDENT_RXN) {
                if (compiledRate.resolvedExpression().kind ==
                    bng::compile::ResolvedExpressionKind::ParameterRef)
                    reaction->setBaseRateParameterConversionFactor(factor);
                else
                    reaction->scaleBaseRate(factor, "");
            }
        } else {
            if (productCompartment != nullptr && same) {
                reaction->applyZeroOrderVolumeScaling(productCompartment);
            } else {
                // Multi-compartment or unplaced products: keep factor = 1.0.
                reaction->volumeConversionFactor = 1.0;
            }
        }
    } else if (compiledRate.unit.has_value()) {
        const std::size_t molecularity = direction.reactantPatterns.size();
        bng::units::ConversionContext context;
        if (system.getNumberPerQuantityUnit() > 0.0)
            context.numberPerQuantityUnit = system.getNumberPerQuantityUnit();
        const bng::compile::CompiledCompartment* sharedDeclaration = nullptr;
        if (molecularity >= 2) {
            for (const auto& pattern : direction.reactantPatterns) {
                const auto* decl = reactantCompartmentDeclaration(model, pattern);
                if (decl == nullptr || !decl->declaredUnit.has_value()) {
                    diagnostic = "physical multi-reactant rate requires one declared reactant volume";
                    delete reaction;
                    return false;
                }
                if (sharedDeclaration != nullptr &&
                    sharedDeclaration->id != decl->id) {
                    diagnostic = "physical multi-reactant rate spans multiple compartments";
                    delete reaction;
                    return false;
                }
                sharedDeclaration = decl;
            }
            // Leave the numeric compartment size to NFsim's existing
            // reactant-volume scaling so parameter updates refresh 1/V^(m-1).
            // Converting at one declared volume then multiplying by the
            // runtime number-per-quantity scale^(m-1) factors out the runtime
            // 1/(N_A*V)^(m-1) term exactly once.
            context.compartmentVolume = 1.0;
            context.volumeUnit = sharedDeclaration->declaredUnit;
        }
        const auto conversion = bng::units::stochasticRateFactor(
            *compiledRate.unit, molecularity, context);
        if (!conversion || !conversion.factor.has_value() ||
            !std::isfinite(*conversion.factor) || *conversion.factor < 0.0) {
            diagnostic = "physical reactant-bearing rate unit cannot be converted to a count rate: " +
                         conversion.error;
            delete reaction;
            return false;
        }
        double parameterConversion = *conversion.factor;
        if (molecularity >= 2) {
            const double runtimeNpq =
                system.getNumberPerQuantityUnit() > 0.0
                    ? system.getNumberPerQuantityUnit()
                    : 1.0;
            parameterConversion *= std::pow(
                runtimeNpq, static_cast<double>(molecularity - 1));
            if (!std::isfinite(parameterConversion) || parameterConversion < 0.0) {
                diagnostic = "physical multi-reactant rate conversion factor is not finite";
                delete reaction;
                return false;
            }
        }
        reaction->volumeConversionFactor = 1.0;
        if (compiledRate.resolvedExpression().kind ==
            bng::compile::ResolvedExpressionKind::ParameterRef)
            reaction->setBaseRateParameterConversionFactor(parameterConversion);
        else
            reaction->scaleBaseRate(parameterConversion, "");
        if (molecularity >= 2) {
            auto* compartment = sharedDeclaration == nullptr
                                    ? nullptr : system.getCompartment(sharedDeclaration->name);
            if (compartment == nullptr) {
                diagnostic = "physical multi-reactant rate compartment is unavailable in NFsim";
                delete reaction;
                return false;
            }
            std::vector<NFcore::Compartment*> volumeCompartments(
                molecularity - 1, compartment);
            reaction->setReactantVolumeCompartments(volumeCompartments);
        }
    } else if (!compiledRate.unit.has_value() &&
               !hasModifier(rule, ModifierKind::TotalRate) &&
               direction.reactantPatterns.size() > 1 &&
               !model.compartments().empty()) {
        if (directionNeedsDynamicCompartmentVolume(model, direction, system)) {
            if (reaction->getRxnType() == NFcore::ReactionClass::BASIC_RXN &&
                !reaction->isNonlinearRateLaw() &&
                direction.reactantPatterns.size() == 2) {
                reaction->setDynamicCompartmentVolumeScaling(true);
                system.setUsingComplex(true);
            } else {
                diagnostic = "NFcore dynamic compartment volume scaling requires a bimolecular basic reaction";
                semanticRejection = true;
                delete reaction;
                return false;
            }
        } else {
            std::vector<NFcore::Compartment*> converted;
            if (!resolveReactantVolumeCompartments(model, direction, system, converted, diagnostic)) {
                delete reaction;
                return false;
            }
            reaction->setReactantVolumeCompartments(converted);
        }
    }

    if (!configureCompiledReactionDelay(
            model, rule, direction, reaction, transformations, system,
            diagnostic, semanticRejection)) {
        delete reaction;
        return false;
    }

    if (reaction->getRxnType() == NFcore::ReactionClass::BASIC_RXN &&
        reaction->getBaseRate() <= 0.0 &&
        !reaction->hasLiveBaseRate()) {
        delete reaction;
        return true;
    }
    system.addReaction(reaction);
    if (verbose)
        std::cerr << "[nfsim/compiled] reaction " << reaction->getName()
                  << " (compiled direct)\n";
    return true;
}

} // namespace

bool addReactionRulesFromCompiled(const CompiledModel& model,
                                  NFcore::System* system,
                                  bool blockSameComplexBinding,
                                  bool verbose,
                                  int& suggestedTraversalLimit,
                                  const std::filesystem::path& sourcePath,
                                  std::string* unsupportedReason) {
    if (system == nullptr) return false;
    if (unsupportedReason != nullptr) unsupportedReason->clear();
    if (const auto rejection =
            bng::compile::nfSimTimeDependentRateParameterRejection(model)) {
        if (unsupportedReason != nullptr) *unsupportedReason = *rejection;
        std::cerr << "[nfsim/compiled] " << *rejection << "\n";
        return false;
    }
    if (const auto rejection = bng::compile::nfSimPhysicalUnitBridgeRejection(model)) {
        std::cerr << "[nfsim/compiled] physical-unit model requires compatibility lowering: "
                  << *rejection << "\n";
        return false;
    }
    for (std::size_t index = 0; index < model.rules().size(); ++index) {
        const auto& rule = model.rules()[index];
        std::string diagnostic;
        bool semanticRejection = false;
        if (rule.forward().rateLaw.has_value() &&
            rule.forward().rateLaw->kind == bng::compile::RateLawKind::ArrheniusEnergy &&
            !ruleInvolvesPopulationMolecule(model, rule)) {
            if (!addCompiledArrheniusDirection(
                    model, rule, rule.forward(), *system, blockSameComplexBinding,
                    verbose, suggestedTraversalLimit, diagnostic, semanticRejection)) {
                if (semanticRejection && unsupportedReason != nullptr) {
                    *unsupportedReason = diagnostic;
                }
                std::cerr << "[nfsim/compiled] reaction '" << rule.name()
                          << "' requires compatibility lowering: " << diagnostic << "\n";
                return false;
            }
            continue;
        }
        if (!lowerDirection(model, rule, rule.forward(), false, *system,
                            blockSameComplexBinding, verbose,
                            suggestedTraversalLimit, sourcePath,
                            index * 2, diagnostic, semanticRejection)) {
            if (semanticRejection && unsupportedReason != nullptr) {
                *unsupportedReason = diagnostic;
            }
            std::cerr << "[nfsim/compiled] reaction '" << rule.name()
                      << "' requires compatibility lowering: " << diagnostic << "\n";
            return false;
        }
        if (rule.reverse().has_value() &&
            !lowerDirection(model, rule, *rule.reverse(), true, *system,
                            blockSameComplexBinding, verbose,
                            suggestedTraversalLimit, sourcePath,
                            index * 2 + 1, diagnostic, semanticRejection)) {
            if (semanticRejection && unsupportedReason != nullptr) {
                *unsupportedReason = diagnostic;
            }
            std::cerr << "[nfsim/compiled] reverse reaction '" << rule.name()
                      << "' requires compatibility lowering: " << diagnostic << "\n";
            return false;
        }
    }
    return true;
}

} // namespace NFinput
