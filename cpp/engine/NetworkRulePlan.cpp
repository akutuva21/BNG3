#include "engine/NetworkRulePlan.hpp"

#include "ast/RateCandidateContext.hpp"
#include "ast/Rxn.hpp"
#include "ast/RxnList.hpp"
#include "ast/Species.hpp"
#include "ast/SpeciesGraph.hpp"
#include "ast/SpeciesList.hpp"


#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "compile/LegacyAstLowering.hpp"
#include "core/List.hpp"
#include "core/PatternMatching.hpp"
#include "core/Ullmann.hpp"
#include "engine/CompiledComplexRule.hpp"
#include "engine/LegacyNetworkRuleKernel.hpp"

namespace bng::engine {
namespace {

bool isPatternMoleculeNode(const BNGcore::Node &node) {
  const auto &name = node.get_type().get_type_name();
  return name != BNGcore::BOND_NODE_TYPE.get_type_name() &&
         name != BNGcore::COMPONENT_NODE_TYPE.get_type_name();
}

bool isUnaryBondNode(const BNGcore::Node& node) {
    return node.get_type().get_type_name() ==
           BNGcore::BOND_NODE_TYPE.get_type_name();
}

bool isUnaryComponentNode(const BNGcore::Node& node) {
    if (isUnaryBondNode(node)) return false;
    for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
        if (!isUnaryBondNode(**edge)) return true;
    }
    return false;
}

bool isUnaryMoleculeNode(const BNGcore::Node& node) {
    return !isUnaryBondNode(node) && !isUnaryComponentNode(node);
}

struct ScopeBinding {
  std::string localName;
  compile::PatternSide side = compile::PatternSide::Reactant;
  std::size_t patternIndex = 0;
    compile::LocalScopeKind kind = compile::LocalScopeKind::Molecule;
    std::optional<std::size_t> moleculeOccurrence;
};

using ScopeEnvironment = std::map<std::string, ScopeBinding>;

std::optional<ScopeBinding> resolveScopeArgument(
    const compile::ResolvedExpression& expression,
    const compile::CompiledRuleDirection& direction,
    const ScopeEnvironment& environment) {
    if (expression.kind != compile::ResolvedExpressionKind::LocalRef) return std::nullopt;
    const auto bound = environment.find(expression.localName);
    if (bound != environment.end()) return bound->second;
    if (const auto* scope = direction.findLocalScope(expression.localName)) {
        return ScopeBinding{scope->name, scope->side, scope->patternIndex, scope->kind, scope->moleculeOccurrence};
    }
    return std::nullopt;
}

bool expressionUsesFunctionProduct(
    const compile::ResolvedExpression &expression,
    const compile::CompiledModel &model,
    std::set<std::size_t> &activeFunctions) {
  using Kind = compile::ResolvedExpressionKind;
  if (expression.kind == Kind::BuiltinCall &&
      expression.builtin == compile::BuiltinFunction::FunctionProduct) {
    return true;
  }
  if (expression.kind == Kind::FunctionRef && expression.symbol.has_value()) {
    const auto functionIndex = expression.symbol->index;
    if (activeFunctions.insert(functionIndex).second) {
      if (const auto *function = model.function(
              compile::FunctionId::fromDenseIndex(functionIndex))) {
        const bool found = expressionUsesFunctionProduct(
            function->expression, model, activeFunctions);
        activeFunctions.erase(functionIndex);
        if (found)
          return true;
      } else {
        activeFunctions.erase(functionIndex);
      }
    }
  }
  for (const auto &argument : expression.arguments) {
    if (expressionUsesFunctionProduct(argument, model, activeFunctions))
      return true;
  }
  return false;
}

struct ScopedObservableKey {
  std::string localScopeName;
  compile::PatternSide side = compile::PatternSide::Reactant;
  std::size_t patternIndex = 0;
    compile::LocalScopeKind scopeKind = compile::LocalScopeKind::Molecule;
    std::optional<std::size_t> moleculeOccurrence;
    std::size_t observableIndex = 0;

    friend bool operator<(const ScopedObservableKey& lhs,
                          const ScopedObservableKey& rhs) noexcept {
        return std::tie(lhs.localScopeName, lhs.side, lhs.patternIndex, lhs.scopeKind, lhs.moleculeOccurrence, lhs.observableIndex) <
               std::tie(rhs.localScopeName, rhs.side, rhs.patternIndex, rhs.scopeKind, rhs.moleculeOccurrence, rhs.observableIndex);
    }
};

void collectScopedObservableDependencies(
    const compile::ResolvedExpression& expression,
    const compile::CompiledModel& model,
    const compile::CompiledRuleDirection& direction,
    const ScopeEnvironment& environment,
    std::set<ScopedObservableKey>& observables,
    std::set<std::size_t>& activeFunctions) {
    using Kind = compile::ResolvedExpressionKind;

    if (expression.kind == Kind::ObservableRef && expression.symbol.has_value()) {
        // A local observable is semantically scoped by its argument, e.g.
        // AB_motif(x). A zero-argument observable remains global and therefore
        // must not affect the per-embedding local-rate fingerprint.
        if (expression.arguments.size() == 1) {
            if (const auto scope = resolveScopeArgument(
                    expression.arguments.front(), direction, environment)) {
                observables.insert(ScopedObservableKey{
            scope->localName, scope->side, scope->patternIndex, scope->kind, scope->moleculeOccurrence,
                    expression.symbol->index});
            }
        }
    }

    if (expression.kind == Kind::FunctionRef && expression.symbol.has_value()) {
        const auto functionIndex = expression.symbol->index;
        if (activeFunctions.insert(functionIndex).second) {
            if (const auto* function = model.function(
                    compile::FunctionId::fromDenseIndex(functionIndex))) {
                ScopeEnvironment childEnvironment = environment;
                const auto count = std::min(function->arguments.size(),
                                            expression.arguments.size());
                for (std::size_t index = 0; index < count; ++index) {
                    if (const auto scope = resolveScopeArgument(
                            expression.arguments[index], direction, environment)) {
                        childEnvironment[function->arguments[index]] = *scope;
                    }
                }
                collectScopedObservableDependencies(
                    function->expression, model, direction, childEnvironment,
                    observables, activeFunctions);
            }
            activeFunctions.erase(functionIndex);
        }
    }

    // Function-call actual arguments can themselves contain observable/function
    // expressions, so traverse them even after following the declaration body.
    for (const auto& argument : expression.arguments) {
        collectScopedObservableDependencies(
            argument, model, direction, environment, observables, activeFunctions);
    }
}

struct RuntimeFilter {
    bool include = false;
    bool products = false;
    std::size_t patternIndex = 0;
    std::vector<ast::SpeciesGraph> patterns;
};

struct RuntimeObservable {
    std::string name;
    std::size_t observableIndex = 0;
    bool isSpeciesObservable = false;
    bool speciesCountUnique = false;
    bool moleculesCountUnique = false;
    std::string localScopeName;
  compile::PatternSide side = compile::PatternSide::Reactant;
  std::size_t patternIndex = 0;
    compile::LocalScopeKind scopeKind = compile::LocalScopeKind::Molecule;
    std::optional<std::size_t> moleculeOccurrence;
    std::optional<std::size_t> inputPatternIndex;
  std::optional<std::size_t> inputMoleculeOccurrence;
  std::vector<ast::SpeciesGraph> patterns;
  std::vector<std::size_t> patternAutomorphisms;
  std::vector<std::string> patternRelations;
  std::vector<int> patternQuantities;
  std::optional<ast::SpeciesGraph> scopePattern;
};

std::size_t evaluateRuntimeObservableCount(
    const RuntimeObservable& observable,
    const ast::SpeciesGraph& species,
    const BNGcore::Node* scopedMolecule) {
    std::size_t count = 0;
    for (std::size_t idx = 0; idx < observable.patterns.size(); ++idx) {
        const auto& pattern = observable.patterns[idx];
        const std::size_t raw = (observable.scopeKind == compile::LocalScopeKind::Species)
            ? core::countPatternMatches(pattern, species)
            : core::countPatternMatchesForScopedMolecule(pattern, species, scopedMolecule);
        if (observable.isSpeciesObservable) {
            const std::string& relation = observable.patternRelations[idx];
            const int quantity = observable.patternQuantities[idx];
            const bool matches = compile::observablePatternCountMatches(
                raw, relation, quantity);
            if (matches) {
                ++count;
            }
            if (observable.speciesCountUnique && (!relation.empty() || matches)) {
                break;
            }
        } else if (observable.moleculesCountUnique &&
                   observable.scopeKind == compile::LocalScopeKind::Species) {
            const std::size_t automorphisms = observable.patternAutomorphisms[idx];
            if (raw % automorphisms != 0) {
                throw std::runtime_error(
                    "observable '" + observable.name + "': match count " +
                    std::to_string(raw) + " is not divisible by the pattern's "
                    "automorphism count " + std::to_string(automorphisms) +
                    "; CountUnique cannot produce an exact value");
            }
            count += raw / automorphisms;
        } else {
            count += raw;
        }
    }
    return count;
}

std::vector<RuntimeFilter> lowerFilters(
    const compile::CompiledRuleDirection& direction,
    compile::BNGcoreLoweringContext& context) {
    std::vector<RuntimeFilter> result;
    result.reserve(direction.filters.size());
    for (const auto& filter : direction.filters) {
        if (filter.include) {
            // Multiple include_reactants / include_products clauses on the same
            // (side, patternIndex) are disjunctive (logical OR), matching BNG2.pl
            // RxnRule.pm. Merge them into one RuntimeFilter entry.
            auto existing = std::find_if(
                result.begin(), result.end(), [&](const RuntimeFilter& entry) {
                    return entry.include &&
                           entry.products == filter.products &&
                           entry.patternIndex == filter.patternIndex;
                });
            if (existing != result.end()) {
                existing->patterns.reserve(
                    existing->patterns.size() + filter.patterns.size());
                for (const auto& pattern : filter.patterns) {
                    existing->patterns.push_back(
                        compile::lowerPatternToSpeciesGraph(pattern, context));
                }
                continue;
            }
        }
        RuntimeFilter runtime;
        runtime.include = filter.include;
        runtime.products = filter.products;
        runtime.patternIndex = filter.patternIndex;
        runtime.patterns.reserve(filter.patterns.size());
        for (const auto& pattern : filter.patterns) {
            runtime.patterns.push_back(
                compile::lowerPatternToSpeciesGraph(pattern, context));
        }
        result.push_back(std::move(runtime));
    }
    return result;
}

std::vector<RuntimeObservable> lowerLocalObservableDependencies(
    const compile::CompiledRule &compiledRule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model,
    compile::BNGcoreLoweringContext& context, bool reverseDirection) {
    std::vector<RuntimeObservable> result;
    if (direction.localScopes.empty() || !direction.rateLaw.has_value()) return result;

    std::set<ScopedObservableKey> observableKeys;
    std::set<std::size_t> activeFunctions;
    collectScopedObservableDependencies(
        direction.rateLaw->resolvedExpression(), model, direction, {},
        observableKeys, activeFunctions);

    for (const auto& key : observableKeys) {
        const auto* observable = model.observable(
            compile::ObservableId::fromDenseIndex(key.observableIndex));
        if (observable == nullptr) continue;

        RuntimeObservable runtime;
        runtime.name = observable->name;
        runtime.observableIndex = key.observableIndex;
        runtime.isSpeciesObservable = (observable->kind == compile::ObservableKind::Species);
        const auto readCountUnique = [&model](const std::string& optionKey) {
            const auto found = model.metadata().options.find(optionKey);
            if (found == model.metadata().options.end() || found->second == "CountAll") {
                return false;
            }
            if (found->second == "CountUnique") return true;
            throw std::runtime_error(
                "unsupported " + optionKey + " value '" + found->second +
                "' (expected 'CountUnique' or 'CountAll')");
        };
        runtime.speciesCountUnique = readCountUnique("SpeciesObservables");
        runtime.moleculesCountUnique = readCountUnique("MoleculesObservables");
        runtime.localScopeName = key.localScopeName;
    runtime.side = key.side;
    runtime.patternIndex = key.patternIndex;
        runtime.scopeKind = key.scopeKind;
        runtime.moleculeOccurrence = key.moleculeOccurrence;
    if (key.side == compile::PatternSide::Product &&
        key.moleculeOccurrence.has_value()) {
      for (const auto &[product, reactant] : compiledRule.moleculeMappings()) {
        if (!reverseDirection &&
            product.side == compile::PatternSide::Product &&
            product.patternIndex == key.patternIndex &&
            product.moleculeIndex == *key.moleculeOccurrence &&
            reactant.side == compile::PatternSide::Reactant) {
          runtime.inputPatternIndex = reactant.patternIndex;
          runtime.inputMoleculeOccurrence = reactant.moleculeIndex;
          break;
        }
        if (reverseDirection &&
            reactant.side == compile::PatternSide::Reactant &&
            reactant.patternIndex == key.patternIndex &&
            reactant.moleculeIndex == *key.moleculeOccurrence &&
            product.side == compile::PatternSide::Product) {
          runtime.inputPatternIndex = product.patternIndex;
          runtime.inputMoleculeOccurrence = product.moleculeIndex;
          break;
        }
      }
    }
    if (key.side == compile::PatternSide::Product &&
        key.patternIndex < direction.productPatterns.size()) {
      runtime.scopePattern = compile::lowerPatternToSpeciesGraph(
          direction.productPatterns[key.patternIndex], context);
    }
    runtime.patterns.reserve(observable->terms.size());
    runtime.patternAutomorphisms.reserve(observable->terms.size());
    runtime.patternRelations.reserve(observable->terms.size());
    runtime.patternQuantities.reserve(observable->terms.size());
        for (const auto& term : observable->terms) {
            auto lowered = compile::lowerPatternToSpeciesGraph(term.pattern, context);
            std::size_t automorphisms = 1;
            if (!runtime.isSpeciesObservable && runtime.moleculesCountUnique &&
                runtime.scopeKind == compile::LocalScopeKind::Species) {
                automorphisms = core::countExactPatternAutomorphisms(lowered.getGraph());
                if (automorphisms == 0) {
                    throw std::runtime_error(
                        "observable '" + observable->name +
                        "': pattern has no self-embedding, so its automorphism "
                        "count cannot be established for CountUnique");
                }
            }
            runtime.patterns.push_back(std::move(lowered));
            runtime.patternAutomorphisms.push_back(automorphisms);
            runtime.patternRelations.push_back(term.relation);
            runtime.patternQuantities.push_back(term.quantity);
        }
        result.push_back(std::move(runtime));
    }
    std::sort(result.begin(), result.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.side, lhs.patternIndex, lhs.localScopeName, lhs.name) <
               std::tie(rhs.side, rhs.patternIndex, rhs.localScopeName, rhs.name);
    });
    return result;
}

bool scopeEmbeddingCompatible(const BNGcore::PatternGraph& pattern,
                              const BNGcore::Map& map) {
    for (auto nodeIter = pattern.begin(); nodeIter != pattern.end(); ++nodeIter) {
        auto* target = map.mapf(*nodeIter);
        if (target == nullptr) return false;
        if (!((*nodeIter)->get_type() == target->get_type())) return false;
        if (!((*nodeIter)->get_state() == target->get_state())) return false;
        const bool pMol = isUnaryMoleculeNode(**nodeIter);
        const bool tMol = isUnaryMoleculeNode(*target);
        if (pMol != tMol) return false;
        if (pMol) {
            const auto& pComp = (*nodeIter)->get_compartment();
            if (!pComp.empty() && pComp != target->get_compartment()) return false;
        }
        if (isUnaryComponentNode(**nodeIter)) {
            std::size_t pBonds = 0;
            std::size_t tBonds = 0;
            bool hasAnyWild = false;
            bool hasBoundWild = false;
            for (auto edge = (*nodeIter)->edges_out_begin();
                 edge != (*nodeIter)->edges_out_end(); ++edge) {
                if (!isUnaryBondNode(**edge)) continue;
                ++pBonds;
                if ((*edge)->in_degree() == 1) {
                    const auto s = (*edge)->get_state().get_BNG2_string();
                    if (s == "!?") hasAnyWild = true;
                    else if (s == "!+") hasBoundWild = true;
                }
            }
            for (auto edge = target->edges_out_begin();
                 edge != target->edges_out_end(); ++edge) {
                if (isUnaryBondNode(**edge)) ++tBonds;
            }
            if (!hasAnyWild) {
                if (hasBoundWild) {
                    if (tBonds < pBonds) return false;
                } else if (tBonds != pBonds) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Resolve the exact product-graph molecule node for a product-scoped molecule
// local function (%x). When multiple embeddings of scopePattern exist in the
// product complex (e.g., A(b!1,b!2).B(a!1,c,s~p).B(a!2,c!3,s~p).C(b!3)),
// use reactant provenance (the intact spectator subgraph attached to the
// mapped reactant molecule) to disambiguate instead of blindly taking maps.begin().
std::vector<const BNGcore::Node*> resolveProductScopedMolecules(
    const RuntimeObservable& observable,
    const BNGcore::Node* scopePatternMolecule,
    const ast::SpeciesGraph& productSpecies,
    const compile::CompiledModel& model,
    const compile::CompiledRuleDirection& direction,
    const ast::RateCandidateContext* candidate) {
    std::vector<const BNGcore::Node*> candidates;
    if (!observable.scopePattern.has_value() || scopePatternMolecule == nullptr) {
        return candidates;
    }
    const auto& scopeGraph = observable.scopePattern->getGraph();
    const auto& productGraph = productSpecies.getGraph();
    BNGcore::UllmannSGIso matcher(scopeGraph, productGraph);
    BNGcore::List<BNGcore::Map> maps;
    matcher.find_maps(maps);
    std::set<const BNGcore::Node*> seen;
    for (auto map = maps.begin(); map != maps.end(); ++map) {
        if (!scopeEmbeddingCompatible(scopeGraph, *map)) continue;
        const auto* mol = map->mapf(const_cast<BNGcore::Node*>(scopePatternMolecule));
        if (mol != nullptr && seen.insert(mol).second) {
            candidates.push_back(mol);
        }
    }
    if (candidates.size() <= 1 || candidate == nullptr ||
        !observable.inputPatternIndex.has_value() ||
        !observable.inputMoleculeOccurrence.has_value()) {
        return candidates;
    }

    const std::size_t rPatIdx = *observable.inputPatternIndex;
    const std::size_t rMolIdx = *observable.inputMoleculeOccurrence;
    if (rPatIdx >= candidate->speciesGraphs.size() ||
        candidate->speciesGraphs[rPatIdx] == nullptr ||
        rPatIdx >= candidate->mappedMolecules.size() ||
        rMolIdx >= candidate->mappedMolecules[rPatIdx].size()) {
        return candidates;
    }
    const BNGcore::Node* reactantMol = candidate->mappedMolecules[rPatIdx][rMolIdx];
    if (reactantMol == nullptr) return candidates;

    // Identify mutated components and deleted molecules within reactant rPatIdx.
    std::set<const BNGcore::Node*> deletedMols;
    std::map<const BNGcore::Node*, std::set<std::string>> mutatedCompNames;
    const auto markSiteMutated = [&](const compile::PatternSiteRef& siteRef) {
        if (siteRef.side != compile::PatternSide::Reactant ||
            siteRef.patternIndex != rPatIdx ||
            siteRef.patternIndex >= direction.reactantPatterns.size()) {
            return;
        }
        const auto& pat = direction.reactantPatterns[siteRef.patternIndex];
        if (siteRef.moleculeIndex >= pat.molecules().size() ||
            siteRef.moleculeIndex >= candidate->mappedMolecules[rPatIdx].size()) {
            return;
        }
        const auto* molNode = candidate->mappedMolecules[rPatIdx][siteRef.moleculeIndex];
        if (molNode == nullptr) return;
        const auto& patMol = pat.molecules()[siteRef.moleculeIndex];
        if (siteRef.siteIndex >= patMol.sites.size() ||
            !patMol.sites[siteRef.siteIndex].componentType.has_value()) {
            return;
        }
        if (const auto* comp = model.component(*patMol.sites[siteRef.siteIndex].componentType)) {
            mutatedCompNames[molNode].insert(comp->name);
        }
    };
    for (const auto& mut : direction.mutations) {
        if (mut.kind == compile::MutationKind::DeleteMolecule) {
            if (mut.molecule.side == compile::PatternSide::Reactant &&
                mut.molecule.patternIndex == rPatIdx &&
                mut.molecule.moleculeIndex < candidate->mappedMolecules[rPatIdx].size()) {
                deletedMols.insert(candidate->mappedMolecules[rPatIdx][mut.molecule.moleculeIndex]);
            }
        } else if (mut.kind == compile::MutationKind::AddBond ||
                   mut.kind == compile::MutationKind::DeleteBond) {
            markSiteMutated(mut.source);
            markSiteMutated(mut.partner);
        } else if (mut.kind == compile::MutationKind::ChangeState) {
            markSiteMutated(mut.source);
        }
    }
    if (deletedMols.count(reactantMol) > 0) return candidates;

    // Collect the connected subgraph of the reactant species reachable from
    // reactantMol through untouched components/bonds (preserving unbound
    // markers on untouched components so both bound and unbound spectators
    // discriminate candidate product molecules).
    std::set<const BNGcore::Node*> keepNodes;
    std::vector<const BNGcore::Node*> worklist;
    keepNodes.insert(reactantMol);
    worklist.push_back(reactantMol);
    while (!worklist.empty()) {
        const auto* curr = worklist.back();
        worklist.pop_back();
        if (isUnaryMoleculeNode(*curr)) {
            const auto mutIt = mutatedCompNames.find(curr);
            for (auto edge = curr->edges_out_begin(); edge != curr->edges_out_end(); ++edge) {
                const auto* comp = *edge;
                if (!isUnaryComponentNode(*comp)) continue;
                if (mutIt != mutatedCompNames.end() &&
                    mutIt->second.count(comp->get_type().get_type_name()) > 0) {
                    continue;
                }
                if (keepNodes.insert(comp).second) worklist.push_back(comp);
            }
        } else if (isUnaryComponentNode(*curr)) {
            for (auto edge = curr->edges_out_begin(); edge != curr->edges_out_end(); ++edge) {
                const auto* bond = *edge;
                if (!isUnaryBondNode(*bond)) continue;
                bool touchesForbidden = false;
                for (auto inEdge = bond->edges_in_begin(); inEdge != bond->edges_in_end(); ++inEdge) {
                    const auto* otherComp = *inEdge;
                    if (otherComp == curr) continue;
                    for (auto molEdge = otherComp->edges_in_begin();
                         molEdge != otherComp->edges_in_end(); ++molEdge) {
                        const auto* otherMol = *molEdge;
                        if (isUnaryMoleculeNode(*otherMol)) {
                            if (deletedMols.count(otherMol) > 0) {
                                touchesForbidden = true;
                            } else {
                                const auto mIt = mutatedCompNames.find(otherMol);
                                if (mIt != mutatedCompNames.end() &&
                                    mIt->second.count(otherComp->get_type().get_type_name()) > 0) {
                                    touchesForbidden = true;
                                }
                            }
                        }
                    }
                }
                if (touchesForbidden) continue;
                if (keepNodes.insert(bond).second) worklist.push_back(bond);
            }
            for (auto edge = curr->edges_in_begin(); edge != curr->edges_in_end(); ++edge) {
                const auto* mol = *edge;
                if (isUnaryMoleculeNode(*mol) && deletedMols.count(mol) == 0 &&
                    keepNodes.insert(mol).second) {
                    worklist.push_back(mol);
                }
            }
        } else if (isUnaryBondNode(*curr)) {
            for (auto edge = curr->edges_in_begin(); edge != curr->edges_in_end(); ++edge) {
                const auto* comp = *edge;
                if (isUnaryComponentNode(*comp) && keepNodes.insert(comp).second) {
                    worklist.push_back(comp);
                }
            }
        }
    }

    // Clone the intact spectator subgraph into a PatternGraph and match it
    // against productGraph.
    BNGcore::PatternGraph intactGraph;
    std::map<const BNGcore::Node*, BNGcore::Node*> clones;
    for (const auto* n : keepNodes) {
        auto* clone = n->clone();
        // Clear compartment on intact subgraph nodes so transport rules do not
        // spuriously fail spectator matching; scopePattern already checks compartments.
        clone->set_compartment("");
        intactGraph.add_node(clone);
        clones[n] = clone;
    }
    for (const auto* n : keepNodes) {
        for (auto edge = n->edges_out_begin(); edge != n->edges_out_end(); ++edge) {
            if (clones.count(*edge) > 0) {
                intactGraph.add_edge(clones.at(n), clones.at(*edge));
            }
        }
    }
    BNGcore::Node* clonedAnchor = clones.at(reactantMol);
    BNGcore::UllmannSGIso intactMatcher(intactGraph, productGraph);
    BNGcore::List<BNGcore::Map> intactMaps;
    intactMatcher.find_maps(intactMaps);
    std::set<const BNGcore::Node*> provenMols;
    for (auto map = intactMaps.begin(); map != intactMaps.end(); ++map) {
        if (!scopeEmbeddingCompatible(intactGraph, *map)) continue;
        const auto* mapped = map->mapf(clonedAnchor);
        if (mapped != nullptr) provenMols.insert(mapped);
    }
    if (provenMols.empty()) return candidates;

    std::vector<const BNGcore::Node*> filtered;
    for (const auto* cand : candidates) {
        if (provenMols.count(cand) > 0) filtered.push_back(cand);
    }
    return filtered.empty() ? candidates : filtered;
}

bool passesFilterPatterns(const RuntimeFilter& filter, const ast::SpeciesGraph& species) {
    // BioNetGen include_* semantics are disjunctive across the supplied
    // patterns (at least one must match); exclude_* rejects when any supplied
    // pattern matches. This mirrors the legacy Perl implementation.
    const bool anyMatch = std::any_of(
        filter.patterns.begin(), filter.patterns.end(),
        [&](const auto& pattern) {
            return core::patternMatchesSpecies(pattern, species);
        });
    return filter.include ? anyMatch : !anyMatch;
}

using ExpressionSubstitutions = std::map<std::string, compile::ResolvedExpression>;

compile::ResolvedExpression substituteFunctionArguments(
    const compile::ResolvedExpression& expression,
    const ExpressionSubstitutions& substitutions) {
    if (expression.kind == compile::ResolvedExpressionKind::LocalRef) {
        const auto found = substitutions.find(expression.localName);
        if (found != substitutions.end()) return found->second;
    }

    auto result = expression;
    for (auto& argument : result.arguments) {
        argument = substituteFunctionArguments(argument, substitutions);
    }
    return result;
}

std::optional<double> finiteValue(double value) {
    if (!std::isfinite(value)) return std::nullopt;
    return value;
}

std::optional<double> evaluateStructuralExpression(
    const compile::ResolvedExpression& expression,
    const compile::CompiledModel& model,
    const compile::CompiledRuleDirection& direction,
    const std::vector<RuntimeObservable>& localObservables,
    const ast::RateCandidateContext& candidate,
    std::set<std::size_t>& activeFunctions);

std::optional<double> evaluateLocalObservable(
    const compile::ResolvedExpression& expression,
    const compile::CompiledModel& model,
    const compile::CompiledRuleDirection& direction,
    const std::vector<RuntimeObservable>& localObservables,
    const ast::RateCandidateContext& candidate) {
    if (!expression.symbol.has_value() || expression.arguments.size() != 1) {
        return std::nullopt;
    }
    const auto scope = resolveScopeArgument(
        expression.arguments.front(), direction, {});
    if (!scope.has_value()) return std::nullopt;

    const auto observable = std::find_if(
        localObservables.begin(), localObservables.end(), [&](const auto& value) {
            return value.observableIndex == expression.symbol->index &&
                   value.localScopeName == scope->localName &&
                   value.side == scope->side &&
                   value.patternIndex == scope->patternIndex &&
                   value.scopeKind == scope->kind &&
                   value.moleculeOccurrence == scope->moleculeOccurrence;
        });
    if (observable == localObservables.end()) return std::nullopt;

    std::size_t count = 0;
    if (scope->side == compile::PatternSide::Reactant) {
        if (scope->patternIndex >= candidate.speciesGraphs.size() ||
            candidate.speciesGraphs[scope->patternIndex] == nullptr) {
            return std::nullopt;
        }
        const BNGcore::Node* scopedMolecule = nullptr;
        if (scope->kind == compile::LocalScopeKind::Molecule) {
            if (!scope->moleculeOccurrence.has_value() ||
                scope->patternIndex >= candidate.mappedMolecules.size() ||
                *scope->moleculeOccurrence >=
                    candidate.mappedMolecules[scope->patternIndex].size()) {
                return std::nullopt;
            }
            scopedMolecule = candidate.mappedMolecules[scope->patternIndex]
                [*scope->moleculeOccurrence];
            if (scopedMolecule == nullptr) return std::nullopt;
        }
        count = evaluateRuntimeObservableCount(
            *observable, *candidate.speciesGraphs[scope->patternIndex], scopedMolecule);
        return static_cast<double>(count);
    }

    if (candidate.productSpeciesGraphs.size() !=
        candidate.productPatternIndices.size()) {
        return std::nullopt;
    }
    const BNGcore::Node* scopePatternMolecule = nullptr;
    if (scope->kind == compile::LocalScopeKind::Molecule) {
        if (!observable->scopePattern.has_value() ||
            !scope->moleculeOccurrence.has_value()) {
            return std::nullopt;
        }
        std::size_t moleculeIndex = 0;
        for (auto node = observable->scopePattern->getGraph().begin();
             node != observable->scopePattern->getGraph().end(); ++node) {
            if (!isPatternMoleculeNode(**node)) continue;
            if (moleculeIndex++ == *scope->moleculeOccurrence) {
                scopePatternMolecule = *node;
                break;
            }
        }
        if (scopePatternMolecule == nullptr) return std::nullopt;
    }

    bool foundProduct = false;
    for (std::size_t productIndex = 0;
         productIndex < candidate.productSpeciesGraphs.size(); ++productIndex) {
        if (candidate.productPatternIndices[productIndex] != scope->patternIndex ||
            candidate.productSpeciesGraphs[productIndex] == nullptr) {
            continue;
        }
        foundProduct = true;
        const auto* productSpecies = candidate.productSpeciesGraphs[productIndex];
        if (scope->kind == compile::LocalScopeKind::Molecule) {
            const auto resolvedMols = resolveProductScopedMolecules(
                *observable, scopePatternMolecule, *productSpecies, model,
                direction, &candidate);
            if (resolvedMols.empty()) return std::nullopt;

            // A molecule-local scope may still map onto more than one
            // indistinguishable product molecule. Only use its count when every
            // provenance-consistent candidate agrees.
            std::optional<std::size_t> commonMappedCount;
            for (const auto* scopedMolecule : resolvedMols) {
                if (scopedMolecule == nullptr) return std::nullopt;
                const std::size_t mappedCount = evaluateRuntimeObservableCount(
                    *observable, *productSpecies, scopedMolecule);
                if (commonMappedCount.has_value() &&
                    *commonMappedCount != mappedCount) {
                    return std::nullopt;
                }
                commonMappedCount = mappedCount;
            }
            if (!commonMappedCount.has_value()) return std::nullopt;
            count += *commonMappedCount;
            continue;
        }
        count += evaluateRuntimeObservableCount(*observable, *productSpecies, nullptr);
    }
    if (!foundProduct) return std::nullopt;
    return static_cast<double>(count);
}

std::optional<double> evaluateStructuralExpression(
    const compile::ResolvedExpression& expression,
    const compile::CompiledModel& model,
    const compile::CompiledRuleDirection& direction,
    const std::vector<RuntimeObservable>& localObservables,
    const ast::RateCandidateContext& candidate,
    std::set<std::size_t>& activeFunctions) {
    using ExpressionKind = compile::ResolvedExpressionKind;
    using UnaryOp = compile::UnaryOp;
    using BinaryOp = compile::BinaryOp;
    using Builtin = compile::BuiltinFunction;

    switch (expression.kind) {
    case ExpressionKind::Number:
        return finiteValue(expression.numberValue);
    case ExpressionKind::ObservableRef:
        return evaluateLocalObservable(
            expression, model, direction, localObservables, candidate);
    case ExpressionKind::FunctionRef: {
        if (!expression.symbol.has_value()) return std::nullopt;
        const auto functionIndex = expression.symbol->index;
        if (!activeFunctions.insert(functionIndex).second) return std::nullopt;
        const auto* function = model.function(
            compile::FunctionId::fromDenseIndex(functionIndex));
        if (function == nullptr ||
            function->arguments.size() != expression.arguments.size()) {
            activeFunctions.erase(functionIndex);
            return std::nullopt;
        }
        ExpressionSubstitutions substitutions;
        for (std::size_t index = 0; index < function->arguments.size(); ++index) {
            substitutions.emplace(function->arguments[index], expression.arguments[index]);
        }
        const auto body = substituteFunctionArguments(
            function->expression, substitutions);
        const auto value = evaluateStructuralExpression(
            body, model, direction, localObservables, candidate, activeFunctions);
        activeFunctions.erase(functionIndex);
        return value;
    }
    case ExpressionKind::Unary: {
        if (expression.arguments.size() != 1 || !expression.unaryOp.has_value()) {
            return std::nullopt;
        }
        const auto value = evaluateStructuralExpression(
            expression.arguments.front(), model, direction,
            localObservables, candidate, activeFunctions);
        if (!value.has_value()) return std::nullopt;
        switch (*expression.unaryOp) {
        case UnaryOp::Plus: return value;
        case UnaryOp::Negate: return finiteValue(-*value);
        case UnaryOp::LogicalNot: return *value == 0.0 ? 1.0 : 0.0;
        case UnaryOp::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case ExpressionKind::Binary: {
        if (expression.arguments.size() != 2 || !expression.binaryOp.has_value()) {
            return std::nullopt;
        }
        const auto op = *expression.binaryOp;
        const auto lhs = evaluateStructuralExpression(
            expression.arguments[0], model, direction,
            localObservables, candidate, activeFunctions);
        if (op == BinaryOp::LogicalAnd && lhs.has_value() && *lhs == 0.0) return 0.0;
        if (op == BinaryOp::LogicalOr && lhs.has_value() && *lhs != 0.0) return 1.0;
        const auto rhs = evaluateStructuralExpression(
            expression.arguments[1], model, direction,
            localObservables, candidate, activeFunctions);
        if (op == BinaryOp::LogicalAnd) {
            if (rhs.has_value() && *rhs == 0.0) return 0.0;
            if (lhs.has_value() && rhs.has_value()) return 1.0;
            return std::nullopt;
        }
        if (op == BinaryOp::LogicalOr) {
            if (rhs.has_value() && *rhs != 0.0) return 1.0;
            if (lhs.has_value() && rhs.has_value()) return 0.0;
            return std::nullopt;
        }
        if (!lhs.has_value() || !rhs.has_value()) return std::nullopt;
        switch (op) {
        case BinaryOp::Add: return finiteValue(*lhs + *rhs);
        case BinaryOp::Subtract: return finiteValue(*lhs - *rhs);
        case BinaryOp::Multiply: return finiteValue(*lhs * *rhs);
        case BinaryOp::Divide:
            return *rhs == 0.0 ? std::nullopt : finiteValue(*lhs / *rhs);
        case BinaryOp::Modulo:
            return *rhs == 0.0 ? std::nullopt : finiteValue(std::fmod(*lhs, *rhs));
        case BinaryOp::Power: return finiteValue(std::pow(*lhs, *rhs));
        case BinaryOp::Less: return *lhs < *rhs ? 1.0 : 0.0;
        case BinaryOp::LessEqual: return *lhs <= *rhs ? 1.0 : 0.0;
        case BinaryOp::Greater: return *lhs > *rhs ? 1.0 : 0.0;
        case BinaryOp::GreaterEqual: return *lhs >= *rhs ? 1.0 : 0.0;
        case BinaryOp::Equal: return *lhs == *rhs ? 1.0 : 0.0;
        case BinaryOp::NotEqual: return *lhs != *rhs ? 1.0 : 0.0;
        case BinaryOp::LogicalXor:
            return ((*lhs != 0.0) != (*rhs != 0.0)) ? 1.0 : 0.0;
        case BinaryOp::LogicalAnd:
        case BinaryOp::LogicalOr:
        case BinaryOp::Unknown: return std::nullopt;
        }
        return std::nullopt;
    }
    case ExpressionKind::BuiltinCall: {
        if (!expression.builtin.has_value()) return std::nullopt;
        if (*expression.builtin == Builtin::If) {
            if (expression.arguments.size() != 3) return std::nullopt;
            const auto condition = evaluateStructuralExpression(
                expression.arguments[0], model, direction,
                localObservables, candidate, activeFunctions);
            if (condition.has_value()) {
                return evaluateStructuralExpression(
                    expression.arguments[*condition == 0.0 ? 2 : 1], model,
                    direction, localObservables, candidate, activeFunctions);
            }
            const auto whenTrue = evaluateStructuralExpression(
                expression.arguments[1], model, direction,
                localObservables, candidate, activeFunctions);
            const auto whenFalse = evaluateStructuralExpression(
                expression.arguments[2], model, direction,
                localObservables, candidate, activeFunctions);
            if (whenTrue.has_value() && whenFalse.has_value() &&
                *whenTrue == *whenFalse) {
                return whenTrue;
            }
            return std::nullopt;
        }

        std::vector<double> values;
        values.reserve(expression.arguments.size());
        for (const auto& argument : expression.arguments) {
            const auto value = evaluateStructuralExpression(
                argument, model, direction, localObservables,
                candidate, activeFunctions);
            if (!value.has_value()) return std::nullopt;
            values.push_back(*value);
        }
        const auto unary = [&](auto function) -> std::optional<double> {
            if (values.size() != 1) return std::nullopt;
            return finiteValue(function(values.front()));
        };
        switch (*expression.builtin) {
        case Builtin::Abs: return unary(static_cast<double (*)(double)>(std::fabs));
        case Builtin::Ceil: return unary(static_cast<double (*)(double)>(std::ceil));
        case Builtin::Cos: return unary(static_cast<double (*)(double)>(std::cos));
        case Builtin::Cosh: return unary(static_cast<double (*)(double)>(std::cosh));
        case Builtin::Exp: return unary(static_cast<double (*)(double)>(std::exp));
        case Builtin::Floor: return unary(static_cast<double (*)(double)>(std::floor));
        case Builtin::Ln: return unary(static_cast<double (*)(double)>(std::log));
        case Builtin::Log10: return unary(static_cast<double (*)(double)>(std::log10));
        case Builtin::Log2: return unary(static_cast<double (*)(double)>(std::log2));
        case Builtin::Sin: return unary(static_cast<double (*)(double)>(std::sin));
        case Builtin::Sqrt: return unary(static_cast<double (*)(double)>(std::sqrt));
        case Builtin::Tan: return unary(static_cast<double (*)(double)>(std::tan));
        case Builtin::E:
            if (values.empty()) return 2.7182818284590452354;
            return std::nullopt;
        case Builtin::Pi:
            if (values.empty()) return std::acos(-1.0);
            return std::nullopt;
        case Builtin::Min:
            return values.empty() ? std::nullopt : finiteValue(*std::min_element(values.begin(), values.end()));
        case Builtin::Max:
            return values.empty() ? std::nullopt : finiteValue(*std::max_element(values.begin(), values.end()));
        default: return std::nullopt;
        }
    }
    case ExpressionKind::ParameterRef:
    case ExpressionKind::LocalRef:
    case ExpressionKind::ReactantCountRef:
    case ExpressionKind::TimeRef:
    case ExpressionKind::TableFunction:
    case ExpressionKind::Unresolved:
        return std::nullopt;
    }
    return std::nullopt;
}

bool unboundOnly(const compile::PatternSiteDescriptor& site) {
    const auto unbound = [](compile::BondConstraintKind kind) {
        return kind == compile::BondConstraintKind::Unbound ||
               kind == compile::BondConstraintKind::Unspecified;
    };
    if (!site.bondConstraints.empty()) {
        return std::all_of(site.bondConstraints.begin(), site.bondConstraints.end(),
                           [&](const auto& bond) { return unbound(bond.kind); });
    }
    return unbound(site.bondKind);
}

bool singleExactBondOnly(const compile::PatternSiteDescriptor& site) {
    if (!site.bondConstraints.empty()) {
        return site.bondConstraints.size() == 1 &&
               site.bondConstraints.front().kind == compile::BondConstraintKind::Exact;
    }
    return site.bondKind == compile::BondConstraintKind::Exact;
}

bool sameMoleculeCanonicalUnorderedSites(
    const compile::PatternMoleculeDescriptor& lhs,
    const compile::PatternMoleculeDescriptor& rhs) {
    if (lhs.moleculeTypeId != rhs.moleculeTypeId ||
        lhs.compartment != rhs.compartment ||
        lhs.sites.size() != rhs.sites.size()) {
        return false;
    }
    for (const auto& siteL : lhs.sites) {
        if (!siteL.componentType.has_value()) return false;
        const auto found = std::find_if(
            rhs.sites.begin(), rhs.sites.end(),
            [&](const compile::PatternSiteDescriptor& siteR) {
                return siteR.componentType == siteL.componentType;
            });
        if (found == rhs.sites.end()) return false;
        if (siteL.stateConstraintResolved.kind != found->stateConstraintResolved.kind ||
            siteL.stateConstraintResolved.exact != found->stateConstraintResolved.exact ||
            siteL.stateConstraintResolved.states != found->stateConstraintResolved.states) {
            return false;
        }
    }
    return true;
}

bool sameSingleMoleculePatternCanonical(const compile::Pattern& lhs,
                                        const compile::Pattern& rhs) {
    if (lhs.molecules().size() != 1 || rhs.molecules().size() != 1 ||
        lhs.compartment() != rhs.compartment() ||
        lhs.compartmentIsPrefix() != rhs.compartmentIsPrefix()) {
        return false;
    }
    return sameMoleculeCanonicalUnorderedSites(
        lhs.molecules().front(), rhs.molecules().front());
}

std::optional<double> staticCompiledParameterRate(
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model) {
    if (!direction.rateLaw.has_value() ||
        direction.rateLaw->kind != compile::RateLawKind::Expression ||
        !direction.rateLaw->fullyResolved()) {
        return std::nullopt;
    }
    const auto& expression = direction.rateLaw->resolvedExpression();
    if (expression.kind == compile::ResolvedExpressionKind::Number) {
        return expression.numberValue;
    }
    if (expression.kind != compile::ResolvedExpressionKind::ParameterRef ||
        !expression.symbol.has_value() ||
        expression.symbol->kind != compile::SymbolKind::Parameter) {
        return std::nullopt;
    }
    const auto* parameter = model.parameter(
        compile::ParameterId::fromDenseIndex(expression.symbol->index));
    if (parameter == nullptr || parameter->timeDependent)
        return std::nullopt;
    return parameter->constantValue;
}

bool hasOnlyExplicitUnboundMonomerSeeds(const compile::CompiledModel& model) {
    if (model.seeds().empty() || model.rules().size() != 1 ||
        !model.populationMaps().empty() || !model.populationTypes().empty() ||
        !model.compartments().empty()) {
        return false;
    }

    for (const auto& seed : model.seeds()) {
        const auto& pattern = seed.pattern;
        if (!seed.evaluatedAmount.has_value() || !pattern.isResolved() ||
            pattern.molecules().size() != 1 ||
            !pattern.compartment().empty() || pattern.compartmentIsPrefix()) {
            return false;
        }
        const auto& molecule = pattern.molecules().front();
        if (!molecule.moleculeTypeId.has_value() ||
            !molecule.compartment.empty()) {
            return false;
        }
        const auto* declaration = model.moleculeType(*molecule.moleculeTypeId);
        if (declaration == nullptr || molecule.sites.size() !=
                                         declaration->components.size()) {
            return false;
        }

        std::vector<compile::ComponentTypeId> seenComponents;
        for (const auto& site : molecule.sites) {
            if (!site.componentType.has_value() ||
                declaration->component(*site.componentType) == nullptr ||
                std::find(seenComponents.begin(), seenComponents.end(),
                          *site.componentType) != seenComponents.end() ||
                !unboundOnly(site) ||
                site.stateConstraintResolved.kind !=
                    compile::StateConstraintKind::Exact ||
                !site.stateConstraintResolved.exact.has_value()) {
                return false;
            }
            seenComponents.push_back(*site.componentType);
        }
    }
    return true;
}

bool hasDuplicateComponentNames(const compile::CompiledMoleculeType& type) {
    std::set<std::string> seen;
    for (const auto& comp : type.components) {
        if (!seen.insert(comp.name).second) return true;
    }
    return false;
}

bool qualifiesDirectUnaryStateChange(
    const compile::CompiledRule& rule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model) {
    if (rule.delayExpression().has_value() ||
        rule.resolvedDelayExpression().has_value() || rule.hasDrivingWork() ||
        !rule.modifiers().empty() || !direction.transformationsComplete ||
        direction.reactantPatterns.size() != 1 ||
        direction.productPatterns.size() != 1 ||
        direction.mutations.size() != 1 ||
        !direction.wholeSpeciesDeletions.empty() ||
        !direction.filters.empty() || !direction.localScopes.empty() ||
        !staticCompiledParameterRate(direction, model).has_value() ||
        !hasOnlyExplicitUnboundMonomerSeeds(model)) {
        return false;
    }

    const auto& reactant = direction.reactantPatterns.front();
    const auto& product = direction.productPatterns.front();
    if (!reactant.isResolved() || !product.isResolved() ||
        reactant.molecules().size() != 1 || product.molecules().size() != 1 ||
        reactant.compartment() != product.compartment() ||
        reactant.compartmentIsPrefix() || product.compartmentIsPrefix()) {
        return false;
    }

    const auto& reactantMolecule = reactant.molecules().front();
    const auto& productMolecule = product.molecules().front();
    if (!reactantMolecule.moleculeTypeId.has_value() ||
        reactantMolecule.moleculeTypeId != productMolecule.moleculeTypeId ||
        !reactantMolecule.compartment.empty() ||
        !productMolecule.compartment.empty() ||
        reactantMolecule.sites.empty() ||
        reactantMolecule.sites.size() != productMolecule.sites.size()) {
        return false;
    }

    const auto* moleculeType = model.moleculeType(*reactantMolecule.moleculeTypeId);
    if (moleculeType == nullptr ||
        moleculeType->components.size() != reactantMolecule.sites.size() ||
        hasDuplicateComponentNames(*moleculeType)) {
        return false;
    }

    std::vector<compile::ComponentTypeId> seenComponents;
    std::optional<std::size_t> changedSite;
    for (std::size_t siteIndex = 0; siteIndex < reactantMolecule.sites.size(); ++siteIndex) {
        const auto& from = reactantMolecule.sites[siteIndex];
        const auto& to = productMolecule.sites[siteIndex];
        if (!from.componentType.has_value() ||
            from.componentType != to.componentType ||
            moleculeType->component(*from.componentType) == nullptr ||
            std::find(seenComponents.begin(), seenComponents.end(),
                      *from.componentType) != seenComponents.end() ||
            !unboundOnly(from) || !unboundOnly(to) ||
            from.stateConstraintResolved.kind != compile::StateConstraintKind::Exact ||
            to.stateConstraintResolved.kind != compile::StateConstraintKind::Exact ||
            !from.stateConstraintResolved.exact.has_value() ||
            !to.stateConstraintResolved.exact.has_value()) {
            return false;
        }
        seenComponents.push_back(*from.componentType);
        if (from.stateConstraintResolved.exact != to.stateConstraintResolved.exact) {
            if (changedSite.has_value()) return false;
            changedSite = siteIndex;
        }
    }
    if (!changedSite.has_value()) return false;

    const auto& mutation = direction.mutations.front();
    const auto* productStateName = mutation.newStateId.has_value()
        ? model.stateName(*mutation.newStateId)
        : nullptr;
    return mutation.kind == compile::MutationKind::ChangeState &&
           mutation.source == compile::PatternSiteRef{
               compile::PatternSide::Reactant, 0, 0, *changedSite} &&
           mutation.newStateId.has_value() &&
           productStateName != nullptr &&
           productMolecule.sites[*changedSite].stateConstraintResolved.exact ==
               mutation.newStateId;
}

bool qualifiesDirectUnaryDeletion(
    const compile::CompiledRule& rule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model) {
    if (rule.delayExpression().has_value() ||
        rule.resolvedDelayExpression().has_value() || rule.hasDrivingWork() ||
        !rule.modifiers().empty() || !direction.transformationsComplete ||
        direction.reactantPatterns.size() != 1 ||
        !direction.productPatterns.empty() ||
        !direction.filters.empty() || !direction.localScopes.empty() ||
        !staticCompiledParameterRate(direction, model).has_value() ||
        !model.compartments().empty() || !model.populationMaps().empty() ||
        !model.populationTypes().empty()) {
        return false;
    }

    if (direction.wholeSpeciesDeletions.size() != 1 ||
        direction.wholeSpeciesDeletions.front() != 0) {
        return false;
    }

    for (const auto& mutation : direction.mutations) {
        if (mutation.kind != compile::MutationKind::DeleteMolecule) {
            return false;
        }
    }

    const auto& reactant = direction.reactantPatterns.front();
    if (!reactant.isResolved() || reactant.molecules().size() != 1 ||
        !reactant.compartment().empty() || reactant.compartmentIsPrefix()) {
        return false;
    }

    const auto& reactantMolecule = reactant.molecules().front();
    if (!reactantMolecule.moleculeTypeId.has_value() ||
        !reactantMolecule.compartment.empty()) {
        return false;
    }

    const auto* moleculeType = model.moleculeType(*reactantMolecule.moleculeTypeId);
    if (moleculeType == nullptr ||
        reactantMolecule.sites.size() != moleculeType->components.size()) {
        return false;
    }

    for (const auto& site : reactantMolecule.sites) {
        if (!site.componentType.has_value() ||
            moleculeType->component(*site.componentType) == nullptr ||
            !unboundOnly(site)) {
            return false;
        }
        if (site.stateConstraintResolved.kind != compile::StateConstraintKind::Any &&
            site.stateConstraintResolved.kind != compile::StateConstraintKind::Exact) {
            return false;
        }
    }

    return true;
}

bool qualifiesDirectBinaryBinding(
    const compile::CompiledRule& rule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model) {
    if (rule.delayExpression().has_value() ||
        rule.resolvedDelayExpression().has_value() || rule.hasDrivingWork() ||
        !rule.modifiers().empty() || !direction.transformationsComplete ||
        direction.reactantPatterns.size() != 2 ||
        direction.productPatterns.size() != 1 ||
        !direction.filters.empty() || !direction.localScopes.empty() ||
        !staticCompiledParameterRate(direction, model).has_value() ||
        !model.compartments().empty() || !model.populationMaps().empty() ||
        !model.populationTypes().empty()) {
        return false;
    }

    if (direction.mutations.size() != 1 ||
        direction.mutations.front().kind != compile::MutationKind::AddBond) {
        return false;
    }

    const auto& reactantA = direction.reactantPatterns[0];
    const auto& reactantB = direction.reactantPatterns[1];
    const auto& product = direction.productPatterns[0];

    if (!reactantA.isResolved() || !reactantB.isResolved() || !product.isResolved() ||
        reactantA.molecules().size() != 1 || reactantB.molecules().size() != 1 ||
        product.molecules().size() != 2 ||
        !reactantA.compartment().empty() || !reactantB.compartment().empty() ||
        !product.compartment().empty() ||
        reactantA.compartmentIsPrefix() || reactantB.compartmentIsPrefix() ||
        product.compartmentIsPrefix()) {
        return false;
    }

    const auto& molA = reactantA.molecules().front();
    const auto& molB = reactantB.molecules().front();
    if (!molA.moleculeTypeId.has_value() || !molB.moleculeTypeId.has_value() ||
        !molA.compartment.empty() || !molB.compartment.empty()) {
        return false;
    }

    const auto* typeA = model.moleculeType(*molA.moleculeTypeId);
    const auto* typeB = model.moleculeType(*molB.moleculeTypeId);
    if (typeA == nullptr || typeB == nullptr ||
        molA.sites.size() != typeA->components.size() ||
        molB.sites.size() != typeB->components.size() ||
        hasDuplicateComponentNames(*typeA) ||
        hasDuplicateComponentNames(*typeB)) {
        return false;
    }

    const auto& mutation = direction.mutations.front();
    if (mutation.source.side != compile::PatternSide::Reactant ||
        mutation.partner.side != compile::PatternSide::Reactant) {
        return false;
    }
    const bool standardOrder = (mutation.source.patternIndex == 0 && mutation.partner.patternIndex == 1);
    const bool reverseOrder = (mutation.source.patternIndex == 1 && mutation.partner.patternIndex == 0);
    if (!standardOrder && !reverseOrder) {
        return false;
    }
    const auto siteIndexA = standardOrder ? mutation.source.siteIndex : mutation.partner.siteIndex;
    const auto siteIndexB = standardOrder ? mutation.partner.siteIndex : mutation.source.siteIndex;

    if (siteIndexA >= molA.sites.size() || siteIndexB >= molB.sites.size()) {
        return false;
    }

    for (std::size_t i = 0; i < molA.sites.size(); ++i) {
        const auto& site = molA.sites[i];
        if (!site.componentType.has_value()) return false;
        const auto* comp = typeA->component(*site.componentType);
        if (comp == nullptr || !unboundOnly(site)) {
            return false;
        }
        if (comp->stateNames.size() > 1 &&
            site.stateConstraintResolved.kind != compile::StateConstraintKind::Exact) {
            return false;
        }
    }
    for (std::size_t i = 0; i < molB.sites.size(); ++i) {
        const auto& site = molB.sites[i];
        if (!site.componentType.has_value()) return false;
        const auto* comp = typeB->component(*site.componentType);
        if (comp == nullptr || !unboundOnly(site)) {
            return false;
        }
        if (comp->stateNames.size() > 1 &&
            site.stateConstraintResolved.kind != compile::StateConstraintKind::Exact) {
            return false;
        }
    }

    return true;
}

bool qualifiesDirectBinaryUnbinding(
    const compile::CompiledRule& rule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model) {
    if (rule.delayExpression().has_value() ||
        rule.resolvedDelayExpression().has_value() || rule.hasDrivingWork() ||
        !rule.modifiers().empty() || !direction.transformationsComplete ||
        direction.reactantPatterns.size() != 1 ||
        direction.productPatterns.size() != 2 ||
        !direction.filters.empty() || !direction.localScopes.empty() ||
        !staticCompiledParameterRate(direction, model).has_value() ||
        !model.compartments().empty() || !model.populationMaps().empty() ||
        !model.populationTypes().empty()) {
        return false;
    }

    if (direction.mutations.size() != 1 ||
        direction.mutations.front().kind != compile::MutationKind::DeleteBond) {
        return false;
    }

    const auto& reactant = direction.reactantPatterns[0];
    const auto& prodA = direction.productPatterns[0];
    const auto& prodB = direction.productPatterns[1];

    if (!reactant.isResolved() || !prodA.isResolved() || !prodB.isResolved() ||
        reactant.molecules().size() != 2 || prodA.molecules().size() != 1 ||
        prodB.molecules().size() != 1 ||
        !reactant.compartment().empty() || !prodA.compartment().empty() ||
        !prodB.compartment().empty() ||
        reactant.compartmentIsPrefix() || prodA.compartmentIsPrefix() ||
        prodB.compartmentIsPrefix()) {
        return false;
    }

    const auto& molA = reactant.molecules()[0];
    const auto& molB = reactant.molecules()[1];
    if (!molA.moleculeTypeId.has_value() || !molB.moleculeTypeId.has_value() ||
        !molA.compartment.empty() || !molB.compartment.empty()) {
        return false;
    }
    const auto* typeA = model.moleculeType(*molA.moleculeTypeId);
    const auto* typeB = model.moleculeType(*molB.moleculeTypeId);
    if (typeA == nullptr || typeB == nullptr ||
        molA.sites.size() != typeA->components.size() ||
        molB.sites.size() != typeB->components.size() ||
        hasDuplicateComponentNames(*typeA) ||
        hasDuplicateComponentNames(*typeB)) {
        return false;
    }

    const auto& mutation = direction.mutations.front();
    if (mutation.source.side != compile::PatternSide::Reactant ||
        mutation.partner.side != compile::PatternSide::Reactant ||
        mutation.source.patternIndex != 0 || mutation.partner.patternIndex != 0) {
        return false;
    }
    if (mutation.source.moleculeIndex == mutation.partner.moleculeIndex) {
        return false;
    }

    const auto siteIdxA = (mutation.source.moleculeIndex == 0) ? mutation.source.siteIndex : mutation.partner.siteIndex;
    const auto siteIdxB = (mutation.source.moleculeIndex == 0) ? mutation.partner.siteIndex : mutation.source.siteIndex;

    for (std::size_t i = 0; i < molA.sites.size(); ++i) {
        const auto& site = molA.sites[i];
        if (!site.componentType.has_value()) return false;
        const auto* comp = typeA->component(*site.componentType);
        if (comp == nullptr) return false;
        if (i == siteIdxA) {
            if (!singleExactBondOnly(site)) return false;
        } else if (!unboundOnly(site)) {
            return false;
        }
        if (comp->stateNames.size() > 1 &&
            site.stateConstraintResolved.kind != compile::StateConstraintKind::Exact) {
            return false;
        }
    }
    for (std::size_t i = 0; i < molB.sites.size(); ++i) {
        const auto& site = molB.sites[i];
        if (!site.componentType.has_value()) return false;
        const auto* comp = typeB->component(*site.componentType);
        if (comp == nullptr) return false;
        if (i == siteIdxB) {
            if (!singleExactBondOnly(site)) return false;
        } else if (!unboundOnly(site)) {
            return false;
        }
        if (comp->stateNames.size() > 1 &&
            site.stateConstraintResolved.kind != compile::StateConstraintKind::Exact) {
            return false;
        }
    }

    return true;
}

BNGcore::Node* findSharedBondNode(BNGcore::Node* lhsComponent, BNGcore::Node* rhsComponent) {
    if (lhsComponent == nullptr || rhsComponent == nullptr) return nullptr;
    for (auto lhsEdge = lhsComponent->edges_out_begin(); lhsEdge != lhsComponent->edges_out_end(); ++lhsEdge) {
        if (!isUnaryBondNode(**lhsEdge)) continue;
        for (auto rhsEdge = rhsComponent->edges_out_begin(); rhsEdge != rhsComponent->edges_out_end(); ++rhsEdge) {
            if (*lhsEdge == *rhsEdge) return *lhsEdge;
        }
    }
    return nullptr;
}

void removeUnboundMarkerNodes(BNGcore::PatternGraph& graph, BNGcore::Node* component) {
    std::vector<BNGcore::Node*> toDelete;
    for (auto edge = component->edges_out_begin(); edge != component->edges_out_end(); ++edge) {
        if (isUnaryBondNode(**edge) && (*edge)->get_state() == BNGcore::UNBOUND_STATE) {
            toDelete.push_back(*edge);
        }
    }
    for (auto* node : toDelete) {
        graph.delete_edge(component, node);
        graph.delete_node(node);
    }
}

std::vector<ast::SpeciesGraph> splitConnectedComponents(const BNGcore::PatternGraph& graph) {
    std::vector<ast::SpeciesGraph> result;
    std::set<const BNGcore::Node*> visited;
    for (auto nodeIter = graph.begin(); nodeIter != graph.end(); ++nodeIter) {
        if (visited.count(*nodeIter)) continue;
        std::vector<const BNGcore::Node*> stack{*nodeIter};
        std::vector<const BNGcore::Node*> compNodes;
        while (!stack.empty()) {
            const auto* curr = stack.back();
            stack.pop_back();
            if (!visited.insert(curr).second) continue;
            compNodes.push_back(curr);
            for (auto edge = curr->edges_in_begin(); edge != curr->edges_in_end(); ++edge) {
                if (!visited.count(*edge)) stack.push_back(*edge);
            }
            for (auto edge = curr->edges_out_begin(); edge != curr->edges_out_end(); ++edge) {
                if (!visited.count(*edge)) stack.push_back(*edge);
            }
        }
        BNGcore::PatternGraph compGraph;
        std::map<const BNGcore::Node*, BNGcore::Node*> clones;
        for (const auto* n : compNodes) {
            auto* clone = n->clone();
            compGraph.add_node(clone);
            clones[n] = clone;
        }
        for (const auto* n : compNodes) {
            for (auto edge = n->edges_out_begin(); edge != n->edges_out_end(); ++edge) {
                if (clones.count(*edge)) {
                    compGraph.add_edge(clones.at(n), clones.at(*edge));
                }
            }
        }
        result.emplace_back(std::move(compGraph));
    }
    return result;
}

BNGcore::PatternGraph cloneGraph(const BNGcore::PatternGraph& source) {
    BNGcore::PatternGraph result;
    std::map<const BNGcore::Node*, BNGcore::Node*> clones;
    for (auto node = source.begin(); node != source.end(); ++node) {
        auto* clone = (*node)->clone();
        result.add_node(clone);
        clones[*node] = clone;
    }
    for (auto node = source.begin(); node != source.end(); ++node) {
        for (auto edge = (*node)->edges_out_begin();
             edge != (*node)->edges_out_end(); ++edge) {
            result.add_edge(clones.at(*node), clones.at(*edge));
        }
    }
    return result;
}

} // namespace

struct NetworkRulePlan::Impl {
    std::string name;
    const compile::CompiledRuleDirection& direction;
    const compile::CompiledModel& model;
    bool pruneZeroRates = false;
    std::unique_ptr<LegacyNetworkRuleKernel> kernel;
    std::optional<CompiledComplexRule> compiledComplex;
    std::unique_ptr<CompiledSpeciesIndex> ownedSpeciesIndex;
    compile::BNGcoreLoweringContext& loweringContext;
    bool directSynthesis = false;
    bool directUnaryStateChange = false;
    bool directUnaryDeletion = false;
    bool directBinaryBinding = false;
    bool directBinaryUnbinding = false;
    bool synthesisApplied = false;
    BNGcore::PatternGraph unaryReactantGraph;
    std::size_t unaryChangedSite = 0;
    std::string unaryMoleculeName;
    std::string unaryChangedComponentName;
    std::string unaryProductState;
    std::optional<double> unaryStaticRate;
    std::set<std::size_t> unaryVisitedSpecies;
    BNGcore::PatternGraph deletionReactantGraph;
    std::optional<double> deletionStaticRate;
    std::set<std::size_t> deletionVisitedSpecies;
    bool bindingIsHomodimer = false;
    BNGcore::PatternGraph bindingReactantGraphA;
    BNGcore::PatternGraph bindingReactantGraphB;
    std::string bindingMoleculeNameA;
    std::string bindingComponentNameA;
    std::string bindingMoleculeNameB;
    std::string bindingComponentNameB;
    std::optional<double> bindingStaticRate;
    std::set<std::pair<std::size_t, std::size_t>> bindingVisitedPairs;
    BNGcore::PatternGraph unbindingReactantGraph;
    bool unbindingIsHomodimer = false;
    std::string unbindingMoleculeNameA;
    std::string unbindingComponentNameA;
    std::string unbindingMoleculeNameB;
    std::string unbindingComponentNameB;
    std::optional<double> unbindingStaticRate;
    std::set<std::size_t> unbindingVisitedSpecies;
    std::vector<ast::SpeciesGraph> synthesisProducts;
    std::string directRateLaw = "0";
    std::optional<ast::Expression> directRateExpression;
    std::vector<RuntimeFilter> filters;
    std::vector<RuntimeObservable> localObservables;
    LegacyNetworkRuleHooks hooks;
    std::optional<ast::RateCandidateContext> lastCandidate;
    bool functionProductRate = false;

  Impl(const compile::CompiledRule& compiledRule,
         const compile::CompiledRuleDirection& direction,
         const compile::CompiledModel& model,
         compile::BNGcoreLoweringContext& context,
         bool reverseDirection,
         bool pruneZeroRates,
         const CompiledModelSchema* sharedSchema)
        : name(reverseDirection ? std::string("_reverse__") + compiledRule.name()
                                : compiledRule.name()),
          direction(direction),
          model(model),
          pruneZeroRates(pruneZeroRates),
          loweringContext(context),
          directSynthesis(direction.reactantPatterns.empty() &&
                          direction.localScopes.empty() &&
                          model.compartments().empty() &&
                          !compiledRule.delayExpression().has_value() &&
                          !compiledRule.resolvedDelayExpression().has_value() &&
                          !compiledRule.hasDrivingWork()),
          directUnaryStateChange(false),
          directUnaryDeletion(!directSynthesis &&
              qualifiesDirectUnaryDeletion(compiledRule, direction, model)),
          directBinaryBinding(false),
          directBinaryUnbinding(false),
          filters(lowerFilters(direction, context)),
          localObservables(lowerLocalObservableDependencies(
            compiledRule, direction, model, context, reverseDirection)),
        functionProductRate([&]() {
          if (!direction.rateLaw.has_value())
            return false;
          std::set<std::size_t> activeFunctions;
          return expressionUsesFunctionProduct(
              direction.rateLaw->resolvedExpression(), model, activeFunctions);
        }()) {
        if (!directSynthesis && !directUnaryDeletion) {
            if (!pruneZeroRates) {
                const CompiledModelSchema* schemaPtr = sharedSchema;
                std::optional<CompiledModelSchema> localSchema;
                if (schemaPtr == nullptr) {
                    localSchema.emplace(model, context);
                    schemaPtr = &*localSchema;
                }
                compiledComplex = CompiledComplexRule::tryCompile(
                    compiledRule, direction, model, *schemaPtr, name,
                    reverseDirection, pruneZeroRates,
                    /*allowBimolecular=*/true, /*allowDuplicateSites=*/true);
            }
            if (!compiledComplex.has_value()) {
                directUnaryStateChange = qualifiesDirectUnaryStateChange(
                    compiledRule, direction, model);
                directBinaryBinding = !directUnaryStateChange &&
                    qualifiesDirectBinaryBinding(compiledRule, direction, model);
                directBinaryUnbinding = !directUnaryStateChange && !directBinaryBinding &&
                    qualifiesDirectBinaryUnbinding(compiledRule, direction, model);
            }
        }
        if (directSynthesis) {
            synthesisProducts.reserve(direction.productPatterns.size());
            for (const auto& pattern : direction.productPatterns) {
                synthesisProducts.push_back(
                    compile::lowerPatternToSpeciesGraph(pattern, context));
            }
            if (direction.rateLaw.has_value()) {
                auto resolved = model.expandFunctions(
                    direction.rateLaw->resolvedExpression());
                directRateExpression =
                    compile::lowerResolvedExpressionToAst(resolved, model);
                directRateLaw = directRateExpression->toString();
            }
        } else if (directUnaryStateChange) {
            unaryReactantGraph = compile::lowerPatternToBNGcore(
                direction.reactantPatterns.front(), context);
            unaryChangedSite = direction.mutations.front().source.siteIndex;
            unaryProductState = *model.stateName(
                *direction.mutations.front().newStateId);
            const auto& compiledMolecule =
                direction.reactantPatterns.front().molecules().front();
            unaryMoleculeName = model.moleculeType(
                *compiledMolecule.moleculeTypeId)->name;
            unaryChangedComponentName = model.component(
                *compiledMolecule.sites[unaryChangedSite].componentType)->name;
            unaryStaticRate = staticCompiledParameterRate(direction, model);
            auto resolved = model.expandFunctions(
                direction.rateLaw->resolvedExpression());
            directRateExpression =
                compile::lowerResolvedExpressionToAst(resolved, model);
            directRateLaw = directRateExpression->toString();
        } else if (directUnaryDeletion) {
            deletionReactantGraph = compile::lowerPatternToBNGcore(
                direction.reactantPatterns.front(), context);
            deletionStaticRate = staticCompiledParameterRate(direction, model);
            if (direction.rateLaw.has_value()) {
                auto resolved = model.expandFunctions(
                    direction.rateLaw->resolvedExpression());
                directRateExpression =
                    compile::lowerResolvedExpressionToAst(resolved, model);
                directRateLaw = directRateExpression->toString();
            }
        } else if (directBinaryBinding) {
            bindingReactantGraphA = compile::lowerPatternToBNGcore(
                direction.reactantPatterns[0], context);
            bindingReactantGraphB = compile::lowerPatternToBNGcore(
                direction.reactantPatterns[1], context);
            const auto& molA = direction.reactantPatterns[0].molecules().front();
            const auto& molB = direction.reactantPatterns[1].molecules().front();
            bindingMoleculeNameA = model.moleculeType(*molA.moleculeTypeId)->name;
            bindingMoleculeNameB = model.moleculeType(*molB.moleculeTypeId)->name;
            const auto& mutation = direction.mutations.front();
            const bool standardOrder = (mutation.source.patternIndex == 0);
            const auto siteA = standardOrder ? mutation.source.siteIndex : mutation.partner.siteIndex;
            const auto siteB = standardOrder ? mutation.partner.siteIndex : mutation.source.siteIndex;
            bindingComponentNameA = model.component(*molA.sites[siteA].componentType)->name;
            bindingComponentNameB = model.component(*molB.sites[siteB].componentType)->name;
            bindingStaticRate = staticCompiledParameterRate(direction, model);
            bindingIsHomodimer =
                sameSingleMoleculePatternCanonical(direction.reactantPatterns[0],
                                                   direction.reactantPatterns[1]) &&
                bindingComponentNameA == bindingComponentNameB;
            if (direction.rateLaw.has_value()) {
                auto resolved = model.expandFunctions(
                    direction.rateLaw->resolvedExpression());
                directRateExpression =
                    compile::lowerResolvedExpressionToAst(resolved, model);
                directRateLaw = directRateExpression->toString();
            }
        } else if (directBinaryUnbinding) {
            unbindingReactantGraph = compile::lowerPatternToBNGcore(
                direction.reactantPatterns.front(), context);
            const auto& molA = direction.reactantPatterns.front().molecules()[0];
            const auto& molB = direction.reactantPatterns.front().molecules()[1];
            unbindingMoleculeNameA = model.moleculeType(*molA.moleculeTypeId)->name;
            unbindingMoleculeNameB = model.moleculeType(*molB.moleculeTypeId)->name;
            const auto& mutation = direction.mutations.front();
            const auto siteA = mutation.source.moleculeIndex == 0 ? mutation.source.siteIndex : mutation.partner.siteIndex;
            const auto siteB = mutation.source.moleculeIndex == 1 ? mutation.source.siteIndex : mutation.partner.siteIndex;
            unbindingComponentNameA = model.component(*molA.sites[siteA].componentType)->name;
            unbindingComponentNameB = model.component(*molB.sites[siteB].componentType)->name;
            unbindingStaticRate = staticCompiledParameterRate(direction, model);
            unbindingIsHomodimer =
                sameMoleculeCanonicalUnorderedSites(molA, molB) &&
                unbindingComponentNameA == unbindingComponentNameB;
            if (direction.rateLaw.has_value()) {
                auto resolved = model.expandFunctions(
                    direction.rateLaw->resolvedExpression());
                directRateExpression =
                    compile::lowerResolvedExpressionToAst(resolved, model);
                directRateLaw = directRateExpression->toString();
            }
        } else if (!compiledComplex.has_value()) {
            const CompiledModelSchema* schemaPtr = sharedSchema;
            std::optional<CompiledModelSchema> localSchema;
            if (schemaPtr == nullptr) {
                localSchema.emplace(model, context);
                schemaPtr = &*localSchema;
            }
            compiledComplex = CompiledComplexRule::tryCompile(
                compiledRule, direction, model, *schemaPtr, name,
                reverseDirection, pruneZeroRates,
                /*allowBimolecular=*/true, /*allowDuplicateSites=*/true);
            if (!compiledComplex.has_value()) {
                kernel = std::make_unique<LegacyNetworkRuleKernel>(
                    compiledRule, direction, model, context, reverseDirection);
            }
        }
        if (!filters.empty()) {
            hooks.reactantFilter = [this](std::size_t patternIndex,
                                          const ast::SpeciesGraph& species) {
                for (const auto& filter : filters) {
                    if (filter.products || filter.patternIndex != patternIndex) continue;
                    if (!passesFilterPatterns(filter, species)) return false;
                }
                return true;
            };
            hooks.productFilter = [this](const std::vector<ast::SpeciesGraph>& products) {
                for (const auto& filter : filters) {
                    if (!filter.products) continue;
                    if (filter.patternIndex >= products.size()) return false;
                    if (!passesFilterPatterns(filter, products[filter.patternIndex])) return false;
                }
                return true;
            };
        }

        std::set<std::string> localScopeNames;
        for (const auto& observable : localObservables) {
            localScopeNames.insert(observable.localScopeName);
        }
        std::set<std::string> declaredLocalScopeNames;
        for (const auto& scope : direction.localScopes) {
            declaredLocalScopeNames.insert(scope.name);
        }
        const bool qualifyLocalScope =
            functionProductRate || localScopeNames.size() > 1 ||
            declaredLocalScopeNames.size() > 1;
        const bool hasProductLocalObservables =
            std::any_of(localObservables.begin(), localObservables.end(),
                        [](const auto& observable) {
                            return observable.side == compile::PatternSide::Product;
                        });
        const bool hasProductLocalScopes =
            std::any_of(direction.localScopes.begin(), direction.localScopes.end(),
                        [](const auto& scope) {
                            return scope.side == compile::PatternSide::Product;
                        });
        if (!localObservables.empty() || !direction.localScopes.empty()) {
            hooks.localRateFingerprint = [this, qualifyLocalScope, localScopeNames](
                std::size_t patternIndex,
                std::size_t moleculeIndex,
                const BNGcore::Node* scopedMolecule,
                const ast::SpeciesGraph& speciesGraph) {
                std::ostringstream out;
                for (const auto& observable : localObservables) {
                    if (observable.side != compile::PatternSide::Reactant)
                        continue;
                    if (observable.patternIndex != patternIndex) continue;
                    if (observable.scopeKind == compile::LocalScopeKind::Molecule &&
                        observable.moleculeOccurrence.has_value() &&
                        *observable.moleculeOccurrence != moleculeIndex) continue;
                    const std::size_t count = evaluateRuntimeObservableCount(
                        observable, speciesGraph, scopedMolecule);
                    if (qualifyLocalScope) {
                        out << observable.localScopeName << "::" << observable.name
                            << '=' << count << ';';
                    } else {
                        out << observable.name << '=' << count << ';';
                    }
                }
                for (const auto& scope : this->direction.localScopes) {
                    if (scope.side != compile::PatternSide::Reactant ||
                        scope.patternIndex != patternIndex ||
                        localScopeNames.count(scope.name) > 0) {
                        continue;
                    }
                    if (scope.kind == compile::LocalScopeKind::Molecule) {
                        if (scope.moleculeOccurrence.has_value() &&
                            *scope.moleculeOccurrence != moleculeIndex) {
                            continue;
                        }
                    } else if (moleculeIndex != 0) {
                        continue;
                    }
                    // Register unused declared scope names so downstream scoped
                    // rate evaluators recognize them as scope identifiers rather
                    // than missing parameters.
                    out << scope.name << "::__scope=0;";
                }
                return out.str();
            };

            if (hasProductLocalObservables || hasProductLocalScopes) {
                hooks.productScopeMatchSignature =
                    [this](std::size_t patternIndex, std::size_t moleculeIndex,
                           const BNGcore::Node* scopedMolecule,
                           const BNGcore::PatternGraph&) {
                        std::ostringstream out;
                        for (const auto& observable : localObservables) {
                            if (observable.side != compile::PatternSide::Product ||
                                !observable.inputPatternIndex.has_value() ||
                                !observable.inputMoleculeOccurrence.has_value()) {
                                continue;
                            }
                            if (*observable.inputPatternIndex != patternIndex ||
                                *observable.inputMoleculeOccurrence != moleculeIndex) {
                                continue;
                            }
                            out << observable.localScopeName << '@'
                                << reinterpret_cast<std::uintptr_t>(scopedMolecule) << ';';
                        }
                        return out.str();
                    };

                hooks.productLocalRateFingerprint =
                    [this, localScopeNames](
                        const std::vector<ast::SpeciesGraph>& products,
                        const std::vector<std::size_t>& productPatternIndices) {
                        const auto candidateSnapshot = lastCandidate;
                        lastCandidate.reset();
                        const ast::RateCandidateContext* candidatePtr =
                            candidateSnapshot.has_value() ? &*candidateSnapshot : nullptr;
                        std::ostringstream out;
                        for (const auto& observable : localObservables) {
                            if (observable.side != compile::PatternSide::Product)
                                continue;
                            if (observable.scopeKind == compile::LocalScopeKind::Molecule &&
                                (!observable.scopePattern ||
                                 !observable.moleculeOccurrence.has_value())) {
                                throw std::runtime_error(
                                    "product local function scope '" +
                                    observable.localScopeName +
                                    "' has no compiled molecule anchor");
                            }

                            const BNGcore::Node* scopePatternMolecule = nullptr;
                            if (observable.scopePattern &&
                                observable.moleculeOccurrence.has_value()) {
                                std::size_t moleculeIndex = 0;
                                for (auto node = observable.scopePattern->getGraph().begin();
                                     node != observable.scopePattern->getGraph().end();
                                     ++node) {
                                    if (!isPatternMoleculeNode(**node)) continue;
                                    if (moleculeIndex++ == *observable.moleculeOccurrence) {
                                        scopePatternMolecule = *node;
                                        break;
                                    }
                                }
                                if (scopePatternMolecule == nullptr) {
                                    throw std::runtime_error(
                                        "product local function scope '" +
                                        observable.localScopeName +
                                        "' refers to a missing product molecule");
                                }
                            }

                            bool foundScopeProduct = false;
                            std::size_t count = 0;
                            for (std::size_t productIndex = 0;
                                 productIndex < products.size() &&
                                 productIndex < productPatternIndices.size();
                                 ++productIndex) {
                                if (productPatternIndices[productIndex] !=
                                    observable.patternIndex) {
                                    continue;
                                }
                                foundScopeProduct = true;
                                const auto& productSpecies = products[productIndex];
                                if (observable.scopeKind ==
                                    compile::LocalScopeKind::Species) {
                                    count += evaluateRuntimeObservableCount(
                                        observable, productSpecies, nullptr);
                                    continue;
                                }

                                const auto resolvedMols = resolveProductScopedMolecules(
                                    observable, scopePatternMolecule, productSpecies,
                                    this->model, this->direction, candidatePtr);
                                if (resolvedMols.empty() || resolvedMols.front() == nullptr) {
                                    continue;
                                }
                                count += evaluateRuntimeObservableCount(
                                    observable, productSpecies, resolvedMols.front());
                            }
                            if (!foundScopeProduct) {
                                throw std::runtime_error(
                                    "product local function scope '" +
                                    observable.localScopeName +
                                    "' has no generated product species");
                            }
                            out << observable.localScopeName << "::" << observable.name
                                << '=' << count << ';';
                        }
                        for (const auto& scope : this->direction.localScopes) {
                            if (scope.side != compile::PatternSide::Product ||
                                localScopeNames.count(scope.name) > 0) {
                                continue;
                            }
                            out << scope.name << "::__scope=0;";
                        }
                        return out.str();
                    };
            }
        }
        if ((pruneZeroRates && direction.rateLaw.has_value()) ||
            hasProductLocalObservables) {
            hooks.rejectZeroRate = [this, hasProductLocalObservables](
                const ast::RateCandidateContext& candidate) {
                if (hasProductLocalObservables &&
                    !candidate.productSpeciesGraphs.empty()) {
                    lastCandidate = candidate;
                }
                if (!this->pruneZeroRates || !this->direction.rateLaw.has_value()) {
                    return false;
                }
                std::set<std::size_t> activeFunctions;
                const auto value = evaluateStructuralExpression(
                    this->direction.rateLaw->resolvedExpression(), this->model,
                    this->direction, localObservables, candidate, activeFunctions);
                return value.has_value() && *value == 0.0;
            };
        }
        if (kernel) kernel->setHooks(hooks);
    }

    std::size_t expandUnaryStateChange(
        ast::SpeciesList& species,
        ast::RxnList& reactions,
        const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
        std::size_t speciesBoundary) {
        std::size_t created = 0;

        for (std::size_t speciesIndex = 0;
             speciesIndex < speciesBoundary && speciesIndex < species.size();
             ++speciesIndex) {
            if (!unaryVisitedSpecies.insert(speciesIndex).second) continue;
            const auto& sourceSpecies = species.get(speciesIndex);
            const auto& sourceGraph = sourceSpecies.getSpeciesGraph();
            if (!sourceSpecies.getCompartment().empty()) continue;
            const bool hasCompartment = std::any_of(
                sourceGraph.getGraph().begin(), sourceGraph.getGraph().end(),
                [](const auto* node) {
                    return isUnaryMoleculeNode(*node) &&
                           !node->get_compartment().empty();
                });
            if (hasCompartment) continue;
            if (!core::patternMatchesSpecies(
                    unaryReactantGraph, sourceGraph.getGraph())) {
                continue;
            }
            if (pruneZeroRates && unaryStaticRate.has_value() &&
                *unaryStaticRate == 0.0) {
                continue;
            }
            auto productGraph = ast::SpeciesGraph(
                cloneGraph(sourceGraph.getGraph()), sourceGraph.getCompartment());
            const bool validOuterShape = std::count_if(
                productGraph.getGraph().begin(), productGraph.getGraph().end(),
                [](const auto* node) { return isUnaryMoleculeNode(*node); }) == 1;
            if (!validOuterShape) continue;

            BNGcore::Node* changedComponent = nullptr;
            for (auto node = productGraph.getGraph().begin();
                 node != productGraph.getGraph().end(); ++node) {
                if ((*node)->get_type().get_type_name() != unaryChangedComponentName)
                    continue;
                bool belongsToTargetMolecule = false;
                for (auto incoming = (*node)->edges_in_begin();
                     incoming != (*node)->edges_in_end(); ++incoming) {
                    if (isUnaryMoleculeNode(**incoming) &&
                        (*incoming)->get_type().get_type_name() == unaryMoleculeName) {
                        belongsToTargetMolecule = true;
                        break;
                    }
                }
                if (!belongsToTargetMolecule) continue;
                if (changedComponent != nullptr) {
                    changedComponent = nullptr;
                    break;
                }
                changedComponent = *node;
            }
            if (changedComponent == nullptr) continue;

            const auto* stateType =
                changedComponent->get_type().get_state_type().asLabelStateType();
            if (stateType == nullptr ||
                !changedComponent->set_state(
                    BNGcore::LabelState(*stateType, unaryProductState))) {
                continue;
            }

            if (productFilter && !productFilter(productGraph)) continue;
            if (hooks.rejectZeroRate) {
                ast::RateCandidateContext candidate;
                candidate.productSpeciesGraphs.push_back(&productGraph);
                candidate.productPatternIndices.push_back(0);
                if (hooks.rejectZeroRate(candidate)) continue;
            }

            ast::Species product(std::move(productGraph), 0.0, false,
                                 sourceSpecies.getCompartment());
            const auto reactantLabel = sourceGraph.canonicalLabel();
            const auto productLabel = product.getSpeciesGraph().canonicalLabel();
            const auto label = name + "|unary|" + reactantLabel + "->" + productLabel;
            std::string exact;
            const auto existing = species.findExact(product, exact);
            const auto productIndex = existing.has_value()
                ? *existing
                : species.addWithExactKey(std::move(product), std::move(exact)).first;
            reactions.add(ast::Rxn(label, {speciesIndex}, {productIndex},
                                   directRateLaw, 1.0, name,
                                   directRateExpression));
            ++created;
        }
        return created;
    }

    std::size_t expandUnaryDeletion(
        ast::SpeciesList& species,
        ast::RxnList& reactions,
        std::size_t speciesBoundary) {
        std::size_t created = 0;

        for (std::size_t speciesIndex = 0;
             speciesIndex < speciesBoundary && speciesIndex < species.size();
             ++speciesIndex) {
            if (!deletionVisitedSpecies.insert(speciesIndex).second) continue;
            const auto& sourceSpecies = species.get(speciesIndex);
            const auto& sourceGraph = sourceSpecies.getSpeciesGraph();
            if (!sourceSpecies.getCompartment().empty()) continue;
            const bool hasCompartment = std::any_of(
                sourceGraph.getGraph().begin(), sourceGraph.getGraph().end(),
                [](const auto* node) {
                    return isUnaryMoleculeNode(*node) &&
                           !node->get_compartment().empty();
                });
            if (hasCompartment) continue;

            const bool isMonomer = std::count_if(
                sourceGraph.getGraph().begin(), sourceGraph.getGraph().end(),
                [](const auto* node) { return isUnaryMoleculeNode(*node); }) == 1;
            if (!isMonomer) continue;

            const auto matchCount = core::countPatternMatches(
                deletionReactantGraph, sourceGraph.getGraph());
            if (matchCount == 0) continue;

            if (pruneZeroRates && deletionStaticRate.has_value() &&
                *deletionStaticRate == 0.0) {
                continue;
            }

            if (hooks.rejectZeroRate) {
                ast::RateCandidateContext candidate;
                candidate.speciesGraphs.push_back(&sourceGraph);
                if (hooks.rejectZeroRate(candidate)) continue;
            }

            const auto label = name + "|" + std::to_string(speciesIndex) + "->";
            // Whole-species deletion consumes the entire species once regardless
            // of duplicate-component automorphisms (matchCount == k!).
            reactions.add(ast::Rxn(label, {speciesIndex}, {},
                                   directRateLaw, 1.0, name,
                                   directRateExpression));
            ++created;
        }
        return created;
    }

    std::size_t expandBinaryBinding(
        ast::SpeciesList& species,
        ast::RxnList& reactions,
        const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
        std::size_t speciesBoundary) {
        std::size_t created = 0;

        for (std::size_t i = 0; i < speciesBoundary && i < species.size(); ++i) {
            if (!species.get(i).getCompartment().empty()) continue;
            const auto& graphA = species.get(i).getSpeciesGraph().getGraph();
            const bool isMonomerA = std::count_if(
                graphA.begin(), graphA.end(),
                [](const auto* node) { return isUnaryMoleculeNode(*node); }) == 1;
            if (!isMonomerA) continue;

            const auto matchCountA = core::countPatternMatches(
                bindingReactantGraphA, graphA);
            if (matchCountA == 0) continue;

            const std::size_t startJ = bindingIsHomodimer ? i : 0;
            for (std::size_t j = startJ; j < speciesBoundary && j < species.size(); ++j) {
                if (!bindingVisitedPairs.insert({i, j}).second) continue;
                if (!species.get(j).getCompartment().empty()) continue;
                const auto& graphB = species.get(j).getSpeciesGraph().getGraph();
                const bool isMonomerB = std::count_if(
                    graphB.begin(), graphB.end(),
                    [](const auto* node) { return isUnaryMoleculeNode(*node); }) == 1;
                if (!isMonomerB) continue;

                const auto matchCountB = core::countPatternMatches(
                    bindingReactantGraphB, graphB);
                if (matchCountB == 0) continue;

                if (pruneZeroRates && bindingStaticRate.has_value() &&
                    *bindingStaticRate == 0.0) {
                    continue;
                }

                if (hooks.rejectZeroRate) {
                    ast::RateCandidateContext candidate;
                    candidate.speciesGraphs.push_back(&species.get(i).getSpeciesGraph());
                    candidate.speciesGraphs.push_back(&species.get(j).getSpeciesGraph());
                    if (hooks.rejectZeroRate(candidate)) continue;
                }

                BNGcore::PatternGraph productGraph;
                std::map<const BNGcore::Node*, BNGcore::Node*> clonesA;
                for (auto n = graphA.begin(); n != graphA.end(); ++n) {
                    auto* c = (*n)->clone();
                    productGraph.add_node(c);
                    clonesA[*n] = c;
                }
                for (auto n = graphA.begin(); n != graphA.end(); ++n) {
                    for (auto e = (*n)->edges_out_begin(); e != (*n)->edges_out_end(); ++e) {
                        productGraph.add_edge(clonesA.at(*n), clonesA.at(*e));
                    }
                }

                std::map<const BNGcore::Node*, BNGcore::Node*> clonesB;
                for (auto n = graphB.begin(); n != graphB.end(); ++n) {
                    auto* c = (*n)->clone();
                    productGraph.add_node(c);
                    clonesB[*n] = c;
                }
                for (auto n = graphB.begin(); n != graphB.end(); ++n) {
                    for (auto e = (*n)->edges_out_begin(); e != (*n)->edges_out_end(); ++e) {
                        productGraph.add_edge(clonesB.at(*n), clonesB.at(*e));
                    }
                }

                BNGcore::Node* compNodeA = nullptr;
                for (const auto& pair : clonesA) {
                    auto* n = pair.second;
                    if (isUnaryComponentNode(*n) && n->get_type().get_type_name() == bindingComponentNameA) {
                        for (auto inc = n->edges_in_begin(); inc != n->edges_in_end(); ++inc) {
                            if (isUnaryMoleculeNode(**inc) && (*inc)->get_type().get_type_name() == bindingMoleculeNameA) {
                                compNodeA = n;
                                break;
                            }
                        }
                        if (compNodeA) break;
                    }
                }

                BNGcore::Node* compNodeB = nullptr;
                for (const auto& pair : clonesB) {
                    auto* n = pair.second;
                    if (isUnaryComponentNode(*n) && n->get_type().get_type_name() == bindingComponentNameB) {
                        for (auto inc = n->edges_in_begin(); inc != n->edges_in_end(); ++inc) {
                            if (isUnaryMoleculeNode(**inc) && (*inc)->get_type().get_type_name() == bindingMoleculeNameB) {
                                compNodeB = n;
                                break;
                            }
                        }
                        if (compNodeB) break;
                    }
                }

                if (!compNodeA || !compNodeB) continue;

                removeUnboundMarkerNodes(productGraph, compNodeA);
                removeUnboundMarkerNodes(productGraph, compNodeB);

                auto* bn = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
                bn->set_state(BNGcore::BOUND_STATE);
                productGraph.add_node(bn);
                productGraph.add_edge(compNodeA, bn);
                productGraph.add_edge(compNodeB, bn);

                ast::SpeciesGraph productSpeciesGraph(std::move(productGraph), "");
                if (productFilter && !productFilter(productSpeciesGraph)) continue;

                ast::Species product(std::move(productSpeciesGraph), 0.0, false);
                const auto spALabel = species.get(i).getSpeciesGraph().canonicalLabel();
                const auto spBLabel = species.get(j).getSpeciesGraph().canonicalLabel();
                const auto productLabel = product.getSpeciesGraph().canonicalLabel();
                std::string exact;
                const auto existing = species.findExact(product, exact);
                const auto productIndex = existing.has_value()
                    ? *existing
                    : species.addWithExactKey(std::move(product), std::move(exact)).first;

                const auto label = name + "|bind|" + spALabel + "+" + spBLabel + "->" + productLabel;
                const double factor = (bindingIsHomodimer && i == j) ? 0.5 : 1.0;
                const double rxnFactor = factor * static_cast<double>(matchCountA * matchCountB);
                reactions.add(ast::Rxn(label, {i, j}, {productIndex},
                                       directRateLaw, rxnFactor, name,
                                       directRateExpression));
                ++created;
            }
        }
        return created;
    }

    std::size_t expandBinaryUnbinding(
        ast::SpeciesList& species,
        ast::RxnList& reactions,
        const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
        std::size_t speciesBoundary) {
        std::size_t created = 0;
        const double factor = unbindingIsHomodimer ? 0.5 : 1.0;

        for (std::size_t i = 0; i < speciesBoundary && i < species.size(); ++i) {
            if (!unbindingVisitedSpecies.insert(i).second) continue;
            if (!species.get(i).getCompartment().empty()) continue;
            const auto& sourceGraph = species.get(i).getSpeciesGraph().getGraph();

            const bool isDimer = std::count_if(
                sourceGraph.begin(), sourceGraph.end(),
                [](const auto* node) { return isUnaryMoleculeNode(*node); }) == 2;
            if (!isDimer) continue;

            const auto matchCount = core::countPatternMatches(
                unbindingReactantGraph, sourceGraph);
            if (matchCount == 0) continue;

            if (pruneZeroRates && unbindingStaticRate.has_value() &&
                *unbindingStaticRate == 0.0) {
                continue;
            }

            if (hooks.rejectZeroRate) {
                ast::RateCandidateContext candidate;
                candidate.speciesGraphs.push_back(&species.get(i).getSpeciesGraph());
                if (hooks.rejectZeroRate(candidate)) continue;
            }

            BNGcore::PatternGraph aggregate = cloneGraph(sourceGraph);

            BNGcore::Node* compNodeA = nullptr;
            BNGcore::Node* compNodeB = nullptr;
            BNGcore::Node* sharedBond = nullptr;

            for (auto nA = aggregate.begin(); nA != aggregate.end(); ++nA) {
                if (!isUnaryComponentNode(**nA) || (*nA)->get_type().get_type_name() != unbindingComponentNameA)
                    continue;
                bool isMolA = false;
                for (auto inc = (*nA)->edges_in_begin(); inc != (*nA)->edges_in_end(); ++inc) {
                    if (isUnaryMoleculeNode(**inc) && (*inc)->get_type().get_type_name() == unbindingMoleculeNameA) {
                        isMolA = true;
                        break;
                    }
                }
                if (!isMolA) continue;

                for (auto nB = aggregate.begin(); nB != aggregate.end(); ++nB) {
                    if (*nA == *nB) continue;
                    if (!isUnaryComponentNode(**nB) || (*nB)->get_type().get_type_name() != unbindingComponentNameB)
                        continue;
                    bool isMolB = false;
                    for (auto inc = (*nB)->edges_in_begin(); inc != (*nB)->edges_in_end(); ++inc) {
                        if (isUnaryMoleculeNode(**inc) && (*inc)->get_type().get_type_name() == unbindingMoleculeNameB) {
                            isMolB = true;
                            break;
                        }
                    }
                    if (!isMolB) continue;

                    auto* b = findSharedBondNode(*nA, *nB);
                    if (b != nullptr) {
                        compNodeA = *nA;
                        compNodeB = *nB;
                        sharedBond = b;
                        break;
                    }
                }
                if (sharedBond != nullptr) break;
            }

            if (!sharedBond || !compNodeA || !compNodeB) continue;

            aggregate.delete_edge(compNodeA, sharedBond);
            aggregate.delete_edge(compNodeB, sharedBond);
            aggregate.delete_node(sharedBond);

            auto* mA = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            mA->set_state(BNGcore::UNBOUND_STATE);
            aggregate.add_node(mA);
            aggregate.add_edge(compNodeA, mA);

            auto* mB = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            mB->set_state(BNGcore::UNBOUND_STATE);
            aggregate.add_node(mB);
            aggregate.add_edge(compNodeB, mB);

            auto products = splitConnectedComponents(aggregate);
            if (products.size() != 2) continue;

            const auto reactantLabel = species.get(i).getSpeciesGraph().canonicalLabel();
            bool filtered = false;
            std::vector<std::string> productLabels;
            std::vector<ast::Species> productSpecies;
            for (auto& prodGraph : products) {
                if (productFilter && !productFilter(prodGraph)) {
                    filtered = true;
                    break;
                }
                ast::Species prod(std::move(prodGraph), 0.0, false);
                productLabels.push_back(prod.getSpeciesGraph().canonicalLabel());
                productSpecies.push_back(std::move(prod));
            }
            if (filtered) continue;

            std::vector<std::size_t> productIndices;
            productIndices.reserve(productSpecies.size());
            for (auto& prod : productSpecies) {
                std::string exact;
                const auto existing = species.findExact(prod, exact);
                const auto pIdx = existing.has_value()
                    ? *existing
                    : species.addWithExactKey(std::move(prod), std::move(exact)).first;
                productIndices.push_back(pIdx);
            }

            const auto label = name + "|unbind|" + reactantLabel + "->" +
                               productLabels[0] + "+" + productLabels[1];
            const double rxnFactor = factor * static_cast<double>(matchCount);
            reactions.add(ast::Rxn(label, {i}, std::move(productIndices),
                                   directRateLaw, rxnFactor, name,
                                   directRateExpression));
            ++created;
        }
        return created;
    }
};

NetworkRulePlan::NetworkRulePlan(
    const compile::CompiledRule& rule,
    const compile::CompiledRuleDirection& direction,
    const compile::CompiledModel& model,
    compile::BNGcoreLoweringContext& loweringContext,
    bool reverseDirection,
    bool pruneZeroRates,
    const CompiledModelSchema* sharedSchema)
    : impl_(std::make_unique<Impl>(
          rule, direction, model, loweringContext, reverseDirection,
          pruneZeroRates, sharedSchema)) {}

NetworkRulePlan::~NetworkRulePlan() = default;
NetworkRulePlan::NetworkRulePlan(NetworkRulePlan&&) noexcept = default;
NetworkRulePlan& NetworkRulePlan::operator=(NetworkRulePlan&&) noexcept = default;

const std::string& NetworkRulePlan::name() const noexcept {
    return impl_->kernel ? impl_->kernel->name() : impl_->name;
}

bool NetworkRulePlan::usesLegacyKernel() const noexcept {
    return static_cast<bool>(impl_->kernel);
}

void NetworkRulePlan::setPreCheckPureBinaryMerge(
    std::function<bool(std::size_t, std::size_t)> fn) {
    if (impl_->compiledComplex.has_value()) {
        impl_->compiledComplex->setPreCheckPureBinaryMerge(fn);
    }
    if (impl_->kernel != nullptr) {
        impl_->kernel->setPreCheckPureBinaryMerge(std::move(fn));
    }
}

void NetworkRulePlan::clearPatternMatchCache() {
    if (impl_->kernel) impl_->kernel->clearPatternMatchCache();
    if (impl_->compiledComplex) impl_->compiledComplex->clearCache();
    impl_->ownedSpeciesIndex.reset();
    impl_->unaryVisitedSpecies.clear();
    impl_->deletionVisitedSpecies.clear();
    impl_->bindingVisitedPairs.clear();
    impl_->unbindingVisitedSpecies.clear();
}

std::size_t NetworkRulePlan::expand(
    ast::SpeciesList& species,
    ast::RxnList& reactions,
    std::size_t currentIteration,
    const std::function<bool(const ast::SpeciesGraph&)>& productFilter,
    std::size_t speciesBoundary,
    CompiledSpeciesIndex* speciesIndex) {
    if (impl_->directSynthesis) {
        if (impl_->synthesisApplied) return 0;
        impl_->synthesisApplied = true;

        std::vector<std::size_t> productIndices;
        std::vector<std::string> productLabels;
        std::vector<ast::SpeciesGraph> productGraphs;
        productGraphs.reserve(impl_->synthesisProducts.size());
        productIndices.reserve(impl_->synthesisProducts.size());
        productLabels.reserve(impl_->synthesisProducts.size());
        for (std::size_t productIndex = 0;
             productIndex < impl_->synthesisProducts.size(); ++productIndex) {
            const auto& source = impl_->synthesisProducts[productIndex];
            BNGcore::PatternGraph graph;
            std::map<const BNGcore::Node*, BNGcore::Node*> clones;
            for (auto node = source.getGraph().begin();
                 node != source.getGraph().end(); ++node) {
                auto* clone = (*node)->clone();
                graph.add_node(clone);
                clones[*node] = clone;
            }
            for (auto node = source.getGraph().begin();
                 node != source.getGraph().end(); ++node) {
                for (auto edge = (*node)->edges_out_begin();
                     edge != (*node)->edges_out_end(); ++edge) {
                    graph.add_edge(clones.at(*node), clones.at(*edge));
                }
            }
            ast::SpeciesGraph productGraph(std::move(graph), source.getCompartment());
            bool accepted = !productFilter || productFilter(productGraph);
            for (const auto& filter : impl_->filters) {
                if (!filter.products || filter.patternIndex != productIndex) continue;
                if (!passesFilterPatterns(filter, productGraph)) accepted = false;
            }
            if (!accepted) return 0;
            productGraphs.push_back(std::move(productGraph));
        }
        if (impl_->hooks.rejectZeroRate) {
            ast::RateCandidateContext candidate;
            candidate.productSpeciesGraphs.reserve(productGraphs.size());
            for (const auto& product : productGraphs) {
                candidate.productSpeciesGraphs.push_back(&product);
            }
            for (std::size_t index = 0; index < productGraphs.size(); ++index) {
                candidate.productPatternIndices.push_back(index);
            }
            if (impl_->hooks.rejectZeroRate(candidate)) return 0;
        }

        for (std::size_t productIndex = 0; productIndex < productGraphs.size();
             ++productIndex) {
            const auto& source = impl_->synthesisProducts[productIndex];
            ast::Species product(std::move(productGraphs[productIndex]), 0.0, false,
                                 source.getCompartment());
            std::string exact;
            const auto existing = species.findExact(product, exact);
            const auto index = existing.has_value()
                ? *existing
                : species.addWithExactKey(std::move(product), std::move(exact)).first;
            productLabels.push_back(species.get(index).getSpeciesGraph().canonicalLabel());
            productIndices.push_back(index);
        }
        std::sort(productLabels.begin(), productLabels.end());
        std::sort(productIndices.begin(), productIndices.end());
        std::string productLabel;
        for (const auto& label : productLabels) productLabel += label + ";";
        const std::string label = name() + "|synth->" + productLabel;
        reactions.add(ast::Rxn(label, {}, std::move(productIndices),
                               impl_->directRateLaw, 1.0, name(),
                               impl_->directRateExpression));
        return 1;
    }
    if (impl_->directUnaryStateChange) {
        return impl_->expandUnaryStateChange(
            species, reactions, productFilter, speciesBoundary);
    }
    if (impl_->directUnaryDeletion) {
        return impl_->expandUnaryDeletion(
            species, reactions, speciesBoundary);
    }
    if (impl_->directBinaryBinding) {
        return impl_->expandBinaryBinding(
            species, reactions, productFilter, speciesBoundary);
    }
    if (impl_->directBinaryUnbinding) {
        return impl_->expandBinaryUnbinding(
            species, reactions, productFilter, speciesBoundary);
    }
    if (impl_->compiledComplex.has_value()) {
        if (speciesIndex == nullptr) {
            if (!impl_->ownedSpeciesIndex) {
                impl_->ownedSpeciesIndex = std::make_unique<CompiledSpeciesIndex>(
                    impl_->model, impl_->loweringContext);
            }
            speciesIndex = impl_->ownedSpeciesIndex.get();
        }
        return impl_->compiledComplex->expand(
            species, reactions, productFilter, speciesBoundary, *speciesIndex);
    }
    return impl_->kernel->expand(
        species, reactions, currentIteration, productFilter, speciesBoundary);
}

std::vector<NetworkRulePlan> lowerNetworkRules(
    const compile::CompiledModel& model,
    compile::BNGcoreLoweringContext& loweringContext,
    bool pruneZeroRates,
    const CompiledModelSchema* sharedSchema) {
    std::vector<NetworkRulePlan> result;
    for (const auto& rule : model.rules()) {
        // The compatibility execution object derives its internal edit caches
        // from the already-resolved reactant/product graphs. Therefore a
        // conservative/incomplete compiler mutation summary does not require
        // falling back to the original AST rule.
        result.emplace_back(rule, rule.forward(), model, loweringContext, false,
                            pruneZeroRates, sharedSchema);
        if (rule.reverse().has_value())
            result.emplace_back(rule, *rule.reverse(), model, loweringContext, true,
                                pruneZeroRates, sharedSchema);
    }
    return result;
}

} // namespace bng::engine
