#include "engine/NetworkGenerator.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <stdexcept>

#include "compile/LegacyAstLowering.hpp"
#include "compile/PatternLowering.hpp"
#include "compile/UnitAnalysis.hpp"
#include "engine/CompiledSpeciesIndex.hpp"
#include "engine/NetworkRulePlan.hpp"
#include "io/NetWriter.hpp"

namespace bng::engine {

namespace {

std::size_t maxIterations(const compile::SimulationProtocol& protocol) {
    for (const auto& action : protocol.actions) {
        if (!action.generateNetworkOptions.has_value()) {
            continue;
        }
        const auto& options = *action.generateNetworkOptions;
        if (options.maxIterationsDiagnostic.has_value()) {
            throw std::runtime_error(options.maxIterationsDiagnostic->message);
        }
        if (options.maxIterations.has_value()) {
            return *options.maxIterations;
        }
    }
    return 100;
}

compile::ProtocolAction::GenerateNetworkOptions::MaxStoichLimits parseMaxStoich(
    const compile::SimulationProtocol& protocol) {
    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") {
            continue;
        }
        if (!action.generateNetworkOptions.has_value()) {
            continue;
        }
        const auto& options = *action.generateNetworkOptions;
        if (options.maxStoichDiagnostic.has_value()) {
            throw std::runtime_error(options.maxStoichDiagnostic->message);
        }
        if (options.maxStoich.has_value()) {
            // Preserve the existing first-action-wins behavior, including an
            // explicitly empty map.
            return *options.maxStoich;
        }
    }
    return {};
}

bool parseBooleanLike(std::string text) {
    text.erase(std::remove_if(text.begin(), text.end(), [](unsigned char c) {
        return std::isspace(c) != 0;
    }), text.end());
    if (text.size() >= 2 && ((text.front() == '"' && text.back() == '"') || (text.front() == '\'' && text.back() == '\''))) {
        text = text.substr(1, text.size() - 2);
    }
    const auto caseInsensitiveEqual = [](const std::string& value, std::string_view expected) {
        if (value.size() != expected.size()) return false;
        return std::equal(value.begin(), value.end(), expected.begin(), [](char lhs, char rhs) {
            return std::tolower(static_cast<unsigned char>(lhs)) ==
                   std::tolower(static_cast<unsigned char>(rhs));
        });
    };
    return caseInsensitiveEqual(text, "1") ||
           caseInsensitiveEqual(text, "true") ||
           caseInsensitiveEqual(text, "yes") ||
           caseInsensitiveEqual(text, "on");
}

std::optional<double> parseMaxAgg(const compile::SimulationProtocol& protocol) {
    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") {
            continue;
        }
        if (!action.generateNetworkOptions.has_value()) {
            continue;
        }
        const auto& options = *action.generateNetworkOptions;
        if (options.maxAggregateDiagnostic.has_value()) {
            throw std::runtime_error(options.maxAggregateDiagnostic->message);
        }
        if (!options.maxAggregate.has_value()) {
            continue;
        }
        return options.maxAggregate;
    }
    return std::nullopt;
}

bool parsePrintIter(const compile::SimulationProtocol& protocol) {
    const char* envFlag = std::getenv("BNG_CPP_PROGRESS");
    if (envFlag != nullptr && *envFlag != '\0') {
        return parseBooleanLike(envFlag);
    }

    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") {
            continue;
        }
        const auto found = action.arguments.find("print_iter");
        if (found != action.arguments.end()) {
            return parseBooleanLike(found->second);
        }
    }
    return false;
}

bool parseCheckIso(const compile::SimulationProtocol& protocol) {
    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") {
            continue;
        }
        const auto found = action.arguments.find("check_iso");
        if (found == action.arguments.end()) {
            continue;
        }
        // Default is true (enabled). Only disable if explicitly set to 0/false.
        return parseBooleanLike(found->second);
    }
    return true;  // default: isomorphism checking enabled
}

bool parseZeroRatePruning(const compile::SimulationProtocol& protocol) {
    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") continue;
        const auto found = action.arguments.find("prune_zero_rates");
        if (found != action.arguments.end()) return parseBooleanLike(found->second);
    }
    return false;
}

bool parsePrintRules(const compile::SimulationProtocol& protocol) {
    const char* envFlag = std::getenv("BNG_CPP_PROGRESS_RULES");
    if (envFlag != nullptr && *envFlag != '\0') {
        return parseBooleanLike(envFlag);
    }

    for (const auto& action : protocol.actions) {
        if (action.name != "generate_network") {
            continue;
        }
        const auto found = action.arguments.find("print_rule_progress");
        if (found != action.arguments.end()) {
            return parseBooleanLike(found->second);
        }
    }
    return false;
}

struct CompiledStoichLimit {
    const BNGcore::NodeType* entityType = nullptr;
    std::string name;
    double limit = 0.0;
};

bool withinCompiledStoichLimits(
    const ast::SpeciesGraph& graph,
    const std::vector<CompiledStoichLimit>& limits) {
    if (limits.empty()) {
        return true;
    }
    const std::size_t nLim = limits.size();
    for (std::size_t i = 0; i < nLim; ++i) {
        if (limits[i].limit < 0.0) {
            return false;
        }
    }
    std::array<std::size_t, 16> stackCounts{};
    std::vector<std::size_t> heapCounts;
    std::size_t* counts = stackCounts.data();
    if (nLim > stackCounts.size()) {
        heapCounts.assign(nLim, 0);
        counts = heapCounts.data();
    }
    for (const BNGcore::Node* node : graph.getGraph().node_vector()) {
        if (node->in_degree() != 0 || node->get_type().is_bond_type()) continue;
        const BNGcore::NodeType* nt = &node->get_type();
        for (std::size_t i = 0; i < nLim; ++i) {
            if (nt == limits[i].entityType ||
                (limits[i].entityType == nullptr && nt->get_type_name() == limits[i].name)) {
                if (static_cast<double>(++counts[i]) > limits[i].limit) {
                    return false;
                }
                break;
            }
        }
    }
    return true;
}

bool withinAggLimit(const ast::SpeciesGraph& graph, double maxAgg) {
    // Count total number of molecules in the species (regardless of type)
    std::size_t totalMolecules = 0;
    for (const BNGcore::Node* node : graph.getGraph().node_vector()) {
        if (node->in_degree() == 0 && !node->get_type().is_bond_type()) {
            if (static_cast<double>(++totalMolecules) > maxAgg) {
                return false;
            }
        }
    }
    return true;
}

units::Unit itemUnit() {
    units::Unit item;
    item.name = "item";
    item.dimension.substance = 1;
    item.baseExponents[units::BaseUnit::Item] = 1;
    return item;
}

units::ConversionContext conversionContext(const compile::CompiledModel& model,
                                           const compile::CompiledSeed& seed) {
    units::ConversionContext context;
    std::string npqError;
    if (const auto resolved = compile::resolveNumberPerQuantityUnit(model, &npqError)) {
        context.numberPerQuantityUnit = *resolved;
    } else if (!npqError.empty()) {
        throw std::runtime_error(npqError);
    }
    if (seed.compartmentId.has_value()) {
        const auto& compartment = model.compartments()[seed.compartmentId->value()];
        context.compartmentVolume = compartment.volume;
        context.volumeUnit = compartment.declaredUnit;
    }
    return context;
}

double normalizeSeedAmountImpl(const compile::CompiledModel& model,
                               const compile::CompiledSeed& seed) {
    if (!seed.evaluatedAmount.has_value() || !seed.declaredUnit.has_value()) {
        return seed.evaluatedAmount.value_or(0.0);
    }

    const auto context = conversionContext(model, seed);
    const auto& unit = *seed.declaredUnit;
    units::ConversionResult converted;
    if (unit.dimension.length < 0 && unit.dimension.length >= -3 &&
        unit.dimension.substance == 1 && unit.dimension.time == 0) {
        if (!context.compartmentVolume.has_value() || !context.volumeUnit.has_value()) {
            throw std::runtime_error(
                "unit-aware concentration seed requires a declared compartment volume unit");
        }
        converted = units::concentrationToItemAmount(
            *seed.evaluatedAmount, unit, *context.compartmentVolume,
            *context.volumeUnit, context);
    } else if (unit.dimension.length == 0 && unit.dimension.time == 0 &&
               unit.dimension.substance == 1) {
        converted = units::convertValue(
            *seed.evaluatedAmount, unit, itemUnit(), context);
    } else {
        throw std::runtime_error(
            "unit-aware seed quantity must be an amount or concentration");
    }
    if (!converted) {
        throw std::runtime_error(
            "unit-aware seed conversion failed for '" + seed.sourcePattern + "': " +
            converted.error);
    }
    return *converted.factor;
}

} // namespace

std::vector<GeneratedNetwork::StoichiometryEntry>
GeneratedNetwork::computeStoichiometry() const {
    const std::size_t nSpecies = species.size();
    const std::size_t nRxns = reactions.size();
    std::map<std::size_t, std::map<std::size_t, int>> stoichMap;

    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = reactions.all()[r];
        for (const auto idx : rxn.getReactants()) {
            if (idx >= nSpecies) {
                throw std::out_of_range(
                    "GeneratedNetwork::computeStoichiometry: reactant species index out of range");
            }
            stoichMap[idx][r] -= 1;
        }
        for (const auto idx : rxn.getProducts()) {
            if (idx >= nSpecies) {
                throw std::out_of_range(
                    "GeneratedNetwork::computeStoichiometry: product species index out of range");
            }
            stoichMap[idx][r] += 1;
        }
    }

    std::vector<StoichiometryEntry> result;
    for (const auto& [specIdx, rxnMap] : stoichMap) {
        StoichiometryEntry entry;
        entry.speciesIndex = specIdx;
        for (const auto& [rxnIdx, coeff] : rxnMap) {
            if (coeff != 0) {
                entry.rxnCoeffs.emplace_back(rxnIdx, coeff);
            }
        }
        if (!entry.rxnCoeffs.empty()) {
            result.push_back(std::move(entry));
        }
    }
    return result;
}

GeneratedNetwork::DelayedStoichiometry
GeneratedNetwork::computeDelayedStoichiometry(
    const std::vector<int>& rxnLagIdx, std::size_t nLags) const {
    const std::size_t nSpecies = species.size();
    const std::size_t nRxns = reactions.size();
    if (rxnLagIdx.size() != nRxns) {
        throw std::invalid_argument(
            "GeneratedNetwork::computeDelayedStoichiometry: rxnLagIdx size does not match reactions size");
    }

    DelayedStoichiometry result;
    result.immediate.resize(nSpecies);
    result.delayed.assign(nSpecies, std::vector<std::map<std::size_t, int>>(nLags));

    const auto validateIndex = [&](std::size_t idx, const char* role) {
        if (idx >= nSpecies) {
            throw std::out_of_range(
                std::string("GeneratedNetwork::computeDelayedStoichiometry: ") +
                role + " species index out of range");
        }
    };

    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = reactions.all()[r];
        const int lag = rxnLagIdx[r];
        if (lag >= 0 && static_cast<std::size_t>(lag) >= nLags) {
            throw std::out_of_range(
                "GeneratedNetwork::computeDelayedStoichiometry: lag slot index out of range");
        }
        if (lag < 0) {
            for (const auto idx : rxn.getReactants()) {
                validateIndex(idx, "reactant");
                result.immediate[idx][r] -= 1;
            }
            for (const auto idx : rxn.getProducts()) {
                validateIndex(idx, "product");
                result.immediate[idx][r] += 1;
            }
        } else if (!rxn.isNonConsuming()) {
            for (const auto idx : rxn.getReactants()) {
                validateIndex(idx, "reactant");
                result.immediate[idx][r] -= 1;
            }
            for (const auto idx : rxn.getProducts()) {
                validateIndex(idx, "product");
                result.delayed[idx][static_cast<std::size_t>(lag)][r] += 1;
            }
        } else {
            for (const auto idx : rxn.getReactants()) {
                validateIndex(idx, "reactant");
                result.delayed[idx][static_cast<std::size_t>(lag)][r] -= 1;
            }
            for (const auto idx : rxn.getProducts()) {
                validateIndex(idx, "product");
                result.delayed[idx][static_cast<std::size_t>(lag)][r] += 1;
            }
        }
    }

    const auto eraseZeros = [](std::map<std::size_t, int>& m) {
        for (auto it = m.begin(); it != m.end();) {
            if (it->second == 0) {
                it = m.erase(it);
            } else {
                ++it;
            }
        }
    };
    for (std::size_t i = 0; i < nSpecies; ++i) {
        eraseZeros(result.immediate[i]);
        for (std::size_t k = 0; k < nLags; ++k) {
            eraseZeros(result.delayed[i][k]);
        }
    }

    return result;
}

NetworkGenerator::NetworkGenerator(ast::Model& model)
    : sourceModel_(&model), document_(model) {}

NetworkGenerator::NetworkGenerator(const compile::Document& document)
    : document_(document) {}

double NetworkGenerator::normalizeSeedAmount(const compile::CompiledModel& model,
                                             const compile::CompiledSeed& seed) {
    return normalizeSeedAmountImpl(model, seed);
}

GeneratedNetwork NetworkGenerator::generateNative(std::size_t maxIter) {
    NetworkGenerationOptions options;
    options.maxIter = maxIter;
    return generateNative(options);
}

GeneratedNetwork NetworkGenerator::generateNative(
    const NetworkGenerationOptions& options) {
    const std::size_t maxIter = options.maxIter;
    // TEMP instrumentation (BNG_NG_TIMING=1), removed before commit.
    using clock = std::chrono::steady_clock;
    const bool ngTiming = std::getenv("BNG_NG_TIMING") != nullptr;
    const auto us = [](clock::time_point a, clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };
    double tContext = 0, tPlans = 0, tSeeds = 0, tExpand = 0, tFilter = 0,
           tSetRules = 0, tTotal = 0;
    std::size_t filterCalls = 0;
    const auto ngT0 = clock::now();

    const auto& compiled = document_.model();
    if (!document_.valid()) {
        std::string detail;
        for (const auto& diagnostic : document_.diagnostics()) {
            if (diagnostic.severity != compile::Severity::Error) continue;
            if (!detail.empty()) detail += "; ";
            if (diagnostic.entity.has_value() && !diagnostic.entity->empty()) {
                detail += *diagnostic.entity + ": ";
            }
            detail += diagnostic.message;
        }
        throw std::runtime_error(
            "cannot generate a network from an invalid compiled BioNetGen model" +
            (detail.empty() ? std::string{} : ": " + detail));
    }

    const auto maxStoich = parseMaxStoich(document_.protocol());
    const auto maxAgg = options.maxAgg.has_value()
        ? options.maxAgg
        : parseMaxAgg(document_.protocol());
    const bool logProgress = parsePrintIter(document_.protocol());
    const bool logRules = parsePrintRules(document_.protocol());
    const bool checkIso = parseCheckIso(document_.protocol());
    const bool pruneZeroRates = parseZeroRatePruning(document_.protocol());

    // Rule expansion reads compartment metadata from its compatibility
    // helpers. Keep that context isolated to this thread and restore it on
    // every exit path, including exceptions.
    std::unordered_map<std::string, int> compDims;
    std::unordered_map<std::string, std::string> compParents;
    for (const auto& comp : compiled.compartments()) {
        compDims[comp.name] = comp.dimension;
        if (!comp.parentName.empty()) compParents[comp.name] = comp.parentName;
    }
    ast::CompartmentContextScope compartmentContext(compDims, compParents);

    GeneratedNetwork network;
    // Runtime graph types belong to this backend lowering context, not the
    // parser AST. The same context is shared by seeds, filters and all rule
    // plans so graph type identity is stable throughout one generation, and
    // the generated network owns it for as long as its graphs are live.
    network.loweringContext =
        std::make_shared<compile::BNGcoreLoweringContext>(compiled);
    auto& loweringContext = *network.loweringContext;

    // TEMP timing: end of phase 1 (protocol parse + compartment + context)
    auto ngMark = clock::now();
    if (ngTiming) { tContext = us(ngT0, ngMark); }

    CompiledSpeciesIndex speciesIndex(compiled, loweringContext);
    auto rulePlans = lowerNetworkRules(compiled, loweringContext, pruneZeroRates,
                                       &speciesIndex.schema());
    for (auto& plan : rulePlans) plan.clearPatternMatchCache();

    // TEMP timing: end of phase 2 (plan lowering + cache clear)
    if (ngTiming) { const auto m = clock::now(); tPlans = us(ngMark, m); ngMark = m; }

    network.species.setCheckIso(checkIso);
    network.seedSpeciesIndices.reserve(compiled.seeds().size());
    for (const auto& seed : compiled.seeds()) {
        if (!seed.evaluatedAmount.has_value()) {
            throw std::runtime_error(
                "network seed amount is not compile-time evaluable for pattern '" +
                seed.sourcePattern + "'");
        }

        auto seedGraph = compile::lowerPatternToSpeciesGraph(seed.pattern, loweringContext);
        const auto& seedComp = seed.compartment;
        if (!seedComp.empty()) {
            for (auto it = seedGraph.getGraph().begin(); it != seedGraph.getGraph().end(); ++it) {
                if ((*it)->in_degree() == 0 && (*it)->get_compartment().empty()) {
                    (*it)->set_compartment(seedComp);
                }
            }
        }
        const double normalizedAmount = NetworkGenerator::normalizeSeedAmount(compiled, seed);
        const auto [existingIndex, inserted] = network.species.add(ast::Species(
            std::move(seedGraph), normalizedAmount, seed.constant, seedComp));
        network.seedSpeciesIndices.push_back(existingIndex);
        if (!inserted) {
            auto& existing = network.species.get(existingIndex);
            if (existing.isConstant() != seed.constant) {
                throw std::runtime_error(
                    "conflicting fixed ($) and free seed species declarations for "
                    "isomorphic species '" + seed.sourcePattern + "'");
            }
            // Merge isomorphic seed species with matching constancy by
            // accumulating their initial amounts so mass is never silently
            // dropped (L3-03-08) while preserving Issue #142 / #167
            // species-identity deduplication and #272 constant-seed semantics.
            existing.setAmount(existing.getAmount() + normalizedAmount);
        }
    }

    // TEMP timing: end of phase 3 (seed lowering)
    if (ngTiming) { const auto m = clock::now(); tSeeds = us(ngMark, m); ngMark = m; }

    if (options.maxSpecies.has_value() &&
        network.species.size() > *options.maxSpecies) {
        throw std::runtime_error(
            "Generated network exceeded max_species budget (" +
            std::to_string(network.species.size()) + " > " +
            std::to_string(*options.maxSpecies) + ")");
    }
    if (options.maxReactions.has_value() &&
        network.reactions.size() > *options.maxReactions) {
        throw std::runtime_error(
            "Generated network exceeded max_reactions budget (" +
            std::to_string(network.reactions.size()) + " > " +
            std::to_string(*options.maxReactions) + ")");
    }

    if (logProgress) {
        std::cerr << "[generate_network] start species=" << network.species.size()
                  << " reactions=" << network.reactions.size()
                  << " max_iter=" << maxIter << '\n';
    }

    const bool hasAnyProductFilter =
        !maxStoich.empty() || maxAgg.has_value() ||
        options.maxSpecies.has_value() || options.maxReactions.has_value();

    std::vector<CompiledStoichLimit> compiledStoichLimits;
    bool hasNegativeStoichLimit = false;
    if (!maxStoich.empty()) {
        compiledStoichLimits.reserve(maxStoich.size());
        const auto& schema = speciesIndex.schema();
        for (const auto& [name, limit] : maxStoich) {
            if (!limit.has_value()) continue;
            if (*limit < 0.0) hasNegativeStoichLimit = true;
            const BNGcore::NodeType* entityType = nullptr;
            const auto it = schema.molNameToId.find(name);
            if (it != schema.molNameToId.end()) {
                entityType = schema.molTypes[it->second].entityType;
            }
            compiledStoichLimits.push_back(CompiledStoichLimit{entityType, name, *limit});
        }
    }

    // Lazily cached per-species molecule counts for O(1) pre-clone max_stoich /
    // max_agg pruning of pure bimolecular merges (avoids cloning/splitting
    // reactant PatternGraphs that are guaranteed to exceed stoich/agg budgets).
    std::vector<std::uint32_t> cachedTotalMols;
    std::vector<std::uint32_t> cachedStoichCounts;
    const std::size_t nStoichLim = compiledStoichLimits.size();
    const bool hasStoichOrAgg = (nStoichLim > 0) || maxAgg.has_value();
    if (hasStoichOrAgg) {
        auto preCheckMerge = [&](std::size_t sp0, std::size_t sp1) -> bool {
            if (hasNegativeStoichLimit) {
                network.generationPrunedSpecies = true;
                return false;
            }
            const std::size_t need = std::max(sp0, sp1) + 1;
            if (need > cachedTotalMols.size()) {
                const std::size_t oldSz = cachedTotalMols.size();
                cachedTotalMols.resize(need, 0);
                if (nStoichLim > 0) {
                    cachedStoichCounts.resize(need * nStoichLim, 0);
                }
                for (std::size_t idx = oldSz; idx < need; ++idx) {
                    std::uint32_t total = 0;
                    std::uint32_t* row = nStoichLim > 0 ? (cachedStoichCounts.data() + idx * nStoichLim) : nullptr;
                    for (const BNGcore::Node* node : network.species.get(idx).getSpeciesGraph().getGraph().node_vector()) {
                        if (node->in_degree() != 0 || node->get_type().is_bond_type()) continue;
                        ++total;
                        if (nStoichLim > 0) {
                            const BNGcore::NodeType* nt = &node->get_type();
                            for (std::size_t i = 0; i < nStoichLim; ++i) {
                                if (nt == compiledStoichLimits[i].entityType ||
                                    (compiledStoichLimits[i].entityType == nullptr &&
                                     nt->get_type_name() == compiledStoichLimits[i].name)) {
                                    ++row[i];
                                    break;
                                }
                            }
                        }
                    }
                    cachedTotalMols[idx] = total;
                }
            }
            if (nStoichLim > 0) {
                const std::uint32_t* r0 = cachedStoichCounts.data() + sp0 * nStoichLim;
                const std::uint32_t* r1 = cachedStoichCounts.data() + sp1 * nStoichLim;
                for (std::size_t i = 0; i < nStoichLim; ++i) {
                    if (static_cast<double>(r0[i] + r1[i]) > compiledStoichLimits[i].limit) {
                        network.generationPrunedSpecies = true;
                        return false;
                    }
                }
            }
            if (maxAgg.has_value() &&
                static_cast<double>(cachedTotalMols[sp0] + cachedTotalMols[sp1]) > *maxAgg) {
                network.generationPrunedSpecies = true;
                return false;
            }
            return true;
        };
        for (auto& plan : rulePlans) {
            plan.setPreCheckPureBinaryMerge(preCheckMerge);
        }
    }

    for (std::size_t iter = 0; iter < maxIter; ++iter) {
        const std::size_t previousSpecies = network.species.size();
        const std::size_t previousReactions = network.reactions.size();
        const std::size_t speciesAtIterStart = network.species.size();

        for (auto& plan : rulePlans) {
            const std::size_t beforeSpecies = network.species.size();
            const std::size_t beforeReactions = network.reactions.size();
            const auto ngE0 = clock::now();
            std::function<bool(const ast::SpeciesGraph&)> filterFn;
            if (hasAnyProductFilter) {
                filterFn = [&](const ast::SpeciesGraph& graph) {
                    const auto ngF0 = ngTiming ? clock::now() : clock::time_point{};
                    bool ok = true;
                    if (!withinCompiledStoichLimits(graph, compiledStoichLimits)) {
                        network.generationPrunedSpecies = true;
                        ok = false;
                    } else if (maxAgg.has_value() && !withinAggLimit(graph, *maxAgg)) {
                        network.generationPrunedSpecies = true;
                        ok = false;
                    } else if (options.maxSpecies.has_value() &&
                               network.species.size() > *options.maxSpecies) {
                        throw std::runtime_error(
                            "Generated network exceeded max_species budget (" +
                            std::to_string(network.species.size()) + " > " +
                            std::to_string(*options.maxSpecies) + ")");
                    } else if (options.maxReactions.has_value() &&
                               network.reactions.size() > *options.maxReactions) {
                        throw std::runtime_error(
                            "Generated network exceeded max_reactions budget (" +
                            std::to_string(network.reactions.size()) + " > " +
                            std::to_string(*options.maxReactions) + ")");
                    }
                    if (ngTiming) { tFilter += us(ngF0, clock::now()); ++filterCalls; }
                    return ok;
                };
            }
            const auto created = plan.expand(
                network.species, network.reactions, iter,
                filterFn,
                speciesAtIterStart,
                &speciesIndex);
            if (ngTiming) tExpand += us(ngE0, clock::now());
            if (options.maxSpecies.has_value() &&
                network.species.size() > *options.maxSpecies) {
                throw std::runtime_error(
                    "Generated network exceeded max_species budget (" +
                    std::to_string(network.species.size()) + " > " +
                    std::to_string(*options.maxSpecies) + ")");
            }
            if (options.maxReactions.has_value() &&
                network.reactions.size() > *options.maxReactions) {
                throw std::runtime_error(
                    "Generated network exceeded max_reactions budget (" +
                    std::to_string(network.reactions.size()) + " > " +
                    std::to_string(*options.maxReactions) + ")");
            }

            static const bool debugRules = std::getenv("BNG_DEBUG_RULES") != nullptr;
            if (debugRules) {
                std::cerr << "[generate_network] iter=" << (iter + 1)
                          << " rule=" << plan.name()
                          << " created=" << created
                          << " species=" << network.species.size()
                          << " reactions=" << network.reactions.size()
                          << " d_species=" << (network.species.size() - beforeSpecies)
                          << " d_rxns=" << (network.reactions.size() - beforeReactions) << '\n';
            } else if (logRules &&
                       (created > 0 || network.species.size() != beforeSpecies ||
                        network.reactions.size() != beforeReactions)) {
                std::cerr << "[generate_network] iter=" << (iter + 1)
                          << " rule=" << plan.name()
                          << " created=" << created
                          << " d_species=" << (network.species.size() - beforeSpecies)
                          << " d_rxns=" << (network.reactions.size() - beforeReactions) << '\n';
            }
        }

        const auto ngS0 = clock::now();
        for (std::size_t i = 0; i < speciesAtIterStart; ++i)
            network.species.get(i).setRulesApplied(true);
        if (ngTiming) tSetRules += us(ngS0, clock::now());

        if (logProgress) {
            std::cerr << "[generate_network] iter=" << (iter + 1)
                      << " species=" << network.species.size()
                      << " reactions=" << network.reactions.size()
                      << " d_species=" << (network.species.size() - previousSpecies)
                      << " d_rxns=" << (network.reactions.size() - previousReactions) << '\n';
        }

        if (network.species.size() == previousSpecies &&
            network.reactions.size() == previousReactions) {
            network.generationConverged = true;
            if (logProgress)
                std::cerr << "[generate_network] converged at iter=" << (iter + 1) << '\n';
            break;
        }
    }

    // TEMP instrumentation output, removed before commit.
    if (ngTiming) {
        tTotal = us(ngT0, clock::now());
        std::fprintf(stderr,
            "[ng-timing] total=%.0fus context=%.0fus plans=%.0fus seeds=%.0fus "
            "expand=%.0fus (filter=%.0fus over %zu calls) setrules=%.0fus rest=%.0fus\n",
            tTotal, tContext, tPlans, tSeeds, tExpand, tFilter, filterCalls,
            tSetRules, tTotal - tContext - tPlans - tSeeds - tExpand - tSetRules);
    }

    for (const auto& reaction : network.reactions.all()) {
        if (!reaction.isNonConsuming()) continue;
        std::unordered_map<std::size_t, int> netStoichiometry;
        for (const auto species : reaction.getReactants()) --netStoichiometry[species];
        for (const auto species : reaction.getProducts()) ++netStoichiometry[species];
        for (const auto& [species, net] : netStoichiometry) {
            (void)species;
            if (net < 0) {
                throw std::runtime_error(
                    "NonConsuming delayed rule generates a reaction with negative net reactant stoichiometry");
            }
        }
    }

    return network;
}

GeneratedNetwork NetworkGenerator::generate(const std::filesystem::path& sourcePath) {
    auto network = generateNative(maxIterations(document_.protocol()));
    if (!sourcePath.empty()) {
        if (sourceModel_ == nullptr) {
            throw std::runtime_error(
                "source-preserving .net output currently requires the AST compatibility constructor");
        }
        const auto outputPath = sourcePath.parent_path() / (sourcePath.stem().string() + ".net");
        io::NetWriter::write(outputPath, *sourceModel_, network);
    }
    return network;
}

} // namespace bng::engine
