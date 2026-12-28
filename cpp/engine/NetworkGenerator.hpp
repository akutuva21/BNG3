#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ast/RxnList.hpp"
#include "ast/SpeciesList.hpp"
#include "compile/Document.hpp"
#include "engine/SimulationSession.hpp"

namespace bng::ast { class Model; }
namespace bng::compile { class BNGcoreLoweringContext; }

namespace bng::engine {

struct GeneratedNetwork {
    ast::SpeciesList species;
    ast::RxnList reactions;
    // False when iteration ended at maxIter rather than at a fixed point.
    // Consumers that use a generated network as a completeness certificate
    // must not infer closure from the returned species and reactions alone.
    bool generationConverged = false;
    // True when max_agg or max_stoich rejected any candidate product species.
    bool generationPrunedSpecies = false;
    // Exact species index in `species` for each model seed species (in seed order).
    std::vector<std::size_t> seedSpeciesIndices;

    struct StoichiometryEntry {
        std::size_t speciesIndex = 0;
        std::vector<std::pair<std::size_t, int>> rxnCoeffs; // (rxnIndex, coefficient)
    };

    struct DelayedStoichiometry {
        // immediate[speciesIndex][rxnIndex] = net coefficient at current time t
        std::vector<std::map<std::size_t, int>> immediate;
        // delayed[speciesIndex][lagSlot][rxnIndex] = net coefficient at t - lag
        std::vector<std::vector<std::map<std::size_t, int>>> delayed;
    };

    std::vector<StoichiometryEntry> computeStoichiometry() const;
    DelayedStoichiometry computeDelayedStoichiometry(
        const std::vector<int>& rxnLagIdx, std::size_t nLags) const;

    // A network carries one continuation trajectory shared by its integrators.
    // Keep the lock shared when a GeneratedNetwork is copied so session
    // snapshots and replacements cannot race across copies of the same
    // network. The lock protects storage access; it does not define semantics
    // for concurrent continuation runs on one trajectory.
    SimulationSession snapshotSimulationSession() const {
        std::lock_guard<std::mutex> lock(*simulationSessionMutex_);
        return simulationSession;
    }

    void replaceSimulationSession(SimulationSession session) const {
        std::lock_guard<std::mutex> lock(*simulationSessionMutex_);
        simulationSession = std::move(session);
    }

    void resetSimulationSession() const {
        std::lock_guard<std::mutex> lock(*simulationSessionMutex_);
        simulationSession.reset();
    }

    // Reaction rates loaded from a .net file already include compartment-unit
    // conversion. Keep source-generated networks distinguishable so readers
    // and writers do not apply that conversion a second time.
    bool ratesIncludeUnitConversion = false;

    // Species and reaction graphs retain pointers to the BNGcore node/state
    // types created during compiled lowering. Keep that storage alive for the
    // lifetime of the generated network rather than the generator call.
    std::shared_ptr<compile::BNGcoreLoweringContext> loweringContext;

private:
    mutable SimulationSession simulationSession;
    std::shared_ptr<std::mutex> simulationSessionMutex_ =
        std::make_shared<std::mutex>();
};

struct NetworkGenerationOptions {
    std::size_t maxIter = 100;
    std::optional<double> maxAgg;
    std::optional<std::size_t> maxSpecies;
    std::optional<std::size_t> maxReactions;
};

class NetworkGenerator {
public:
    struct LazyCompileTag {};

    // Compatibility constructor for parser-facing callers. The model is
    // compiled immediately; generation itself consumes compile::Document.
    explicit NetworkGenerator(ast::Model& model);
    // Deferred constructor for callers (such as InMemoryActionExecutor) that
    // own/track `model` and may apply overrides or inspect non-compiled outputs
    // before `document()` or `generateNative()` is ever requested.
    NetworkGenerator(ast::Model& model, LazyCompileTag) noexcept;
    explicit NetworkGenerator(const compile::Document& document);

    GeneratedNetwork generate(const std::filesystem::path& sourcePath);
    GeneratedNetwork generateNative(std::size_t maxIter = 32);
    GeneratedNetwork generateNative(const NetworkGenerationOptions& options);

    // Normalize one compiled seed into the count basis consumed by native
    // networks.  Action dispatch uses the same conversion for resets so a
    // unit-aware model cannot restore raw concentration/amount literals.
    static double normalizeSeedAmount(const compile::CompiledModel& model,
                                      const compile::CompiledSeed& seed);

    const compile::Document& document() const { return ensureDocument(); }
    void markCompiledModelDirty(ast::Model& model) noexcept {
        sourceModel_ = &model;
        documentDirty_ = true;
    }
    void refreshCompiledModel(ast::Model& model) {
        sourceModel_ = &model;
        if (document_.has_value()) {
            document_->recompileModel(model);
        } else {
            document_.emplace(model);
        }
        documentDirty_ = false;
    }

private:
    const compile::Document& ensureDocument() const {
        if (!document_.has_value()) {
            document_.emplace(*sourceModel_);
            documentDirty_ = false;
        } else if (documentDirty_ && sourceModel_ != nullptr) {
            document_->recompileModel(*sourceModel_);
            documentDirty_ = false;
        }
        return *document_;
    }

    ast::Model* sourceModel_ = nullptr; // source-preserving NetWriter bridge only
    mutable std::optional<compile::Document> document_;
    mutable bool documentDirty_ = false;
};

} // namespace bng::engine
