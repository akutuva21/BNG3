#pragma once

#include <filesystem>

#include "ast/Model.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"

namespace bng::engine {

/**
 * SsaSimulator - Dedicated first-class exact Gillespie SSA engine.
 *
 * Uses shared fast primitives (SsaPropensityTree, compact 32-byte SsaFastRxn,
 * pruned CSR reaction dependency graph, O(nnz) incremental observable updates,
 * and compiled SsaFunctionalVm) while retaining full support for SBML native
 * events and triggers, hybrid continuous rateRule channels, expression delays,
 * delayed reaction completions, and BatchSsa dispatch.
 *
 * PsaSimulator delegates poplevel <= 0 directly to this engine.
 */
class SsaSimulator {
public:
    SsaSimulator(const ast::Model& model, const GeneratedNetwork& network,
                 std::filesystem::path sourceDir = {});

    OdeResult simulate(const OdeOptions& opts);

private:
    OdeIntegrator integrator_;
    std::filesystem::path sourceDir_;
};

} // namespace bng::engine
