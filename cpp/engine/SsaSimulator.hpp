#pragma once

#include <filesystem>
#include <memory>

#include "ast/Model.hpp"

namespace bng::engine {

struct GeneratedNetwork;
class OdeIntegrator;
struct OdeOptions;
struct OdeResult;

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
    ~SsaSimulator();
    SsaSimulator(SsaSimulator&&) noexcept;
    SsaSimulator& operator=(SsaSimulator&&) noexcept;
    SsaSimulator(const SsaSimulator&) = delete;
    SsaSimulator& operator=(const SsaSimulator&) = delete;

    OdeResult simulate(const OdeOptions& opts);

private:
    std::unique_ptr<OdeIntegrator> integrator_;
    std::filesystem::path sourceDir_;
};

} // namespace bng::engine
