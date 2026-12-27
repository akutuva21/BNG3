#pragma once

#include <string>

#include "ast/Model.hpp"

namespace bng::compile { class CompiledModel; }
namespace bng::engine { struct GeneratedNetwork; }

namespace bng::io {

struct XppOdeOptions {
    std::string modelName;
    // Optional precompiled model to avoid rebuilding CompiledModel when the
    // caller (e.g. Host ABI / ActionExecutor) already compiled `model`.
    const compile::CompiledModel* precompiled = nullptr;
};

/**
 * XppOdeWriter - Export generated reaction network ODEs in XPPAUT (.ode) format.
 *
 * Mirrors BNG3's ODE right-hand side exactly:
 * - Species variables S1..Sn with initial conditions `init Si=...`
 * - Parameters `par k=...`
 * - Observables as auxiliary fixed variables when referenced by functional rates
 * - Zero-arg user functions inlined; multi-arg functions emitted as `f(x,...)=...`
 * - Fixed/clamped ($) species have `dSi/dt=0`
 * - Compartment volume scaling applied consistently with OdeIntegrator / NetWriter
 */
class XppOdeWriter {
public:
    static std::string write(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const XppOdeOptions& options = {});
};

} // namespace bng::io
