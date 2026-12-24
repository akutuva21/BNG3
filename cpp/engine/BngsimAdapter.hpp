#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "FiniteBackend.hpp"

namespace bng::ast {
class Model;
}

namespace bngsim {
class NetworkModel;
}

namespace bng::engine {

struct GeneratedNetwork;
struct OdeResult;

// Execution mode used when lowering mode-sensitive constructs (such as
// Atomizer absolute-flux reactions that require reactant-availability
// clamping in stochastic SSA but continuous flux evaluation in ODE).
enum class BngsimExecutionMode {
    Ode,
    Ssa,
    Psa,
};

// Options governing bounded lowering from BNG3's generated network to BNGsim.
// Defaults remain strict and fail-closed for the legacy 2-argument entry points.
struct BngsimLoweringOptions {
    // Optional BNGL source file or directory used to resolve relative TFUN
    // table paths. When empty, relative table paths are rejected fail-closed.
    std::filesystem::path sourcePath;
    // When true, simple inline non-reference reaction rate expressions over
    // BNGsim-supported arithmetic, parameters, observables, nullary functions,
    // and TFUNs are lowered into synthetic nullary Functional rate laws.
    // Unsupported expressions (e.g. local functions or delay()) remain
    // rejected fail-closed.
    bool allowRateExpressionWrapping = false;
    // Target execution mode for mode-sensitive lowering (default: Ode).
    BngsimExecutionMode executionMode = BngsimExecutionMode::Ode;
    // Enable O(N^3) conservation-law detection in ModelBuilder::build().
    // Needed only for steady_state; disable on large ODE/SSA/PSA networks.
    bool computeConservationLaws = true;
};

// Semantic lowering check with explicit lowering options (never throws).
BngsimLoweringCheck checkBngsimLowering(
    const ast::Model& model,
    const GeneratedNetwork& network,
    const BngsimLoweringOptions& options);

// Build BNGsim's native model directly from BNG3's generated network. This is
// deliberately bounded: unsupported semantic forms throw before solver use.
// No .net serialization is involved.
std::unique_ptr<bngsim::NetworkModel> buildBngsimNetwork(
    const ast::Model& model,
    const GeneratedNetwork& network,
    const BngsimLoweringOptions& options = {});

// Validate a stop_if expression for the BNGsim ODE backend.
void validateBngsimStopIf(const ast::Model& model, const std::string& stopIf);

// Truncate a BNGsim ODE result at the first output row where stop_if holds.
void applyBngsimStopIfTruncation(
    const ast::Model& model,
    const std::string& stopIf,
    OdeResult& out);

} // namespace bng::engine
