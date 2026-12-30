#pragma once

#include <complex>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace bng::ast { class Model; }
namespace bng::engine { struct GeneratedNetwork; }

namespace bng::analysis {

struct BifurcationOptions {
    std::string parameterName;
    double paramMin = 0.0;
    double paramMax = 1.0;
    std::size_t numSteps = 50;
    bool bidirectional = true; // forward (min->max) and backward (max->min) sweeps
    double steadyStateEnd = 200.0;
    double newtonTol = 1e-8;
    int maxNewtonIter = 40;
    double jacobianStep = 1e-6;
    double conservationTol = 1e-10;
    double stabilityTol = 1e-7;
    double hopfImagTol = 1e-4;
    double hysteresisJumpTol = 1e-3;
};

struct ContinuationPoint {
    double paramValue = 0.0;
    std::vector<double> state;
    std::vector<std::complex<double>> eigenvalues;
    double maxRealEigenvalue = 0.0;
    double residualNorm = 0.0;
    bool converged = false;
    bool isStable = false;
};

struct BifurcationEvent {
    std::string type; // "SADDLE_NODE", "HOPF", "HYSTERESIS"
    std::string branch; // "forward" or "backward"
    double paramValue = 0.0;
    double frequency = 0.0; // |Im(lambda)| for Hopf
    std::size_t pointIndex = 0;
};

struct BifurcationResult {
    std::string parameterName;
    std::vector<std::string> speciesNames;
    std::vector<ContinuationPoint> forwardBranch;
    std::vector<ContinuationPoint> backwardBranch;
    std::vector<BifurcationEvent> bifurcations;
    bool hasBistability = false;
    bool hasHopf = false;
    bool hasSaddleNode = false;

    std::string toJSON() const;
};

// A dense local branch tracer; these points are not a fixed-parameter sweep.
struct ArcOptions {
    double startParameter = 0.0;
    int direction = 1;              // initial parameter orientation only
    std::size_t maxSteps = 100;     // additional accepted points after the seed
    double initialStep = 0.05, minStep = 1e-5, maxStep = 0.2;
    double residualTol = 1e-9, differenceStep = 1e-6;
    int maxNewtonIterations = 12;
};

struct ArcPoint {
    double parameter, parameterTangent, step, residualNorm, planeResidual;
    std::vector<double> state;
};

struct ArcResult {
    std::string parameterName;
    std::vector<std::string> speciesNames;
    std::vector<ArcPoint> points; // in traversal order, not sorted by parameter
    std::vector<std::pair<std::size_t,std::size_t>> foldCandidates; // point-index brackets
    std::size_t rejectedSteps = 0;
    std::string termination; // step_budget, seed_failed, singular_seed, minimum_step
    std::string toJSON() const;
};

struct StiffnessOptions {
    bool evaluateAtSteadyState = false;
    double steadyStateEnd = 200.0;
    double jacobianStep = 1e-6;
    double conservationTol = 1e-10;
    double nonzeroEigenTol = 1e-12;
    std::vector<double> state;
};

struct StiffnessResult {
    std::size_t fullDim = 0;
    std::size_t reducedDim = 0;
    std::vector<double> evaluatedState;
    std::vector<std::complex<double>> eigenvalues;
    double maxAbsRealEigenvalue = 0.0;
    double minNonzeroAbsRealEigenvalue = 0.0;
    double stiffnessRatio = 1.0;
    double maxRateConstant = 0.0;
    double minNonzeroRateConstant = 0.0;
    double rateDynamicRange = 1.0;
    std::string category = "mild";
    std::string recommendedSolver = "cvode";
    bool isStiff = false;
    bool hasFunctionalRates = false;
    std::vector<std::string> features;

    std::string toJSON() const;
};

struct HysteresisSummary {
    bool hasHysteresis = false;
    double paramLow = 0.0;
    double paramHigh = 0.0;
    double windowWidth = 0.0;
    double maxBranchSeparation = 0.0;
    double loopArea = 0.0;

    std::string toJSON() const;
};

struct NullclineSegment {
    double x1 = 0.0, y1 = 0.0;
    double x2 = 0.0, y2 = 0.0;
};

struct FixedPoint2D {
    double x = 0.0;
    double y = 0.0;
    double residual = 0.0;
    std::string stability; // "stable_node", "unstable_node", "saddle", "stable_spiral", "unstable_spiral", "center"
    double trace = 0.0;
    double det = 0.0;
};

struct NullclineOptions {
    double xMin = 0.0;
    double xMax = 5.0;
    double yMin = 0.0;
    double yMax = 5.0;
    std::size_t gridSize = 40;
    double newtonTol = 1e-9;
    double mergeTol = 1e-3;
};

struct NullclineResult {
    std::string xName = "x";
    std::string yName = "y";
    std::vector<NullclineSegment> xNullcline; // dx/dt = 0
    std::vector<NullclineSegment> yNullcline; // dy/dt = 0
    std::vector<FixedPoint2D> fixedPoints;

    std::string toJSON() const;
};

struct RuleAttributionEntry {
    std::string ruleName;
    std::size_t reactionCount = 0;
    double eigenvalueSensitivity = 0.0; // d(max Re lambda) / d(scale)
    double normalizedContribution = 0.0;
};

struct BifurcationAttributionResult {
    double baselineMaxRealEigenvalue = 0.0;
    std::vector<RuleAttributionEntry> ruleContributions;

    std::string toJSON() const;
};

class BifurcationAnalyzer {
public:
    static BifurcationResult analyze(
        ast::Model& model,
        const engine::GeneratedNetwork& network,
        const BifurcationOptions& options);

    static StiffnessResult analyzeStiffness(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const StiffnessOptions& options = {});

    // Generic reduced-ODE bifurcation sweep (useful for exact analytic normal forms & testing)
    using RhsFn = std::function<void(double param, const std::vector<double>& y, std::vector<double>& dydt)>;
    static BifurcationResult analyzeCustomRhs(
        const RhsFn& rhs,
        const std::vector<double>& initialState,
        const std::vector<std::string>& stateNames,
        const BifurcationOptions& options);

    static ArcResult traceBranchCustom(const RhsFn& rhs, const std::vector<double>& seed,
                                       const ArcOptions& options);
    static ArcResult traceBranch(ast::Model& model, const engine::GeneratedNetwork& network,
                                 const std::string& parameterName, const ArcOptions& options);

    // Quantify hysteresis window and loop area from forward/backward continuation branches
    static HysteresisSummary quantifyHysteresis(
        const BifurcationResult& result,
        double separationTol = 1e-3);

    // 2D phase-plane nullcline extraction and fixed-point classification
    using Rhs2DFn = std::function<std::pair<double, double>(double x, double y)>;
    static NullclineResult computeNullclinesCustom(
        const Rhs2DFn& rhs,
        const NullclineOptions& options = {},
        const std::string& xName = "x",
        const std::string& yName = "y");

    // Rule-level bifurcation attribution: rank reaction rules by Jacobian eigenvalue sensitivity
    static BifurcationAttributionResult attributeBifurcation(
        const ast::Model& model,
        const engine::GeneratedNetwork& network,
        const std::vector<double>& state,
        double perturbation = 1e-3,
        double jacobianStep = 1e-6);
};

} // namespace bng::analysis
