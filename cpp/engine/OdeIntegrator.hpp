#pragma once

#include <exception>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ast/Model.hpp"
#include "io/TfunReader.hpp"
#include "ast/ModelFunctionEvaluator.hpp"
#include "compile/CompiledRateLaw.hpp"
#include "engine/SsaFunctionalVm.hpp"
#include "NetworkGenerator.hpp"

namespace bng::engine {

// The reactant-count offset canonical BioNetGen applies to a repeated
// identical reactant.
//
// A rule with two identical reactants does not have `n^2` ways to react: it
// has `n * (n - 1)`, because the same molecule cannot react with itself.
// Canonical BioNetGen 2.9.3 encodes that in the `discrete` branch of
// `bng2/Network3/src/network.cpp`'s `rxn_rate`, which multiplies a repeated
// reactant by `X - n` instead of `X`.  This helper computes the `n` of that
// expression: the number of identical reactants immediately preceding the
// reactant at `position` in the reaction's reactant list.
//
// Every stochastic path in this engine uses it, so the count convention does
// not depend on which route a caller asked for.  The deterministic (ODE)
// evaluation keeps the continuous convention, exactly as canonical BioNetGen
// does: its `discrete` flag is off for CVODE and on for SSA/PLA/PSA
// (`bng2/Network3/src/run_network.cpp`).
inline std::size_t identicalReactantOffset(
    const std::vector<std::size_t>& reactantIndices, std::size_t position) {
    if (position == 0 || position >= reactantIndices.size()) {
        return 0;
    }
    const std::size_t target = reactantIndices[position];
    std::size_t count = 0;
    for (std::size_t i = 0; i < position; ++i) {
        if (reactantIndices[i] == target) {
            ++count;
        }
    }
    return count;
}

struct OdeOptions {
    double tStart = 0.0;
    double tEnd = 1.0;
    std::size_t nSteps = 100;
    double rtol = 1e-8;
    double atol = 1e-12;
    std::string method = "euler";  // "euler", "rk4", "cvode" (cvode not yet implemented)
    double maxStep = 0.0;          // 0 = no limit
    std::size_t maxNumSteps = 0;   // Max CVODE/IDA internal steps per output step (0 = default adaptive budget)
    std::string stopCondition;     // muParser expression (empty = none)
    unsigned int seed = 0;         // SSA and ODE event draws (0 = random)
    bool steadyState = false;      // Enable steady-state detection
    double steadyStateTol = 1e-8;  // Tolerance for steady-state (|dydt| < tol)
    std::string stopIf;            // Boolean expression to evaluate at each step
    bool printCDAT = true;         // Whether to write .cdat output file
    bool printFunctions = false;   // Whether to write .fdat output file
    std::vector<double> sampleTimes; // Non-uniform output time points (overrides nSteps)
    std::size_t maxSimSteps = 0;   // Max internal simulation steps (0 = unlimited)
    bool maxSimStepsSpecified = false; // Distinguish an action limit of 0 from no limit
    bool maxEventsSpecified = false;   // Distinguish max_events/maxEvents/max_steps from max_sim_steps
    bool recordFirings = false;        // Record per-reaction SSA firing log when true
    std::size_t maxFiringEvents = 0;   // Optional cap on recorded firing log entries (0 = unlimited)
    bool saveProgress = false;     // Write .net checkpoint at each output step
    bool printNet = false;         // Write .net file after simulation with final concentrations
    bool continueSimulation = false; // Continue one committed native trajectory/session
    bool freshFromInitialState = false; // Start fresh from an existing session's original state
    bool printEnd = false;         // Output final state when simulation stops (stop_if or steady_state)
    std::size_t outputStepInterval = 0; // Output every N internal steps (0 = disabled, use n_steps timing)
    std::string netfile;           // Custom .net file to read instead of auto-generating
    bool sparse = false;           // Use iterative sparse/GMRES linear solver (false = dense, matching BNG2)
    bool evaluateExpressions = true; // Evaluate symbolic expressions in .net output
    double checkProductScale = 0.0;  // Warn if product concentrations exceed this (0 = disabled)
    bool binaryOutput = false;     // Write .cdat/.gdat in binary format (4-byte floats, row-major)
    bool enforceNonnegative = false; // Optional CVODE constraint retry for physical populations
    std::size_t batchSize = 0;       // 0 = single trajectory; N>0 = batched SSA (GPU/CPU pool)
    bool batchGpuPreferred = true;   // try GPU first when batchSize > 0; silently fall back to CPU pool
    std::string batchGpuBackend;     // "auto" (default), "cuda", "metal", or "none" (force CPU pool)
    // Internal: a CPU batch worker owns its RNG/state and must not publish or
    // share the network's resumable single-trajectory session.
    bool isolatedTrajectory = false;
    bool idaConstraintPreconditioner = false; // Opt-in only for sparse IDA.
};

struct OdeResult {
    struct FiringLogEntry {
        double time = 0.0;
        std::size_t reactionIndex = 0;
        std::string reactionLabel;
    };

    std::vector<double> timePoints;                    // length = nSteps + 1
    std::vector<std::vector<double>> concentrations;   // [timeIndex][speciesIndex]
    std::vector<std::vector<double>> observables;      // [timeIndex][groupIndex]
    std::vector<std::vector<double>> functions;        // [timeIndex][zero-arg function]
    std::vector<std::size_t> everPopulatedSpeciesCounts; // SSA event history, when available
    std::size_t eventCount = 0;                              // Internal SSA event count
    std::size_t batchSize = 0;                               // 0 = single trajectory
    std::vector<std::vector<double>> batchStdDevs;           // [timeIndex][speciesIndex] std dev (batch mode only)
    std::vector<std::vector<double>> batchObsStdDevs;        // [timeIndex][obsIndex] observable std dev (batch mode only)
    std::string backend;                                     // executor when attributed (e.g. "metal", "cuda"); empty = native default
    bool truncated = false;                                  // true when halted by maxEvents / max_sim_steps / max_firing_events
    bool stoppedByCondition = false;                         // true when halted by stop_if / steady_state
    std::string truncationReason;                            // "maxEvents"|"maxSimSteps"|"maxFiringEvents"|"stop_if"|"steady_state"|""
    double lastValidTime = 0.0;                              // exact terminal time (last recorded time point)
    struct IdaConstraintStats {
        std::string mode; // dense, dense_retry, unpreconditioned, constraint_block
        std::size_t setups = 0, identitySetups = 0, solves = 0, analyticJvCalls = 0;
    };
    std::optional<IdaConstraintStats> idaConstraintStats; // Native IDA only
    std::vector<FiringLogEntry> firingLog;                   // populated when OdeOptions::recordFirings == true
};

class OdeIntegrator {
    friend class SsaSimulator;
public:
    OdeIntegrator(const ast::Model& model, const GeneratedNetwork& network);

    OdeResult integrate(const OdeOptions& options);
    // Register implicit algebraic residuals by the observable that exposes
    // each algebraic state and an expression that must equal zero.
    void setAlgebraicRules(
        const std::vector<std::pair<std::string, std::string>>& rules);
    void writeOutputFiles(const std::string& prefix, const OdeResult& result, bool printCDAT = true, bool printFunctions = false, bool append = false) const;
    void writeSpeciesStatsFile(const std::string& prefix, const OdeResult& result, bool append = false) const;
    void writeBinaryOutputFiles(const std::string& prefix, const OdeResult& result, bool printCDAT = true, bool append = false) const;
    void writeBatchStdDevsFile(const std::string& prefix, const OdeResult& result) const;
    void derivs(double t, const double* y, double* dydt) const;
    // Return compiled per-reaction coefficients in generated-network order,
    // before ordinary mass-action species factors are applied. This supports
    // independent parity checks of the runtime expression evaluator.
    std::vector<double> evaluateRateCoefficients(double t, const double* y) const;
    // Direct-method analyses need discrete rate laws and availability checks,
    // including for absolute fluxes. The output buffer is reused between events.
    void evaluateSsaPropensities(double time, const std::vector<double>& state,
                                std::vector<double>& propensities) const;
    // CVODE integrates a scaled state to keep very small SBML amounts and
    // very large converted rate constants numerically well-conditioned.
    void cvodeDerivs(double t, const double* y, double* dydt) const;
    bool canUseAnalyticalMassActionJacobian() const noexcept;
    bool canUseAnalyticalOdeJacobian() const;
    bool canUseAnalyticalIdaJacobian() const;
    bool canUseSparseIluPreconditioner() const;
    void cvodeDenseJacobian(double t, const double* yScaled,
                            double* jacColMajor) const;
    void cvodeJacTimesVec(const double* vScaled, double* jvScaled,
                          double t, const double* yScaled) const;
    void idaDenseJacobian(double t, double cj, const double* yScaled,
                          double* jacColMajor) const;
    void idaJacTimesVec(const double* vScaled, double* jvScaled,
                        double t, double cj, const double* yScaled) const;
    void cvodePrepareIluPreconditioner() const;
    bool cvodeSetupIluPreconditioner(double t, const double* yScaled,
                                     bool jok, double gamma) const;
    void cvodeSolveIluPreconditioner(const double* r, double* z) const;
    int idaResidual(double time, const double* scaledState,
                    const double* scaledDerivative, double* residual) const;
    double cvodeEventRoot(double time, const double* scaledState) const;
    // The root function of every trigger group, for the solver's root
    // finding.  One root per group: the events that share a trigger are
    // triggered at the same instant, so they cross together.
    void cvodeEventRoots(double time, const double* scaledState, double* roots) const;
    void captureSolverCallbackException(std::exception_ptr ex) const noexcept {
        if (!solverCallbackException_) {
            solverCallbackException_ = std::move(ex);
        }
    }
    void clearSolverCallbackException() const noexcept {
        solverCallbackException_ = nullptr;
    }
    void rethrowSolverCallbackException() const {
        if (solverCallbackException_) {
            std::exception_ptr ex = solverCallbackException_;
            solverCallbackException_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void loadTfun(const std::string& name,
                  const std::string& filePath,
                  const std::string& method = "linear") {
        io::TfunTable table;
        try {
            table = io::TfunReader::read(filePath);
        } catch (const std::exception& ex) {
            std::string message = ex.what();
            const std::string tokenPrefix = "TFUN file contains invalid numeric token '";
            if (message.rfind(tokenPrefix, 0) == 0) {
                const auto closingQuote = message.find('\'', tokenPrefix.size());
                if (closingQuote != std::string::npos) {
                    message = "TFUN file contains invalid numeric token" +
                              message.substr(closingQuote + 1);
                } else {
                    message = "TFUN file contains invalid numeric token";
                }
                throw std::runtime_error(message);
            }
            throw;
        }
        if (!method.empty()) table.method = method;
        tfunFileStepKnots_.insert(
            tfunFileStepKnots_.end(), table.times.begin(), table.times.end());
        tfunFileStepKnotsByName_[name] = table.times;
        for (const auto& spec : clockExprFileTfunSpecs_) {
            if (spec.tableKey == name || spec.tablePath == name || spec.tablePath == filePath) {
                for (double k : table.times) {
                    if (std::isfinite(k)) {
                        addClockComparisonSurface(ast::Expression::binary(
                            "-", spec.counter, ast::Expression::number(k)));
                    }
                }
            }
        }
        tfunRegistry_.addTable(name, std::move(table));
    }
    io::TfunRegistry& getTfunRegistry() { return tfunRegistry_; }

public:
    // Compiled reaction network for fast derivative evaluation and simulator backends
    struct CompiledReaction {
        std::vector<std::size_t> reactantIndices;  // 0-based species indices
        std::vector<std::size_t> productIndices;
        double rateConstant = 0.0;    // evaluated rate (for elementary)
        double statFactor;            // statistical factor
        bool isFunctional = false;    // true if rate depends on time/observables
        bool isTimeDependent = false; // SSA cannot use the direct method for these rates
        std::optional<compile::CompiledRateLaw> compiledRateLaw;  // compile-owned rate evaluation
        std::optional<ast::Expression> functionalRateExpr;  // for runtime evaluation
        // Preserve the source coefficient even when it is folded into
        // rateConstant. Delayed completion may evaluate this expression at a
        // historical parameter snapshot after a continuation intervention.
        std::optional<ast::Expression> sourceRateExpr;
        bool isTotalRate = false;     // no statistical/symmetry factor (compartment unit conversion preserved unless isAbsoluteFlux)
        bool isAbsoluteFlux = false;  // source law already includes reactant dependence
        bool isRateRuleChannel = false; // Atomizer continuous SBML rateRule channel
        double delay = 0.0;           // constant reaction delay (0 = ordinary reaction)
        bool nonConsuming = false;    // defer net stoichiometry until completion
    };

    struct CompiledGroup {
        std::string name;
        std::vector<std::pair<std::size_t, double>> entries;  // (speciesIndex, weight)
    };

    const std::vector<CompiledReaction>& getCompiledReactions() const { return compiledRxns_; }
    const std::vector<CompiledGroup>& getCompiledGroups() const { return compiledGroups_; }
    const std::vector<bool>& getFixedSpecies() const { return fixedSpecies_; }
    bool hasFunctionalRates() const { return hasFunctionalRates_; }

private:
    const ast::Model& model_;
    const GeneratedNetwork& network_;
    ast::ModelFunctionEvaluator functionEvaluator_;

    struct CompiledConstantReaction {
        std::size_t reactantOffset = 0;
        std::size_t productOffset = 0;
        std::size_t reactantCount = 0;
        std::size_t productCount = 0;
        double rateConstant = 0.0;
        bool isTotalRate = false;
        bool isAbsoluteFlux = false;
    };

    std::vector<CompiledReaction> compiledRxns_;
    std::vector<std::size_t> delayedRxnIndices_;
    std::vector<double> historyDelays_;
    bool hasPositiveExpressionDelay_ = false;
    // True when some delay() duration depends on time or state.
    bool hasDynamicExpressionDelay_ = false;
    // Whether the integration records trajectory history at every step.
    bool recordsHistory() const {
        return !historyDelays_.empty() || hasDynamicExpressionDelay_;
    }
    std::vector<CompiledGroup> compiledGroups_;
    std::vector<bool> fixedSpecies_;    // true for $ (constant) species
    std::size_t nSpecies_ = 0;
    bool hasFunctionalRates_ = false;

    // Performance optimizations.
    //
    // groupValues_ and functionalRateCoefficients_ are scratch for derivs(),
    // the single-threaded ODE/CVODE path.  They are deliberately NOT used by
    // the SSA path: the batched CPU pool shares one integrator across its
    // worker threads, so any mutable member the SSA path writes would be a
    // data race between those workers.  evaluateFunctionalRateCoefficients()
    // therefore takes the observable scratch as an explicit argument, and the
    // SSA path passes its own per-thread buffer.
    mutable std::vector<double> groupValues_;                  // Pre-allocated for derivs()
    mutable std::vector<double> functionalRateCoefficients_;  // Pre-allocated for derivs()
    std::unordered_map<std::string, std::size_t> observableIndex_; // O(1) observable lookup
    std::unordered_map<std::string, std::size_t> functionIndex_;   // O(1) function lookup
    bool tIsUserSymbol_ = false;                                   // true if model declares param/obs/fn named 't'
    std::vector<double> tfunInlineStepKnots_;                      // knot times of inline time-indexed tfuns
    std::vector<double> tfunFileStepKnots_;                        // knot times of file-backed tfuns
    std::unordered_map<std::string, std::vector<double>> tfunFileStepKnotsByName_;
    std::unordered_set<std::string> timeIndexedTfunKeys_;
    std::vector<ast::Expression> clockComparisonSurfaces_;
    std::unordered_set<std::string> clockComparisonSurfaceKeys_;
    std::vector<const ast::Expression*> unresolvedClockComparisonRoots_;
    std::vector<bool> clockSurfaceMuted_;
    void addClockComparisonSurface(ast::Expression surface) {
        if (clockComparisonSurfaceKeys_.insert(surface.toString()).second) {
            clockComparisonSurfaces_.push_back(std::move(surface));
        }
    }
    mutable std::exception_ptr solverCallbackException_;
    struct StateTfunStepSpec {
        ast::Expression counter;
        std::vector<double> inlineKnots;
        std::string tableKey;
        std::string tablePath;
    };
    std::vector<StateTfunStepSpec> stateTfunStepSpecs_;
    std::vector<StateTfunStepSpec> clockExprFileTfunSpecs_;
    struct StateTfunKnotRoot {
        ast::Expression counter;
        double knot = 0.0;
    };
    struct StateTfunSortedKnots {
        ast::Expression counter;
        std::vector<double> knots;
    };
    std::vector<StateTfunKnotRoot> stateTfunKnotRoots_;
    std::vector<StateTfunSortedKnots> stateTfunSortedKnots_;
    std::vector<std::size_t> hillSubstrateSpeciesRoots_;
    std::vector<bool> hillSubstrateExhausted_;
    bool hillExhaustionModeActive_ = false;
    bool hasPiecewiseUndefined_ = false;
    const std::vector<double>* interventionPreState_ = nullptr;    // pre-intervention state on continue=>1
    const std::unordered_map<std::string, double>* interventionPreParameters_ = nullptr;
    std::vector<std::size_t> constantRxnIndices_;              // Fallback indices for small networks
    std::vector<CompiledConstantReaction> constantReactions_;  // Compact constant-rate reaction data
    std::vector<std::size_t> constantReactantIndices_;         // Flattened reactant species indices
    std::vector<std::size_t> constantProductIndices_;          // Flattened product species indices
    bool useCompactConstantReactions_ = false;
    std::vector<std::size_t> functionalRxnIndices_;            // Indices of functional-rate reactions

    // Immutable, thread-safe SSA fast plan built once during compile().
    // Stores compiled bytecode VMs for non-time-dependent functional rates,
    // per-reaction net observable deltas for O(nnz) incremental observable
    // updates, and a pruned CSR reaction->reaction dependency graph.
    struct SsaFastPlan {
        std::vector<SsaFastRxn> fastRxns;
        std::vector<SsaFunctionalVm> funcVms;
        std::vector<std::uint32_t> rxnFuncVmIdx;
        std::vector<std::size_t> fallbackFunctionalRxns;
        std::vector<std::uint32_t> rxnObsOffsets;
        std::vector<std::uint32_t> rxnObsIndices;
        std::vector<double> rxnObsDeltas;
        std::vector<std::uint32_t> depOffsets;
        std::vector<std::uint32_t> depTargets;
        std::unordered_set<std::string> eventMutatedParams;
        bool valid = false;
    };
    SsaFastPlan ssaFastPlan_;
    SimulationSession* activeSimulationSession_ = nullptr;
    io::TfunRegistry tfunRegistry_;                            // Time-function tables for TFUN expressions
    std::vector<double> cvodeStateScale_;
    std::vector<double> cvodeInvStateScale_;
    mutable std::vector<double> cvodePhysicalState_;
    mutable std::vector<double> cvodePhysicalDerivatives_;
    mutable std::vector<double> cvodePhysicalVec_;
    std::uint64_t reactionCompileGeneration_ = 0;
    std::uint64_t algebraicRuleGeneration_ = 0;

    // Compiled straight-line expression tape for exact forward-mode (JacTimes)
    // and reverse-mode (dense/sparse Jacobian & IDA Jacobian) differentiation
    // of smooth functional rate laws and DAE algebraic residuals.
    struct DiffNode {
        enum class Op : std::uint8_t {
            Const,
            Clock,
            Parameter,
            Observable,
            Species,
            Neg,
            Add,
            Sub,
            Mul,
            Div,
            Pow,
            Exp,
            Ln,
            Log10,
            Log2,
            Sqrt,
            Sin,
            Cos,
            Tan,
            Asin,
            Acos,
            Atan,
            Sinh,
            Cosh,
            Tanh,
            Asinh,
            Acosh,
            Atanh,
            Sat,
            MM4,
            Hill,
            Abs,
            Floor,
            Ceil,
            Rint,
            Sign,
            Not,
            Eq,
            Ne,
            Lt,
            Le,
            Gt,
            Ge,
            And,
            Or,
            Xor,
            Min,
            Max,
            If,
        };
        Op op = Op::Const;
        bool dependsOnState = false;
        double constVal = 0.0;
        std::size_t a = 0;
        std::size_t b = 0;
        std::size_t c = 0;
        std::size_t d = 0;
    };
    struct CompiledDiffExpr {
        std::vector<DiffNode> nodes;
        std::vector<std::string> paramNames;
        std::vector<std::size_t> obsDeps;
        std::vector<std::size_t> speciesDeps;
        bool dependsOnState = false;
        bool hasConditional = false;
    };
    struct AnalyticalDiffCache {
        std::uint64_t odeGeneration = 0;
        bool odeAnalyzed = false;
        bool odeSupported = false;
        bool odeHasConditional = false;
        std::vector<CompiledDiffExpr> functionalExprs;
        std::uint64_t algebraicGeneration = 0;
        bool idaAnalyzed = false;
        bool idaSupported = false;
        bool idaHasConditional = false;
        std::vector<CompiledDiffExpr> algebraicExprs;
        mutable std::vector<double> nodeVals;
        mutable std::vector<double> nodeDots;
        mutable std::vector<double> nodeAdjs;
        mutable std::vector<double> obsPartials;
        mutable std::vector<double> speciesPartials;
        mutable std::vector<double> groupDots;
    };
    mutable AnalyticalDiffCache diffCache_;
    bool compileDiffExpression(const ast::Expression& expr,
                               CompiledDiffExpr& out) const;
    bool ensureAnalyticalOdeDiffCache() const;
    bool ensureAnalyticalIdaDiffCache() const;
    bool hasIndependentAlgebraicTargets(const std::vector<bool>& isAlg) const;
    template<class Visit>
    void visitIdaConstraintPartials(double t, const double* yScaled, Visit visit) const;
    std::pair<double, double> evalDiffExprDual(
        const CompiledDiffExpr& expr, double t,
        const double* yPhys, const double* vPhys,
        const std::vector<double>& groupVals,
        const std::vector<double>& groupDots) const;
    double evalDiffExprReverse(
        const CompiledDiffExpr& expr, double t,
        const double* yPhys, const std::vector<double>& groupVals,
        std::vector<double>& obsPartials,
        std::vector<double>& speciesPartials) const;

    // CSR sparsity pattern + ILU(0) preconditioner state for CVODE SPGMR.
    struct SparseIluPreconditioner {
        std::uint64_t patternGeneration = 0;
        std::uint64_t jacGeneration = 0;
        bool hasJacobianValues = false;
        bool useDiagonalFallback = false;
        std::vector<std::size_t> rowPtr;
        std::vector<std::size_t> colIdx;
        std::vector<std::size_t> diagIdx;
        std::vector<double> jacValues;
        std::vector<double> iluValues;
        std::vector<double> diagInv;
        std::vector<std::int64_t> colMarker;
    };
    mutable SparseIluPreconditioner iluPrec_;
    void assembleSparseJacobian(double t, const double* yScaled) const;
    std::vector<std::size_t> algebraicSpeciesIndices_;
    std::vector<ast::Expression> algebraicResiduals_;
    bool algebraicRulesDependOnTime_ = false;
    bool hasTimeDependentEventTrigger_ = false;
    bool hasTimeDependentReactionRate_ = false;
    std::vector<std::size_t> resultFunctionIndices_;                // zero-argument, user-visible, declaration order

    // One native event: the trigger that fires it, the delay between the
    // trigger and the execution, the priority that orders it against the
    // other events executed at the same instant, and the assignments it
    // performs.
    struct NativeEventTarget {
        enum class Kind { Species, Parameter } kind = Kind::Species;
        std::size_t speciesIndex = 0;
        std::string parameterName;
    };
    struct NativeEvent {
        std::string id;
        ast::Expression trigger;
        bool initialValue = true;
        bool persistent = true;
        bool useValuesFromTriggerTime = true;
        std::optional<ast::Expression> delay;
        double priority = 0.0;
        std::optional<ast::Expression> dynamicPriority;
        std::vector<ast::EventAssignment> assignments;
        // The state target each assignment writes, in assignment order.
        std::vector<NativeEventTarget> targets;
    };
    // The events that share one trigger are triggered at the same instant,
    // so they share one root function.
    struct NativeEventGroup {
        ast::Expression trigger;
        std::vector<std::size_t> events;
    };
    // A trigger edge that is waiting for its delay to elapse.
    struct PendingEvent {
        std::size_t event = 0;
        double executionTime = 0.0;
        std::vector<double> values;
    };

    void validateEventTargets();
    double eventValue(const ast::Expression& expression, double time, const double* state) const;
    double eventAssignmentValue(const ast::Expression& expression, double time,
                                const double* state) const;
    // Execute the queued events whose execution instant has arrived.  Returns
    // true when the state changed.
    bool applyDueEvents(double time, std::vector<double>& state,
                        const std::vector<double>* continuousRates = nullptr,
                        const std::vector<bool>* continuousSpecies = nullptr,
                        double algebraicTolerance = 0.0);
    double eventSideDerivative(const ast::Expression& expression, double time,
                               const double* state,
                               const std::vector<double>& derivatives) const;
    double eventRootDerivative(const ast::Expression& trigger, double time,
                               const double* state,
                               const std::vector<double>& derivatives) const;
    // The trigger's signed root function: positive exactly where the trigger
    // holds.  A conjunction is the conjunction of its conjuncts, so its root
    // function is the smallest of the conjunct root functions.
    double eventRootValue(const ast::Expression& trigger, double time,
                          const double* state) const;
    // Scale-homogeneous magnitude (|lhs| + |rhs|) of a single comparison
    // conjunct for scale-invariant root tolerances.
    double eventRootScale(const ast::Expression& conjunct, double time,
                          const double* state) const;
    // The conjuncts of a trigger; a single inequality is one conjunct.
    static std::vector<const ast::Expression*> triggerConjuncts(
        const ast::Expression& trigger);
    // True when every conjunct of the trigger is a strict inequality.
    static bool isStrictTrigger(const ast::Expression& trigger);
    // The difference that decides the sign of the trigger at a given time and
    // the rate of change of that difference.
    struct TriggerSurface {
        double difference = 0.0;
        double derivative = 0.0;
    };
    TriggerSurface triggerSurface(const ast::Expression& trigger, double time,
                                  const double* state,
                                  const std::vector<double>& derivatives) const;
    std::vector<double> eventValues(const NativeEvent& event, double time,
                                    const double* state) const;
    double eventDelay(const NativeEvent& event, double time,
                      const double* state) const;
    void assignEventValues(const NativeEvent& event, std::vector<double>& state,
                            const std::vector<double>& values);
    // True when the trigger expression holds at the given instant.
    bool triggerHolds(const ast::Expression& trigger, double time,
                      const double* state) const;
    // True when the trigger expression is affine in time and any continuous
    // rateRule species for a fixed discrete state (used by exact hybrid SSA
    // trigger scheduling between jumps).
    bool isAffineInTime(
        const ast::Expression& expression,
        const std::vector<bool>* continuousSpecies = nullptr) const;
    // Evaluate an affine-in-time expression at (time, state) returning
    // (value_at_time, slope_wrt_time) for fixed discrete state and piecewise-
    // constant continuous drift rates.
    std::pair<double, double> evaluateAffineInTime(
        const ast::Expression& expression, double time,
        const double* state,
        const std::vector<double>* continuousRates = nullptr) const;
    // True when the trigger holds in the right limit time -> time+ for a fixed
    // discrete state and optional piecewise-constant continuous drift rates.
    bool triggerHoldsAtRightLimit(
        const ast::Expression& trigger, double time,
        const double* state,
        const std::vector<double>* continuousRates = nullptr,
        const std::vector<bool>* continuousSpecies = nullptr) const;
    // Right-limit check using full nonlinear root values and solver state
    // derivatives (used in ODE/DAE applyDueEvents when root localization leaves
    // a small rounding residual at the trigger surface).
    bool triggerHoldsAtRightLimitWithDerivatives(
        const ast::Expression& trigger, double time,
        const double* state,
        const std::vector<double>& derivatives) const;
    // Remove pending non-persistent events whose trigger no longer holds.
    void pruneNonPersistentEvents(
        double time, const std::vector<double>& state,
        bool rightLimit = false,
        const std::vector<double>* continuousRates = nullptr,
        const std::vector<bool>* continuousSpecies = nullptr);
    void pruneNonPersistentAtRightLimit(
        double time, const std::vector<double>& state,
        const std::vector<double>& derivatives);
    // Earliest time in (time, tLimit] at which any affine-in-time / continuous
    // rateRule trigger changes truth value relative to triggerHeld, or +inf if none.
    double nextSsaTimeTriggerTime(
        double time, double tLimit,
        const std::vector<double>& state,
        const std::vector<bool>& triggerHeld,
        const std::vector<double>* continuousRates = nullptr,
        const std::vector<bool>* continuousSpecies = nullptr) const;
    // True when expression references any observable or substrate touching speciesMask.
    bool expressionDependsOnSpeciesSet(
        const ast::Expression& expression,
        const std::vector<bool>& speciesMask) const;
    struct HybridSsaPlan {
        bool hasRateRuleChannels = false;
        bool allRateRuleChannels = false;
        bool exactHybridSupported = false;
        std::string unsupportedReason;
        std::vector<bool> continuousSpecies;
    };
    HybridSsaPlan analyzeHybridSsa() const;
    // Queue every event of a trigger group that has just been triggered.
    void queueTriggeredGroup(std::size_t groupIndex, double time,
                             const std::vector<double>& state);
    // Re-test every trigger after an execution (SBML L3V2 Core Sec. 4.12.7,
    // "Detailed semantics of events") and queue the events whose trigger
    // became true.  `heldBefore` holds the trigger values from before the
    // execution, so a rising edge is told from a trigger that was already
    // true.
    void retestTriggers(double time, std::vector<double>& state,
                        const std::vector<bool>& heldBefore);
    void evaluatePreInterventionHeldBefore(double time,
                                           std::vector<bool>& heldBefore) const;
    std::vector<NativeEvent> nativeEvents_;
    std::unordered_set<std::string> eventAssignedParameterNames_;
    std::unordered_set<std::string> eventDependentParameterNames_;
    std::vector<NativeEventGroup> nativeEventGroups_;
    // CVODE needs a monotonic root function for each conjunct. A minimum of
    // several surfaces can enter and leave a narrow conjunction between two
    // accepted solver states without changing sign.
    std::vector<std::pair<std::size_t, const ast::Expression*>> nativeEventRoots_;
    // Conjuncts whose dynamic dependencies are all species that no reaction
    // changes: they are piecewise constant, change only when an event
    // assigns, and are evaluated exactly instead of as root functions.
    std::unordered_set<const ast::Expression*> discreteEventConjuncts_;
    // Species whose amount some reaction changes (nonzero net stoichiometry).
    std::vector<bool> continuousSpecies_;
    void markContinuousSpecies();
    bool isDiscreteConjunct(const ast::Expression& conjunct) const;
    void pruneDiscreteEventRoots();
    std::vector<PendingEvent> pendingEvents_;
    std::size_t totalEventExecutions_ = 0;
    // The root function value of every group at the last instant the events
    // were processed.  A group whose value changed its sign since then
    // crossed its trigger in the meantime.
    std::vector<double> lastRootValues_;
    // Groups whose strict trigger root was exactly zero at t_start. CVODE
    // cannot report a sign change from an initially-zero root, so these are
    // polled explicitly after each accepted step.
    std::vector<bool> zeroRootStrictGroups_;
    // The instant at which each event's trigger last rose.
    std::vector<double> triggerRoseAt_;
    // Analytically scheduled time >= reset + h clocks. Only the same
    // zero-delay event group may write reset, and every writer assigns time.
    struct PeriodicEventClock {
        std::size_t group = 0;
        std::size_t species = 0;
        double period = 0.0;
        double origin = 0.0;
        std::uint64_t ticks = 0;
        double next = 0.0;
        bool armed = true;
        bool roseAtStart = false;
    };
    std::vector<PeriodicEventClock> periodicEventClocks_;
    std::unordered_map<const ast::Expression*, std::size_t> periodicClockTriggers_;
    void initializePeriodicEventClocks(const std::vector<double>& state,
                                       bool continuing, double startTime);
    void advancePeriodicEventClocks(std::size_t event, double time);
    void queueDuePeriodicEventClocks(double time, const std::vector<double>& state);
    void validateEventRootSurface();
    bool isProvablyStrictlyPositiveInvariant(const ast::Expression& expression) const;
    double evaluateParameterWithEventState(
        const std::string& name, double time,
        const std::unordered_map<std::string, double>& eventValues) const;
    bool isClockSymbol(const std::string& name) const {
        return name == "time" || (name == "t" && !tIsUserSymbol_);
    }
    // Seconds per declared model time unit (1.0 when unset/second or units off).
    double modelTimeScale_ = 1.0;
    double expressionClock(double solverTime) const {
        return solverTime / modelTimeScale_;
    }
    bool resolveTfunEntry(const std::string& tfunName, double value, double& out) const;
    void scanExpressionDelaysAndTfun(const ast::Expression& root,
                                     bool scanClockComparisons = false);
    bool solveClockComparisonCrossings(const ast::Expression& surface,
                                       double tMin, double tMax,
                                       std::vector<double>& outKnots) const;
    std::vector<double> collectClockComparisonKnots(double tMin, double tMax) const;
    void buildUnresolvedClockComparisonRoots(double tMin, double tMax);
    bool expressionDependsOnClock(const ast::Expression& expression) const;
    void buildStateTfunKnotRoots();
    double capTargetForStateTfun(double t, double target,
                                 const std::vector<double>& state,
                                 const std::vector<double>& derivatives,
                                 bool justHitRoot,
                                 bool& atKnot) const;
    double capTargetForStateTfunExplicit(double t, double target,
                                         const std::vector<double>& state,
                                         const std::vector<double>& derivatives,
                                         bool& hitStateTfunKnot) const;
    std::vector<double> collectStepKnots(double tStart, double tEnd) const;
    void compile();
    void compileGroups();
    void buildSsaFastPlan();
    // Evaluate the runtime rate coefficients of every functional-rate reaction
    // into `rates` (which must have one entry per compiled reaction).
    //
    // `groupValues` is the observable scratch the rate expressions are
    // resolved against.  It is supplied by the caller so that the SSA path can
    // use a per-thread buffer: the batched CPU pool shares a single
    // OdeIntegrator across its worker threads, and a shared scratch would make
    // a state-dependent rate law read another trajectory's observable values.
    //
    // `discreteReactantCounts` selects the reactant-count convention for the
    // substrate references a special rate law carries.  The stochastic paths
    // pass true: a repeated identical reactant contributes `population -
    // offset`, the distinct-reactant-pair count canonical BioNetGen uses.  The
    // deterministic path passes false: the same reference contributes the
    // plain population, the concentration-like count canonical BioNetGen's
    // continuous branch uses.
    void evaluateFunctionalRateCoefficients(double t,
                                            const double* y,
                                            double* rates,
                                            std::vector<double>& groupValues,
                                            bool failOnError = false,
                                            bool discreteReactantCounts = false,
                                            bool preferLiveEventParameters = true,
                                            const std::vector<std::size_t>* rxnSubset = nullptr,
                                            bool skipUpdateGroups = false) const;
    void updateGroups(const double* y, std::vector<double>& groupValues) const;
    void correctAlgebraicState(std::vector<double>& state, double time,
                               double tolerance) const;
    void updateFunctions(const std::vector<double>& groupValues,
                         double time,
                         std::vector<double>& functionValues,
                         const std::vector<double>* stateOverride = nullptr,
                         const std::unordered_map<std::string, double>* parametersOverride = nullptr) const;
    double evaluateCompartmentVolume(
        const ast::Compartment& comp, double time, const double* state,
        const std::unordered_map<std::string, double>& eventValues,
        const std::vector<double>* presetGroupValues = nullptr) const;
    void populateHistoryParameters(
        double time, const std::vector<double>& state,
        const std::unordered_map<std::string, double>& eventValues,
        std::unordered_map<std::string, double>& parameters) const;
    std::vector<double> historyStateAt(
        double time, const SimulationSession* sessionOverride = nullptr) const;
    std::unordered_map<std::string, double> historyParametersAt(
        double time, const SimulationSession* sessionOverride = nullptr) const;
    double evaluateExpressionWithHistory(
        const ast::Expression& expression, double time,
        const double* state,
        bool discreteReactantCounts = false,
        bool preferLiveEventParameters = true) const;
    // Same evaluation with the history parameters and observable snapshot
    // supplied by the caller.  updateFunctions evaluates many expressions
    // against one state and time, so hoisting that context out of the loop
    // avoids rebuilding it once per function.
    double evaluateExpressionWithHistoryPrepared(
        const ast::Expression& expression, double time,
        const double* state,
        const std::unordered_map<std::string, double>& parameters,
        const std::vector<double>& groupValues,
        bool discreteReactantCounts = false,
        bool preferLiveEventParameters = false,
        const SimulationSession* sessionOverride = nullptr) const;
    void recordHistoryPoint(double time, const std::vector<double>& state);
    void recordHistoryPointAtDerivTime(double time, double derivTime,
                                       const std::vector<double>& state,
                                       bool appendDuplicate = false);
    void recordHistoryJump(double time, const std::vector<double>& state);
    double reactionFlux(const CompiledReaction& reaction,
                        double rateCoefficient, const double* state) const;
    std::vector<double> outputTimes(const OdeOptions& options) const;
    std::optional<ast::Expression> parseStopIf(const OdeOptions& options) const;
    bool stopConditionMet(const ast::Expression& condition,
                          double time,
                          const std::vector<double>& state) const;
    bool steadyStateReached(const OdeOptions& options,
                            double time,
                            const std::vector<double>& state,
                            const std::vector<double>* physicalDerivatives = nullptr) const;

    OdeResult integrateEuler(const OdeOptions& opts);
    OdeResult integrateRK4(const OdeOptions& opts);
    OdeResult integrateCvode(const OdeOptions& opts, bool useAdamsFallback = false,
                             bool forceDense = false);
    OdeResult integrateIda(const OdeOptions& opts, bool forceDense = false);
    OdeResult integrateSSA(const OdeOptions& opts);
    OdeResult integrateBatchSSA(const OdeOptions& opts);
    OdeResult integrateCore(const OdeOptions& options);

    double computePropensity(const CompiledReaction& rxn,
                             const std::vector<double>& y,
                             double rateCoefficient) const;
    double computePropensity(const CompiledReaction& rxn,
                             const double* y,
                             double rateCoefficient) const;
};

} // namespace bng::engine
