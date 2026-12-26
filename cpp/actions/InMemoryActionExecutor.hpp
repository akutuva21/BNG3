#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "ast/Expression.hpp"
#include "ast/Model.hpp"
#include "ast/Parameter.hpp"
#include "compile/Document.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "engine/SimulationSession.hpp"

namespace bng::actions {

struct PreNetworkSeedOverride {
    std::string pattern;
    std::string compartment;
    bool constant = false;
    double amount = 0.0;
    std::optional<ast::Expression> symbolicAmount;
    bool modifiedByConcAction = false;
};

struct InMemoryConcentrationSnapshot {
    std::vector<double> numeric;
    std::unordered_map<std::size_t, ast::Expression> symbolic;
    std::vector<bool> hasNumericOverride;
    std::optional<engine::SimulationSession> simulationSession;
    std::optional<double> lastSimulationEndTime;
    std::vector<double> lastSimulationState;
    std::vector<PreNetworkSeedOverride> preNetworkOverrides;
};

enum class ActionYieldStatus {
    Completed,
    YieldNfPhase,
    YieldInterchangeOp,
};

struct ActionYieldPhaseOptions {
    std::string method = "nf";
    std::string engine;
    double tStart = 0.0;
    double tEnd = 10.0;
    std::size_t nSteps = 20;
    std::optional<unsigned int> seed;
    std::optional<std::uint64_t> maxEvents;
    std::optional<std::uint64_t> maxSimSteps;
    std::optional<int> utl;
    std::optional<int> gml;
    std::optional<bool> cb;
    std::optional<double> equil;
    bool continueSimulation = false;
    std::string suffix;
};

struct ActionYield {
    ActionYieldStatus status = ActionYieldStatus::Completed;
    std::string yieldId;
    std::size_t phaseIndex = 0;
    std::size_t actionIndex = 0;
    std::string actionName;
    std::string targetModule; // "bng3_nf" or "bng3_interchange"
    std::string bnglSource;
    std::map<std::string, double> parameterOverrides;
    std::map<std::string, double> speciesOverrides;
    std::map<std::string, double> compartmentOverrides;
    std::string format;
    ActionYieldPhaseOptions phaseOptions;
};

struct YieldResumeInput {
    std::string yieldId;
    bool ok = true;
    bool completed = true;
    bool truncated = false;
    std::string truncationReason;
    std::optional<double> lastValidTime;
    std::map<std::string, double> finalSpecies;
    std::map<std::string, double> finalObservables;
    std::string error;
};

struct InMemoryPhaseResult {
    std::size_t phaseIndex = 0;
    std::size_t actionIndex = 0;
    std::string actionName;
    std::string suffix;
    std::string method;
    std::string engineCore; // "cvode"|"cvode_sparse"|"rk4"|"euler"|"ssa"|"pla"|"psa"
    std::string solver;
    std::optional<unsigned int> seed;
    bool continueSimulation = false;
    double tStart = 0.0;
    double tEnd = 0.0;
    engine::OdeResult odeResult;
    std::vector<std::string> speciesNames;
    std::vector<std::string> observableNames;
    std::vector<std::string> functionNames;
};

struct InMemoryExecutionResult {
    bool ok = true;
    ActionYieldStatus yieldStatus = ActionYieldStatus::Completed;
    std::optional<ActionYield> yield;
    bool truncated = false;
    bool stoppedByCondition = false;
    std::string truncationReason;
    std::optional<double> lastValidTime;
    std::size_t phasesExecuted = 0;
    std::size_t phasesRequested = 0;
    std::vector<InMemoryPhaseResult> phases;
    std::vector<engine::OdeResult::FiringLogEntry> firingLog;
    std::vector<std::string> warnings;
    std::string errorStage;
    std::string errorCode;
    std::string errorMessage;
};

struct InMemoryExecutionState {
    std::optional<engine::GeneratedNetwork> network;
    std::unordered_map<std::string, InMemoryConcentrationSnapshot> savedConcentrations;
    std::unordered_map<std::string, std::vector<ast::Parameter>> savedParameters;
    std::unordered_map<std::size_t, ast::Expression> activeConcExpressions;
    std::vector<bool> activeNumericOverrides;
    std::vector<double> lastSimulationState;
    std::optional<double> lastSimulationEndTime;
    std::set<std::string> retainedSetParameterTargets;
    std::optional<ast::ParameterList> stagedParameters;
    std::vector<PreNetworkSeedOverride> preNetworkOverrides;
    bool pendingPreNetworkOverrides = false;
    bool quitRequested = false;
    bool truncated = false;
    bool stoppedByCondition = false;
    std::string truncationReason;
    std::optional<double> lastValidTime;

    // Cross-module yield state (used by hosted WASM host_finite.cpp)
    std::uint64_t yieldCounter = 0;
    std::optional<ActionYield> pendingYield;
    bool yieldInProtocol = false;
    std::size_t yieldLoopIndex = 0;
    std::size_t yieldCompiledActionIndex = 0;
    std::size_t yieldPhasesExecuted = 0;
    std::size_t yieldPhasesRequested = 0;
    std::vector<InMemoryPhaseResult> yieldAccumulatedPhases;
    std::vector<engine::OdeResult::FiringLogEntry> yieldAccumulatedFiringLog;
    std::vector<std::string> yieldAccumulatedWarnings;

    void reset() {
        *this = InMemoryExecutionState{};
    }
};

struct InMemoryExecutionOptions {
    bool failClosedOnHostFs = true;
    bool yieldOnNetworkFree = true;
    bool yieldOnInterchange = true;
    bool recordFirings = false;
    std::size_t maxFiringEvents = 0;
    std::optional<std::size_t> maxEventsBudget;
    std::optional<std::size_t> maxSimStepsBudget;
    std::optional<std::size_t> maxSpeciesBudget;
    std::optional<std::size_t> maxReactionsBudget;
    std::optional<std::size_t> maxIterationsBudget;
    std::optional<double> maxAggBudget;
    std::optional<std::string> sourceName;

    // Optional hooks supplied by native ActionDispatch (never used in hosted WASM)
    std::function<void(const ast::Model&)> onValidateTfun;
    std::function<void(const ast::Model&, engine::OdeIntegrator&)> onPrepareIntegrator;
    std::function<bool(const ast::Model&, const engine::GeneratedNetwork&, bool preserveCurrentAmounts)> onRefreshLoadedNet;
    std::function<bool(const ast::Model&, engine::GeneratedNetwork&)> onRefreshLoadedNetSeeds;
    std::function<bool(const ast::Action&, engine::GeneratedNetwork&)> onCheckExistingNetForGenerate;
    std::function<void(const ast::Model&, const engine::GeneratedNetwork&, bool evaluateExpressions, bool isExplicitGenerate)> onWriteNetwork;
    std::function<void(const ast::Action&, ast::Action&)> onPrepareSimulateAction;
    std::function<bool(const ast::Action&, const engine::OdeOptions&, const std::string& backendArg, engine::OdeResult& outResult, double poplevel, bool pScaleChecker)> onSimulateBackend;
    std::function<engine::OdeResult(const std::string& method, const engine::OdeOptions& opts, const std::string& plaConfig, double poplevel, bool pScaleChecker)> onSimulatePlaPsa;
    std::function<void(const ast::Action&, const engine::OdeOptions&, const engine::OdeResult&, bool continueSimulation, bool printActiveSpecies)> onSimulationOutput;
    std::function<bool(const ast::Action&, const std::string& netfileArg)> onLoadNetfile;
    std::function<bool(const ast::Action&, std::size_t loopIdx, std::size_t actionIndex, bool inProtocol)> onDispatchAction;
    std::function<void(const std::string&)> onWarning;
};

class InMemoryActionExecutor {
public:
    explicit InMemoryActionExecutor(ast::Model& model);
    InMemoryActionExecutor(ast::Model& model, InMemoryExecutionState& externalState);

    ast::Model& model() noexcept { return model_; }
    const ast::Model& model() const noexcept { return model_; }

    InMemoryExecutionState& state() noexcept { return *state_; }
    const InMemoryExecutionState& state() const noexcept { return *state_; }
    const compile::Document& document() const noexcept { return generator_.document(); }

    void reset();
    void refreshCompiledModel();

    void applyParameterOverrides(const std::map<std::string, double>& overrides);
    void applySpeciesOverrides(const std::map<std::string, double>& overrides);
    void applyCompartmentOverrides(const std::map<std::string, double>& overrides);

    void ensureNetwork(const InMemoryExecutionOptions& opts = {});
    void generateNetwork(const ast::Action& action,
                         const InMemoryExecutionOptions& opts = {});

    void setParameter(const std::string& target,
                      const std::string& valueText,
                      std::optional<std::size_t> actionIndex = std::nullopt,
                      bool refreshNet = true,
                      const InMemoryExecutionOptions& opts = {});
    void saveParameters(const std::string& label = "default");
    void resetParameters(const std::string& label = "default",
                         bool refreshNet = true,
                         const InMemoryExecutionOptions& opts = {});

    void setConcentration(const std::string& target,
                          const std::string& valueText,
                          bool nextActionIsNetworkFree = false,
                          std::optional<double> compiledStaticValue = std::nullopt,
                          const char* errorPrefix = "setConcentration target species not found: ",
                          const InMemoryExecutionOptions& opts = {});
    void addConcentration(const std::string& target,
                          const std::string& valueText,
                          bool nextActionIsNetworkFree = false,
                          std::optional<double> compiledStaticValue = std::nullopt,
                          const char* errorPrefix = "addConcentration target species not found: ",
                          const InMemoryExecutionOptions& opts = {});
    void saveConcentrations(const std::string& label = "default",
                            const InMemoryExecutionOptions& opts = {});
    void resetConcentrations(const std::string& label = "default",
                             bool throwOnSeedEvalError = false,
                             const InMemoryExecutionOptions& opts = {});

    void setVolume(const std::string& target,
                   double value,
                   bool refreshNet = true,
                   const InMemoryExecutionOptions& opts = {});
    void setOption(const std::string& optionName,
                   const std::string& optionValue,
                   bool failClosedOnHostFs = true);
    void setModelName(const std::string& name);
    void setSubstanceUnits(const std::string& value);

    InMemoryExecutionResult executeActions(const InMemoryExecutionOptions& opts = {});
    InMemoryExecutionResult executeProtocol(const InMemoryExecutionOptions& opts = {});
    InMemoryExecutionResult executeOnePhase(const ast::Action& action,
                                            const InMemoryExecutionOptions& opts = {});
    InMemoryExecutionResult resumeAfterYield(const YieldResumeInput& resume,
                                             const InMemoryExecutionOptions& opts = {});

    InMemoryPhaseResult runFiniteSimulationAction(
        const ast::Action& actionOrig,
        std::size_t phaseIndex,
        std::size_t actionIndex,
        const compile::ProtocolAction::SimulationOptions* compiledOptions = nullptr,
        const InMemoryExecutionOptions& opts = {});

    std::string exportBngl(bool includeNetwork = false,
                           bool evaluateExpressions = false) const;
    std::string exportGraph(const std::string& type,
                            const std::string& format = "gml",
                            const InMemoryExecutionOptions& opts = {});

    // Shared pure helper utilities (also reused by native ActionDispatch)
    static std::string trim(std::string value);
    static std::string stripQuotes(const std::string& text);
    static std::string lowercase(std::string value);
    static std::string formatScalar(double value);
    static std::string readArgument(const ast::Action& action,
                                    const std::string& key,
                                    const std::string& fallback = {});
    static bool parseBoolean(const std::string& text, bool defaultValue = false);
    static double parseScalarValue(const std::string& text, ast::Model& model);
    static std::vector<double> parseScalarList(const std::string& text,
                                               ast::Model& model,
                                               const std::string& name);
    static std::vector<double> parseSampleTimes(const std::string& text,
                                                ast::Model& model);
    static std::size_t parseNonNegativeCount(const std::string& text,
                                             ast::Model& model,
                                             const std::string& name);
    static std::size_t parseSimulationStepCount(const std::string& text,
                                                ast::Model& model);
    static std::string resolveSimulationMethod(const ast::Action& action);
    static bool isNetworkFreeMethod(const std::string& method);
    static bool isNetworkFreeAction(const ast::Action& action);
    static bool hasFileBackedTfun(const ast::Model& model);
    static std::optional<std::size_t> findSpeciesIndex(
        const engine::GeneratedNetwork& network,
        const std::string& target,
        ast::Model& model);
    static std::vector<double> snapshotConcentrations(
        const engine::GeneratedNetwork& network);
    static void restoreConcentrations(engine::GeneratedNetwork& network,
                                      const std::vector<double>& values);

    static constexpr std::size_t kMaxSimSteps = 10000000;
    static constexpr std::size_t kMaxScanPts = 1000000;

    template <typename IntT>
    static IntT parseBoundedInt(const std::string& text,
                                ast::Model& model,
                                IntT minVal,
                                IntT maxVal,
                                const std::string& name) {
        const double value = parseScalarValue(text, model);
        if (!std::isfinite(value) || std::floor(value) != value) {
            throw std::runtime_error(
                name + " must be a finite integer (got '" + text + "')");
        }
        if constexpr (std::is_unsigned_v<IntT>) {
            const double limit = std::ldexp(1.0, std::numeric_limits<IntT>::digits);
            const double maxDouble = static_cast<double>(maxVal);
            if (value < static_cast<double>(minVal) ||
                (maxDouble < limit && value > maxDouble)) {
                throw std::runtime_error(
                    name + " must be in range [" + std::to_string(minVal) + ", " +
                    std::to_string(maxVal) + "] (got '" + text + "')");
            }
            if (value < 0.0 || value >= limit) {
                throw std::runtime_error(
                    name + " is out of supported integer range (got '" + text + "')");
            }
            const auto castVal = static_cast<IntT>(value);
            if (castVal < minVal || castVal > maxVal) {
                throw std::runtime_error(
                    name + " must be in range [" + std::to_string(minVal) + ", " +
                    std::to_string(maxVal) + "] (got '" + text + "')");
            }
            return castVal;
        } else {
            const double maxLimit = std::ldexp(1.0, std::numeric_limits<IntT>::digits);
            const double minLimit = -maxLimit;
            const double minDouble = static_cast<double>(minVal);
            const double maxDouble = static_cast<double>(maxVal);
            if ((minDouble >= minLimit && value < minDouble) ||
                (maxDouble < maxLimit && value > maxDouble)) {
                throw std::runtime_error(
                    name + " must be in range [" + std::to_string(minVal) + ", " +
                    std::to_string(maxVal) + "] (got '" + text + "')");
            }
            if (value < minLimit || value >= maxLimit) {
                throw std::runtime_error(
                    name + " is out of supported integer range (got '" + text + "')");
            }
            const auto castVal = static_cast<IntT>(value);
            if (castVal < minVal || castVal > maxVal) {
                throw std::runtime_error(
                    name + " must be in range [" + std::to_string(minVal) + ", " +
                    std::to_string(maxVal) + "] (got '" + text + "')");
            }
            return castVal;
        }
    }

private:
    ast::Model& model_;
    std::unique_ptr<InMemoryExecutionState> ownedState_;
    InMemoryExecutionState* state_;
    engine::NetworkGenerator generator_;

    void resetActiveConcentrationTracking(std::size_t speciesCount);
    void markPostSimulationConcentrations();
    InMemoryConcentrationSnapshot captureConcentrationSnapshot() const;
    void applyConcentrationSnapshot(engine::GeneratedNetwork& net,
                                    const InMemoryConcentrationSnapshot& snap,
                                    bool reevaluateSeedsIfNotRegenerated);
    void refreshModelSeedAmounts(engine::GeneratedNetwork& net);
    void refreshNetworkForParameterChange(bool preserveCurrentAmounts,
                                          bool writeImplicitNet,
                                          const InMemoryExecutionOptions& opts);
    void applyPendingPreNetworkOverridesToNetwork();
    void ensurePreNetworkOverridesFromModel();
    ast::ParameterList& parameterCandidate();
    void replaceParameterIn(ast::ParameterList& parameters,
                            ast::Parameter replacement);
    void replaceParameter(ast::Parameter replacement);
    void evaluateParametersAndRefresh();
    ast::Expression parseSetParameterValue(std::optional<std::size_t> actionIndex,
                                           const std::string& target,
                                           const std::string& valueText,
                                           const ast::ParameterList& parameters,
                                           std::set<std::string>& retainedTargets);
    void setParameterValue(std::optional<std::size_t> actionIndex,
                           const std::string& target,
                           const std::string& valueText);
    bool hasNetworkConcentrationOverrides() const;
    ActionYield buildNfYield(const ast::Action& action,
                             std::size_t phaseIndex,
                             std::size_t actionIndex);
    ActionYield buildInterchangeYield(const ast::Action& action,
                                      const std::string& format,
                                      std::size_t phaseIndex,
                                      std::size_t actionIndex);
    InMemoryExecutionResult executeActionList(
        const std::vector<ast::Action>& actions,
        std::size_t startLoopIdx,
        std::size_t startCompiledActionIdx,
        bool inProtocol,
        const InMemoryExecutionOptions& opts,
        InMemoryExecutionResult& accum);
};

} // namespace bng::actions
