#pragma once

#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "ast/Expression.hpp"
#include "engine/SsaFunctionalVm.hpp"

namespace bng::ast {
class Model;
}

namespace bng::engine {

struct GeneratedNetwork;
struct OdeOptions;
struct OdeResult;

/**
 * PLA (Partitioned Leaping Algorithm) Configuration
 *
 * Parsed from config string format: "METHOD|PREPOST|PARAMS"
 * Example: "fEuler|pre-neg:sb|eps=0.03"
 *
 * Method: fEuler, midpt, rk4
 * Checking: pre-neg:sb, pre-neg:rb, post-eps:sb, etc.
 * Params: eps=0.03, p=0.5, q=1.5, w=0.75, tau=fixed_value
 */
struct PlaConfig {
    enum class Method { fEuler, Midpoint, RK4 };
    enum class CheckType { PreNeg, PreEps, PostNeg, PostEps, Fixed };
    enum class Basis { SpeciesBased, ReactionBased };

    Method method = Method::fEuler;
    CheckType checkType = CheckType::PreNeg;
    Basis basis = Basis::SpeciesBased;

    double eps = 0.03;        // Error tolerance
    double p = 0.5;           // Acceptance probability threshold
    double q = 1.5;           // Barely acceptable tau multiplier
    double w = 0.75;          // Tau scaling factor
    double fixedTau = 0.0;    // Fixed timestep (0 = adaptive)
    double apx1 = 3.0;        // Approximation threshold 1
    double gg1 = 100.0;       // Gg1 parameter

    static PlaConfig parse(const std::string& configStr);
};

/**
 * Reaction classification for PLA
 */
enum class RxnClass {
    ExactStochastic = 0,  // Gillespie-style exact
    Poisson = 1,          // Poisson tau-leaping
    Langevin = 2,         // Langevin CLE
    Deterministic = 3     // Deterministic (ODE)
};

/**
 * PlaSimulator - Partitioned Leaping Algorithm
 *
 * Implements adaptive tau-leaping with automatic reaction classification.
 * Each reaction is classified as Exact Stochastic, Poisson, Langevin, or
 * Deterministic based on propensity magnitudes, then the appropriate
 * integration method is applied.
 *
 * Reference: bng2/Network3/src/pla/PLA.hh, PLA.cpp
 */
class PlaSimulator {
public:
    PlaSimulator(const ast::Model& model, const GeneratedNetwork& network,
                 std::filesystem::path sourceDir = {});

    OdeResult simulate(const OdeOptions& opts, const PlaConfig& config);

private:
    struct CompiledReaction {
        std::vector<std::size_t> reactantIndices;
        std::vector<std::size_t> productIndices;
        double rateConstant = 0.0;
        double statFactor = 1.0;
        bool usesObservables = false;
        double delay = 0.0;
        bool nonConsuming = false;
        std::optional<ast::Expression> functionalExpr;
        // Stoichiometry: species_index -> coefficient
        std::vector<std::pair<std::size_t, int>> stoich;
    };

    struct CompiledGroup {
        std::string name;
        std::vector<std::pair<std::size_t, double>> entries;
    };

    struct alignas(32) FastPlaRxn {
        double effRate = 0.0;        // statFactor * rateConstant (or statFactor if functional)
        std::uint32_t r0 = 0;        // kind 1..3: reactant 0; kind 4: genReactOff
        std::uint32_t r1 = 0;        // kind 2: reactant 1; kind 4: genReactLen
        std::uint32_t stoichOff = 0; // offset into non-fixed CSR stoichiometry
        std::uint16_t stoichLen = 0; // count of non-fixed stoichiometry entries
        std::uint8_t kind = 4;       // 0=Zero, 1=Uni, 2=BiDistinct, 3=BiHomo, 4=General
        std::uint8_t flags = 0;      // bit0=functional, bit1=hasDelay, bit2=nonConsuming, bit3=oobReactant
    };

    void compile();
    void compileGroups();
    void compileFunctionalVms();
    void compileDependencies();

    double computePropensity(const CompiledReaction& rxn, const std::vector<double>& state) const;
    void computeAllPropensities(const std::vector<double>& state, std::vector<double>& a) const;
    double computeTotalPropensity(const std::vector<double>& a) const;

    // Tau calculation
    double computeTau(const std::vector<double>& state, const std::vector<double>& a,
                      const PlaConfig& config) const;
    double computeTauFromMuSigma(const double* state, double a0, const PlaConfig& config,
                                 const double* mu, const double* sigma2,
                                 std::size_t& minSpHint,
                                 double maxTauForAllEsSkip = 0.0,
                                 double maxAForAllEsSkip = 0.0,
                                 bool* fastAllEsOut = nullptr) const;
    double computeTauScratch(const std::vector<double>& state, const std::vector<double>& a,
                             double a0, const PlaConfig& config,
                             std::vector<double>& mu, std::vector<double>& sigma2,
                             const std::uint64_t* activeWords = nullptr,
                             std::size_t nActiveWords = 0) const;

    // Reaction classification
    std::vector<RxnClass> classifyReactions(const std::vector<double>& a,
                                             const PlaConfig& config) const;

    // Firing generators
    void fireReactionsEuler(std::vector<double>& state, const std::vector<double>& a,
                            const std::vector<RxnClass>& classes, double tau,
                            std::mt19937_64& rng) const;

    // Postleap checking
    bool checkNegativePopulations(const std::vector<double>& state) const;
    bool checkSpeciesEps(const std::vector<double>& savedState,
                         const std::vector<double>& newState,
                         double eps, double wFactor) const;
    void clampNegatives(std::vector<double>& state) const;

    // Observable computation
    void updateObservables(const std::vector<double>& state,
                          std::vector<double>& obsValues) const;

    const ast::Model& model_;
    const GeneratedNetwork& network_;
    std::filesystem::path sourceDir_;
    std::vector<CompiledReaction> compiledRxns_;
    std::vector<CompiledGroup> compiledGroups_;
    std::vector<FastPlaRxn> fastRxns_;
    std::vector<std::uint32_t> stoichSp_;
    std::vector<std::int32_t> stoichCoeff_;
    std::vector<double> stoichCoeffD_;
    std::vector<double> stoichCoeffSqD_;
    std::vector<std::uint32_t> genReactSp_;
    std::vector<std::uint8_t> genReactDupOff_;
    std::vector<std::uint32_t> obsOff_;
    std::vector<std::uint32_t> obsSp_;
    std::vector<double> obsWeight_;
    std::vector<SsaFunctionalVm> funcVms_;
    std::vector<std::int32_t> rxnVmIdx_;
    std::vector<std::uint32_t> funcUsedObs_;
    std::vector<std::uint32_t> spToRxnOff_;
    std::vector<std::uint32_t> spToRxn_;
    std::vector<std::uint32_t> rxnToRxnOff_;
    std::vector<std::uint32_t> rxnToRxn_;
    std::vector<std::uint32_t> spToObsOff_;
    std::vector<std::uint32_t> spToObs_;
    std::vector<double> spToObsWt_;
    std::vector<std::uint32_t> obsToFuncRxnOff_;
    std::vector<std::uint32_t> obsToFuncRxn_;
    std::vector<std::uint32_t> nonFixedSpecies_;
    std::vector<std::uint32_t> delayReactOff_;
    std::vector<std::uint32_t> delayReactSp_;
    std::vector<std::int32_t> delayReactCount_;
    std::vector<std::uint32_t> delayProdOff_;
    std::vector<std::uint32_t> delayProdSp_;
    std::vector<std::uint8_t> fixedSpecies_;
    std::vector<double> speciesG_;
    std::vector<double> invSpeciesG_;
    std::size_t nSpecies_ = 0;
    bool tIsUserSymbol_ = false;
    bool hasFunctional_ = false;
    bool allFuncCompiled_ = false;
    bool hasAnyDelay_ = false;
    double modelTimeScale_ = 1.0;
};

} // namespace bng::engine
