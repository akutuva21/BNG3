#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "ast/Expression.hpp"
#include "ast/Model.hpp"
#include "ast/ModelFunctionEvaluator.hpp"
#include "NetworkGenerator.hpp"
#include "OdeIntegrator.hpp"
#include "engine/SsaFunctionalVm.hpp"

namespace bng::engine {

class SsaSimulator;

/**
 * PsaSimulator - Partial Scaling Algorithm (PSA) / Partial Scaling Approximation Simulation
 *
 * Faithfully implements the PSA algorithm from BNG2 Network3/src/network.cpp:
 *   - init_adaptive_scaling_network()
 *   - adaptive_scaling_network()
 *   - rxn_rate_scaled()
 *   - update_concentrations_psa()
 *   - update_rxn_rates_psa()
 *
 * The PSA algorithm is a Gillespie-type SSA with adaptive propensity scaling.
 * For each reaction, a scaling factor s[i] is computed based on the minimum
 * population of reactants/products relative to poplevel. Propensities are
 * computed using scaled concentrations: rate = k * prod((X[r]/s - n_offset))
 * * s^(n_reactants-1), and concentrations are updated by +/- s[i] per firing
 * (instead of +/- 1 in standard SSA).
 *
 * When poplevel=0, scaling factors are all 1 and this degenerates to pure SSA.
 *
 * Reference: BNG2 Network3/src/network.cpp, lines ~2656-3053, 5282-5351,
 *            5909-5975, 6121-6182, 6279-6372
 */
class PsaSimulator {
public:
    PsaSimulator(const ast::Model& model, const GeneratedNetwork& network,
                 std::filesystem::path sourceDir = {});
    ~PsaSimulator();

    /**
     * Run PSA simulation.
     * @param opts      Standard simulation options (t_end, n_steps, seed, etc.)
     * @param poplevel  Population scaling target. Scaling factor for each reaction
     *                  is floor(minPop / poplevel) where minPop is the minimum
     *                  population among reactants (and products if pScaleChecker).
     *                  When poplevel <= 0, scaling = 1 (pure SSA).
     * @param pScaleChecker  If true, also check product populations when
     *                       computing scaling factors. Default true (matches Perl).
     */
    OdeResult simulate(const OdeOptions& opts, double poplevel,
                       bool pScaleChecker = true);

private:
    using PropensityTree = SsaPropensityTree;
    using VmProgram = SsaFunctionalVm;
    using FastRxn = SsaFastRxn;

    enum class PsaRateLawKind {
        Elementary,
        Saturation,
        MichaelisMenten,
        Hill,
    };

    struct CompiledReaction {
        std::vector<std::size_t> reactantIndices;  // 0-based species indices
        std::vector<std::size_t> productIndices;
        std::vector<double> reactantOffsets;         // prior identical-reactant count per slot
        std::vector<double> reactantMultiplicities;  // total multiplicity of reactantIndices[i]
        double rateConstant = 0.0;    // evaluated base rate (prefactor * k)
        double statFactor = 1.0;      // unit_conversion * stat_factor
        bool isTotalRate = false;
        bool isAbsoluteFlux = false;
        bool usesObservables = false;
        double delay = 0.0;
        bool nonConsuming = false;
        PsaRateLawKind rateLawKind = PsaRateLawKind::Elementary;
        std::optional<ast::Expression> functionalExpr;
        std::vector<ast::Expression> rateLawArgExprs;
        std::vector<double> staticRateLawArgs;
    };

    struct CompiledGroup {
        std::string name;
        std::vector<std::pair<std::size_t, double>> entries;  // (speciesIndex, weight)
    };

    struct FastTyped;
    void compile();
    void compileGroups();
    void compileFunctionalVms();
    double evalFastTyped(const FastTyped& ft, const double* st, double effStatFactor,
                         double a0, double a1, double a2, double a3,
                         double poplevel, bool pScaleChecker, double& scaling) const;

    /**
     * Compute the scaled propensity for a reaction (ELEMENTARY rate law).
     * Faithful port of rxn_rate_scaled() from network.cpp.
     *
     * Computes: rate = stat_factor * k * prod((X[r]/s - n_offset)) * s^(n-1)
     * where s = floor(minPop / poplevel), minPop = min population among
     * reactants (and optionally products), and n_offset handles repeated
     * reactant species.
     *
     * @param rxnIdx      Index of the reaction
     * @param state       Current concentrations
     * @param poplevel    Population level threshold
     * @param pScaleChecker  Whether to check products too
     * @param[out] scaling  The computed scaling factor for this reaction
     * @return The scaled propensity
     */
    double rxnRateScaled(std::size_t rxnIdx, const std::vector<double>& state,
                         double poplevel, bool pScaleChecker,
                         double& scaling) const;

    /**
     * Update concentrations after firing reaction irxn (PSA version).
     * Faithful port of update_concentrations_psa() from network.cpp.
     *
     * Reactant concentrations decrease by s[irxn], product concentrations
     * increase by s[irxn]. Returns true if a force_update of rates is needed
     * (when any affected species drops below threshold).
     */
    bool updateConcentrationsPsa(std::size_t irxn, std::vector<double>& state,
                                 const std::vector<double>& scaling) const;

    /**
     * Update reaction rates after firing reaction irxn (PSA version).
     * Faithful port of update_rxn_rates_psa() from network.cpp.
     *
     * Recomputes propensities for all reactions that depend on the species
     * affected by reaction irxn.
     */
    void updateRxnRatesPsa(std::size_t irxn, std::vector<double>& propensities,
                           std::vector<double>& scaling, double& aTot,
                           const std::vector<double>& state,
                           double poplevel, bool pScaleChecker,
                           PropensityTree& propensityTree) const;

    /**
     * Select a reaction from cumulative propensity in logarithmic time.
     */
    std::size_t selectNextRxn(const PropensityTree& propensityTree,
                              std::mt19937_64& rng) const;
    std::size_t selectNextRxn(const PropensityTree& propensityTree,
                              std::mt19937_64& rng,
                              std::uniform_real_distribution<double>& dist) const noexcept;

    /**
     * Build dependency lists: for each reaction, which other reactions
     * need their propensities recomputed when this reaction fires.
     * Faithful port of create_update_lists() from network.cpp.
     */
    void createUpdateLists();

    // Observable computation
    void updateObservables(const std::vector<double>& state,
                           std::vector<double>& obsValues) const;

    const ast::Model& model_;
    const GeneratedNetwork& network_;
    std::filesystem::path sourceDir_;
    ast::ModelFunctionEvaluator functionEvaluator_;
    std::vector<CompiledReaction> compiledRxns_;
    std::vector<FastRxn> fastRxns_;
    std::vector<CompiledGroup> compiledGroups_;
    std::vector<std::uint8_t> fixedSpecies_;
    std::size_t nSpecies_ = 0;
    std::size_t nReactions_ = 0;
    bool tIsUserSymbol_ = false;
    double modelTimeScale_ = 1.0;

    // Dependency lists: rxnUpdateRxn_[i] = list of reaction indices whose
    // propensities must be recomputed when reaction i fires.
    std::vector<std::vector<std::size_t>> rxnUpdateRxn_;
    std::vector<std::uint32_t> depOffsets_;
    std::vector<std::uint32_t> depTargets_;
    std::vector<std::uint32_t> depNoProdOffsets_;
    std::vector<std::uint32_t> depNoProdTargets_;

    struct FastTyped {
        double statFactor = 1.0;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        std::uint32_t r0 = 0, r1 = 0, p0 = 0, p1 = 0;
        std::uint8_t nR = 0;
        std::uint8_t nP = 0;
        std::uint8_t fixedMask = 0;
        std::uint8_t nArgs = 0;
        // subKind: 0=Fallback, 1=Sat2_Distinct, 2=MM_1R, 3=MM_2R, 4=MM_3Arg, 5=MM_4Arg, 6=Hill_4Arg, 7=Hill_1R
        std::uint8_t subKind = 0;
        bool hasFuncPrefactor = false;
        bool hasFuncArgs = false;
    };

    // Cold side-tables for functional rates & incremental observable updates
    std::vector<VmProgram> funcVms_;
    std::vector<std::uint32_t> rxnFuncVmIdx_;
    std::vector<std::uint32_t> rxnArgVmOffset_;
    std::vector<std::uint32_t> rxnArgVmCount_;
    std::vector<VmProgram> argVms_;
    std::vector<FastTyped> fastTyped_;
    std::vector<std::uint32_t> rxnTypedIdx_;
    std::vector<std::vector<std::uint32_t>> rxnUsedObs_;
    std::vector<std::uint32_t> rxnObsOffsets_;
    std::vector<std::uint32_t> rxnObsIndices_;
    std::vector<double> rxnObsDeltas_;
    bool hasAnyFunctional_ = false;
    bool hasAnyDelays_ = false;
    mutable std::unique_ptr<SsaSimulator> ssaDelegate_;
};

} // namespace bng::engine
