#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "ast/Expression.hpp"
#include "ast/Model.hpp"
#include "ast/ModelFunctionEvaluator.hpp"
#include "NetworkGenerator.hpp"
#include "OdeIntegrator.hpp"

namespace bng::engine {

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
    class PropensityTree {
    public:
        void assign(const std::vector<double>& values);
        void add(std::size_t index, double delta) noexcept {
            total_ += delta;
            if (mode_ == 1) {
                l1_[index >> 3] += delta;
            } else if (mode_ == 2) {
                l1_[index >> 4] += delta;
                l2_[index >> 8] += delta;
            }
        }
        double total() const noexcept { return total_; }
        void setTotal(double t) noexcept { total_ = t; }
        std::uint8_t mode() const noexcept { return mode_; }
        double* l1Data() noexcept { return l1_.data(); }
        double* l2Data() noexcept { return l2_.data(); }
        const double* l1Data() const noexcept { return l1_.data(); }
        const double* l2Data() const noexcept { return l2_.data(); }
        std::size_t l1Size() const noexcept { return l1_.size(); }
        std::size_t l2Size() const noexcept { return l2_.size(); }
        std::size_t select(double target) const noexcept;

    private:
        const double* leaves_ = nullptr;
        std::size_t count_ = 0;
        std::vector<double> l1_;
        std::vector<double> l2_;
        double total_ = 0.0;
        std::uint8_t mode_ = 0; // 0: direct <=32, 1: B=8 2-level <=128, 2: B=16 3-level >128
    };

    enum class VmOp : std::uint8_t {
        Const,
        Obs,
        Add, Sub, Mul, Div, Mod, Pow,
        Neg, Not,
        Eq, Neq, Gt, Ge, Lt, Le, Xor,
        Exp, Ln, Log10, Log2, Sqrt, Abs,
        Sin, Cos, Tan, Asin, Acos, Atan,
        Sinh, Cosh, Tanh, Asinh, Acosh, Atanh,
        Rint, Floor, Ceil,
        Min2, Max2,
        JumpIfZero,
        Jump,
        AndShort,
        OrShort,
        ToBool,
        Sat3,
        MM4,
        Hill4,
    };

    struct VmInstr {
        VmOp op = VmOp::Const;
        std::uint32_t idx = 0;
        double imm = 0.0;
    };

    struct VmProgram {
        enum class FastForm : std::uint8_t {
            None = 0,
            Const,
            LinearObs,
            InvLinearObs,
            Hill1Obs,
            Bytecode,
        };
        std::vector<VmInstr> code;
        std::uint32_t maxStack = 0;
        std::uint32_t obs0 = 0;
        double c0 = 0.0;
        double c1 = 0.0;
        double c2 = 0.0;
        FastForm form = FastForm::None;
        bool valid = false;

        bool eval(const double* obs, double& out) const noexcept {
            switch (form) {
                case FastForm::Const:
                    out = c0;
                    return true;
                case FastForm::LinearObs:
                    out = c0 * obs[obs0] + c1;
                    return true;
                case FastForm::InvLinearObs:
                    out = c0 / (c1 + obs[obs0]);
                    return true;
                case FastForm::Hill1Obs: {
                    const double x = obs[obs0];
                    out = c0 + (c1 * x) / (c2 + x);
                    return true;
                }
                case FastForm::Bytecode:
                    return evalBytecode(obs, out);
                default:
                    return false;
            }
        }
        bool evalBytecode(const double* obs, double& out) const noexcept;
    };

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

    struct alignas(32) FastRxn {
        double rateConstant = 0.0;
        std::uint32_t r0 = 0;
        std::uint32_t r1 = 0;
        std::uint32_t p0 = 0;
        std::uint32_t p1 = 0;
        // kind: 0=Zero, 1=Uni, 2=BiDistinct, 3=BiHomo, 4=General (fallback)
        std::uint8_t kind = 4;
        std::uint8_t nP = 0;        // 0, 1, 2, or 3 (>2 -> fallback)
        std::uint8_t fixedMask = 0; // bit0:r0, bit1:r1, bit2:p0, bit3:p1
        std::uint8_t flags = 0;     // bit0:usesObs, bit1:hasDelay
    };
    static_assert(sizeof(FastRxn) == 32);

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
};

} // namespace bng::engine
