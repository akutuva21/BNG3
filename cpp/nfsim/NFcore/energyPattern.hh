/*
 * energyPattern.hh
 *
 * Energy-based BioNetGen (eBNGL) support for NFsim.
 *
 * Implements the energy rule expansion algorithm from:
 *   Sekar, J. A. P. (2015). "Rule-based Modeling of Cell Signaling."
 *   PhD Dissertation, University of Pittsburgh, Chapter 3.
 *
 * The key insight (Corollary 3.3-43): only energy pattern embeddings
 * that overlap with the reaction center contribute to ΔG. This allows
 * each energy rule to be expanded into a finite set of conventional
 * rules with pre-computed rate constants, eliminating any runtime
 * energy computation or rejection sampling.
 *
 * Architecture:
 *   1. EnergyPatternInfo  — lightweight descriptor parsed from XML,
 *                           used for expansion analysis
 *   2. EnergyFunction     — holds all energy patterns + parameters,
 *                           drives the expansion
 *   3. ExpandedRule       — output of expansion: a conventional rule
 *                           with a pre-computed rate constant
 *
 * Authors: Achyudhan Kutuva, James R. Faeder
 */

#ifndef ENERGYPATTERN_HH_
#define ENERGYPATTERN_HH_

#include <string>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <cstdint>
#include <cmath>
#include <functional>

#include "compile/energy/BarrierTable.hpp"
#include "compile/energy/DrivenEnergy.hpp"
#include "compile/energy/EnergyDeltaPlan.hpp"

namespace NFcore {

    class System;
    class TemplateMolecule;
    class MoleculeType;
    class TransformationSet;

    /*
     * Lightweight description of one molecule within an energy pattern.
     * Parsed directly from XML — no TemplateMolecule needed.
     */
    struct EpMolecule {
        std::string typeName;     // e.g. "S"
        std::string xmlId;        // molecule id within the pattern XML
        std::string compartment;  // optional compartment constraint, e.g. "PM"

        // Components mentioned in this molecule within the pattern.
        // Key: component name (e.g. "A"), Value: bond partner xmlId or "" if unbound requirement
        // A component listed here with a bond means the pattern REQUIRES that bond.
        struct CompInfo {
            std::string name;           // component name, e.g. "A"
            std::string bondPartnerId;  // xmlId of partner comp, or "" if free/wildcard
            bool        isBound;        // true if pattern requires this comp bound
            std::string stateConstraint;// internal state constraint, or "" if none
            bool        isWildcardBound = false; // true if pattern specifies !+ wildcard bond
            bool        isUnbound = false;       // true if pattern explicitly requires unbound site
        };
        std::vector<CompInfo> components;
    };

    /*
     * Lightweight description of an energy pattern parsed from XML.
     * Contains enough info to analyze overlaps with reaction centers
     * and determine context conditions for rule expansion.
     */
    struct EnergyPatternInfo {
        std::string id;           // pattern id from XML
        double      energyValue;  // Gibbs free energy of formation
        std::string speciesCompartment; // optional species-prefix compartment (e.g. @PM:L.R)
        std::vector<EpMolecule> molecules;

        // Bond pairs within this pattern: (mol_idx_1, comp_idx_1, mol_idx_2, comp_idx_2)
        struct Bond {
            int mol1, comp1, mol2, comp2;
        };
        std::vector<Bond> bonds;

        // Optional live parameter evaluator for RNF set/update refresh
        std::function<double(const std::map<std::string, double>&)> energyEvaluator;
    };

    /*
     * Describes a "context condition" — an additional constraint on a
     * reactant component that must be resolved during expansion.
     *
     * For example, if an energy pattern requires S(A!1,B!2).A(s!1).B(s!2),
     * and the reaction center is the A-s bond, then the context condition
     * is: "S.B must be bound to B.s".
     */
    struct ContextCondition {
        enum class Kind { Bond, State, Unbound, Compartment, SpeciesCompartment };
        std::string molType;      // molecule type name (e.g. "S")
        int         reactantIdx = 0;  // which reactant (0 or 1) this is on
        std::string compName;     // component name (e.g. "B")
        bool        isCenterSite = false; // true if condition is on the reaction-center site itself
        // The partner type and site, if the condition requires a specific bond
        std::string partnerType;  // e.g. "B" (empty for wildcard !+)
        std::string partnerComp;  // e.g. "s"
        // Which energy pattern(s) this condition gates
        std::vector<int> gatedPatternIndices;
        Kind        kind = Kind::Bond;
        std::string stateValue;   // for Kind::State: required internal state; for Kind::Compartment: required compartment
        std::vector<std::pair<std::string, std::string>> partnerStates; // for Kind::Bond: partner (comp, state)
        std::vector<std::string> partnerEmptyComps; // for Kind::Bond: partner components that must be unbound
        std::string partnerCompartment; // for Kind::Bond: optional partner compartment constraint
    };

    /*
     * Output of the expansion: one conventional rule with a fixed rate.
     */
    struct ExpandedRuleInfo {
        std::string name;
        double      rate;
        double      deltaG;
        bool        isForward;  // true = binding, false = unbinding (for reversible rules)

        // Context constraints to add to reactant templates.
        struct ContextConstraint {
            int         reactantIdx = 0;
            std::string compName;
            bool        mustBeBound = false;
            bool        isCenterSite = false;
            ContextCondition::Kind kind = ContextCondition::Kind::Bond;
            std::string stateValue;   // for Kind::State: required/excluded state; for Kind::Compartment: required/excluded compartment
            std::string partnerType;  // for Kind::Bond: specific partner molecule type (empty for wildcard !+)
            std::string partnerComp;  // for Kind::Bond: specific partner component
            std::vector<std::pair<std::string, std::string>> partnerStates; // for Kind::Bond: partner state constraints
            std::vector<std::string> partnerEmptyComps; // for Kind::Bond: partner components that must be unbound
            std::string partnerCompartment; // for Kind::Bond: optional partner compartment constraint
        };
        std::vector<ContextConstraint> constraints;
        // Signed pattern contributions (patternIndex, +1.0 / -1.0) active in this variant,
        // used to recompute deltaG live under RNF set/update.
        std::vector<std::pair<int, double>> activePatternContributions;
    };

    /*
     * Compact representation of the context-dependent part of a binding
     * energy rule. The legacy path materializes one ExpandedRuleInfo for
     * every boolean context combination. A factorized rule can instead keep
     * these terms and evaluate the matching rate factor for the selected
     * mapping only.
     */
    struct EnergyPatternTerm {
        double energyValue;
        std::uint64_t conditionMask;
        int sourcePatternIndex = -1;
    };

    struct EnergyBindingContext {
        double baseEnergy;
        std::vector<ContextCondition> conditions;
        std::vector<EnergyPatternTerm> conditionalTerms;
        std::vector<int> basePatternIndices;
    };

    /*
     * EnergyFunction: holds all parsed energy patterns and parameters,
     * and implements the Sekar expansion algorithm.
     */
    class EnergyFunction {
    public:
        EnergyFunction(double phi, double RT);
        ~EnergyFunction();

        double getPhi() const { return phi; }
        double getRT()  const { return RT; }

        void addEnergyPattern(const EnergyPatternInfo &ep);
        void updateEnergiesFromSystem(const System *s);
        int  getNumPatterns() const { return (int)patterns.size(); }
        const EnergyPatternInfo& getPattern(int i) const { return patterns[i]; }

        /*
         * Transition-state (barrier) contributions, keyed by reaction center.
         * Set by the input adapters after barrier patterns are compiled. A
         * barrier adds to the activation energy of both directions, so it
         * changes kinetics without changing k_fwd/k_rev.
         */
        struct BarrierEntry {
            bng::compile::energy::ReactionCenterKey key;
            std::string label;
            double staticValue = 0.0;
            std::function<double(const std::map<std::string, double>&)> evaluator;
        };

        void setBarrierTable(bng::compile::energy::BarrierTable table) {
            barrierTable = std::move(table);
        }
        void setBarrierEntries(std::vector<BarrierEntry> entries) {
            barrierEntries = std::move(entries);
        }
        const bng::compile::energy::BarrierTable& getBarrierTable() const {
            return barrierTable;
        }
        bool hasBarriers() const { return !barrierTable.empty() || !barrierEntries.empty(); }

        /* Summed barrier for a binding or state-change reaction center, or 0
         * when no barrier pattern matches. */
        double barrierForBinding(
            const std::string &molType1, const std::string &bindSite1,
            const std::string &molType2, const std::string &bindSite2) const;
        double barrierForStateChange(
            const std::string &molType, const std::string &comp,
            const std::string &stateFrom, const std::string &stateTo) const;

        /*
         * Compile energy semantics into the backend-neutral local delta-G IR.
         * Unsupported topologies return MaterializedFallback; callers must
         * retain the existing Sekar expansion path in that case.
         */
        bng::compile::energy::EnergyDeltaPlan compileBindingDeltaPlan(
            const std::string &molType1, const std::string &bindSite1,
            const std::string &molType2, const std::string &bindSite2
        ) const;

        bng::compile::energy::EnergyDeltaPlan compileStateChangeDeltaPlan(
            const std::string &molType, const std::string &comp,
            const std::string &stateFrom, const std::string &stateTo
        ) const;

        /*
         * Build the compact context descriptor used by the incremental
         * binding path. A false return leaves the caller free to use the
         * materialized expansion for unsupported context topologies.
         */
        bool getBindingContext(
            const std::string &molType1, const std::string &bindSite1,
            const std::string &molType2, const std::string &bindSite2,
            EnergyBindingContext &context
        ) const;

        /*
         * Core expansion algorithm (Sekar §3.4).
         *
         * Given a binding energy rule:
         *   reactantMolTypes[0](bindSites[0]) + reactantMolTypes[1](bindSites[1])
         *     <-> reactantMolTypes[0](bindSites[0]!1).reactantMolTypes[1](bindSites[1]!1)
         *
         * Returns the set of expanded rules (forward + reverse) with
         * pre-computed Arrhenius rate constants.
         *
         * @param rxnName       Base name for the rule
         * @param Ea0           Activation energy parameter
         * @param molType1      Name of first reactant molecule type
         * @param bindSite1     Binding site on first reactant
         * @param molType2      Name of second reactant molecule type
         * @param bindSite2     Binding site on second reactant
         * @return              Vector of expanded rules
         */
        std::vector<ExpandedRuleInfo> expandBindingRule(
            const std::string &rxnName,
            double Ea0,
            double phi,
            const std::string &molType1, const std::string &bindSite1,
            const std::string &molType2, const std::string &bindSite2,
            double drivingWork = 0.0
        ) const;

        /*
         * Expansion for unimolecular state-change rules:
         *   molType(comp~stateFrom) <-> molType(comp~stateTo)
         */
        std::vector<ExpandedRuleInfo> expandStateChangeRule(
            const std::string &rxnName,
            double Ea0,
            double phi,
            const std::string &molType, const std::string &comp,
            const std::string &stateFrom, const std::string &stateTo,
            double drivingWork = 0.0, bool centerIsUnbound = false
        ) const;

        /*
         * Find energy patterns that overlap with a binding reaction center.
         * Returns indices into the patterns vector.
         */
        std::vector<int> findRelevantPatternsForBinding(
            const std::string &molType1, const std::string &bindSite1,
            const std::string &molType2, const std::string &bindSite2
        ) const;

    private:
        using BindingPatternKey =
            std::tuple<std::string, std::string, std::string, std::string>;
        using StatePatternKey = std::pair<std::string, std::string>;

        double phi;   // Default distribution parameter (typically 0.5)
        double RT;    // Gas constant × Temperature

        std::vector<EnergyPatternInfo> patterns;
        bng::compile::energy::BarrierTable barrierTable;
        std::vector<BarrierEntry> barrierEntries;
        std::map<BindingPatternKey, std::vector<int>> bindingPatternIndex;
        std::map<StatePatternKey, std::vector<int>> siteBondPatternIndex;
        std::map<StatePatternKey, std::vector<int>> statePatternIndex;

        /*
         * Find energy patterns that overlap with a state-change reaction center.
         */
        std::vector<int> findRelevantPatternsForStateChange(
            const std::string &molType, const std::string &comp
        ) const;

        /*
         * Extract context conditions from a set of relevant energy patterns.
         * These are the additional component states that need to be resolved
         * to determine which patterns contribute to ΔG.
         */
        std::vector<ContextCondition> extractContextConditions(
            const std::vector<int> &relevantPatternIndices,
            const std::string &molType1, const std::string &site1,
            const std::string &molType2, const std::string &site2
        ) const;

        /*
         * Compute the Arrhenius rate constant.
         *
         *   k_fwd = exp(-(Ea0 + B + phi       * (deltaG - W)) / RT)
         *   k_rev = exp(-(Ea0 + B + (phi - 1) * (deltaG - W)) / RT)
         *
         * B is the matched transition-state contribution and W the signed
         * reservoir work. Both directions take the FORWARD deltaG and the
         * FORWARD W; the direction enters only through phi vs (phi - 1).
         * B cancels in k_fwd/k_rev while W does not, which is exactly the
         * distinction between a catalyst and a driven reaction.
         *
         * With B = W = 0 these reduce to the original expressions, so every
         * existing eBNGL model keeps byte-identical rates.
         *
         * Canonical BNG3 adapters (AST/Compiled) always construct this object
         * with RT == 1: BNG2 builds exp(-(Ea0+phi*dG)) with no RT divisor,
         * so dividing again would double-scale. An explicit RT survives
         * only on the legacy XML path for backward compatibility.
         */
        double computeForwardRate(double Ea0, double deltaG, double ratePhi,
                                  double barrier = 0.0, double work = 0.0) const {
            return bng::compile::energy::drivenArrheniusRate(
                Ea0, barrier, deltaG, work, ratePhi, RT, true);
        }
        double computeReverseRate(double Ea0, double deltaG, double ratePhi,
                                  double barrier = 0.0, double work = 0.0) const {
            return bng::compile::energy::drivenArrheniusRate(
                Ea0, barrier, deltaG, work, ratePhi, RT, false);
        }
    };

} // namespace NFcore

#endif /* ENERGYPATTERN_HH_ */
