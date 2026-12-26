#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compile/CompiledModel.hpp"
#include "compile/CompiledRule.hpp"
#include "compile/LegacyAstLowering.hpp"
#include "engine/CompiledSpeciesIndex.hpp"

namespace bng::engine {

// Direct compiled execution plan for multi-molecule complex BioNetGen rules
// (state changes, intermolecular/intramolecular binding, unbinding, and
// combined bond+state transformations) operating on CompactSpecies without
// BNGcore UllmannSGIso or PatternGraph cloning on matching/editing.
class CompiledComplexRule {
public:
    struct PatSite {
        std::uint16_t compNameId = 0;
        std::uint16_t compSlot = 0;
        compile::StateConstraintKind stateKind = compile::StateConstraintKind::Any;
        std::int16_t exactStateId = -1;
        std::vector<std::int16_t> stateSet;
        std::uint16_t exactBondCount = 0;
        bool hasWildAny = false;    // !?
        bool hasWildBound = false;  // !+
        bool explicitUnbound = false;
        // Exact bonds from this site to (otherPatMol, otherPatSite)
        std::vector<std::pair<std::uint16_t, std::uint16_t>> exactPartners;
    };

    struct PatMol {
        std::uint16_t typeId = 0;
        std::int16_t compId = -1;
        bool requireAnyBond = false;
        bool allSitesFixedSlot = false;
        std::vector<PatSite> sites;
    };

    struct MatchStep {
        std::uint16_t pmIdx = 0;
        // If bondAnchorPrevPm >= 0, we can jump directly via the already-mapped
        // bond partner instead of scanning all molecules in the species!
        std::int16_t bondAnchorPrevPm = -1;
        std::uint16_t bondAnchorPrevPs = 0;
        std::uint16_t bondAnchorMyPs = 0;
    };

    struct CompiledPat {
        std::vector<PatMol> mols;
        std::int16_t outerCompId = -1;
        bool outerCompIsPrefix = false;
        std::uint64_t molTypeMask = 0;
        std::vector<std::pair<std::uint16_t, std::uint16_t>> minMolCounts;
        // Reaction-center sites in this pattern: (patMolIdx, patSiteIdx)
        std::vector<std::pair<std::uint16_t, std::uint16_t>> rxnCenterSites;
        // Molecule matching order with O(1) bond-chase hints
        std::vector<MatchStep> matchPlan;
        // Flat site offsets per pattern molecule for stack-allocated siteMap
        std::vector<std::uint16_t> patSiteOffsets;
        std::uint16_t totalPatSites = 0;
        // Required inverted-index feature IDs for O(log S) candidate selection.
        std::vector<std::uint32_t> requiredFeatures;
    };

    struct CompiledMutation {
        compile::MutationKind kind = compile::MutationKind::ChangeState;
        std::uint8_t srcPat = 0;
        std::uint16_t srcMol = 0;
        std::uint16_t srcSite = 0;
        std::uint8_t dstPat = 0;
        std::uint16_t dstMol = 0;
        std::uint16_t dstSite = 0;
        std::int16_t newStateId = -1;
    };

    static constexpr std::size_t kInlineMax = 8;

    struct Embedding {
        std::size_t speciesIdx = 0;
        std::uint8_t nRc = 0;
        std::uint8_t nMols = 0;
        std::uint32_t localRateId = 0;  // 0 = no local rate suffix
        std::array<std::uint16_t, kInlineMax> rcSitesInline{};
        std::array<std::uint16_t, kInlineMax> targetMolsInline{};
        std::vector<std::uint16_t> rcSitesOverflow;
        std::vector<std::uint16_t> targetMolsOverflow;
        std::size_t multiplicity = 1;
        double matchOnceWeight = 1.0;

        std::uint16_t rcSite(std::size_t i) const noexcept {
            return i < kInlineMax ? rcSitesInline[i] : rcSitesOverflow[i - kInlineMax];
        }
        std::uint16_t targetMol(std::size_t i) const noexcept {
            return i < kInlineMax ? targetMolsInline[i] : targetMolsOverflow[i - kInlineMax];
        }
        bool rcEquals(const std::uint16_t* key, std::size_t len) const noexcept {
            if (nRc != len) return false;
            const std::size_t inLen = std::min(len, kInlineMax);
            for (std::size_t i = 0; i < inLen; ++i) {
                if (rcSitesInline[i] != key[i]) return false;
            }
            for (std::size_t i = kInlineMax; i < len; ++i) {
                if (rcSitesOverflow[i - kInlineMax] != key[i]) return false;
            }
            return true;
        }
    };

    struct FilterCheck {
        bool include = false;
        bool products = false;
        std::size_t patternIndex = 0;
        std::vector<CompiledPat> patterns;
    };

    struct FastAnchorTerm {
        bool valid = false;
        std::uint16_t mol0TypeId = 0;
        std::int16_t mol0CompId = -1;
        std::uint16_t mol1TypeId = 0;
        std::int16_t mol1CompId = -1;
        std::uint16_t bond0CompNameId = 0;
        std::int16_t bond0ExactState = -1;  // -2 = Any, >=0 = exact stateId
        std::uint16_t bond1CompNameId = 0;
        std::int16_t bond1ExactState = -1;  // -2 = Any, >=0 = exact stateId
        struct ExtraSite {
            std::uint16_t compNameId = 0;
            std::int16_t exactState = -2;   // -2 = Any, >=0 = exact stateId
            std::uint16_t exactBondCount = 0;
        };
        std::vector<ExtraSite> extraSites0;
        std::vector<ExtraSite> extraSites1;
    };

    struct LocalObsSpec {
        std::string name;
        std::string localScopeName;
        std::size_t patternIndex = 0;
        compile::LocalScopeKind scopeKind = compile::LocalScopeKind::Molecule;
        std::optional<std::size_t> moleculeOccurrence;
        bool isSpeciesObservable = false;
        bool speciesCountUnique = false;
        std::vector<CompiledPat> terms;
        std::vector<FastAnchorTerm> fastTerms;
    };

    struct UnusedScopeSpec {
        std::string name;
        std::size_t patternIndex = 0;
        compile::LocalScopeKind kind = compile::LocalScopeKind::Molecule;
        std::optional<std::size_t> moleculeOccurrence;
    };

    // Compile a rule direction if supported by the compiled complex engine.
    // allowBimolecular controls whether 2-reactant binding rules are admitted.
    // allowDuplicateSites controls whether molecules with duplicate component names
    // (when all duplicate sites are present or matched properly) are admitted.
    static std::optional<CompiledComplexRule> tryCompile(
        const compile::CompiledRule& rule,
        const compile::CompiledRuleDirection& direction,
        const compile::CompiledModel& model,
        const CompiledModelSchema& schema,
        std::string ruleName,
        bool reverseDirection,
        bool pruneZeroRates,
        bool allowBimolecular = true,
        bool allowDuplicateSites = false) {
        if (!schema.valid) return std::nullopt;
        if (rule.delayExpression().has_value() ||
            rule.resolvedDelayExpression().has_value() ||
            rule.hasDrivingWork() ||
            rule.isAbsoluteFlux() ||
            !direction.transformationsComplete ||
            direction.mutations.empty() ||
            !direction.wholeSpeciesDeletions.empty() ||
            !model.populationMaps().empty() ||
            !model.populationTypes().empty()) {
            return std::nullopt;
        }

        // Only support reactant-side local scopes here; product-side scopes or
        // vanishing rate structural pruning with local scopes stay on legacy.
        if (!direction.localScopes.empty()) {
            if (pruneZeroRates) return std::nullopt;
            for (const auto& sc : direction.localScopes) {
                if (sc.side != compile::PatternSide::Reactant) return std::nullopt;
            }
        }

        const std::size_t nR = direction.reactantPatterns.size();
        const std::size_t nP = direction.productPatterns.size();
        if (nR == 0 || nR > 2 || nP == 0 || nP > 2) return std::nullopt;
        if (nR == 2 && !allowBimolecular) return std::nullopt;

        // Check modifiers: allow filters, MatchOnce, TotalRate; reject DeleteMolecules/MoveConnected/Unknown.
        bool hasTotalRate = false;
        bool ruleWideMatchOnce = false;
        for (const auto& mod : rule.modifiers()) {
            switch (mod.kind) {
            case compile::ModifierKind::IncludeReactants:
            case compile::ModifierKind::ExcludeReactants:
            case compile::ModifierKind::IncludeProducts:
            case compile::ModifierKind::ExcludeProducts:
                break;
            case compile::ModifierKind::TotalRate:
                hasTotalRate = true;
                break;
            case compile::ModifierKind::MatchOnce:
                ruleWideMatchOnce = true;
                break;
            default:
                return std::nullopt;
            }
        }

        // Check rate law: support Expression, ArrheniusEnergy, Saturation, MM, Hill
        // (reject FunctionProduct and Hybrid).
        if (!direction.rateLaw.has_value() || !direction.rateLaw->fullyResolved()) {
            return std::nullopt;
        }
        const auto rk = direction.rateLaw->kind;
        if (rk != compile::RateLawKind::Expression &&
            rk != compile::RateLawKind::ArrheniusEnergy &&
            rk != compile::RateLawKind::Saturation &&
            rk != compile::RateLawKind::MichaelisMenten &&
            rk != compile::RateLawKind::Hill) {
            return std::nullopt;
        }
        auto expandedRate = model.expandFunctions(direction.rateLaw->resolvedExpression());
        auto astRate = compile::lowerResolvedExpressionToAst(expandedRate, model);
        if (astRate.kind() == ast::ExpressionKind::Function) {
            std::string lowerFn = astRate.name();
            std::transform(lowerFn.begin(), lowerFn.end(), lowerFn.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lowerFn == "functionproduct") {
                return std::nullopt;
            }
        }
        // Also reject FunctionProduct nested inside rate expression.
        {
            std::set<std::size_t> activeFns;
            if (exprUsesFunctionProduct(direction.rateLaw->resolvedExpression(), model, activeFns)) {
                return std::nullopt;
            }
        }

        // Check mutations: only ChangeState, AddBond, DeleteBond.
        std::size_t deleteBondCount = 0;
        std::size_t addBondCount = 0;
        std::size_t singleDeleteBondIdx = 0;
        bool allChangeState = !direction.mutations.empty();
        for (std::size_t mi = 0; mi < direction.mutations.size(); ++mi) {
            const auto& mut = direction.mutations[mi];
            if (mut.kind == compile::MutationKind::DeleteBond) {
                ++deleteBondCount;
                singleDeleteBondIdx = mi;
                allChangeState = false;
            } else if (mut.kind == compile::MutationKind::AddBond) {
                ++addBondCount;
                allChangeState = false;
            } else if (mut.kind != compile::MutationKind::ChangeState) {
                return std::nullopt;
            }
        }

        CompiledComplexRule plan;
        plan.hasDeleteBondMutation_ = (deleteBondCount > 0);
        plan.singleDeleteBond_ = (deleteBondCount == 1);
        plan.hasAddBondMutation_ = (addBondCount > 0);
        plan.singleDeleteBondIdx_ = singleDeleteBondIdx;
        plan.isPureStateChange_ = (nR == 1 && nP == 1 && allChangeState && schema.compDims.empty());
        plan.ruleName_ = std::move(ruleName);
        plan.ruleLabel_ = reverseDirection
            ? (rule.label().empty() ? std::string("_reverse")
                                    : std::string("_reverse__") + rule.label())
            : rule.label();
        plan.pruneZeroRates_ = pruneZeroRates;
        plan.hasTotalRate_ = hasTotalRate;
        plan.rateExpression_ = astRate;
        plan.sharedRateExpression_ =
            std::make_shared<const std::optional<ast::Expression>>(plan.rateExpression_);
        plan.rateLawStr_ = astRate.toString();
        plan.ratePreservesOriginRule_ =
            (rk == compile::RateLawKind::ArrheniusEnergy) ||
            (plan.rateLawStr_.find("|local:") != std::string::npos);
        if (!plan.ratePreservesOriginRule_ &&
            plan.rateExpression_.kind() == ast::ExpressionKind::Function) {
            std::string fn = plan.rateExpression_.name();
            std::transform(fn.begin(), fn.end(), fn.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (fn == "arrhenius" || fn == "functionproduct") {
                plan.ratePreservesOriginRule_ = true;
            }
        }
        plan.nProductPatterns_ = nP;
        plan.numMolTypes_ = schema.molTypes.size();

        // Check if static zero rate when pruneZeroRates is active.
        if (pruneZeroRates) {
            const auto& expr = direction.rateLaw->resolvedExpression();
            if (expr.kind == compile::ResolvedExpressionKind::Number) {
                plan.staticRate_ = expr.numberValue;
            } else if (expr.kind == compile::ResolvedExpressionKind::ParameterRef &&
                       expr.symbol.has_value() &&
                       expr.symbol->kind == compile::SymbolKind::Parameter) {
                const auto* param = model.parameter(
                    compile::ParameterId::fromDenseIndex(expr.symbol->index));
                if (param != nullptr && !param->timeDependent) {
                    plan.staticRate_ = param->constantValue;
                }
            }
        }

        // Reject compartment transport rules (any pattern or molecule changing compartment).
        if (!schema.compDims.empty()) {
            for (const auto& [prodRef, reactRef] : direction.moleculeMappings) {
                if (prodRef.side != compile::PatternSide::Product ||
                    reactRef.side != compile::PatternSide::Reactant ||
                    prodRef.patternIndex >= nP || reactRef.patternIndex >= nR) {
                    continue;
                }
                const auto& rPat = direction.reactantPatterns[reactRef.patternIndex];
                const auto& pPat = direction.productPatterns[prodRef.patternIndex];
                if (reactRef.moleculeIndex >= rPat.molecules().size() ||
                    prodRef.moleculeIndex >= pPat.molecules().size()) {
                    return std::nullopt;
                }
                const auto& rMol = rPat.molecules()[reactRef.moleculeIndex];
                const auto& pMol = pPat.molecules()[prodRef.moleculeIndex];
                const std::string rEffComp = !rMol.compartment.empty()
                    ? rMol.compartment
                    : (!rPat.compartmentIsPrefix() ? rPat.compartment() : std::string{});
                const std::string pEffComp = !pMol.compartment.empty()
                    ? pMol.compartment
                    : (!pPat.compartmentIsPrefix() ? pPat.compartment() : std::string{});
                if (rEffComp != pEffComp) return std::nullopt;
                if (rPat.compartmentIsPrefix() != pPat.compartmentIsPrefix() ||
                    (rPat.compartmentIsPrefix() && rPat.compartment() != pPat.compartment())) {
                    return std::nullopt;
                }
            }
        }

        // Compile reactant patterns.
        const bool isBinaryBind =
            nR == 2 && nP == 1 &&
            std::any_of(direction.mutations.begin(), direction.mutations.end(),
                        [](const auto& m) { return m.kind == compile::MutationKind::AddBond; });
        plan.reactants_.resize(nR);
        plan.reactantMatchOnce_.resize(nR, false);
        for (std::size_t p = 0; p < nR; ++p) {
            plan.reactantMatchOnce_[p] = direction.isReactantMatchOnce(p, ruleWideMatchOnce);
            if (!compilePattern(direction.reactantPatterns[p], model, schema,
                                allowDuplicateSites, /*rejectOmittedDupSites=*/isBinaryBind,
                                plan.reactants_[p])) {
                return std::nullopt;
            }
            // Components carrying multiple simultaneous bond constraints (e.g.
            // !1!2 or !1!+ / !1!?) require bond-node-level multiplicity enumeration;
            // keep those polyvalent single-site rules on the legacy kernel.
            for (const auto& pm : plan.reactants_[p].mols) {
                for (const auto& ps : pm.sites) {
                    if (ps.exactBondCount > 1 ||
                        (ps.exactBondCount >= 1 && (ps.hasWildBound || ps.hasWildAny))) {
                        return std::nullopt;
                    }
                }
            }
        }

        // Compile filters (reactant & product filters).
        for (const auto& f : direction.filters) {
            FilterCheck fc;
            fc.include = f.include;
            fc.products = f.products;
            fc.patternIndex = f.patternIndex;
            fc.patterns.reserve(f.patterns.size());
            for (const auto& pat : f.patterns) {
                CompiledPat cpat;
                if (!compilePattern(pat, model, schema, /*allowDup=*/true,
                                    /*rejectOmittedDupSites=*/false, cpat)) {
                    return std::nullopt;
                }
                fc.patterns.push_back(std::move(cpat));
            }
            if (fc.include) {
                auto existing = std::find_if(
                    plan.filters_.begin(), plan.filters_.end(),
                    [&](const FilterCheck& e) {
                        return e.include && e.products == fc.products &&
                               e.patternIndex == fc.patternIndex;
                    });
                if (existing != plan.filters_.end()) {
                    for (auto& cp : fc.patterns) existing->patterns.push_back(std::move(cp));
                    continue;
                }
            }
            if (fc.products) plan.hasProductFilters_ = true;
            plan.filters_.push_back(std::move(fc));
        }

        // Compile mutations and build reaction-center site lists per reactant pattern.
        std::vector<std::vector<std::pair<std::uint16_t, std::uint16_t>>> rcPerPat(nR);
        const auto addRcSite = [&](std::uint8_t pat, std::uint16_t mol, std::uint16_t site) {
            auto& vec = rcPerPat[pat];
            const std::pair<std::uint16_t, std::uint16_t> key{mol, site};
            if (std::find(vec.begin(), vec.end(), key) == vec.end()) {
                vec.push_back(key);
            }
        };

        plan.mutations_.reserve(direction.mutations.size());
        for (const auto& mut : direction.mutations) {
            CompiledMutation cm;
            cm.kind = mut.kind;
            if (mut.source.side != compile::PatternSide::Reactant ||
                mut.source.patternIndex >= nR) {
                return std::nullopt;
            }
            cm.srcPat = static_cast<std::uint8_t>(mut.source.patternIndex);
            cm.srcMol = static_cast<std::uint16_t>(mut.source.moleculeIndex);
            cm.srcSite = static_cast<std::uint16_t>(mut.source.siteIndex);
            if (cm.srcMol >= plan.reactants_[cm.srcPat].mols.size() ||
                cm.srcSite >= plan.reactants_[cm.srcPat].mols[cm.srcMol].sites.size()) {
                return std::nullopt;
            }
            addRcSite(cm.srcPat, cm.srcMol, cm.srcSite);

            if (mut.kind == compile::MutationKind::ChangeState) {
                if (!mut.newStateId.has_value()) return std::nullopt;
                const auto* stName = model.stateName(*mut.newStateId);
                if (stName == nullptr) return std::nullopt;
                const auto& pm = plan.reactants_[cm.srcPat].mols[cm.srcMol];
                const auto& ps = pm.sites[cm.srcSite];
                const auto& cMeta = schema.molTypes[pm.typeId].comps[ps.compSlot];
                const auto it = cMeta.stateNameToId.find(*stName);
                if (it == cMeta.stateNameToId.end()) return std::nullopt;
                cm.newStateId = it->second;
            } else {
                if (mut.partner.side != compile::PatternSide::Reactant ||
                    mut.partner.patternIndex >= nR) {
                    return std::nullopt;
                }
                cm.dstPat = static_cast<std::uint8_t>(mut.partner.patternIndex);
                cm.dstMol = static_cast<std::uint16_t>(mut.partner.moleculeIndex);
                cm.dstSite = static_cast<std::uint16_t>(mut.partner.siteIndex);
                if (cm.dstMol >= plan.reactants_[cm.dstPat].mols.size() ||
                    cm.dstSite >= plan.reactants_[cm.dstPat].mols[cm.dstMol].sites.size()) {
                    return std::nullopt;
                }
                // Wildcard bond breaking (e.g., A(b!+) + B(a) -> A(b!1).B(a!1)) must
                // preserve legacy runtime diagnostics rather than adding a polyvalent bond.
                if (mut.kind == compile::MutationKind::AddBond) {
                    const auto& sSite = plan.reactants_[cm.srcPat].mols[cm.srcMol].sites[cm.srcSite];
                    const auto& dSite = plan.reactants_[cm.dstPat].mols[cm.dstMol].sites[cm.dstSite];
                    if (sSite.hasWildBound || sSite.hasWildAny ||
                        dSite.hasWildBound || dSite.hasWildAny) {
                        return std::nullopt;
                    }
                }
                addRcSite(cm.dstPat, cm.dstMol, cm.dstSite);
            }
            plan.mutations_.push_back(cm);
        }

        // Require every reactant pattern to have a non-empty reaction center (avoids
        // pure-context CRG edge cases; those fall back cleanly to legacy).
        for (std::size_t p = 0; p < nR; ++p) {
            if (rcPerPat[p].empty()) return std::nullopt;
            std::sort(rcPerPat[p].begin(), rcPerPat[p].end());
            plan.reactants_[p].rxnCenterSites = std::move(rcPerPat[p]);
        }

        // Precompute mutation indices into each reactant pattern's rxnCenterSites.
        plan.mutRcIndices_.reserve(plan.mutations_.size());
        for (const auto& cm : plan.mutations_) {
            MutRcIdx idx;
            const auto& srcRc = plan.reactants_[cm.srcPat].rxnCenterSites;
            idx.srcRcIdx = static_cast<std::uint16_t>(
                std::find(srcRc.begin(), srcRc.end(),
                          std::pair<std::uint16_t, std::uint16_t>{cm.srcMol, cm.srcSite}) -
                srcRc.begin());
            if (cm.kind != compile::MutationKind::ChangeState) {
                const auto& dstRc = plan.reactants_[cm.dstPat].rxnCenterSites;
                idx.dstRcIdx = static_cast<std::uint16_t>(
                    std::find(dstRc.begin(), dstRc.end(),
                              std::pair<std::uint16_t, std::uint16_t>{cm.dstMol, cm.dstSite}) -
                    dstRc.begin());
            }
            plan.mutRcIndices_.push_back(idx);
        }

        // Map each product pattern (0..nP-1) to an anchor reactant (pat, mol) via
        // direction.moleculeMappings so split product components are placed in exact
        // BNGL product pattern order (and verified to lie in distinct components).
        plan.productAnchors_.assign(nP, {0, 0, false});
        for (const auto& [prodRef, reactRef] : direction.moleculeMappings) {
            if (prodRef.side == compile::PatternSide::Product &&
                reactRef.side == compile::PatternSide::Reactant &&
                prodRef.patternIndex < nP && reactRef.patternIndex < nR) {
                auto& anchor = plan.productAnchors_[prodRef.patternIndex];
                if (!anchor.valid) {
                    anchor.reactPat = static_cast<std::uint8_t>(reactRef.patternIndex);
                    anchor.reactMol = static_cast<std::uint16_t>(reactRef.moleculeIndex);
                    anchor.valid = true;
                }
            }
        }
        // Verify product molecule counts match reactant molecule counts (no Add/DeleteMolecule).
        std::size_t totalReactMols = 0;
        for (const auto& rp : direction.reactantPatterns) totalReactMols += rp.molecules().size();
        std::size_t totalProdMols = 0;
        for (const auto& pp : direction.productPatterns) totalProdMols += pp.molecules().size();
        if (totalReactMols != totalProdMols) return std::nullopt;
        for (std::size_t p = 0; p < nP; ++p) {
            if (!plan.productAnchors_[p].valid) return std::nullopt;
        }

        // Compile reactant-side local observable dependencies if localScopes is non-empty.
        plan.localRateTable_.push_back(std::string{});  // ID 0 = empty suffix
        if (!direction.localScopes.empty()) {
            if (!plan.compileLocalScopes(direction, model, schema)) {
                return std::nullopt;
            }
            if (!plan.localObsSpecs_.empty() || !plan.unusedScopes_.empty()) {
                plan.hasLocalRates_ = true;
            }
        }

        // Compute exact BNG2 rule symmetry factor 1 / (|Aut(rule)| / |Stab(rxnCenter)|).
        const auto symOpt = plan.computeExactRuleSymmetryFactor(plan.reactantsSymmetric_);
        if (!symOpt.has_value()) return std::nullopt;
        plan.ruleSymmetryFactor_ = *symOpt;
        if (plan.reactantsSymmetric_) {
            if (plan.hasLocalRates_ || plan.reactantMatchOnce_[0] || plan.reactantMatchOnce_[1]) {
                plan.reactantsSymmetric_ = false;
            }
            for (const auto& f : plan.filters_) {
                if (!f.products) {
                    plan.reactantsSymmetric_ = false;
                    break;
                }
            }
        }

        plan.cachedMatches_.resize(nR);
        return plan;
    }

    void clearCache() {
        for (auto& m : cachedMatches_) m.clear();
        processedUpTo_ = 0;
    }

    template <typename SpeciesListT, typename RxnListT, typename ProductFilterT>
    std::size_t expand(
        SpeciesListT& speciesList,
        RxnListT& reactions,
        const ProductFilterT& productFilter,
        std::size_t speciesLimit,
        CompiledSpeciesIndex& speciesIndex) {
        const std::size_t limit = std::min(speciesLimit, speciesList.size());
        if (limit <= processedUpTo_) return 0;

        speciesIndex.sync(speciesList, limit);

        const std::size_t nR = reactants_.size();
        const std::size_t nMatchPats = (nR == 2 && reactantsSymmetric_) ? 1 : nR;
        std::array<std::size_t, 2> firstNew{0, 0};
        bool anyNew = false;

        for (std::size_t p = 0; p < nMatchPats; ++p) {
            firstNew[p] = cachedMatches_[p].size();
            const auto& pat = reactants_[p];

            // Pick the smallest inverted-index posting slice in [processedUpTo_, limit).
            const std::vector<std::size_t>* bestPosting = nullptr;
            std::vector<std::size_t>::const_iterator bestLo, bestHi;
            std::size_t bestCount = limit - processedUpTo_;

            const auto considerPosting = [&](const std::vector<std::size_t>& posting) {
                const auto lo = std::lower_bound(posting.begin(), posting.end(), processedUpTo_);
                const auto hi = std::lower_bound(lo, posting.end(), limit);
                const std::size_t cnt = static_cast<std::size_t>(hi - lo);
                if (cnt < bestCount) {
                    bestCount = cnt;
                    bestPosting = &posting;
                    bestLo = lo;
                    bestHi = hi;
                }
            };

            for (const auto& [mt, cnt] : pat.minMolCounts) {
                (void)cnt;
                considerPosting(speciesIndex.postingByMolType(mt));
                if (bestCount == 0) break;
            }
            if (bestCount > 0) {
                for (std::uint32_t fid : pat.requiredFeatures) {
                    considerPosting(speciesIndex.postingByFeature(fid));
                    if (bestCount == 0) break;
                }
            }

            if (bestPosting != nullptr) {
                for (auto it = bestLo; it != bestHi; ++it) {
                    const std::size_t spIdx = *it;
                    if (speciesList.get(spIdx).rulesApplied()) continue;
                    const auto& cs = speciesIndex.get(spIdx);
                    if (!cs.valid) continue;
                    if (!passesReactantFilters(p, cs)) continue;
                    findPatternEmbeddings(p, spIdx, cs, cachedMatches_[p]);
                }
            } else {
                for (std::size_t spIdx = processedUpTo_; spIdx < limit; ++spIdx) {
                    if (speciesList.get(spIdx).rulesApplied()) continue;
                    const auto& cs = speciesIndex.get(spIdx);
                    if (!cs.valid) continue;
                    if (!passesReactantFilters(p, cs)) continue;
                    findPatternEmbeddings(p, spIdx, cs, cachedMatches_[p]);
                }
            }
            if (cachedMatches_[p].size() > firstNew[p]) anyNew = true;
        }

        processedUpTo_ = limit;
        if (!anyNew) return 0;
        for (std::size_t p = 0; p < nMatchPats; ++p) {
            if (cachedMatches_[p].empty()) return 0;
        }

        if (pruneZeroRates_ && staticRate_.has_value() && *staticRate_ == 0.0) {
            return 0;
        }

        pendingRxns_.clear();
        pendingRxnMap_.clear();
        if (nR == 1) {
            for (std::size_t i = firstNew[0]; i < cachedMatches_[0].size(); ++i) {
                applyUnary(cachedMatches_[0][i], speciesList, productFilter, speciesIndex);
            }
        } else if (reactantsSymmetric_) {
            // Homodimer half-loop: iterate only unordered embedding pairs (i0 <= i1)
            // with at least one new embedding (i1 >= firstNew[0]).
            const auto& matches = cachedMatches_[0];
            for (std::size_t i1 = firstNew[0]; i1 < matches.size(); ++i1) {
                for (std::size_t i0 = 0; i0 <= i1; ++i0) {
                    const double pairScale = (i0 == i1) ? 1.0 : 2.0;
                    applyBinary(matches[i0], matches[i1], pairScale,
                                speciesList, productFilter, speciesIndex);
                }
            }
        } else {
            // Bimolecular trigger enumeration (exact non-overlapping partition):
            for (std::size_t i1 = firstNew[1]; i1 < cachedMatches_[1].size(); ++i1) {
                for (std::size_t i0 = 0; i0 < cachedMatches_[0].size(); ++i0) {
                    applyBinary(cachedMatches_[0][i0], cachedMatches_[1][i1], 1.0,
                                speciesList, productFilter, speciesIndex);
                }
            }
            for (std::size_t i0 = firstNew[0]; i0 < cachedMatches_[0].size(); ++i0) {
                for (std::size_t i1 = 0; i1 < firstNew[1]; ++i1) {
                    applyBinary(cachedMatches_[0][i0], cachedMatches_[1][i1], 1.0,
                                speciesList, productFilter, speciesIndex);
                }
            }
        }

        if (!pendingRxns_.empty()) {
            reactions.reserve(reactions.size() + pendingRxns_.size());
        }
        std::size_t created = 0;
        if (!hasLocalRates_) {
            if (!rateLawHashReady_) {
                rateLawHash_ = RxnListT::hashRateLaw(rateLawStr_);
                rateLawHashReady_ = true;
            }
            constexpr std::size_t kChunkSize = 64;
            std::array<typename RxnListT::CompiledRxnSpec, kChunkSize> chunk;
            const std::size_t total = pendingRxns_.size();
            for (std::size_t base = 0; base < total; base += kChunkSize) {
                const std::size_t n = std::min(kChunkSize, total - base);
                for (std::size_t i = 0; i < n; ++i) {
                    const auto& pr = pendingRxns_[base + i];
                    chunk[i].r = pr.r;
                    chunk[i].p = pr.p;
                    chunk[i].factor = pr.factor;
                    chunk[i].nR = pr.nR;
                    chunk[i].nP = pr.nP;
                }
                created += reactions.addCompiledBatch(
                    chunk.data(), n, ruleLabel_, rateLawStr_, rateLawHash_,
                    ruleName_, sharedRateExpression_, hasTotalRate_,
                    ratePreservesOriginRule_);
            }
            return created;
        }
        if (!rateLawHashReady_) {
            rateLawHash_ = RxnListT::hashRateLaw(rateLawStr_);
            rateLawHashReady_ = true;
        }
        if (localFullRateHashTable_.size() < localFullRateTable_.size()) {
            const std::size_t oldSz = localFullRateHashTable_.size();
            localFullRateHashTable_.resize(localFullRateTable_.size(), 0);
            for (std::size_t id = oldSz; id < localFullRateTable_.size(); ++id) {
                localFullRateHashTable_[id] =
                    (id == 0) ? rateLawHash_ : RxnListT::hashRateLaw(localFullRateTable_[id]);
            }
        }
        for (const auto& pr : pendingRxns_) {
            const std::string& rateStr =
                (pr.localRateId == 0) ? rateLawStr_ : localFullRateTable_[pr.localRateId];
            const std::uint64_t rHash =
                (pr.localRateId == 0) ? rateLawHash_ : localFullRateHashTable_[pr.localRateId];
            const bool keepOrigin = (pr.localRateId != 0) || ratePreservesOriginRule_;
            if (reactions.addCompiled(
                    pr.r, pr.nR, pr.p, pr.nP,
                    ruleLabel_, rateStr, rHash,
                    pr.factor, ruleName_, sharedRateExpression_, hasTotalRate_,
                    keepOrigin)) {
                ++created;
            }
        }
        return created;
    }

    void setPreCheckPureBinaryMerge(std::function<bool(std::size_t, std::size_t)> fn) {
        preCheckPureBinaryMerge_ = std::move(fn);
    }

    static bool compilePatternPublic(const compile::Pattern& src,
                                     const compile::CompiledModel& model,
                                     const CompiledModelSchema& schema,
                                     CompiledPat& out) {
        return compilePattern(src, model, schema, /*allowDuplicateSites=*/true,
                              /*rejectOmittedDupSites=*/false, out);
    }

    static std::size_t countPatternMatchesPublic(const CompiledPat& pat,
                                                 const CompactSpecies& sp) {
        return countPatternMatchesCompact(pat, sp, /*anchoredMol0=*/-1);
    }

private:
    struct MutRcIdx {
        std::uint16_t srcRcIdx = 0;
        std::uint16_t dstRcIdx = 0;
    };

    struct ProductAnchor {
        std::uint8_t reactPat = 0;
        std::uint16_t reactMol = 0;
        bool valid = false;
    };

    struct PendingRxnKey {
        std::uint32_t r0 = 0;
        std::uint32_t r1 = 0;
        std::uint32_t p0 = 0;
        std::uint32_t p1 = 0;
        std::uint32_t localRateId = 0;
        std::uint8_t nR = 0;
        std::uint8_t nP = 0;
        bool operator==(const PendingRxnKey& o) const noexcept {
            return r0 == o.r0 && r1 == o.r1 && p0 == o.p0 && p1 == o.p1 &&
                   localRateId == o.localRateId && nR == o.nR && nP == o.nP;
        }
    };

    struct PendingRxnKeyHash {
        std::size_t operator()(const PendingRxnKey& k) const noexcept {
            std::uint64_t h = (static_cast<std::uint64_t>(k.r0) << 32) ^ k.p0;
            h ^= (static_cast<std::uint64_t>(k.r1) << 32) ^ k.p1;
            h ^= static_cast<std::uint64_t>(k.localRateId) * 0x9e3779b97f4a7c15ULL;
            h ^= (static_cast<std::uint64_t>(k.nR) << 4) | k.nP;
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            return static_cast<std::size_t>(h);
        }
    };

    struct PendingRxn {
        std::array<std::size_t, 2> r{0, 0};
        std::array<std::size_t, 2> p{0, 0};
        std::uint32_t localRateId = 0;
        std::uint8_t nR = 0;
        std::uint8_t nP = 0;
        double factor = 0.0;
    };

    struct FlatPendingRxnMap {
        struct Slot {
            PendingRxnKey key;
            std::uint32_t value = 0;
            std::uint32_t epoch = 0;
        };

        void clear() noexcept {
            count_ = 0;
            ++epoch_;
            if (epoch_ == 0) {
                for (auto& s : slots_) s.epoch = 0;
                epoch_ = 1;
            }
        }

        // Returns {index, inserted}.
        std::pair<std::size_t, bool> emplace(const PendingRxnKey& key, std::size_t newVal) {
            if (slots_.empty() || (count_ + 1) * 10 >= slots_.size() * 7) {
                grow();
            }
            const std::size_t mask = slots_.size() - 1;
            std::size_t pos = PendingRxnKeyHash{}(key) & mask;
            while (slots_[pos].epoch == epoch_) {
                if (slots_[pos].key == key) {
                    return {static_cast<std::size_t>(slots_[pos].value), false};
                }
                pos = (pos + 1) & mask;
            }
            slots_[pos].key = key;
            slots_[pos].value = static_cast<std::uint32_t>(newVal);
            slots_[pos].epoch = epoch_;
            ++count_;
            return {newVal, true};
        }

    private:
        void grow() {
            const std::size_t newCap = slots_.empty() ? 64 : slots_.size() * 2;
            std::vector<Slot> next(newCap);
            const std::size_t mask = newCap - 1;
            const std::uint32_t ep = epoch_;
            for (const auto& s : slots_) {
                if (s.epoch != ep) continue;
                std::size_t pos = PendingRxnKeyHash{}(s.key) & mask;
                while (next[pos].epoch == ep) pos = (pos + 1) & mask;
                next[pos] = s;
            }
            slots_.swap(next);
        }

        std::vector<Slot> slots_;
        std::size_t count_ = 0;
        std::uint32_t epoch_ = 1;
    };

    std::string ruleName_;
    std::string ruleLabel_;
    std::string rateLawStr_;
    std::uint64_t rateLawHash_ = 0;
    bool rateLawHashReady_ = false;
    bool ratePreservesOriginRule_ = false;
    ast::Expression rateExpression_;
    std::shared_ptr<const std::optional<ast::Expression>> sharedRateExpression_;
    bool pruneZeroRates_ = false;
    bool hasTotalRate_ = false;
    bool reactantsSymmetric_ = false;
    bool hasLocalRates_ = false;
    bool qualifyLocalScope_ = false;
    bool hasDeleteBondMutation_ = false;
    bool singleDeleteBond_ = false;
    bool hasAddBondMutation_ = false;
    std::size_t singleDeleteBondIdx_ = 0;
    bool isPureStateChange_ = false;
    bool hasProductFilters_ = false;
    std::optional<double> staticRate_;
    std::size_t nProductPatterns_ = 0;
    std::size_t numMolTypes_ = 0;
    double ruleSymmetryFactor_ = 1.0;

    std::vector<CompiledPat> reactants_;
    std::vector<bool> reactantMatchOnce_;
    std::vector<CompiledMutation> mutations_;
    std::vector<MutRcIdx> mutRcIndices_;
    std::vector<ProductAnchor> productAnchors_;
    std::vector<FilterCheck> filters_;
    std::vector<LocalObsSpec> localObsSpecs_;
    std::vector<UnusedScopeSpec> unusedScopes_;
    mutable std::vector<std::string> localRateTable_;
    mutable std::vector<std::string> localFullRateTable_{std::string{}};
    mutable std::vector<std::uint64_t> localFullRateHashTable_{0ULL};
    mutable std::unordered_map<std::string, std::uint32_t> localRateToId_;
    // Compact cache mapping packed (patIdx + up to 7 one-byte obs counts) -> localRateId
    // to eliminate per-embedding std::string formatting and hashing on scoped local rate rules.
    mutable std::vector<std::pair<std::uint64_t, std::uint32_t>> localCountsCache_;
    bool canUseLocalCountsCache_ = false;

    std::vector<std::vector<Embedding>> cachedMatches_;
    std::size_t processedUpTo_ = 0;

    // Reusable scratch buffers to avoid per-reaction heap churn.
    CompactSpecies scratchAgg_;
    std::vector<CompactSpecies> scratchComps_;
    std::array<CanonKey, 2> scratchCanonKeys_;
    std::vector<PendingRxn> pendingRxns_;
    FlatPendingRxnMap pendingRxnMap_;
    std::function<bool(std::size_t, std::size_t)> preCheckPureBinaryMerge_;

    static bool exprUsesFunctionProduct(const compile::ResolvedExpression& expression,
                                        const compile::CompiledModel& model,
                                        std::set<std::size_t>& activeFns) {
        using Kind = compile::ResolvedExpressionKind;
        if (expression.kind == Kind::BuiltinCall &&
            expression.builtin == compile::BuiltinFunction::FunctionProduct) {
            return true;
        }
        if (expression.kind == Kind::FunctionRef && expression.symbol.has_value()) {
            const auto idx = expression.symbol->index;
            if (activeFns.insert(idx).second) {
                if (const auto* fn = model.function(compile::FunctionId::fromDenseIndex(idx))) {
                    const bool found = exprUsesFunctionProduct(fn->expression, model, activeFns);
                    activeFns.erase(idx);
                    if (found) return true;
                } else {
                    activeFns.erase(idx);
                }
            }
        }
        for (const auto& arg : expression.arguments) {
            if (exprUsesFunctionProduct(arg, model, activeFns)) return true;
        }
        return false;
    }

    struct ScopeBindingLocal {
        std::string localName;
        compile::PatternSide side = compile::PatternSide::Reactant;
        std::size_t patternIndex = 0;
        compile::LocalScopeKind kind = compile::LocalScopeKind::Molecule;
        std::optional<std::size_t> moleculeOccurrence;
    };

    struct ScopedObsKeyLocal {
        std::string localScopeName;
        compile::PatternSide side = compile::PatternSide::Reactant;
        std::size_t patternIndex = 0;
        compile::LocalScopeKind kind = compile::LocalScopeKind::Molecule;
        std::optional<std::size_t> moleculeOccurrence;
        std::size_t observableIndex = 0;
        bool operator<(const ScopedObsKeyLocal& o) const noexcept {
            return std::tie(localScopeName, side, patternIndex, kind, moleculeOccurrence,
                            observableIndex) <
                   std::tie(o.localScopeName, o.side, o.patternIndex, o.kind,
                            o.moleculeOccurrence, o.observableIndex);
        }
    };

    static std::optional<ScopeBindingLocal> resolveScopeArgLocal(
        const compile::ResolvedExpression& expr,
        const compile::CompiledRuleDirection& direction,
        const std::map<std::string, ScopeBindingLocal>& env) {
        if (expr.kind != compile::ResolvedExpressionKind::LocalRef) return std::nullopt;
        const auto it = env.find(expr.localName);
        if (it != env.end()) return it->second;
        if (const auto* sc = direction.findLocalScope(expr.localName)) {
            return ScopeBindingLocal{sc->name, sc->side, sc->patternIndex, sc->kind,
                                     sc->moleculeOccurrence};
        }
        return std::nullopt;
    }

    static void collectLocalObsDeps(const compile::ResolvedExpression& expr,
                                    const compile::CompiledModel& model,
                                    const compile::CompiledRuleDirection& direction,
                                    const std::map<std::string, ScopeBindingLocal>& env,
                                    std::set<ScopedObsKeyLocal>& out,
                                    std::set<std::size_t>& activeFns) {
        using Kind = compile::ResolvedExpressionKind;
        if (expr.kind == Kind::ObservableRef && expr.symbol.has_value() &&
            expr.arguments.size() == 1) {
            if (const auto sc = resolveScopeArgLocal(expr.arguments.front(), direction, env)) {
                out.insert(ScopedObsKeyLocal{sc->localName, sc->side, sc->patternIndex,
                                             sc->kind, sc->moleculeOccurrence,
                                             expr.symbol->index});
            }
        }
        if (expr.kind == Kind::FunctionRef && expr.symbol.has_value()) {
            const auto fnIdx = expr.symbol->index;
            if (activeFns.insert(fnIdx).second) {
                if (const auto* fn = model.function(compile::FunctionId::fromDenseIndex(fnIdx))) {
                    auto childEnv = env;
                    const std::size_t n = std::min(fn->arguments.size(), expr.arguments.size());
                    for (std::size_t i = 0; i < n; ++i) {
                        if (const auto sc = resolveScopeArgLocal(expr.arguments[i], direction, env)) {
                            childEnv[fn->arguments[i]] = *sc;
                        }
                    }
                    collectLocalObsDeps(fn->expression, model, direction, childEnv, out, activeFns);
                }
                activeFns.erase(fnIdx);
            }
        }
        for (const auto& arg : expr.arguments) {
            collectLocalObsDeps(arg, model, direction, env, out, activeFns);
        }
    }

    bool compileLocalScopes(const compile::CompiledRuleDirection& direction,
                            const compile::CompiledModel& model,
                            const CompiledModelSchema& schema) {
        std::set<ScopedObsKeyLocal> keys;
        std::set<std::size_t> activeFns;
        collectLocalObsDeps(direction.rateLaw->resolvedExpression(), model, direction, {},
                            keys, activeFns);

        const auto readCountUnique = [&](const std::string& optKey, bool& outVal) -> bool {
            const auto it = model.metadata().options.find(optKey);
            if (it == model.metadata().options.end() || it->second == "CountAll") {
                outVal = false;
                return true;
            }
            if (it->second == "CountUnique") {
                outVal = true;
                return true;
            }
            return false;
        };
        bool speciesCountUnique = false;
        bool moleculesCountUnique = false;
        if (!readCountUnique("SpeciesObservables", speciesCountUnique) ||
            !readCountUnique("MoleculesObservables", moleculesCountUnique)) {
            return false;
        }
        if (moleculesCountUnique) return false;  // automorphism division stays on legacy

        std::set<std::string> usedScopeNames;
        for (const auto& k : keys) {
            if (k.side != compile::PatternSide::Reactant) return false;
            const auto* obs = model.observable(compile::ObservableId::fromDenseIndex(k.observableIndex));
            if (obs == nullptr) continue;
            LocalObsSpec spec;
            spec.name = obs->name;
            spec.localScopeName = k.localScopeName;
            spec.patternIndex = k.patternIndex;
            spec.scopeKind = k.kind;
            spec.moleculeOccurrence = k.moleculeOccurrence;
            spec.isSpeciesObservable = (obs->kind == compile::ObservableKind::Species);
            spec.speciesCountUnique = speciesCountUnique;
            spec.terms.reserve(obs->terms.size());
            for (const auto& term : obs->terms) {
                if (!term.relation.empty()) return false;
                CompiledPat cpat;
                if (!compilePattern(term.pattern, model, schema, /*allowDup=*/true,
                                    /*rejectOmittedDupSites=*/false, cpat)) {
                    return false;
                }
                // Molecule-local observables anchor molecule 0 to scopedMolIdx!
                // Rebuild matchPlan starting from molecule 0 so O(1) bond chase starts at anchor!
                if (spec.scopeKind == compile::LocalScopeKind::Molecule && cpat.mols.size() > 1) {
                    rebuildAnchoredMatchPlan(cpat, 0);
                }
                // Check for wildcard bonds (dedup semantics in PatternMatching.cpp) -> keep simple exact terms here.
                for (const auto& pm : cpat.mols) {
                    for (const auto& ps : pm.sites) {
                        if (ps.hasWildAny || ps.hasWildBound) return false;
                    }
                }
                FastAnchorTerm ft;
                if (spec.scopeKind == compile::LocalScopeKind::Molecule &&
                    cpat.outerCompId < 0 && cpat.mols.size() == 2) {
                    const auto& pm0 = cpat.mols[0];
                    const auto& pm1 = cpat.mols[1];
                    if (!pm0.requireAnyBond && !pm1.requireAnyBond &&
                        !schema.molTypes[pm0.typeId].hasDuplicateCompNames &&
                        !schema.molTypes[pm1.typeId].hasDuplicateCompNames) {
                        int bondSite0 = -1;
                        int bondSite1 = -1;
                        bool ok = true;
                        for (std::size_t si = 0; si < pm0.sites.size() && ok; ++si) {
                            const auto& ps = pm0.sites[si];
                            if (ps.stateKind == compile::StateConstraintKind::Set) { ok = false; break; }
                            if (!ps.exactPartners.empty()) {
                                if (bondSite0 >= 0 || ps.exactPartners.size() != 1 ||
                                    ps.exactBondCount != 1 || ps.exactPartners[0].first != 1) {
                                    ok = false;
                                    break;
                                }
                                bondSite0 = static_cast<int>(si);
                                bondSite1 = static_cast<int>(ps.exactPartners[0].second);
                            }
                        }
                        if (ok && bondSite0 >= 0 && bondSite1 >= 0 &&
                            static_cast<std::size_t>(bondSite1) < pm1.sites.size()) {
                            for (std::size_t si = 0; si < pm1.sites.size() && ok; ++si) {
                                const auto& ps = pm1.sites[si];
                                if (ps.stateKind == compile::StateConstraintKind::Set) { ok = false; break; }
                                if (static_cast<int>(si) == bondSite1) {
                                    if (ps.exactPartners.size() != 1 || ps.exactBondCount != 1 ||
                                        ps.exactPartners[0].first != 0 ||
                                        ps.exactPartners[0].second != static_cast<std::uint16_t>(bondSite0)) {
                                        ok = false;
                                    }
                                } else if (!ps.exactPartners.empty()) {
                                    ok = false;
                                }
                            }
                            if (ok) {
                                ft.valid = true;
                                ft.mol0TypeId = pm0.typeId;
                                ft.mol0CompId = pm0.compId;
                                ft.mol1TypeId = pm1.typeId;
                                ft.mol1CompId = pm1.compId;
                                const auto& bs0 = pm0.sites[static_cast<std::size_t>(bondSite0)];
                                const auto& bs1 = pm1.sites[static_cast<std::size_t>(bondSite1)];
                                ft.bond0CompNameId = bs0.compNameId;
                                ft.bond0ExactState = (bs0.stateKind == compile::StateConstraintKind::Exact)
                                                         ? bs0.exactStateId : -2;
                                ft.bond1CompNameId = bs1.compNameId;
                                ft.bond1ExactState = (bs1.stateKind == compile::StateConstraintKind::Exact)
                                                         ? bs1.exactStateId : -2;
                                for (std::size_t si = 0; si < pm0.sites.size(); ++si) {
                                    if (static_cast<int>(si) == bondSite0) continue;
                                    const auto& ps = pm0.sites[si];
                                    ft.extraSites0.push_back(FastAnchorTerm::ExtraSite{
                                        ps.compNameId,
                                        ps.stateKind == compile::StateConstraintKind::Exact ? ps.exactStateId : static_cast<std::int16_t>(-2),
                                        ps.exactBondCount});
                                }
                                for (std::size_t si = 0; si < pm1.sites.size(); ++si) {
                                    if (static_cast<int>(si) == bondSite1) continue;
                                    const auto& ps = pm1.sites[si];
                                    ft.extraSites1.push_back(FastAnchorTerm::ExtraSite{
                                        ps.compNameId,
                                        ps.stateKind == compile::StateConstraintKind::Exact ? ps.exactStateId : static_cast<std::int16_t>(-2),
                                        ps.exactBondCount});
                                }
                            }
                        }
                    }
                }
                spec.fastTerms.push_back(std::move(ft));
                spec.terms.push_back(std::move(cpat));
            }
            usedScopeNames.insert(k.localScopeName);
            localObsSpecs_.push_back(std::move(spec));
        }
        std::sort(localObsSpecs_.begin(), localObsSpecs_.end(),
                  [](const LocalObsSpec& a, const LocalObsSpec& b) {
                      return std::tie(a.patternIndex, a.localScopeName, a.name) <
                             std::tie(b.patternIndex, b.localScopeName, b.name);
                  });

        std::set<std::string> declaredScopeNames;
        for (const auto& sc : direction.localScopes) {
            declaredScopeNames.insert(sc.name);
            if (usedScopeNames.count(sc.name) == 0) {
                unusedScopes_.push_back(
                    UnusedScopeSpec{sc.name, sc.patternIndex, sc.kind, sc.moleculeOccurrence});
            }
        }
        qualifyLocalScope_ = usedScopeNames.size() > 1 || declaredScopeNames.size() > 1;
        canUseLocalCountsCache_ =
            unusedScopes_.empty() &&
            !localObsSpecs_.empty() &&
            localObsSpecs_.size() <= 7 &&
            std::all_of(reactants_.begin(), reactants_.end(),
                        [](const CompiledPat& p) { return p.mols.size() == 1; });
        return true;
    }

    static void rebuildAnchoredMatchPlan(CompiledPat& pat, std::uint16_t anchorMol) {
        const std::size_t nMols = pat.mols.size();
        std::vector<std::uint8_t> placed(nMols, 0);
        pat.matchPlan.clear();
        pat.matchPlan.reserve(nMols);
        placed[anchorMol] = 1;
        pat.matchPlan.push_back(MatchStep{anchorMol, -1, 0, 0});
        for (std::size_t step = 1; step < nMols; ++step) {
            std::int32_t bestMol = -1;
            std::int16_t anchorPrevPm = -1;
            std::uint16_t anchorPrevPs = 0;
            std::uint16_t anchorMyPs = 0;
            for (std::size_t mi = 0; mi < nMols; ++mi) {
                if (placed[mi]) continue;
                for (std::size_t si = 0; si < pat.mols[mi].sites.size(); ++si) {
                    for (const auto& [opm, ops] : pat.mols[mi].sites[si].exactPartners) {
                        if (placed[opm]) {
                            bestMol = static_cast<std::int32_t>(mi);
                            anchorPrevPm = static_cast<std::int16_t>(opm);
                            anchorPrevPs = ops;
                            anchorMyPs = static_cast<std::uint16_t>(si);
                            break;
                        }
                    }
                    if (bestMol >= 0) break;
                }
                if (bestMol >= 0) break;
            }
            if (bestMol < 0) {
                for (std::size_t mi = 0; mi < nMols; ++mi) {
                    if (!placed[mi]) {
                        bestMol = static_cast<std::int32_t>(mi);
                        break;
                    }
                }
            }
            placed[static_cast<std::size_t>(bestMol)] = 1;
            pat.matchPlan.push_back(MatchStep{
                static_cast<std::uint16_t>(bestMol), anchorPrevPm, anchorPrevPs, anchorMyPs});
        }
    }

    static std::size_t countPatternMatchesCompact(const CompiledPat& pat,
                                                  const CompactSpecies& sp,
                                                  std::int32_t anchoredMol0) {
        if (pat.outerCompIsPrefix && pat.outerCompId >= 0 &&
            sp.outerCompId != pat.outerCompId) {
            return 0;
        }
        if ((sp.molTypeMask & pat.molTypeMask) != pat.molTypeMask) return 0;
        for (const auto& [mt, cnt] : pat.minMolCounts) {
            if (mt >= sp.molTypeCounts.size() || sp.molTypeCounts[mt] < cnt) return 0;
        }

        const std::size_t nPatMols = pat.mols.size();
        const std::size_t nSpMols = sp.mols.size();
        const std::size_t nPatSites = pat.totalPatSites;

        std::array<std::uint8_t, 64> usedMolStack{};
        std::vector<std::uint8_t> usedMolHeap;
        std::uint8_t* usedMol = usedMolStack.data();
        if (nSpMols > usedMolStack.size()) {
            usedMolHeap.assign(nSpMols, 0);
            usedMol = usedMolHeap.data();
        }
        std::array<std::int32_t, 16> molMapStack;
        std::vector<std::int32_t> molMapHeap;
        std::int32_t* molMap = molMapStack.data();
        if (nPatMols > molMapStack.size()) {
            molMapHeap.assign(nPatMols, -1);
            molMap = molMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatMols; ++i) molMap[i] = -1;
        }
        std::array<std::int32_t, 64> siteMapStack;
        std::vector<std::int32_t> siteMapHeap;
        std::int32_t* siteMap = siteMapStack.data();
        if (nPatSites > siteMapStack.size()) {
            siteMapHeap.assign(nPatSites, -1);
            siteMap = siteMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatSites; ++i) siteMap[i] = -1;
        }

        std::size_t count = 0;
        bool foundAny = false;
        auto onMatch = [&](const std::int32_t*, const std::int32_t*) { ++count; };

        if (anchoredMol0 >= 0) {
            // Force pattern molecule 0 (which is matchPlan[0]) to map to anchoredMol0!
            const std::uint16_t spMol = static_cast<std::uint16_t>(anchoredMol0);
            const auto& pm = pat.mols[0];
            const auto& sm = sp.mols[spMol];
            if (sm.typeId != pm.typeId) return 0;
            if (pm.compId >= 0 && sm.compId >= 0 && sm.compId != pm.compId) return 0;
            if (pm.requireAnyBond && !molHasAnyBond(sp, spMol)) return 0;
            usedMol[spMol] = 1;
            molMap[0] = anchoredMol0;
            matchSitesRecursive(pat, sp, 0, 0, spMol, 0, 0ULL, usedMol, molMap, siteMap,
                                /*stopOnFirst=*/false, foundAny, onMatch);
            return count;
        }

        matchRecursive(pat, sp, 0, usedMol, molMap, siteMap, /*stopOnFirst=*/false,
                       foundAny, onMatch);
        return count;
    }

    static std::size_t evalFastAnchorTerm(const FastAnchorTerm& ft,
                                          const CompactSpecies& sp,
                                          std::uint16_t anchoredMol0) noexcept {
        const auto& m0 = sp.mols[anchoredMol0];
        if (m0.typeId != ft.mol0TypeId) return 0;
        if (ft.mol0CompId >= 0 && m0.compId >= 0 && m0.compId != ft.mol0CompId) return 0;
        // Locate bond site on m0
        std::int32_t partnerSiteIdx = -1;
        for (std::uint16_t k = 0; k < m0.siteCount; ++k) {
            const auto& s = sp.sites[m0.siteBegin + k];
            if (s.compNameId != ft.bond0CompNameId) continue;
            if (s.bondCount != 1 || s.bondPartner < 0) return 0;
            if (ft.bond0ExactState >= 0 && s.stateId != ft.bond0ExactState) return 0;
            partnerSiteIdx = s.bondPartner;
            break;
        }
        if (partnerSiteIdx < 0) return 0;
        const auto& ps = sp.sites[static_cast<std::size_t>(partnerSiteIdx)];
        if (ps.molIdx == anchoredMol0 ||
            ps.compNameId != ft.bond1CompNameId ||
            ps.bondCount != 1) {
            return 0;
        }
        if (ft.bond1ExactState >= 0 && ps.stateId != ft.bond1ExactState) return 0;
        const auto& m1 = sp.mols[ps.molIdx];
        if (m1.typeId != ft.mol1TypeId) return 0;
        if (ft.mol1CompId >= 0 && m1.compId >= 0 && m1.compId != ft.mol1CompId) return 0;

        for (const auto& es : ft.extraSites0) {
            bool matched = false;
            for (std::uint16_t k = 0; k < m0.siteCount; ++k) {
                const auto& s = sp.sites[m0.siteBegin + k];
                if (s.compNameId != es.compNameId) continue;
                if (s.bondCount == es.exactBondCount &&
                    (es.exactState < 0 || s.stateId == es.exactState)) {
                    matched = true;
                }
                break;
            }
            if (!matched) return 0;
        }
        for (const auto& es : ft.extraSites1) {
            bool matched = false;
            for (std::uint16_t k = 0; k < m1.siteCount; ++k) {
                const auto& s = sp.sites[m1.siteBegin + k];
                if (s.compNameId != es.compNameId) continue;
                if (s.bondCount == es.exactBondCount &&
                    (es.exactState < 0 || s.stateId == es.exactState)) {
                    matched = true;
                }
                break;
            }
            if (!matched) return 0;
        }
        return 1;
    }

    static std::size_t evaluateLocalObsCount(const LocalObsSpec& obs,
                                             const CompactSpecies& sp,
                                             std::int32_t anchor) {
        std::size_t cnt = 0;
        for (std::size_t ti = 0; ti < obs.terms.size(); ++ti) {
            const std::size_t raw =
                (anchor >= 0 && ti < obs.fastTerms.size() && obs.fastTerms[ti].valid)
                    ? evalFastAnchorTerm(obs.fastTerms[ti], sp, static_cast<std::uint16_t>(anchor))
                    : countPatternMatchesCompact(obs.terms[ti], sp, anchor);
            if (obs.isSpeciesObservable) {
                if (raw > 0) {
                    ++cnt;
                    if (obs.speciesCountUnique) break;
                }
            } else {
                cnt += raw;
            }
        }
        return cnt;
    }

    std::uint32_t computeLocalRateIdForEmbedding(std::size_t patIdx,
                                                 const std::int32_t* mMap,
                                                 const CompactSpecies& sp) const {
        if (!hasLocalRates_) return 0;
        if (canUseLocalCountsCache_) {
            const std::int32_t targetMol = mMap[0];
            std::array<std::size_t, 8> counts{};
            std::size_t nMatchedObs = 0;
            bool fitsBytePack = true;
            std::uint64_t packed = static_cast<std::uint64_t>(patIdx) << 56;
            for (const auto& obs : localObsSpecs_) {
                if (obs.patternIndex != patIdx) continue;
                if (obs.scopeKind == compile::LocalScopeKind::Molecule &&
                    obs.moleculeOccurrence.has_value() &&
                    *obs.moleculeOccurrence != 0) {
                    continue;
                }
                const std::int32_t anchor =
                    (obs.scopeKind == compile::LocalScopeKind::Molecule) ? targetMol : -1;
                const std::size_t cnt = evaluateLocalObsCount(obs, sp, anchor);
                counts[nMatchedObs] = cnt;
                if (cnt > 255U) fitsBytePack = false;
                else packed |= (static_cast<std::uint64_t>(cnt) << (nMatchedObs * 8U));
                ++nMatchedObs;
            }
            if (nMatchedObs == 0) return 0;
            if (fitsBytePack) {
                for (const auto& kv : localCountsCache_) {
                    if (kv.first == packed) return kv.second;
                }
            }
            std::string fullSuffix = "|local:";
            char numBuf[24];
            std::size_t cIdx = 0;
            for (const auto& obs : localObsSpecs_) {
                if (obs.patternIndex != patIdx) continue;
                if (obs.scopeKind == compile::LocalScopeKind::Molecule &&
                    obs.moleculeOccurrence.has_value() &&
                    *obs.moleculeOccurrence != 0) {
                    continue;
                }
                if (qualifyLocalScope_) {
                    fullSuffix += obs.localScopeName;
                    fullSuffix += "::";
                }
                fullSuffix += obs.name;
                fullSuffix.push_back('=');
                auto [ptr, ec] = std::to_chars(numBuf, numBuf + sizeof(numBuf), counts[cIdx++]);
                if (ec == std::errc()) fullSuffix.append(numBuf, ptr);
                else fullSuffix += std::to_string(counts[cIdx - 1]);
                fullSuffix.push_back(';');
            }
            auto [it, inserted] = localRateToId_.emplace(
                fullSuffix, static_cast<std::uint32_t>(localRateTable_.size()));
            if (inserted) {
                localRateTable_.push_back(fullSuffix);
                localFullRateTable_.push_back(rateLawStr_ + fullSuffix);
            }
            if (fitsBytePack && localCountsCache_.size() < 256) {
                localCountsCache_.emplace_back(packed, it->second);
            }
            return it->second;
        }

        const std::size_t nMols = reactants_[patIdx].mols.size();
        std::string fullSuffix;
        std::string molFp;
        char numBuf[24];
        for (std::size_t molIdx = 0; molIdx < nMols; ++molIdx) {
            molFp.clear();
            const std::int32_t targetMol = mMap[molIdx];
            for (const auto& obs : localObsSpecs_) {
                if (obs.patternIndex != patIdx) continue;
                if (obs.scopeKind == compile::LocalScopeKind::Molecule &&
                    obs.moleculeOccurrence.has_value() &&
                    *obs.moleculeOccurrence != molIdx) {
                    continue;
                }
                const std::int32_t anchor =
                    (obs.scopeKind == compile::LocalScopeKind::Molecule) ? targetMol : -1;
                const std::size_t cnt = evaluateLocalObsCount(obs, sp, anchor);
                if (qualifyLocalScope_) {
                    molFp += obs.localScopeName;
                    molFp += "::";
                }
                molFp += obs.name;
                molFp.push_back('=');
                auto [ptr, ec] = std::to_chars(numBuf, numBuf + sizeof(numBuf), cnt);
                if (ec == std::errc()) molFp.append(numBuf, ptr);
                else molFp += std::to_string(cnt);
                molFp.push_back(';');
            }
            for (const auto& sc : unusedScopes_) {
                if (sc.patternIndex != patIdx) continue;
                if (sc.kind == compile::LocalScopeKind::Molecule) {
                    if (sc.moleculeOccurrence.has_value() && *sc.moleculeOccurrence != molIdx) {
                        continue;
                    }
                } else if (molIdx != 0) {
                    continue;
                }
                molFp += sc.name;
                molFp += "::__scope=0;";
            }
            if (!molFp.empty()) {
                fullSuffix += "|local:";
                fullSuffix += molFp;
            }
        }
        if (fullSuffix.empty()) return 0;
        auto [it, inserted] = localRateToId_.emplace(fullSuffix,
                                                     static_cast<std::uint32_t>(localRateTable_.size()));
        if (inserted) {
            localRateTable_.push_back(fullSuffix);
            localFullRateTable_.push_back(rateLawStr_ + fullSuffix);
        }
        return it->second;
    }

    std::uint32_t combineBinaryLocalRateIds(std::uint32_t id0, std::uint32_t id1) const {
        if (id0 == 0) return id1;
        if (id1 == 0) return id0;
        std::string combined = localRateTable_[id0] + localRateTable_[id1];
        auto [it, inserted] = localRateToId_.emplace(combined,
                                                     static_cast<std::uint32_t>(localRateTable_.size()));
        if (inserted) {
            localRateTable_.push_back(combined);
            localFullRateTable_.push_back(rateLawStr_ + combined);
        }
        return it->second;
    }

    static bool compilePattern(const compile::Pattern& src,
                               const compile::CompiledModel& model,
                               const CompiledModelSchema& schema,
                               bool allowDuplicateSites,
                               bool rejectOmittedDupSites,
                               CompiledPat& out) {
        if (!src.isResolved() || src.molecules().empty()) return false;

        out = CompiledPat{};
        out.outerCompIsPrefix = src.compartmentIsPrefix();
        if (!src.compartment().empty()) {
            out.outerCompId = schema.findCompartmentId(src.compartment());
            if (out.outerCompId < 0) return false;
        }
        out.mols.resize(src.molecules().size());

        // Map bondGroupId -> list of (patMolIdx, patSiteIdx) endpoints.
        std::unordered_map<std::size_t, std::vector<std::pair<std::uint16_t, std::uint16_t>>>
            bondGroups;
        std::vector<std::uint16_t> molCounts(schema.molTypes.size(), 0);

        for (std::size_t mi = 0; mi < src.molecules().size(); ++mi) {
            const auto& sm = src.molecules()[mi];
            if (!sm.moleculeTypeId.has_value()) return false;
            const std::uint16_t mtId = static_cast<std::uint16_t>(sm.moleculeTypeId->value());
            if (mtId >= schema.molTypes.size()) return false;
            const auto& mtMeta = schema.molTypes[mtId];
            if (!allowDuplicateSites && mtMeta.hasDuplicateCompNames) return false;
            if (rejectOmittedDupSites && mtMeta.hasDuplicateCompNames) {
                std::vector<std::uint16_t> mentionedByNameId(mtMeta.nameIdToSlots.size(), 0);
                for (const auto& ss : sm.sites) {
                    const auto nidIt = mtMeta.compNameToNameId.find(ss.componentName);
                    if (nidIt == mtMeta.compNameToNameId.end()) return false;
                    ++mentionedByNameId[nidIt->second];
                }
                for (std::size_t nid = 0; nid < mtMeta.nameIdToSlots.size(); ++nid) {
                    const std::size_t totalSlots = mtMeta.nameIdToSlots[nid].size();
                    if (totalSlots > 1 && mentionedByNameId[nid] > 0 &&
                        mentionedByNameId[nid] < totalSlots) {
                        return false;
                    }
                }
            }

            auto& dm = out.mols[mi];
            dm.typeId = mtId;
            if (!sm.compartment.empty()) {
                dm.compId = schema.findCompartmentId(sm.compartment);
                if (dm.compId < 0) return false;
            } else if (!out.outerCompIsPrefix && out.outerCompId >= 0) {
                dm.compId = out.outerCompId;
            } else {
                dm.compId = -1;
            }
            dm.requireAnyBond = sm.requireAnyBond;
            ++molCounts[mtId];
            out.molTypeMask |= (std::uint64_t{1} << (mtId & 63U));

            dm.sites.resize(sm.sites.size());
            for (std::size_t si = 0; si < sm.sites.size(); ++si) {
                const auto& ss = sm.sites[si];
                if (!ss.componentType.has_value()) return false;
                const auto nidIt = mtMeta.compNameToNameId.find(ss.componentName);
                if (nidIt == mtMeta.compNameToNameId.end()) return false;

                auto& ds = dm.sites[si];
                ds.compNameId = nidIt->second;
                ds.compSlot = mtMeta.nameIdToSlots[ds.compNameId].front();
                const auto& cMeta = mtMeta.comps[ds.compSlot];

                // State constraint
                ds.stateKind = ss.stateConstraintResolved.kind;
                if (ds.stateKind == compile::StateConstraintKind::Exact) {
                    if (!ss.stateConstraintResolved.exact.has_value()) return false;
                    const auto* stName = model.stateName(*ss.stateConstraintResolved.exact);
                    if (stName == nullptr) return false;
                    const auto sIt = cMeta.stateNameToId.find(*stName);
                    if (sIt == cMeta.stateNameToId.end()) return false;
                    ds.exactStateId = sIt->second;
                } else if (ds.stateKind == compile::StateConstraintKind::Set) {
                    for (const auto& sid : ss.stateConstraintResolved.states) {
                        const auto* stName = model.stateName(sid);
                        if (stName == nullptr) return false;
                        const auto sIt = cMeta.stateNameToId.find(*stName);
                        if (sIt == cMeta.stateNameToId.end()) return false;
                        ds.stateSet.push_back(sIt->second);
                    }
                }

                // Bond constraints
                const auto processBond = [&](compile::BondConstraintKind kind,
                                             compile::PatternBondGroupId group) {
                    switch (kind) {
                    case compile::BondConstraintKind::Unspecified:
                    case compile::BondConstraintKind::Unbound:
                        ds.explicitUnbound = true;
                        break;
                    case compile::BondConstraintKind::Bound:
                        ds.hasWildBound = true;
                        break;
                    case compile::BondConstraintKind::Any:
                        ds.hasWildAny = true;
                        break;
                    case compile::BondConstraintKind::Exact:
                        ++ds.exactBondCount;
                        bondGroups[group.value].emplace_back(
                            static_cast<std::uint16_t>(mi),
                            static_cast<std::uint16_t>(si));
                        break;
                    }
                };
                if (ss.bondConstraints.empty()) {
                    processBond(ss.bondKind, ss.bondGroup);
                } else {
                    for (const auto& bc : ss.bondConstraints) {
                        processBond(bc.kind, bc.group);
                    }
                }
            }
            if (!mtMeta.hasDuplicateCompNames) {
                bool distinctSlots = true;
                for (std::size_t a = 0; a < dm.sites.size() && distinctSlots; ++a) {
                    for (std::size_t b = a + 1; b < dm.sites.size(); ++b) {
                        if (dm.sites[a].compSlot == dm.sites[b].compSlot) {
                            distinctSlots = false;
                            break;
                        }
                    }
                }
                dm.allSitesFixedSlot = distinctSlots;
            }
        }

        // Link exact bond partners (same-component self-bonds stay on legacy).
        for (const auto& [gid, endpoints] : bondGroups) {
            (void)gid;
            if (endpoints.size() != 2) return false;
            const auto a = endpoints[0];
            const auto b = endpoints[1];
            if (a == b) return false;
            out.mols[a.first].sites[a.second].exactPartners.push_back(b);
            out.mols[b.first].sites[b.second].exactPartners.push_back(a);
        }

        for (std::size_t mt = 0; mt < molCounts.size(); ++mt) {
            if (molCounts[mt] > 0) {
                out.minMolCounts.emplace_back(static_cast<std::uint16_t>(mt), molCounts[mt]);
            }
        }

        // Build MRV + connectivity-guided matching plan so connected pattern molecules
        // jump directly across bonds in O(1) instead of scanning all species molecules.
        const std::size_t nMols = out.mols.size();
        out.patSiteOffsets.resize(nMols, 0);
        std::uint16_t siteOff = 0;
        for (std::size_t i = 0; i < nMols; ++i) {
            out.patSiteOffsets[i] = siteOff;
            siteOff = static_cast<std::uint16_t>(siteOff + out.mols[i].sites.size());
        }
        out.totalPatSites = siteOff;

        auto molScore = [&](std::size_t mi) -> std::size_t {
            const auto& pm = out.mols[mi];
            std::size_t score = pm.sites.size() * 4;
            for (const auto& ps : pm.sites) {
                score += ps.exactPartners.size() * 16;
                if (ps.stateKind == compile::StateConstraintKind::Exact) score += 8;
                if (ps.hasWildBound) score += 6;
            }
            // Prefer molecules with fewer copies in the pattern (higher selectivity).
            if (pm.typeId < molCounts.size() && molCounts[pm.typeId] == 1) score += 12;
            return score;
        };

        std::vector<std::uint8_t> placed(nMols, 0);
        out.matchPlan.reserve(nMols);
        for (std::size_t step = 0; step < nMols; ++step) {
            // Prefer an unplaced molecule bonded to an already-placed molecule!
            std::int32_t bestMol = -1;
            std::size_t bestScore = 0;
            std::int16_t anchorPrevPm = -1;
            std::uint16_t anchorPrevPs = 0;
            std::uint16_t anchorMyPs = 0;

            for (std::size_t mi = 0; mi < nMols; ++mi) {
                if (placed[mi]) continue;
                std::int16_t foundPrevPm = -1;
                std::uint16_t foundPrevPs = 0;
                std::uint16_t foundMyPs = 0;
                for (std::size_t si = 0; si < out.mols[mi].sites.size(); ++si) {
                    for (const auto& [opm, ops] : out.mols[mi].sites[si].exactPartners) {
                        if (placed[opm]) {
                            foundPrevPm = static_cast<std::int16_t>(opm);
                            foundPrevPs = ops;
                            foundMyPs = static_cast<std::uint16_t>(si);
                            break;
                        }
                    }
                    if (foundPrevPm >= 0) break;
                }
                const std::size_t sc = molScore(mi) + (foundPrevPm >= 0 ? 10000U : 0U);
                if (bestMol < 0 || sc > bestScore) {
                    bestMol = static_cast<std::int32_t>(mi);
                    bestScore = sc;
                    anchorPrevPm = foundPrevPm;
                    anchorPrevPs = foundPrevPs;
                    anchorMyPs = foundMyPs;
                }
            }
            placed[static_cast<std::size_t>(bestMol)] = 1;
            out.matchPlan.push_back(MatchStep{
                static_cast<std::uint16_t>(bestMol),
                anchorPrevPm,
                anchorPrevPs,
                anchorMyPs,
            });
        }

        // Collect required site-level inverted-index features for O(log S) candidate pruning.
        const auto& ft = schema.featureTable;
        for (const auto& pm : out.mols) {
            for (const auto& ps : pm.sites) {
                if (ps.hasWildAny) continue;  // !? can be bound or unbound
                const std::uint8_t bBit =
                    (ps.exactBondCount > 0 || ps.hasWildBound) ? 1U : 0U;
                const std::int16_t stId =
                    (ps.stateKind == compile::StateConstraintKind::Exact) ? ps.exactStateId : -1;
                const std::uint32_t fid = ft.featureId(pm.typeId, ps.compNameId, stId, bBit);
                if (std::find(out.requiredFeatures.begin(), out.requiredFeatures.end(), fid) ==
                    out.requiredFeatures.end()) {
                    out.requiredFeatures.push_back(fid);
                }
            }
        }
        return true;
    }

    static bool siteMatchesConstraint(const PatSite& ps, const CompactSite& cs) noexcept {
        if (cs.compNameId != ps.compNameId) return false;
        if (ps.stateKind == compile::StateConstraintKind::Exact) {
            if (cs.stateId != ps.exactStateId) return false;
        } else if (ps.stateKind == compile::StateConstraintKind::Set) {
            if (std::find(ps.stateSet.begin(), ps.stateSet.end(), cs.stateId) ==
                ps.stateSet.end()) {
                return false;
            }
        }
        // Bond cardinality rule (matches BNG2 / ReactionRule::embeddingRespectsNodeStates):
        //   - !? (hasWildAny): any bondCount >= exactBondCount
        //   - !+ (hasWildBound): bondCount >= max(1, exactBondCount + 1) if exactBondCount > 0 else >= 1
        //   - otherwise: exact bondCount == exactBondCount (0 for unbound)
        if (ps.hasWildAny) {
            return cs.bondCount >= ps.exactBondCount;
        }
        if (ps.hasWildBound) {
            return cs.bondCount >= static_cast<std::uint16_t>(ps.exactBondCount + 1);
        }
        return cs.bondCount == ps.exactBondCount;
    }

    static bool molHasAnyBond(const CompactSpecies& sp, std::uint16_t molIdx) noexcept {
        const auto& m = sp.mols[molIdx];
        for (std::uint16_t k = 0; k < m.siteCount; ++k) {
            if (sp.sites[m.siteBegin + k].bondCount > 0) return true;
        }
        return false;
    }

    // Check if a pattern matches a CompactSpecies at least once (used for filters).
    static bool patternMatchesCompact(const CompiledPat& pat, const CompactSpecies& sp) {
        if (pat.outerCompIsPrefix && pat.outerCompId >= 0 &&
            sp.outerCompId != pat.outerCompId) {
            return false;
        }
        if ((sp.molTypeMask & pat.molTypeMask) != pat.molTypeMask) return false;
        for (const auto& [mt, cnt] : pat.minMolCounts) {
            if (mt >= sp.molTypeCounts.size() || sp.molTypeCounts[mt] < cnt) return false;
        }
        const std::size_t nPatMols = pat.mols.size();
        const std::size_t nSpMols = sp.mols.size();
        const std::size_t nPatSites = pat.totalPatSites;

        std::array<std::uint8_t, 64> usedMolStack{};
        std::vector<std::uint8_t> usedMolHeap;
        std::uint8_t* usedMol = usedMolStack.data();
        if (nSpMols > usedMolStack.size()) {
            usedMolHeap.assign(nSpMols, 0);
            usedMol = usedMolHeap.data();
        }

        std::array<std::int32_t, 16> molMapStack;
        std::vector<std::int32_t> molMapHeap;
        std::int32_t* molMap = molMapStack.data();
        if (nPatMols > molMapStack.size()) {
            molMapHeap.assign(nPatMols, -1);
            molMap = molMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatMols; ++i) molMap[i] = -1;
        }

        std::array<std::int32_t, 64> siteMapStack;
        std::vector<std::int32_t> siteMapHeap;
        std::int32_t* siteMap = siteMapStack.data();
        if (nPatSites > siteMapStack.size()) {
            siteMapHeap.assign(nPatSites, -1);
            siteMap = siteMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatSites; ++i) siteMap[i] = -1;
        }

        bool found = false;
        matchRecursive(pat, sp, 0, usedMol, molMap, siteMap, true, found,
                       [&](const std::int32_t*, const std::int32_t*) {
                           found = true;
                       });
        return found;
    }

    template <typename EmitFn>
    static void matchSitesRecursive(
        const CompiledPat& pat,
        const CompactSpecies& sp,
        std::size_t depth,
        std::uint16_t pmIdx,
        std::uint16_t spMolIdx,
        std::size_t psIdx,
        std::uint64_t usedLocalSiteMask,
        std::uint8_t* usedMol,
        std::int32_t* molMap,
        std::int32_t* siteMap,
        bool stopOnFirst,
        bool& foundAny,
        EmitFn&& emit) {
        const auto& pm = pat.mols[pmIdx];
        if (psIdx == pm.sites.size()) {
            matchRecursive(pat, sp, depth + 1, usedMol, molMap, siteMap,
                           stopOnFirst, foundAny, emit);
            return;
        }
        const auto& ps = pm.sites[psIdx];
        const auto& sm = sp.mols[spMolIdx];
        const std::uint16_t patSiteFlat = static_cast<std::uint16_t>(pat.patSiteOffsets[pmIdx] + psIdx);
        for (std::uint16_t k = 0; k < sm.siteCount; ++k) {
            if (k < 64 && (usedLocalSiteMask & (std::uint64_t{1} << k))) continue;
            const std::uint16_t spSite = static_cast<std::uint16_t>(sm.siteBegin + k);
            if (!siteMatchesConstraint(ps, sp.sites[spSite])) continue;

            // Check already-mapped exact bond partners immediately!
            bool bondsOk = true;
            for (const auto& [otherPm, otherPs] : ps.exactPartners) {
                const std::int32_t otherSpSite = siteMap[pat.patSiteOffsets[otherPm] + otherPs];
                if (otherSpSite >= 0) {
                    if (!sp.hasBondBetween(spSite, static_cast<std::uint16_t>(otherSpSite))) {
                        bondsOk = false;
                        break;
                    }
                } else if (otherPm == pmIdx && otherPs == psIdx) {
                    if (!sp.hasBondBetween(spSite, spSite)) {
                        bondsOk = false;
                        break;
                    }
                }
            }
            if (!bondsOk) continue;

            siteMap[patSiteFlat] = static_cast<std::int32_t>(spSite);
            matchSitesRecursive(
                pat, sp, depth, pmIdx, spMolIdx, psIdx + 1,
                k < 64 ? (usedLocalSiteMask | (std::uint64_t{1} << k)) : usedLocalSiteMask,
                usedMol, molMap, siteMap, stopOnFirst, foundAny, emit);
            siteMap[patSiteFlat] = -1;
            if (stopOnFirst && foundAny) return;
        }
    }

    template <typename EmitFn>
    static void matchRecursive(
        const CompiledPat& pat,
        const CompactSpecies& sp,
        std::size_t depth,
        std::uint8_t* usedMol,
        std::int32_t* molMap,
        std::int32_t* siteMap,
        bool stopOnFirst,
        bool& foundAny,
        EmitFn&& emit) {
        if (depth == pat.mols.size()) {
            emit(molMap, siteMap);
            return;
        }
        const auto& step = pat.matchPlan[depth];
        const std::uint16_t pmIdx = step.pmIdx;
        const auto& pm = pat.mols[pmIdx];

        const auto tryCandidateMol = [&](std::uint16_t spMol) {
            if (usedMol[spMol]) return;
            const auto& sm = sp.mols[spMol];
            if (sm.typeId != pm.typeId) return;
            if (pm.compId >= 0 && sm.compId >= 0 && sm.compId != pm.compId) return;
            if (pm.requireAnyBond && !molHasAnyBond(sp, spMol)) return;

            usedMol[spMol] = 1;
            molMap[pmIdx] = static_cast<std::int32_t>(spMol);
            if (sp.allSitesCanonicalSlot && pm.allSitesFixedSlot) {
                const std::uint16_t patSiteOff = pat.patSiteOffsets[pmIdx];
                const std::size_t nPmSites = pm.sites.size();
                bool ok = true;
                for (std::size_t psIdx = 0; psIdx < nPmSites; ++psIdx) {
                    const auto& ps = pm.sites[psIdx];
                    const std::uint16_t spSite = static_cast<std::uint16_t>(sm.siteBegin + ps.compSlot);
                    if (!siteMatchesConstraint(ps, sp.sites[spSite])) {
                        ok = false;
                        break;
                    }
                    for (const auto& [otherPm, otherPs] : ps.exactPartners) {
                        const std::int32_t otherSpSite = siteMap[pat.patSiteOffsets[otherPm] + otherPs];
                        if (otherSpSite >= 0) {
                            if (!sp.hasBondBetween(spSite, static_cast<std::uint16_t>(otherSpSite))) {
                                ok = false;
                                break;
                            }
                        } else if (otherPm == pmIdx && otherPs == psIdx) {
                            if (!sp.hasBondBetween(spSite, spSite)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) break;
                    siteMap[patSiteOff + psIdx] = static_cast<std::int32_t>(spSite);
                }
                if (ok) {
                    matchRecursive(pat, sp, depth + 1, usedMol, molMap, siteMap,
                                   stopOnFirst, foundAny, emit);
                }
                for (std::size_t psIdx = 0; psIdx < nPmSites; ++psIdx) {
                    siteMap[patSiteOff + psIdx] = -1;
                }
            } else {
                matchSitesRecursive(pat, sp, depth, pmIdx, spMol, 0, 0ULL,
                                    usedMol, molMap, siteMap, stopOnFirst, foundAny, emit);
            }
            molMap[pmIdx] = -1;
            usedMol[spMol] = 0;
        };

        // O(1) bond-chase fast path: when this molecule is exact-bonded to an
        // already-mapped site, jump directly to its bond partner molecule!
        if (step.bondAnchorPrevPm >= 0) {
            const std::uint16_t prevSpSite = static_cast<std::uint16_t>(
                siteMap[pat.patSiteOffsets[static_cast<std::size_t>(step.bondAnchorPrevPm)] +
                        step.bondAnchorPrevPs]);
            const auto& prevSite = sp.sites[prevSpSite];
            if (prevSite.bondPartner >= 0) {
                const std::uint16_t targetMol =
                    sp.sites[static_cast<std::size_t>(prevSite.bondPartner)].molIdx;
                tryCandidateMol(targetMol);
                return;
            }
            if (prevSite.bondCount == 0) return;
            // Polyvalent site: iterate only incident bonds.
            for (const auto& b : sp.bonds) {
                std::uint16_t otherSite = 0;
                if (b.siteA == prevSpSite) otherSite = b.siteB;
                else if (b.siteB == prevSpSite) otherSite = b.siteA;
                else continue;
                tryCandidateMol(sp.sites[otherSite].molIdx);
                if (stopOnFirst && foundAny) return;
            }
            return;
        }

        for (std::uint16_t spMol = 0; spMol < static_cast<std::uint16_t>(sp.mols.size());
             ++spMol) {
            tryCandidateMol(spMol);
            if (stopOnFirst && foundAny) return;
        }
    }

    bool passesReactantFilters(std::size_t patIdx, const CompactSpecies& sp) const {
        for (const auto& f : filters_) {
            if (f.products || f.patternIndex != patIdx) continue;
            bool anyMatch = false;
            for (const auto& fp : f.patterns) {
                if (patternMatchesCompact(fp, sp)) {
                    anyMatch = true;
                    break;
                }
            }
            if (f.include ? !anyMatch : anyMatch) return false;
        }
        return true;
    }

    bool passesProductFilters(const std::vector<CompactSpecies>& prods,
                              std::size_t nProds) const {
        for (const auto& f : filters_) {
            if (!f.products) continue;
            if (f.patternIndex >= nProds) return false;
            bool anyMatch = false;
            for (const auto& fp : f.patterns) {
                if (patternMatchesCompact(fp, prods[f.patternIndex])) {
                    anyMatch = true;
                    break;
                }
            }
            if (f.include ? !anyMatch : anyMatch) return false;
        }
        return true;
    }

    void findPatternEmbeddings(std::size_t patIdx,
                               std::size_t speciesIdx,
                               const CompactSpecies& sp,
                               std::vector<Embedding>& out) const {
        const auto& pat = reactants_[patIdx];
        if (pat.outerCompIsPrefix && pat.outerCompId >= 0 &&
            sp.outerCompId != pat.outerCompId) {
            return;
        }
        if ((sp.molTypeMask & pat.molTypeMask) != pat.molTypeMask) return;
        for (const auto& [mt, cnt] : pat.minMolCounts) {
            if (mt >= sp.molTypeCounts.size() || sp.molTypeCounts[mt] < cnt) return;
        }

        const std::size_t nPatMols = pat.mols.size();
        const std::size_t nSpMols = sp.mols.size();
        const std::size_t nPatSites = pat.totalPatSites;
        const std::size_t nRc = pat.rxnCenterSites.size();

        std::array<std::uint8_t, 64> usedMolStack{};
        std::vector<std::uint8_t> usedMolHeap;
        std::uint8_t* usedMol = usedMolStack.data();
        if (nSpMols > usedMolStack.size()) {
            usedMolHeap.assign(nSpMols, 0);
            usedMol = usedMolHeap.data();
        }

        std::array<std::int32_t, 16> molMapStack;
        std::vector<std::int32_t> molMapHeap;
        std::int32_t* molMap = molMapStack.data();
        if (nPatMols > molMapStack.size()) {
            molMapHeap.assign(nPatMols, -1);
            molMap = molMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatMols; ++i) molMap[i] = -1;
        }

        std::array<std::int32_t, 64> siteMapStack;
        std::vector<std::int32_t> siteMapHeap;
        std::int32_t* siteMap = siteMapStack.data();
        if (nPatSites > siteMapStack.size()) {
            siteMapHeap.assign(nPatSites, -1);
            siteMap = siteMapHeap.data();
        } else {
            for (std::size_t i = 0; i < nPatSites; ++i) siteMap[i] = -1;
        }

        const std::size_t speciesStart = out.size();
        bool foundAny = false;
        std::array<std::uint16_t, 16> rcKeyStack{};
        std::vector<std::uint16_t> rcKeyHeap;
        std::uint16_t* rcKey = rcKeyStack.data();
        if (nRc > rcKeyStack.size()) {
            rcKeyHeap.resize(nRc);
            rcKey = rcKeyHeap.data();
        }

        matchRecursive(
            pat, sp, 0, usedMol, molMap, siteMap, /*stopOnFirst=*/false, foundAny,
            [&](const std::int32_t* mMap, const std::int32_t* sMap) {
                for (std::size_t r = 0; r < nRc; ++r) {
                    const auto [pm, ps] = pat.rxnCenterSites[r];
                    rcKey[r] = static_cast<std::uint16_t>(sMap[pat.patSiteOffsets[pm] + ps]);
                }
                const std::uint32_t localRateId =
                    hasLocalRates_ ? computeLocalRateIdForEmbedding(patIdx, mMap, sp) : 0U;
                for (std::size_t k = speciesStart; k < out.size(); ++k) {
                    if (out[k].localRateId == localRateId && out[k].rcEquals(rcKey, nRc)) {
                        ++out[k].multiplicity;
                        return;
                    }
                }
                Embedding emb;
                emb.speciesIdx = speciesIdx;
                emb.nRc = static_cast<std::uint8_t>(nRc);
                emb.nMols = static_cast<std::uint8_t>(nPatMols);
                emb.localRateId = localRateId;
                const std::size_t inRc = std::min(nRc, kInlineMax);
                for (std::size_t r = 0; r < inRc; ++r) emb.rcSitesInline[r] = rcKey[r];
                if (nRc > kInlineMax) {
                    emb.rcSitesOverflow.assign(rcKey + kInlineMax, rcKey + nRc);
                }
                const std::size_t inMols = std::min(nPatMols, kInlineMax);
                for (std::size_t m = 0; m < inMols; ++m) {
                    emb.targetMolsInline[m] = static_cast<std::uint16_t>(mMap[m]);
                }
                if (nPatMols > kInlineMax) {
                    emb.targetMolsOverflow.resize(nPatMols - kInlineMax);
                    for (std::size_t m = kInlineMax; m < nPatMols; ++m) {
                        emb.targetMolsOverflow[m - kInlineMax] = static_cast<std::uint16_t>(mMap[m]);
                    }
                }
                emb.multiplicity = 1;
                emb.matchOnceWeight = 1.0;
                out.push_back(std::move(emb));
            });

        if (reactantMatchOnce_[patIdx] && out.size() > speciesStart) {
            std::size_t totalMult = 0;
            for (std::size_t k = speciesStart; k < out.size(); ++k) {
                totalMult += out[k].multiplicity;
            }
            if (totalMult > 1) {
                for (std::size_t k = speciesStart; k < out.size(); ++k) {
                    out[k].matchOnceWeight =
                        static_cast<double>(out[k].multiplicity) /
                        static_cast<double>(totalMult);
                }
            }
        }
    }

    template <typename SpeciesListT, typename ProductFilterT>
    void applyMutationsAndEmit(
        CompactSpecies& agg,
        const std::array<std::size_t, 2>& reactantIndices,
        std::uint8_t nR,
        const std::array<std::uint16_t, 2>& siteOffsets,
        const std::array<std::uint16_t, 2>& molOffsets,
        const std::array<const Embedding*, 2>& embs,
        double factor,
        SpeciesListT& speciesList,
        const ProductFilterT& productFilter,
        CompiledSpeciesIndex& speciesIndex) {
        // Apply mutations to `agg`, updating site bond metadata incrementally in O(1)
        // when non-polyvalent instead of rescanning all sites and bonds.
        bool needsFullBondRebuild = agg.hasPolyvalent;
        for (std::size_t mi = 0; mi < mutations_.size(); ++mi) {
            const auto& mut = mutations_[mi];
            const auto& idx = mutRcIndices_[mi];
            const std::uint16_t sA = static_cast<std::uint16_t>(
                siteOffsets[mut.srcPat] + embs[mut.srcPat]->rcSite(idx.srcRcIdx));
            if (mut.kind == compile::MutationKind::ChangeState) {
                agg.sites[sA].stateId = mut.newStateId;
            } else if (mut.kind == compile::MutationKind::AddBond) {
                const std::uint16_t sB = static_cast<std::uint16_t>(
                    siteOffsets[mut.dstPat] + embs[mut.dstPat]->rcSite(idx.dstRcIdx));
                const std::uint16_t lo = std::min(sA, sB);
                const std::uint16_t hi = std::max(sA, sB);
                agg.bonds.push_back(CompactBond{lo, hi});
                if (!needsFullBondRebuild) {
                    auto& sa = agg.sites[sA];
                    auto& sb = agg.sites[sB];
                    if (sA == sB || sa.bondCount > 0 || sb.bondCount > 0) {
                        needsFullBondRebuild = true;
                    } else {
                        sa.bondCount = 1;
                        sa.bondPartner = static_cast<std::int32_t>(sB);
                        sb.bondCount = 1;
                        sb.bondPartner = static_cast<std::int32_t>(sA);
                    }
                }
            } else if (mut.kind == compile::MutationKind::DeleteBond) {
                const std::uint16_t sB = static_cast<std::uint16_t>(
                    siteOffsets[mut.dstPat] + embs[mut.dstPat]->rcSite(idx.dstRcIdx));
                const std::uint16_t lo = std::min(sA, sB);
                const std::uint16_t hi = std::max(sA, sB);
                bool erased = false;
                for (std::size_t bi = 0; bi < agg.bonds.size(); ++bi) {
                    if (agg.bonds[bi].siteA == lo && agg.bonds[bi].siteB == hi) {
                        agg.bonds[bi] = agg.bonds.back();
                        agg.bonds.pop_back();
                        erased = true;
                        break;
                    }
                }
                if (!erased) return;
                if (!needsFullBondRebuild) {
                    auto& sa = agg.sites[sA];
                    auto& sb = agg.sites[sB];
                    if (sA == sB || sa.bondCount != 1 || sb.bondCount != 1) {
                        needsFullBondRebuild = true;
                    } else {
                        sa.bondCount = 0;
                        sa.bondPartner = -1;
                        sb.bondCount = 0;
                        sb.bondPartner = -1;
                    }
                }
            }
        }

        if (needsFullBondRebuild) {
            agg.rebuildSiteBonds();
        }
        agg.valid = true;

        // Split into connected components and check exact product molecularity.
        if (scratchComps_.size() < 2) scratchComps_.resize(2);
        std::size_t nProds = 0;
        const bool aggIsComp0 = (&agg == &scratchComps_[0]);
        if (nProductPatterns_ == 1 && (nR == 2 || !hasDeleteBondMutation_)) {
            if (!aggIsComp0) scratchComps_[0] = agg;
            nProds = 1;
        } else if (nProductPatterns_ == 2 && nR == 1 && singleDeleteBond_) {
            const std::uint16_t targetMol0 = static_cast<std::uint16_t>(
                molOffsets[productAnchors_[0].reactPat] +
                embs[productAnchors_[0].reactPat]->targetMol(productAnchors_[0].reactMol));
            const std::uint16_t targetMol1 = static_cast<std::uint16_t>(
                molOffsets[productAnchors_[1].reactPat] +
                embs[productAnchors_[1].reactPat]->targetMol(productAnchors_[1].reactMol));
            if (targetMol0 == targetMol1) return;
            if (agg.molIsUnbound(targetMol0)) {
                agg.splitDetachedLeaf(targetMol0, numMolTypes_,
                                      scratchComps_[0], scratchComps_[1]);
                nProds = 2;
            } else if (agg.molIsUnbound(targetMol1)) {
                agg.splitDetachedLeaf(targetMol1, numMolTypes_,
                                      scratchComps_[1], scratchComps_[0]);
                nProds = 2;
            } else {
                std::array<std::uint8_t, 64> compStack{};
                std::vector<std::uint8_t> compHeap;
                std::uint8_t* molComp = compStack.data();
                if (agg.mols.size() > compStack.size()) {
                    compHeap.resize(agg.mols.size());
                    molComp = compHeap.data();
                }
                nProds = agg.splitComponentsReuse(numMolTypes_, scratchComps_, molComp);
                if (nProds != 2) return;
                if (molComp[targetMol0] == molComp[targetMol1]) return;
                if (molComp[targetMol0] != 0) {
                    std::swap(scratchComps_[0], scratchComps_[1]);
                }
            }
        } else {
            std::array<std::uint8_t, 64> compStack{};
            std::vector<std::uint8_t> compHeap;
            std::uint8_t* molComp = nullptr;
            if (nProductPatterns_ == 2) {
                molComp = compStack.data();
                if (agg.mols.size() > compStack.size()) {
                    compHeap.resize(agg.mols.size());
                    molComp = compHeap.data();
                }
            }
            nProds = agg.splitComponentsReuse(numMolTypes_, scratchComps_, molComp);
            if (nProds != nProductPatterns_) return;
            if (nProductPatterns_ == 2) {
                const std::uint16_t targetMol0 = static_cast<std::uint16_t>(
                    molOffsets[productAnchors_[0].reactPat] +
                    embs[productAnchors_[0].reactPat]->targetMol(productAnchors_[0].reactMol));
                const std::uint16_t targetMol1 = static_cast<std::uint16_t>(
                    molOffsets[productAnchors_[1].reactPat] +
                    embs[productAnchors_[1].reactPat]->targetMol(productAnchors_[1].reactMol));
                if (molComp[targetMol0] == molComp[targetMol1]) return;
                if (molComp[targetMol0] != 0) {
                    std::swap(scratchComps_[0], scratchComps_[1]);
                }
            }
        }

        emitPreparedProducts(nProds, reactantIndices, nR, embs, factor,
                             speciesList, productFilter, speciesIndex);
    }

    template <typename SpeciesListT, typename ProductFilterT>
    void emitPreparedProducts(
        std::size_t nProds,
        const std::array<std::size_t, 2>& reactantIndices,
        std::uint8_t nR,
        const std::array<const Embedding*, 2>& embs,
        double factor,
        SpeciesListT& speciesList,
        const ProductFilterT& productFilter,
        CompiledSpeciesIndex& speciesIndex) {

        if (!passesProductFilters(scratchComps_, nProds)) return;

        // Validate cBNGL bond topology & infer exact outer compartment for each product.
        const auto& schema = speciesIndex.schema();
        if (!schema.compDims.empty()) {
            for (std::size_t k = 0; k < nProds; ++k) {
                std::int16_t inferredComp = -1;
                if (!schema.inferAndValidateCompartment(
                        scratchComps_[k].mols, scratchComps_[k].sites,
                        scratchComps_[k].bonds, inferredComp)) {
                    return;
                }
                scratchComps_[k].outerCompId = inferredComp;
            }
        }

        // Fast path: zero-materialization canonical lookup when checkIso is enabled.
        using SpeciesT = std::decay_t<decltype(speciesList.get(0))>;
        using SpeciesGraphT = std::decay_t<decltype(speciesList.get(0).getSpeciesGraph())>;
        const bool useCanonDedup = speciesList.getCheckIso();

        std::array<std::optional<std::size_t>, 2> resolvedIdx;
        std::array<bool, 2> hasCanonKey{false, false};
        std::array<std::optional<SpeciesT>, 2> materialized;

        for (std::size_t k = 0; k < nProds; ++k) {
            if (useCanonDedup) {
                hasCanonKey[k] = detail::computeExactCanonKey(
                    scratchComps_[k], scratchCanonKeys_[k], speciesIndex.scratch(),
                    speciesIndex.maxSymmetryLeaves());
                if (hasCanonKey[k]) {
                    const auto hit = speciesIndex.findByCanonKey(scratchCanonKeys_[k]);
                    if (hit.has_value()) {
                        if (productFilter &&
                            !productFilter(speciesList.get(*hit).getSpeciesGraph())) {
                            return;
                        }
                        resolvedIdx[k] = *hit;
                        continue;
                    }
                }
            }
            std::string outerComp;
            auto rawGraph = scratchComps_[k].materializeGraph(schema, outerComp);
            SpeciesGraphT sg(std::move(rawGraph), outerComp);
            if (productFilter && !productFilter(sg)) return;
            materialized[k].emplace(std::move(sg), 0.0, false, outerComp);
        }

        std::array<std::size_t, 2> prodIdx{0, 0};
        for (std::size_t k = 0; k < nProds; ++k) {
            if (resolvedIdx[k].has_value()) {
                prodIdx[k] = *resolvedIdx[k];
                continue;
            }
            // If k == 0 inserted a brand-new species above, a symmetric second
            // product (e.g. A.A -> A + A) may match it in byCanonKey_ now.
            if (k > 0 && useCanonDedup && hasCanonKey[k] && !resolvedIdx[0].has_value()) {
                if (const auto hit = speciesIndex.findByCanonKey(scratchCanonKeys_[k]);
                    hit.has_value()) {
                    prodIdx[k] = *hit;
                    continue;
                }
            }
            std::size_t pIdx = 0;
            if (useCanonDedup && hasCanonKey[k] &&
                speciesIndex.allSpeciesCompactValid(speciesList.size())) {
                pIdx = speciesList.addKnownUnique(std::move(*materialized[k]));
            } else {
                std::string exact;
                const auto existing = speciesList.findExact(*materialized[k], exact);
                if (existing.has_value()) {
                    pIdx = *existing;
                } else {
                    if (!useCanonDedup) {
                        materialized[k]->getSpeciesGraph().canonicalLabel();
                    }
                    pIdx = speciesList.addWithExactKey(std::move(*materialized[k]), std::move(exact)).first;
                }
            }
            if (useCanonDedup) {
                speciesIndex.registerSpecies(pIdx, scratchComps_[k], scratchCanonKeys_[k],
                                             hasCanonKey[k]);
            }
            prodIdx[k] = pIdx;
        }

        // Canonical sorted key for local folding + null-reaction drop.
        std::uint32_t sr0 = static_cast<std::uint32_t>(reactantIndices[0]);
        std::uint32_t sr1 = (nR == 2) ? static_cast<std::uint32_t>(reactantIndices[1]) : 0U;
        if (nR == 2 && sr1 < sr0) std::swap(sr0, sr1);

        std::uint32_t sp0 = static_cast<std::uint32_t>(prodIdx[0]);
        std::uint32_t sp1 = (nProds == 2) ? static_cast<std::uint32_t>(prodIdx[1]) : 0U;
        if (nProds == 2 && sp1 < sp0) std::swap(sp0, sp1);

        if (nR == nProds && sr0 == sp0 && (nR == 1 || sr1 == sp1)) {
            return;  // null reaction (identical reactant & product multiset)
        }

        const std::uint32_t rxnLocalRateId =
            !hasLocalRates_
                ? 0U
                : (nR == 1 ? embs[0]->localRateId
                           : combineBinaryLocalRateIds(embs[0]->localRateId, embs[1]->localRateId));

        PendingRxnKey key{sr0, sr1, sp0, sp1, rxnLocalRateId, nR, static_cast<std::uint8_t>(nProds)};
        auto [existingIdx, inserted] = pendingRxnMap_.emplace(key, pendingRxns_.size());
        if (inserted) {
            PendingRxn pr;
            pr.r = reactantIndices;
            pr.p = prodIdx;
            pr.localRateId = rxnLocalRateId;
            pr.nR = nR;
            pr.nP = static_cast<std::uint8_t>(nProds);
            pr.factor = factor;
            pendingRxns_.push_back(pr);
        } else {
            pendingRxns_[existingIdx].factor += factor;
        }
    }

    static bool molsConnected(const CompactSpecies& sp,
                              std::uint16_t startMol,
                              std::uint16_t targetMol) {
        if (startMol == targetMol) return true;
        const std::size_t n = sp.mols.size();
        std::array<std::uint8_t, 64> visStack{};
        std::vector<std::uint8_t> visHeap;
        std::uint8_t* vis = visStack.data();
        if (n > visStack.size()) {
            visHeap.assign(n, 0);
            vis = visHeap.data();
        }
        std::array<std::uint16_t, 64> qStack{};
        std::vector<std::uint16_t> qHeap;
        std::uint16_t* q = qStack.data();
        if (n > qStack.size()) {
            qHeap.resize(n);
            q = qHeap.data();
        }
        std::size_t head = 0, tail = 0;
        vis[startMol] = 1;
        q[tail++] = startMol;
        while (head < tail) {
            const std::uint16_t u = q[head++];
            const auto& um = sp.mols[u];
            for (std::uint16_t k = 0; k < um.siteCount; ++k) {
                const std::uint16_t sIdx = static_cast<std::uint16_t>(um.siteBegin + k);
                const auto& s = sp.sites[sIdx];
                if (s.bondCount == 0) continue;
                if (s.bondPartner >= 0) {
                    const std::uint16_t v = sp.sites[static_cast<std::size_t>(s.bondPartner)].molIdx;
                    if (v == targetMol) return true;
                    if (!vis[v]) {
                        vis[v] = 1;
                        q[tail++] = v;
                    }
                } else {
                    for (const auto& b : sp.bonds) {
                        std::uint16_t os = 0;
                        if (b.siteA == sIdx) os = b.siteB;
                        else if (b.siteB == sIdx) os = b.siteA;
                        else continue;
                        const std::uint16_t v = sp.sites[os].molIdx;
                        if (v == targetMol) return true;
                        if (!vis[v]) {
                            vis[v] = 1;
                            q[tail++] = v;
                        }
                    }
                }
            }
        }
        return false;
    }

    template <typename SpeciesListT, typename ProductFilterT>
    void applyUnary(const Embedding& emb,
                    SpeciesListT& speciesList,
                    const ProductFilterT& productFilter,
                    CompiledSpeciesIndex& speciesIndex) {
        const double factor = ruleSymmetryFactor_ * emb.matchOnceWeight;

        // Zero-copy in-place fast path for pure unary ChangeState rules: mutate
        // stateId(s) directly in speciesIndex, compute CanonKey & probe FlatCanonTable,
        // and restore immediately before any productFilter / species registration.
        if (isPureStateChange_ && !hasProductFilters_ && speciesList.getCheckIso()) {
            auto& sp = speciesIndex.mutableGet(emb.speciesIdx);
            const std::size_t nMuts = mutations_.size();
            std::array<std::uint16_t, 8> mutSitesStack{};
            std::array<std::int16_t, 8> oldStatesStack{};
            std::vector<std::uint16_t> mutSitesHeap;
            std::vector<std::int16_t> oldStatesHeap;
            std::uint16_t* mutSites = mutSitesStack.data();
            std::int16_t* oldStates = oldStatesStack.data();
            if (nMuts > mutSitesStack.size()) {
                mutSitesHeap.resize(nMuts);
                oldStatesHeap.resize(nMuts);
                mutSites = mutSitesHeap.data();
                oldStates = oldStatesHeap.data();
            }
            bool anyChanged = false;
            for (std::size_t mi = 0; mi < nMuts; ++mi) {
                const std::uint16_t sA = emb.rcSite(mutRcIndices_[mi].srcRcIdx);
                mutSites[mi] = sA;
                oldStates[mi] = sp.sites[sA].stateId;
                const std::int16_t nextSt = mutations_[mi].newStateId;
                if (sp.sites[sA].stateId != nextSt) {
                    sp.sites[sA].stateId = nextSt;
                    anyChanged = true;
                }
            }
            auto restoreSp = [&]() noexcept {
                for (std::size_t mi = nMuts; mi-- > 0;) {
                    sp.sites[mutSites[mi]].stateId = oldStates[mi];
                }
            };
            if (!anyChanged) {
                restoreSp();
                return;  // identical reactant & product -> null reaction
            }

            const bool hasKey = detail::computeExactCanonKey(
                sp, scratchCanonKeys_[0], speciesIndex.scratch(),
                speciesIndex.maxSymmetryLeaves());
            if (hasKey) {
                const auto hit = speciesIndex.findByCanonKey(scratchCanonKeys_[0]);
                if (hit.has_value()) {
                    restoreSp();
                    const std::size_t pIdx = *hit;
                    if (productFilter &&
                        !productFilter(speciesList.get(pIdx).getSpeciesGraph())) {
                        return;
                    }
                    if (pIdx == emb.speciesIdx) return;
                    const std::uint32_t rxnLocalRateId = hasLocalRates_ ? emb.localRateId : 0U;
                    PendingRxnKey key{
                        static_cast<std::uint32_t>(emb.speciesIdx), 0U,
                        static_cast<std::uint32_t>(pIdx), 0U,
                        rxnLocalRateId, 1U, 1U};
                    auto [existingIdx, inserted] = pendingRxnMap_.emplace(key, pendingRxns_.size());
                    if (inserted) {
                        PendingRxn pr;
                        pr.r = {emb.speciesIdx, 0};
                        pr.p = {pIdx, 0};
                        pr.localRateId = rxnLocalRateId;
                        pr.nR = 1;
                        pr.nP = 1;
                        pr.factor = factor;
                        pendingRxns_.push_back(pr);
                    } else {
                        pendingRxns_[existingIdx].factor += factor;
                    }
                    return;
                }
            }

            // Cache miss (brand-new species or non-canonical fallback): snapshot the
            // mutated CompactSpecies into scratchComps_[0] and restore `sp` BEFORE
            // materializing or mutating speciesIndex.
            if (scratchComps_.size() < 2) scratchComps_.resize(2);
            scratchComps_[0] = sp;
            restoreSp();

            using SpeciesT = std::decay_t<decltype(speciesList.get(0))>;
            using SpeciesGraphT = std::decay_t<decltype(speciesList.get(0).getSpeciesGraph())>;
            std::string outerComp;
            auto rawGraph = scratchComps_[0].materializeGraph(speciesIndex.schema(), outerComp);
            SpeciesGraphT sg(std::move(rawGraph), outerComp);
            if (productFilter && !productFilter(sg)) return;
            SpeciesT matSp(std::move(sg), 0.0, false, outerComp);

            std::size_t pIdx = 0;
            if (hasKey && speciesIndex.allSpeciesCompactValid(speciesList.size())) {
                pIdx = speciesList.addKnownUnique(std::move(matSp));
            } else {
                std::string exact;
                const auto existing = speciesList.findExact(matSp, exact);
                if (existing.has_value()) {
                    pIdx = *existing;
                } else {
                    pIdx = speciesList.addWithExactKey(std::move(matSp), std::move(exact)).first;
                }
            }
            speciesIndex.registerSpecies(pIdx, scratchComps_[0], scratchCanonKeys_[0], hasKey);
            if (pIdx == emb.speciesIdx) return;

            const std::uint32_t rxnLocalRateId = hasLocalRates_ ? emb.localRateId : 0U;
            PendingRxnKey key{
                static_cast<std::uint32_t>(emb.speciesIdx), 0U,
                static_cast<std::uint32_t>(pIdx), 0U,
                rxnLocalRateId, 1U, 1U};
            auto [existingIdx, inserted] = pendingRxnMap_.emplace(key, pendingRxns_.size());
            if (inserted) {
                PendingRxn pr;
                pr.r = {emb.speciesIdx, 0};
                pr.p = {pIdx, 0};
                pr.localRateId = rxnLocalRateId;
                pr.nR = 1;
                pr.nP = 1;
                pr.factor = factor;
                pendingRxns_.push_back(pr);
            } else {
                pendingRxns_[existingIdx].factor += factor;
            }
            return;
        }

        if (scratchComps_.size() < 2) scratchComps_.resize(2);

        // Zero-intermediate-copy fast path for unary single-bond dissociation/catalysis
        // when breaking the single bond isolates one monomer leaf (e.g. E.S -> E + S).
        if (nProductPatterns_ == 2 && singleDeleteBond_ && !hasAddBondMutation_) {
            const auto& sp = speciesIndex.get(emb.speciesIdx);
            if (!sp.hasPolyvalent) {
                const auto& delIdx = mutRcIndices_[singleDeleteBondIdx_];
                const std::uint16_t sA = emb.rcSite(delIdx.srcRcIdx);
                const std::uint16_t sB = emb.rcSite(delIdx.dstRcIdx);
                const std::uint16_t delLo = std::min(sA, sB);
                const std::uint16_t delHi = std::max(sA, sB);
                if (sp.hasBondBetween(delLo, delHi) &&
                    sp.sites[delLo].molIdx != sp.sites[delHi].molIdx) {
                    const std::uint16_t targetMol0 = emb.targetMol(productAnchors_[0].reactMol);
                    const std::uint16_t targetMol1 = emb.targetMol(productAnchors_[1].reactMol);
                    if (targetMol0 != targetMol1) {
                        int leafSlot = -1;
                        std::uint16_t leafMol = 0;
                        if (sp.molHasOnlySingleBond(targetMol0, delLo, delHi)) {
                            leafSlot = 0;
                            leafMol = targetMol0;
                        } else if (sp.molHasOnlySingleBond(targetMol1, delLo, delHi)) {
                            leafSlot = 1;
                            leafMol = targetMol1;
                        }
                        if (leafSlot >= 0) {
                            CompactSpecies& outLeaf = scratchComps_[static_cast<std::size_t>(leafSlot)];
                            CompactSpecies& outRest = scratchComps_[static_cast<std::size_t>(1 - leafSlot)];
                            sp.splitDetachedLeafDeletingBond(
                                leafMol, delLo, delHi, numMolTypes_, outLeaf, outRest);
                            if (mutations_.size() > 1) {
                                const auto& lm = sp.mols[leafMol];
                                const std::uint16_t leafBegin = lm.siteBegin;
                                const std::uint16_t leafEnd =
                                    static_cast<std::uint16_t>(lm.siteBegin + lm.siteCount);
                                const std::uint16_t shift = lm.siteCount;
                                for (std::size_t mi = 0; mi < mutations_.size(); ++mi) {
                                    if (mi == singleDeleteBondIdx_) continue;
                                    const auto& mut = mutations_[mi];
                                    const std::uint16_t siteIdx = emb.rcSite(mutRcIndices_[mi].srcRcIdx);
                                    if (siteIdx >= leafBegin && siteIdx < leafEnd) {
                                        outLeaf.sites[siteIdx - leafBegin].stateId = mut.newStateId;
                                    } else {
                                        const std::uint16_t mapped =
                                            siteIdx >= leafEnd
                                                ? static_cast<std::uint16_t>(siteIdx - shift)
                                                : siteIdx;
                                        outRest.sites[mapped].stateId = mut.newStateId;
                                    }
                                }
                            }
                            const std::array<std::size_t, 2> rIdx{emb.speciesIdx, 0};
                            const std::array<const Embedding*, 2> embs{&emb, nullptr};
                            emitPreparedProducts(2, rIdx, 1, embs, factor,
                                                 speciesList, productFilter, speciesIndex);
                            return;
                        }
                    }
                }
            }
        }

        // When nP == 1 and !hasDeleteBondMutation_, mutate scratchComps_[0] in place
        // to avoid copying CompactSpecies twice!
        CompactSpecies& targetAgg =
            (nProductPatterns_ == 1 && !hasDeleteBondMutation_) ? scratchComps_[0] : scratchAgg_;
        targetAgg = speciesIndex.get(emb.speciesIdx);
        const std::array<std::size_t, 2> rIdx{emb.speciesIdx, 0};
        const std::array<std::uint16_t, 2> siteOffsets{0, 0};
        const std::array<std::uint16_t, 2> molOffsets{0, 0};
        const std::array<const Embedding*, 2> embs{&emb, nullptr};
        applyMutationsAndEmit(targetAgg, rIdx, 1, siteOffsets, molOffsets, embs,
                              factor, speciesList, productFilter, speciesIndex);
    }

    template <typename SpeciesListT, typename ProductFilterT>
    void applyBinary(const Embedding& emb0,
                     const Embedding& emb1,
                     double pairScale,
                     SpeciesListT& speciesList,
                     const ProductFilterT& productFilter,
                     CompiledSpeciesIndex& speciesIndex) {
        const auto& sp0 = speciesIndex.get(emb0.speciesIdx);
        const auto& sp1 = speciesIndex.get(emb1.speciesIdx);
        if (!speciesIndex.schema().compartmentsInteract(sp0.outerCompId, sp1.outerCompId)) {
            return;
        }
        if (preCheckPureBinaryMerge_ && nProductPatterns_ == 1 &&
            !hasDeleteBondMutation_ && !hasProductFilters_ &&
            speciesIndex.schema().compDims.empty()) {
            if (!preCheckPureBinaryMerge_(emb0.speciesIdx, emb1.speciesIdx)) {
                return;
            }
        }

        if (scratchComps_.size() < 2) scratchComps_.resize(2);
        // Build concatenated product directly in scratchComps_[0] when nP == 1!
        CompactSpecies& agg = (nProductPatterns_ == 1) ? scratchComps_[0] : scratchAgg_;
        agg.outerCompId = sp0.outerCompId;
        agg.valid = false;
        agg.hasPolyvalent = sp0.hasPolyvalent || sp1.hasPolyvalent;
        agg.hasCanonKey = false;
        agg.allSitesCanonicalSlot = sp0.allSitesCanonicalSlot && sp1.allSitesCanonicalSlot;
        agg.molTypeMask = sp0.molTypeMask | sp1.molTypeMask;
        agg.molTypeCounts.resize(numMolTypes_);
        for (std::size_t mt = 0; mt < numMolTypes_; ++mt) {
            agg.molTypeCounts[mt] = static_cast<std::uint16_t>(
                sp0.molTypeCounts[mt] + sp1.molTypeCounts[mt]);
        }

        const std::size_t nM0 = sp0.mols.size();
        const std::size_t nM1 = sp1.mols.size();
        const std::size_t nS0 = sp0.sites.size();
        const std::size_t nS1 = sp1.sites.size();
        const std::size_t nB0 = sp0.bonds.size();
        const std::size_t nB1 = sp1.bonds.size();
        const std::uint16_t molOff1 = static_cast<std::uint16_t>(nM0);
        const std::uint16_t siteOff1 = static_cast<std::uint16_t>(nS0);

        agg.mols.resize(nM0 + nM1);
        if (nM0 > 0) std::memcpy(agg.mols.data(), sp0.mols.data(), nM0 * sizeof(CompactMol));
        for (std::size_t i = 0; i < nM1; ++i) {
            CompactMol m = sp1.mols[i];
            m.siteBegin = static_cast<std::uint16_t>(m.siteBegin + siteOff1);
            agg.mols[nM0 + i] = m;
        }

        agg.sites.resize(nS0 + nS1);
        if (nS0 > 0) std::memcpy(agg.sites.data(), sp0.sites.data(), nS0 * sizeof(CompactSite));
        for (std::size_t i = 0; i < nS1; ++i) {
            CompactSite s = sp1.sites[i];
            s.molIdx = static_cast<std::uint16_t>(s.molIdx + molOff1);
            if (s.bondPartner >= 0) s.bondPartner += static_cast<std::int32_t>(siteOff1);
            agg.sites[nS0 + i] = s;
        }

        agg.bonds.reserve(nB0 + nB1 + 1);
        agg.bonds.resize(nB0 + nB1);
        if (nB0 > 0) std::memcpy(agg.bonds.data(), sp0.bonds.data(), nB0 * sizeof(CompactBond));
        for (std::size_t i = 0; i < nB1; ++i) {
            CompactBond b = sp1.bonds[i];
            b.siteA = static_cast<std::uint16_t>(b.siteA + siteOff1);
            b.siteB = static_cast<std::uint16_t>(b.siteB + siteOff1);
            agg.bonds[nB0 + i] = b;
        }

        const std::array<std::size_t, 2> rIdx{emb0.speciesIdx, emb1.speciesIdx};
        const std::array<std::uint16_t, 2> siteOffsets{0, siteOff1};
        const std::array<std::uint16_t, 2> molOffsets{0, molOff1};
        const std::array<const Embedding*, 2> embs{&emb0, &emb1};
        const double factor = pairScale * ruleSymmetryFactor_ *
                              emb0.matchOnceWeight * emb1.matchOnceWeight;
        applyMutationsAndEmit(agg, rIdx, 2, siteOffsets, molOffsets, embs, factor,
                              speciesList, productFilter, speciesIndex);
    }

    // Exact pattern-to-pattern isomorphism enumeration for rule symmetry calculation.
    struct PatIso {
        std::vector<std::uint16_t> molMap;
        std::vector<std::vector<std::uint16_t>> siteMap;
    };

    static bool patSiteConstraintEqual(const PatSite& a, const PatSite& b) noexcept {
        return a.compNameId == b.compNameId &&
               a.stateKind == b.stateKind &&
               a.exactStateId == b.exactStateId &&
               a.stateSet == b.stateSet &&
               a.exactBondCount == b.exactBondCount &&
               a.hasWildAny == b.hasWildAny &&
               a.hasWildBound == b.hasWildBound &&
               a.explicitUnbound == b.explicitUnbound;
    }

    static std::vector<PatIso> enumeratePatternIsos(const CompiledPat& a,
                                                    const CompiledPat& b) {
        std::vector<PatIso> result;
        if (a.mols.size() != b.mols.size() || a.molTypeMask != b.molTypeMask) return result;
        const std::size_t M = a.mols.size();
        if (M > 12) return result;  // guard combinatorics; fall back cleanly if huge
        std::vector<std::uint8_t> usedMol(M, 0);
        PatIso cur;
        cur.molMap.assign(M, 0);
        cur.siteMap.resize(M);
        for (std::size_t i = 0; i < M; ++i) cur.siteMap[i].assign(a.mols[i].sites.size(), 0);

        std::function<void(std::size_t)> dfsMol = [&](std::size_t mi) {
            if (result.size() > 128) return;
            if (mi == M) {
                // Verify all exact bonds preserved bijectively.
                for (std::size_t u = 0; u < M; ++u) {
                    const std::uint16_t bu = cur.molMap[u];
                    for (std::size_t su = 0; su < a.mols[u].sites.size(); ++su) {
                        const std::uint16_t bsu = cur.siteMap[u][su];
                        for (const auto& [v, sv] : a.mols[u].sites[su].exactPartners) {
                            const std::pair<std::uint16_t, std::uint16_t> target{
                                cur.molMap[v], cur.siteMap[v][sv]};
                            const auto& bp = b.mols[bu].sites[bsu].exactPartners;
                            if (std::find(bp.begin(), bp.end(), target) == bp.end()) return;
                        }
                    }
                }
                result.push_back(cur);
                return;
            }
            const auto& ma = a.mols[mi];
            for (std::size_t bj = 0; bj < M; ++bj) {
                if (usedMol[bj]) continue;
                const auto& mb = b.mols[bj];
                if (ma.typeId != mb.typeId || ma.compId != mb.compId ||
                    ma.requireAnyBond != mb.requireAnyBond ||
                    ma.sites.size() != mb.sites.size()) {
                    continue;
                }
                const std::size_t S = ma.sites.size();
                std::vector<std::uint8_t> usedSite(S, 0);
                usedMol[bj] = 1;
                cur.molMap[mi] = static_cast<std::uint16_t>(bj);
                std::function<void(std::size_t)> dfsSite = [&](std::size_t si) {
                    if (result.size() > 128) return;
                    if (si == S) {
                        dfsMol(mi + 1);
                        return;
                    }
                    for (std::size_t sj = 0; sj < S; ++sj) {
                        if (usedSite[sj]) continue;
                        if (!patSiteConstraintEqual(ma.sites[si], mb.sites[sj])) continue;
                        usedSite[sj] = 1;
                        cur.siteMap[mi][si] = static_cast<std::uint16_t>(sj);
                        dfsSite(si + 1);
                        usedSite[sj] = 0;
                    }
                };
                dfsSite(0);
                usedMol[bj] = 0;
            }
        };
        dfsMol(0);
        return result;
    }

    std::optional<double> computeExactRuleSymmetryFactor(bool& outReactantsSymmetric) const {
        outReactantsSymmetric = false;
        const std::size_t nR = reactants_.size();
        const bool allMatchOnce = std::all_of(
            reactantMatchOnce_.begin(), reactantMatchOnce_.end(), [](bool f) { return f; });

        // Precompute pattern-to-pattern isos.
        std::vector<std::vector<std::vector<PatIso>>> isos(
            nR, std::vector<std::vector<PatIso>>(nR));
        for (std::size_t i = 0; i < nR; ++i) {
            for (std::size_t j = 0; j < nR; ++j) {
                isos[i][j] = enumeratePatternIsos(reactants_[i], reactants_[j]);
                if (isos[i][j].size() > 128) return std::nullopt;
            }
        }

        using Ref = std::tuple<std::uint8_t, std::uint16_t, std::uint16_t>;
        std::vector<std::pair<Ref, std::int16_t>> origStateMuts;
        std::vector<std::pair<Ref, Ref>> origAddBonds;
        std::vector<std::pair<Ref, Ref>> origDelBonds;
        for (const auto& m : mutations_) {
            const Ref s{m.srcPat, m.srcMol, m.srcSite};
            if (m.kind == compile::MutationKind::ChangeState) {
                origStateMuts.emplace_back(s, m.newStateId);
            } else {
                const Ref d{m.dstPat, m.dstMol, m.dstSite};
                auto p = (s <= d) ? std::make_pair(s, d) : std::make_pair(d, s);
                if (m.kind == compile::MutationKind::AddBond) origAddBonds.push_back(p);
                else origDelBonds.push_back(p);
            }
        }
        std::sort(origStateMuts.begin(), origStateMuts.end());
        std::sort(origAddBonds.begin(), origAddBonds.end());
        std::sort(origDelBonds.begin(), origDelBonds.end());

        std::size_t autCount = 0;
        std::size_t stabCount = 0;
        std::size_t validPatPerms = 0;

        std::vector<std::vector<std::size_t>> patPerms;
        if (nR == 1) patPerms = {{0}};
        else patPerms = {{0, 1}, {1, 0}};

        for (const auto& perm : patPerms) {
            bool permHasAut = false;
            const auto checkAssignment = [&](const std::vector<const PatIso*>& chosen) {
                const auto mapRef = [&](const Ref& r) -> Ref {
                    const std::uint8_t p = std::get<0>(r);
                    const std::uint16_t m = std::get<1>(r);
                    const std::uint16_t s = std::get<2>(r);
                    return Ref{static_cast<std::uint8_t>(perm[p]),
                               chosen[p]->molMap[m],
                               chosen[p]->siteMap[m][s]};
                };
                std::vector<std::pair<Ref, std::int16_t>> imgState;
                imgState.reserve(origStateMuts.size());
                for (const auto& [r, st] : origStateMuts) imgState.emplace_back(mapRef(r), st);
                std::sort(imgState.begin(), imgState.end());
                if (imgState != origStateMuts) return;

                std::vector<std::pair<Ref, Ref>> imgAdd;
                imgAdd.reserve(origAddBonds.size());
                for (const auto& [a, b] : origAddBonds) {
                    const Ref ia = mapRef(a);
                    const Ref ib = mapRef(b);
                    imgAdd.push_back(ia <= ib ? std::make_pair(ia, ib) : std::make_pair(ib, ia));
                }
                std::sort(imgAdd.begin(), imgAdd.end());
                if (imgAdd != origAddBonds) return;

                std::vector<std::pair<Ref, Ref>> imgDel;
                imgDel.reserve(origDelBonds.size());
                for (const auto& [a, b] : origDelBonds) {
                    const Ref ia = mapRef(a);
                    const Ref ib = mapRef(b);
                    imgDel.push_back(ia <= ib ? std::make_pair(ia, ib) : std::make_pair(ib, ia));
                }
                std::sort(imgDel.begin(), imgDel.end());
                if (imgDel != origDelBonds) return;

                ++autCount;
                permHasAut = true;

                bool fixesCenter = true;
                for (std::size_t p = 0; p < nR && fixesCenter; ++p) {
                    if (reactantMatchOnce_[p]) {
                        if (perm[p] != p) fixesCenter = false;
                        continue;
                    }
                    for (const auto& [m, s] : reactants_[p].rxnCenterSites) {
                        const Ref orig{static_cast<std::uint8_t>(p), m, s};
                        if (mapRef(orig) != orig) {
                            fixesCenter = false;
                            break;
                        }
                    }
                }
                if (fixesCenter) ++stabCount;
            };

            if (nR == 1) {
                for (const auto& iso0 : isos[0][perm[0]]) {
                    checkAssignment({&iso0});
                }
            } else {
                for (const auto& iso0 : isos[0][perm[0]]) {
                    for (const auto& iso1 : isos[1][perm[1]]) {
                        checkAssignment({&iso0, &iso1});
                    }
                }
            }
            if (permHasAut) {
                ++validPatPerms;
                if (nR == 2 && perm[0] == 1 && perm[1] == 0) {
                    // Confirm exact identity-style correspondence between pattern 0 and 1
                    // (same rxnCenterSites and same molecule/site ordering) so embeddings of
                    // pattern 0 can be reused directly for pattern 1 in the half-loop.
                    if (reactants_[0].mols.size() == reactants_[1].mols.size() &&
                        reactants_[0].rxnCenterSites == reactants_[1].rxnCenterSites) {
                        bool sameOrder = true;
                        for (std::size_t m = 0; m < reactants_[0].mols.size() && sameOrder; ++m) {
                            const auto& ma = reactants_[0].mols[m];
                            const auto& mb = reactants_[1].mols[m];
                            if (ma.typeId != mb.typeId || ma.compId != mb.compId ||
                                ma.requireAnyBond != mb.requireAnyBond ||
                                ma.sites.size() != mb.sites.size()) {
                                sameOrder = false;
                                break;
                            }
                            for (std::size_t s = 0; s < ma.sites.size(); ++s) {
                                if (!patSiteConstraintEqual(ma.sites[s], mb.sites[s]) ||
                                    ma.sites[s].exactPartners != mb.sites[s].exactPartners) {
                                    sameOrder = false;
                                    break;
                                }
                            }
                        }
                        if (sameOrder) outReactantsSymmetric = true;
                    }
                }
            }
        }

        if (allMatchOnce) {
            return 1.0 / static_cast<double>(std::max<std::size_t>(1, validPatPerms));
        }
        if (autCount == 0 || stabCount == 0) return std::nullopt;
        return static_cast<double>(stabCount) / static_cast<double>(autCount);
    }
};

} // namespace bng::engine
