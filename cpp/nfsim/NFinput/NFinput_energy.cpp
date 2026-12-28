/*
 * NFinput_energy.cpp
 *
 * Integration between the energy rule expansion engine and NFsim's
 * input pipelines (XML, AST, Compiled).
 */

#include "../NFcore/NFcore.hh"
#include "../NFcore/compartment.hh"
#include "../NFcore/energyPattern.hh"
#include "../NFfunction/NFfunction.hh"
#include "../NFreactions/reactions/reaction.hh"
#include "NFinput.hh"
#include "NFinput_energy.hh"
#include "TinyXML/tinyxml.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#include <iostream>
#include <cmath>

#include "compile/energy/BarrierTable.hpp"
#include "compile/energy/DrivenEnergy.hpp"

using namespace std;
using namespace NFcore;


namespace NFinput {

double evaluateEnergyExpression(const string &expression,
                                map<string, double> &parameters)
{
    mu::Parser parser;
    for (auto &parameter : parameters)
        parser.DefineVar(parameter.first, &parameter.second);
    double value;
    try {
        parser.SetExpr(expression);
        value = parser.Eval();
    } catch (const mu::Parser::exception_type &error) {
        throw std::runtime_error(error.GetMsg());
    }
    if (!std::isfinite(value))
        throw std::runtime_error("energy expression is not finite");
    return value;
}

namespace {

// Check whether an expanded variant's constraints are compatible with all
// rule-level site constraints and compartments (ETH-07 / L2-08-02).
// Determine whether `ruleContext.reactantCompartments` statically fixes the
// complex's species compartment relative to `targetSpComp`.
// Returns: 1 = statically matches, 0 = statically mismatches, -1 = undetermined.
int staticSpeciesCompartmentMatch(
    const ArrheniusRuleContext &ruleContext,
    Compartment *targetSpComp,
    bool isBindingRule)
{
    if (targetSpComp == nullptr) return -1;
    Compartment *c0 = ruleContext.reactantCompartments[0];
    Compartment *c1 = isBindingRule ? ruleContext.reactantCompartments[1] : nullptr;

    if (targetSpComp->getSpatialDimensions() == 2) {
        if (!isBindingRule) {
            if (c0 == nullptr) return -1;
            return (c0 == targetSpComp) ? 1 : 0;
        }
        if (c0 == targetSpComp) {
            if (c1 == nullptr || c1 == targetSpComp || targetSpComp->adjacent(c1)) return 1;
            return 0;
        }
        if (c1 == targetSpComp) {
            if (c0 == nullptr || c0 == targetSpComp || targetSpComp->adjacent(c0)) return 1;
            return 0;
        }
        if ((c0 != nullptr && c0->getSpatialDimensions() == 2) ||
            (c1 != nullptr && c1->getSpatialDimensions() == 2)) {
            return 0;
        }
        if (c0 != nullptr && c1 != nullptr &&
            !targetSpComp->adjacent(c0) && !targetSpComp->adjacent(c1)) {
            return 0;
        }
        return -1;
    }

    if (!isBindingRule) {
        if (c0 == nullptr) return -1;
        return (c0 == targetSpComp) ? 1 : 0;
    }
    if ((c0 != nullptr && c0 != targetSpComp) ||
        (c1 != nullptr && c1 != targetSpComp)) {
        return 0;
    }
    if (c0 == targetSpComp && c1 == targetSpComp) {
        return 1;
    }
    return -1;
}

// Find the unique sibling component name in the same equivalence class as
// `runtimeSite` on `mt` (returns "" if not bivalent symmetric).
std::string uniqueSymmetricSiblingName(MoleculeType *mt, const std::string &runtimeSite) {
    if (mt == nullptr || runtimeSite.empty()) return "";
    try {
        const int cIdx = mt->getCompIndexFromName(runtimeSite);
        if (!mt->isEquivalentComponent(cIdx)) return "";
        const int eqClass = mt->getEquivalenceClassNumber(cIdx);
        std::string sibling;
        int count = 0;
        for (int i = 0; i < mt->getNumOfComponents(); ++i) {
            if (i != cIdx && mt->isEquivalentComponent(i) &&
                mt->getEquivalenceClassNumber(i) == eqClass) {
                sibling = mt->getComponentName(i);
                ++count;
            }
        }
        return (count == 1) ? sibling : "";
    } catch (...) {
        return "";
    }
}

bool variantCompatibleWithRuleContext(
    const ExpandedRuleInfo &rule,
    const ArrheniusRuleContext &ruleContext,
    System *s,
    bool isBindingRule,
    const std::function<std::string(int, const std::string&, bool)> &mapCompName)
{
    for (const auto &cc : rule.constraints) {
        if (cc.kind == ContextCondition::Kind::SpeciesCompartment) {
            Compartment *spComp = s ? s->getCompartment(cc.stateValue) : nullptr;
            const int match = staticSpeciesCompartmentMatch(ruleContext, spComp, isBindingRule);
            if (match == 1 && !cc.mustBeBound) return false;
            if (match == 0 && cc.mustBeBound) return false;
            continue;
        }
        if (cc.kind == ContextCondition::Kind::Compartment) {
            if (cc.reactantIdx >= 0 && cc.reactantIdx < 2) {
                Compartment *ruleComp = ruleContext.reactantCompartments[cc.reactantIdx];
                if (ruleComp != nullptr) {
                    const bool same = (ruleComp->getId() == cc.stateValue);
                    if (cc.mustBeBound && !same) return false;
                    if (!cc.mustBeBound && same) return false;
                }
            }
            continue;
        }
    }
    for (const auto &rc : ruleContext.siteConstraints) {
        for (const auto &cc : rule.constraints) {
            if (cc.kind == ContextCondition::Kind::Compartment ||
                cc.kind == ContextCondition::Kind::SpeciesCompartment) continue;
            if (cc.reactantIdx != rc.reactantIdx) continue;
            const std::string mappedComp = mapCompName(cc.reactantIdx, cc.compName, cc.isCenterSite);
            if (mappedComp != rc.compName) continue;

            if (!rc.stateName.empty() && cc.kind == ContextCondition::Kind::State) {
                if (cc.mustBeBound && cc.stateValue != rc.stateName) return false;
                if (!cc.mustBeBound && cc.stateValue == rc.stateName) return false;
            }
            if (rc.requireEmpty) {
                if (cc.kind == ContextCondition::Kind::Bond && cc.mustBeBound) return false;
                if (cc.kind == ContextCondition::Kind::Unbound && !cc.mustBeBound) return false;
            }
            if (rc.requireBound) {
                if (cc.kind == ContextCondition::Kind::Bond && !cc.mustBeBound && cc.partnerType.empty())
                    return false;
                if (cc.kind == ContextCondition::Kind::Unbound && cc.mustBeBound)
                    return false;
            }
            if (!rc.partnerType.empty()) {
                if (cc.kind == ContextCondition::Kind::Unbound && cc.mustBeBound) return false;
                if (cc.kind == ContextCondition::Kind::Bond) {
                    if (cc.partnerType.empty()) {
                        if (!cc.mustBeBound) return false;
                    } else if (cc.mustBeBound) {
                        if (cc.partnerType != rc.partnerType || cc.partnerComp != rc.partnerComp)
                            return false;
                        if (!cc.partnerCompartment.empty() && !rc.partnerCompartment.empty() &&
                            cc.partnerCompartment != rc.partnerCompartment)
                            return false;
                        for (const auto &psR : rc.partnerStates) {
                            for (const auto &psC : cc.partnerStates) {
                                if (psR.first == psC.first && psR.second != psC.second)
                                    return false;
                            }
                        }
                    } else {
                        if (cc.partnerType == rc.partnerType && cc.partnerComp == rc.partnerComp) {
                            const bool compGuaranteed = cc.partnerCompartment.empty() ||
                                cc.partnerCompartment == rc.partnerCompartment;
                            bool statesSubset = true;
                            for (const auto &psC : cc.partnerStates) {
                                bool found = false;
                                for (const auto &psR : rc.partnerStates) {
                                    if (psR == psC) { found = true; break; }
                                }
                                if (!found) { statesSubset = false; break; }
                            }
                            if (compGuaranteed && statesSubset) return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}

// Helper: bind a concrete site on `target` to `partnerTM` on `partnerComp`,
// registering a symmetric component constraint on `partnerTM` first when
// `partnerComp` is an equivalence-class name on `partnerMT`.
void bindConcreteSiteToPartner(
    TemplateMolecule *target,
    const string &compName,
    TemplateMolecule *partnerTM,
    const string &partnerComp,
    int &symUidCounter)
{
    MoleculeType *partnerMT = partnerTM->getMoleculeType();
    if (partnerMT->isEquivalentComponent(partnerComp)) {
        string symUid = "ep_partner_" + NFutil::toString(symUidCounter++);
        partnerTM->addSymCompConstraint(
            partnerComp, symUid, TemplateMolecule::OCCUPIED, TemplateMolecule::NO_CONSTRAINT);
        TemplateMolecule::bind(target, compName, "", partnerTM, partnerComp, symUid);
    } else {
        TemplateMolecule::bind(target, compName, "", partnerTM, partnerComp, "");
    }
}

// Apply energy-pattern context constraints AND rule-level site constraints to
// reactant template(s) t0 (and optional t1 for binding).
// Throws or returns false on invalid component/partner lookup.
bool applyConstraintsToTemplates(
    const ExpandedRuleInfo &rule,
    const ArrheniusRuleContext &ruleContext,
    TemplateMolecule *t0,
    TemplateMolecule *t1,
    System *s,
    const std::function<std::string(int, const std::string&, bool)> &mapCompName)
{
    auto targetFor = [&](int rIdx) -> TemplateMolecule* {
        return (rIdx == 0) ? t0 : t1;
    };

    std::set<std::pair<int, std::string>> appliedEmpty;
    std::set<std::pair<int, std::string>> appliedBound;
    std::set<std::pair<int, std::string>> appliedExactState;
    std::map<std::pair<int, std::string>, TemplateMolecule*> boundPartners;
    std::map<std::pair<int, std::string>, std::set<std::pair<std::string, std::string>>> boundPartnerAppliedStates;
    std::map<std::pair<int, std::string>, std::set<std::string>> boundPartnerAppliedEmpty;
    int symUidCounter = 0;

    for (const auto &cc : rule.constraints) {
        if (cc.kind == ContextCondition::Kind::SpeciesCompartment) {
            Compartment *spComp = s->getCompartment(cc.stateValue);
            if (spComp == nullptr) return false;
            const bool isBindingRule = (t1 != nullptr);
            const int match = staticSpeciesCompartmentMatch(ruleContext, spComp, isBindingRule);
            if ((cc.mustBeBound && match == 1) || (!cc.mustBeBound && match == 0)) {
                continue;
            }
            if ((cc.mustBeBound && match == 0) || (!cc.mustBeBound && match == 1)) {
                return false;
            }
            if (!isBindingRule) {
                if (cc.mustBeBound) {
                    if (t0->getCompartment() != nullptr && t0->getCompartment() != spComp) return false;
                    t0->setCompartment(spComp);
                } else {
                    if (t0->getCompartment() == spComp) return false;
                    t0->addExcludedCompartment(spComp);
                }
                continue;
            }
            if (spComp->getSpatialDimensions() == 3) {
                if (cc.mustBeBound) {
                    if ((t0->getCompartment() != nullptr && t0->getCompartment() != spComp) ||
                        (t1->getCompartment() != nullptr && t1->getCompartment() != spComp)) return false;
                    t0->setCompartment(spComp);
                    t1->setCompartment(spComp);
                    continue;
                }
                if (t0->getCompartment() == spComp && t1->getCompartment() == spComp) return false;
                if (t0->getCompartment() == spComp) {
                    t1->addExcludedCompartment(spComp);
                    continue;
                }
                if (t1->getCompartment() == spComp) {
                    t0->addExcludedCompartment(spComp);
                    continue;
                }
                return false;
            }
            if (t0->getCompartment() != nullptr && t1->getCompartment() == nullptr &&
                spComp->adjacent(t0->getCompartment())) {
                if (cc.mustBeBound) t1->setCompartment(spComp);
                else t1->addExcludedCompartment(spComp);
                continue;
            }
            if (t1->getCompartment() != nullptr && t0->getCompartment() == nullptr &&
                spComp->adjacent(t1->getCompartment())) {
                if (cc.mustBeBound) t0->setCompartment(spComp);
                else t0->addExcludedCompartment(spComp);
                continue;
            }
            return false;
        }
        TemplateMolecule *target = targetFor(cc.reactantIdx);
        if (target == nullptr) return false;
        if (cc.kind == ContextCondition::Kind::Compartment) {
            Compartment *comp = s->getCompartment(cc.stateValue);
            if (comp == nullptr) return false;
            if (cc.mustBeBound) {
                if (target->getCompartment() != nullptr && target->getCompartment() != comp) {
                    return false;
                }
                target->setCompartment(comp);
            } else {
                if (target->getCompartment() == comp) return false;
                target->addExcludedCompartment(comp);
            }
            continue;
        }
        const std::string compName = mapCompName(cc.reactantIdx, cc.compName, cc.isCenterSite);
        if (target->getMoleculeType()->isEquivalentComponent(compName)) return false;
        const auto siteKey = std::make_pair(cc.reactantIdx, compName);

        if (cc.kind == ContextCondition::Kind::State) {
            if (cc.mustBeBound) {
                if (appliedExactState.insert(siteKey).second) {
                    target->addComponentConstraint(compName, cc.stateValue);
                }
            } else {
                target->addComponentExclusion(compName, cc.stateValue);
            }
        } else if (cc.kind == ContextCondition::Kind::Unbound) {
            if (cc.mustBeBound) {
                if (appliedEmpty.insert(siteKey).second) {
                    target->addEmptyComponent(compName);
                }
            } else {
                if (boundPartners.count(siteKey) == 0 && appliedBound.insert(siteKey).second) {
                    target->addBoundComponent(compName);
                }
            }
        } else {
            // Kind::Bond
            if (cc.mustBeBound) {
                if (cc.partnerType.empty()) {
                    if (boundPartners.count(siteKey) == 0 && appliedBound.insert(siteKey).second) {
                        target->addBoundComponent(compName);
                    }
                } else {
                    MoleculeType *partnerMT = s->getMoleculeTypeByName(cc.partnerType);
                    if (partnerMT == nullptr) return false;
                    TemplateMolecule *partnerTM = nullptr;
                    auto pIt = boundPartners.find(siteKey);
                    if (pIt == boundPartners.end()) {
                        partnerTM = new TemplateMolecule(partnerMT);
                        boundPartners.emplace(siteKey, partnerTM);
                        bindConcreteSiteToPartner(target, compName, partnerTM, cc.partnerComp, symUidCounter);
                    } else {
                        partnerTM = pIt->second;
                    }
                    if (!cc.partnerCompartment.empty()) {
                        Compartment *partnerComp = s->getCompartment(cc.partnerCompartment);
                        if (partnerComp == nullptr) return false;
                        if (partnerTM->getCompartment() != nullptr &&
                            partnerTM->getCompartment() != partnerComp) {
                            return false;
                        }
                        partnerTM->setCompartment(partnerComp);
                    }
                    auto &pStates = boundPartnerAppliedStates[siteKey];
                    for (const auto &ps : cc.partnerStates) {
                        if (partnerMT->isEquivalentComponent(ps.first)) {
                            return false;
                        }
                        if (pStates.insert(ps).second) {
                            partnerTM->addComponentConstraint(ps.first, ps.second);
                        }
                    }
                    auto &pEmpty = boundPartnerAppliedEmpty[siteKey];
                    for (const auto &ec : cc.partnerEmptyComps) {
                        if (partnerMT->isEquivalentComponent(ec)) return false;
                        if (pEmpty.insert(ec).second) {
                            partnerTM->addEmptyComponent(ec);
                        }
                    }
                }
            } else {
                if (cc.partnerType.empty()) {
                    if (appliedEmpty.insert(siteKey).second) {
                        target->addEmptyComponent(compName);
                    }
                } else {
                    MoleculeType *partnerMT = s->getMoleculeTypeByName(cc.partnerType);
                    if (partnerMT == nullptr) return false;
                    for (const auto &ps : cc.partnerStates) {
                        if (partnerMT->isEquivalentComponent(ps.first)) {
                            return false;
                        }
                    }
                    Compartment *partnerComp = cc.partnerCompartment.empty()
                        ? nullptr : s->getCompartment(cc.partnerCompartment);
                    if (!cc.partnerCompartment.empty() && partnerComp == nullptr) return false;
                    target->addBondExclusion(compName, partnerMT, cc.partnerComp, cc.partnerStates, partnerComp, cc.partnerEmptyComps);
                }
            }
        }
    }

    // Apply rule-level site constraints (ETH-07), avoiding duplicates with already-applied constraints
    for (const auto &rc : ruleContext.siteConstraints) {
        TemplateMolecule *target = targetFor(rc.reactantIdx);
        if (target == nullptr) return false;
        if (target->getMoleculeType()->isEquivalentComponent(rc.compName)) return false;
        if (rc.requireEmpty && (rc.requireBound || !rc.partnerType.empty())) return false;
        const auto siteKey = std::make_pair(rc.reactantIdx, rc.compName);

        if (!rc.stateName.empty() && appliedExactState.insert(siteKey).second) {
            target->addComponentConstraint(rc.compName, rc.stateName);
        }
        if (rc.requireEmpty && appliedEmpty.insert(siteKey).second) {
            target->addEmptyComponent(rc.compName);
        }
        if (!rc.partnerType.empty()) {
            MoleculeType *partnerMT = s->getMoleculeTypeByName(rc.partnerType);
            if (partnerMT == nullptr) return false;
            TemplateMolecule *partnerTM = nullptr;
            auto pIt = boundPartners.find(siteKey);
            if (pIt == boundPartners.end()) {
                partnerTM = new TemplateMolecule(partnerMT);
                boundPartners.emplace(siteKey, partnerTM);
                bindConcreteSiteToPartner(target, rc.compName, partnerTM, rc.partnerComp, symUidCounter);
            } else {
                partnerTM = pIt->second;
            }
            if (!rc.partnerCompartment.empty()) {
                Compartment *partnerComp = s->getCompartment(rc.partnerCompartment);
                if (partnerComp == nullptr) return false;
                if (partnerTM->getCompartment() != nullptr &&
                    partnerTM->getCompartment() != partnerComp) {
                    return false;
                }
                partnerTM->setCompartment(partnerComp);
            }
            auto &pStates = boundPartnerAppliedStates[siteKey];
            for (const auto &ps : rc.partnerStates) {
                if (partnerMT->isEquivalentComponent(ps.first)) {
                    return false;
                }
                if (pStates.insert(ps).second) {
                    partnerTM->addComponentConstraint(ps.first, ps.second);
                }
            }
        } else if (rc.requireBound && boundPartners.count(siteKey) == 0 &&
                   appliedBound.insert(siteKey).second) {
            target->addBoundComponent(rc.compName);
        }
    }

    return true;
}

void attachLiveArrheniusRateExpression(
    BasicRxnClass *reaction,
    System *s,
    bool isForward,
    double staticPhi,
    double staticEa0,
    double staticBarrier,
    double staticWork,
    double rt,
    const std::vector<std::pair<int, double>> &contribs,
    const ArrheniusRuleContext &ruleContext,
    std::function<double(EnergyFunction*)> barrierLookupFn = {})
{
    const bool hasLiveBarrier =
        barrierLookupFn && s != nullptr && s->getEnergyFunction() != nullptr &&
        s->getEnergyFunction()->hasBarriers();
    if (!ruleContext.phiExpr && !ruleContext.ea0Expr &&
        !ruleContext.drivingWorkExpr && contribs.empty() && !hasLiveBarrier) {
        return;
    }
    auto phiFn = ruleContext.phiExpr;
    auto ea0Fn = ruleContext.ea0Expr;
    auto workFn = ruleContext.drivingWorkExpr;
    reaction->setBaseRateExpression(
        [s, isForward, staticPhi, staticEa0, staticBarrier, staticWork, rt,
         contribs, phiFn, ea0Fn, workFn, barrierLookupFn]() -> double {
            const double curPhi = phiFn ? phiFn() : staticPhi;
            const double curEa0 = ea0Fn ? ea0Fn() : staticEa0;
            const double curWork = workFn ? workFn() : staticWork;
            double curDeltaG = 0.0;
            double curBarrier = staticBarrier;
            EnergyFunction *curEf = s->getEnergyFunction();
            if (curEf != nullptr) {
                for (const auto &entry : contribs) {
                    if (entry.first >= 0 && entry.first < curEf->getNumPatterns()) {
                        curDeltaG += entry.second * curEf->getPattern(entry.first).energyValue;
                    }
                }
                if (barrierLookupFn) {
                    curBarrier = barrierLookupFn(curEf);
                }
            }
            return bng::compile::energy::drivenArrheniusRate(
                curEa0, curBarrier, curDeltaG, curWork, curPhi, rt, isForward);
        });
}

} // namespace

/*
 * Parse <ListOfEnergyPatterns> from the XML model element.
 */
void addSymmetricExpandedEnergyPattern(
    EnergyFunction *ef,
    const EnergyPatternInfo &baseInfo,
    System *s)
{
    if (!ef) return;
    if (!s) {
        ef->addEnergyPattern(baseInfo);
        return;
    }

    struct SiteSlotChoices {
        std::size_t molIdx = 0;
        std::size_t compIdx = 0;
        std::vector<std::string> choices;
    };
    std::vector<SiteSlotChoices> siteChoices;
    bool hasAnyMultiSlot = false;

    for (std::size_t mi = 0; mi < baseInfo.molecules.size(); ++mi) {
        const auto &mol = baseInfo.molecules[mi];
        MoleculeType *mt = s->getMoleculeTypeByName(mol.typeName);
        for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
            const auto &comp = mol.components[ci];
            std::vector<std::string> choices;
            if (mt != nullptr) {
                std::string eqClassName;
                if (mt->isEquivalentComponent(comp.name)) {
                    eqClassName = comp.name;
                } else {
                    try {
                        const int idx = mt->getCompIndexFromName(comp.name);
                        if (idx >= 0 && mt->isEquivalentComponent(idx)) {
                            eqClassName = mt->getEquivalenceClassComponentNameFromComponentIndex(idx);
                        }
                    } catch (...) {
                    }
                }
                if (!eqClassName.empty()) {
                    int *eqIndices = nullptr;
                    int eqCount = 0;
                    mt->getEquivalencyClass(eqIndices, eqCount, eqClassName);
                    if (eqIndices != nullptr && eqCount > 0) {
                        choices.reserve(static_cast<std::size_t>(eqCount));
                        for (int k = 0; k < eqCount; ++k) {
                            choices.push_back(mt->getComponentName(eqIndices[k]));
                        }
                    }
                }
            }
            if (choices.empty()) choices.push_back(comp.name);
            if (choices.size() > 1) hasAnyMultiSlot = true;
            siteChoices.push_back(SiteSlotChoices{mi, ci, std::move(choices)});
        }
    }

    if (!hasAnyMultiSlot) {
        ef->addEnergyPattern(baseInfo);
        return;
    }

    // Build canonical signature for deduplicating automorphism-equivalent
    // concrete slot assignments (e.g. P(s1!1,s2!2).L.L == P(s2!1,s1!2).L.L).
    auto makeCanonicalSignature = [](const EnergyPatternInfo &ep) -> std::string {
        std::vector<std::string> molSigs;
        molSigs.reserve(ep.molecules.size());
        for (std::size_t mi = 0; mi < ep.molecules.size(); ++mi) {
            const auto &mol = ep.molecules[mi];
            std::vector<std::string> compSigs;
            compSigs.reserve(mol.components.size());
            for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
                const auto &c = mol.components[ci];
                std::string sig = c.name + "~" + c.stateConstraint + ":" +
                    (c.isBound ? "B" : "0") + (c.isWildcardBound ? "W" : "0") +
                    (c.isUnbound ? "U" : "0");
                for (const auto &bond : ep.bonds) {
                    if (bond.mol1 == static_cast<int>(mi) && bond.comp1 == static_cast<int>(ci) &&
                        bond.mol2 >= 0 && static_cast<std::size_t>(bond.mol2) < ep.molecules.size()) {
                        const auto &pm = ep.molecules[static_cast<std::size_t>(bond.mol2)];
                        sig += "->" + pm.typeName + "@" + pm.compartment + "." +
                               pm.components[static_cast<std::size_t>(bond.comp2)].name +
                               "~" + pm.components[static_cast<std::size_t>(bond.comp2)].stateConstraint;
                    } else if (bond.mol2 == static_cast<int>(mi) && bond.comp2 == static_cast<int>(ci) &&
                               bond.mol1 >= 0 && static_cast<std::size_t>(bond.mol1) < ep.molecules.size()) {
                        const auto &pm = ep.molecules[static_cast<std::size_t>(bond.mol1)];
                        sig += "->" + pm.typeName + "@" + pm.compartment + "." +
                               pm.components[static_cast<std::size_t>(bond.comp1)].name +
                               "~" + pm.components[static_cast<std::size_t>(bond.comp1)].stateConstraint;
                    }
                }
                compSigs.push_back(std::move(sig));
            }
            std::sort(compSigs.begin(), compSigs.end());
            std::string ms = mol.typeName + "@" + mol.compartment + "(";
            for (const auto &cs : compSigs) ms += cs + ";";
            ms += ")";
            molSigs.push_back(std::move(ms));
        }
        std::sort(molSigs.begin(), molSigs.end());
        std::string out = ep.speciesCompartment + "|";
        for (const auto &ms : molSigs) out += ms + ".";
        return out;
    };

    std::vector<EnergyPatternInfo> expanded;
    std::set<std::string> seenSignatures;
    std::vector<std::set<std::string>> usedSlotsPerMol(baseInfo.molecules.size());
    EnergyPatternInfo working = baseInfo;
    constexpr std::size_t kMaxSymmetricPatternExpansions = 256;

    std::function<void(std::size_t)> dfs = [&](std::size_t depth) {
        if (expanded.size() > kMaxSymmetricPatternExpansions) {
            throw std::runtime_error(
                "NFcore energy pattern '" + baseInfo.id +
                "' symmetric-site expansion exceeds limit of " +
                std::to_string(kMaxSymmetricPatternExpansions) +
                "; use method=>'nfnext' or network generation");
        }
        if (depth == siteChoices.size()) {
            const std::string sig = makeCanonicalSignature(working);
            if (seenSignatures.insert(sig).second) {
                expanded.push_back(working);
            }
            return;
        }
        const auto &sc = siteChoices[depth];
        auto &used = usedSlotsPerMol[sc.molIdx];
        for (const auto &slotName : sc.choices) {
            if (!used.insert(slotName).second) continue;
            working.molecules[sc.molIdx].components[sc.compIdx].name = slotName;
            dfs(depth + 1);
            used.erase(slotName);
        }
    };
    dfs(0);

    for (std::size_t idx = 0; idx < expanded.size(); ++idx) {
        if (expanded.size() > 1) {
            expanded[idx].id = baseInfo.id + "_sym" + std::to_string(idx + 1);
        }
        ef->addEnergyPattern(expanded[idx]);
    }
}

static void collectSitesThatCanBind(
    TiXmlElement *el,
    const string &molName,
    map<string, pair<string, string> > &siteById,
    set<string> &bondSiteIds,
    set<pair<string, string> > &canBind)
{
    for (TiXmlElement *c = el->FirstChildElement(); c != 0; c = c->NextSiblingElement()) {
        const string tag = c->Value() ? c->Value() : "";
        string childMol = molName;
        if (tag == "Molecule") childMol = c->Attribute("name") ? c->Attribute("name") : "";
        if (tag == "Component" && !molName.empty() && c->Attribute("name")) {
            const pair<string, string> site(molName, c->Attribute("name"));
            if (c->Attribute("id")) siteById[c->Attribute("id")] = site;
            const string numBonds = c->Attribute("numberOfBonds") ? c->Attribute("numberOfBonds") : "";
            if (!numBonds.empty() && numBonds != "0" && numBonds != "?") canBind.insert(site);
        }
        if (tag == "Bond" || tag == "AddBond" || tag == "DeleteBond") {
            if (c->Attribute("site1")) bondSiteIds.insert(c->Attribute("site1"));
            if (c->Attribute("site2")) bondSiteIds.insert(c->Attribute("site2"));
        }
        collectSitesThatCanBind(c, childMol, siteById, bondSiteIds, canBind);
    }
}

set<pair<string, string> > sitesThatCanBind(TiXmlElement *pModel)
{
    map<string, pair<string, string> > siteById;
    set<string> bondSiteIds;
    set<pair<string, string> > canBind;
    if (pModel) collectSitesThatCanBind(pModel, "", siteById, bondSiteIds, canBind);
    for (const auto &id : bondSiteIds) {
        auto found = siteById.find(id);
        if (found != siteById.end()) canBind.insert(found->second);
    }
    return canBind;
}

bool parseEnergyPatterns(
    TiXmlElement *pModel,
    System *s,
    map<string, double> &parameter,
    bool verbose)
{
    TiXmlElement *pList = pModel->FirstChildElement("ListOfEnergyPatterns");
    TiXmlElement *pBarrierList = pModel->FirstChildElement("ListOfBarrierPatterns");
    if (!pList && !pBarrierList) {
        return true;
    }

    if (verbose) cout << "\n\tReading list of Energy Patterns..." << endl;

    double phi = 0.5;
    const double RT = 1.0;

    if (parameter.find("phi") != parameter.end())
        phi = parameter.find("phi")->second;
    EnergyFunction *ef = new EnergyFunction(phi, RT);
    const set<pair<string, string> > canBind = sitesThatCanBind(pModel);

    TiXmlElement *pEP = pList ? pList->FirstChildElement("EnergyPattern") : 0;
    for (; pEP != 0; pEP = pEP->NextSiblingElement("EnergyPattern"))
    {
        if (!pEP->Attribute("id") || !pEP->Attribute("expression")) {
            cerr << "Error: EnergyPattern missing 'id' or 'expression'." << endl;
            delete ef;
            return false;
        }

        string epId = pEP->Attribute("id");
        string epExpr = pEP->Attribute("expression");

        double energyVal = 0.0;
        try { energyVal = evaluateEnergyExpression(epExpr, parameter); }
        catch (const std::exception &error) {
            cerr << "Error: cannot evaluate energy expression '" << epExpr
                 << "' for pattern " << epId << ": " << error.what() << endl;
            delete ef;
            return false;
        }

        EnergyPatternInfo epInfo;
        epInfo.id = epId;
        epInfo.energyValue = energyVal;
        epInfo.energyEvaluator = [epExpr](const std::map<std::string, double> &params) -> double {
            std::map<std::string, double> mutableParams = params;
            return evaluateEnergyExpression(epExpr, mutableParams);
        };

        TiXmlElement *pPattern = pEP->FirstChildElement("Pattern");
        const string patternComp = (pPattern && pPattern->Attribute("compartment"))
            ? pPattern->Attribute("compartment") : "";
        epInfo.speciesCompartment = patternComp;
        TiXmlElement *pListOfMols = pPattern ? pPattern->FirstChildElement("ListOfMolecules") : pEP->FirstChildElement("ListOfMolecules");
        if (!pListOfMols) {
            cerr << "Error: EnergyPattern " << epId << " has no ListOfMolecules." << endl;
            delete ef;
            return false;
        }

        map<string, pair<int,int>> compIdMap;
        TiXmlElement *pMol;
        for (pMol = pListOfMols->FirstChildElement("Molecule"); pMol != 0; pMol = pMol->NextSiblingElement("Molecule"))
        {
            EpMolecule mol;
            mol.xmlId = pMol->Attribute("id") ? pMol->Attribute("id") : "";
            mol.typeName = pMol->Attribute("name") ? pMol->Attribute("name") : "";
            mol.compartment = pMol->Attribute("compartment")
                ? pMol->Attribute("compartment") : "";
            int molIdx = (int)epInfo.molecules.size();

            TiXmlElement *pListOfComps = pMol->FirstChildElement("ListOfComponents");
            if (pListOfComps) {
                TiXmlElement *pComp;
                for (pComp = pListOfComps->FirstChildElement("Component"); pComp != 0; pComp = pComp->NextSiblingElement("Component"))
                {
                    EpMolecule::CompInfo ci;
                    ci.name = pComp->Attribute("name") ? pComp->Attribute("name") : "";
                    string compId = pComp->Attribute("id") ? pComp->Attribute("id") : "";
                    string numBonds = pComp->Attribute("numberOfBonds") ? pComp->Attribute("numberOfBonds") : "0";
                    ci.isWildcardBound = (numBonds == "+");
                    ci.isUnbound = (numBonds == "0");
                    ci.isBound = (numBonds != "0" && numBonds != "" && numBonds != "?");
                    ci.bondPartnerId = "";

                    if (pComp->Attribute("state")) ci.stateConstraint = pComp->Attribute("state");

                    int compIdx = (int)mol.components.size();
                    compIdMap[compId] = make_pair(molIdx, compIdx);
                    mol.components.push_back(ci);
                }
            }
            epInfo.molecules.push_back(mol);
        }

        TiXmlElement *pListOfBonds = pPattern ? pPattern->FirstChildElement("ListOfBonds") : pEP->FirstChildElement("ListOfBonds");
        if (pListOfBonds) {
            TiXmlElement *pBond;
            for (pBond = pListOfBonds->FirstChildElement("Bond"); pBond != 0; pBond = pBond->NextSiblingElement("Bond"))
            {
                string site1 = pBond->Attribute("site1") ? pBond->Attribute("site1") : "";
                string site2 = pBond->Attribute("site2") ? pBond->Attribute("site2") : "";
                if (compIdMap.count(site1) && compIdMap.count(site2)) {
                    EnergyPatternInfo::Bond bond;
                    bond.mol1 = compIdMap[site1].first; bond.comp1 = compIdMap[site1].second;
                    bond.mol2 = compIdMap[site2].first; bond.comp2 = compIdMap[site2].second;
                    epInfo.bonds.push_back(bond);
                    epInfo.molecules[bond.mol1].components[bond.comp1].bondPartnerId = epInfo.molecules[bond.mol2].xmlId;
                    epInfo.molecules[bond.mol2].components[bond.comp2].bondPartnerId = epInfo.molecules[bond.mol1].xmlId;
                    epInfo.molecules[bond.mol1].components[bond.comp1].isBound = true;
                    epInfo.molecules[bond.mol2].components[bond.comp2].isBound = true;
                    epInfo.molecules[bond.mol1].components[bond.comp1].isWildcardBound = false;
                    epInfo.molecules[bond.mol2].components[bond.comp2].isWildcardBound = false;
                    epInfo.molecules[bond.mol1].components[bond.comp1].isUnbound = false;
                    epInfo.molecules[bond.mol2].components[bond.comp2].isUnbound = false;
                }
            }
        }
        // bngsim: "free" on a site nothing can bind always holds; drop it, so
        // that a state written on such a site (y~P, which BioNetGen writes as
        // free) next to the reaction center asks for the state alone.
        for (auto &mol : epInfo.molecules) {
            for (auto &comp : mol.components) {
                if (comp.isUnbound && canBind.count(make_pair(mol.typeName, comp.name)) == 0) {
                    comp.isUnbound = false;
                }
            }
        }
        addSymmetricExpandedEnergyPattern(ef, epInfo, s);
    }

    if (pBarrierList) {
        if (!bng::compile::energy::generalEnergyEnabled()) {
            cerr << "Error: model declares barrier patterns but "
                 << bng::compile::energy::generalEnergyGateName()
                 << " is not set." << endl;
            delete ef;
            return false;
        }
        bng::compile::energy::BarrierTable barrierTable;
        std::vector<EnergyFunction::BarrierEntry> barrierEntries;
        TiXmlElement *pBP;
        int barrierIndex = 0;
        for (pBP = pBarrierList->FirstChildElement("BarrierPattern"); pBP != 0;
             pBP = pBP->NextSiblingElement("BarrierPattern")) {
            ++barrierIndex;
            const string label = pBP->Attribute("id")
                                     ? pBP->Attribute("id")
                                     : "barrier_" + NFutil::toString(barrierIndex);
            if (!pBP->Attribute("expression") || !pBP->Attribute("reactionCenter")) {
                cerr << "Error: BarrierPattern " << label
                     << " missing 'expression' or 'reactionCenter'." << endl;
                delete ef;
                return false;
            }

            const string expressionText = pBP->Attribute("expression");
            double barrierValue = 0.0;
            try { barrierValue = evaluateEnergyExpression(expressionText, parameter); }
            catch (const std::exception &error) {
                cerr << "Error: cannot resolve barrier energy '" << expressionText
                     << "' for BarrierPattern " << label << ": " << error.what() << endl;
                delete ef;
                return false;
            }

            bng::compile::energy::ReactionCenterKey key;
            if (!bng::compile::energy::ReactionCenterKey::parse(
                    pBP->Attribute("reactionCenter"), key)) {
                cerr << "Error: BarrierPattern " << label
                     << " has an unreadable reactionCenter '"
                     << pBP->Attribute("reactionCenter") << "'" << endl;
                delete ef;
                return false;
            }

            string diagnostic;
            if (!barrierTable.add(key, barrierValue, label, diagnostic)) {
                cerr << "Error: " << diagnostic << endl;
                delete ef;
                return false;
            }
            EnergyFunction::BarrierEntry entry;
            entry.key = key;
            entry.label = label;
            entry.staticValue = barrierValue;
            entry.evaluator = [expressionText](const std::map<std::string, double> &params) -> double {
                std::map<std::string, double> mutableParams = params;
                return evaluateEnergyExpression(expressionText, mutableParams);
            };
            barrierEntries.push_back(std::move(entry));
            if (verbose)
                cout << "\n\tBarrier pattern " << label << " = " << barrierValue
                     << " on " << key.toString() << endl;
        }
        ef->setBarrierTable(std::move(barrierTable));
        ef->setBarrierEntries(std::move(barrierEntries));
    }

    if (verbose)
        cout << "\n\tParsed " << ef->getNumPatterns() << " energy pattern(s) with RT=" << RT
             << ", " << (ef->hasBarriers() ? "with" : "no") << " barrier patterns" << endl;
    s->setEnergyFunction(ef);
    return true;
}

/*
 * A model may use Arrhenius rate laws without any energy patterns.  Then every
 * reaction has dG = 0 and k = exp(-Ea0), matching BioNetGen ODE, so expand the
 * rule with an empty EnergyFunction instead of refusing it (RuleWorld/nfsim#202).
 */
static EnergyFunction *energyFunctionForArrhenius(System *s)
{
    if (!s) return nullptr;
    EnergyFunction *ef = s->getEnergyFunction();
    if (!ef) {
        ef = new EnergyFunction(0.5, 1.0);
        s->setEnergyFunction(ef);
    }
    return ef;
}

/*
 * Create expanded BasicRxnClass / EnergyRxnClass instances from an energy binding rule.
 */
bool createExpandedBindingReactions(
    const string &rxnName,
    double phi_val,
    double Ea0,
    MoleculeType *molType1, const string &bindSite1,
    MoleculeType *molType2, const string &bindSite2,
    System *s,
    map<string, double>& /*parameter*/,
    map<string, int>& /*allowedStates*/,
    bool blockSameComplexBinding,
    bool verbose,
    int &reaction_count,
    bool includeReverse,
    const string& energySite1,
    const string& energySite2,
    double drivingWork,
    bool includeForward,
    const ArrheniusRuleContext& ruleContext)
{
    EnergyFunction *ef = energyFunctionForArrhenius(s);
    if (!ef) return false;

    string mt1Name = molType1->getName();
    string mt2Name = molType2->getName();
    const string energyBindSite1 = energySite1.empty() ? bindSite1 : energySite1;
    const string energyBindSite2 = energySite2.empty() ? bindSite2 : energySite2;

    // A04-05: Reject binding/unbinding rules that can change the species
    // compartment of passenger/spectator molecules when an energy pattern
    // carries a nonlocal speciesCompartment constraint not anchored at the center.
    {
        bool systemHas2D = false;
        for (const auto &entry : s->getCompartments()) {
            if (entry.second != nullptr && entry.second->getSpatialDimensions() == 2) {
                systemHas2D = true;
                break;
            }
        }
        if (systemHas2D) {
            Compartment *c0 = ruleContext.reactantCompartments[0];
            Compartment *c1 = ruleContext.reactantCompartments[1];
            const bool canChangeSpeciesCompartment =
                (c0 == nullptr || c1 == nullptr || c0 != c1 ||
                 c0->getSpatialDimensions() == 3);
            if (canChangeSpeciesCompartment) {
                const auto relevant = ef->findRelevantPatternsForBinding(
                    mt1Name, energyBindSite1, mt2Name, energyBindSite2);
                std::set<int> relevantSet(relevant.begin(), relevant.end());
                for (int pi = 0; pi < ef->getNumPatterns(); ++pi) {
                    const auto &ep = ef->getPattern(pi);
                    if (!ep.speciesCompartment.empty() && relevantSet.count(pi) == 0) {
                        throw std::runtime_error(
                            "NFcore energy binding rule '" + rxnName +
                            "' cannot evaluate nonlocal species-compartment energy pattern '" +
                            ep.id + "' (@" + ep.speciesCompartment +
                            ") on passenger molecules; use method=>'nfnext' or network generation");
                    }
                }
            }
        }
    }

    const double barrier = ef->barrierForBinding(mt1Name, energyBindSite1, mt2Name, energyBindSite2);
    auto barrierLookup = [mt1Name, energyBindSite1, mt2Name, energyBindSite2](EnergyFunction *curEf) -> double {
        return curEf ? curEf->barrierForBinding(mt1Name, energyBindSite1, mt2Name, energyBindSite2) : 0.0;
    };

    auto isEquivalentSite = [](MoleculeType *mt, const std::string &site) -> bool {
        if (!mt || site.empty()) return false;
        try {
            const int idx = mt->getCompIndexFromName(site);
            return idx >= 0 && mt->isEquivalentComponent(idx);
        } catch (...) {
            return mt->isEquivalentComponent(site);
        }
    };

    // bngsim: a binding of a site to the same site of the same type, where
    // the type has that site more than once (A(a,a) + A(a,a), or A(a) + A(a)
    // on A(a,a)), bound and unbound at about 1.5 times BioNetGen's rate after
    // the expansion, with no energy context needed; the same rule with a
    // plain rate law runs right.
    auto siteClassName = [](MoleculeType *mt, const string &site) -> string {
        if (!mt) return site;
        try {
            int idx = mt->getCompIndexFromName(site);
            if (idx >= 0 && mt->isEquivalentComponent(idx))
                return mt->getEquivalenceClassComponentNameFromComponentIndex(idx);
        } catch (...) {}
        return site;
    };
    const string siteClass1 = siteClassName(molType1, bindSite1);
    if (mt1Name == mt2Name && siteClass1 == siteClassName(molType2, bindSite2) &&
        (isEquivalentSite(molType1, bindSite1) || isEquivalentSite(molType2, bindSite2))) {
        cerr << "Error: Arrhenius rule " << rxnName << " joins or separates two molecules of type "
             << mt1Name << " at site " << siteClass1 << ", which " << mt1Name
             << " has more than once; the energy expansion counts those pairs wrong." << endl;
        return false;
    }

    EnergyBindingContext compactContext;
    bool useCompact = ef->getBindingContext(
        mt1Name, energyBindSite1, mt2Name, energyBindSite2, compactContext);
    if (mt1Name == mt2Name) useCompact = false;
    if (!ruleContext.siteConstraints.empty()) useCompact = false;
    if (ruleContext.reactantCompartments[0] != nullptr ||
        ruleContext.reactantCompartments[1] != nullptr) useCompact = false;
    if (ruleContext.isIntramolecularBinding) useCompact = false;
    if (includeReverse && (ruleContext.keepsProductsConnected || !ruleContext.separatesProducts))
        useCompact = false;
    if (energyBindSite1 != bindSite1 || energyBindSite2 != bindSite2) useCompact = false;
    if (isEquivalentSite(molType1, bindSite1) || isEquivalentSite(molType2, bindSite2)) useCompact = false;

    if (drivingWork != 0.0) {
        if (verbose && useCompact) {
            cout << "\t  " << rxnName
                 << ": compact energy path disabled (driven rule); "
                 << "using materialized expansion" << endl;
        }
        useCompact = false;
    }
    if (useCompact) {
        int contextReactant = -1;
        for (const auto &condition : compactContext.conditions) {
            if (contextReactant < 0) contextReactant = condition.reactantIdx;
            if (condition.reactantIdx != contextReactant) {
                useCompact = false;
                break;
            }
            if (molType1->isEquivalentComponent(condition.compName)) {
                useCompact = false;
                break;
            }
        }
        for (const auto &term : compactContext.conditionalTerms) {
            if (term.conditionMask == 0) {
                useCompact = false;
                break;
            }
        }
        if (contextReactant != 0) useCompact = false;
    }

    if (useCompact) {
        const double rtScale = (ef->getRT() == 0.0) ? 1.0 : ef->getRT();
        if (!std::isfinite(rtScale) || !(rtScale > 0.0)) {
            cerr << "Error: Arrhenius RT scale for " << rxnName
                 << " is not finite and positive." << endl;
            return false;
        }
        const double activationRate = std::exp(-(Ea0 + barrier) / rtScale);
        if (!std::isfinite(activationRate) || activationRate < 0.0) {
            cerr << "Error: Arrhenius activation rate for " << rxnName
                 << " is not finite and non-negative." << endl;
            return false;
        }
        for (int direction = 0; direction < 2; direction++) {
            const bool isForward = (direction == 0);
            if ((isForward && !includeForward) || (!isForward && !includeReverse)) continue;
            TemplateMolecule *t1 = new TemplateMolecule(molType1);
            TemplateMolecule *t2 = new TemplateMolecule(molType2);
            if (ruleContext.reactantCompartments[0] != nullptr) {
                t1->setCompartment(ruleContext.reactantCompartments[0]);
            }
            if (ruleContext.reactantCompartments[1] != nullptr) {
                t2->setCompartment(ruleContext.reactantCompartments[1]);
            }

            if (isForward) {
                t1->addEmptyComponent(bindSite1);
                t2->addEmptyComponent(bindSite2);
            } else {
                TemplateMolecule::bind(t1, bindSite1, "", t2, bindSite2, "");
            }

            vector<TemplateMolecule *> templates;
            templates.push_back(t1);
            if (isForward) templates.push_back(t2);

            TransformationSet *ts = new TransformationSet(templates);
            if (isForward) ts->addBindingTransform(t1, bindSite1, t2, bindSite2);
            else ts->addUnbindingTransform(
                t1, bindSite1, t2, bindSite2,
                ruleContext.separatesProducts, ruleContext.keepsProductsConnected);
            ts->setComplexBookkeeping(blockSameComplexBinding);
            ts->finalize();

            string directionName = rxnName + (isForward ? "_fwd" : "_rev");
            EnergyRxnClass *r = new EnergyRxnClass(
                directionName, activationRate, "", ts, 0, compactContext,
                phi_val, rtScale, isForward, s);
            r->setLiveEnergyExpressions(ruleContext.phiExpr, ruleContext.ea0Expr, barrier, Ea0, barrierLookup);
            if (isForward && !ruleContext.volumeCompartments.empty()) {
                r->setReactantVolumeCompartments(ruleContext.volumeCompartments);
            }

            s->addReaction(r);
            reaction_count++;

            if (verbose) {
                cout << "\t  Created compact "
                     << (isForward ? "forward" : "reverse")
                     << " rule: " << directionName
                     << " (mapping-local Arrhenius context)" << endl;
            }
        }
        return true;
    }

    auto isConcreteSite = [](MoleculeType *mt, const std::string &site) -> bool {
        if (!mt || site.empty()) return false;
        try {
            return mt->getCompIndexFromName(site) >= 0;
        } catch (...) {
            return false;
        }
    };
    const std::string sibling1 = uniqueSymmetricSiblingName(molType1, bindSite1);
    const std::string sibling2 = uniqueSymmetricSiblingName(molType2, bindSite2);
    auto mapCompName = [&](int rIdx, const std::string &cName, bool isCenterSite) -> std::string {
        if (rIdx == 0 && energyBindSite1 != bindSite1) {
            if (cName == energyBindSite1) {
                if (isCenterSite) return bindSite1;
                if (!sibling1.empty()) return sibling1;
            } else if (!isCenterSite && cName == bindSite1 && isConcreteSite(molType1, energyBindSite1)) {
                return energyBindSite1;
            }
        }
        if (rIdx == 1 && energyBindSite2 != bindSite2) {
            if (cName == energyBindSite2) {
                if (isCenterSite) return bindSite2;
                if (!sibling2.empty()) return sibling2;
            } else if (!isCenterSite && cName == bindSite2 && isConcreteSite(molType2, energyBindSite2)) {
                return energyBindSite2;
            }
        }
        return cName;
    };

    vector<ExpandedRuleInfo> expanded = ef->expandBindingRule(
        rxnName, Ea0, phi_val, mt1Name, energyBindSite1, mt2Name, energyBindSite2,
        drivingWork);

    // Determine whether the binding/unbinding rule is homodimer-symmetric
    // under swapping reactant 0 and reactant 1 (L2-07-04 / L2-01-07).
    auto ruleContextIsSymmetric = [&]() -> bool {
        if (molType1 != molType2 || energyBindSite1 != energyBindSite2) return false;
        if (ruleContext.reactantCompartments[0] != ruleContext.reactantCompartments[1]) return false;
        auto canonicalSiteName = [&](int rIdx, const std::string &cName) -> std::string {
            MoleculeType *mt = (rIdx == 0) ? molType1 : molType2;
            try {
                int cIdx = mt->getCompIndexFromName(cName);
                if (mt->isEquivalentComponent(cIdx)) {
                    return mt->getEquivalenceClassComponentNameFromComponentIndex(cIdx);
                }
            } catch (...) {}
            return cName;
        };
        using SiteTuple = std::tuple<std::string, std::string, bool, bool>;
        std::vector<SiteTuple> r0Sites, r1Sites;
        for (const auto &rc : ruleContext.siteConstraints) {
            SiteTuple entry {canonicalSiteName(rc.reactantIdx, rc.compName), rc.stateName, rc.requireEmpty, rc.requireBound};
            if (rc.reactantIdx == 0) r0Sites.push_back(std::move(entry));
            else if (rc.reactantIdx == 1) r1Sites.push_back(std::move(entry));
        }
        std::sort(r0Sites.begin(), r0Sites.end());
        std::sort(r1Sites.begin(), r1Sites.end());
        return r0Sites == r1Sites;
    };
    const bool isSymmetricHomodimer = ruleContextIsSymmetric();

    for (const auto &rule : expanded) {
        if ((rule.isForward && !includeForward) || (!rule.isForward && !includeReverse)) continue;
        if (!variantCompatibleWithRuleContext(rule, ruleContext, s, true, mapCompName)) continue;
        if (!std::isfinite(rule.rate) || rule.rate < 0.0) {
            cerr << "Error: Arrhenius rate for " << rule.name << " is not finite and non-negative." << endl;
            return false;
        }
        TemplateMolecule *t1 = new TemplateMolecule(molType1);
        TemplateMolecule *t2 = new TemplateMolecule(molType2);
        TransformationSet *ts = nullptr;
        try {
            if (ruleContext.reactantCompartments[0] != nullptr) {
                t1->setCompartment(ruleContext.reactantCompartments[0]);
            }
            if (ruleContext.reactantCompartments[1] != nullptr) {
                t2->setCompartment(ruleContext.reactantCompartments[1]);
            }

            if (rule.isForward) {
                t1->addEmptyComponent(bindSite1);
                t2->addEmptyComponent(bindSite2);
                if (ruleContext.isIntramolecularBinding) {
                    t1->addConnectedTo(t2, 0, true);
                    t2->addConnectedTo(t1, 0, true);
                }
            } else {
                TemplateMolecule::bind(t1, bindSite1, "", t2, bindSite2, "");
            }

            // MoleculeType::allTemplates owns every constructed TemplateMolecule
            // via TemplateMolecule::TemplateMolecule(); do not delete them here.
            if (!applyConstraintsToTemplates(rule, ruleContext, t1, t2, s, mapCompName)) {
                cerr << "Error: Arrhenius rule variant " << rule.name
                     << " has a context NFsim cannot put on its reactant templates"
                     << " (a condition on one of two sites of one name, or"
                     << " compartments that conflict)." << endl;
                return false;
            }

            vector<TemplateMolecule *> templates;
            templates.push_back(t1);
            if (rule.isForward && !ruleContext.isIntramolecularBinding) {
                templates.push_back(t2);
            }

            ts = new TransformationSet(templates);
            if (rule.isForward) ts->addBindingTransform(t1, bindSite1, t2, bindSite2);
            else ts->addUnbindingTransform(
                t1, bindSite1, t2, bindSite2,
                ruleContext.separatesProducts, ruleContext.keepsProductsConnected);
            if (isSymmetricHomodimer) {
                ts->setSymmetryFactor(0.5);
            }
            ts->setComplexBookkeeping(blockSameComplexBinding);
            ts->finalize();
        } catch (const std::exception &) {
            delete ts;
            return false;
        }

        double rate = rule.rate;
        BasicRxnClass *r = new BasicRxnClass(rule.name, rate, "", ts, s);
        attachLiveArrheniusRateExpression(
            r, s, rule.isForward, phi_val, Ea0, barrier, drivingWork, ef->getRT(),
            rule.activePatternContributions, ruleContext, barrierLookup);
        if (rule.isForward && !ruleContext.volumeCompartments.empty()) {
            r->setReactantVolumeCompartments(ruleContext.volumeCompartments);
        }

        s->addReaction(r);
        reaction_count++;

        if (verbose) {
            cout << "\t  Created " << (rule.isForward ? "forward" : "reverse")
                 << " rule: " << rule.name << "  rate=" << rate << endl;
        }
    }
    return true;
}

/*
 * Create expanded BasicRxnClass instances from an energy state-change rule.
 */
bool createExpandedStateChangeReactions(
    const string &rxnName,
    double phi_val,
    double Ea0,
    MoleculeType *molType,
    const string &component,
    const string &stateFrom,
    const string &stateTo,
    System *s,
    bool blockSameComplexBinding,
    bool verbose,
    int &reaction_count,
    bool includeReverse,
    const string& energyComponent,
    double drivingWork,
    const ArrheniusRuleContext& ruleContext)
{
    EnergyFunction *ef = energyFunctionForArrhenius(s);
    if (!ef || !molType || stateFrom.empty() || stateTo.empty()) return false;

    const string energyStateComponent =
        energyComponent.empty() ? component : energyComponent;
    const double barrier = ef->barrierForStateChange(
        molType->getName(), energyStateComponent, stateFrom, stateTo);
    const string mtName = molType->getName();
    auto barrierLookup = [mtName, energyStateComponent, stateFrom, stateTo](EnergyFunction *curEf) -> double {
        return curEf ? curEf->barrierForStateChange(mtName, energyStateComponent, stateFrom, stateTo) : 0.0;
    };

    auto isConcreteSite = [](MoleculeType *mt, const std::string &site) -> bool {
        if (!mt || site.empty()) return false;
        try {
            return mt->getCompIndexFromName(site) >= 0;
        } catch (...) {
            return false;
        }
    };
    const std::string sibling = uniqueSymmetricSiblingName(molType, component);
    auto mapCompName = [&](int rIdx, const std::string &cName, bool isCenterSite) -> std::string {
        if (rIdx == 0 && energyStateComponent != component) {
            if (cName == energyStateComponent) {
                if (isCenterSite) return component;
                if (!sibling.empty()) return sibling;
            } else if (!isCenterSite && cName == component && isConcreteSite(molType, energyStateComponent)) {
                return energyStateComponent;
            }
        }
        return cName;
    };

    const bool centerIsUnbound = std::any_of(
        ruleContext.siteConstraints.begin(), ruleContext.siteConstraints.end(),
        [&](const ArrheniusRuleSiteConstraint& site) {
            return site.reactantIdx == 0 && site.compName == component && site.requireEmpty;
        });
    vector<ExpandedRuleInfo> expanded = ef->expandStateChangeRule(
        rxnName, Ea0, phi_val, molType->getName(), energyStateComponent,
        stateFrom, stateTo, drivingWork, centerIsUnbound);

    bool createdAny = false;
    for (const auto &rule : expanded) {
        if (!includeReverse && !rule.isForward) continue;
        if (!variantCompatibleWithRuleContext(rule, ruleContext, s, false, mapCompName)) continue;
        const string &fromState = rule.isForward ? stateFrom : stateTo;
        const string &toState = rule.isForward ? stateTo : stateFrom;
        if (molType->isEquivalentComponent(component)) return false;

        TemplateMolecule *t = new TemplateMolecule(molType);
        TransformationSet *ts = nullptr;
        try {
            if (ruleContext.reactantCompartments[0] != nullptr) {
                t->setCompartment(ruleContext.reactantCompartments[0]);
            }
            t->addComponentConstraint(component, fromState);
            // MoleculeType::allTemplates owns every constructed TemplateMolecule
            // via TemplateMolecule::TemplateMolecule(); do not delete them here.
            if (!applyConstraintsToTemplates(rule, ruleContext, t, nullptr, s, mapCompName)) {
                cerr << "Error: Arrhenius rule variant " << rule.name
                     << " has a context NFsim cannot put on its reactant template"
                     << " (a condition on one of two sites of one name, or"
                     << " compartments that conflict)." << endl;
                return false;
            }

            vector<TemplateMolecule *> templates {t};
            ts = new TransformationSet(templates);
            if (!ts->addStateChangeTransform(t, component, toState)) {
                delete ts;
                return false;
            }
            ts->setComplexBookkeeping(blockSameComplexBinding);
            ts->finalize();
        } catch (const std::exception &) {
            delete ts;
            return false;
        }

        if (!std::isfinite(rule.rate) || rule.rate < 0.0) {
            delete ts;
            return false;
        }
        auto *reaction = new BasicRxnClass(rule.name, rule.rate, "", ts, s);
        attachLiveArrheniusRateExpression(
            reaction, s, rule.isForward, phi_val, Ea0, barrier, drivingWork, ef->getRT(),
            rule.activePatternContributions, ruleContext, barrierLookup);
        s->addReaction(reaction);
        ++reaction_count;
        createdAny = true;

        if (verbose) {
            cout << "\t  Created " << (rule.isForward ? "forward" : "reverse")
                 << " state-change rule: " << rule.name << "  rate=" << rule.rate << endl;
        }
    }
    return createdAny || !expanded.empty();
}

} // namespace NFinput
