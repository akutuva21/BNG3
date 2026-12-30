#include "engine/SsaSimulator.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "parser/ParseBngl.hpp"

namespace bng::engine {

namespace {

struct SsaTfunFileRef {
    std::string key;
    std::string path;
    std::string method;
};

void collectSsaTfunFiles(const ast::Expression& expr,
                         std::vector<SsaTfunFileRef>& out) {
    if (expr.kind() == ast::ExpressionKind::TableFunction &&
        !expr.tableFilePath().empty()) {
        out.push_back({expr.tableFileKey(), expr.tableFilePath(), expr.tableMethod()});
    } else if (expr.kind() == ast::ExpressionKind::Function) {
        std::string lo = expr.name();
        std::transform(lo.begin(), lo.end(), lo.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (lo == "tfun") {
            std::string name;
            if (expr.args().size() == 1 &&
                expr.args()[0].kind() == ast::ExpressionKind::Identifier) {
                name = expr.args()[0].name();
            } else if (expr.args().size() >= 2 &&
                       expr.args()[1].kind() == ast::ExpressionKind::Identifier) {
                name = expr.args()[1].name();
            }
            if (!name.empty()) {
                out.push_back({name, name + ".tfun", "linear"});
            }
        }
    }
    for (const auto& child : expr.args()) {
        collectSsaTfunFiles(child, out);
    }
}

void loadSsaTfunRefs(OdeIntegrator& integrator,
                     const std::vector<SsaTfunFileRef>& refs,
                     const std::filesystem::path& sourceDir,
                     std::set<std::string>& loaded) {
    for (const auto& ref : refs) {
        if (!loaded.insert(ref.key).second) continue;
        std::filesystem::path p(ref.path);
        if (p.is_relative() && !sourceDir.empty()) {
            p = sourceDir / p;
        }
        std::error_code ec;
        if (std::filesystem::exists(p, ec) && !ec) {
            integrator.loadTfun(ref.key, p.string(), ref.method);
        }
    }
}

} // namespace

SsaSimulator::SsaSimulator(const ast::Model& model,
                           const GeneratedNetwork& network,
                           std::filesystem::path sourceDir)
    : integrator_(std::make_unique<OdeIntegrator>(model, network)),
      sourceDir_(std::move(sourceDir)) {
    if (!sourceDir_.empty()) {
        std::vector<SsaTfunFileRef> refs;
        for (const auto& fn : model.getFunctions()) {
            collectSsaTfunFiles(fn.getExpression(), refs);
        }
        for (const auto& param : model.getParameters().all()) {
            collectSsaTfunFiles(param.getExpression(), refs);
        }
        for (const auto& rule : model.getReactionRules()) {
            for (const auto& rate : rule.getRates()) {
                collectSsaTfunFiles(rate, refs);
            }
            if (rule.getDelayExpression().has_value()) {
                collectSsaTfunFiles(*rule.getDelayExpression(), refs);
            }
        }
        for (const auto& ev : model.getEvents()) {
            collectSsaTfunFiles(ev.trigger, refs);
            if (ev.delay.has_value()) collectSsaTfunFiles(*ev.delay, refs);
            if (ev.priority.has_value()) collectSsaTfunFiles(*ev.priority, refs);
            for (const auto& asgn : ev.assignments) {
                collectSsaTfunFiles(asgn.value, refs);
            }
        }
        std::set<std::string> loaded;
        loadSsaTfunRefs(*integrator_, refs, sourceDir_, loaded);
    }
}

SsaSimulator::~SsaSimulator() = default;
SsaSimulator::SsaSimulator(SsaSimulator&&) noexcept = default;
SsaSimulator& SsaSimulator::operator=(SsaSimulator&&) noexcept = default;

OdeResult SsaSimulator::simulate(const OdeOptions& opts) {
    if (!sourceDir_.empty() && !opts.stopIf.empty()) {
        try {
            const auto parsed = parser::parseExpression(opts.stopIf);
            std::vector<SsaTfunFileRef> refs;
            collectSsaTfunFiles(parsed, refs);
            std::set<std::string> loaded;
            loadSsaTfunRefs(*integrator_, refs, sourceDir_, loaded);
        } catch (const std::exception&) {
            // Let integrateSSA report parse errors consistently.
        }
    }
    OdeOptions ssaOpts = opts;
    ssaOpts.method = "ssa";
    return integrator_->integrate(ssaOpts);
}

void OdeIntegrator::buildSsaFastPlan() {
    ssaFastPlan_ = SsaFastPlan{};
    if (compiledRxns_.empty()) {
        return;
    }

    const std::size_t nRxns = compiledRxns_.size();
    ssaFastPlan_.fastRxns.resize(nRxns);
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = compiledRxns_[r];
        SsaFastRxn fr;
        fr.rateConstant = rxn.rateConstant;
        fr.flags = static_cast<std::uint8_t>(
            (rxn.isFunctional ? 1u : 0u) | (rxn.delay > 0.0 ? 2u : 0u));
        if (!rxn.isAbsoluteFlux && !rxn.isRateRuleChannel &&
            rxn.reactantIndices.size() <= 2) {
            const std::size_t nr = rxn.reactantIndices.size();
            if (nr == 0) {
                fr.kind = 0;
            } else if (nr == 1) {
                fr.kind = 1;
                fr.r0 = static_cast<std::uint32_t>(rxn.reactantIndices[0]);
                if (fr.r0 < nSpecies_ && fixedSpecies_[fr.r0]) fr.fixedMask |= 1u;
            } else {
                fr.r0 = static_cast<std::uint32_t>(rxn.reactantIndices[0]);
                fr.r1 = static_cast<std::uint32_t>(rxn.reactantIndices[1]);
                fr.kind = (fr.r0 == fr.r1) ? 3u : 2u;
                if (fr.r0 < nSpecies_ && fixedSpecies_[fr.r0]) fr.fixedMask |= 1u;
                if (fr.r1 < nSpecies_ && fixedSpecies_[fr.r1]) fr.fixedMask |= 2u;
            }
        } else {
            fr.kind = 4;
        }
        const std::size_t np = rxn.productIndices.size();
        if (np <= 2) {
            fr.nP = static_cast<std::uint8_t>(np);
            if (np >= 1) {
                fr.p0 = static_cast<std::uint32_t>(rxn.productIndices[0]);
                if (fr.p0 < nSpecies_ && fixedSpecies_[fr.p0]) fr.fixedMask |= 4u;
            }
            if (np == 2) {
                fr.p1 = static_cast<std::uint32_t>(rxn.productIndices[1]);
                if (fr.p1 < nSpecies_ && fixedSpecies_[fr.p1]) fr.fixedMask |= 8u;
            }
        } else {
            fr.nP = 3;
        }
        ssaFastPlan_.fastRxns[r] = fr;
    }

    ssaFastPlan_.rxnFuncVmIdx.assign(nRxns, UINT32_MAX);

    // 1. Build per-reaction net observable delta CSR (excluding fixed species).
    if (hasFunctionalRates_ && !compiledGroups_.empty()) {
        std::vector<std::vector<std::pair<std::uint32_t, double>>> speciesToObs(nSpecies_);
        for (std::size_t g = 0; g < compiledGroups_.size(); ++g) {
            for (const auto& [sIdx, weight] : compiledGroups_[g].entries) {
                if (sIdx < nSpecies_ && weight != 0.0) {
                    speciesToObs[sIdx].emplace_back(static_cast<std::uint32_t>(g), weight);
                }
            }
        }
        ssaFastPlan_.rxnObsOffsets.reserve(nRxns + 1);
        std::vector<std::pair<std::uint32_t, double>> acc;
        for (std::size_t r = 0; r < nRxns; ++r) {
            ssaFastPlan_.rxnObsOffsets.push_back(
                static_cast<std::uint32_t>(ssaFastPlan_.rxnObsIndices.size()));
            const auto& rxn = compiledRxns_[r];
            acc.clear();
            for (const auto ri : rxn.reactantIndices) {
                if (ri < nSpecies_ && !fixedSpecies_[ri]) {
                    for (const auto& [g, w] : speciesToObs[ri]) {
                        acc.emplace_back(g, -w);
                    }
                }
            }
            for (const auto pi : rxn.productIndices) {
                if (pi < nSpecies_ && !fixedSpecies_[pi]) {
                    for (const auto& [g, w] : speciesToObs[pi]) {
                        acc.emplace_back(g, +w);
                    }
                }
            }
            if (!acc.empty()) {
                std::sort(acc.begin(), acc.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                std::size_t i = 0;
                while (i < acc.size()) {
                    const std::uint32_t g = acc[i].first;
                    double sum = acc[i].second;
                    ++i;
                    while (i < acc.size() && acc[i].first == g) {
                        sum += acc[i].second;
                        ++i;
                    }
                    if (sum != 0.0) {
                        ssaFastPlan_.rxnObsIndices.push_back(g);
                        ssaFastPlan_.rxnObsDeltas.push_back(sum);
                    }
                }
            }
        }
        ssaFastPlan_.rxnObsOffsets.push_back(
            static_cast<std::uint32_t>(ssaFastPlan_.rxnObsIndices.size()));
    } else {
        ssaFastPlan_.rxnObsOffsets.assign(nRxns + 1, 0u);
    }

    // 2. Collect parameters that can be mutated by SBML native events (directly
    //    or transitively through derived parameter expressions) so they are
    //    never constant-folded into compiled VM programs.
    if (!nativeEvents_.empty()) {
        for (const auto& ev : nativeEvents_) {
            for (const auto& asgn : ev.assignments) {
                if (model_.getParameters().contains(asgn.target)) {
                    ssaFastPlan_.eventMutatedParams.insert(asgn.target);
                }
            }
        }
        if (!ssaFastPlan_.eventMutatedParams.empty()) {
            const auto exprReadsMutated = [&](const auto& self,
                                              const ast::Expression& expr) -> bool {
                if (expr.kind() == ast::ExpressionKind::Identifier &&
                    expr.args().empty()) {
                    if (ssaFastPlan_.eventMutatedParams.count(expr.name()) > 0) {
                        return true;
                    }
                }
                for (const auto& child : expr.args()) {
                    if (self(self, child)) return true;
                }
                return false;
            };
            bool changed = true;
            while (changed) {
                changed = false;
                for (const auto& param : model_.getParameters().all()) {
                    const auto& pname = param.getName();
                    if (ssaFastPlan_.eventMutatedParams.count(pname) > 0) continue;
                    if (exprReadsMutated(exprReadsMutated, param.getExpression())) {
                        ssaFastPlan_.eventMutatedParams.insert(pname);
                        changed = true;
                    }
                }
            }
        }
    }

    // 3. Compile non-time-dependent functional rate expressions to stack VM
    //    and collect exact observable & direct-species dependencies.
    std::vector<std::vector<std::uint32_t>> obsToFuncRxns(compiledGroups_.size());
    std::vector<std::vector<std::uint32_t>> speciesToFuncRxns(nSpecies_);
    const auto resolveConstant = [&](const std::string& name, double& out) -> bool {
        if (ssaFastPlan_.eventMutatedParams.count(name) > 0) {
            return false;
        }
        if (!model_.getParameters().contains(name) ||
            model_.getParameters().isTimeDependent(name)) {
            return false;
        }
        try {
            out = model_.getParameters().evaluate(name, 0.0);
            return std::isfinite(out);
        } catch (...) {
            return false;
        }
    };

    std::vector<std::uint32_t> usedObs;
    std::vector<std::uint32_t> usedSpecies;
    for (const std::size_t r : functionalRxnIndices_) {
        const auto& rxn = compiledRxns_[r];
        if (rxn.isTimeDependent || rxn.isRateRuleChannel ||
            !rxn.functionalRateExpr.has_value()) {
            ssaFastPlan_.fallbackFunctionalRxns.push_back(r);
            continue;
        }
        usedObs.clear();
        usedSpecies.clear();
        SsaFunctionalVm vm;
        const auto expanded = functionEvaluator_.expandFunctions(*rxn.functionalRateExpr);
        if (SsaFunctionalVm::compile(expanded, observableIndex_, nSpecies_,
                                     resolveConstant, tIsUserSymbol_,
                                     vm, usedObs, usedSpecies)) {
            ssaFastPlan_.rxnFuncVmIdx[r] =
                static_cast<std::uint32_t>(ssaFastPlan_.funcVms.size());
            ssaFastPlan_.funcVms.push_back(std::move(vm));
            std::sort(usedObs.begin(), usedObs.end());
            usedObs.erase(std::unique(usedObs.begin(), usedObs.end()), usedObs.end());
            for (const auto g : usedObs) {
                if (g < obsToFuncRxns.size()) {
                    obsToFuncRxns[g].push_back(static_cast<std::uint32_t>(r));
                }
            }
            std::sort(usedSpecies.begin(), usedSpecies.end());
            usedSpecies.erase(std::unique(usedSpecies.begin(), usedSpecies.end()),
                              usedSpecies.end());
            for (const auto s : usedSpecies) {
                if (s < speciesToFuncRxns.size()) {
                    speciesToFuncRxns[s].push_back(static_cast<std::uint32_t>(r));
                }
            }
        } else {
            ssaFastPlan_.fallbackFunctionalRxns.push_back(r);
        }
    }

    // 3. Build pruned CSR reaction->reaction dependency graph.
    std::vector<std::vector<std::uint32_t>> asReactant(nSpecies_);
    for (std::size_t r = 0; r < nRxns; ++r) {
        if (compiledRxns_[r].isRateRuleChannel) continue;
        for (const auto idx : compiledRxns_[r].reactantIndices) {
            if (idx < nSpecies_) {
                asReactant[idx].push_back(static_cast<std::uint32_t>(r));
            }
        }
    }
    for (auto& list : asReactant) {
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
    }

    ssaFastPlan_.depOffsets.reserve(nRxns + 1);
    std::vector<std::uint32_t> depRxns;
    std::vector<std::pair<std::size_t, int>> netDelta;
    for (std::size_t r = 0; r < nRxns; ++r) {
        const auto& rxn = compiledRxns_[r];
        netDelta.clear();
        if (rxn.delay > 0.0) {
            for (const auto idx : rxn.reactantIndices) {
                if (idx < nSpecies_ && !fixedSpecies_[idx]) netDelta.emplace_back(idx, 1);
            }
            for (const auto idx : rxn.productIndices) {
                if (idx < nSpecies_ && !fixedSpecies_[idx]) netDelta.emplace_back(idx, 1);
            }
        } else {
            for (const auto idx : rxn.reactantIndices) {
                if (idx < nSpecies_ && !fixedSpecies_[idx]) netDelta.emplace_back(idx, -1);
            }
            for (const auto idx : rxn.productIndices) {
                if (idx < nSpecies_ && !fixedSpecies_[idx]) netDelta.emplace_back(idx, +1);
            }
            std::sort(netDelta.begin(), netDelta.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            std::size_t writePos = 0;
            for (std::size_t i = 0; i < netDelta.size(); ++i) {
                if (writePos > 0 && netDelta[writePos - 1].first == netDelta[i].first) {
                    netDelta[writePos - 1].second += netDelta[i].second;
                } else {
                    netDelta[writePos++] = netDelta[i];
                }
            }
            netDelta.resize(writePos);
        }

        depRxns.clear();
        for (const auto& [idx, delta] : netDelta) {
            if (delta == 0) continue;
            depRxns.insert(depRxns.end(), asReactant[idx].begin(), asReactant[idx].end());
            depRxns.insert(depRxns.end(), speciesToFuncRxns[idx].begin(),
                           speciesToFuncRxns[idx].end());
        }
        if (rxn.delay > 0.0) {
            for (const auto fr : functionalRxnIndices_) {
                depRxns.push_back(static_cast<std::uint32_t>(fr));
            }
        } else {
            const std::uint32_t ob = ssaFastPlan_.rxnObsOffsets[r];
            const std::uint32_t oe = ssaFastPlan_.rxnObsOffsets[r + 1];
            for (std::uint32_t k = ob; k < oe; ++k) {
                const auto& frs = obsToFuncRxns[ssaFastPlan_.rxnObsIndices[k]];
                depRxns.insert(depRxns.end(), frs.begin(), frs.end());
            }
            for (const auto fr : ssaFastPlan_.fallbackFunctionalRxns) {
                depRxns.push_back(static_cast<std::uint32_t>(fr));
            }
        }
        std::sort(depRxns.begin(), depRxns.end());
        depRxns.erase(std::unique(depRxns.begin(), depRxns.end()), depRxns.end());
        ssaFastPlan_.depOffsets.push_back(
            static_cast<std::uint32_t>(ssaFastPlan_.depTargets.size()));
        ssaFastPlan_.depTargets.insert(ssaFastPlan_.depTargets.end(),
                                       depRxns.begin(), depRxns.end());
    }
    ssaFastPlan_.depOffsets.push_back(
        static_cast<std::uint32_t>(ssaFastPlan_.depTargets.size()));
    ssaFastPlan_.valid = true;
}


double OdeIntegrator::computePropensity(const CompiledReaction& rxn,
                                        const std::vector<double>& y,
                                        double rateCoefficient) const {
    // The stochastic propensity uses the discrete reactant count: a rule with
    // two identical reactants has `n * (n - 1)` ways to react, not `n * n`,
    // because the same molecule cannot react with itself.  This is canonical
    // BioNetGen's convention: the `discrete` branch of
    // `bng2/Network3/src/network.cpp`'s `rxn_rate` multiplies a repeated
    // reactant by `X - n`, and NFsim reaches the same count by rejecting the
    // degenerate self-pair as a null event.
    //
    // The stat_factor is already baked into rateConstant.
    if (!std::isfinite(rateCoefficient)) {
        throw std::runtime_error("SSA produced a non-finite reaction propensity");
    }
    if (rateCoefficient <= 0.0) {
        return 0.0;
    }
    double propensity = rateCoefficient;

    // Atomizer absolute fluxes already contain reactant dependence. Authored
    // BNGL TotalRate laws follow BNG2's finite-network convention: omit the
    // symmetry factor but still multiply by the reactant counts.
    //
    // The availability check stops an absolute flux from consuming molecules
    // that are not there. A constant ($ or SBML boundaryCondition) reactant is
    // never consumed, so it is not checked: an SBML zero-order source such as
    // `$Source() -> X()` with Source at 0 fires at its full rate, matching the
    // deterministic reading.
    if (rxn.isAbsoluteFlux) {
        for (std::size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
            const auto index = rxn.reactantIndices[i];
            if (index < fixedSpecies_.size() && fixedSpecies_[index]) continue;
            const auto required = static_cast<double>(
                std::count(rxn.reactantIndices.begin(),
                           rxn.reactantIndices.begin() + i, index) + 1);
            if (index >= y.size() || y[index] < required) return 0.0;
        }
        return propensity;
    }

    // Apply the discrete combinatorial formula for repeated reactants (even
    // when reactantIndices is unsorted, e.g. A + B + A -> C).
    for (size_t i = 0; i < rxn.reactantIndices.size(); ++i) {
        std::size_t idx = rxn.reactantIndices[i];
        const double n_offset =
            static_cast<double>(identicalReactantOffset(rxn.reactantIndices, i));

        // Discrete formula: multiply by (population - offset)
        double population = y[idx];
        if (!std::isfinite(population)) {
            throw std::runtime_error("SSA produced a non-finite reaction propensity");
        }
        propensity *= std::max(0.0, population - n_offset);
    }

    if (!std::isfinite(propensity)) {
        throw std::runtime_error("SSA produced a non-finite reaction propensity");
    }
    return std::max(0.0, propensity);
}

namespace {

// Per-thread scratch for integrateSSA.
//
// The batch pool drives one trajectory per call against a single shared
// integrator, so the state vector, the propensity table, its prefix sums /
// Fenwick tree, and the species->reaction dependency graph are rebuilt once
// per trajectory -- a million times over a pool run -- while depending only on
// the compiled network.  Holding them here makes that rebuild a resize instead
// of a fresh allocation.  Every field is written in full before it is read, and
// integrateSSA never recurses, so nothing leaks between trajectories or
// between threads.
struct SsaScratch {
    std::vector<double> state;
    std::vector<double> propensities;
    std::vector<double> prefixSums;
    std::vector<double> fenwickTree;
    std::vector<std::size_t> depOffset;
    std::vector<std::size_t> depReactions;
    // Observable scratch for state-dependent rate laws.  It lives here, not on
    // the OdeIntegrator, because the batched CPU pool shares one integrator
    // across its worker threads: a member scratch would be written by every
    // worker at once, and a rate expression that reads an observable would
    // then resolve against another trajectory's state.
    std::vector<double> groupValues;
    SsaPropensityTree propensityTree;
};

} // namespace

OdeResult OdeIntegrator::integrateSSA(const OdeOptions& opts) {
    const auto hybridPlan = analyzeHybridSsa();
    if (hybridPlan.hasRateRuleChannels && !hybridPlan.exactHybridSupported) {
        throw std::runtime_error(
            "SSA does not support hybrid continuous rateRule dynamics: " +
            hybridPlan.unsupportedReason);
    }
    const bool hasContinuousRateRules = hybridPlan.hasRateRuleChannels;
    if (hasContinuousRateRules && hasPositiveExpressionDelay_) {
        throw std::runtime_error(
            "SSA does not support combining delay(expr, tau) with continuous rateRule dynamics");
    }
    if (!hasContinuousRateRules) {
        const auto readsClock = [&](const auto& self, const ast::Expression& expression) -> bool {
            if ((expression.kind() == ast::ExpressionKind::Identifier ||
                 expression.kind() == ast::ExpressionKind::Function) &&
                (isClockSymbol(expression.name()) ||
                 (model_.getParameters().contains(expression.name()) &&
                  model_.getParameters().isTimeDependent(expression.name())))) {
                return true;
            }
            return std::any_of(expression.args().begin(), expression.args().end(),
                               [&](const auto& child) { return self(self, child); });
        };
        for (const auto& event : nativeEvents_) {
            const auto expanded = functionEvaluator_.expandFunctions(event.trigger);
            if (readsClock(readsClock, expanded)) {
                bool schedulable = true;
                for (const auto* conjunct : triggerConjuncts(expanded)) {
                    const auto& args = conjunct->args();
                    if (args.size() != 2 || !isAffineInTime(args[0]) ||
                        !isAffineInTime(args[1])) {
                        schedulable = false;
                        break;
                    }
                }
                if (!schedulable) {
                    throw std::runtime_error(
                        "SSA does not support time-dependent native event triggers");
                }
            }
        }
    }
    // Direct Gillespie algorithm (matches BNG2 implementation), extended with
    // exact analytical piecewise-constant continuous rateRule channels.
    std::vector<std::size_t> rateRuleRxnIndices;
    std::vector<std::size_t> continuousSpeciesIndices;
    std::vector<bool> participatesInSsa(nSpecies_, false);
    for (std::size_t r = 0; r < compiledRxns_.size(); ++r) {
        const auto& rxn = compiledRxns_[r];
        if (hasContinuousRateRules && rxn.isRateRuleChannel) {
            rateRuleRxnIndices.push_back(r);
            continue;
        }
        if (rxn.isTimeDependent) {
            throw std::runtime_error(
                "SSA does not support explicitly time-dependent rate laws");
        }
        for (const auto idx : rxn.reactantIndices) {
            if (idx < nSpecies_) participatesInSsa[idx] = true;
        }
        for (const auto idx : rxn.productIndices) {
            if (idx < nSpecies_) participatesInSsa[idx] = true;
        }
    }
    if (hasContinuousRateRules) {
        for (std::size_t s = 0; s < nSpecies_; ++s) {
            if (s < hybridPlan.continuousSpecies.size() &&
                hybridPlan.continuousSpecies[s]) {
                continuousSpeciesIndices.push_back(s);
            }
        }
    }
    auto times = outputTimes(opts);
    const auto stopIfExpr = parseStopIf(opts);
    const bool explicitTimes = !opts.sampleTimes.empty();
    pendingEvents_.clear();
    auto* eventSession = activeSimulationSession_;
    if (opts.continueSimulation && eventSession) {
        for (const auto& pending : eventSession->pendingNativeEvents) {
            pendingEvents_.push_back({pending.event, pending.executionTime,
                                      pending.values});
        }
        triggerRoseAt_ = eventSession->eventTriggerRoseAt;
    }
    if (!opts.continueSimulation || triggerRoseAt_.size() != nativeEvents_.size()) {
        triggerRoseAt_.assign(nativeEvents_.size(),
                              -std::numeric_limits<double>::infinity());
    }
    // Constructing with the value seeds the engine once.  Declaring the engine
    // and then calling seed() runs the 312-word state initialisation twice per
    // trajectory and throws the first result away; a pool run pays that on
    // every trajectory for a state the very next line overwrites.  The seeded
    // state is the same either way, so the draw sequence is unchanged.
    const std::mt19937_64::result_type seedValue =
        opts.seed > 0
            ? static_cast<std::mt19937_64::result_type>(opts.seed)
            : static_cast<std::mt19937_64::result_type>(std::random_device{}());
    auto* session = activeSimulationSession_;
    std::mt19937_64 localRng(seedValue);
    if (session && !session->rngInitialized) {
        session->rng.seed(seedValue);
        session->rngInitialized = true;
    }
    auto& rng = session ? session->rng : localRng;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    // Initialize state: discrete SSA species round to molecule counts, while
    // continuous rateRule states and event-only continuous states preserve
    // exact double values.
    static thread_local SsaScratch scratch;
    auto& y = scratch.state;
    y.resize(nSpecies_);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        const double state = session && session->state.size() == nSpecies_
            ? session->state[i] : network_.species.get(i).getAmount();
        if (!std::isfinite(state)) {
            throw std::runtime_error("SSA requires finite initial species counts");
        }
        const bool isContinuousRateRuleState =
            hasContinuousRateRules &&
            i < hybridPlan.continuousSpecies.size() &&
            hybridPlan.continuousSpecies[i];
        if (!isContinuousRateRuleState && state < 0.0) {
            throw std::runtime_error("SSA requires non-negative initial species counts");
        }
        y[i] = participatesInSsa[i] ? std::round(state) : state;
    }
    std::vector<bool> everPopulated(nSpecies_, false);
    for (std::size_t i = 0; i < nSpecies_; ++i) {
        everPopulated[i] = y[i] > 0.0;
    }
    const auto everPopulatedCount = [&]() {
        return static_cast<std::size_t>(std::count(
            everPopulated.begin(), everPopulated.end(), true));
    };
    const auto markCurrentPopulations = [&]() {
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            if (y[i] > 0.0) everPopulated[i] = true;
        }
    };

    const double tOrigin = opts.tStart;
    const double horizon = opts.tEnd - tOrigin;
    double tau = 0.0;
    const auto absTime = [&](double localT) {
        return localT >= horizon ? opts.tEnd : (tOrigin + localT);
    };

    // Exact delayed-expression (delay(expr, tau)) CTMC history tracking:
    // because the discrete state trajectory is piecewise-constant between
    // jumps, any propensity reading delay(expr, d) is also piecewise-constant
    // and changes only at jumps and at future knot times t_jump + d.
    std::vector<double> ssaExprDelays;
    if (hasPositiveExpressionDelay_ && !hasDynamicExpressionDelay_) {
        for (const double d : historyDelays_) {
            if (d > 0.0 && std::isfinite(d)) ssaExprDelays.push_back(d);
        }
        std::sort(ssaExprDelays.begin(), ssaExprDelays.end());
        ssaExprDelays.erase(
            std::unique(ssaExprDelays.begin(), ssaExprDelays.end()),
            ssaExprDelays.end());
    }
    const bool trackExprDelayHistory = !ssaExprDelays.empty() && session != nullptr;
    std::priority_queue<double, std::vector<double>, std::greater<double>> exprDelayKnots;
    const auto pushExprDelayKnots = [&](double atAbsTime) {
        if (!trackExprDelayHistory) return;
        for (const double d : ssaExprDelays) {
            double knot = atAbsTime + d;
            if (knot - d < atAbsTime) {
                knot = std::nextafter(knot, std::numeric_limits<double>::infinity());
            }
            if (knot > tOrigin && knot <= opts.tEnd) {
                exprDelayKnots.push(knot);
            }
        }
    };
    const auto recordSsaDelayState = [&](double atAbsTime) {
        if (!trackExprDelayHistory) return;
        session->piecewiseConstantHistory = true;
        if (!session->history.empty() &&
            std::abs(session->history.back().time - atAbsTime) <= 1e-15 * std::max(1.0, std::abs(atAbsTime))) {
            session->history.back().state = y;
            session->history.back().parameters = session->eventParameterValues;
        } else {
            SimulationSession::HistoryPoint point;
            point.time = atAbsTime;
            point.state = y;
            point.derivative.assign(nSpecies_, 0.0);
            point.parameters = session->eventParameterValues;
            session->history.push_back(std::move(point));
        }
        pushExprDelayKnots(atAbsTime);
    };
    if (trackExprDelayHistory) {
        session->piecewiseConstantHistory = true;
        for (const auto& pt : session->history) {
            pushExprDelayKnots(pt.time);
        }
        recordSsaDelayState(tOrigin);
    }
    std::vector<double> continuousRates(hasContinuousRateRules ? nSpecies_ : 0, 0.0);
    const std::vector<double>* continuousRatesPtr =
        hasContinuousRateRules ? &continuousRates : nullptr;
    const std::vector<bool>* continuousSpeciesPtr =
        hasContinuousRateRules ? &hybridPlan.continuousSpecies : nullptr;
    const auto recomputeContinuousRates = [&]() {
        if (!hasContinuousRateRules) return;
        std::fill(continuousRates.begin(), continuousRates.end(), 0.0);
        const double tNow = absTime(tau);
        for (const std::size_t r : rateRuleRxnIndices) {
            const auto& rxn = compiledRxns_[r];
            const double rate =
                (rxn.isFunctional && rxn.functionalRateExpr.has_value())
                    ? eventValue(*rxn.functionalRateExpr, tNow, y.data())
                    : rxn.rateConstant;
            const std::size_t prod = rxn.productIndices.front();
            if (!fixedSpecies_[prod]) {
                continuousRates[prod] += rate;
            }
        }
    };
    const auto advanceContinuous = [&](double targetLocal) -> bool {
        if (!hasContinuousRateRules || targetLocal <= tau) return false;
        const double dt = targetLocal - tau;
        bool moved = false;
        for (const std::size_t s : continuousSpeciesIndices) {
            if (!fixedSpecies_[s] && continuousRates[s] != 0.0) {
                y[s] += continuousRates[s] * dt;
                if (y[s] > 0.0) everPopulated[s] = true;
                moved = true;
            }
        }
        return moved;
    };
    recomputeContinuousRates();

    std::vector<bool> triggerHeld(nativeEvents_.size(), false);
    const auto queueEventAt = [&](std::size_t index, double instant) {
        const auto& event = nativeEvents_[index];
        PendingEvent pending;
        pending.event = index;
        pending.executionTime = instant + eventDelay(event, instant, y.data());
        if (event.useValuesFromTriggerTime) {
            pending.values = eventValues(event, instant, y.data());
        }
        triggerRoseAt_[index] = instant;
        pendingEvents_.push_back(std::move(pending));
    };
    const auto syncTriggerHeldForAdvance = [&](double instant) {
        if (nativeEvents_.empty()) return;
        const bool advancing = instant < opts.tEnd;
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            triggerHeld[index] = advancing
                ? triggerHoldsAtRightLimit(nativeEvents_[index].trigger, instant,
                                           y.data(), continuousRatesPtr,
                                           continuousSpeciesPtr)
                : triggerHolds(nativeEvents_[index].trigger, instant, y.data());
        }
        if (advancing) {
            pruneNonPersistentEvents(instant, y, true, continuousRatesPtr,
                                     continuousSpeciesPtr);
        }
    };
    const auto applyEventsWithHistory = [&](double atTime) -> bool {
        auto* sessionPtr = activeSimulationSession_;
        std::unordered_map<std::string, double> preEventValues;
        std::vector<double> preY;
        const bool trackPreJump =
            sessionPtr != nullptr && !opts.isolatedTrajectory &&
            (!pendingEvents_.empty() || !nativeEvents_.empty() ||
             !periodicEventClocks_.empty());
        if (trackPreJump) {
            preEventValues = sessionPtr->eventParameterValues;
            preY = y;
        }
        const bool applied = applyDueEvents(
            atTime, y, continuousRatesPtr, continuousSpeciesPtr);
        if (applied) {
            markCurrentPopulations();
            if (!opts.isolatedTrajectory && sessionPtr != nullptr) {
                if (trackPreJump &&
                    (sessionPtr->history.empty() ||
                     std::abs(sessionPtr->history.back().time - atTime) > 1e-14)) {
                    // Record pre-event parameters at atTime before the jump
                    // so historyParametersAt() keeps step discontinuities exact.
                    const auto postEventValues = sessionPtr->eventParameterValues;
                    sessionPtr->eventParameterValues = std::move(preEventValues);
                    recordHistoryPoint(atTime, preY);
                    sessionPtr->eventParameterValues = postEventValues;
                }
                recordHistoryJump(atTime, y);
            }
        }
        return applied;
    };
    std::vector<double> tStartOutputState = y;
    std::size_t tStartEverPopulated = everPopulatedCount();
    if (!opts.continueSimulation) {
        std::vector<bool> holdsAtStartList(nativeEvents_.size(), false);
        std::vector<bool> queuedAtStart(nativeEvents_.size(), false);
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            const auto& event = nativeEvents_[index];
            holdsAtStartList[index] =
                triggerHolds(event.trigger, opts.tStart, y.data());
            if (!event.initialValue && holdsAtStartList[index]) {
                queueEventAt(index, opts.tStart);
                queuedAtStart[index] = true;
            }
        }
        if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                           continuousSpeciesPtr)) {
            markCurrentPopulations();
            recomputeContinuousRates();
        }
        tStartOutputState = y;
        tStartEverPopulated = everPopulatedCount();
        if (!opts.isolatedTrajectory) {
            recordHistoryPoint(opts.tStart, tStartOutputState);
        }
        for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
            if (queuedAtStart[index] || triggerRoseAt_[index] >= opts.tStart) continue;
            const auto& event = nativeEvents_[index];
            const bool holdsRight =
                opts.tEnd > opts.tStart &&
                triggerHoldsAtRightLimit(event.trigger, opts.tStart, y.data(),
                                         continuousRatesPtr,
                                         continuousSpeciesPtr);
            if (!holdsAtStartList[index] && holdsRight) {
                queueEventAt(index, opts.tStart);
            }
        }
        if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                           continuousSpeciesPtr)) {
            markCurrentPopulations();
            recomputeContinuousRates();
            if (!opts.isolatedTrajectory) {
                recordHistoryJump(opts.tStart, y);
            }
        }
        syncTriggerHeldForAdvance(opts.tStart);
    } else {
        if (interventionPreState_ != nullptr &&
            interventionPreState_->size() == nSpecies_ && !nativeEvents_.empty()) {
            std::vector<bool> heldBefore;
            evaluatePreInterventionHeldBefore(opts.tStart, heldBefore);
            pruneNonPersistentEvents(opts.tStart, y, false, continuousRatesPtr,
                                     continuousSpeciesPtr);
            retestTriggers(opts.tStart, y, heldBefore);
            if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                               continuousSpeciesPtr)) {
                markCurrentPopulations();
                recomputeContinuousRates();
            }
        }
        tStartOutputState = y;
        tStartEverPopulated = everPopulatedCount();
        if (!opts.isolatedTrajectory) {
            recordHistoryPoint(opts.tStart, tStartOutputState);
        }
        // A strict trigger that was false at the closed endpoint of the
        // previous stage (e.g. `time > 1` resumed at `t_start = 1`) becomes
        // true immediately at the right limit `t_start+` once the horizon
        // advances. Queue any such unhandled rising edge before marking
        // `triggerHeld` from the right limit.
        if (opts.tEnd > opts.tStart) {
            for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
                if (triggerRoseAt_[index] >= opts.tStart) continue;
                const auto& event = nativeEvents_[index];
                const bool holdsAtStart =
                    triggerHolds(event.trigger, opts.tStart, y.data());
                const bool holdsRight = triggerHoldsAtRightLimit(
                    event.trigger, opts.tStart, y.data(), continuousRatesPtr,
                    continuousSpeciesPtr);
                if (!holdsAtStart && holdsRight) {
                    queueEventAt(index, opts.tStart);
                }
            }
            if (applyDueEvents(opts.tStart, y, continuousRatesPtr,
                               continuousSpeciesPtr)) {
                markCurrentPopulations();
                recomputeContinuousRates();
                if (!opts.isolatedTrajectory) {
                    recordHistoryJump(opts.tStart, y);
                }
            }
        }
        syncTriggerHeldForAdvance(opts.tStart);
    }
    const bool stopAtInitial =
        stopIfExpr.has_value() &&
        stopConditionMet(*stopIfExpr, opts.tStart, tStartOutputState);
    if (stopAtInitial && times.front() != opts.tStart) {
        times.insert(times.begin(), opts.tStart);
    }

    OdeResult result;
    result.timePoints.reserve(times.size() + 1);
    result.concentrations.reserve(times.size() + 1);

    std::size_t nextOutputTime = 0;
    std::size_t ssaStepCount = 0;  // track internal SSA steps for output_step_interval
    std::size_t stagnantTimeSteps = 0;
    std::size_t stagnantProgressWindows = 0;
    double lastProgressCheckTau = tau;
    bool stoppedEarly = false;
    bool hitMaxSteps = false;
    bool hitMaxFiringEvents = false;
    bool hitStopIf = stopAtInitial;

    // Express output samples in the local [0, horizon] coordinate so neither
    // sample ordering nor deadline comparison is inflated by a large clock origin.
    std::vector<double> localTimes(times.size());
    if (!explicitTimes && !times.empty()) {
        const std::size_t nIntervals = times.size() - 1;
        for (std::size_t i = 0; i < times.size(); ++i) {
            localTimes[i] = (i == nIntervals)
                ? horizon
                : (horizon * static_cast<double>(i) / static_cast<double>(nIntervals));
        }
    } else {
        for (std::size_t i = 0; i < times.size(); ++i) {
            localTimes[i] = times[i] - tOrigin;
        }
    }

    const auto localSampleTol = [](double a, double b) {
        return 64.0 * std::numeric_limits<double>::epsilon() *
               std::max({1e-12, std::abs(a), std::abs(b)});
    };
    const double eventDeadlineTol =
        16.0 * std::numeric_limits<double>::epsilon() * horizon;
    double lastRecordedLocalTime = -std::numeric_limits<double>::infinity();

    const auto pushScheduledSample = [&](std::size_t sampleIdx) {
        const double sampleTime = times[sampleIdx];
        const double sampleLocal = localTimes[sampleIdx];
        result.timePoints.push_back(sampleTime);
        if (!hasContinuousRateRules || sampleLocal <= tau) {
            result.concentrations.push_back(y);
        } else {
            std::vector<double> sample = y;
            const double dt = sampleLocal - tau;
            for (const std::size_t s : continuousSpeciesIndices) {
                if (!fixedSpecies_[s] && continuousRates[s] != 0.0) {
                    sample[s] += continuousRates[s] * dt;
                }
            }
            result.concentrations.push_back(std::move(sample));
        }
        result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
        lastRecordedLocalTime = sampleLocal;
    };

    const auto appendScheduledBefore = [&](double untilLocal) -> bool {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <
                   untilLocal - localSampleTol(localTimes[nextOutputTime], untilLocal)) {
            const std::size_t pushedIdx = nextOutputTime;
            pushScheduledSample(pushedIdx);
            ++nextOutputTime;
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, times[pushedIdx],
                                 result.concentrations.back())) {
                stoppedEarly = true;
                advanceContinuous(localTimes[pushedIdx]);
                tau = localTimes[pushedIdx];
                return true;
            }
        }
        return false;
    };

    const auto appendScheduledThrough = [&](double untilLocal) -> bool {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <=
                   untilLocal + localSampleTol(localTimes[nextOutputTime], untilLocal)) {
            const std::size_t pushedIdx = nextOutputTime;
            pushScheduledSample(pushedIdx);
            ++nextOutputTime;
            if (stopIfExpr.has_value() &&
                stopConditionMet(*stopIfExpr, times[pushedIdx],
                                 result.concentrations.back())) {
                stoppedEarly = true;
                advanceContinuous(localTimes[pushedIdx]);
                tau = localTimes[pushedIdx];
                return true;
            }
        }
        return false;
    };

    const auto appendEventState = [&]() {
        if (result.timePoints.empty() ||
            std::abs(tau - lastRecordedLocalTime) >
                localSampleTol(tau, lastRecordedLocalTime)) {
            result.timePoints.push_back(absTime(tau));
            result.concentrations.push_back(y);
            result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
            lastRecordedLocalTime = tau;
        } else {
            // An event may land exactly on an explicit output time.  The
            // sample at that instant represents the post-event state.
            result.concentrations.back() = y;
            result.everPopulatedSpeciesCounts.back() = everPopulatedCount();
        }
    };

    // Propensity table and either prefix sums (small networks) or a Fenwick
    // tree (networks using the dependency graph) so per-event updates and
    // selection are O(deg * log R) instead of O(R).  Periodic exact rebuilds
    // guarantee zero floating-point drift (Hlavacek #123).
    const std::size_t nRxns = compiledRxns_.size();
    bool hasUnexpectedEventParams = false;
    if (session && !session->eventParameterValues.empty()) {
        for (const auto& [paramName, _] : session->eventParameterValues) {
            if (ssaFastPlan_.eventMutatedParams.count(paramName) == 0) {
                hasUnexpectedEventParams = true;
                break;
            }
        }
    }
    const bool useFastSsaPlan =
        ssaFastPlan_.valid &&
        !hillExhaustionModeActive_ &&
        !hasUnexpectedEventParams;
    constexpr std::size_t dependencyGraphThreshold = 64;
    const bool useDependencyGraph = !useFastSsaPlan && (nRxns > dependencyGraphThreshold);
    auto& propensities = scratch.propensities;
    auto& prefixSums = scratch.prefixSums;
    auto& fenwickTree = scratch.fenwickTree;
    auto& propensityTree = scratch.propensityTree;
    propensities.resize(nRxns);
    if (!useFastSsaPlan) {
        if (!useDependencyGraph) {
            prefixSums.resize(nRxns);
        } else {
            fenwickTree.resize(nRxns + 1);
        }
    }
    std::size_t fenwickBitMask = 1;
    while ((fenwickBitMask << 1) <= nRxns) {
        fenwickBitMask <<= 1;
    }
    // Functional-rate coefficients are re-evaluated from the current state,
    // so they stay local to this trajectory; only the value tables are reused.
    std::vector<double> rateCoefficients;
    if (hasFunctionalRates_) {
        rateCoefficients.resize(nRxns);
        for (std::size_t r = 0; r < nRxns; ++r) {
            rateCoefficients[r] = compiledRxns_[r].rateConstant;
        }
    }
    const auto rateCoefficientFor = [&](std::size_t r) {
        return compiledRxns_[r].isFunctional
                   ? rateCoefficients[r]
                   : compiledRxns_[r].rateConstant;
    };
    double totalPropensity = 0.0;
    double peakTotalPropensity = 0.0;
    std::size_t fenwickUpdatesSinceRebuild = 0;
    constexpr std::size_t kFenwickRebuildInterval = 4096;

    auto rebuildFenwickExact = [&]() {
        std::fill(fenwickTree.begin(), fenwickTree.end(), 0.0);
        double exactTotal = 0.0;
        for (std::size_t r = 0; r < nRxns; ++r) {
            const double p = propensities[r];
            exactTotal += p;
            const std::size_t idx = r + 1;
            fenwickTree[idx] += p;
            const std::size_t parent = idx + (idx & (~idx + 1));
            if (parent <= nRxns) {
                fenwickTree[parent] += fenwickTree[idx];
            }
        }
        totalPropensity = exactTotal;
        peakTotalPropensity = exactTotal;
        fenwickUpdatesSinceRebuild = 0;
    };

    auto updateFenwickPoint = [&](std::size_t r, double newProp) {
        const double delta = newProp - propensities[r];
        if (delta == 0.0) return;
        propensities[r] = newProp;
        totalPropensity += delta;
        if (totalPropensity > peakTotalPropensity) {
            peakTotalPropensity = totalPropensity;
        }
        for (std::size_t idx = r + 1; idx <= nRxns; idx += idx & (~idx + 1)) {
            fenwickTree[idx] += delta;
        }
    };

    auto computePropensityFast = [&](std::size_t r,
                                     const double* statePtr,
                                     double rateCoef) -> double {
        const SsaFastRxn& fr = ssaFastPlan_.fastRxns[r];
        if (fr.kind > 3) {
            return computePropensity(compiledRxns_[r], y, rateCoef);
        }
        if (!std::isfinite(rateCoef)) {
            throw std::runtime_error("SSA produced a non-finite reaction propensity");
        }
        if (rateCoef <= 0.0) {
            return 0.0;
        }
        double prop = rateCoef;
        if (fr.kind == 1) {
            const double p0 = statePtr[fr.r0];
            if (!std::isfinite(p0)) {
                throw std::runtime_error("SSA produced a non-finite reaction propensity");
            }
            prop *= std::max(0.0, p0);
        } else if (fr.kind == 2) {
            const double p0 = statePtr[fr.r0];
            const double p1 = statePtr[fr.r1];
            if (!std::isfinite(p0) || !std::isfinite(p1)) {
                throw std::runtime_error("SSA produced a non-finite reaction propensity");
            }
            prop = (prop * std::max(0.0, p0)) * std::max(0.0, p1);
        } else if (fr.kind == 3) {
            const double p0 = statePtr[fr.r0];
            if (!std::isfinite(p0)) {
                throw std::runtime_error("SSA produced a non-finite reaction propensity");
            }
            prop = (prop * std::max(0.0, p0)) * std::max(0.0, p0 - 1.0);
        }
        if (!std::isfinite(prop)) {
            throw std::runtime_error("SSA produced a non-finite reaction propensity");
        }
        return std::max(0.0, prop);
    };

    auto recomputeAll = [&]() {
        if (useFastSsaPlan) {
            const double* statePtr = y.data();
            if (hasFunctionalRates_) {
                updateGroups(statePtr, scratch.groupValues);
                const double* obsPtr = scratch.groupValues.data();
                for (const auto r : functionalRxnIndices_) {
                    const std::uint32_t vmIdx = ssaFastPlan_.rxnFuncVmIdx[r];
                    if (vmIdx != UINT32_MAX) {
                        double rate = 0.0;
                        ssaFastPlan_.funcVms[vmIdx].eval(obsPtr, statePtr, rate);
                        if (!std::isfinite(rate)) {
                            throw std::runtime_error(
                                "SSA produced a non-finite functional rate coefficient for reaction " +
                                std::to_string(r + 1));
                        }
                        rateCoefficients[r] = rate;
                    }
                }
                if (!ssaFastPlan_.fallbackFunctionalRxns.empty()) {
                    evaluateFunctionalRateCoefficients(
                        absTime(tau), statePtr, rateCoefficients.data(), scratch.groupValues, true,
                        /*discreteReactantCounts=*/true, /*preferLiveEventParameters=*/true,
                        &ssaFastPlan_.fallbackFunctionalRxns, /*skipUpdateGroups=*/true);
                }
            }
            for (std::size_t r = 0; r < nRxns; ++r) {
                if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) {
                    propensities[r] = 0.0;
                } else {
                    propensities[r] = computePropensityFast(r, statePtr, rateCoefficientFor(r));
                }
            }
            propensityTree.assign(propensities);
            totalPropensity = propensityTree.total();
            peakTotalPropensity = totalPropensity;
            fenwickUpdatesSinceRebuild = 0;
            return;
        }
        if (hasFunctionalRates_) {
            evaluateFunctionalRateCoefficients(
                absTime(tau), y.data(), rateCoefficients.data(), scratch.groupValues, true,
                /*discreteReactantCounts=*/true);
        }
        totalPropensity = 0.0;
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) {
                propensities[r] = 0.0;
            } else {
                const double rateCoef = rateCoefficientFor(r);
                propensities[r] = computePropensity(
                    compiledRxns_[r], y, rateCoef);
            }
            totalPropensity += propensities[r];
            if (!useDependencyGraph) {
                prefixSums[r] = totalPropensity;
            }
        }
        if (useDependencyGraph) {
            rebuildFenwickExact();
        }
    };

    recomputeAll();

    // Species -> reactions whose propensity reads that species.  A propensity
    // consults only reactantIndices (see computePropensity), so firing a
    // reaction can only change propensities of reactions sharing a species
    // with its reactants or products.  Every other stored propensity is
    // already exact, and is what recomputeAll would re-derive.
    auto& depOffset = scratch.depOffset;
    auto& depReactions = scratch.depReactions;
    if (useDependencyGraph) {
        depOffset.assign(nSpecies_ + 1, 0);
        for (const auto& rxn : compiledRxns_) {
            if (hasContinuousRateRules && rxn.isRateRuleChannel) continue;
            for (const auto idx : rxn.reactantIndices) {
                assert(idx < nSpecies_);
                ++depOffset[idx + 1];
            }
        }
        for (std::size_t i = 0; i < nSpecies_; ++i) {
            depOffset[i + 1] += depOffset[i];
        }
        depReactions.resize(depOffset[nSpecies_]);
        std::vector<std::size_t> cursor(depOffset.begin(),
                                        depOffset.end() - 1);
        for (std::size_t r = 0; r < nRxns; ++r) {
            if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) continue;
            for (const auto idx : compiledRxns_[r].reactantIndices) {
                depReactions[cursor[idx]++] = r;
            }
        }
    }

    auto refreshAffectedFast = [&](std::size_t firedIndex, bool stateClamped) {
        const SsaFastRxn& firedFast = ssaFastPlan_.fastRxns[firedIndex];
        double* obsPtr = scratch.groupValues.data();
        const double* statePtr = y.data();
        if (hasFunctionalRates_) {
            if (!stateClamped && (firedFast.flags & 2u) == 0u) {
                const std::uint32_t ob = ssaFastPlan_.rxnObsOffsets[firedIndex];
                const std::uint32_t oe = ssaFastPlan_.rxnObsOffsets[firedIndex + 1];
                const std::uint32_t* oIdx = ssaFastPlan_.rxnObsIndices.data();
                const double* oDel = ssaFastPlan_.rxnObsDeltas.data();
                for (std::uint32_t k = ob; k < oe; ++k) {
                    obsPtr[oIdx[k]] += oDel[k];
                }
            } else {
                updateGroups(statePtr, scratch.groupValues);
                obsPtr = scratch.groupValues.data();
            }
            if (!ssaFastPlan_.fallbackFunctionalRxns.empty()) {
                evaluateFunctionalRateCoefficients(
                    absTime(tau), statePtr, rateCoefficients.data(), scratch.groupValues, true,
                    /*discreteReactantCounts=*/true, /*preferLiveEventParameters=*/true,
                    &ssaFastPlan_.fallbackFunctionalRxns, /*skipUpdateGroups=*/true);
            }
        }
        const std::uint32_t db = ssaFastPlan_.depOffsets[firedIndex];
        const std::uint32_t de = ssaFastPlan_.depOffsets[firedIndex + 1];
        const std::uint32_t* deps = ssaFastPlan_.depTargets.data();
        const std::uint32_t* vmIdxMap = ssaFastPlan_.rxnFuncVmIdx.data();
        const SsaFunctionalVm* vms = ssaFastPlan_.funcVms.data();
        const SsaFastRxn* fastRxns = ssaFastPlan_.fastRxns.data();
        for (std::uint32_t p = db; p < de; ++p) {
            const std::uint32_t r = deps[p];
            if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) continue;
            const SsaFastRxn& fr = fastRxns[r];
            double rateCoef = fr.rateConstant;
            if ((fr.flags & 1u) != 0u) {
                const std::uint32_t vmIdx = vmIdxMap[r];
                if (vmIdx != UINT32_MAX) {
                    double rate = 0.0;
                    vms[vmIdx].eval(obsPtr, statePtr, rate);
                    if (!std::isfinite(rate)) {
                        throw std::runtime_error(
                            "SSA produced a non-finite functional rate coefficient for reaction " +
                            std::to_string(static_cast<std::size_t>(r) + 1));
                    }
                    rateCoefficients[r] = rate;
                }
                rateCoef = rateCoefficients[r];
            }
            const double newProp = computePropensityFast(r, statePtr, rateCoef);
            const double delta = newProp - propensities[r];
            if (delta != 0.0) {
                propensities[r] = newProp;
                propensityTree.add(r, delta);
                totalPropensity = propensityTree.total();
                if (totalPropensity > peakTotalPropensity) {
                    peakTotalPropensity = totalPropensity;
                }
            }
        }
        ++fenwickUpdatesSinceRebuild;
        if (fenwickUpdatesSinceRebuild >= kFenwickRebuildInterval ||
            totalPropensity <= 0.0 ||
            totalPropensity < 0.01 * peakTotalPropensity) {
            if (hasFunctionalRates_) {
                updateGroups(statePtr, scratch.groupValues);
            }
            propensityTree.assign(propensities);
            totalPropensity = propensityTree.total();
            peakTotalPropensity = totalPropensity;
            fenwickUpdatesSinceRebuild = 0;
        }
    };

    auto refreshAffected = [&](std::size_t firedIndex) {
        const auto& fired = compiledRxns_[firedIndex];
        if (hasFunctionalRates_) {
            // An observable-backed function may read any species in the
            // model, so refresh every functional coefficient after a state
            // change. Constant-rate reactions retain dependency-indexed work.
            evaluateFunctionalRateCoefficients(
                absTime(tau), y.data(), rateCoefficients.data(), scratch.groupValues, true,
                /*discreteReactantCounts=*/true);
            for (const auto r : functionalRxnIndices_) {
                if (hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel) continue;
                const double newProp = computePropensity(
                    compiledRxns_[r], y, rateCoefficients[r]);
                updateFenwickPoint(r, newProp);
            }
        }
        auto refreshSpecies = [&](std::size_t speciesIndex) {
            for (std::size_t p = depOffset[speciesIndex];
                 p < depOffset[speciesIndex + 1]; ++p) {
                const std::size_t r = depReactions[p];
                if (!compiledRxns_[r].isFunctional &&
                    !(hasContinuousRateRules && compiledRxns_[r].isRateRuleChannel)) {
                    const double newProp = computePropensity(
                        compiledRxns_[r], y, rateCoefficientFor(r));
                    updateFenwickPoint(r, newProp);
                }
            }
        };
        for (const auto idx : fired.reactantIndices) {
            refreshSpecies(idx);
        }
        for (const auto idx : fired.productIndices) {
            refreshSpecies(idx);
        }
        ++fenwickUpdatesSinceRebuild;
        if (fenwickUpdatesSinceRebuild >= kFenwickRebuildInterval ||
            totalPropensity <= 0.0 ||
            totalPropensity < 0.01 * peakTotalPropensity) {
            rebuildFenwickExact();
        }
    };

    // Record initial state (only samples exactly at t_start receive startup state)
    if (opts.outputStepInterval == 0 || explicitTimes) {
        while (nextOutputTime < times.size() &&
               localTimes[nextOutputTime] <= 0.0) {
            result.timePoints.push_back(times[nextOutputTime]);
            result.concentrations.push_back(tStartOutputState);
            result.everPopulatedSpeciesCounts.push_back(tStartEverPopulated);
            lastRecordedLocalTime = localTimes[nextOutputTime];
            ++nextOutputTime;
        }
    } else {
        result.timePoints.push_back(opts.tStart);
        result.concentrations.push_back(tStartOutputState);
        result.everPopulatedSpeciesCounts.push_back(tStartEverPopulated);
        lastRecordedLocalTime = 0.0;
    }

    // Initial-state checks use the rounded molecule-count state and run before
    // any RNG draws. The initial row was scheduled above when explicit times
    // omitted t_start.
    if (stopAtInitial) {
        stoppedEarly = true;
    } else if (opts.maxSimStepsSpecified && opts.maxSimSteps == 0) {
        stoppedEarly = true;
        hitMaxSteps = true;
    }

    // Main SSA loop in local elapsed time tau in [0, horizon]
    while (tau <= horizon && !stoppedEarly) {
        // Record scheduled output points as events advance the trajectory.
        if (tau > 0.0 && (opts.outputStepInterval == 0 || explicitTimes)) {
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
                break;
            }
        }

        // Check if we've passed the end time or reached the event/step cap
        if (opts.maxSimSteps > 0 && ssaStepCount >= opts.maxSimSteps) {
            stoppedEarly = true;
            hitMaxSteps = true;
            break;
        }
        double nextPendingCompletionLocal = std::numeric_limits<double>::infinity();
        if (session) {
            for (const auto& pending : session->pendingCompletions) {
                nextPendingCompletionLocal =
                    std::min(nextPendingCompletionLocal, pending.localOffset(tOrigin));
            }
        }
        double nextNativeEventLocal = std::numeric_limits<double>::infinity();
        for (const auto& pending : pendingEvents_) {
            if (pending.executionTime <= opts.tEnd) {
                nextNativeEventLocal =
                    std::min(nextNativeEventLocal, pending.executionTime - tOrigin);
            }
        }
        const double nextTimeTriggerAbs = nativeEvents_.empty()
            ? std::numeric_limits<double>::infinity()
            : nextSsaTimeTriggerTime(absTime(tau), opts.tEnd, y, triggerHeld,
                                     continuousRatesPtr, continuousSpeciesPtr);
        const double nextTimeTriggerLocal = std::isfinite(nextTimeTriggerAbs)
            ? (nextTimeTriggerAbs - tOrigin)
            : std::numeric_limits<double>::infinity();
        double nextExprDelayKnotLocal = std::numeric_limits<double>::infinity();
        if (trackExprDelayHistory) {
            const double curAbs = absTime(tau);
            const double knotTol = 1e-15 * std::max(1.0, std::abs(curAbs));
            while (!exprDelayKnots.empty() && exprDelayKnots.top() <= curAbs + knotTol) {
                exprDelayKnots.pop();
            }
            if (!exprDelayKnots.empty()) {
                nextExprDelayKnotLocal = exprDelayKnots.top() - tOrigin;
            }
        }
        // Delayed reaction completions use exact local deadlines (never released
        // early past the segment horizon); native event clocks retain a narrow
        // span-scaled rounding allowance at the segment endpoint.
        double nextWakeupLocal = std::numeric_limits<double>::infinity();
        if (nextPendingCompletionLocal <= horizon) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextPendingCompletionLocal);
        }
        if (nextExprDelayKnotLocal <= horizon) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextExprDelayKnotLocal);
        }
        if (nextNativeEventLocal <= horizon + eventDeadlineTol) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextNativeEventLocal);
        }
        if (nextTimeTriggerLocal <= horizon + eventDeadlineTol) {
            nextWakeupLocal = std::min(nextWakeupLocal, nextTimeTriggerLocal);
        }
        if (tau >= horizon && !std::isfinite(nextWakeupLocal)) {
            break;
        }
        double nextReactionLocal = std::numeric_limits<double>::infinity();
        if (!std::isfinite(totalPropensity)) {
            throw std::runtime_error(
                "SSA total propensity overflowed finite range");
        }
        if (tau < horizon && totalPropensity > 0.0) {
            if (session) {
                if (!session->ssaHazardInitialized) {
                    double r1 = uniform(rng);
                    while (r1 == 0.0 || r1 == 1.0) r1 = uniform(rng);
                    session->ssaRemainingHazard = -std::log(r1);
                    session->ssaHazardInitialized = true;
                }
                nextReactionLocal = tau + session->ssaRemainingHazard / totalPropensity;
            } else {
                double r1 = uniform(rng);
                while (r1 == 0.0 || r1 == 1.0) r1 = uniform(rng);
                nextReactionLocal = tau - std::log(r1) / totalPropensity;
            }
            if (!std::isfinite(nextReactionLocal)) {
                throw std::runtime_error(
                    "SSA waiting time became non-finite due to extreme propensity");
            }
        }

        if (nextWakeupLocal <= nextReactionLocal && std::isfinite(nextWakeupLocal)) {
            const double clampedWakeupLocal = std::min(nextWakeupLocal, horizon);
            const double prevTau = tau;
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledBefore(clampedWakeupLocal)) {
                    hitStopIf = true;
                    if (session && totalPropensity > 0.0) {
                        session->ssaRemainingHazard = std::max(
                            0.0, session->ssaRemainingHazard -
                                     totalPropensity * std::max(0.0, tau - prevTau));
                    }
                    break;
                }
            }
            if (session && totalPropensity > 0.0) {
                session->ssaRemainingHazard = std::max(
                    0.0, session->ssaRemainingHazard -
                             totalPropensity * std::max(0.0, clampedWakeupLocal - prevTau));
            }
            advanceContinuous(nextWakeupLocal);
            tau = clampedWakeupLocal;
            const double tNow = absTime(tau);
            std::vector<bool> heldBefore = triggerHeld;
            // Fire any affine-in-time / continuous-clock triggers that cross at tNow.
            if (!nativeEvents_.empty()) {
                for (std::size_t index = 0; index < nativeEvents_.size(); ++index) {
                    const auto& event = nativeEvents_[index];
                    const bool holdsAt = triggerHolds(event.trigger, tNow, y.data());
                    const bool holdsRight =
                        (tau < horizon)
                            ? triggerHoldsAtRightLimit(event.trigger, tNow, y.data(),
                                                       continuousRatesPtr,
                                                       continuousSpeciesPtr)
                            : holdsAt;
                    if (!heldBefore[index] && (holdsAt || holdsRight)) {
                        queueEventAt(index, tNow);
                        heldBefore[index] = true;
                    } else if (heldBefore[index] && !holdsAt && !holdsRight) {
                        heldBefore[index] = false;
                    }
                }
                pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                         continuousSpeciesPtr);
            }
            bool reactionCompletionApplied = false;
            std::vector<std::size_t> completed;
            if (session) {
                for (std::size_t i = 0;
                     i < session->pendingCompletions.size(); ++i) {
                    if (session->pendingCompletions[i].localOffset(tOrigin) <= tau) {
                        completed.push_back(i);
                    }
                }
            }
            std::sort(completed.rbegin(), completed.rend());
            for (const auto index : completed) {
                const auto pending = session->pendingCompletions[index];
                const auto& reaction = compiledRxns_[pending.reaction];
                reactionCompletionApplied = true;
                if (reaction.nonConsuming) {
                    for (const auto idx : reaction.reactantIndices) {
                        if (!fixedSpecies_[idx]) {
                            y[idx] -= pending.count;
                            if (y[idx] < 0.0) y[idx] = 0.0;
                        }
                    }
                }
                for (const auto idx : reaction.productIndices) {
                    if (!fixedSpecies_[idx]) {
                        y[idx] += pending.count;
                        everPopulated[idx] = true;
                    }
                }
                session->pendingCompletions.erase(
                    session->pendingCompletions.begin() +
                    static_cast<std::ptrdiff_t>(index));
            }
            if (reactionCompletionApplied && !nativeEvents_.empty()) {
                pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                         continuousSpeciesPtr);
                retestTriggers(tNow, y, heldBefore);
            }
            const bool eventApplied = applyEventsWithHistory(tNow);
            bool exprDelayKnotReached = false;
            if (trackExprDelayHistory) {
                const double knotTol = 1e-15 * std::max(1.0, std::abs(tNow));
                while (!exprDelayKnots.empty() && exprDelayKnots.top() <= tNow + knotTol) {
                    exprDelayKnots.pop();
                    exprDelayKnotReached = true;
                }
            }
            if (reactionCompletionApplied || eventApplied) {
                recordSsaDelayState(tNow);
            }
            if (reactionCompletionApplied || eventApplied || exprDelayKnotReached) {
                recomputeContinuousRates();
                recomputeAll();
            }
            syncTriggerHeldForAdvance(tNow);
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledThrough(tau)) {
                    hitStopIf = true;
                    break;
                }
            }
            if (stopIfExpr.has_value() && stopConditionMet(*stopIfExpr, tNow, y)) {
                stoppedEarly = true;
                hitStopIf = true;
            }
            continue;
        }

        if (nextReactionLocal > horizon) {
            const double prevTau = tau;
            if (opts.outputStepInterval == 0 || explicitTimes) {
                if (appendScheduledBefore(horizon)) {
                    hitStopIf = true;
                    if (session && totalPropensity > 0.0) {
                        session->ssaRemainingHazard = std::max(
                            0.0, session->ssaRemainingHazard -
                                     totalPropensity * std::max(0.0, tau - prevTau));
                    }
                    break;
                }
            }
            if (session && totalPropensity > 0.0) {
                session->ssaRemainingHazard = std::max(
                    0.0, session->ssaRemainingHazard -
                             totalPropensity * std::max(0.0, horizon - prevTau));
            }
            advanceContinuous(horizon);
            tau = horizon;
            break;
        }

        const double eventLocal = nextReactionLocal;
        if (eventLocal <= tau) {
            if (++stagnantTimeSteps >= 1024) {
                throw std::runtime_error(
                    "SSA time stagnation detected: reaction waiting time is below "
                    "floating-point clock precision");
            }
        } else {
            stagnantTimeSteps = 0;
        }
        if (opts.outputStepInterval == 0 || explicitTimes) {
            // Scheduled samples before the event see the pre-event state.
            const double prevTau = tau;
            if (appendScheduledBefore(eventLocal)) {
                hitStopIf = true;
                if (session && totalPropensity > 0.0) {
                    session->ssaRemainingHazard = std::max(
                        0.0, session->ssaRemainingHazard -
                                 totalPropensity * std::max(0.0, tau - prevTau));
                }
                break;
            }
        }
        const bool continuousAdvanced = advanceContinuous(eventLocal);
        tau = eventLocal;
        const double tNow = absTime(tau);
        if (session) {
            session->ssaHazardInitialized = false;
            session->ssaRemainingHazard = 0.0;
        }

        // Select next reaction
        double r2 = uniform(rng);
        double target = r2 * totalPropensity;
        std::size_t selectedRxn = nRxns;

        if (useFastSsaPlan) {
            selectedRxn = propensityTree.select(target);
            if (selectedRxn >= nRxns) {
                propensityTree.assign(propensities);
                totalPropensity = propensityTree.total();
                peakTotalPropensity = totalPropensity;
                fenwickUpdatesSinceRebuild = 0;
                if (totalPropensity > 0.0) {
                    selectedRxn = propensityTree.select(r2 * totalPropensity);
                    if (selectedRxn >= nRxns) {
                        for (std::size_t r = nRxns; r > 0; --r) {
                            if (propensities[r - 1] > 0.0) {
                                selectedRxn = r - 1;
                                break;
                            }
                        }
                    }
                }
            }
        } else if (useDependencyGraph) {
            auto selectFromFenwick = [&](double query) -> std::size_t {
                std::size_t idx = 0;
                double remaining = query;
                for (std::size_t bit = fenwickBitMask; bit > 0; bit >>= 1) {
                    const std::size_t next = idx + bit;
                    if (next <= nRxns && fenwickTree[next] < remaining) {
                        remaining -= fenwickTree[next];
                        idx = next;
                    }
                }
                while (idx < nRxns && propensities[idx] <= 0.0) {
                    ++idx;
                }
                return idx;
            };
            selectedRxn = selectFromFenwick(target);
            if (selectedRxn >= nRxns) {
                // Re-sum cleanly in case incremental Fenwick roundoff left
                // target slightly above the stored prefix sum.
                rebuildFenwickExact();
                if (totalPropensity > 0.0) {
                    selectedRxn = selectFromFenwick(r2 * totalPropensity);
                    if (selectedRxn >= nRxns) {
                        for (std::size_t r = nRxns; r > 0; --r) {
                            if (propensities[r - 1] > 0.0) {
                                selectedRxn = r - 1;
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            // First index whose prefix sum reaches the target (binary search
            // over a non-decreasing sequence of nonnegative propensities).
            std::size_t lo = 0;
            std::size_t hi = nRxns;
            while (lo < hi) {
                const std::size_t mid = lo + (hi - lo) / 2;
                if (prefixSums[mid] >= target) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            while (lo < nRxns && propensities[lo] <= 0.0) {
                ++lo;
            }
            if (lo >= nRxns && totalPropensity > 0.0) {
                for (std::size_t r = nRxns; r > 0; --r) {
                    if (propensities[r - 1] > 0.0) {
                        lo = r - 1;
                        break;
                    }
                }
            }
            selectedRxn = lo;
        }

        if (selectedRxn >= nRxns) {
            // Shouldn't happen unless totalPropensity dropped to 0 on rebuild
            stoppedEarly = true;
            break;
        }

        // Fire the selected reaction
        std::vector<bool> heldBefore;
        if (!nativeEvents_.empty()) {
            heldBefore = triggerHeld;
        }
        const auto& rxn = compiledRxns_[selectedRxn];
        bool stateClamped = false;
        constexpr double kMaxExactFloat64Int = 9007199254740992.0;  // 2^53
        if (rxn.delay > 0.0) {
            if (!rxn.nonConsuming) {
                for (const auto idx : rxn.reactantIndices) {
                    if (fixedSpecies_[idx]) continue;
                    if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                        throw std::runtime_error(
                            "SSA discrete population exceeds exact float64 integer "
                            "precision (2^53); cannot decrement without stagnation");
                    }
                    y[idx] -= 1.0;
                    if (y[idx] < 0.0) {
                        y[idx] = 0.0;
                        stateClamped = true;
                    }
                }
            }
            session->pendingCompletions.push_back({
                tOrigin + (tau + rxn.delay), tOrigin, tau + rxn.delay,
                selectedRxn, session->nextCompletionOrder++});
        } else if (useFastSsaPlan &&
                   ssaFastPlan_.fastRxns[selectedRxn].kind <= 3 &&
                   ssaFastPlan_.fastRxns[selectedRxn].nP <= 2 &&
                   (ssaFastPlan_.fastRxns[selectedRxn].flags & 2u) == 0u) {
            const SsaFastRxn& fr = ssaFastPlan_.fastRxns[selectedRxn];
            auto decrementFast = [&](std::uint32_t idx) {
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot decrement without stagnation");
                }
                y[idx] -= 1.0;
                if (y[idx] < 0.0) {
                    y[idx] = 0.0;
                    stateClamped = true;
                }
            };
            auto incrementFast = [&](std::uint32_t idx) {
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot increment without stagnation");
                }
                y[idx] += 1.0;
                everPopulated[idx] = true;
            };
            if (fr.kind >= 1 && (fr.fixedMask & 1u) == 0u) decrementFast(fr.r0);
            if (fr.kind >= 2 && (fr.fixedMask & 2u) == 0u) decrementFast(fr.r1);
            if (fr.nP >= 1 && (fr.fixedMask & 4u) == 0u) incrementFast(fr.p0);
            if (fr.nP == 2 && (fr.fixedMask & 8u) == 0u) incrementFast(fr.p1);
        } else {
            for (const auto idx : rxn.reactantIndices) {
                if (fixedSpecies_[idx]) continue;
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot decrement without stagnation");
                }
                y[idx] -= 1.0;
                if (y[idx] < 0.0) {
                    y[idx] = 0.0;
                    stateClamped = true;
                }
            }
            for (const auto idx : rxn.productIndices) {
                if (fixedSpecies_[idx]) continue;
                if (std::abs(y[idx]) >= kMaxExactFloat64Int) {
                    throw std::runtime_error(
                        "SSA discrete population exceeds exact float64 integer "
                        "precision (2^53); cannot increment without stagnation");
                }
                y[idx] += 1.0;
                everPopulated[idx] = true;
            }
        }

        if (opts.recordFirings) {
            const std::string rxnLabel = selectedRxn < network_.reactions.size()
                ? network_.reactions.all()[selectedRxn].getLabel()
                : std::string();
            result.firingLog.push_back(OdeResult::FiringLogEntry{
                tNow, selectedRxn, rxnLabel});
        }

        if (!nativeEvents_.empty()) {
            pruneNonPersistentEvents(tNow, y, false, continuousRatesPtr,
                                     continuousSpeciesPtr);
            retestTriggers(tNow, y, heldBefore);
        }
        const bool eventApplied = applyEventsWithHistory(tNow);
        recordSsaDelayState(tNow);
        recomputeContinuousRates();
        syncTriggerHeldForAdvance(tNow);

        // Recompute propensities.  On a network with a dependency graph only
        // reactions that read a species whose amount this event changed can
        // differ from the previous step, and the total is rebuilt over all
        // reactions in the original order; on a small network the whole table
        // is re-derived instead.  Both are bit-identical to each other.
        if (eventApplied || continuousAdvanced) {
            // Event assignments or continuous rateRule drift can modify species
            // outside the fired reaction's discrete stoichiometry, so refresh
            // the full propensity table (still using SsaFunctionalVm when active).
            recomputeAll();
        } else if (useFastSsaPlan) {
            refreshAffectedFast(selectedRxn, stateClamped);
        } else if (useDependencyGraph) {
            refreshAffected(selectedRxn);
        } else {
            recomputeAll();
        }

        if (opts.outputStepInterval == 0 || explicitTimes) {
            // Include an explicit sample that coincides with the event using
            // the post-event state.
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
                break;
            }
        }

        // output_step_interval: record output every N internal SSA steps
        ++ssaStepCount;
        if (!opts.maxSimStepsSpecified && (ssaStepCount % 100000) == 0) {
            const double progress = tau - lastProgressCheckTau;
            lastProgressCheckTau = tau;
            if (progress <= 0.0 || (horizon > 0.0 && progress < horizon * 1e-12)) {
                if (++stagnantProgressWindows >= 10) {
                    throw std::runtime_error(
                        "SSA progress stagnation detected: elapsed time advance is "
                        "negligible relative to simulation horizon (reaction rate too "
                        "stiff for exact SSA)");
                }
            } else {
                stagnantProgressWindows = 0;
            }
        }
        if (opts.outputStepInterval > 0 && !explicitTimes &&
            (ssaStepCount % opts.outputStepInterval) == 0) {
            result.timePoints.push_back(tNow);
            result.concentrations.push_back(y);
            result.everPopulatedSpeciesCounts.push_back(everPopulatedCount());
            lastRecordedLocalTime = tau;
        }

        if (stopIfExpr.has_value() &&
            stopConditionMet(*stopIfExpr, tNow, y)) {
            stoppedEarly = true;
            hitStopIf = true;
            break;
        }
        if (opts.recordFirings && opts.maxFiringEvents > 0 &&
            result.firingLog.size() >= opts.maxFiringEvents) {
            stoppedEarly = true;
            hitMaxFiringEvents = true;
            break;
        }
    }

    if (opts.outputStepInterval > 0 && !explicitTimes) {
        // Record final state at the actual stopping time.
        appendEventState();
    } else {
        if (!stoppedEarly) {
            tau = horizon;
            if (appendScheduledThrough(tau)) {
                hitStopIf = true;
            }
        } else {
            appendEventState();
        }
    }

    if (!opts.isolatedTrajectory) {
        recordHistoryPoint(absTime(tau), y);
    }

    // Compute observables (and nullary functions) for each time point
    result.observables.resize(result.timePoints.size());
    if (!opts.isolatedTrajectory) {
        result.functions.resize(result.timePoints.size());
    }
    for (std::size_t step = 0; step < result.timePoints.size(); ++step) {
        updateGroups(result.concentrations[step].data(), result.observables[step]);
        if (!opts.isolatedTrajectory) {
            updateFunctions(result.observables[step], result.timePoints[step],
                            result.functions[step], &result.concentrations[step]);
        }
    }
    result.eventCount = ssaStepCount;
    result.lastValidTime = result.timePoints.empty() ? opts.tStart : result.timePoints.back();
    if (hitMaxFiringEvents) {
        result.truncated = true;
        result.truncationReason = "maxFiringEvents";
    } else if (hitMaxSteps) {
        result.truncated = true;
        result.truncationReason = opts.maxEventsSpecified ? "maxEvents" : "maxSimSteps";
    } else if (hitStopIf) {
        result.stoppedByCondition = true;
        result.truncationReason = "stop_if";
    }

    return result;
}

} // namespace bng::engine
