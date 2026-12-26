#ifdef NDEBUG
#undef NDEBUG
#endif
#include "nfnext/adaptive_scheduler.hpp"
#include "nfnext/cache.hpp"
#include "nfnext/compiler.hpp"
#include "nfnext/compiled_model.hpp"
#include "nfnext/generic_matcher.hpp"
#include "nfnext/generic_state.hpp"
#include "nfnext/incremental_index.hpp"
#include "nfnext/counter_rng.hpp"
#include "nfnext/fenwick.hpp"
#include "nfnext/function_vm.hpp"
#include "nfnext/lattice.hpp"
#include "nfnext/rate_laws.hpp"
#include "nfnext/soa_arena.hpp"
#include "nfnext/scheduler.hpp"
#include "nfnext/trajectory.hpp"
#include "nfnext/transformation.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>

using namespace nfnext;

static std::filesystem::path uniqueCachePath(const char* stem) {
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           (std::string(stem) + "-" + std::to_string(stamp) + ".nfir");
}

static ExpandedRuleIR makeElong(std::uint32_t i) {
    ExpandedRuleIR r;
    r.id = i - 1;
    r.name = "elongate_" + std::to_string(i);
    r.rate = 4.0 + 0.01 * i;
    r.predicates.push_back(PredicateIR{PredicateKind::PositionEq, 0, 0, static_cast<std::int32_t>(i), 0});
    r.predicates.push_back(PredicateIR{PredicateKind::NeighborFree, 0, 0, 1, 0});
    r.actions.push_back(ActionIR{ActionKind::MovePosition, 0, 0, 1, 0});
    return r;
}

int main() {
    {
        CounterRng a(123, 7), b(123, 7), c(123, 8);
        assert(a.u64(99) == b.u64(99));
        assert(a.u64(99) != c.u64(99));
    }
    {
        ParticleArena arena;
        auto x = arena.create(2, 4);
        assert(arena.alive(x));
        arena.destroy(x);
        assert(!arena.alive(x));
        auto y = arena.create(3, 9);
        assert(y.index == x.index && y.generation != x.generation);
    }
    {
        FenwickTree f(4);
        f.set(0, 1); f.set(1, 2); f.set(2, 3); f.set(3, 4);
        assert(f.total() == 10);
        assert(f.lowerBound(0.0) == 0);
        assert(f.lowerBound(1.0) == 1);
        assert(f.lowerBound(9.999) == 3);
    }
    {
        HierarchicalScheduler s({2, 3});
        s.set(0, 0, 1.0); s.set(0, 1, 2.0);
        s.set(1, 0, 3.0); s.set(1, 1, 0.0); s.set(1, 2, 4.0);
        assert(s.total() == 10.0);
        auto a = s.sample(0.5); assert(a.family == 0 && a.channel == 0);
        auto b = s.sample(3.1); assert(b.family == 1 && b.channel == 0);
        auto c = s.sample(9.9); assert(c.family == 1 && c.channel == 2);
    }
    {
        ModelIR m; m.model_name = "rasi-mini"; m.lattice_length = 32;
        for (std::uint32_t i = 1; i <= 20; ++i) m.expanded_rules.push_back(makeElong(i));
        ModelCompiler compiler;
        auto report = compiler.compile(m);
        assert(report.family_stats.input_rules == 20);
        assert(m.rule_families.size() == 1);
        assert(m.rule_families[0].coordinate_parameterized);
        assert(m.rule_families[0].begin_index == 1 && m.rule_families[0].end_index == 20);
        assert(m.rule_families[0].predicates[0].value == 0); // coordinate offset
        assert(m.preferred_backend == BackendKind::Lattice);
        assert(!m.dependencies.feature_to_families.empty());
        const auto cache = uniqueCachePath("nfnext-test");
        ModelCache::save(m, cache.string());
        auto loaded = ModelCache::load(cache.string());
        assert(loaded.rule_families.size() == 1);
        assert(loaded.fingerprint() == m.fingerprint());
        std::remove(cache.string().c_str());
    }
    {
        auto a = makeElong(1);
        auto b = makeElong(2);
        a.predicates.push_back(PredicateIR{PredicateKind::SiteStateEq, 0, 1, 7, 0});
        b.predicates.push_back(PredicateIR{PredicateKind::SiteStateEq, 0, 1, 8, 0});
        auto r = collapseIndexedRuleFamilies(std::vector<ExpandedRuleIR>{a, b});
        assert(r.families.size() == 2); // do not over-collapse state differences
    }
    {
        ModelIR m;
        RuleFamilyIR f;
        f.id = 0;
        f.name = "scoped";
        f.default_rate = 2.0;
        f.rate_law.kind = RateLawKind::Function;
        f.rate_law.expression = "k*Obs";
        f.predicates.push_back(PredicateIR::stateSet(0, 0, {1, 3, 5}));
        f.pattern.addNode(0);
        f.pattern.addNode(0);
        f.pattern.node(0).siteStateSet(0, {1, 3, 5});
        f.pattern.requireBond(0, 1, 1, 1);
        f.pattern.molecularity.push_back(MolecularityConstraint::sameComplex(0, 1));
        f.pattern.allowAlias(0, 1);
        f.pattern.requireConnectedTo(0, 1);
        f.pattern.markInterchangeable({0, 1});
        f.source_rules.push_back(0);
        m.rule_families.push_back(f);
        const auto before = m.fingerprint();
        const auto cache = uniqueCachePath("nfnext-semantic-family");
        ModelCache::save(m, cache.string());
        const auto loaded = ModelCache::load(cache.string());
        std::remove(cache.string().c_str());
        assert(loaded.fingerprint() == before);
        assert(loaded.rule_families[0].rate_law.expression == "k*Obs");
        assert(loaded.rule_families[0].predicates[0].state_set ==
               std::vector<std::int32_t>({1, 3, 5}));
        assert(loaded.rule_families[0].pattern.molecularity[0].kind ==
               MolecularityKind::SameComplex);
        assert(loaded.rule_families[0].pattern.nodes.size() == 2);
        assert(loaded.rule_families[0].pattern.nodes[0].constraints[0].states ==
               std::vector<std::int32_t>({1, 3, 5}));
        assert(loaded.rule_families[0].pattern.bonds.size() == 1);
        assert(loaded.rule_families[0].pattern.aliases.size() == 1);
        assert(loaded.rule_families[0].pattern.connected_to.size() == 1);
        assert(loaded.rule_families[0].pattern.interchangeable.size() == 1);
    }
    {
        ModelIR m;
        MoleculeTypeIR mt; mt.id = 0; mt.name = "A"; mt.sites = {SiteSpec{"x", {"u", "p"}}, SiteSpec{"b", {}}};
        m.molecule_types.push_back(mt);
        RuleFamilyIR f; f.id = 0; f.name = "local";
        f.predicates.push_back(PredicateIR{PredicateKind::SiteStateEq, 0, 0, 1, 0});
        f.predicates.push_back(PredicateIR{PredicateKind::SiteFree, 0, 1, 0, 0});
        m.rule_families.push_back(f);
        ModelCompiler::buildDependencies(m);
        CompiledModel cm(std::move(m));
        GenericGraphState g(cm.ir());
        auto a = g.create(0), b = g.create(0);
        g.setSiteState(a, 0, 1);
        assert(g.matchesLocal(a, cm.family(0).predicates));
        g.bind(a, 1, b, 1);
        assert(!g.matchesLocal(a, cm.family(0).predicates));
        g.unbind(a, 1);
        assert(g.matchesLocal(a, cm.family(0).predicates));
        const auto old = a; g.destroy(a); assert(!g.alive(old));
        auto reused = g.create(0); assert(reused.index == old.index && reused.generation != old.generation);
    }
    {
        GenomeLattice lattice({16, 2.0, false});
        lattice.place(0); lattice.place(3);
        assert(lattice.totalPropensity() == 4.0);
        auto r = lattice.run(20, 100.0, 42, 0);
        assert(r.events > 0 && r.events <= 20);
        assert(r.hops == r.events);
        assert(r.null_events == 0);
    }
    {
        LatticeConfig cfg; cfg.length = 20; cfg.hop_rate = 5.0; cfg.footprint = 3;
        cfg.initiation_rate = 2.0; cfg.termination_rate = 3.0;
        GenomeLattice lattice(cfg);
        assert(lattice.canInitiate());
        assert(lattice.initiate());
        assert(!lattice.canInitiate());
        assert(lattice.occupied(0) && lattice.occupied(1) && lattice.occupied(2));
        assert(lattice.isHead(0));
        assert(lattice.hop(0));
        assert(!lattice.occupied(0) && lattice.occupied(1) && lattice.occupied(3));
        auto r = lattice.run(1000, 1000.0, 1234, 2);
        assert(r.events > 0);
        assert(r.null_events == 0);
        assert(r.initiations + r.hops + r.terminations == r.events);
    }
    {
        TrajectoryRequest req;
        req.lattice = {64, 3.0, false};
        req.initial_positions = {0, 5, 10};
        req.max_events = 100;
        req.max_time = 50.0;
        req.seed = 777;
        auto serial = TrajectoryBatchRunner::run(req, 16, 1);
        auto parallel = TrajectoryBatchRunner::run(req, 16, 4);
        assert(serial.size() == parallel.size());
        for (std::size_t i = 0; i < serial.size(); ++i) {
            assert(serial[i].run.events == parallel[i].run.events);
            assert(serial[i].run.null_events == parallel[i].run.null_events);
            assert(serial[i].run.time == parallel[i].run.time);
        }
    }
    {
        // FenwickTree::lowerBound IEEE-754 non-associativity regression:
        // prefix(7) = (tree_[7] + tree_[6]) + tree_[4] = 1e16 + 2.0, while
        // the top-down walk accumulates ((tree_[4] + tree_[6]) + tree_[7]) = 1e16.
        // lowerBound must stay in-bounds and return a positive-weight index.
        FenwickTree f(7);
        f.set(3, 1e16);
        f.set(5, 1.0);
        f.set(6, 1.0);
        assert(f.total() > 1e16);
        const std::size_t idx = f.lowerBound(1e16);
        assert(idx < f.size());
        assert(f.value(idx) > 0.0);

        // Zero-weight tail regression: with trailing zero entries (idx < size()),
        // lowerBound must still clamp back to a strictly positive entry.
        FenwickTree fTail(10);
        fTail.set(5, 1.0);
        fTail.set(6, 1.0);
        fTail.set(3, 1e16);
        assert(fTail.total() > 1e16);
        const std::size_t tailIdx = fTail.lowerBound(1e16);
        assert(tailIdx < fTail.size());
        assert(fTail.value(tailIdx) > 0.0);
    }
    {
        // HierarchicalScheduler & AdaptiveScheduler boundary rounding regression.
        HierarchicalScheduler hs({1, 2});
        hs.set(0, 0, 1e15);
        hs.set(1, 0, 0.1);
        hs.set(1, 1, 0.1);
        const double tNear = std::nextafter(hs.total(), 0.0);
        const auto chosen = hs.sample(tNear);
        assert(chosen.family < 2);
        assert(hs.get(chosen.family, chosen.channel) > 0.0);

        AdaptiveScheduler as;
        as.reset({1, 2});
        as.set(0, 0, 1e15);
        as.set(1, 0, 0.1);
        as.set(1, 1, 0.1);
        const auto chosen2 = as.sample(std::nextafter(as.total(), 0.0));
        assert(chosen2.family < 2);
    }
    {
        // StrictCounterRng::exponential must reject NaN rates.
        StrictCounterRng rng(1, 2);
        bool threw = false;
        try {
            (void)rng.exponential(0, std::numeric_limits<double>::quiet_NaN());
        } catch (const RngDomainError&) {
            threw = true;
        }
        assert(threw);
    }
    {
        // MichaelisMentenRateLaw: reject negative/NaN substrate; avoid vmax*S overflow.
        MichaelisMentenRateLaw mm(1e200, 1.0);
        RateContext ctx;
        ctx.substrate_count = 1e200;
        const double rate = mm.evaluate(ctx);
        assert(std::isfinite(rate) && std::abs(rate - 1e200) <= 1e186);

        bool threwNeg = false;
        ctx.substrate_count = -0.5;
        try {
            (void)mm.evaluate(ctx);
        } catch (const RateLawError&) {
            threwNeg = true;
        }
        assert(threwNeg);

        bool threwInfEnergy = false;
        try {
            EnergyRateLaw bad(std::numeric_limits<double>::infinity(), 1.0, 0.0);
            (void)bad;
        } catch (const RateLawError&) {
            threwInfEnergy = true;
        }
        assert(threwInfEnergy);
    }
    {
        // GenomeLattice must reject non-finite rates.
        LatticeConfig cfg;
        cfg.length = 4;
        cfg.hop_rate = std::numeric_limits<double>::infinity();
        bool threw = false;
        try {
            GenomeLattice bad(cfg);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
    {
        // GenericGraphState fast slot accessors and bound_site_counts_ consistency
        // across bind, unbind, destroy-while-bound, and slot reuse.
        ModelIR m;
        m.molecule_types.push_back(MoleculeTypeIR{
            0, "A", {SiteSpec{"x", {"u", "p"}}, SiteSpec{"y", {}}}});
        m.molecule_types.push_back(MoleculeTypeIR{
            1, "B", {SiteSpec{"b", {}}}});
        GenericGraphState st(m);
        const auto a = st.create(0, 0);
        const auto b = st.create(1, 0);
        assert(!st.anySiteBound(a) && st.boundSiteCount(a) == 0);
        assert(!st.anySiteBoundAtSlot(a.index) && st.boundSiteCountAtSlot(a.index) == 0);
        assert(st.complexIdAtSlot(a.index) == a.index);
        st.setSiteState(a, 0, 1);
        assert(st.siteStateAtSlot(a.index, 0) == 1);
        assert(st.siteStateAtOffset(st.slotBase(a.index) + 0) == 1);

        st.bind(a, 1, b, 0);
        assert(st.anySiteBound(a) && st.boundSiteCount(a) == 1);
        assert(st.anySiteBoundAtSlot(b.index) && st.boundSiteCountAtSlot(b.index) == 1);
        assert(st.boundAtSlot(a.index, 1) && !st.boundAtSlot(a.index, 0));
        assert(st.bondAtSlot(a.index, 1).particle == b && st.bondAtSlot(a.index, 1).site == 0);
        assert(st.complexIdAtSlot(a.index) == st.complexIdAtSlot(b.index));

        // Destroying b while bound must cleanly decrement a's bound site count.
        st.destroy(b);
        assert(!st.anySiteBound(a) && st.boundSiteCount(a) == 0);
        assert(!st.anySiteBoundAtSlot(a.index));
        assert(st.complexIdAtSlot(a.index) == a.index);

        // Slot reuse must reset bound_site_counts_ to 0.
        const auto b2 = st.create(1, 0);
        assert(b2.index == b.index && b2.generation != b.generation);
        assert(!st.anySiteBoundAtSlot(b2.index) && st.boundSiteCountAtSlot(b2.index) == 0);
        st.bind(a, 1, b2, 0);
        assert(st.boundSiteCountAtSlot(a.index) == 1 && st.boundSiteCountAtSlot(b2.index) == 1);
        st.unbind(a, 1);
        assert(st.boundSiteCountAtSlot(a.index) == 0 && st.boundSiteCountAtSlot(b2.index) == 0);
    }
    {
        // GenericMatcher flat_site_maps and countIndependentInto consistency on duplicate-site molecules.
        ModelIR m;
        m.molecule_types.push_back(MoleculeTypeIR{
            0, "L", {SiteSpec{"l", {}}, SiteSpec{"l", {}}}});
        m.molecule_types.push_back(MoleculeTypeIR{
            1, "R", {SiteSpec{"r", {}}}});
        GenericGraphState st(m);
        const auto l0 = st.create(0, 0);
        const auto l1 = st.create(0, 0);
        const auto r0 = st.create(1, 0);
        st.bind(l1, 0, r0, 0); // l1 has one bound site, one free site

        // Pattern: L(l,l) + R(r) with both l sites mentioned (triggers flat_site_maps).
        PatternIR pat;
        PatternIR::Node nL;
        nL.molecule_type = 0;
        nL.constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        nL.constraints.push_back({PatternIR::SiteConstraintKind::Free, 1, 0, {}});
        PatternIR::Node nR;
        nR.molecule_type = 1;
        nR.constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pat.nodes.push_back(nL);
        pat.nodes.push_back(nR);

        GenericMatcher matcher(m);
        IndependentMatchCount out;
        // Reusable-buffer call when R(r) has 0 free candidates.
        assert(matcher.countIndependentInto(pat, st, nullptr, out));
        assert(out.count == 0);

        const auto r1 = st.create(1, 0);
        assert(matcher.countIndependentInto(pat, st, nullptr, out));
        // l0 matches in 2 site permutations ([0,1] and [1,0]); r1 matches 1 way => 2 matches.
        assert(out.count == 2);
        assert(out.pools[0].particles.size() == 2);
        assert(out.pools[0].hasFlatSiteMaps() && out.pools[0].site_map_stride == 2);
        assert(out.pools[0].flat_site_maps.size() == 4);
        assert(out.pools[0].particles[0] == l0 && out.pools[0].particles[1] == l0);
        assert(out.pools[1].particles.size() == 1 && out.pools[1].particles[0] == r1);
        // Verify the two flat site maps are distinct permutations of {0, 1}.
        const std::uint16_t a0 = out.pools[0].flat_site_maps[0];
        const std::uint16_t a1 = out.pools[0].flat_site_maps[1];
        const std::uint16_t b0 = out.pools[0].flat_site_maps[2];
        const std::uint16_t b1 = out.pools[0].flat_site_maps[3];
        assert(a0 != a1 && b0 != b1 && a0 != b0);
    }
    {
        // Randomized equivalence fuzz test: IncrementalRuleIndex vs brute-force GenericMatcher
        // across creates, destroys, slot reuse with type change, state flips, binds, unbinds,
        // compartment moves, duplicate sites, and homodimer/heterodimer simple bonds.
        ModelIR m;
        m.compartments.push_back(CompartmentIR{0, "EC", 3, 1.0, std::nullopt});
        m.compartments.push_back(CompartmentIR{1, "PM", 2, 1.0, 0});
        m.molecule_types.push_back(MoleculeTypeIR{
            0, "A", {SiteSpec{"s", {"u", "p"}}, SiteSpec{"b", {}}}});
        m.molecule_types.push_back(MoleculeTypeIR{
            1, "L", {SiteSpec{"l", {}}, SiteSpec{"l", {}}, SiteSpec{"l", {}}}});
        m.molecule_types.push_back(MoleculeTypeIR{
            2, "R", {SiteSpec{"r", {}}, SiteSpec{"r", {}}}});

        // Patterns to track:
        // P0: A(s~u, b) @EC
        PatternIR p0;
        p0.nodes.push_back({0, {{PatternIR::SiteConstraintKind::State, 0, 0, {}},
                                {PatternIR::SiteConstraintKind::Free, 1, 0, {}}}, 0, {}});
        // P1: A(s~p, b!+)
        PatternIR p1;
        p1.nodes.push_back({0, {{PatternIR::SiteConstraintKind::State, 0, 1, {}},
                                {PatternIR::SiteConstraintKind::Bound, 1, 0, {}}}, std::nullopt, {}});
        // P2: L(l, l) (dup-site with 2 mentioned sites)
        PatternIR p2;
        p2.nodes.push_back({1, {{PatternIR::SiteConstraintKind::Free, 0, 0, {}},
                                {PatternIR::SiteConstraintKind::Free, 1, 0, {}}}, std::nullopt, {}});
        // P3: L(l, l!+) (dup-site with 2 mentioned sites, one free one bound)
        PatternIR p3;
        p3.nodes.push_back({1, {{PatternIR::SiteConstraintKind::Free, 0, 0, {}},
                                {PatternIR::SiteConstraintKind::Bound, 1, 0, {}}}, std::nullopt, {}});
        // P4: R(r) (dup-site with 1 mentioned site)
        PatternIR p4;
        p4.nodes.push_back({2, {{PatternIR::SiteConstraintKind::Free, 0, 0, {}}}, std::nullopt, {}});
        // B0: A(s~u, b!1).R(r!1) (non-dup + dup simple bond)
        PatternIR b0;
        b0.nodes.push_back({0, {{PatternIR::SiteConstraintKind::State, 0, 0, {}},
                                {PatternIR::SiteConstraintKind::Bound, 1, 0, {}}}, std::nullopt, {}});
        b0.nodes.push_back({2, {{PatternIR::SiteConstraintKind::Bound, 0, 0, {}}}, std::nullopt, {}});
        b0.bonds.push_back({0, 1, 1, 0});
        // B1: L(l!1).R(r!1) (dup + dup simple bond)
        PatternIR b1;
        b1.nodes.push_back({1, {{PatternIR::SiteConstraintKind::Bound, 0, 0, {}}}, std::nullopt, {}});
        b1.nodes.push_back({2, {{PatternIR::SiteConstraintKind::Bound, 0, 0, {}}}, std::nullopt, {}});
        b1.bonds.push_back({0, 0, 1, 0});
        // B2: A(b!1).A(b!1) (homodimer self-type simple bond)
        PatternIR b2;
        b2.nodes.push_back({0, {{PatternIR::SiteConstraintKind::Bound, 1, 0, {}}}, std::nullopt, {}});
        b2.nodes.push_back({0, {{PatternIR::SiteConstraintKind::Bound, 1, 0, {}}}, std::nullopt, {}});
        b2.bonds.push_back({0, 1, 1, 1});

        GenericGraphState st(m);
        for (int i = 0; i < 6; ++i) st.create(0, static_cast<CompartmentId>(i % 2));
        for (int i = 0; i < 4; ++i) st.create(1, 0);
        for (int i = 0; i < 5; ++i) st.create(2, 1);

        GenericMatcher matcher(m);
        IncrementalRuleIndex idx(m);
        const std::vector<std::uint16_t> relP2{0};
        const auto id0 = idx.registerSingleNode(p0, 0, nullptr);
        const auto id1 = idx.registerSingleNode(p1, 0, nullptr);
        const auto id2 = idx.registerSingleNode(p2, 0, nullptr);
        const auto id2Rel = idx.registerSingleNode(p2, 0, &relP2);
        const auto id3 = idx.registerSingleNode(p3, 0, nullptr);
        const auto id4 = idx.registerSingleNode(p4, 0, nullptr);
        const auto bid0 = idx.registerSimpleBond(b0);
        const auto bid1 = idx.registerSimpleBond(b1);
        const auto bid2 = idx.registerSimpleBond(b2);
        assert(id0 != IncrementalRuleIndex::kNone && id1 != IncrementalRuleIndex::kNone &&
               id2 != IncrementalRuleIndex::kNone && id2Rel != IncrementalRuleIndex::kNone &&
               id3 != IncrementalRuleIndex::kNone && id4 != IncrementalRuleIndex::kNone &&
               bid0 != IncrementalRuleIndex::kNone && bid1 != IncrementalRuleIndex::kNone &&
               bid2 != IncrementalRuleIndex::kNone);
        idx.initialize(st);

        auto verifySingle = [&](std::uint32_t listId, const PatternIR& pat,
                                const std::vector<std::uint16_t>* relPtr) {
            NodeCandidatePool ref;
            assert(matcher.collectSingleNodeCandidates(pat, 0, st, relPtr, ref));
            const auto& inc = idx.singleList(listId);
            assert(inc.size() == ref.particles.size());
            std::vector<std::pair<std::uint32_t, std::vector<std::uint16_t>>> refSet, incSet;
            const auto& mt = m.molecule_types[pat.nodes[0].molecule_type];
            for (std::size_t i = 0; i < ref.particles.size(); ++i) {
                std::vector<std::uint16_t> sm;
                if (ref.hasFlatSiteMaps()) {
                    sm.assign(ref.flat_site_maps.begin() + static_cast<std::ptrdiff_t>(i * ref.site_map_stride),
                              ref.flat_site_maps.begin() + static_cast<std::ptrdiff_t>((i + 1) * ref.site_map_stride));
                } else if (ref.single_mentioned_site != 0xFFFFu) {
                    sm.resize(mt.sites.size());
                    std::iota(sm.begin(), sm.end(), static_cast<std::uint16_t>(0));
                    sm[ref.single_mentioned_site] = ref.concrete_sites[i];
                }
                refSet.emplace_back(ref.particles[i].index, std::move(sm));
            }
            std::size_t refBoundCount = 0;
            for (const auto p : ref.particles) if (st.anySiteBound(p)) ++refBoundCount;
            assert(inc.boundParticles().size() == refBoundCount);
            for (std::size_t i = 0; i < inc.size(); ++i) {
                std::vector<std::uint16_t> sm;
                if (inc.hasSiteMaps()) inc.appendSiteMapAt(i, mt, sm);
                incSet.emplace_back(inc.particles()[i].index, std::move(sm));
            }
            std::sort(refSet.begin(), refSet.end());
            std::sort(incSet.begin(), incSet.end());
            assert(refSet == incSet);
        };
        auto verifyBond = [&](std::uint32_t blId, const PatternIR& pat) {
            const auto ref = matcher.countAndSampleSimpleBond(pat, st, 0.5);
            assert(ref.has_value());
            const auto& bl = idx.bondList(blId);
            assert(bl.size() == ref->first);
            // Also verify countMatches agrees.
            assert(bl.size() == matcher.countMatches(pat, st));
        };

        std::uint64_t rngState = 0xCAFEBABE12345678ULL;
        auto nextRand = [&]() -> std::uint64_t {
            rngState ^= rngState << 13;
            rngState ^= rngState >> 7;
            rngState ^= rngState << 17;
            return rngState;
        };

        for (int step = 0; step < 300; ++step) {
            const auto live = st.liveParticles();
            const int op = static_cast<int>(nextRand() % 7);
            if (op == 0 || live.size() < 4) {
                const TypeId t = static_cast<TypeId>(nextRand() % 3);
                const CompartmentId c = static_cast<CompartmentId>(nextRand() % 2);
                st.create(t, c);
            } else if (op == 1 && live.size() > 6) {
                const auto p = live[nextRand() % live.size()];
                st.destroy(p);
                // Immediately reuse freed slot with potentially different type.
                if (nextRand() % 2 == 0) {
                    st.create(static_cast<TypeId>(nextRand() % 3), static_cast<CompartmentId>(nextRand() % 2));
                }
            } else if (op == 2) {
                const auto p = live[nextRand() % live.size()];
                if (st.type(p) == 0) st.setSiteState(p, 0, static_cast<std::int32_t>(nextRand() % 2));
            } else if (op == 3) {
                const auto p = live[nextRand() % live.size()];
                st.setCompartment(p, static_cast<CompartmentId>(nextRand() % 2));
            } else if (op == 4 || op == 5) {
                const auto p1 = live[nextRand() % live.size()];
                const auto p2 = live[nextRand() % live.size()];
                if (p1 != p2) {
                    const auto sc1 = m.molecule_types[st.type(p1)].sites.size();
                    const auto sc2 = m.molecule_types[st.type(p2)].sites.size();
                    const std::uint16_t s1 = (st.type(p1) == 0) ? 1 : static_cast<std::uint16_t>(nextRand() % sc1);
                    const std::uint16_t s2 = (st.type(p2) == 0) ? 1 : static_cast<std::uint16_t>(nextRand() % sc2);
                    if (!st.bound(p1, s1) && !st.bound(p2, s2)) st.bind(p1, s1, p2, s2);
                }
            } else {
                const auto p = live[nextRand() % live.size()];
                const auto sc = m.molecule_types[st.type(p)].sites.size();
                for (std::uint16_t s = 0; s < sc; ++s) {
                    if (st.bound(p, s)) { st.unbind(p, s); break; }
                }
            }
            idx.sync(st);
            verifySingle(id0, p0, nullptr);
            verifySingle(id1, p1, nullptr);
            verifySingle(id2, p2, nullptr);
            verifySingle(id2Rel, p2, &relP2);
            verifySingle(id3, p3, nullptr);
            verifySingle(id4, p4, nullptr);
            verifyBond(bid0, b0);
            verifyBond(bid1, b1);
            verifyBond(bid2, b2);
        }
    }
    // Dynamic connectivity (lazy activation, small-to-large merge, O(1) leaf/dimer detach,
    // cycle/parallel-bond unbind, bidirectional-BFS bridge split, copy, and 500-step fuzz).
    {
        ModelIR m;
        MoleculeTypeIR mt;
        mt.id = 0; mt.name = "M";
        mt.sites = {SiteSpec{"s0", {}}, SiteSpec{"s1", {}}, SiteSpec{"s2", {}}, SiteSpec{"s3", {}}};
        m.molecule_types.push_back(mt);

        auto verifyConnectivityBruteForce = [&](const GenericGraphState& st) {
            const auto live = st.liveParticles();
            std::vector<std::uint32_t> slotToComp(st.capacity(), 0xFFFFFFFFu);
            std::uint32_t nextComp = 0;
            std::vector<std::vector<std::uint32_t>> refComps;
            for (const auto p : live) {
                if (slotToComp[p.index] != 0xFFFFFFFFu) continue;
                std::vector<std::uint32_t> comp;
                std::vector<ParticleId> q{p};
                slotToComp[p.index] = nextComp;
                for (std::size_t h = 0; h < q.size(); ++h) {
                    const auto cur = q[h];
                    comp.push_back(cur.index);
                    for (std::uint16_t s = 0; s < 4; ++s) {
                        if (!st.bound(cur, s)) continue;
                        const auto nb = st.bond(cur, s).particle;
                        if (st.alive(nb) && slotToComp[nb.index] == 0xFFFFFFFFu) {
                            slotToComp[nb.index] = nextComp;
                            q.push_back(nb);
                        }
                    }
                }
                std::sort(comp.begin(), comp.end());
                refComps.push_back(std::move(comp));
                ++nextComp;
            }
            std::vector<ParticleId> members;
            for (const auto p : live) {
                st.complexMembers(p, members);
                std::vector<std::uint32_t> got;
                got.reserve(members.size());
                for (const auto mp : members) got.push_back(mp.index);
                std::sort(got.begin(), got.end());
                assert(got == refComps[slotToComp[p.index]]);
            }
            for (std::size_t i = 0; i < live.size(); ++i) {
                for (std::size_t j = i; j < live.size(); ++j) {
                    const bool refSame = (slotToComp[live[i].index] == slotToComp[live[j].index]);
                    assert(st.sameComplex(live[i], live[j]) == refSame);
                    assert((st.complexId(live[i]) == st.complexId(live[j])) == refSame);
                }
            }
        };

        GenericGraphState st(m);
        // Lazy activation: mutate before first complex query.
        const auto p0 = st.create(0);
        const auto p1 = st.create(0);
        const auto p2 = st.create(0);
        const auto p3 = st.create(0);
        st.bind(p0, 0, p1, 0);
        st.bind(p1, 1, p2, 0);
        st.bind(p2, 1, p3, 0);
        st.bind(p3, 1, p0, 1); // 4-cycle
        verifyConnectivityBruteForce(st);

        // Parallel double-bond between p0 and p1; unbinding one must NOT split.
        st.bind(p0, 2, p1, 2);
        verifyConnectivityBruteForce(st);
        st.unbind(p0, 0); // cycle still intact via p0-p1 (site 2) & p3
        verifyConnectivityBruteForce(st);
        st.unbind(p0, 2); // still connected via p0-p3-p2-p1
        verifyConnectivityBruteForce(st);
        st.unbind(p1, 1); // bridge split: {p1} and {p0, p3, p2}
        verifyConnectivityBruteForce(st);

        // Verify copy preserves dynamic connectivity state cleanly.
        GenericGraphState copySt = st;
        verifyConnectivityBruteForce(copySt);
        copySt.bind(p1, 0, p2, 2);
        verifyConnectivityBruteForce(copySt);
        verifyConnectivityBruteForce(st);

        // 500-step randomized fuzz against brute-force BFS.
        std::uint64_t rngState = 0xDEADBEEF01234567ULL;
        auto nextRand = [&]() -> std::uint64_t {
            rngState ^= rngState << 13;
            rngState ^= rngState >> 7;
            rngState ^= rngState << 17;
            return rngState;
        };
        for (int step = 0; step < 500; ++step) {
            const auto live = st.liveParticles();
            const int op = static_cast<int>(nextRand() % 6);
            if (op == 0 || live.size() < 4) {
                if (live.size() < 24) st.create(0);
            } else if (op == 1 && live.size() > 6) {
                st.destroy(live[nextRand() % live.size()]);
            } else if (op == 2 || op == 3) {
                const auto a = live[nextRand() % live.size()];
                const auto b = live[nextRand() % live.size()];
                const std::uint16_t sa = static_cast<std::uint16_t>(nextRand() % 4);
                const std::uint16_t sb = static_cast<std::uint16_t>(nextRand() % 4);
                if (a != b && !st.bound(a, sa) && !st.bound(b, sb)) {
                    st.bind(a, sa, b, sb);
                }
            } else {
                const auto a = live[nextRand() % live.size()];
                const std::uint16_t start = static_cast<std::uint16_t>(nextRand() % 4);
                for (std::uint16_t k = 0; k < 4; ++k) {
                    const std::uint16_t s = static_cast<std::uint16_t>((start + k) % 4);
                    if (st.bound(a, s)) { st.unbind(a, s); break; }
                }
            }
            verifyConnectivityBruteForce(st);
        }
    }
    // ConnectedPatternList + watched_mask_by_type + per-anchor context dedup fuzz test.
    {
        ModelIR m;
        // Type 0: L(l, l, l) — trivalent duplicate-site ligand
        MoleculeTypeIR mtL; mtL.id = 0; mtL.name = "L";
        mtL.sites = {SiteSpec{"l", {}}, SiteSpec{"l", {}}, SiteSpec{"l", {}}};
        m.molecule_types.push_back(mtL);
        // Type 1: R(r, r, y~0~1, u~0~1) — bivalent dup-site receptor + watched state y + unwatched state u
        MoleculeTypeIR mtR; mtR.id = 1; mtR.name = "R";
        mtR.sites = {SiteSpec{"r", {}}, SiteSpec{"r", {}}, SiteSpec{"y", {"0", "1"}}, SiteSpec{"u", {"0", "1"}}};
        m.molecule_types.push_back(mtR);
        // Type 2: A(a, b) — non-dup adapter for triangle cycle check
        MoleculeTypeIR mtA; mtA.id = 2; mtA.name = "A";
        mtA.sites = {SiteSpec{"a", {}}, SiteSpec{"b", {}}};
        m.molecule_types.push_back(mtA);

        // c0: 2-node dup-site bond with 3 mentioned sites: L(l!1, l).R(r!1, r, y~0)
        PatternIR c0;
        {
            PatternIR::Node n0; n0.molecule_type = 0;
            n0.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n0.constraints.push_back({PatternIR::SiteConstraintKind::Free, 1, 0, {}});
            PatternIR::Node n1; n1.molecule_type = 1;
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Free, 1, 0, {}});
            n1.constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 0, {}});
            c0.nodes = {n0, n1};
            c0.bonds.push_back({0, 0, 1, 0});
        }
        // c1: 3-node chain L(l!1).R(r!1, r!2).L(l!2)
        PatternIR c1;
        {
            PatternIR::Node n0; n0.molecule_type = 0;
            n0.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            PatternIR::Node n1; n1.molecule_type = 1;
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
            PatternIR::Node n2; n2.molecule_type = 0;
            n2.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            c1.nodes = {n0, n1, n2};
            c1.bonds.push_back({0, 0, 1, 0});
            c1.bonds.push_back({1, 1, 2, 0});
        }
        // c2: same 3-node chain with unmodified context node 2 (dedup by nodes {0,1}, site 0 on node 0, site 0 on node 1)
        const std::vector<bool> c2RelNodes{true, true, false};
        const std::vector<std::vector<std::uint16_t>> c2RelSites{{0}, {0}, {}};
        // c3: 3-node triangle cycle A(a!1, b!2).R(r!1, r!3).A(a!3, b!2)
        PatternIR c3;
        {
            PatternIR::Node n0; n0.molecule_type = 2;
            n0.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n0.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
            PatternIR::Node n1; n1.molecule_type = 1;
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n1.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
            PatternIR::Node n2; n2.molecule_type = 2;
            n2.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
            n2.constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
            c3.nodes = {n0, n1, n2};
            c3.bonds.push_back({0, 0, 1, 0});
            c3.bonds.push_back({1, 1, 2, 0});
            c3.bonds.push_back({0, 1, 2, 1});
        }

        IncrementalRuleIndex idx(m);
        const auto id0 = idx.registerConnectedPattern(c0, nullptr, nullptr);
        const auto id1 = idx.registerConnectedPattern(c1, nullptr, nullptr);
        const auto id2 = idx.registerConnectedPattern(c1, &c2RelNodes, &c2RelSites);
        const auto id3 = idx.registerConnectedPattern(c3, nullptr, nullptr);
        assert(id0 != IncrementalRuleIndex::kNone);
        assert(id1 != IncrementalRuleIndex::kNone);
        assert(id2 != IncrementalRuleIndex::kNone);
        assert(id3 != IncrementalRuleIndex::kNone);

        GenericGraphState st(m);
        for (int i = 0; i < 4; ++i) st.create(0);
        for (int i = 0; i < 4; ++i) st.create(1);
        for (int i = 0; i < 4; ++i) st.create(2);
        idx.initialize(st);

        GenericMatcher matcher(m);
        auto makeKey = [](const Embedding& emb,
                          const std::vector<bool>* relNodes,
                          const std::vector<std::vector<std::uint16_t>>* relSites) {
            std::vector<std::uint32_t> k;
            const std::size_t n = emb.particles().size();
            for (std::size_t u = 0; u < n; ++u) {
                if (relNodes && !(*relNodes)[u]) continue;
                k.push_back(emb.particle(u).index);
                if (emb.hasSiteMaps() && u < emb.siteMaps().size()) {
                    if (relSites) {
                        for (const auto rs : (*relSites)[u]) {
                            k.push_back(rs < emb.siteMaps()[u].size() ? emb.siteMaps()[u][rs] : rs);
                        }
                    } else {
                        for (const auto cs : emb.siteMaps()[u]) k.push_back(cs);
                    }
                }
            }
            return k;
        };
        auto verifyConn = [&](std::uint32_t cid, const PatternIR& pat,
                              const std::vector<bool>* relNodes,
                              const std::vector<std::vector<std::uint16_t>>* relSites) {
            const auto refEmbs = matcher.enumerate(pat, st);
            std::vector<std::vector<std::uint32_t>> refKeys;
            refKeys.reserve(refEmbs.size());
            for (const auto& e : refEmbs) refKeys.push_back(makeKey(e, relNodes, relSites));
            std::sort(refKeys.begin(), refKeys.end());
            if (relNodes) {
                refKeys.erase(std::unique(refKeys.begin(), refKeys.end()), refKeys.end());
            }
            const auto& cl = idx.connectedList(cid);
            std::vector<std::vector<std::uint32_t>> incKeys;
            incKeys.reserve(cl.size());
            for (std::size_t i = 0; i < cl.size(); ++i) {
                incKeys.push_back(makeKey(cl.buildEmbeddingAt(i), relNodes, relSites));
            }
            std::sort(incKeys.begin(), incKeys.end());
            assert(incKeys == refKeys);
        };

        std::uint64_t rngState = 0x13579BDF2468ACE0ULL;
        auto nextRand = [&]() -> std::uint64_t {
            rngState ^= rngState << 13;
            rngState ^= rngState >> 7;
            rngState ^= rngState << 17;
            return rngState;
        };
        for (int step = 0; step < 350; ++step) {
            const auto live = st.liveParticles();
            const int op = static_cast<int>(nextRand() % 7);
            if (op == 0 || live.size() < 6) {
                if (live.size() < 20) st.create(static_cast<TypeId>(nextRand() % 3));
            } else if (op == 1 && live.size() > 8) {
                st.destroy(live[nextRand() % live.size()]);
                if (nextRand() % 2 == 0) st.create(static_cast<TypeId>(nextRand() % 3));
            } else if (op == 2) {
                // Toggle watched (site 2) or unwatched (site 3) state on R
                const auto p = live[nextRand() % live.size()];
                if (st.type(p) == 1) {
                    const std::uint16_t s = static_cast<std::uint16_t>(2 + (nextRand() % 2));
                    st.setSiteState(p, s, static_cast<std::int32_t>(nextRand() % 2));
                }
            } else if (op == 3 || op == 4 || op == 5) {
                const auto a = live[nextRand() % live.size()];
                const auto b = live[nextRand() % live.size()];
                if (a != b) {
                    const auto saMax = (st.type(a) == 0) ? 3u : 2u;
                    const auto sbMax = (st.type(b) == 0) ? 3u : 2u;
                    const std::uint16_t sa = static_cast<std::uint16_t>(nextRand() % saMax);
                    const std::uint16_t sb = static_cast<std::uint16_t>(nextRand() % sbMax);
                    if (!st.bound(a, sa) && !st.bound(b, sb)) st.bind(a, sa, b, sb);
                }
            } else {
                const auto a = live[nextRand() % live.size()];
                const auto sMax = (st.type(a) == 0) ? 3u : 2u;
                for (std::uint16_t s = 0; s < sMax; ++s) {
                    if (st.bound(a, s)) { st.unbind(a, s); break; }
                }
            }
            idx.sync(st);
            verifyConn(id0, c0, nullptr, nullptr);
            verifyConn(id1, c1, nullptr, nullptr);
            verifyConn(id2, c1, &c2RelNodes, &c2RelSites);
            verifyConn(id3, c3, nullptr, nullptr);
        }
    }

    // Focused regression test for applyTransformationDirect (single-op, multi-op,
    // created-molecule capture, error semantics, and transactional fallback).
    {
        ModelIR m;
        m.molecule_types.push_back(MoleculeTypeIR{
            0, "A", {{"s", {"u", "p"}}, {"b", {}}}, false});
        m.molecule_types.push_back(MoleculeTypeIR{
            1, "B", {{"b", {}}}, false});
        GenericGraphState st(m);
        const auto a = st.create(0);
        const auto b = st.create(1);

        TransformationIR irSet;
        irSet.setState(0, 0, 1);
        const auto cSet = compileTransformation(irSet, m);
        std::array<ParticleId, 1> p1{a};
        applyTransformationDirect(cSet, p1.data(), 1, nullptr, st);
        assert(st.siteState(a, 0) == 1);

        TransformationIR irBind;
        irBind.addBond(0, 1, 1, 0);
        const auto cBind = compileTransformation(irBind, m);
        std::array<ParticleId, 2> p2{a, b};
        applyTransformationDirect(cBind, p2.data(), 2, nullptr, st);
        assert(st.bound(a, 1) && st.bond(a, 1).particle == b);
        bool threwBind = false;
        try {
            applyTransformationDirect(cBind, p2.data(), 2, nullptr, st);
        } catch (const TransformationError&) {
            threwBind = true;
        }
        assert(threwBind);

        TransformationIR irMulti;
        irMulti.deleteBond(0, 1, 1, 0);
        irMulti.setState(0, 0, 0);
        const auto cid = irMulti.createMolecule(1, {}, 0);
        irMulti.addBondExistingToCreated(0, 1, cid, 0);
        const auto cMulti = compileTransformation(irMulti, m);
        std::vector<std::pair<CreatedMoleculeId, ParticleId>> created;
        applyTransformationDirect(cMulti, p2.data(), 2, nullptr, st, &created);
        assert(created.size() == 1 && created[0].first == cid);
        assert(!st.bound(b, 0));
        assert(st.siteState(a, 0) == 0);
        assert(st.bond(a, 1).particle == created[0].second);

        st.destroy(b);
        bool threwStale = false;
        try {
            applyTransformationDirect(cBind, p2.data(), 2, nullptr, st);
        } catch (const StaleEmbeddingError&) {
            threwStale = true;
        }
        assert(threwStale);
    }

    // Focused regression test for slot-indexed FunctionEnvironment & CompiledFunction.
    {
        FunctionEnvironment env1;
        env1.addParameter("k", 2.0, 0);
        env1.addObservable("obs_0", 3.0, 0);
        FunctionCompiler fc;
        const auto fn = fc.compile("k * obs_0 + 1", env1);
        assert(fn.evaluate(env1) == 7.0);

        const auto obsSlot = env1.slotFor("obs_0");
        assert(obsSlot != FunctionEnvironment::kInvalidSlot);
        env1.setSlot(obsSlot, 5.0);
        assert(fn.evaluate(env1) == 11.0);
        assert(env1.value("obs_0") == 5.0);

        FunctionEnvironment env2;
        env2.addObservable("obs_0", 10.0, 0);
        env2.addParameter("k", 4.0, 0);
        assert(fn.evaluate(env2) == 41.0);

        env1.addParameter("obs_0", 100.0, 1);
        assert(fn.evaluate(env1) == 201.0);
    }

    // Verify stillConnectedWithoutBond fast paths (leaf, 1-hop parallel bond,
    // bidirectional BFS on asymmetric bridge vs cycle).
    {
        ModelIR m;
        MoleculeTypeIR hub;
        hub.id = 0; hub.name = "H";
        hub.sites = {{"s0", {}}, {"s1", {}}, {"s2", {}}, {"s3", {}}, {"s4", {}}};
        m.molecule_types.push_back(hub);
        GenericGraphState st(m);
        // Build a 6-node ring (n0..n5) plus a leaf attached to n0 and a 2-bond parallel pair (n0, p).
        std::vector<ParticleId> ring;
        for (int i = 0; i < 6; ++i) ring.push_back(st.create(0));
        for (int i = 0; i < 6; ++i) st.bind(ring[i], 0, ring[(i + 1) % 6], 1);
        const auto leaf = st.create(0);
        st.bind(ring[0], 2, leaf, 0);
        const auto par = st.create(0);
        st.bind(ring[0], 3, par, 0);
        st.bind(ring[0], 4, par, 1);
        // Leaf bond is a bridge (both directions).
        assert(!st.stillConnectedWithoutBond(ring[0], 2, leaf, 0));
        assert(!st.stillConnectedWithoutBond(leaf, 0, ring[0], 2));
        // Parallel bond is still connected in 1 hop (both directions, asymmetric degree 5 vs 2).
        assert(st.stillConnectedWithoutBond(ring[0], 3, par, 0));
        assert(st.stillConnectedWithoutBond(par, 0, ring[0], 3));
        // Ring bond is still connected via the other path around the cycle.
        assert(st.stillConnectedWithoutBond(ring[0], 0, ring[1], 1));
        assert(st.stillConnectedWithoutBond(ring[1], 1, ring[0], 0));
        // Break one ring bond -> remaining ring bonds become bridges.
        st.unbind(ring[3], 0);
        assert(!st.stillConnectedWithoutBond(ring[0], 0, ring[1], 1));
        assert(!st.stillConnectedWithoutBond(ring[1], 1, ring[0], 0));
        // Self-bond is trivially still connected.
        assert(st.stillConnectedWithoutBond(ring[0], 0, ring[0], 0));
        // 2-hop degree-2 triangle fast path: tri has degree 2 bonded to ring[1] and ring[2]
        // (which are directly bonded to each other via ring[1](0)-ring[2](1)).
        const auto tri = st.create(0);
        st.bind(ring[1], 2, tri, 0);
        st.bind(ring[2], 2, tri, 1);
        assert(st.stillConnectedWithoutBond(ring[1], 2, tri, 0));
        assert(st.stillConnectedWithoutBond(tri, 0, ring[1], 2));
        // Break the direct ring[1]-ring[2] bond -> tri-ring[1] is now a bridge (not connected).
        st.unbind(ring[1], 0);
        assert(!st.stillConnectedWithoutBond(ring[1], 2, tri, 0));
        assert(!st.stillConnectedWithoutBond(tri, 0, ring[1], 2));
    }
    // Verify IncrementalRuleIndex ComplexPair tracking (DifferentComplex & SameComplex)
    // and sampleComplexPair against brute-force GenericMatcher over 300 random mutations
    // including dup-site molecules, merges, splits, cycles, and destroys.
    {
        ModelIR m;
        MoleculeTypeIR rType;
        rType.id = 0; rType.name = "R";
        rType.sites = {{"r", {}}, {"r", {}}};
        MoleculeTypeIR lType;
        lType.id = 1; lType.name = "L";
        lType.sites = {{"l", {}}, {"l", {}}, {"s", {"0", "1"}}};
        m.molecule_types = {rType, lType};

        // Pattern 0: R(r) [dup-site, 1 free site]
        PatternIR pR;
        const auto pRn = pR.addNode(0);
        pR.nodes[pRn].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        // Pattern 1: L(l, s~0) [dup-site, 1 free site + state]
        PatternIR pL;
        const auto pLn = pL.addNode(1);
        pL.nodes[pLn].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pL.nodes[pLn].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 0, {}});
        // Pattern 2: R(r).L(l, s~0) SameComplex
        PatternIR pSame;
        const auto sRn = pSame.addNode(0);
        pSame.nodes[sRn].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        const auto sLn = pSame.addNode(1);
        pSame.nodes[sLn].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pSame.nodes[sLn].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 0, {}});
        pSame.requireSameComplex(0, 1);

        GenericGraphState st(m);
        for (int i = 0; i < 6; ++i) st.create(0);
        for (int i = 0; i < 6; ++i) st.create(1);

        IncrementalRuleIndex idx(m);
        const auto lR = idx.registerSingleNode(pR, 0, nullptr);
        const auto lL = idx.registerSingleNode(pL, 0, nullptr);
        const auto cpRL = idx.registerComplexPair(lR, lL, /*trackActive=*/true);
        const auto cpRR = idx.registerComplexPair(lR, lR, /*trackActive=*/false);
        idx.initialize(st);
        GenericMatcher matcher(m);

        std::uint64_t rngState = 0xCAFEBABE12345678ULL;
        auto nextRand = [&]() -> std::uint64_t {
            rngState ^= rngState << 13;
            rngState ^= rngState >> 7;
            rngState ^= rngState << 17;
            return rngState;
        };
        for (int step = 0; step < 300; ++step) {
            const auto live = st.liveParticles();
            const int op = static_cast<int>(nextRand() % 7);
            if (op == 0 || live.size() < 4) {
                if (live.size() < 18) st.create(static_cast<TypeId>(nextRand() % 2));
            } else if (op == 1 && live.size() > 6) {
                st.destroy(live[nextRand() % live.size()]);
            } else if (op == 2) {
                const auto p = live[nextRand() % live.size()];
                if (st.type(p) == 1) st.setSiteState(p, 2, static_cast<std::int32_t>(nextRand() % 2));
            } else if (op == 3 || op == 4 || op == 5) {
                const auto a = live[nextRand() % live.size()];
                const auto b = live[nextRand() % live.size()];
                if (a != b) {
                    const std::uint16_t sa = static_cast<std::uint16_t>(nextRand() % 2);
                    const std::uint16_t sb = static_cast<std::uint16_t>(nextRand() % 2);
                    if (!st.bound(a, sa) && !st.bound(b, sb)) st.bind(a, sa, b, sb);
                }
            } else {
                const auto a = live[nextRand() % live.size()];
                for (std::uint16_t s = 0; s < 2; ++s) {
                    if (st.bound(a, s)) { st.unbind(a, s); break; }
                }
            }
            idx.sync(st);
            const auto refSame = matcher.enumerate(pSame, st);
            const auto incSum = idx.complexPairSum(cpRL);
            assert(incSum == refSame.size());
            // Verify every target in [0, incSum) samples a valid same-complex pair.
            if (incSum > 0) {
                const auto& rParts = idx.singleList(lR).particles();
                const auto& lParts = idx.singleList(lL).particles();
                const std::uint64_t sampleStep = std::max<std::uint64_t>(1, incSum / 8);
                for (std::uint64_t t = 0; t < incSum; t += sampleStep) {
                    const auto [e0, e1] = idx.sampleComplexPair(cpRL, lR, lL, t, st);
                    assert(e0 < rParts.size() && e1 < lParts.size());
                    assert(st.sameComplex(rParts[e0], lParts[e1]));
                }
            }
            // Verify same-list squared sum for bound R particles.
            std::map<std::uint32_t, std::uint64_t> boundRByCid;
            for (const auto p : idx.singleList(lR).particles()) {
                if (st.anySiteBoundAtSlot(p.index)) ++boundRByCid[st.complexIdAtSlot(p.index)];
            }
            std::uint64_t refRR = 0;
            for (const auto& [cid, cnt] : boundRByCid) refRR += cnt * cnt;
            assert(idx.complexPairSum(cpRR) == refRR);
        }
    }
    // Verify GenericGraphState::reserve, total_bound_sites_ O(1) hasCycleInCurrentState,
    // and sequential ensureComplexTracking across monomer-only, bound, cyclic, and reused slots.
    {
        ModelIR m;
        MoleculeTypeIR mt;
        mt.id = 0; mt.name = "A";
        mt.sites = {{"a", {}}, {"b", {}}};
        m.molecule_types.push_back(mt);

        // Monomer-only fast path in ensureComplexTracking + hasCycleInCurrentState.
        GenericGraphState st1(m);
        st1.reserve(16);
        st1.reserveType(0, 16);
        std::vector<ParticleId> ps;
        for (int i = 0; i < 8; ++i) ps.push_back(st1.create(0));
        assert(!st1.hasCycleInCurrentState());
        st1.ensureComplexTrackingReady();
        for (int i = 0; i < 8; ++i) {
            assert(st1.complexId(ps[i]) == static_cast<std::uint32_t>(i));
            assert(st1.complexSize(st1.complexId(ps[i])) == 1);
        }
        // Destroy and reuse a slot after reserve: verify sites are cleanly zeroed.
        st1.bind(ps[0], 0, ps[1], 0);
        assert(!st1.hasCycleInCurrentState());
        st1.bind(ps[0], 1, ps[1], 1);
        assert(st1.hasCycleInCurrentState());
        st1.destroy(ps[0]);
        assert(!st1.hasCycleInCurrentState());
        const auto reused = st1.create(0);
        assert(reused.index == ps[0].index);
        assert(!st1.bound(reused, 0) && !st1.bound(reused, 1));
        assert(st1.siteState(reused, 0) == 0 && st1.siteState(reused, 1) == 0);

        // Mixed bound + unbound state before ensureComplexTracking.
        GenericGraphState st2(m);
        st2.reserve(8);
        const auto a = st2.create(0);
        const auto b = st2.create(0);
        const auto c = st2.create(0);
        st2.bind(a, 0, b, 0);
        assert(!st2.hasCycleInCurrentState());
        st2.ensureComplexTrackingReady();
        assert(st2.sameComplex(a, b));
        assert(!st2.sameComplex(a, c));
        assert(st2.complexSize(st2.complexId(a)) == 2);
        assert(st2.complexSize(st2.complexId(c)) == 1);

        // Verify per-complex bond_topology_epoch_ updates only for affected complexes.
        st2.enableComplexEpochTracking(true);
        const auto epAB0 = st2.complexTopoEpochAtSlot(a.index);
        const auto epC0 = st2.complexTopoEpochAtSlot(c.index);
        // Intra-complex ring closure bumps a/b complex epoch, leaves c untouched.
        st2.bind(a, 1, b, 1);
        const auto epAB1 = st2.complexTopoEpochAtSlot(a.index);
        assert(epAB1 > epAB0);
        assert(st2.complexTopoEpochAtSlot(b.index) == epAB1);
        assert(st2.complexTopoEpochAtSlot(c.index) == epC0);
        // Ring opening (still connected) bumps a/b complex epoch, leaves c untouched.
        st2.unbind(a, 1);
        const auto epAB2 = st2.complexTopoEpochAtSlot(a.index);
        assert(epAB2 > epAB1);
        assert(st2.complexTopoEpochAtSlot(c.index) == epC0);
        // Leaf detach bumps both resulting singletons.
        st2.unbind(a, 0);
        assert(st2.complexTopoEpochAtSlot(a.index) > epAB2);
        assert(st2.complexTopoEpochAtSlot(b.index) > epAB2);
        assert(st2.complexTopoEpochAtSlot(c.index) == epC0);

        // Verify per-complex state_mut_epoch_ and dirty complex ID tracking.
        st2.clearDirtyComplexEpochs();
        assert(st2.dirtyMutComplexIds().empty());
        assert(st2.dirtyTopoComplexIds().empty());
        const auto mutA0 = st2.complexMutEpochAtSlot(a.index);
        const auto mutC0 = st2.complexMutEpochAtSlot(c.index);
        st2.setSiteStateUnchecked(a, 0, 1);
        assert(st2.complexMutEpochAtSlot(a.index) > mutA0);
        assert(st2.complexMutEpochAtSlot(c.index) == mutC0);
        assert(st2.dirtyMutComplexIds().size() == 1);
        assert(st2.dirtyMutComplexIds().front() == st2.complexIdAtSlot(a.index));
        assert(st2.dirtyTopoComplexIds().empty());
        const auto mutA1 = st2.complexMutEpochAtSlot(a.index);
        st2.setCompartment(a, 1);
        assert(st2.complexMutEpochAtSlot(a.index) > mutA1);
        assert(st2.complexMutEpochAtSlot(c.index) == mutC0);
        assert(st2.dirtyMutComplexIds().size() == 1); // deduplicated within epoch
        st2.clearDirtyComplexEpochs();
        st2.bind(a, 0, b, 0);
        assert(st2.dirtyTopoComplexIds().size() == 1);
        assert(st2.dirtyTopoComplexIds().front() == st2.complexIdAtSlot(a.index));
        assert(st2.dirtyMutComplexIds().size() == 1);
        st2.clearDirtyComplexEpochs();
        st2.unbind(a, 0);
        assert(st2.dirtyTopoComplexIds().size() == 2); // both split components marked dirty
        assert(st2.dirtyMutComplexIds().size() == 2);

        // Verify GenericGraphState::createMonomerBatch matches sequential create() in both
        // fresh-state fast path and fallback path (with complex tracking / reused slots).
        ModelIR mbModel;
        MoleculeTypeIR mbA;
        mbA.id = 0; mbA.name = "M";
        mbA.sites = {{"s0", {"u", "p"}}, {"s1", {"a", "b"}}};
        mbModel.molecule_types.push_back(mbA);
        GenericGraphState stBatch(mbModel);
        stBatch.reserve(10);
        stBatch.reserveType(0, 10);
        stBatch.createMonomerBatch(0, 2, 6, {{0, 1}, {1, 0}});
        assert(stBatch.liveCount() == 6);
        assert(stBatch.hasNoBonds());
        assert(stBatch.liveSlotsOfType(0).size() == 6);
        for (std::uint32_t s = 0; s < 6; ++s) {
            const auto pid = stBatch.particleAtSlot(s);
            assert(stBatch.alive(pid));
            assert(stBatch.compartment(pid) == 2);
            assert(stBatch.siteState(pid, 0) == 1);
            assert(stBatch.siteState(pid, 1) == 0);
            assert(!stBatch.bound(pid, 0) && !stBatch.bound(pid, 1));
        }
        // Exercise fallback path after enabling complex tracking + destroying a slot.
        stBatch.ensureComplexTrackingReady();
        stBatch.destroy(stBatch.particleAtSlot(2));
        stBatch.createMonomerBatch(0, 3, 2, {{1, 1}});
        assert(stBatch.liveCount() == 7);
        assert(stBatch.compartment(stBatch.particleAtSlot(2)) == 3);
        assert(stBatch.siteState(stBatch.particleAtSlot(2), 0) == 0);
        assert(stBatch.siteState(stBatch.particleAtSlot(2), 1) == 1);
    }

    // Verify IncrementalRuleIndex allSitesFree(), isClosedComplex(), and lazy noBonds
    // initialization (skipping Bound-requiring lists at init, then populating on bind).
    {
        ModelIR m;
        MoleculeTypeIR mtR{0, "R", {{"r", {}}, {"r", {}}}, false};
        MoleculeTypeIR mtL{1, "L", {{"l", {}}, {"l", {}}}, false};
        MoleculeTypeIR mtS{2, "S", {{"a", {}}, {"b", {}}}, false};
        m.molecule_types = {mtR, mtL, mtS};

        PatternIR pLFree;
        pLFree.addNode(1);
        pLFree.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pLFree.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Free, 1, 0, {}});

        PatternIR pLBound;
        pLBound.addNode(1);
        pLBound.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pLBound.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});

        PatternIR pRPartial;
        pRPartial.addNode(0);
        pRPartial.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});

        PatternIR pClosedDimer;
        pClosedDimer.addNode(1);
        pClosedDimer.addNode(2);
        pClosedDimer.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Free, 0, 0, {}});
        pClosedDimer.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
        pClosedDimer.nodes[1].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
        pClosedDimer.nodes[1].constraints.push_back({PatternIR::SiteConstraintKind::Free, 1, 0, {}});
        pClosedDimer.bonds.push_back({0, 1, 1, 0});

        PatternIR pOpenDimer;
        pOpenDimer.addNode(1);
        pOpenDimer.addNode(2);
        pOpenDimer.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 1, 0, {}});
        pOpenDimer.nodes[1].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
        pOpenDimer.bonds.push_back({0, 1, 1, 0});

        IncrementalRuleIndex idx(m);
        const auto idLFree = idx.registerSingleNode(pLFree, 0, nullptr);
        const auto idLBound = idx.registerSingleNode(pLBound, 0, nullptr);
        const auto idRPart = idx.registerSingleNode(pRPartial, 0, nullptr);
        const auto idClosed = idx.registerConnectedPattern(pClosedDimer, nullptr, nullptr);
        const auto idOpen = idx.registerConnectedPattern(pOpenDimer, nullptr, nullptr);

        assert(idx.singleList(idLFree).allSitesFree());
        assert(!idx.singleList(idLBound).allSitesFree());
        assert(!idx.singleList(idRPart).allSitesFree());
        assert(idx.connectedList(idClosed).isClosedComplex());
        assert(!idx.connectedList(idOpen).isClosedComplex());

        GenericGraphState st(m);
        const auto r0 = st.create(0);
        const auto l0 = st.create(1);
        const auto s0 = st.create(2);
        idx.initialize(st);
        assert(idx.singleList(idLFree).size() == 2); // 2 permutations of (l0, l1)
        assert(idx.singleList(idLBound).empty());
        assert(idx.singleList(idRPart).size() == 2);

        // Forming a bond lazily populates the skipped Bound-requiring list.
        st.bind(r0, 0, l0, 0);
        idx.sync(st);
        assert(idx.singleList(idLFree).empty());
        assert(idx.singleList(idLBound).size() == 1); // unique (free->1, bound->0) dup-site assignment
        assert(idx.singleList(idRPart).size() == 1);
        (void)s0;
    }

    // Verify SimpleBond/ConnectedPattern deduplication, findExisting* (forward & reversed),
    // deterministic_tree over a bivalent 2-copy dup-site bridge (Rec-Lig(l,l)-Rec), and
    // CompactNodeMatcher (>4 constraints overflow).
    {
        ModelIR m;
        MoleculeTypeIR mtRec{0, "Rec", {{"a", {}}, {"b", {"Y", "pY"}}, {"g", {"Y", "pY"}}, {"d", {"0", "1"}}, {"e", {"0", "1"}}}, false};
        MoleculeTypeIR mtLig{1, "Lig", {{"l", {}}, {"l", {}}}, false};
        m.molecule_types = {mtRec, mtLig};

        // 2-node SimpleBond dedup + reversed findExistingSimpleBond
        PatternIR pBond;
        pBond.addNode(0);
        pBond.addNode(1);
        pBond.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 1, 0, {}});
        pBond.bonds.push_back({0, 0, 1, 0});

        PatternIR pBondRev;
        pBondRev.addNode(1);
        pBondRev.addNode(0);
        pBondRev.nodes[1].constraints.push_back({PatternIR::SiteConstraintKind::State, 1, 0, {}});
        pBondRev.bonds.push_back({0, 0, 1, 0});

        // 3-node Rec1(a!1,b~Y) - Lig(l!1,l!2) - Rec2(a!2,g~pY) with Rec1 as sole relevant node
        PatternIR pBridge;
        pBridge.addNode(0);
        pBridge.addNode(1);
        pBridge.addNode(0);
        pBridge.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 1, 0, {}});
        pBridge.nodes[2].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 1, {}});
        pBridge.bonds.push_back({0, 0, 1, 0});
        pBridge.bonds.push_back({1, 1, 2, 0});
        std::vector<bool> relNodes{true, false, false};

        // 5-constraint SingleNodeList to exercise CompactNodeMatcher overflow fallback
        PatternIR pFiveC;
        pFiveC.addNode(0);
        pFiveC.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::Bound, 0, 0, {}});
        pFiveC.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 1, 0, {}});
        pFiveC.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 0, {}});
        pFiveC.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 3, 1, {}});
        pFiveC.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 4, 1, {}});

        IncrementalRuleIndex idx(m);
        const auto b1 = idx.registerSimpleBond(pBond);
        const auto b2 = idx.registerSimpleBond(pBond);
        assert(b1 == b2 && idx.bondListCount() == 1);
        assert(idx.findExistingSimpleBond(pBond, false) == b1);
        assert(idx.findExistingSimpleBond(pBondRev, false) == IncrementalRuleIndex::kNone);
        assert(idx.findExistingSimpleBond(pBondRev, true) == b1);

        const auto c1 = idx.registerConnectedPattern(pBridge, &relNodes, nullptr);
        const auto c2 = idx.registerConnectedPattern(pBridge, &relNodes, nullptr);
        assert(c1 == c2 && idx.connectedListCount() == 1);
        assert(idx.connectedList(c1).deterministic_tree);
        assert(idx.connectedList(c1).single_match_dedup);

        const auto cPlain = idx.registerConnectedPattern(pBridge, nullptr, nullptr);
        assert(cPlain != c1);
        assert(idx.findExistingConnectedPattern(pBridge) == cPlain);

        const auto s5 = idx.registerSingleNode(pFiveC, 0, nullptr);
        assert(idx.singleList(s5).compact_node.overflow);

        GenericGraphState st(m);
        const auto r1 = st.create(0);
        const auto r2 = st.create(0);
        const auto lig = st.create(1);
        st.setSiteState(r1, 3, 1);
        st.setSiteState(r1, 4, 1);
        st.setSiteState(r2, 2, 1); // g~pY
        st.bind(r1, 0, lig, 1);    // deliberately bind site 1 first (reversed dup-site order!)
        st.bind(r2, 0, lig, 0);
        idx.initialize(st);
        assert(idx.singleList(s5).size() == 1);
        assert(idx.bondList(b1).size() == 2); // r1-lig and r2-lig (both have b~Y)
        assert(idx.connectedList(c1).size() == 1); // anchor r1 -> lig(1->0) -> r2(g~pY)
        const auto emb = idx.connectedList(c1).buildEmbeddingAt(0);
        assert(emb.particle(0) == r1 && emb.particle(1) == lig && emb.particle(2) == r2);
        assert(emb.mappedSite(1, 0) == 1 && emb.mappedSite(1, 1) == 0);

        // Mutating r2.g to 0 invalidates c1 via conn_by_type_site_ + BFS; restoring restores it.
        st.setSiteState(r2, 2, 0);
        idx.sync(st);
        assert(idx.connectedList(c1).empty());
        st.setSiteState(r2, 2, 1);
        idx.sync(st);
        assert(idx.connectedList(c1).size() == 1);
    }

    // Verify GenericMatcher::countMatches O(N) fast paths (2-node SameComplex same/distinct/interchangeable,
    // 2-node SimpleBond, and 3-node connected chain + cyclic triangle) match enumerate().size() exactly.
    {
        ModelIR m;
        MoleculeTypeIR mtA{0, "A", {{"x", {}}, {"y", {}}, {"s", {"0", "1"}}}, false};
        MoleculeTypeIR mtB{1, "B", {{"x", {}}, {"y", {}}}, false};
        MoleculeTypeIR mtC{2, "C", {{"x", {}}, {"y", {}}}, false};
        m.molecule_types = {mtA, mtB, mtC};

        GenericGraphState st(m);
        // Complex 1: triangle A0-B0-C0-A0 plus A1 attached to B0 via nothing (no, attach A1 to A0)
        const auto a0 = st.create(0);
        const auto a1 = st.create(0);
        const auto a2 = st.create(0);
        const auto b0 = st.create(1);
        const auto c0 = st.create(2);
        st.setSiteState(a0, 2, 1);
        st.setSiteState(a1, 2, 0);
        st.setSiteState(a2, 2, 1);
        st.bind(a0, 0, b0, 0);
        st.bind(b0, 1, c0, 0);
        st.bind(c0, 1, a0, 1);
        // Complex 2: A1 - A2 dimer
        st.bind(a1, 0, a2, 0);
        // Monomer A3
        const auto a3 = st.create(0);
        (void)a3;

        GenericMatcher gm(m);

        // 2-node SameComplex same-type ordered (A().A())
        PatternIR pSameOrd;
        pSameOrd.addNode(0);
        pSameOrd.addNode(0);
        pSameOrd.molecularity.push_back({MolecularityKind::SameComplex, 0, 1});
        assert(gm.countMatches(pSameOrd, st) == gm.enumerate(pSameOrd, st).size());
        assert(gm.countMatches(pSameOrd, st) == 2); // (a1,a2) and (a2,a1)

        // 2-node SameComplex same-type interchangeable
        PatternIR pSameInter = pSameOrd;
        pSameInter.interchangeable.push_back({0, 1});
        assert(gm.countMatches(pSameInter, st) == gm.enumerate(pSameInter, st).size());
        assert(gm.countMatches(pSameInter, st) == 1);

        // 2-node SameComplex same-type asymmetric constraints (A(s~0).A(s~1))
        PatternIR pSameAsym = pSameOrd;
        pSameAsym.nodes[0].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 0, {}});
        pSameAsym.nodes[1].constraints.push_back({PatternIR::SiteConstraintKind::State, 2, 1, {}});
        assert(gm.countMatches(pSameAsym, st) == gm.enumerate(pSameAsym, st).size());
        assert(gm.countMatches(pSameAsym, st) == 1);

        // 2-node SameComplex distinct types (A().C())
        PatternIR pSameDist;
        pSameDist.addNode(0);
        pSameDist.addNode(2);
        pSameDist.molecularity.push_back({MolecularityKind::SameComplex, 0, 1});
        assert(gm.countMatches(pSameDist, st) == gm.enumerate(pSameDist, st).size());
        assert(gm.countMatches(pSameDist, st) == 1);

        // 2-node SimpleBond (A(x!1).B(x!1))
        PatternIR pSB;
        pSB.addNode(0);
        pSB.addNode(1);
        pSB.bonds.push_back({0, 0, 1, 0});
        assert(gm.countMatches(pSB, st) == gm.enumerate(pSB, st).size());
        assert(gm.countMatches(pSB, st) == 1);

        // 3-node cyclic triangle (A(x!1,y!3).B(x!1,y!2).C(x!2,y!3))
        PatternIR pTri;
        pTri.addNode(0);
        pTri.addNode(1);
        pTri.addNode(2);
        pTri.bonds.push_back({0, 0, 1, 0});
        pTri.bonds.push_back({1, 1, 2, 0});
        pTri.bonds.push_back({2, 1, 0, 1});
        assert(gm.countMatches(pTri, st) == gm.enumerate(pTri, st).size());
        assert(gm.countMatches(pTri, st) == 1);
    }
    std::cout << "nfnext tests: PASS\n";
    return 0;
}
