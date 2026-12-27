#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <thread>
#include <vector>

#include "parser/BNGAstVisitor.hpp"
#include "engine/NetworkGenerator.hpp"
#include "core/Ullmann.hpp"
#include "core/PatternMatching.hpp"

using namespace bng;

static std::unique_ptr<ast::Model> parseModel(const std::string& bngl) {
    return parser::parseModel(bngl);
}

TEST_CASE("Ullmann: pattern matches species (positive)", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b,x~0~1)
    B(a)
end molecule types
begin seed species
    A(b!1,x~0).B(a!1) 100
end seed species
begin observables
    Molecules Bound A(b!+)
end observables
begin reaction rules
    A(x~0) -> A(x~1) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    // Observable A(b!+) should match species A(b!1,x~0).B(a!1) and A(b!1,x~1).B(a!1)
    REQUIRE(network.species.size() == 2);
}

TEST_CASE("Ullmann: pattern does not match species (negative)", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b,x~0~1)
    B(a)
end molecule types
begin seed species
    A(b,x~0) 100
end seed species
begin observables
    Molecules Bound A(b!+)
end observables
begin reaction rules
    A(x~0) -> A(x~1) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    // A(b,x~0) has b unbound — should NOT match A(b!+)
    // Observable should have weight 0 for unbound species
    REQUIRE(network.species.size() == 2);
}

TEST_CASE("Ullmann: wildcard state matching", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(x~0~1~2)
end molecule types
begin seed species
    A(x~0) 100
end seed species
begin observables
    Molecules AnyState A(x)
end observables
begin reaction rules
    A(x~0) -> A(x~1) k
    A(x~1) -> A(x~2) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    // A(x) with no state specified should match all three states
    REQUIRE(network.species.size() == 3);
}

TEST_CASE("Ullmann: bond pattern matching !+ and !?", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    kf 1.0
    kr 0.5
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 100
    B(a) 100
end seed species
begin observables
    Molecules FreeSites A(b)
    Molecules BoundSites A(b!+)
    Molecules AnyBond A(b!?)
end observables
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) kf, kr
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.species.size() == 3);
}

TEST_CASE("Ullmann: empty pattern, infeasible M0 early exit, and self-automorphism aliasing", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    kf 1.0
    kr 0.5
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b!1).A(b!1) 100
    B(a) 50
end seed species
begin reaction rules
    A(b!1).A(b!1) -> A(b) + A(b) kr
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test_ullmann_edge.bngl"));
    REQUIRE(network.species.size() == 3);

    // 1. Empty pattern returns 0 maps cleanly.
    BNGcore::PatternGraph emptyPattern;
    const auto& dimerGraph = network.species.get(0).getSpeciesGraph().getGraph();
    {
        BNGcore::UllmannSGIso emptyMatcher(emptyPattern, dimerGraph);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(emptyMatcher.find_maps(maps) == 0);
        REQUIRE(maps.size() == 0);
    }

    // 2. Infeasible M0 early exit (B does not occur in A.A dimer).
    const auto& bGraph = network.species.get(1).getSpeciesGraph().getGraph();
    {
        BNGcore::UllmannSGIso mismatch(bGraph, dimerGraph);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(mismatch.find_maps(maps) == 0);
        REQUIRE(maps.size() == 0);
    }

    // 3. Self-automorphism (&Ga == &Gb) on symmetric A(b!1).A(b!1) dimer yields 2 automorphisms.
    REQUIRE(bng::core::countExactPatternAutomorphisms(dimerGraph) == 2);
    {
        BNGcore::UllmannSGIso selfMatcher(dimerGraph, dimerGraph);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(selfMatcher.find_maps(maps) == 2);
    }

    // 4. find_maps preserves Gb's canonical Nauty node indices across matches.
    dimerGraph.get_label();
    std::vector<int> canonicalIndices;
    for (auto it = dimerGraph.begin(); it != dimerGraph.end(); ++it) {
        canonicalIndices.push_back((*it)->get_index());
    }
    {
        BNGcore::UllmannSGIso matcher(dimerGraph, dimerGraph);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(matcher.find_maps(maps) == 2);
    }
    std::vector<int> afterIndices;
    for (auto it = dimerGraph.begin(); it != dimerGraph.end(); ++it) {
        afterIndices.push_back((*it)->get_index());
    }
    REQUIRE(afterIndices == canonicalIndices);

    // 5. find_first_map stops immediately on first accepted map and respects predicate rejection.
    {
        BNGcore::UllmannSGIso matcher(dimerGraph, dimerGraph);
        std::size_t visited = 0;
        REQUIRE(matcher.find_first_map([&](const BNGcore::Map&) {
            ++visited;
            return true;
        }));
        REQUIRE(visited == 1);
    }
    {
        BNGcore::UllmannSGIso matcher(dimerGraph, dimerGraph);
        std::size_t visited = 0;
        REQUIRE_FALSE(matcher.find_first_map([&](const BNGcore::Map&) {
            ++visited;
            return false;
        }));
        REQUIRE(visited == 2);
    }
    {
        BNGcore::UllmannSGIso matcher(dimerGraph, dimerGraph);
        matcher.set_max_maps(1);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(matcher.find_maps(maps) == 1);
        REQUIRE(maps.size() == 1);
    }
}

TEST_CASE("Ullmann: multi-word bitset path for graphs with >64 nodes", "[Ullmann]") {
    // Build a chain of 16 A(l,r,x~0) molecules linked l-r:
    // 16 molecules + 48 components + 15 bound bonds + 2 unbound markers = 81 nodes (> 64).
    std::string chain;
    for (int i = 0; i < 16; ++i) {
        if (i > 0) chain += ".";
        chain += "A(l";
        if (i > 0) chain += "!" + std::to_string(i);
        chain += ",r";
        if (i + 1 < 16) chain += "!" + std::to_string(i + 1);
        chain += ",x~0)";
    }
    auto model = parseModel(
        "begin parameters\n  k 1.0\nend parameters\n"
        "begin molecule types\n  A(l,r,x~0~1)\nend molecule types\n"
        "begin seed species\n  " + chain + " 1\n"
        "  A(l,r!1,x~0).A(l!1,r,x~0) 1\n"
        "end seed species\n"
        "begin reaction rules\n  A(r!1,x~0).A(l!1,x~0) -> A(r!1,x~1).A(l!1,x~0) k\nend reaction rules\n"
        "begin actions\n  generate_network({overwrite=>1,max_iter=>1})\nend actions\n");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test_ullmann_gt64.bngl"));
    const auto& chainGraph = network.species.get(0).getSpeciesGraph().getGraph();
    REQUIRE(chainGraph.size() > 64);

    // Self-isomorphism on a directed asymmetric l-r chain of 16 A's has exactly 1 automorphism.
    {
        BNGcore::UllmannSGIso selfMatcher(chainGraph, chainGraph);
        BNGcore::List<BNGcore::Map> maps;
        REQUIRE(selfMatcher.find_maps(maps) == 1);
        REQUIRE(maps.size() == 1);
    }
    {
        BNGcore::UllmannSGIso selfMatcher(chainGraph, chainGraph);
        REQUIRE(selfMatcher.find_first_map([](const BNGcore::Map&) { return true; }));
    }
    // 15 internal l-r bonds in the 16-mer chain -> 15 distinct single-step chain matches -> 15 new chain species + 1 dimer product + 2 seeds = 18 species.
    REQUIRE(network.species.size() == 18);
}

TEST_CASE("Ullmann: concurrent find_maps on shared const PatternGraphs is thread-safe", "[Ullmann]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b,x~0~1)
    B(a)
end molecule types
begin seed species
    A(b!1,x~0).B(a!1) 1
end seed species
begin reaction rules
    A(b!1,x~0).B(a!1) -> A(b!1,x~1).B(a!1) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");
    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test_ullmann_mt.bngl"));
    const auto& speciesGraph = network.species.get(0).getSpeciesGraph().getGraph();
    speciesGraph.get_label();
    std::vector<int> expectedIndices;
    for (auto it = speciesGraph.begin(); it != speciesGraph.end(); ++it) {
        expectedIndices.push_back((*it)->get_index());
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&]() {
            for (int iter = 0; iter < 500; ++iter) {
                BNGcore::UllmannSGIso matcher(speciesGraph, speciesGraph);
                BNGcore::List<BNGcore::Map> maps;
                if (matcher.find_maps(maps) != 1) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    REQUIRE(failures.load() == 0);

    std::vector<int> afterIndices;
    for (auto it = speciesGraph.begin(); it != speciesGraph.end(); ++it) {
        afterIndices.push_back((*it)->get_index());
    }
    REQUIRE(afterIndices == expectedIndices);
}

TEST_CASE("Ullmann: reusable reset_target, constrain_node, for_each_match, and Map move", "[Ullmann]") {
    // 16-molecule chain (>64 nodes) plus a 2-molecule dimer (<=64 nodes) to exercise
    // both multi-word and single-word dirty-row/singleton refinement and target reuse.
    std::string chain;
    for (int i = 0; i < 16; ++i) {
        if (i > 0) chain += ".";
        chain += "A(l";
        if (i > 0) chain += "!" + std::to_string(i);
        chain += ",r";
        if (i + 1 < 16) chain += "!" + std::to_string(i + 1);
        chain += ",x~0)";
    }
    auto model = parseModel(
        "begin parameters\n  k 1.0\nend parameters\n"
        "begin molecule types\n  A(l,r,x~0~1)\nend molecule types\n"
        "begin seed species\n  " + chain + " 1\n"
        "  A(l,r!1,x~0).A(l!1,r,x~0) 1\n"
        "  A(l,r,x~1) 1\n"
        "end seed species\n"
        "begin reaction rules\n"
        "  A(r!1,x~0).A(l!1,x~0) -> A(r!1,x~1).A(l!1,x~0) k\n"
        "end reaction rules\n"
        "begin actions\n  generate_network({overwrite=>1,max_iter=>1})\nend actions\n");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test_ullmann_reuse.bngl"));
    const auto& pattern = model->getReactionRules()[0].getReactantPatterns()[0].getGraph();
    const auto& chainGraph = network.species.get(0).getSpeciesGraph().getGraph();
    const auto& dimerGraph = network.species.get(1).getSpeciesGraph().getGraph();
    const auto& monomerGraph = network.species.get(2).getSpeciesGraph().getGraph();
    REQUIRE(chainGraph.size() > 64);
    REQUIRE(dimerGraph.size() <= 64);

    // Find first molecule node in pattern
    const BNGcore::Node* firstPatMol = nullptr;
    size_t firstPatMolIdx = 0;
    const auto& pNodes = pattern.node_vector();
    for (size_t i = 0; i < pNodes.size(); ++i) {
        if (pNodes[i]->in_degree() == 0 && !pNodes[i]->get_type().is_bond_type()) {
            firstPatMol = pNodes[i];
            firstPatMolIdx = i;
            break;
        }
    }
    REQUIRE(firstPatMol != nullptr);

    // Reuse a single matcher across 3 different target graphs (multi-word, single-word, infeasible).
    BNGcore::UllmannSGIso reusable(pattern);

    reusable.reset_target(chainGraph);
    size_t chainMatches = 0;
    std::vector<const BNGcore::Node*> matchedAnchors;
    reusable.for_each_match([&](BNGcore::Node* const* cur, size_t n) {
        REQUIRE(n == pattern.size());
        ++chainMatches;
        matchedAnchors.push_back(cur[firstPatMolIdx]);
        return true;
    });
    REQUIRE(chainMatches == 15);

    // Anchor to a specific molecule in the >64-node chain -> exactly 1 match.
    reusable.constrain_node(firstPatMol, matchedAnchors[7]);
    size_t anchoredMatches = 0;
    reusable.for_each_match([&](BNGcore::Node* const* cur, size_t) {
        REQUIRE(cur[firstPatMolIdx] == matchedAnchors[7]);
        ++anchoredMatches;
        return true;
    });
    REQUIRE(anchoredMatches == 1);

    // Switch target to monomer (infeasible) -> clears constraint and returns 0.
    reusable.reset_target(monomerGraph);
    REQUIRE(reusable.for_each_match([](BNGcore::Node* const*, size_t) { return true; }) == 0);

    // Switch target to dimer (<=64 nodes) -> exactly 1 match, verify move of materialized Map.
    reusable.reset_target(dimerGraph);
    BNGcore::Map movedMap;
    size_t dimerMatches = reusable.for_each_match([&](BNGcore::Node* const*, size_t) {
        BNGcore::Map tmp = reusable.materialize_map();
        movedMap = std::move(tmp);
        return true;
    });
    REQUIRE(dimerMatches == 1);
    REQUIRE(movedMap.size() == pattern.size());
    REQUIRE(movedMap.get_source_graph() == &pattern);
    REQUIRE(movedMap.get_target_graph() == &dimerGraph);
}

TEST_CASE("PatternMatching: anchored countPatternMatchesForScopedMolecule and wildcard bond dedup", "[Ullmann][PatternMatching]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    S(n,s,x~U~D)
end molecule types
begin seed species
    S(n!1,s!2,x~U).S(n!3,s!1,x~D).S(n!2,s!3,x~U) 1
end seed species
begin reaction rules
    S(n!1,x~U).S(s!1,x~D) -> S(n!1,x~D).S(s!1,x~D) k
    S(n!+,x~U) -> S(n!+,x~D) k
    S(n!?,x~U) -> S(n!?,x~D) k
end reaction rules
begin actions
    generate_network({overwrite=>1,max_iter=>1})
end actions
)");
    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test_pattern_matching_scoped.bngl"));
    const auto& species = network.species.get(0).getSpeciesGraph();
    const auto& rules = model->getReactionRules();
    const auto& exactBondPat = rules[0].getReactantPatterns()[0];
    const auto& boundWildPat = rules[1].getReactantPatterns()[0];
    const auto& anyWildPat = rules[2].getReactantPatterns()[0];

    // Collect the 3 S molecule nodes in the 3-ring (2 in state U, 1 in state D).
    std::vector<const BNGcore::Node*> uMols;
    std::vector<const BNGcore::Node*> dMols;
    for (const BNGcore::Node* node : species.getGraph().node_vector()) {
        if (node->in_degree() != 0 || node->get_type().is_bond_type()) continue;
        bool isU = false;
        for (auto it = node->edges_out_begin(); it != node->edges_out_end(); ++it) {
            if ((*it)->get_type().get_type_name() == "x" &&
                (*it)->get_state().get_BNG2_string() == "~U") {
                isU = true;
            }
        }
        if (isU) uMols.push_back(node);
        else dMols.push_back(node);
    }
    REQUIRE(uMols.size() == 2);
    REQUIRE(dMols.size() == 1);

    // Unscoped counts across the 3-ring:
    REQUIRE(core::patternMatchesSpecies(exactBondPat, species));
    REQUIRE(core::countPatternMatches(exactBondPat, species) == 1);
    REQUIRE(core::countPatternMatches(boundWildPat, species) == 2);
    REQUIRE(core::countPatternMatches(anyWildPat, species) == 2);

    // Scoped counts summed across all molecules must equal unscoped counts,
    // and D-state anchor must yield 0 for U-anchored patterns.
    std::size_t sumExact = 0;
    std::size_t sumBoundWild = 0;
    std::size_t sumAnyWild = 0;
    for (const BNGcore::Node* m : uMols) {
        sumExact += core::countPatternMatchesForScopedMolecule(exactBondPat, species, m);
        sumBoundWild += core::countPatternMatchesForScopedMolecule(boundWildPat, species, m);
        sumAnyWild += core::countPatternMatchesForScopedMolecule(anyWildPat, species, m);
    }
    REQUIRE(sumExact == 1);
    REQUIRE(sumBoundWild == 2);
    REQUIRE(sumAnyWild == 2);
    REQUIRE(core::countPatternMatchesForScopedMolecule(exactBondPat, species, dMols[0]) == 0);
    REQUIRE(core::countPatternMatchesForScopedMolecule(boundWildPat, species, dMols[0]) == 0);
    REQUIRE(core::countPatternMatchesForScopedMolecule(anyWildPat, species, dMols[0]) == 0);
}

TEST_CASE("Core: NodeType hash equality and LabelState fast comparison semantics", "[Ullmann][Core]") {
    BNGcore::LabelStateType stType1("S", "0");
    stType1.add_state("P");
    stType1.add_state("PP");
    BNGcore::LabelStateType stType2("S", "0");
    stType2.add_state("P");
    stType2.add_state("PP");

    // Distinct NodeType instances with identical name+parent must compare equal;
    // same name with different parent (molecule vs component) must compare unequal.
    BNGcore::EntityType molA1("X", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType molA2("X", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX("X", molA1, stType1);
    REQUIRE(molA1 == molA2);
    REQUIRE(molA1.type_hash() == molA2.type_hash());
    REQUIRE(molA1 != compX);
    REQUIRE(BNGcore::BOND_NODE_TYPE.is_bond_type());
    REQUIRE(BNGcore::BOND_NODE_TYPE == BNGcore::BOND_NODE_TYPE);

    // LabelState wildcard transitions via set_state and 1-char/multi-char equality.
    // Compare through const BNGcore::State& to match virtual State::operator==
    // and avoid C++20 reversed-operator ambiguity on Clang 15.
    BNGcore::LabelState s0(stType1, "0");
    BNGcore::LabelState sP(stType1, "P");
    BNGcore::LabelState sPP(stType1, "PP");
    BNGcore::LabelState sWild(stType2, "?");
    const BNGcore::State& bs0 = s0;
    const BNGcore::State& bsP = sP;
    const BNGcore::State& bsPP = sPP;
    const BNGcore::State& bsWild = sWild;
    REQUIRE_FALSE(s0.is_wildcard());
    REQUIRE(sWild.is_wildcard());
    REQUIRE(bs0 == bsWild);
    REQUIRE(bsWild == bsPP);
    REQUIRE(bs0 != bsP);
    REQUIRE(bsP != bsPP);
    REQUIRE(s0.less(sP));
    REQUIRE(sP.less(sPP));
    REQUIRE(s0.set_state("?"));
    REQUIRE(s0.is_wildcard());
    REQUIRE(bs0 == bsP);
    REQUIRE(s0.set_state("PP"));
    REQUIRE_FALSE(s0.is_wildcard());
    REQUIRE(bs0 == bsPP);
    REQUIRE(bs0 != bsP);
}

TEST_CASE("PatternGraph MatchIndex invalidates on mutation and survives move", "[ullmann][core]") {
    BNGcore::LabelStateType stType("S", "0");
    stType.add_state("P");
    BNGcore::EntityType molA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX("x", molA, stType);

    // Pattern: A(x~P!+) — molecule A with component x~P bound to a bond node.
    BNGcore::PatternGraph pat;
    auto* pMol = pat.add_node(*std::make_unique<BNGcore::Node>(molA));
    auto* pComp = pat.add_node(*std::make_unique<BNGcore::Node>(compX));
    pat.set_node_state(pComp, BNGcore::LabelState(stType, "P"));
    auto* pBond = pat.add_node(*std::make_unique<BNGcore::Node>(BNGcore::BOND_NODE_TYPE));
    pat.set_node_state(pBond, BNGcore::BOUND_STATE);
    pat.add_edge(pMol, pComp);
    pat.add_edge(pComp, pBond);

    // Target starts without bond -> 0 matches (populates MatchIndex).
    BNGcore::PatternGraph target;
    auto* tMol = target.add_node(*std::make_unique<BNGcore::Node>(molA));
    auto* tComp = target.add_node(*std::make_unique<BNGcore::Node>(compX));
    target.set_node_state(tComp, BNGcore::LabelState(stType, "P"));
    target.add_edge(tMol, tComp);

    BNGcore::UllmannSGIso matcher(pat, target);
    BNGcore::List<BNGcore::Map> maps;
    REQUIRE(matcher.find_maps(maps) == 0);

    // Mutate target by adding bound bond node & edge -> MatchIndex must invalidate.
    auto* tBond = target.add_node(*std::make_unique<BNGcore::Node>(BNGcore::BOND_NODE_TYPE));
    target.set_node_state(tBond, BNGcore::BOUND_STATE);
    target.add_edge(tComp, tBond);

    matcher.reset_target(target);
    maps.clear();
    REQUIRE(matcher.find_maps(maps) == 1);

    // Move target into a new graph and verify cached MatchIndex & adjacency remain valid.
    BNGcore::PatternGraph movedTarget(std::move(target));
    matcher.reset_target(movedTarget);
    maps.clear();
    REQUIRE(matcher.find_maps(maps) == 1);

    // Delete edge -> MatchIndex must invalidate and match count drops to 0.
    movedTarget.delete_edge(tComp, tBond);
    matcher.reset_target(movedTarget);
    maps.clear();
    REQUIRE(matcher.find_maps(maps) == 0);
}

TEST_CASE("Node SmallNodeVector spill and inline/shared State copy-on-write", "[ullmann][core]") {
    BNGcore::LabelStateType stType("S", "0");
    stType.add_state("P");
    BNGcore::EntityType molA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX("x", molA, stType);

    // Inline LabelState construction, copy, state update, and destruction.
    BNGcore::Node c1(compX);
    REQUIRE(c1.get_state().get_BNG2_string() == "~0");
    REQUIRE(c1.set_state(BNGcore::LabelState(stType, "P")));
    REQUIRE(c1.get_state().get_BNG2_string() == "~P");
    BNGcore::Node c2(c1);
    REQUIRE(c2.get_state().get_BNG2_string() == "~P");
    REQUIRE(c2.set_state(BNGcore::LabelState(stType, "0")));
    REQUIRE(c1.get_state().get_BNG2_string() == "~P");
    REQUIRE(c2.get_state().get_BNG2_string() == "~0");

    // Shared static BondState isolation through set_state().
    BNGcore::Node b1(BNGcore::BOND_NODE_TYPE);
    REQUIRE(b1.get_state() == BNGcore::UNBOUND_STATE);
    REQUIRE(b1.set_state(BNGcore::BOUND_STATE));
    REQUIRE(b1.get_state() == BNGcore::BOUND_STATE);
    BNGcore::Node b2(b1);
    REQUIRE(b2.set_state(BNGcore::UNBOUND_STATE));
    REQUIRE(b2.get_state() == BNGcore::UNBOUND_STATE);
    REQUIRE(b1.get_state() == BNGcore::BOUND_STATE);
    REQUIRE(BNGcore::BOUND_STATE.get_BNG2_string() == "!+");

    // SmallNodeVector heap spill (>2 in-edges, >8 out-edges) and swap-remove delete.
    BNGcore::Node hub(molA);
    std::vector<std::unique_ptr<BNGcore::Node>> children;
    for (int i = 0; i < 12; ++i) {
        children.push_back(std::make_unique<BNGcore::Node>(compX));
        hub.add_edge_out(children.back().get());
        hub.add_edge_in(children.back().get());
    }
    REQUIRE(hub.out_degree() == 12);
    REQUIRE(hub.in_degree() == 12);
    REQUIRE(hub.find_out_edge(children[9].get()) != hub.edges_out_end());
    REQUIRE(hub.delete_edge_out(children[9].get()));
    REQUIRE(hub.delete_edge_in(children[3].get()));
    REQUIRE(hub.out_degree() == 11);
    REQUIRE(hub.in_degree() == 11);
    REQUIRE(hub.find_out_edge(children[9].get()) == hub.edges_out_end());
    REQUIRE(hub.find_in_edge(children[3].get()) == hub.edges_in_end());

    // Process-wide singleton identity across TUs: Node constructed in Node.cpp
    // shares the exact same BOUND_STATE / UNBOUND_STATE / BOND_NODE_TYPE /
    // NULL_STATE_TYPE addresses visible to callers in other TUs.
    BNGcore::Node bondCheck(BNGcore::BOND_NODE_TYPE);
    REQUIRE(&bondCheck.get_type() == &BNGcore::BOND_NODE_TYPE);
    REQUIRE(&bondCheck.get_state() == &BNGcore::UNBOUND_STATE);
    REQUIRE(&bondCheck.get_state().get_type() == &BNGcore::BOND_STATE_TYPE);
    REQUIRE(bondCheck.set_state(BNGcore::BOUND_STATE));
    REQUIRE(&bondCheck.get_state() == &BNGcore::BOUND_STATE);
    BNGcore::Node molCheck(molA);
    REQUIRE(&molCheck.get_state().get_type() == &BNGcore::NULL_STATE_TYPE);
}

TEST_CASE("Strict node/state compare and stack/heap Nauty canonicalization preserve exact labels") {
    BNGcore::LabelStateType stType("st", "0");
    stType.add_state("1");
    stType.add_state("P");
    BNGcore::EntityType molA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType molB("B", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX_A("x", molA, stType);
    BNGcore::EntityType compX_B("x", molB, stType);

    // compare_node_types_strict: pointer identity, lexical name, and parent-type tie-break.
    REQUIRE(BNGcore::compare_node_types_strict(molA, molA) == 0);
    REQUIRE(BNGcore::compare_node_types_strict(molA, molB) < 0);
    REQUIRE(BNGcore::compare_node_types_strict(molB, molA) > 0);
    REQUIRE(BNGcore::compare_node_types_strict(compX_A, compX_B) < 0);
    REQUIRE(BNGcore::compare_node_types_strict(compX_B, compX_A) > 0);

    // compare_states_strict: singleton identity, same-type LabelState, and BondState ordering.
    BNGcore::LabelState s0(stType, "0");
    BNGcore::LabelState s1(stType, "1");
    BNGcore::LabelState sP(stType, "P");
    REQUIRE(BNGcore::compare_states_strict(s0, s0) == 0);
    REQUIRE(BNGcore::compare_states_strict(s0, s1) < 0);
    REQUIRE(BNGcore::compare_states_strict(sP, s1) > 0);
    REQUIRE(BNGcore::compare_states_strict(BNGcore::BOUND_STATE, BNGcore::BOUND_STATE) == 0);
    REQUIRE(BNGcore::compare_states_strict(BNGcore::BOUND_STATE, BNGcore::UNBOUND_STATE) != 0);

    // Verify canonical labeling on a large symmetric ring (>128 nodes, exercising heap fallback)
    // and repeated calls reusing the persistent Nauty canonical-graph buffer.
    auto buildRing = [&](int numMols, bool reverseAdd) {
        BNGcore::PatternGraph g;
        std::vector<BNGcore::Node*> lefts;
        std::vector<BNGcore::Node*> rights;
        for (int i = 0; i < numMols; ++i) {
            int idx = reverseAdd ? (numMols - 1 - i) : i;
            auto* m = new BNGcore::Node(molA);
            auto* c1 = new BNGcore::Node(compX_A);
            auto* c2 = new BNGcore::Node(compX_A);
            c1->set_state((idx % 2 == 0) ? s0 : s1);
            c2->set_state(s0);
            g.add_node(m);
            g.add_node(c1);
            g.add_node(c2);
            g.add_edge(m, c1);
            g.add_edge(m, c2);
            lefts.push_back(c1);
            rights.push_back(c2);
        }
        for (int i = 0; i < numMols; ++i) {
            auto* b = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            b->set_state(BNGcore::BOUND_STATE);
            g.add_node(b);
            g.add_edge(rights[static_cast<std::size_t>(i)], b);
            g.add_edge(lefts[static_cast<std::size_t>((i + 1) % numMols)], b);
        }
        return g;
    };

    // 40 molecules * 4 nodes = 160 nodes (> kStackMax=128)
    auto gLarge1 = buildRing(40, false);
    auto gLarge2 = buildRing(40, true);
    const std::string lbl1 = gLarge1.get_label_ref();
    const std::string lbl2 = gLarge2.get_label();
    REQUIRE(!lbl1.empty());
    REQUIRE(lbl1 == lbl2);

    // Small symmetric graph immediately after large graph (persistent Nauty buffer shrink/reuse).
    auto gSmall1 = buildRing(4, false);
    auto gSmall2 = buildRing(4, true);
    REQUIRE(gSmall1.get_label_ref() == gSmall2.get_label());
}

TEST_CASE("PatternGraph::structure_version invalidates PatternMatching cache on mutation") {
    BNGcore::LabelStateType stType("st", "0");
    stType.add_state("1");
    BNGcore::EntityType molA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX("x", molA, stType);

    // Target: A(x~1)
    BNGcore::PatternGraph target;
    auto* tm = new BNGcore::Node(molA);
    auto* tc = new BNGcore::Node(compX);
    tc->set_state(BNGcore::LabelState(stType, "1"));
    target.add_node(tm);
    target.add_node(tc);
    target.add_edge(tm, tc);

    // Pattern: initially A(x~0) -> 0 matches
    BNGcore::PatternGraph pattern;
    auto* pm = new BNGcore::Node(molA);
    auto* pc = new BNGcore::Node(compX);
    pc->set_state(BNGcore::LabelState(stType, "0"));
    pattern.add_node(pm);
    pattern.add_node(pc);
    pattern.add_edge(pm, pc);

    const uint64_t v0 = pattern.structure_version();
    REQUIRE(!bng::core::patternMatchesSpecies(pattern, target));
    REQUIRE(bng::core::countPatternMatches(pattern, target) == 0);

    // Mutate pattern state in-place to A(x~1) -> must bump structure_version and match!
    REQUIRE(pattern.set_node_state(pc, BNGcore::LabelState(stType, "1")));
    const uint64_t v1 = pattern.structure_version();
    REQUIRE(v1 != v0);
    REQUIRE(bng::core::patternMatchesSpecies(pattern, target));
    REQUIRE(bng::core::countPatternMatches(pattern, target) == 1);

    // Add a required bound bond node -> must bump structure_version and stop matching!
    auto* pb = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
    pb->set_state(BNGcore::BOUND_STATE);
    pattern.add_node(pb);
    pattern.add_edge(pc, pb);
    REQUIRE(pattern.structure_version() != v1);
    REQUIRE(!bng::core::patternMatchesSpecies(pattern, target));
    REQUIRE(bng::core::countPatternMatches(pattern, target) == 0);
}

TEST_CASE("PatternGraph bulk build and inline typed Node constructors preserve MatchIndex invalidation",
          "[ullmann][core]") {
    BNGcore::LabelStateType stType("st", "0");
    stType.add_state("P");
    BNGcore::EntityType molA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType compX("x", molA, stType);

    BNGcore::PatternGraph g;
    g.reserve_nodes(3);
    auto* m = new BNGcore::Node(molA);
    auto* c = new BNGcore::Node(compX, BNGcore::LabelState(stType, "P"));
    auto* u = new BNGcore::Node(BNGcore::BOND_NODE_TYPE, BNGcore::UNBOUND_STATE);
    g.add_node_bulk(m);
    g.add_node_bulk(c);
    g.add_node_bulk(u);
    g.add_edge_bulk(m, c);
    g.add_edge_bulk(c, u);

    REQUIRE(c->get_state().get_BNG2_string() == "~P");
    REQUIRE(&u->get_state() == &BNGcore::UNBOUND_STATE);
    REQUIRE(g.get_BNG2_string() == "A(x~P)");

    // Populate match_index(), then bulk-mutate and verify finish_bulk_build invalidates it.
    const auto v0 = g.structure_version();
    REQUIRE(g.match_index().entries.size() == 3);
    auto* b = new BNGcore::Node(BNGcore::BOND_NODE_TYPE, BNGcore::BOUND_STATE);
    g.add_node_bulk(b);
    g.add_edge_bulk(c, b);
    g.finish_bulk_build();
    REQUIRE(g.structure_version() != v0);
    REQUIRE(g.match_index().entries.size() == 4);
    REQUIRE(&b->get_state() == &BNGcore::BOUND_STATE);
}

TEST_CASE("Ullmann: count_matches, has_match, pointer-walk, bitset-RI, and >64 undo-trail parity",
          "[Ullmann][PatternMatching]") {
    // 1. Multi-word (>64) chain with >64-node sub-chain pattern exercises undo-trail fallback.
    std::string chain20;
    for (int i = 0; i < 20; ++i) {
        if (i > 0) chain20 += ".";
        chain20 += "A(l";
        if (i > 0) chain20 += "!" + std::to_string(i);
        chain20 += ",r";
        if (i + 1 < 20) chain20 += "!" + std::to_string(i + 1);
        chain20 += ",x~" + std::string((i % 3 == 0) ? "1" : "0") + ")";
    }
    std::string sub17;
    for (int i = 0; i < 17; ++i) {
        if (i > 0) sub17 += ".";
        sub17 += "A(";
        bool comma = false;
        if (i > 0) { sub17 += "l!" + std::to_string(i); comma = true; }
        if (i + 1 < 17) { if (comma) sub17 += ","; sub17 += "r!" + std::to_string(i + 1); comma = true; }
        if (comma) sub17 += ",";
        sub17 += "x~" + std::string((i % 3 == 0) ? "1" : "0") + ")";
    }
    auto model = parseModel(
        "begin parameters\n  k 1.0\nend parameters\n"
        "begin molecule types\n  A(l,r,x~0~1)\n  M(s,s,s,s,t~0~1)\nend molecule types\n"
        "begin seed species\n"
        "  " + chain20 + " 1\n"
        "  M(s!1,s!2,s,s,t~0).M(s!1,s!3,s,s,t~1).M(s!2,s!3,s,s,t~0) 1\n"
        "  A(l,r,x~0) 1\n"
        "end seed species\n"
        "begin reaction rules\n"
        "  " + sub17 + " -> 0 k\n"
        "  A(r!1,x~1).A(l!1,r!2,x~0).A(l!2,x~0) -> 0 k\n"
        "  M(s!1,s,s,t~0).M(s!1,s,t~1) -> 0 k\n"
        "  M(s!+,s!?,t~0) -> 0 k\n"
        "  A(x~1).A(x~0) -> 0 k\n"
        "end reaction rules\n");

    const auto& chainG = model->getSeedSpecies()[0].getGraph();
    const auto& triM = model->getSeedSpecies()[1].getGraph();
    const auto& monoA = model->getSeedSpecies()[2].getGraph();
    const auto& patSub17 = model->getReactionRules()[0].getReactantPatterns()[0].getGraph();
    const auto& patChain3 = model->getReactionRules()[1].getReactantPatterns()[0].getGraph();
    const auto& patDupM = model->getReactionRules()[2].getReactantPatterns()[0].getGraph();
    const auto& patWildM = model->getReactionRules()[3].getReactantPatterns()[0].getGraph();
    const auto& patDisc = model->getReactionRules()[4].getReactantPatterns()[0].getGraph();

    REQUIRE(patSub17.size() > 64);
    REQUIRE(chainG.size() > 64);

    // Check parity between count_matches, has_match, for_each_match, and set_max_maps across all paths.
    auto checkParity = [](const BNGcore::PatternGraph& pat, const BNGcore::PatternGraph& tgt, size_t expected) {
        BNGcore::UllmannSGIso u(pat, tgt);
        const size_t cnt = u.count_matches();
        const bool has = u.has_match();
        const size_t vis = u.for_each_match([](BNGcore::Node* const*, size_t) { return true; });
        REQUIRE(cnt == expected);
        REQUIRE(vis == expected);
        REQUIRE(has == (expected > 0));
        if (expected >= 2) {
            u.set_max_maps(2);
            REQUIRE(u.count_matches() == 2);
            REQUIRE(u.for_each_match([](BNGcore::Node* const*, size_t) { return true; }) == 2);
            u.set_max_maps(0);
        }
    };

    checkParity(patSub17, chainG, 2);
    checkParity(patChain3, chainG, 6);
    // 2 bonds (t~0 <-> t~1) * 2! ways for (s,s) on t~0 * 2 ways for (s) on t~1 = 8
    checkParity(patDupM, triM, 8);
    checkParity(patDisc, chainG, 7 * 13);
    checkParity(patChain3, monoA, 0);

    // Pinned node from a DIFFERENT graph must yield 0 matches (in-target check in pointer-walk).
    {
        BNGcore::UllmannSGIso u(patChain3, chainG);
        const BNGcore::Node* patMol = patChain3.node_vector()[0];
        const BNGcore::Node* foreignNode = monoA.node_vector()[0];
        u.constrain_node(patMol, foreignNode);
        REQUIRE(u.count_matches() == 0);
        REQUIRE_FALSE(u.has_match());
    }

    // Wildcard-bond flat dedup on duplicate-site complex: 2 M(t~0) molecules each with 2 bound + 2 free sites.
    // Distinct (M, s_bound, s_any, t~0) non-wildcard tuples per M(t~0): 2 * 3 = 6 -> 12 total across 2 M(t~0).
    REQUIRE(core::countPatternMatches(patWildM, triM) == 12);
}

TEST_CASE("PatternMatching: exact automorphism leaf-twig factoring and 1-WL core parity",
          "[Ullmann][PatternMatching]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    L(r,r,r)
    R(l,l)
    M(s,s,s,s)
    A(l,r,x~0~1)
end molecule types
begin seed species
end seed species
begin reaction rules
    L(r!1,r!2,r!3).R(l!1,l).R(l!2,l).R(l!3,l) -> 0 k
    M(s!1,s!2,s!3,s!4).M(s!1,s,s,s).M(s!2,s,s,s).M(s!3,s,s,s).M(s!4,s,s,s) -> 0 k
    A(l!4,r!1,x~0).A(l!1,r!2,x~0).A(l!2,r!3,x~0).A(l!3,r!4,x~0) -> 0 k
    A(l!6,r!1,x~0).A(l!1,r!2,x~1).A(l!2,r!3,x~0).A(l!3,r!4,x~1).A(l!4,r!5,x~0).A(l!5,r!6,x~1) -> 0 k
    A(l,r!1,x~0).A(l!1,r!2,x~0).A(l!2,r,x~1) -> 0 k
    L(r!+,r!+,r!?) -> 0 k
    A(x~0).A(x~0) -> 0 k
end reaction rules
)");
    const auto& rules = model->getReactionRules();
    // L(r!1,r!2,r!3).R(l!1,l).R(l!2,l).R(l!3,l): 3! = 6
    REQUIRE(core::countExactPatternAutomorphisms(rules[0].getReactantPatterns()[0].getGraph()) == 6);
    // Symmetric 4-arm star of M(s,s,s,s): 4! * (3!)^4 = 24 * 1296 = 31104
    REQUIRE(core::countExactPatternAutomorphisms(rules[1].getReactantPatterns()[0].getGraph()) == 31104);
    // Directed 4-ring of identical A(x~0): 4 cyclic rotations
    REQUIRE(core::countExactPatternAutomorphisms(rules[2].getReactantPatterns()[0].getGraph()) == 4);
    // Directed 6-ring with alternating x~0/x~1: 3 rotations
    REQUIRE(core::countExactPatternAutomorphisms(rules[3].getReactantPatterns()[0].getGraph()) == 3);
    // Asymmetric directed chain: 1
    REQUIRE(core::countExactPatternAutomorphisms(rules[4].getReactantPatterns()[0].getGraph()) == 1);
    // Wildcard bond pattern L(r!+,r!+,r!?): swapping the two identical !+ sites = 2
    REQUIRE(core::countExactPatternAutomorphisms(rules[5].getReactantPatterns()[0].getGraph()) == 2);
    // Disconnected identical monomers A(x~0).A(x~0): 2
    REQUIRE(core::countExactPatternAutomorphisms(rules[6].getReactantPatterns()[0].getGraph()) == 2);
}
