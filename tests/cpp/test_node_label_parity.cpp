#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <atomic>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "BNGcore.hpp"

using namespace BNGcore;

namespace {

// Reference implementations: the historical stream-based construction that
// the direct-return implementation replaced.  Each reference reproduces the
// original byte-for-byte semantics, so any divergence in the live code shows
// up as a test failure rather than as a silently different species string.
std::string ref_NodeType_get_label(const std::string& type_name) {
    std::stringstream s;
    s << type_name;
    return s.str();
}

std::string ref_NodeType_get_BNG2_string(const std::string& type_name) {
    std::stringstream s;
    s << ref_NodeType_get_label(type_name);
    return s.str();
}

std::string ref_EntityType_get_BNG2_string(const std::string& type_name) {
    std::stringstream s;
    s << ref_NodeType_get_label(type_name);
    return s.str();
}

// Names that exercise the edges of the construction: empty, single character,
// multi-character, names that look like BNG2 syntax, names long enough to
// defeat small-string optimisation, and names with an embedded NUL (which a
// length-aware insert preserves and a C-string insert would truncate).
const std::vector<std::string> kTypeNames = {
    "",
    "A",
    "egfr",
    "Shc",
    "Sos",
    "Grb2_Sos",
    "Y1068",
    "pY",
    "X",
    "0123456789",
    "veryLongMoleculeTypeNameThatExceedsSmallStringCapacity0123456789",
    "with space",
    "with(paren)",
    "with,comma",
    "with!bang",
    "with~tilde",
    "with\\backslash",
    std::string("with\0nul", 8),
    std::string("trailing\0", 9),
};

}  // namespace

TEST_CASE("NodeType::get_label matches the stream-built reference", "[BNGcore][Node]") {
    for (const auto& name : kTypeNames) {
        CAPTURE(name.size(), name);
        NodeType type(name, NULL_STATE_TYPE);
        CHECK(type.get_label() == ref_NodeType_get_label(name));
        CHECK(type.get_label() == name);
    }
}

TEST_CASE("NodeType::get_BNG2_string matches the stream-built reference", "[BNGcore][Node]") {
    for (const auto& name : kTypeNames) {
        CAPTURE(name.size(), name);
        NodeType type(name, NULL_STATE_TYPE);
        // both modes took the same code path in the original
        CHECK(type.get_BNG2_string(true) == ref_NodeType_get_BNG2_string(name));
        CHECK(type.get_BNG2_string(false) == ref_NodeType_get_BNG2_string(name));
    }
}

TEST_CASE("EntityType::get_BNG2_string matches the stream-built reference",
          "[BNGcore][Node]") {
    for (const auto& name : kTypeNames) {
        CAPTURE(name.size(), name);
        EntityType type(name, ENTITY_NODE_TYPE, NULL_STATE_TYPE);
        CHECK(type.get_BNG2_string(true) == ref_EntityType_get_BNG2_string(name));
        CHECK(type.get_BNG2_string(false) == ref_EntityType_get_BNG2_string(name));
    }
}

TEST_CASE("BondType::get_BNG2_string is empty in both modes", "[BNGcore][Node]") {
    BondType type(BOND_TYPING_FCN);
    CHECK(type.get_BNG2_string(true).empty());
    CHECK(type.get_BNG2_string(false).empty());
}

TEST_CASE("Node::get_label keeps index, type and state segments", "[BNGcore][Node]") {
    LabelStateType l_state_type("l_state", "state1");
    l_state_type.add_state("state2");
    NodeType type("A", ENTITY_NODE_TYPE, l_state_type);

    // multi-character and negative-free indices must render exactly as
    // std::to_string would
    for (int index : {0, 1, 9, 10, 99, 100, 12345}) {
        Node node(type);
        node.set_index(index);
        CHECK(node.get_label() == std::to_string(index) + ":" + "A" + "~<l_state>state1");
    }
}

namespace {

PatternGraph permutePatternGraph(const PatternGraph& src, std::mt19937_64& rng, bool keep_idx = false) {
    std::vector<Node*> orig;
    orig.reserve(src.size());
    for (auto it = src.begin(); it != src.end(); ++it) orig.push_back(*it);
    std::vector<size_t> order(orig.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    PatternGraph dst;
    dst.reserve_nodes(orig.size());
    std::unordered_map<Node*, Node*> nmap;
    for (size_t idx : order) {
        Node* c = orig[idx]->clone();
        if (!keep_idx) c->set_index(-1);
        dst.add_node_bulk(c);
        nmap[orig[idx]] = c;
    }
    std::vector<std::pair<Node*, Node*>> edges;
    for (Node* u : orig) {
        for (auto it = u->edges_out_begin(); it != u->edges_out_end(); ++it)
            edges.emplace_back(u, *it);
    }
    std::shuffle(edges.begin(), edges.end(), rng);
    for (const auto& [u, v] : edges) dst.add_edge_bulk(nmap[u], nmap[v]);
    dst.finish_bulk_build();
    return dst;
}

}  // namespace

TEST_CASE("PatternGraph canonical labeling is isomorphism-complete, permutation-invariant, and thread-safe",
          "[BNGcore][PatternGraph]") {
    LabelStateType st_phos("phos", "0");
    st_phos.add_state("0");
    st_phos.add_state("1");
    EntityType mol_A("A", ENTITY_NODE_TYPE, NULL_STATE_TYPE);
    EntityType mol_S("S", ENTITY_NODE_TYPE, NULL_STATE_TYPE);
    EntityType comp_a("a", COMPONENT_NODE_TYPE, NULL_STATE_TYPE);
    EntityType comp_s("s", COMPONENT_NODE_TYPE, st_phos);
    EntityType comp_u("u", COMPONENT_NODE_TYPE, NULL_STATE_TYPE);
    EntityType comp_d("d", COMPONENT_NODE_TYPE, NULL_STATE_TYPE);
    EntityType comp_l("l", COMPONENT_NODE_TYPE, NULL_STATE_TYPE);
    EntityType comp_r("r", COMPONENT_NODE_TYPE, NULL_STATE_TYPE);
    LabelState ls0(st_phos, "0");
    LabelState ls1(st_phos, "1");

    auto addBond = [](PatternGraph& g, Node* c1, Node* c2) {
        auto* b = new Node(BOND_NODE_TYPE);
        b->set_state(BOUND_STATE);
        g.add_node_bulk(b);
        g.add_edge_bulk(c1, b);
        g.add_edge_bulk(c2, b);
    };

    auto makeRing = [&](int k, uint64_t mask) {
        PatternGraph g;
        std::vector<Node*> s1(k), s2(k);
        for (int i = 0; i < k; ++i) {
            auto* m = new Node(mol_A);
            auto* c1 = new Node(comp_a);
            auto* c2 = new Node(comp_a);
            auto* cs = new Node(comp_s);
            cs->set_state(((mask >> i) & 1ULL) ? ls1 : ls0);
            g.add_node_bulk(m); g.add_node_bulk(c1); g.add_node_bulk(c2); g.add_node_bulk(cs);
            g.add_edge_bulk(m, c1); g.add_edge_bulk(m, c2); g.add_edge_bulk(m, cs);
            s1[i] = c1; s2[i] = c2;
        }
        for (int i = 0; i < k; ++i) addBond(g, s2[i], s1[(i + 1) % k]);
        g.finish_bulk_build();
        return g;
    };

    auto makeTorus = [&](int W, int H, uint64_t mask) {
        PatternGraph g;
        const int N = W * H;
        std::vector<Node*> U(N), D(N), L(N), R(N);
        for (int i = 0; i < N; ++i) {
            auto* m = new Node(mol_S);
            U[i] = new Node(comp_u); D[i] = new Node(comp_d);
            L[i] = new Node(comp_l); R[i] = new Node(comp_r);
            auto* cs = new Node(comp_s);
            cs->set_state(((mask >> i) & 1ULL) ? ls1 : ls0);
            g.add_node_bulk(m); g.add_node_bulk(U[i]); g.add_node_bulk(D[i]);
            g.add_node_bulk(L[i]); g.add_node_bulk(R[i]); g.add_node_bulk(cs);
            g.add_edge_bulk(m, U[i]); g.add_edge_bulk(m, D[i]);
            g.add_edge_bulk(m, L[i]); g.add_edge_bulk(m, R[i]); g.add_edge_bulk(m, cs);
        }
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int i = y * W + x;
                addBond(g, R[i], L[y * W + ((x + 1) % W)]);
                addBond(g, D[i], U[((y + 1) % H) * W + x]);
            }
        }
        g.finish_bulk_build();
        return g;
    };

    // 1. 1-WL-indistinguishable cospectral non-isomorphic pair: C_6 vs 2 * C_3
    PatternGraph c6 = makeRing(6, 0ULL);
    PatternGraph c3a = makeRing(3, 0ULL);
    PatternGraph c3b = makeRing(3, 0ULL);
    patterngraph_container_t merged;
    merged.push_back(c3a);
    merged.push_back(c3b);
    PatternGraph two_c3;
    two_c3.quick_merge(merged);
    CHECK(c6.get_label() != two_c3.get_label());
    // Verify canonical label uses exact Node::append_label formatting for bond nodes (:!~<!>+)
    CHECK(c6.get_label().find(":!~<!>+") != std::string::npos);

    // 2. State-distance isomers on C_6 + rotated copy invariance
    PatternGraph r6_d1 = makeRing(6, (1ULL << 0) | (1ULL << 1));
    PatternGraph r6_d2 = makeRing(6, (1ULL << 0) | (1ULL << 2));
    PatternGraph r6_d3 = makeRing(6, (1ULL << 0) | (1ULL << 3));
    PatternGraph r6_d2_rot = makeRing(6, (1ULL << 2) | (1ULL << 4));
    CHECK(r6_d1.get_label() != r6_d2.get_label());
    CHECK(r6_d1.get_label() != r6_d3.get_label());
    CHECK(r6_d2.get_label() != r6_d3.get_label());
    CHECK(r6_d2.get_label() == r6_d2_rot.get_label());

    // 3. 3x3 torus isomers + permutation invariance across 5 shuffles
    PatternGraph t3_0 = makeTorus(3, 3, 0ULL);
    PatternGraph t3_adj = makeTorus(3, 3, (1ULL << 0) | (1ULL << 1));
    PatternGraph t3_adj_tr = makeTorus(3, 3, (1ULL << 4) | (1ULL << 5));
    PatternGraph t3_diag = makeTorus(3, 3, (1ULL << 0) | (1ULL << 4));
    CHECK(t3_adj.get_label() == t3_adj_tr.get_label());
    CHECK(t3_adj.get_label() != t3_diag.get_label());

    std::mt19937_64 rng(123456ULL);
    const std::string t3_lbl = t3_0.get_label();
    const std::string t3_fp = t3_0.computeFingerprint();
    const std::string t3_bng = t3_0.get_BNG2_string();
    for (int p = 0; p < 5; ++p) {
        PatternGraph perm = permutePatternGraph(t3_0, rng, false);
        CHECK(perm.get_label() == t3_lbl);
        CHECK(perm.computeFingerprint() == t3_fp);
        CHECK(perm.get_BNG2_string() == t3_bng);
    }

    // 4. preserve_prior_order=true invariance under index-preserving permutation
    PatternGraph prior_g(r6_d2);
    prior_g.reset_index();
    int k = 0;
    for (auto it = prior_g.begin(); it != prior_g.end(); ++it) (*it)->set_index((k++) % 3);
    PatternGraph prior_perm = permutePatternGraph(prior_g, rng, true);
    CHECK(prior_g.get_label(true) == prior_perm.get_label(true));

    // 5. Concurrent 4-thread canonicalization determinism
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&]() {
            for (int r = 0; r < 10; ++r) {
                PatternGraph c(t3_adj);
                c.reset_index();
                if (c.get_label() != t3_adj.get_label()) ok.store(false);
            }
        });
    }
    for (auto& th : ths) th.join();
    CHECK(ok.load());

    // 6. Zero-Map copy, gather_connected, gather_subtree, and O(N+E) split_connected
    PatternGraph copy_two(two_c3);
    CHECK(copy_two.size() == two_c3.size());
    CHECK(copy_two.computeFingerprint() == two_c3.computeFingerprint());
    node_container_t vis, sub, bnds;
    copy_two.gather_connected(*copy_two.begin(), vis);
    copy_two.gather_subtree(*copy_two.begin(), sub, bnds);
    CHECK(vis.size() == c3a.size());
    CHECK(!sub.empty());
    patterngraph_container_t parts;
    copy_two.split_connected(parts);
    CHECK(parts.size() == 2);
    CHECK(copy_two.empty());
    size_t total = 0;
    for (auto it = parts.begin(); it != parts.end(); ++it) total += (*it).size();
    CHECK(total == two_c3.size());
}
