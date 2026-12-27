#include "core/PatternMatching.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ast/SpeciesGraph.hpp"
#include "core/BNGcore.hpp"
#include "core/Ullmann.hpp"

namespace bng::core {
namespace {

inline bool isBondNode(const BNGcore::Node& node) {
    return node.get_type().is_bond_type();
}

inline bool isWildcardBondNode(const BNGcore::Node& node) {
    if (!isBondNode(node) || node.in_degree() != 1) return false;
    const auto& st = node.get_state();
    return st.is_wildcard() || st == BNGcore::BOUND_STATE;
}

inline bool isComponentNode(const BNGcore::Node& node) {
    if (isBondNode(node)) return false;
    for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
        if (!isBondNode(**edge)) return true;
    }
    return false;
}

inline bool isMoleculeNode(const BNGcore::Node& node) {
    return !isBondNode(node) && !isComponentNode(node);
}

// Precomputed per-pattern-node semantic checks so every Ullmann candidate is
// validated directly on `Node* const* cur_map` with zero heap allocations,
// zero std::map lookups, and zero get_BNG2_string() calls.
struct PatternNodeCheck {
    bool isMol = false;
    bool isComp = false;
    // 0 = exact bond count, 1 = at least (!+), 2 = any (!?)
    uint8_t bondMode = 0;
    std::size_t patternBondCount = 0;
    const std::string* requiredComp = nullptr;
};

struct CompiledPatternSpec {
    std::vector<PatternNodeCheck> checks;
    std::vector<std::size_t> keyNodeRows;
    std::vector<std::size_t> compBondCheckRows;
    std::vector<std::size_t> molCheckRows;
    bool hasWildcardBond = false;
    bool hasAnyCompCheck = false;
    std::size_t firstMolRow = static_cast<std::size_t>(-1);
    const BNGcore::Node* firstMolNode = nullptr;
};

CompiledPatternSpec compilePatternSpec(const BNGcore::PatternGraph& pattern) {
    CompiledPatternSpec spec;
    const auto& pNodes = pattern.node_vector();
    const std::size_t pa = pNodes.size();
    spec.checks.resize(pa);
    spec.keyNodeRows.reserve(pa);

    for (std::size_t i = 0; i < pa; ++i) {
        const BNGcore::Node* pn = pNodes[i];
        auto& chk = spec.checks[i];
        if (isWildcardBondNode(*pn)) {
            spec.hasWildcardBond = true;
        } else {
            spec.keyNodeRows.push_back(i);
        }

        if (isMoleculeNode(*pn)) {
            chk.isMol = true;
            spec.molCheckRows.push_back(i);
            if (spec.firstMolNode == nullptr) {
                spec.firstMolNode = pn;
                spec.firstMolRow = i;
            }
            if (!pn->get_compartment().empty()) {
                chk.requiredComp = &pn->get_compartment();
            }
        } else if (isComponentNode(*pn)) {
            chk.isComp = true;
            spec.hasAnyCompCheck = true;
            bool hasAnyWild = false;
            bool hasBoundWild = false;
            std::size_t bondCount = 0;
            for (auto edge = pn->edges_out_begin(); edge != pn->edges_out_end(); ++edge) {
                const BNGcore::Node* b = *edge;
                if (!isBondNode(*b)) continue;
                ++bondCount;
                const auto& st = b->get_state();
                if (st.is_wildcard()) {
                    hasAnyWild = true;
                } else if (b->in_degree() == 1 && st == BNGcore::BOUND_STATE) {
                    hasBoundWild = true;
                }
            }
            chk.patternBondCount = bondCount;
            chk.bondMode = hasAnyWild ? 2 : (hasBoundWild ? 1 : 0);
            if (chk.bondMode != 2) {
                spec.compBondCheckRows.push_back(i);
            }
        }
    }
    return spec;
}

// Flat open-addressed deduplicator for wildcard-bond embeddings (zero per-key heap allocations).
struct FlatEmbeddingSet {
    std::vector<const BNGcore::Node*> keys; // packed keys: stride = keyLen
    std::vector<uint32_t> table;            // 1-based entry indices (0 = empty)
    std::vector<uint64_t> hashes;
    std::size_t keyLen = 0;
    std::size_t count = 0;

    void reset(std::size_t kLen) {
        keyLen = kLen;
        count = 0;
        keys.clear();
        hashes.clear();
        table.assign(32, 0u);
    }

    void grow() {
        const std::size_t newCap = table.size() * 2;
        const std::size_t mask = newCap - 1;
        table.assign(newCap, 0u);
        for (std::size_t idx = 0; idx < count; ++idx) {
            std::size_t slot = static_cast<std::size_t>(hashes[idx]) & mask;
            while (table[slot] != 0u) slot = (slot + 1) & mask;
            table[slot] = static_cast<uint32_t>(idx + 1);
        }
    }

    void insert(BNGcore::Node* const* cur, const std::vector<std::size_t>& keyRows) {
        if ((count + 1) * 2 >= table.size()) grow();
        uint64_t h = 14695981039346656037ULL;
        for (std::size_t row : keyRows) {
            uint64_t p = reinterpret_cast<uintptr_t>(cur[row]);
            h ^= (p >> 4) * 11400714819323198485ULL;
            h *= 1099511628211ULL;
        }
        const std::size_t mask = table.size() - 1;
        std::size_t slot = static_cast<std::size_t>(h) & mask;
        while (uint32_t ent = table[slot]) {
            const std::size_t idx = ent - 1;
            if (hashes[idx] == h) {
                const BNGcore::Node* const* stored = keys.data() + idx * keyLen;
                bool eq = true;
                for (std::size_t k = 0; k < keyLen; ++k) {
                    if (stored[k] != cur[keyRows[k]]) { eq = false; break; }
                }
                if (eq) return;
            }
            slot = (slot + 1) & mask;
        }
        table[slot] = static_cast<uint32_t>(count + 1);
        hashes.push_back(h);
        for (std::size_t row : keyRows) keys.push_back(cur[row]);
        ++count;
    }
};

struct CachedPatternEntry {
    const BNGcore::PatternGraph* pattern = nullptr;
    uint64_t version = 0;
    uint8_t lru = 0;
    CompiledPatternSpec spec;
    std::unique_ptr<BNGcore::UllmannSGIso> matcher;
};

CachedPatternEntry& acquireCachedMatcher(
    const BNGcore::PatternGraph& pattern,
    const BNGcore::PatternGraph& target) {
    // 128-set x 2-way set-associative thread-local cache (256 slots, O(1) lookup).
    constexpr std::size_t kNumSets = 128;
    thread_local std::array<std::array<CachedPatternEntry, 2>, kNumSets> cache{};

    const uintptr_t addr = reinterpret_cast<uintptr_t>(&pattern);
    const std::size_t setIdx =
        static_cast<std::size_t>(((addr >> 4) * 11400714819323198485ULL) >> 57) & (kNumSets - 1);
    auto& set = cache[setIdx];
    const uint64_t ver = pattern.structure_version();

    for (std::size_t w = 0; w < 2; ++w) {
        if (set[w].pattern == &pattern && set[w].version == ver && set[w].matcher) {
            set[w].lru = 1;
            set[w ^ 1].lru = 0;
            set[w].matcher->reset_target(target);
            return set[w];
        }
    }

    const std::size_t victim = (set[0].pattern == nullptr || set[0].lru == 0) ? 0 : 1;
    auto& slot = set[victim];
    slot.pattern = &pattern;
    slot.version = ver;
    slot.lru = 1;
    set[victim ^ 1].lru = 0;
    slot.spec = compilePatternSpec(pattern);
    slot.matcher = std::make_unique<BNGcore::UllmannSGIso>(pattern, target);
    // Push exact component bond-count caps & molecule/non-molecule role into build_M0()
    // while keeping the full uniform_same_type fast path intact!
    const std::size_t pa = slot.spec.checks.size();
    std::vector<uint16_t> maxBondOut(pa, uint16_t(0xFFFFu));
    std::vector<uint8_t> roleReq(pa, uint8_t(0));
    for (std::size_t i = 0; i < pa; ++i) {
        const auto& chk = slot.spec.checks[i];
        roleReq[i] = chk.isMol ? uint8_t(1) : uint8_t(2);
        if (chk.isComp && chk.bondMode == 0) {
            maxBondOut[i] = static_cast<uint16_t>(chk.patternBondCount);
        }
    }
    slot.matcher->set_bng_exact_filters(std::move(maxBondOut), std::move(roleReq));
    return slot;
}

} // namespace

bool patternMatchesSpecies(const BNGcore::PatternGraph& pattern,
                           const BNGcore::PatternGraph& target) {
    if (pattern.empty()) return true;
    if (target.empty()) return false;
    auto& entry = acquireCachedMatcher(pattern, target);
    return entry.matcher->has_match();
}

bool patternMatchesSpecies(const ast::SpeciesGraph& patternSpecies,
                           const ast::SpeciesGraph& species) {
    if (patternSpecies.isCompartmentPrefix() &&
        !patternSpecies.getCompartment().empty() &&
        species.getCompartment() != patternSpecies.getCompartment()) {
        return false;
    }
    return patternMatchesSpecies(patternSpecies.getGraph(), species.getGraph());
}

std::size_t countPatternMatches(const BNGcore::PatternGraph& pattern,
                                const BNGcore::PatternGraph& target) {
    if (pattern.empty() || target.empty()) return 0;
    auto& entry = acquireCachedMatcher(pattern, target);
    const auto& spec = entry.spec;
    auto& matcher = *entry.matcher;
    if (!spec.hasWildcardBond) {
        return matcher.count_matches();
    }
    thread_local FlatEmbeddingSet dedup;
    dedup.reset(spec.keyNodeRows.size());
    matcher.for_each_match([&](BNGcore::Node* const* cur, std::size_t) -> bool {
        dedup.insert(cur, spec.keyNodeRows);
        return true;
    });
    return dedup.count;
}

std::size_t countPatternMatches(const ast::SpeciesGraph& patternSpecies,
                                const ast::SpeciesGraph& targetSpecies) {
    if (patternSpecies.isCompartmentPrefix() &&
        !patternSpecies.getCompartment().empty() &&
        targetSpecies.getCompartment() != patternSpecies.getCompartment()) {
        return 0;
    }
    return countPatternMatches(patternSpecies.getGraph(), targetSpecies.getGraph());
}

std::size_t countPatternMatches(const ast::SpeciesGraph& patternSpecies,
                                const BNGcore::PatternGraph& target) {
    if (patternSpecies.isCompartmentPrefix() &&
        !patternSpecies.getCompartment().empty()) {
        const auto& requiredComp = patternSpecies.getCompartment();
        bool anyTargetMatchesComp = false;
        for (auto it = target.begin(); it != target.end(); ++it) {
            if (isMoleculeNode(**it) && (*it)->get_compartment() == requiredComp) {
                anyTargetMatchesComp = true;
                break;
            }
        }
        if (!anyTargetMatchesComp) {
            return 0;
        }
    }
    return countPatternMatches(patternSpecies.getGraph(), target);
}

namespace {

std::size_t countPatternMatchesForScopedMoleculeImpl(
    const BNGcore::PatternGraph& pattern,
    const BNGcore::PatternGraph& target,
    const BNGcore::Node* scopedMolecule) {
    if (scopedMolecule == nullptr) return 0;
    if (pattern.empty() || target.empty()) return 0;

    auto& entry = acquireCachedMatcher(pattern, target);
    const auto& spec = entry.spec;
    if (spec.firstMolNode == nullptr) return 0;

    auto& matcher = *entry.matcher;
    matcher.constrain_node(spec.firstMolNode, scopedMolecule);
    if (!spec.hasWildcardBond) {
        return matcher.count_matches();
    }
    thread_local FlatEmbeddingSet dedup;
    dedup.reset(spec.keyNodeRows.size());
    matcher.for_each_match([&](BNGcore::Node* const* cur, std::size_t) -> bool {
        dedup.insert(cur, spec.keyNodeRows);
        return true;
    });
    return dedup.count;
}

} // namespace

std::size_t countPatternMatchesForScopedMolecule(
    const ast::SpeciesGraph& patternSpecies,
    const ast::SpeciesGraph& species,
    const BNGcore::Node* scopedMolecule) {
    if (patternSpecies.isCompartmentPrefix() &&
        !patternSpecies.getCompartment().empty() &&
        species.getCompartment() != patternSpecies.getCompartment()) {
        return 0;
    }
    return countPatternMatchesForScopedMoleculeImpl(
        patternSpecies.getGraph(), species.getGraph(), scopedMolecule);
}

std::size_t countPatternMatchesForScopedMolecule(
    const ast::SpeciesGraph& patternSpecies,
    const BNGcore::PatternGraph& target,
    const BNGcore::Node* scopedMolecule) {
    if (patternSpecies.isCompartmentPrefix() &&
        !patternSpecies.getCompartment().empty()) {
        const auto& requiredComp = patternSpecies.getCompartment();
        bool anyTargetMatchesComp = false;
        for (auto it = target.begin(); it != target.end(); ++it) {
            if (isMoleculeNode(**it) && (*it)->get_compartment() == requiredComp) {
                anyTargetMatchesComp = true;
                break;
            }
        }
        if (!anyTargetMatchesComp) {
            return 0;
        }
    }
    return countPatternMatchesForScopedMoleculeImpl(
        patternSpecies.getGraph(), target, scopedMolecule);
}

namespace {

inline std::size_t exactFactorial(std::size_t k) {
    std::size_t f = 1;
    for (std::size_t i = 2; i <= k; ++i) f *= i;
    return f;
}

// Exact directed-graph automorphism counter using:
// 1. Exact vertex-invariant coloring (NodeType, exact State string, compartment, in/out deg).
// 2. Iterative exact leaf-twig stabilizer factoring: vertices with (in_deg == 1, out_deg == 0,
//    edge_mult == 1) are automorphism-invariantly absorbed into their unique parent's color,
//    multiplying by k! for each group of k identical absorbed leaves on a parent.
// 3. Iterative 1-WL color refinement on the surviving core (immediate exit if discrete!).
// 4. Connected-MRV backtracking on the compact colored core.
std::size_t countExactAutomorphismsFast(const BNGcore::PatternGraph& pattern) {
    const auto& nodes = pattern.node_vector();
    const std::size_t n = nodes.size();
    if (n == 0) return 0;
    if (n == 1) return 1;

    // Map Node* -> dense index [0..n-1] without mutating Node::index.
    std::vector<std::pair<const BNGcore::Node*, uint32_t>> ptrIdx;
    ptrIdx.reserve(n);
    for (uint32_t i = 0; i < n; ++i) ptrIdx.emplace_back(nodes[i], i);
    std::sort(ptrIdx.begin(), ptrIdx.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    auto findIdx = [&](const BNGcore::Node* p) -> int {
        auto it = std::lower_bound(
            ptrIdx.begin(), ptrIdx.end(), p,
            [](const auto& e, const BNGcore::Node* key) { return e.first < key; });
        return (it != ptrIdx.end() && it->first == p) ? static_cast<int>(it->second) : -1;
    };

    // Build exact directed multigraph adjacency (sorted by neighbor index with multiplicity).
    struct Edge { uint32_t to; uint32_t mult; };
    std::vector<std::vector<Edge>> outAdj(n), inAdj(n);
    std::vector<uint32_t> totalOutDeg(n, 0), totalInDeg(n, 0);
    for (uint32_t u = 0; u < n; ++u) {
        std::vector<uint32_t> outs;
        for (auto e = nodes[u]->edges_out_begin(); e != nodes[u]->edges_out_end(); ++e) {
            int v = findIdx(*e);
            if (v >= 0) outs.push_back(static_cast<uint32_t>(v));
        }
        std::sort(outs.begin(), outs.end());
        for (std::size_t i = 0; i < outs.size(); ) {
            std::size_t j = i + 1;
            while (j < outs.size() && outs[j] == outs[i]) ++j;
            const uint32_t v = outs[i];
            const uint32_t m = static_cast<uint32_t>(j - i);
            outAdj[u].push_back({v, m});
            inAdj[v].push_back({u, m});
            totalOutDeg[u] += m;
            totalInDeg[v] += m;
            i = j;
        }
    }

    // Step 1: Exact initial color classes matching original exact-automorphism predicates.
    std::vector<std::string> stateStr(n);
    std::vector<uint32_t> color(n, 0);
    std::vector<uint32_t> repNodes;
    repNodes.reserve(n);
    for (uint32_t u = 0; u < n; ++u) {
        stateStr[u] = nodes[u]->get_state().get_BNG2_string();
        uint32_t found = static_cast<uint32_t>(repNodes.size());
        for (uint32_t c = 0; c < repNodes.size(); ++c) {
            const uint32_t r = repNodes[c];
            if (nodes[u]->in_degree() == nodes[r]->in_degree() &&
                nodes[u]->out_degree() == nodes[r]->out_degree() &&
                totalInDeg[u] == totalInDeg[r] &&
                totalOutDeg[u] == totalOutDeg[r] &&
                nodes[u]->get_type().type_hash() == nodes[r]->get_type().type_hash() &&
                stateStr[u] == stateStr[r] &&
                nodes[u]->get_compartment() == nodes[r]->get_compartment() &&
                nodes[u]->get_type() == nodes[r]->get_type()) {
                found = c;
                break;
            }
        }
        if (found == repNodes.size()) repNodes.push_back(u);
        color[u] = found;
    }

    // Step 2: Iterative exact leaf-twig absorption (active_in_deg == 1, active_out_deg == 0, mult == 1).
    std::vector<uint8_t> active(n, 1);
    std::size_t activeCount = n;
    std::size_t factor = 1;

    while (activeCount > 1) {
        std::vector<uint32_t> leaves;
        for (uint32_t u = 0; u < n; ++u) {
            if (!active[u]) continue;
            if (outAdj[u].empty() && inAdj[u].size() == 1 &&
                inAdj[u][0].mult == 1 && inAdj[u][0].to != u) {
                leaves.push_back(u);
            }
        }
        if (leaves.empty()) break;

        // Collect absorbed leaf colors per surviving parent.
        std::vector<std::vector<uint32_t>> absorbed(n);
        for (uint32_t u : leaves) {
            const uint32_t p = inAdj[u][0].to;
            absorbed[p].push_back(color[u]);
            active[u] = 0;
            --activeCount;
            // Remove u from p's outAdj
            auto& po = outAdj[p];
            po.erase(std::remove_if(po.begin(), po.end(),
                                    [u](const Edge& e) { return e.to == u; }),
                     po.end());
            inAdj[u].clear();
        }

        // Compute stabilizer factor k! per parent and re-color surviving vertices by (color, sorted absorbed).
        struct ParentSig {
            uint32_t origColor;
            std::vector<uint32_t> leafColors;
            bool operator<(const ParentSig& o) const {
                if (origColor != o.origColor) return origColor < o.origColor;
                return leafColors < o.leafColors;
            }
            bool operator==(const ParentSig& o) const {
                return origColor == o.origColor && leafColors == o.leafColors;
            }
        };
        std::vector<std::pair<ParentSig, uint32_t>> sigs;
        sigs.reserve(activeCount);
        for (uint32_t u = 0; u < n; ++u) {
            if (!active[u]) continue;
            auto& lc = absorbed[u];
            if (!lc.empty()) {
                std::sort(lc.begin(), lc.end());
                for (std::size_t i = 0; i < lc.size(); ) {
                    std::size_t j = i + 1;
                    while (j < lc.size() && lc[j] == lc[i]) ++j;
                    if (j - i > 1) factor *= exactFactorial(j - i);
                    i = j;
                }
            }
            sigs.push_back({ParentSig{color[u], std::move(lc)}, u});
        }
        std::sort(sigs.begin(), sigs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        uint32_t nextColor = 0;
        for (std::size_t i = 0; i < sigs.size(); ++i) {
            if (i > 0 && !(sigs[i].first == sigs[i - 1].first)) ++nextColor;
            color[sigs[i].second] = nextColor;
        }
    }

    if (activeCount <= 1) return factor;

    // Compact the surviving core graph to [0..m-1].
    const std::size_t m = activeCount;
    std::vector<uint32_t> origToCore(n, UINT32_MAX);
    std::vector<uint32_t> coreColor(m);
    uint32_t cid = 0;
    for (uint32_t u = 0; u < n; ++u) {
        if (active[u]) {
            origToCore[u] = cid;
            coreColor[cid] = color[u];
            ++cid;
        }
    }
    std::vector<std::vector<Edge>> cOut(m), cIn(m);
    for (uint32_t u = 0; u < n; ++u) {
        if (!active[u]) continue;
        const uint32_t cu = origToCore[u];
        for (const auto& e : outAdj[u]) {
            if (active[e.to]) cOut[cu].push_back({origToCore[e.to], e.mult});
        }
        for (const auto& e : inAdj[u]) {
            if (active[e.to]) cIn[cu].push_back({origToCore[e.to], e.mult});
        }
        std::sort(cOut[cu].begin(), cOut[cu].end(),
                  [](const Edge& a, const Edge& b) { return a.to < b.to; });
        std::sort(cIn[cu].begin(), cIn[cu].end(),
                  [](const Edge& a, const Edge& b) { return a.to < b.to; });
    }

    // Step 3: Iterative 1-WL color refinement until stable (100% automorphism-invariant).
    uint32_t numColors = 0;
    for (uint32_t c : coreColor) numColors = std::max(numColors, c + 1);
    for (std::size_t iter = 0; iter < m && numColors < m; ++iter) {
        struct WlSig {
            uint32_t c;
            std::vector<uint64_t> outSig;
            std::vector<uint64_t> inSig;
            bool operator<(const WlSig& o) const {
                if (c != o.c) return c < o.c;
                if (outSig != o.outSig) return outSig < o.outSig;
                return inSig < o.inSig;
            }
            bool operator==(const WlSig& o) const {
                return c == o.c && outSig == o.outSig && inSig == o.inSig;
            }
        };
        std::vector<std::pair<WlSig, uint32_t>> sigs(m);
        for (uint32_t u = 0; u < m; ++u) {
            WlSig s;
            s.c = coreColor[u];
            s.outSig.reserve(cOut[u].size());
            for (const auto& e : cOut[u]) s.outSig.push_back((uint64_t(coreColor[e.to]) << 32) | e.mult);
            std::sort(s.outSig.begin(), s.outSig.end());
            s.inSig.reserve(cIn[u].size());
            for (const auto& e : cIn[u]) s.inSig.push_back((uint64_t(coreColor[e.to]) << 32) | e.mult);
            std::sort(s.inSig.begin(), s.inSig.end());
            sigs[u] = {std::move(s), u};
        }
        std::sort(sigs.begin(), sigs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        uint32_t nc = 0;
        for (std::size_t i = 0; i < m; ++i) {
            if (i > 0 && !(sigs[i].first == sigs[i - 1].first)) ++nc;
            coreColor[sigs[i].second] = nc;
        }
        const uint32_t newNumColors = nc + 1;
        if (newNumColors == numColors) break;
        numColors = newNumColors;
    }

    // Discrete coloring => unique trivial automorphism on the core!
    if (numColors == m) return factor;

    // Step 4: Exact zero-allocation MRV connected backtracking on the m-vertex core.
    std::vector<std::vector<uint32_t>> colorClass(numColors);
    for (uint32_t u = 0; u < m; ++u) colorClass[coreColor[u]].push_back(u);

    // Build connected RI order prioritizing smallest color classes and highest back-degree.
    std::vector<uint32_t> ord;
    ord.reserve(m);
    std::vector<uint32_t> pos(m, UINT32_MAX);
    std::vector<uint8_t> placed(m, 0);
    std::vector<uint32_t> backDeg(m, 0);
    for (std::size_t step = 0; step < m; ++step) {
        uint32_t best = 0;
        int64_t bestSc = -1;
        for (uint32_t u = 0; u < m; ++u) {
            if (placed[u]) continue;
            const uint32_t cs = static_cast<uint32_t>(colorClass[coreColor[u]].size());
            const uint32_t bd = backDeg[u];
            const uint32_t deg = static_cast<uint32_t>(cOut[u].size() + cIn[u].size());
            int64_t sc = 0;
            if (cs == 1) sc += (1LL << 48);
            if (bd > 0) sc += (1LL << 40);
            sc += (static_cast<int64_t>(bd) << 30);
            sc += (static_cast<int64_t>(cs < 4096 ? (4096 - cs) : 0) << 16);
            sc += static_cast<int64_t>(deg);
            if (sc > bestSc) { bestSc = sc; best = u; }
        }
        placed[best] = 1;
        pos[best] = static_cast<uint32_t>(step);
        ord.push_back(best);
        for (const auto& e : cOut[best]) ++backDeg[e.to];
        for (const auto& e : cIn[best]) ++backDeg[e.to];
    }

    // Precompute backward edges for each depth d.
    std::vector<std::vector<Edge>> bkOut(m), bkIn(m);
    std::vector<uint32_t> selfLoopMult(m, 0);
    for (std::size_t d = 0; d < m; ++d) {
        const uint32_t u = ord[d];
        for (const auto& e : cOut[u]) {
            if (e.to == u) selfLoopMult[d] = e.mult;
            else if (pos[e.to] < d) bkOut[d].push_back(e);
        }
        for (const auto& e : cIn[u]) {
            if (e.to != u && pos[e.to] < d) bkIn[d].push_back(e);
        }
    }

    auto hasExactEdge = [&](uint32_t a, uint32_t b, uint32_t mult) -> bool {
        const auto& adj = cOut[a];
        for (const auto& e : adj) {
            if (e.to == b) return e.mult == mult;
            if (e.to > b) return false;
        }
        return false;
    };

    std::vector<uint32_t> mapTo(m, UINT32_MAX);
    std::vector<uint8_t> used(m, 0);
    std::size_t coreCount = 0;

    auto dfs = [&](auto& self, std::size_t d) -> void {
        if (d == m) {
            ++coreCount;
            return;
        }
        const uint32_t u = ord[d];
        const auto& cands = colorClass[coreColor[u]];
        const auto& bo = bkOut[d];
        const auto& bi = bkIn[d];
        const uint32_t slm = selfLoopMult[d];

        // If u has a backward neighbor, iterate only over that neighbor's incident edges for O(deg) branching!
        if (!bo.empty() && cIn[mapTo[bo[0].to]].size() < cands.size()) {
            const uint32_t anchorTarget = mapTo[bo[0].to];
            const uint32_t reqMult = bo[0].mult;
            const uint32_t reqColor = coreColor[u];
            for (const auto& inc : cIn[anchorTarget]) {
                const uint32_t v = inc.to;
                if (inc.mult != reqMult || used[v] || coreColor[v] != reqColor) continue;
                if (slm != 0 && !hasExactEdge(v, v, slm)) continue;
                bool ok = true;
                for (std::size_t k = 1; k < bo.size(); ++k) {
                    if (!hasExactEdge(v, mapTo[bo[k].to], bo[k].mult)) { ok = false; break; }
                }
                if (ok) {
                    for (std::size_t k = 0; k < bi.size(); ++k) {
                        if (!hasExactEdge(mapTo[bi[k].to], v, bi[k].mult)) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                mapTo[u] = v;
                used[v] = 1;
                self(self, d + 1);
                used[v] = 0;
            }
            return;
        }
        if (!bi.empty() && cOut[mapTo[bi[0].to]].size() < cands.size()) {
            const uint32_t anchorTarget = mapTo[bi[0].to];
            const uint32_t reqMult = bi[0].mult;
            const uint32_t reqColor = coreColor[u];
            for (const auto& oute : cOut[anchorTarget]) {
                const uint32_t v = oute.to;
                if (oute.mult != reqMult || used[v] || coreColor[v] != reqColor) continue;
                if (slm != 0 && !hasExactEdge(v, v, slm)) continue;
                bool ok = true;
                for (std::size_t k = 0; k < bo.size(); ++k) {
                    if (!hasExactEdge(v, mapTo[bo[k].to], bo[k].mult)) { ok = false; break; }
                }
                if (ok) {
                    for (std::size_t k = 1; k < bi.size(); ++k) {
                        if (!hasExactEdge(mapTo[bi[k].to], v, bi[k].mult)) { ok = false; break; }
                    }
                }
                if (!ok) continue;
                mapTo[u] = v;
                used[v] = 1;
                self(self, d + 1);
                used[v] = 0;
            }
            return;
        }

        for (uint32_t v : cands) {
            if (used[v]) continue;
            if (slm != 0 && !hasExactEdge(v, v, slm)) continue;
            bool ok = true;
            for (const auto& e : bo) {
                if (!hasExactEdge(v, mapTo[e.to], e.mult)) { ok = false; break; }
            }
            if (ok) {
                for (const auto& e : bi) {
                    if (!hasExactEdge(mapTo[e.to], v, e.mult)) { ok = false; break; }
                }
            }
            if (!ok) continue;
            mapTo[u] = v;
            used[v] = 1;
            self(self, d + 1);
            used[v] = 0;
        }
    };

    dfs(dfs, 0);
    return factor * coreCount;
}

} // namespace

std::size_t countExactPatternAutomorphisms(const BNGcore::PatternGraph& pattern) {
    return countExactAutomorphismsFast(pattern);
}

} // namespace bng::core
