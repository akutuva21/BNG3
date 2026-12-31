/**
 * RefineRule.cpp
 *
 * Faithful C++ port of RefineRule.pm::expandRule (lines 295-425) and
 * RefineRule.pm::restrict_rule (lines 436-746).
 *
 * Implements hybrid particle/population rule refinement: given a reaction
 * rule and a list of population species graphs, expand the rule into
 * concrete "child rules" that act on specific species.
 */

#include "RefineRule.hpp"
#include "Model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/BNGcore.hpp"
#include "core/Ullmann.hpp"

namespace bng::ast {

double ruleSymmetryFactorForRefinement(const ReactionRule& rule);

// ---- local helpers (mirrors the anonymous namespace in ReactionRule.cpp) ----

namespace {

bool isBondNode(const BNGcore::Node& node) {
    return node.get_type().get_type_name() == BNGcore::BOND_NODE_TYPE.get_type_name();
}

bool isComponentNode(const BNGcore::Node& node) {
    if (isBondNode(node)) return false;
    for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
        if (!isBondNode(**edge)) return true;
    }
    return false;
}

bool isMoleculeNode(const BNGcore::Node& node) {
    return !isBondNode(node) && !isComponentNode(node);
}

// Dense node-index map for O(N+E) graph cloning without unordered_map churn.
struct DenseNodeMap {
    static constexpr std::size_t kStackCap = 32;
    BNGcore::Node* stackSrc[kStackCap];
    BNGcore::Node* stackDst[kStackCap];
    std::vector<BNGcore::Node*> heapSrc;
    std::vector<BNGcore::Node*> heapDst;
    std::size_t count = 0;

    BNGcore::Node* find(const BNGcore::Node* src) const noexcept {
        const BNGcore::Node* const* s = (count <= kStackCap && heapSrc.empty()) ? stackSrc : heapSrc.data();
        BNGcore::Node* const* d = (count <= kStackCap && heapDst.empty()) ? stackDst : heapDst.data();
        for (std::size_t i = 0; i < count; ++i) {
            if (s[i] == src) return d[i];
        }
        return nullptr;
    }

    BNGcore::Node* const* srcData() const noexcept {
        return (count <= kStackCap && heapSrc.empty()) ? stackSrc : heapSrc.data();
    }

    BNGcore::Node* const* dstData() const noexcept {
        return (count <= kStackCap && heapDst.empty()) ? stackDst : heapDst.data();
    }
};

void cloneGraphDense(const BNGcore::PatternGraph& source,
                     BNGcore::PatternGraph& target,
                     DenseNodeMap& outMap)
{
    const std::size_t n = source.size();
    outMap.count = n;
    if (n == 0) return;

    int savedStack[DenseNodeMap::kStackCap];
    std::vector<int> savedHeap;
    int* saved = savedStack;
    BNGcore::Node** srcArr = outMap.stackSrc;
    BNGcore::Node** dstArr = outMap.stackDst;
    if (n > DenseNodeMap::kStackCap) {
        savedHeap.resize(n);
        outMap.heapSrc.resize(n);
        outMap.heapDst.resize(n);
        saved = savedHeap.data();
        srcArr = outMap.heapSrc.data();
        dstArr = outMap.heapDst.data();
    }

    std::size_t idx = 0;
    for (auto it = source.begin(); it != source.end(); ++it, ++idx) {
        BNGcore::Node* orig = *it;
        saved[idx] = orig->get_index();
        orig->set_index(static_cast<int>(idx));
        srcArr[idx] = orig;
        auto* clone = orig->clone();
        target.add_node(clone);
        dstArr[idx] = clone;
    }
    for (std::size_t i = 0; i < n; ++i) {
        BNGcore::Node* orig = srcArr[i];
        BNGcore::Node* cSrc = dstArr[i];
        for (auto edge = orig->edges_out_begin(); edge != orig->edges_out_end(); ++edge) {
            const int dIdx = (*edge)->get_index();
            if (dIdx >= 0 && static_cast<std::size_t>(dIdx) < n && srcArr[dIdx] == *edge) {
                target.add_edge(cSrc, dstArr[dIdx]);
            }
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        srcArr[i]->set_index(saved[i]);
        dstArr[i]->set_index(saved[i]);
    }
}

std::unordered_map<BNGcore::Node*, BNGcore::Node*> cloneGraphInto(
    const BNGcore::PatternGraph& source,
    BNGcore::PatternGraph& target)
{
    DenseNodeMap dm;
    cloneGraphDense(source, target, dm);
    std::unordered_map<BNGcore::Node*, BNGcore::Node*> clones;
    clones.reserve(dm.count * 2 + 4);
    BNGcore::Node* const* s = dm.srcData();
    BNGcore::Node* const* d = dm.dstData();
    for (std::size_t i = 0; i < dm.count; ++i) {
        clones.emplace(s[i], d[i]);
    }
    return clones;
}

std::vector<SpeciesGraph> splitConnectedMoveIfSingleMol(BNGcore::PatternGraph& graph) {
    std::vector<SpeciesGraph> result;
    const std::size_t n = graph.size();
    if (n == 0) return result;

    // Fast path: 1-molecule graph has 0 inter-molecule bonds and 1 component;
    // moving directly preserves exact BNG2 string order with zero node clones.
    std::size_t molCount = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        if ((*it)->in_degree() == 0 && !isBondNode(**it)) {
            if (++molCount > 1) break;
        }
    }
    if (molCount == 1) {
        // Verify all nodes are reachable from the single molecule (no stray disconnected bond nodes)
        // which holds whenever every node is either that molecule, a child comp, or a bond.
        bool allConnected = true;
        for (auto it = graph.begin(); it != graph.end(); ++it) {
            if ((*it)->in_degree() == 0 && isBondNode(**it)) { allConnected = false; break; }
        }
        if (allConnected) {
            result.emplace_back(std::move(graph));
            return result;
        }
    }

    constexpr std::size_t kStack = 128;
    BNGcore::Node* nodesStack[kStack];
    int savedStack[kStack];
    std::uint8_t visitedStack[kStack];
    BNGcore::Node* cloneStack[kStack];

    std::vector<BNGcore::Node*> nodesHeap;
    std::vector<int> savedHeap;
    std::vector<std::uint8_t> visitedHeap;
    std::vector<BNGcore::Node*> cloneHeap;

    BNGcore::Node** nodes = nodesStack;
    int* saved = savedStack;
    std::uint8_t* visited = visitedStack;
    BNGcore::Node** cloneArr = cloneStack;
    if (n > kStack) {
        nodesHeap.resize(n);
        savedHeap.resize(n);
        visitedHeap.assign(n, 0);
        cloneHeap.assign(n, nullptr);
        nodes = nodesHeap.data();
        saved = savedHeap.data();
        visited = visitedHeap.data();
        cloneArr = cloneHeap.data();
    } else {
        std::fill_n(visited, n, std::uint8_t{0});
        std::fill_n(cloneArr, n, nullptr);
    }

    std::size_t idx = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it, ++idx) {
        nodes[idx] = *it;
        saved[idx] = (*it)->get_index();
        (*it)->set_index(static_cast<int>(idx));
    }

    std::size_t stackBuf[kStack];
    std::size_t compBuf[kStack];
    std::vector<std::size_t> stackHeap;
    std::vector<std::size_t> compHeap;
    std::size_t* stackArr = stackBuf;
    std::size_t* compArr = compBuf;
    if (n > kStack) {
        stackHeap.resize(n);
        compHeap.resize(n);
        stackArr = stackHeap.data();
        compArr = compHeap.data();
    }

    for (std::size_t start = 0; start < n; ++start) {
        if (visited[start]) continue;
        std::size_t stackTop = 0;
        std::size_t compSize = 0;
        stackArr[stackTop++] = start;
        while (stackTop > 0) {
            const std::size_t u = stackArr[--stackTop];
            if (visited[u]) continue;
            visited[u] = 1;
            compArr[compSize++] = u;
            BNGcore::Node* nu = nodes[u];
            for (auto e = nu->edges_in_begin(); e != nu->edges_in_end(); ++e) {
                const int vi = (*e)->get_index();
                if (vi >= 0 && static_cast<std::size_t>(vi) < n && !visited[vi]) {
                    stackArr[stackTop++] = static_cast<std::size_t>(vi);
                }
            }
            for (auto e = nu->edges_out_begin(); e != nu->edges_out_end(); ++e) {
                const int vi = (*e)->get_index();
                if (vi >= 0 && static_cast<std::size_t>(vi) < n && !visited[vi]) {
                    stackArr[stackTop++] = static_cast<std::size_t>(vi);
                }
            }
        }

        BNGcore::PatternGraph cg;
        for (std::size_t ci = 0; ci < compSize; ++ci) {
            const std::size_t u = compArr[ci];
            auto* c = nodes[u]->clone();
            cg.add_node(c);
            cloneArr[u] = c;
        }
        for (std::size_t ci = 0; ci < compSize; ++ci) {
            const std::size_t u = compArr[ci];
            BNGcore::Node* cSrc = cloneArr[u];
            for (auto e = nodes[u]->edges_out_begin(); e != nodes[u]->edges_out_end(); ++e) {
                const int vi = (*e)->get_index();
                if (vi >= 0 && static_cast<std::size_t>(vi) < n && cloneArr[vi]) {
                    cg.add_edge(cSrc, cloneArr[vi]);
                }
            }
        }
        for (std::size_t ci = 0; ci < compSize; ++ci) {
            const std::size_t u = compArr[ci];
            cloneArr[u]->set_index(saved[u]);
            cloneArr[u] = nullptr;
        }
        result.emplace_back(std::move(cg));
    }

    for (std::size_t i = 0; i < n; ++i) {
        nodes[i]->set_index(saved[i]);
    }
    return result;
}

// Count molecule nodes in a graph.
std::size_t countMolecules(const BNGcore::PatternGraph& graph) {
    std::size_t n = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        if (isMoleculeNode(**it)) ++n;
    }
    return n;
}

// Count occurrences of molecule type 'name' in a graph (for stoich check).
std::size_t stoich(const BNGcore::PatternGraph& graph, const std::string& name) {
    std::size_t n = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        if (isMoleculeNode(**it) && (*it)->get_type().get_type_name() == name)
            ++n;
    }
    return n;
}

// Check if pattern (Ga) has a subgraph isomorphism into target (Gb).
bool hasSubgraphIso(const BNGcore::PatternGraph& pattern,
                    const BNGcore::PatternGraph& target)
{
    BNGcore::UllmannSGIso matcher(pattern, target);
    BNGcore::List<BNGcore::Map> maps;
    matcher.set_max_maps(1);
    return matcher.find_maps(maps) > 0;
}

// Find ALL subgraph isomorphisms of pattern into target.
std::vector<BNGcore::Map> findAllMaps(const BNGcore::PatternGraph& pattern,
                                       const BNGcore::PatternGraph& target)
{
    BNGcore::UllmannSGIso matcher(pattern, target);
    BNGcore::List<BNGcore::Map> maps;
    matcher.find_maps(maps);
    std::vector<BNGcore::Map> result;
    for (auto it = maps.begin(); it != maps.end(); ++it) {
        result.push_back(*it);
    }
    return result;
}

// Check exact pattern equivalence (not wildcard subsumption): node types,
// degrees, exact state tokens (e.g. ~u vs ~?, !- vs !?), and effective
// compartments must match identically under a bijection.
bool arePatternsExactlyIsomorphic(const SpeciesGraph& a, const SpeciesGraph& b) {
    if (a.getCompartment() != b.getCompartment()) return false;
    const auto& ga = a.getGraph();
    const auto& gb = b.getGraph();
    if (ga.size() != gb.size()) return false;
    if (ga.empty()) return true;

    auto maps = findAllMaps(ga, gb);
    for (const auto& m : maps) {
        bool exact = true;
        for (auto it = ga.begin(); it != ga.end(); ++it) {
            const BNGcore::Node* na = *it;
            const BNGcore::Node* nb = m.mapf(const_cast<BNGcore::Node*>(na));
            if (nb == nullptr ||
                na->in_degree() != nb->in_degree() ||
                na->out_degree() != nb->out_degree() ||
                !(na->get_type() == nb->get_type()) ||
                na->get_state().get_BNG2_string() != nb->get_state().get_BNG2_string()) {
                exact = false;
                break;
            }
            if (isMoleculeNode(*na)) {
                const std::string& compA =
                    na->get_compartment().empty() ? a.getCompartment() : na->get_compartment();
                const std::string& compB =
                    nb->get_compartment().empty() ? b.getCompartment() : nb->get_compartment();
                if (compA != compB) {
                    exact = false;
                    break;
                }
            }
        }
        if (exact) return true;
    }
    return false;
}

// Ultra-fast zero-overhead dedup string for 1-node 0-component population graphs
// (e.g. Pop() or @EC::Pop()), avoiding PatternGraph::get_BNG2_string and canonicalLabel().
bool isSimplePopGraph(const SpeciesGraph& sg) noexcept {
    const auto& g = sg.getGraph();
    if (g.size() != 1) return false;
    const BNGcore::Node* m = *g.begin();
    return m->out_degree() == 0 && m->in_degree() == 0 &&
           m->get_label_tag().empty() && !sg.isMatchOnce() &&
           (m->get_compartment().empty() || m->get_compartment() == sg.getCompartment());
}

std::string canonicalDedupString(const SpeciesGraph& sg) {
    if (isSimplePopGraph(sg)) {
        const BNGcore::Node* m = *sg.getGraph().begin();
        const std::string& name = m->get_type().get_type_name();
        const std::string& comp = sg.getCompartment();
        std::string out;
        out.reserve(comp.size() + name.size() + 6);
        if (!comp.empty()) {
            out.push_back('@');
            out += comp;
            out.append("::", 2);
        }
        out += name;
        out.append("()", 2);
        return out;
    }
    if (sg.getGraph().size() <= 1) {
        return sg.toStringForDedup();
    }
    SpeciesGraph copy = sg;
    (void)copy.canonicalLabel();
    return copy.toStringForDedup();
}

std::string buildStringID(const std::vector<SpeciesGraph>& reactants,
                          const std::vector<SpeciesGraph>& products,
                          std::size_t nProductPatterns)
{
    std::string sid;
    sid.reserve(128);
    for (std::size_t i = 0; i < reactants.size(); ++i) {
        if (i > 0) sid += '+';
        sid += canonicalDedupString(reactants[i]);
    }
    sid += "->";
    std::size_t nProd = std::min(products.size(), nProductPatterns);
    for (std::size_t i = 0; i < nProd; ++i) {
        if (i > 0) sid += '+';
        sid += canonicalDedupString(products[i]);
    }
    if (products.size() > nProductPatterns) {
        std::vector<std::string> extras;
        extras.reserve(products.size() - nProductPatterns);
        for (std::size_t i = nProductPatterns; i < products.size(); ++i) {
            extras.push_back(canonicalDedupString(products[i]));
        }
        std::sort(extras.begin(), extras.end());
        for (const auto& e : extras) {
            sid += '+';
            sid += e;
        }
    }
    return sid;
}

// Transfer labels from a source (pattern) map to a target (species copy) map.
// Perl: $match_copy->transferLabels()
// This copies label_tag from source node to the mapped target node.
void transferLabels(const BNGcore::Map& map) {
    for (auto it = map.begin(); it != map.end(); ++it) {
        BNGcore::Node* src = it->first;
        BNGcore::Node* tgt = it->second;
        if (tgt && !src->get_label_tag().empty()) {
            tgt->set_label_tag(src->get_label_tag());
        }
    }
}

// Gather all label_tags from nodes in a graph.
void gatherLabels(const BNGcore::PatternGraph& graph,
                  std::unordered_set<std::string>& usedLabels)
{
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        const auto& tag = (*it)->get_label_tag();
        if (!tag.empty()) usedLabels.insert(tag);
    }
}

const std::string& tempLabelString(int idx) {
    static const std::vector<std::string> kCache = []() {
        std::vector<std::string> v;
        v.reserve(256);
        for (int i = 0; i < 256; ++i) v.push_back("t" + std::to_string(i));
        return v;
    }();
    if (idx >= 0 && idx < 256) return kCache[static_cast<std::size_t>(idx)];
    thread_local std::string scratch;
    scratch = "t" + std::to_string(idx);
    return scratch;
}

int parseTempLabelIdx(const std::string& tag) noexcept {
    if (tag.size() < 2 || tag[0] != 't') return -1;
    int val = 0;
    for (std::size_t i = 1; i < tag.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(tag[i]);
        if (c < '0' || c > '9') return -1;
        val = val * 10 + (c - '0');
        if (val > 1000000) return -1;
    }
    return val;
}

struct FastTempLabels {
    static constexpr std::size_t kStackBits = 64;
    std::uint64_t stackMask = 0;
    std::vector<std::uint8_t> heapFlags;
    std::size_t maxTempCount = 0;
    int nextIdx = 0;

    void markTemp(std::size_t k) {
        if (k + 1 > maxTempCount) maxTempCount = k + 1;
        if (k < kStackBits && heapFlags.empty()) {
            stackMask |= (std::uint64_t{1} << k);
        } else {
            if (heapFlags.empty()) {
                heapFlags.assign(k + 1, 0);
                for (std::size_t b = 0; b < kStackBits; ++b) {
                    if (stackMask & (std::uint64_t{1} << b)) heapFlags[b] = 1;
                }
            } else if (k >= heapFlags.size()) {
                heapFlags.resize(k + 1, 0);
            }
            heapFlags[k] = 1;
        }
    }

    void assignToGraph(BNGcore::PatternGraph& graph,
                       const std::unordered_set<std::string>& usedLabels) {
        const bool hasUsed = !usedLabels.empty();
        for (auto it = graph.begin(); it != graph.end(); ++it) {
            if ((*it)->get_label_tag().empty()) {
                int chosen = nextIdx++;
                if (hasUsed) {
                    while (usedLabels.count(tempLabelString(chosen))) {
                        chosen = nextIdx++;
                    }
                }
                (*it)->set_label_tag(tempLabelString(chosen));
                markTemp(static_cast<std::size_t>(chosen));
            }
        }
    }

    void removeRedundant(std::vector<SpeciesGraph>& reactants,
                         std::vector<SpeciesGraph>& products) const {
        if (maxTempCount == 0) return;
        if (heapFlags.empty()) {
            std::uint64_t inReac = 0;
            std::uint64_t inProd = 0;
            for (auto& p : products) {
                for (auto it = p.getGraph().begin(); it != p.getGraph().end(); ++it) {
                    const int k = parseTempLabelIdx((*it)->get_label_tag());
                    if (k >= 0 && static_cast<std::size_t>(k) < kStackBits &&
                        (stackMask & (std::uint64_t{1} << k))) {
                        inProd |= (std::uint64_t{1} << k);
                    }
                }
            }
            for (auto& r : reactants) {
                for (auto it = r.getGraph().begin(); it != r.getGraph().end(); ++it) {
                    const int k = parseTempLabelIdx((*it)->get_label_tag());
                    if (k >= 0 && static_cast<std::size_t>(k) < kStackBits &&
                        (stackMask & (std::uint64_t{1} << k))) {
                        inReac |= (std::uint64_t{1} << k);
                        if (!(inProd & (std::uint64_t{1} << k))) (*it)->set_label_tag("");
                    }
                }
            }
            for (auto& p : products) {
                for (auto it = p.getGraph().begin(); it != p.getGraph().end(); ++it) {
                    const int k = parseTempLabelIdx((*it)->get_label_tag());
                    if (k >= 0 && static_cast<std::size_t>(k) < kStackBits &&
                        (stackMask & (std::uint64_t{1} << k)) &&
                        !(inReac & (std::uint64_t{1} << k))) {
                        (*it)->set_label_tag("");
                    }
                }
            }
            return;
        }
        const std::size_t cap = heapFlags.size();
        std::vector<std::uint8_t> inReac(cap, 0);
        std::vector<std::uint8_t> inProd(cap, 0);
        for (auto& p : products) {
            for (auto it = p.getGraph().begin(); it != p.getGraph().end(); ++it) {
                const int k = parseTempLabelIdx((*it)->get_label_tag());
                if (k >= 0 && static_cast<std::size_t>(k) < cap && heapFlags[k]) inProd[k] = 1;
            }
        }
        for (auto& r : reactants) {
            for (auto it = r.getGraph().begin(); it != r.getGraph().end(); ++it) {
                const int k = parseTempLabelIdx((*it)->get_label_tag());
                if (k >= 0 && static_cast<std::size_t>(k) < cap && heapFlags[k]) {
                    inReac[k] = 1;
                    if (!inProd[k]) (*it)->set_label_tag("");
                }
            }
        }
        for (auto& p : products) {
            for (auto it = p.getGraph().begin(); it != p.getGraph().end(); ++it) {
                const int k = parseTempLabelIdx((*it)->get_label_tag());
                if (k >= 0 && static_cast<std::size_t>(k) < cap && heapFlags[k] && !inReac[k]) {
                    (*it)->set_label_tag("");
                }
            }
        }
    }
};

// Safe delete a node from a graph, removing all edges first.
void safeDeleteNode(BNGcore::PatternGraph& graph, BNGcore::Node* node) {
    if (!node) return;
    std::vector<BNGcore::Node*> incoming, outgoing;
    for (auto e = node->edges_in_begin(); e != node->edges_in_end(); ++e)
        incoming.push_back(*e);
    for (auto e = node->edges_out_begin(); e != node->edges_out_end(); ++e)
        outgoing.push_back(*e);
    for (auto* n : incoming) graph.delete_edge(n, node);
    for (auto* n : outgoing) graph.delete_edge(node, n);
    graph.delete_node(node);
}

struct MolCountEntry {
    std::string name;
    std::uint32_t count;
};

std::vector<MolCountEntry> computeMolCountEntries(const BNGcore::PatternGraph& graph) {
    std::vector<MolCountEntry> out;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        if (!isMoleculeNode(**it)) continue;
        const std::string& nm = (*it)->get_type().get_type_name();
        bool found = false;
        for (auto& e : out) {
            if (e.name == nm) { ++e.count; found = true; break; }
        }
        if (!found) out.push_back({nm, 1});
    }
    std::sort(out.begin(), out.end(), [](const MolCountEntry& a, const MolCountEntry& b) {
        return a.name < b.name;
    });
    return out;
}

bool molCountsSubsetOf(const std::vector<MolCountEntry>& pat,
                       const std::vector<MolCountEntry>& tgt) {
    std::size_t ti = 0;
    for (const auto& pm : pat) {
        while (ti < tgt.size() && tgt[ti].name < pm.name) ++ti;
        if (ti >= tgt.size() || tgt[ti].name != pm.name || tgt[ti].count < pm.count) return false;
        ++ti;
    }
    return true;
}

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t fnv64Str(std::uint64_t h, const std::string& s) noexcept {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    h ^= 0xFFULL;
    h *= 1099511628211ULL;
    return h;
}

std::uint64_t structuralGraphHash64(const BNGcore::PatternGraph& graph) {
    std::uint64_t molSum = 0;
    std::uint64_t molXor = 0;
    std::uint64_t nMols = 0;
    for (auto it = graph.begin(); it != graph.end(); ++it) {
        const BNGcore::Node* mol = *it;
        if (mol->in_degree() != 0) continue;
        ++nMols;
        std::uint64_t mh = fnv64Str(14695981039346656037ULL, mol->get_type().get_type_name());
        std::uint64_t compSum = 0;
        std::uint64_t compXor = 0;
        std::uint64_t nComps = 0;
        for (auto ce = mol->edges_out_begin(); ce != mol->edges_out_end(); ++ce) {
            const BNGcore::Node* comp = *ce;
            ++nComps;
            std::uint64_t ch = fnv64Str(14695981039346656037ULL, comp->get_type().get_type_name());
            if (&comp->get_type().get_state_type() != &BNGcore::NULL_STATE_TYPE) {
                ch = fnv64Str(ch, comp->get_state().get_BNG2_string());
            }
            std::uint64_t bondSum = 0;
            std::uint64_t nBonds = 0;
            for (auto be = comp->edges_out_begin(); be != comp->edges_out_end(); ++be) {
                const BNGcore::Node* bond = *be;
                if (!isBondNode(*bond)) continue;
                const auto& bst = bond->get_state();
                if (bst == BNGcore::UNBOUND_STATE) continue;
                ++nBonds;
                std::uint64_t bh = 0x123456789ABCDEFULL;
                if (bst.is_wildcard()) {
                    bh = 0xCAFEBABE1111ULL;
                } else if (bond->in_degree() < 2) {
                    bh = 0xDEADBEEF2222ULL;
                } else {
                    for (auto pe = bond->edges_in_begin(); pe != bond->edges_in_end(); ++pe) {
                        const BNGcore::Node* partner = *pe;
                        if (partner == comp) continue;
                        bh = fnv64Str(bh, partner->get_type().get_type_name());
                        auto pm = partner->edges_in_begin();
                        if (pm != partner->edges_in_end()) {
                            bh = fnv64Str(bh, (*pm)->get_type().get_type_name());
                        }
                    }
                }
                bondSum += splitmix64(bh);
            }
            ch = splitmix64(ch ^ splitmix64(bondSum ^ (nBonds * 0x9e3779b97f4a7c15ULL)));
            compSum += ch;
            compXor ^= ch;
        }
        mh = splitmix64(mh ^ splitmix64(compSum) ^ splitmix64(compXor ^ (nComps * 0x517cc1b727220a95ULL)));
        molSum += mh;
        molXor ^= mh;
    }
    return splitmix64(molSum ^ splitmix64(molXor) ^ (static_cast<std::uint64_t>(graph.size()) << 32) ^ nMols);
}

std::vector<BNGcore::Map> findExactAutomorphismsBounded(const BNGcore::PatternGraph& g,
                                                      const std::string& outerComp,
                                                      std::size_t maxAuts = 128) {
    std::vector<BNGcore::Map> exactAuts;
    if (g.empty()) return exactAuts;
    BNGcore::UllmannSGIso matcher(g, g);
    matcher.set_max_maps(maxAuts);
    BNGcore::List<BNGcore::Map> rawMaps;
    matcher.find_maps(rawMaps);
    for (auto it = rawMaps.begin(); it != rawMaps.end(); ++it) {
        bool ok = true;
        for (auto nit = g.begin(); nit != g.end(); ++nit) {
            const BNGcore::Node* na = *nit;
            const BNGcore::Node* nb = it->mapf(const_cast<BNGcore::Node*>(na));
            if (!nb ||
                na->in_degree() != nb->in_degree() ||
                na->out_degree() != nb->out_degree() ||
                !(na->get_type() == nb->get_type()) ||
                na->get_state().get_BNG2_string() != nb->get_state().get_BNG2_string()) {
                ok = false;
                break;
            }
            if (isMoleculeNode(*na)) {
                const std::string& ca = na->get_compartment().empty() ? outerComp : na->get_compartment();
                const std::string& cb = nb->get_compartment().empty() ? outerComp : nb->get_compartment();
                if (ca != cb) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) exactAuts.push_back(*it);
    }
    return exactAuts;
}

// Order-invariant, allocation-free 64-bit hash of a single SpeciesGraph including
// compartment, matchOnce, structural graph hash, and label_tag multiset.
// Guaranteed: canonicalDedupString(a) == canonicalDedupString(b) => speciesDedupHash64(a) == speciesDedupHash64(b).
std::uint64_t speciesDedupHash64(const SpeciesGraph& sg) {
    if (isSimplePopGraph(sg)) {
        const BNGcore::Node* m = *sg.getGraph().begin();
        std::uint64_t h = fnv64Str(0xA5A5A5A55A5A5A5AULL, m->get_type().get_type_name());
        if (!sg.getCompartment().empty()) {
            h = fnv64Str(h ^ 0x55AA55AA55AA55AAULL, sg.getCompartment());
        }
        return splitmix64(h);
    }
    std::uint64_t h = structuralGraphHash64(sg.getGraph());
    if (!sg.getCompartment().empty()) {
        h = fnv64Str(h ^ 0x55AA55AA55AA55AAULL, sg.getCompartment());
    }
    if (sg.isMatchOnce()) h ^= 0x13579BDF2468ACE0ULL;
    std::uint64_t tagSum = 0;
    std::uint64_t tagXor = 0;
    std::uint64_t compSum = 0;
    for (auto it = sg.getGraph().begin(); it != sg.getGraph().end(); ++it) {
        const auto* n = *it;
        const auto& lt = n->get_label_tag();
        if (!lt.empty()) {
            const std::uint64_t th = splitmix64(fnv64Str(14695981039346656037ULL, lt));
            tagSum += th;
            tagXor ^= th;
        }
        if (n->in_degree() == 0 && !n->get_compartment().empty()) {
            compSum += splitmix64(fnv64Str(14695981039346656037ULL, n->get_compartment()));
        }
    }
    return splitmix64(h ^ splitmix64(tagSum) ^ splitmix64(tagXor) ^ splitmix64(compSum));
}

std::uint64_t draftFastHash64(const std::vector<SpeciesGraph>& reactants,
                              const std::vector<SpeciesGraph>& products,
                              std::size_t nProductPatterns) {
    std::uint64_t h = splitmix64((static_cast<std::uint64_t>(reactants.size()) << 32) ^
                                 static_cast<std::uint64_t>(products.size()));
    for (const auto& r : reactants) {
        h = splitmix64(h ^ speciesDedupHash64(r));
    }
    h ^= 0x9E3779B97F4A7C15ULL;
    const std::size_t nProd = std::min(products.size(), nProductPatterns);
    for (std::size_t i = 0; i < nProd; ++i) {
        h = splitmix64(h ^ speciesDedupHash64(products[i]));
    }
    if (products.size() > nProductPatterns) {
        std::uint64_t extraSum = 0;
        std::uint64_t extraXor = 0;
        for (std::size_t i = nProductPatterns; i < products.size(); ++i) {
            const std::uint64_t eh = speciesDedupHash64(products[i]);
            extraSum += eh;
            extraXor ^= eh;
        }
        h = splitmix64(h ^ splitmix64(extraSum) ^ splitmix64(extraXor));
    }
    return h;
}

} // anonymous namespace

struct RefineRulePopulationIndex {
    const std::vector<SpeciesGraph>* sourcePtr = nullptr;
    std::size_t count = 0;
    std::size_t minNodeCount = std::numeric_limits<std::size_t>::max();
    std::size_t maxNodeCount = 0;
    std::vector<std::size_t> nodeCounts;
    std::vector<std::vector<MolCountEntry>> molCounts;
    std::unordered_map<std::string, std::vector<std::size_t>> byMolType;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> byStructHash;
    mutable std::vector<std::uint8_t> autsComputed;
    mutable std::vector<std::vector<BNGcore::Map>> sgAuts;

    void build(const std::vector<SpeciesGraph>& graphs) {
        sourcePtr = &graphs;
        count = graphs.size();
        minNodeCount = std::numeric_limits<std::size_t>::max();
        maxNodeCount = 0;
        nodeCounts.resize(count);
        molCounts.resize(count);
        autsComputed.assign(count, 0);
        sgAuts.resize(count);
        byStructHash.reserve(count * 2 + 4);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& g = graphs[i].getGraph();
            const std::size_t gs = g.size();
            nodeCounts[i] = gs;
            if (gs < minNodeCount) minNodeCount = gs;
            if (gs > maxNodeCount) maxNodeCount = gs;
            molCounts[i] = computeMolCountEntries(g);
            for (const auto& mc : molCounts[i]) {
                byMolType[mc.name].push_back(i);
            }
            byStructHash[structuralGraphHash64(g)].push_back(i);
        }
    }

    const std::vector<BNGcore::Map>& getAuts(std::size_t si,
                                             const std::vector<SpeciesGraph>& graphs) const {
        if (!autsComputed[si]) {
            sgAuts[si] = findExactAutomorphismsBounded(
                graphs[si].getGraph(), graphs[si].getCompartment(), 128);
            autsComputed[si] = 1;
        }
        return sgAuts[si];
    }

    std::size_t findMatchingPopulation(const SpeciesGraph& species,
                                       const std::vector<SpeciesGraph>& popParticles,
                                       std::size_t maxCount) const {
        if (maxCount == 0) return static_cast<std::size_t>(-1);
        const std::size_t sz = species.getGraph().size();
        if (sz < minNodeCount || sz > maxNodeCount) return static_cast<std::size_t>(-1);
        const std::uint64_t h = structuralGraphHash64(species.getGraph());
        auto it = byStructHash.find(h);
        if (it == byStructHash.end()) return static_cast<std::size_t>(-1);
        const std::string& spComp = species.getCompartment();
        for (std::size_t idx : it->second) {
            if (idx >= maxCount || nodeCounts[idx] != sz) continue;
            const auto& pp = popParticles[idx];
            if (!spComp.empty() && spComp != pp.getCompartment()) continue;
            if (pp.graphIsomorphicTo(species.getGraph())) return idx;
        }
        return static_cast<std::size_t>(-1);
    }
};

std::shared_ptr<RefineRulePopulationIndex> buildRefineRulePopulationIndex(
    const std::vector<SpeciesGraph>& populationParticleGraphs)
{
    auto idx = std::make_shared<RefineRulePopulationIndex>();
    idx->build(populationParticleGraphs);
    return idx;
}

namespace {

// BNGL text of a refined pattern.  toString() drops compartments, which a
// compartmental child rule needs: @EC:L(r) is not L(r).  When there is no
// outer species-level compartment, format per-molecule @COMP suffixes directly
// in valid BNGL syntax instead of emitting internal dedup markers.
std::string authoredPattern(const SpeciesGraph& pattern) {
    if (isSimplePopGraph(pattern)) {
        const BNGcore::Node* m = *pattern.getGraph().begin();
        const std::string& name = m->get_type().get_type_name();
        const std::string& comp = pattern.getCompartment();
        std::string out;
        out.reserve(comp.size() + name.size() + 5);
        if (!comp.empty()) {
            out.push_back('@');
            out += comp;
            out.push_back(':');
        }
        out += name;
        out.append("()", 2);
        return out;
    }
    if (pattern.getCompartment().empty()) {
        std::vector<std::string> molComps;
        const std::string base = pattern.getGraph().get_BNG2_string(molComps);
        bool anyComp = false;
        for (const auto& c : molComps) {
            if (!c.empty()) {
                anyComp = true;
                break;
            }
        }
        if (!anyComp) return base;

        std::string result;
        result.reserve(base.size() + molComps.size() * 6);
        std::size_t molIdx = 0;
        std::size_t pos = 0;
        while (pos < base.size()) {
            int parenDepth = 0;
            std::size_t molEnd = pos;
            while (molEnd < base.size()) {
                if (base[molEnd] == '(') ++parenDepth;
                else if (base[molEnd] == ')') --parenDepth;
                else if (base[molEnd] == '.' && parenDepth == 0) break;
                ++molEnd;
            }
            result.append(base, pos, molEnd - pos);
            if (molIdx < molComps.size() && !molComps[molIdx].empty()) {
                result += "@" + molComps[molIdx];
            }
            if (molEnd < base.size() && base[molEnd] == '.') {
                result += '.';
                ++molEnd;
            }
            pos = molEnd;
            ++molIdx;
        }
        return result;
    }
    std::string text = pattern.toStringForDedup();  // "@C::..." form
    const auto doubleColon = text.find("::");
    if (!text.empty() && text[0] == '@' && doubleColon != std::string::npos) {
        text.erase(doubleColon, 1);
    }
    return text;
}

std::string extractLeadingScopePrefix(const std::string& patternText) {
    std::size_t pos = patternText.find_first_not_of(" \t\r\n");
    if (pos == std::string::npos) return {};
    if (patternText[pos] == '{') {
        const auto closeBrace = patternText.find('}', pos + 1);
        if (closeBrace != std::string::npos) {
            pos = patternText.find_first_not_of(" \t\r\n", closeBrace + 1);
            if (pos == std::string::npos) return {};
        }
    }
    if (patternText[pos] != '%') return {};
    const std::size_t begin = pos + 1;
    if (begin >= patternText.size() ||
        !(std::isalpha(static_cast<unsigned char>(patternText[begin])) ||
          patternText[begin] == '_')) {
        return {};
    }
    std::size_t end = begin + 1;
    while (end < patternText.size() &&
           (std::isalnum(static_cast<unsigned char>(patternText[end])) ||
            patternText[end] == '_')) {
        ++end;
    }
    if (end < patternText.size() && patternText[end] == ':') {
        std::size_t colonEnd = end + 1;
        if (colonEnd < patternText.size() && patternText[colonEnd] == ':') {
            ++colonEnd;
        }
        return patternText.substr(pos, colonEnd - pos);
    }
    return {};
}

bool isValidBnglIdentifier(const std::string& text) {
    if (text.empty()) return false;
    const unsigned char first = static_cast<unsigned char>(text[0]);
    if (!(std::isalpha(first) || first == '_')) return false;
    for (std::size_t i = 1; i < text.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

bool expressionCanBeParameter(const Expression& expr, const Model& model) {
    switch (expr.kind()) {
    case ExpressionKind::Number:
        return true;
    case ExpressionKind::Identifier: {
        const auto& name = expr.name();
        if (name == "time" || (name == "t" && !model.getParameters().contains("t"))) return false;
        return model.getParameters().contains(name);
    }
    case ExpressionKind::Unary:
    case ExpressionKind::Binary:
        for (const auto& arg : expr.args()) {
            if (!expressionCanBeParameter(arg, model)) return false;
        }
        return true;
    case ExpressionKind::Function: {
        const auto& fn = expr.name();
        std::string fnLower = fn;
        std::transform(fnLower.begin(), fnLower.end(), fnLower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (fnLower == "time" || fnLower == "tfun" ||
            fnLower == "sat" || fnLower == "mm" || fnLower == "hill" ||
            fnLower == "arrhenius" || fnLower == "functionproduct" || fnLower == "hybrid") {
            return false;
        }
        for (const auto& modelFn : model.getFunctions()) {
            if (modelFn.getName() == fn) return false;
        }
        for (const auto& obs : model.getObservables()) {
            if (obs.getName() == fn) return false;
        }
        for (const auto& arg : expr.args()) {
            if (!expressionCanBeParameter(arg, model)) return false;
        }
        return true;
    }
    default:
        return false;
    }
}

void removeNodesForDeletedMolecules(
    BNGcore::PatternGraph& aggregateGraph,
    const std::vector<BNGcore::Node*>& molsToDelete)
{
    if (molsToDelete.empty()) return;
    std::unordered_set<BNGcore::Node*> deletedMols(molsToDelete.begin(), molsToDelete.end());
    std::unordered_set<BNGcore::Node*> deletedComps;
    for (auto* mol : molsToDelete) {
        for (auto e = mol->edges_out_begin(); e != mol->edges_out_end(); ++e) {
            if (isComponentNode(**e)) deletedComps.insert(*e);
        }
    }

    std::vector<BNGcore::Node*> liberatedPartners;
    std::unordered_set<BNGcore::Node*> liberatedSeen;
    std::unordered_set<BNGcore::Node*> deletedBonds;

    for (auto* aggMol : molsToDelete) {
        std::vector<BNGcore::Node*> children;
        for (auto e = aggMol->edges_out_begin(); e != aggMol->edges_out_end(); ++e) {
            children.push_back(*e);
        }
        for (auto* child : children) {
            std::vector<BNGcore::Node*> grandchildren;
            for (auto e = child->edges_out_begin(); e != child->edges_out_end(); ++e) {
                grandchildren.push_back(*e);
            }
            for (auto* gc : grandchildren) {
                if (!deletedBonds.insert(gc).second) continue;
                if (isBondNode(*gc)) {
                    for (auto inIt = gc->edges_in_begin(); inIt != gc->edges_in_end(); ++inIt) {
                        BNGcore::Node* partner = *inIt;
                        if (partner != child && !deletedComps.count(partner) &&
                            liberatedSeen.insert(partner).second) {
                            liberatedPartners.push_back(partner);
                        }
                    }
                }
                safeDeleteNode(aggregateGraph, gc);
            }
            safeDeleteNode(aggregateGraph, child);
        }
        safeDeleteNode(aggregateGraph, aggMol);
    }

    // Re-attach an UNBOUND_STATE bond marker to any surviving partner site
    // that lost its last bond when the deleted molecule was removed.
    for (auto* partner : liberatedPartners) {
        bool hasRemainingBond = false;
        for (auto e = partner->edges_out_begin(); e != partner->edges_out_end(); ++e) {
            if (isBondNode(**e)) {
                hasRemainingBond = true;
                break;
            }
        }
        if (!hasRemainingBond) {
            auto* ub = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            ub->set_state(BNGcore::UNBOUND_STATE);
            aggregateGraph.add_node(ub);
            aggregateGraph.add_edge(partner, ub);
        }
    }
}

// Parsed rules keep an internal R<n> identity and the authored rule name in
// label_ (including its colon). Hybrid child names follow BNG2's authored
// name when present; programmatically constructed rules use their identity.
std::string hybridRuleBaseName(const ReactionRule& rule) {
    const auto& label = rule.getLabel();
    if (!label.empty() && label.back() == ':') {
        return label.substr(0, label.size() - 1);
    }
    return rule.getRuleName();
}

struct ParsedCompSpec {
    std::string name;
    std::string reqState;
    std::vector<std::string> explicitBondIds;
    std::size_t plusWildcards = 0;
    bool hasQmark = false;
};

struct ParsedMolSpec {
    std::string name;
    std::string reqComp;
    std::vector<ParsedCompSpec> comps;
};

struct ParsedFilterToken {
    bool valid = false;
    std::string reqPrefixComp;
    std::vector<ParsedMolSpec> molSpecs;
};

struct CompiledModifier {
    std::string raw;
    bool isFilter = false;
    bool isInclude = false;
    bool isProduct = false;
    bool dropAlways = false; // e.g. lowercase "matchonce"
    std::size_t slotIdx = 0;
    std::vector<ParsedFilterToken> tokens;
};

std::string trimFilterSpaces(std::string_view sv) {
    const auto first = sv.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = sv.find_last_not_of(" \t\r\n");
    return std::string(sv.substr(first, last - first + 1));
}

ParsedFilterToken parseFilterTokenOnce(std::string token) {
    ParsedFilterToken out;
    token = trimFilterSpaces(token);
    if (token.empty()) return out;
    if (token.front() == '@') {
        const auto colon = token.find(':');
        if (colon != std::string::npos) {
            out.reqPrefixComp = trimFilterSpaces(std::string_view(token).substr(1, colon - 1));
            token = trimFilterSpaces(std::string_view(token).substr(colon + 1));
            if (!token.empty() && token.front() == ':') token.erase(0, 1);
        }
    }
    std::vector<std::string> rawMolSpecs;
    {
        int depth = 0;
        std::size_t start = 0;
        for (std::size_t i = 0; i <= token.size(); ++i) {
            if (i < token.size() && token[i] == '(') ++depth;
            else if (i < token.size() && token[i] == ')') --depth;
            else if (i == token.size() || (token[i] == '.' && depth == 0)) {
                auto part = trimFilterSpaces(std::string_view(token).substr(start, i - start));
                if (!part.empty()) rawMolSpecs.push_back(std::move(part));
                start = i + 1;
            }
        }
    }
    if (rawMolSpecs.empty()) return out;
    out.molSpecs.reserve(rawMolSpecs.size());
    for (const auto& spec : rawMolSpecs) {
        ParsedMolSpec parsed;
        const auto lparen = spec.find('(');
        const auto rparen = spec.rfind(')');
        std::string head = (lparen == std::string::npos) ? spec : spec.substr(0, lparen);
        std::string compsPart;
        if (lparen != std::string::npos && rparen != std::string::npos && rparen > lparen) {
            compsPart = spec.substr(lparen + 1, rparen - lparen - 1);
            if (rparen + 1 < spec.size() && spec[rparen + 1] == '@') {
                parsed.reqComp = trimFilterSpaces(std::string_view(spec).substr(rparen + 2));
            }
        }
        const auto atHead = head.find('@');
        if (atHead != std::string::npos) {
            parsed.reqComp = trimFilterSpaces(std::string_view(head).substr(atHead + 1));
            head = head.substr(0, atHead);
        }
        parsed.name = trimFilterSpaces(head);
        compsPart = trimFilterSpaces(compsPart);
        if (!compsPart.empty()) {
            std::size_t start = 0;
            for (std::size_t i = 0; i <= compsPart.size(); ++i) {
                if (i == compsPart.size() || compsPart[i] == ',') {
                    auto cs = trimFilterSpaces(std::string_view(compsPart).substr(start, i - start));
                    start = i + 1;
                    if (cs.empty()) continue;
                    ParsedCompSpec cspec;
                    const auto firstSpecial = cs.find_first_of("~!");
                    cspec.name = trimFilterSpaces(
                        firstSpecial == std::string::npos ? std::string_view(cs) : std::string_view(cs).substr(0, firstSpecial));
                    std::size_t pos = firstSpecial;
                    while (pos != std::string::npos && pos < cs.size()) {
                        const char marker = cs[pos];
                        const auto nextSpecial = cs.find_first_of("~!", pos + 1);
                        const std::string val = trimFilterSpaces(
                            nextSpecial == std::string::npos
                                ? std::string_view(cs).substr(pos + 1)
                                : std::string_view(cs).substr(pos + 1, nextSpecial - pos - 1));
                        if (marker == '~') {
                            cspec.reqState = val;
                        } else if (marker == '!') {
                            if (val == "?") {
                                cspec.hasQmark = true;
                            } else if (val == "+") {
                                ++cspec.plusWildcards;
                            } else if (val == "-" || val == ".") {
                                // explicit unbound
                            } else if (!val.empty()) {
                                cspec.explicitBondIds.push_back(val);
                            }
                        }
                        pos = nextSpecial;
                    }
                    parsed.comps.push_back(std::move(cspec));
                }
            }
        }
        out.molSpecs.push_back(std::move(parsed));
    }
    out.valid = true;
    return out;
}

bool parsedFilterTokenMatchesSpecies(const ParsedFilterToken& parsedTok, const SpeciesGraph& sg) {
    if (!parsedTok.valid) return false;
    if (!parsedTok.reqPrefixComp.empty() && sg.getCompartment() != parsedTok.reqPrefixComp) {
        return false;
    }
    const auto& molSpecs = parsedTok.molSpecs;
    std::vector<const BNGcore::Node*> sgMols;
    for (auto it = sg.getGraph().begin(); it != sg.getGraph().end(); ++it) {
        if (isMoleculeNode(**it)) sgMols.push_back(*it);
    }
    if (sgMols.size() < molSpecs.size()) return false;

    std::vector<bool> usedMol(sgMols.size(), false);
    std::unordered_map<std::string, const BNGcore::Node*> bondIdToNode;
    std::unordered_map<const BNGcore::Node*, std::string> bondNodeToId;

    std::function<bool(std::size_t)> matchMols;
    std::function<bool(std::size_t,
                       const std::vector<const BNGcore::Node*>&,
                       std::vector<bool>&,
                       std::size_t)> matchComps;
    std::function<bool(std::size_t,
                       const std::vector<const BNGcore::Node*>&,
                       std::vector<bool>&,
                       std::size_t,
                       const std::vector<const BNGcore::Node*>&,
                       std::vector<bool>&,
                       std::size_t)> matchExplicitBonds;

    matchExplicitBonds = [&](std::size_t molIdx,
                             const std::vector<const BNGcore::Node*>& nodeComps,
                             std::vector<bool>& usedComp,
                             std::size_t compIdx,
                             const std::vector<const BNGcore::Node*>& boundNodes,
                             std::vector<bool>& usedBoundNode,
                             std::size_t bondPos) -> bool {
        const auto& cspec = molSpecs[molIdx].comps[compIdx];
        if (bondPos == cspec.explicitBondIds.size()) {
            std::size_t remaining = 0;
            for (bool used : usedBoundNode) {
                if (!used) ++remaining;
            }
            if (remaining < cspec.plusWildcards) return false;
            if (!cspec.hasQmark && cspec.plusWildcards == 0 && remaining != 0) {
                return false;
            }
            return matchComps(molIdx, nodeComps, usedComp, compIdx + 1);
        }
        const std::string& bondId = cspec.explicitBondIds[bondPos];
        const auto existingIt = bondIdToNode.find(bondId);
        for (std::size_t bi = 0; bi < boundNodes.size(); ++bi) {
            if (usedBoundNode[bi]) continue;
            const BNGcore::Node* bNode = boundNodes[bi];
            if (existingIt != bondIdToNode.end()) {
                if (existingIt->second != bNode) continue;
                usedBoundNode[bi] = true;
                if (matchExplicitBonds(molIdx, nodeComps, usedComp, compIdx,
                                       boundNodes, usedBoundNode, bondPos + 1)) {
                    return true;
                }
                usedBoundNode[bi] = false;
            } else {
                if (bondNodeToId.find(bNode) != bondNodeToId.end()) continue;
                bondIdToNode[bondId] = bNode;
                bondNodeToId[bNode] = bondId;
                usedBoundNode[bi] = true;
                if (matchExplicitBonds(molIdx, nodeComps, usedComp, compIdx,
                                       boundNodes, usedBoundNode, bondPos + 1)) {
                    return true;
                }
                usedBoundNode[bi] = false;
                bondNodeToId.erase(bNode);
                bondIdToNode.erase(bondId);
            }
        }
        return false;
    };

    matchComps = [&](std::size_t molIdx,
                     const std::vector<const BNGcore::Node*>& nodeComps,
                     std::vector<bool>& usedComp,
                     std::size_t compIdx) -> bool {
        const auto& mspec = molSpecs[molIdx];
        if (compIdx == mspec.comps.size()) {
            return matchMols(molIdx + 1);
        }
        const auto& cspec = mspec.comps[compIdx];
        for (std::size_t ci = 0; ci < nodeComps.size(); ++ci) {
            if (usedComp[ci]) continue;
            const auto* cNode = nodeComps[ci];
            if (cNode->get_type().get_type_name() != cspec.name) continue;
            if (!cspec.reqState.empty() && cspec.reqState != "?") {
                std::string st = cNode->get_state().get_BNG2_string();
                if (!st.empty() && st.front() == '~') st.erase(0, 1);
                if (st != cspec.reqState) continue;
            }
            std::vector<const BNGcore::Node*> boundNodes;
            for (auto be = cNode->edges_out_begin(); be != cNode->edges_out_end(); ++be) {
                if (isBondNode(**be) && (*be)->get_state() == BNGcore::BOUND_STATE) {
                    boundNodes.push_back(*be);
                }
            }
            if (boundNodes.size() < cspec.explicitBondIds.size() + cspec.plusWildcards) {
                continue;
            }
            if (!cspec.hasQmark && cspec.plusWildcards == 0 &&
                boundNodes.size() != cspec.explicitBondIds.size()) {
                continue;
            }
            usedComp[ci] = true;
            std::vector<bool> usedBoundNode(boundNodes.size(), false);
            if (matchExplicitBonds(molIdx, nodeComps, usedComp, compIdx,
                                   boundNodes, usedBoundNode, 0)) {
                return true;
            }
            usedComp[ci] = false;
        }
        return false;
    };

    matchMols = [&](std::size_t idx) -> bool {
        if (idx == molSpecs.size()) return true;
        const auto& mspec = molSpecs[idx];
        for (std::size_t mi = 0; mi < sgMols.size(); ++mi) {
            if (usedMol[mi]) continue;
            const auto* molNode = sgMols[mi];
            if (molNode->get_type().get_type_name() != mspec.name) continue;
            if (!mspec.reqComp.empty()) {
                const std::string actualComp =
                    molNode->get_compartment().empty() ? sg.getCompartment() : molNode->get_compartment();
                if (actualComp != mspec.reqComp) continue;
            }
            std::vector<const BNGcore::Node*> nodeComps;
            for (auto e = molNode->edges_out_begin(); e != molNode->edges_out_end(); ++e) {
                if (isComponentNode(**e)) nodeComps.push_back(*e);
            }
            usedMol[mi] = true;
            std::vector<bool> usedComp(nodeComps.size(), false);
            if (matchComps(idx, nodeComps, usedComp, 0)) return true;
            usedMol[mi] = false;
        }
        return false;
    };

    return matchMols(0);
}

BNGcore::Node* resolvePatternComponentNode(const SpeciesGraph& sg,
                                           std::size_t molIdx,
                                           std::size_t compIdx) {
    std::size_t mi = 0;
    for (auto nIt = sg.getGraph().begin(); nIt != sg.getGraph().end(); ++nIt) {
        if (!isMoleculeNode(**nIt)) continue;
        if (mi == molIdx) {
            std::size_t ci = 0;
            for (auto e = (*nIt)->edges_out_begin(); e != (*nIt)->edges_out_end(); ++e) {
                if (!isComponentNode(**e)) continue;
                if (ci == compIdx) return *e;
                ++ci;
            }
            return nullptr;
        }
        ++mi;
    }
    return nullptr;
}

BNGcore::Node* resolvePatternMoleculeNode(const SpeciesGraph& sg, std::size_t molIdx) {
    std::size_t mi = 0;
    for (auto nIt = sg.getGraph().begin(); nIt != sg.getGraph().end(); ++nIt) {
        if (!isMoleculeNode(**nIt)) continue;
        if (mi == molIdx) return *nIt;
        ++mi;
    }
    return nullptr;
}

struct PreResolvedOp {
    ReactionRule::TransformOp::Type type;
    std::size_t srcPat = 0;
    BNGcore::Node* srcNode = nullptr;
    std::size_t partnerPat = 0;
    BNGcore::Node* partnerNode = nullptr;
    std::string newState;
    std::size_t prodPat = 0;
    std::size_t prodMolIdx = 0;
    BNGcore::Node* addMolNode = nullptr;
};

struct PreResolvedCrossBond {
    std::size_t rPat = 0;
    BNGcore::Node* rCompNode = nullptr;
    ReactionRule::ComponentRef pComp;
};

struct PrefixTransportSpec {
    std::size_t rpi = 0;
    std::unordered_map<std::string, std::string> compMap;
    bool invalidCytosis = false;
};

struct SuffixTransportSpec {
    std::size_t rpi = 0;
    BNGcore::Node* rMolNode = nullptr;
    std::string dstComp;
};

struct CompiledRuleCtx {
    std::size_t nReactants = 0;
    std::size_t nProducts = 0;
    std::unordered_set<std::string> usedLabels;
    std::vector<bool> deletesSpecies;
    std::vector<bool> patMatchOnce;
    std::vector<std::string> selfCompartments;
    std::vector<PreResolvedOp> ops;
    std::vector<PreResolvedCrossBond> crossBonds;
    std::set<ReactionRule::ComponentRef> crossBondProductComponents;
    bool hasAnyDeleteMolOp = false;
    bool hasAnyAddMolOp = false;
    std::vector<bool> selfIsSingleMolDistinctSites;
    std::vector<std::string> selfSingleMolTypeName;
    bool pureDegrad = false;
    std::vector<std::vector<BNGcore::Node*>> degradMolNodes;
    bool hasDeleteMolecules = false;
    bool hasMoveConnected = false;
    bool hasCompTransport = false;
    std::vector<PrefixTransportSpec> prefixTransports;
    std::vector<SuffixTransportSpec> suffixTransports;
    std::vector<CompiledModifier> modifiers;
    bool hasAnyProductFilters = false;
    std::vector<std::string> reactantScopePrefixes;
    std::vector<std::string> productScopePrefixes;
    std::string defaultChildName;
    std::vector<std::vector<std::string>> prodPatMolTypes;

    CompiledRuleCtx(const ReactionRule& rule, const Model& model) {
        const auto& rPats = rule.getReactantPatterns();
        const auto& pPats = rule.getProductPatterns();
        nReactants = rPats.size();
        nProducts = pPats.size();

        for (const auto& r : rPats) gatherLabels(r.getGraph(), usedLabels);
        for (const auto& p : pPats) gatherLabels(p.getGraph(), usedLabels);

        deletesSpecies.resize(nReactants, false);
        patMatchOnce.resize(nReactants, false);
        selfCompartments.resize(nReactants);
        selfIsSingleMolDistinctSites.resize(nReactants, false);
        selfSingleMolTypeName.resize(nReactants);
        for (std::size_t i = 0; i < nReactants; ++i) {
            deletesSpecies[i] = rule.deletesWholeReactantPattern(i);
            patMatchOnce[i] = rule.isReactantMatchOnce(i);
            std::string comp = rPats[i].getCompartment();
            if (comp.empty() && !model.getCompartments().empty()) {
                comp = rPats[i].inferCompartment(model.getCompartments());
            }
            selfCompartments[i] = std::move(comp);
            // Check if pattern i is a single molecule with pairwise-distinct component names
            // (guarantees trivial intra-pattern automorphism group |Aut(patt)| == 1).
            const BNGcore::Node* singleMol = nullptr;
            bool ok = true;
            for (auto it = rPats[i].getGraph().begin(); it != rPats[i].getGraph().end(); ++it) {
                if (isMoleculeNode(**it)) {
                    if (singleMol != nullptr) { ok = false; break; }
                    singleMol = *it;
                }
            }
            if (ok && singleMol != nullptr) {
                std::vector<std::string_view> cnames;
                for (auto e = singleMol->edges_out_begin(); e != singleMol->edges_out_end(); ++e) {
                    if (!isComponentNode(**e)) continue;
                    std::string_view cn = (*e)->get_type().get_type_name();
                    for (std::string_view prev : cnames) {
                        if (prev == cn) { ok = false; break; }
                    }
                    if (!ok) break;
                    cnames.push_back(cn);
                }
                if (ok) {
                    selfIsSingleMolDistinctSites[i] = true;
                    selfSingleMolTypeName[i] = singleMol->get_type().get_type_name();
                }
            }
        }

        const auto rawCrossBonds = rule.getCrossBonds();
        crossBonds.reserve(rawCrossBonds.size());
        for (const auto& [rComp, pComp] : rawCrossBonds) {
            crossBondProductComponents.insert(pComp);
            BNGcore::Node* rn = (rComp.patternIndex < nReactants)
                ? resolvePatternComponentNode(rPats[rComp.patternIndex], rComp.moleculeIndex, rComp.componentIndex)
                : nullptr;
            crossBonds.push_back({rComp.patternIndex, rn, pComp});
        }

        const auto& rawOps = rule.getOperations();
        ops.reserve(rawOps.size());
        for (const auto& op : rawOps) {
            PreResolvedOp ro;
            ro.type = op.type;
            ro.newState = op.newState;
            switch (op.type) {
            case ReactionRule::TransformOp::Type::ChangeState:
                ro.srcPat = op.source.patternIndex;
                if (ro.srcPat < nReactants) {
                    ro.srcNode = resolvePatternComponentNode(rPats[ro.srcPat], op.source.moleculeIndex, op.source.componentIndex);
                }
                break;
            case ReactionRule::TransformOp::Type::AddBond:
            case ReactionRule::TransformOp::Type::DeleteBond:
                ro.srcPat = op.source.patternIndex;
                ro.partnerPat = op.partner.patternIndex;
                if (ro.srcPat < nReactants) {
                    ro.srcNode = resolvePatternComponentNode(rPats[ro.srcPat], op.source.moleculeIndex, op.source.componentIndex);
                }
                if (ro.partnerPat < nReactants) {
                    ro.partnerNode = resolvePatternComponentNode(rPats[ro.partnerPat], op.partner.moleculeIndex, op.partner.componentIndex);
                }
                break;
            case ReactionRule::TransformOp::Type::DeleteMolecule:
                hasAnyDeleteMolOp = true;
                ro.srcPat = op.patternIndex;
                if (ro.srcPat < nReactants && !deletesSpecies[ro.srcPat]) {
                    ro.srcNode = resolvePatternMoleculeNode(rPats[ro.srcPat], op.moleculeIndex);
                }
                break;
            case ReactionRule::TransformOp::Type::AddMolecule:
                hasAnyAddMolOp = true;
                ro.prodPat = op.patternIndex;
                ro.prodMolIdx = op.moleculeIndex;
                if (ro.prodPat < nProducts) {
                    ro.addMolNode = resolvePatternMoleculeNode(pPats[ro.prodPat], ro.prodMolIdx);
                }
                break;
            }
            ops.push_back(std::move(ro));
        }

        pureDegrad = (nProducts == 0 && rawOps.empty());
        if (pureDegrad) {
            degradMolNodes.resize(nReactants);
            for (std::size_t i = 0; i < nReactants; ++i) {
                if (deletesSpecies[i]) continue;
                for (auto nIt = rPats[i].getGraph().begin(); nIt != rPats[i].getGraph().end(); ++nIt) {
                    if (isMoleculeNode(**nIt)) degradMolNodes[i].push_back(*nIt);
                }
            }
        }

        // Precompile modifiers & filters
        modifiers.reserve(rule.getModifiers().size());
        for (const auto& mod : rule.getModifiers()) {
            CompiledModifier cm;
            cm.raw = mod;
            if (mod.rfind("include_reactants(", 0) == 0 || mod.rfind("include_reactants (", 0) == 0) {
                cm.isFilter = true; cm.isInclude = true; cm.isProduct = false;
            } else if (mod.rfind("exclude_reactants(", 0) == 0 || mod.rfind("exclude_reactants (", 0) == 0) {
                cm.isFilter = true; cm.isInclude = false; cm.isProduct = false;
            } else if (mod.rfind("include_products(", 0) == 0 || mod.rfind("include_products (", 0) == 0) {
                cm.isFilter = true; cm.isInclude = true; cm.isProduct = true;
            } else if (mod.rfind("exclude_products(", 0) == 0 || mod.rfind("exclude_products (", 0) == 0) {
                cm.isFilter = true; cm.isInclude = false; cm.isProduct = true;
            }
            if (!cm.isFilter) {
                std::string lower = mod;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lower == "deletemolecules") hasDeleteMolecules = true;
                if (lower == "moveconnected") hasMoveConnected = true;
                if (lower == "matchonce") cm.dropAlways = true;
                modifiers.push_back(std::move(cm));
                continue;
            }
            const auto lparen = mod.find('(');
            const auto rparen = mod.rfind(')');
            if (lparen == std::string::npos || rparen == std::string::npos || rparen <= lparen) {
                cm.isFilter = false;
                modifiers.push_back(std::move(cm));
                continue;
            }
            const std::string inner = mod.substr(lparen + 1, rparen - lparen - 1);
            std::vector<std::string> parts;
            {
                int depth = 0;
                std::size_t start = 0;
                for (std::size_t i = 0; i <= inner.size(); ++i) {
                    if (i < inner.size() && inner[i] == '(') ++depth;
                    else if (i < inner.size() && inner[i] == ')') --depth;
                    else if (i == inner.size() || (inner[i] == ',' && depth == 0)) {
                        parts.push_back(trimFilterSpaces(std::string_view(inner).substr(start, i - start)));
                        start = i + 1;
                    }
                }
            }
            if (parts.size() < 2) {
                cm.isFilter = false;
                modifiers.push_back(std::move(cm));
                continue;
            }
            try {
                const long long parsedIdx = std::stoll(parts[0]);
                if (parsedIdx < 1) {
                    cm.isFilter = false;
                    modifiers.push_back(std::move(cm));
                    continue;
                }
                cm.slotIdx = static_cast<std::size_t>(parsedIdx - 1);
            } catch (...) {
                cm.isFilter = false;
                modifiers.push_back(std::move(cm));
                continue;
            }
            cm.tokens.reserve(parts.size() - 1);
            for (std::size_t pi = 1; pi < parts.size(); ++pi) {
                cm.tokens.push_back(parseFilterTokenOnce(parts[pi]));
            }
            if (cm.isProduct) hasAnyProductFilters = true;
            modifiers.push_back(std::move(cm));
        }

        // Precompile compartment transport specs
        if (!model.getCompartments().empty()) {
            std::unordered_map<std::string, int> compDims;
            std::unordered_map<std::string, std::string> compParents;
            std::unordered_map<std::string, std::string> compInside;
            for (const auto& c : model.getCompartments()) {
                compDims[c.getName()] = c.getDimension();
                if (!c.getParent().empty()) {
                    compParents[c.getName()] = c.getParent();
                    if (compInside.find(c.getParent()) == compInside.end()) {
                        compInside[c.getParent()] = c.getName();
                    }
                }
            }
            auto getOutside = [&](const std::string& comp) -> std::string {
                auto it = compParents.find(comp);
                return it != compParents.end() ? it->second : std::string();
            };
            auto getInside = [&](const std::string& comp) -> std::string {
                auto it = compInside.find(comp);
                return it != compInside.end() ? it->second : std::string();
            };
            auto separatedByVolumeLocal = [&](const std::string& c1, const std::string& c2) -> int {
                auto d1 = compDims.find(c1);
                auto d2 = compDims.find(c2);
                if (d1 == compDims.end() || d2 == compDims.end()) return 0;
                if (d1->second != 2 || d2->second != 2) return 0;
                const std::string out1 = getOutside(c1);
                const std::string out2 = getOutside(c2);
                if (!out1.empty() && !out2.empty() && out1 == out2 &&
                    !getInside(c1).empty() && !getInside(c2).empty()) {
                    return -1;
                }
                if (!out2.empty()) {
                    const std::string out2Out = getOutside(out2);
                    if (!out2Out.empty() && out2Out == c1 &&
                        !getInside(c2).empty() && !out1.empty()) {
                        return 1;
                    }
                }
                if (!out1.empty()) {
                    const std::string out1Out = getOutside(out1);
                    if (!out1Out.empty() && out1Out == c2 &&
                        !getInside(c1).empty() && !out2.empty()) {
                        return 1;
                    }
                }
                return 0;
            };

            const auto& molMappings = rule.getMoleculeMappings();
            for (std::size_t rpi = 0; rpi < nReactants; ++rpi) {
                if (!rPats[rpi].isCompartmentPrefix()) continue;
                const std::string& compR = rPats[rpi].getCompartment();
                if (compR.empty()) continue;
                const std::size_t rMolCount = countMolecules(rPats[rpi].getGraph());
                if (rMolCount == 0) continue;
                std::set<std::size_t> mappedProdPatterns;
                std::size_t mappedRMols = 0;
                for (const auto& [pRef, rRef] : molMappings) {
                    if (rRef.patternIndex == rpi) {
                        mappedProdPatterns.insert(pRef.patternIndex);
                        ++mappedRMols;
                    }
                }
                if (mappedRMols != rMolCount || mappedProdPatterns.size() != 1) continue;
                const std::size_t ppi = *mappedProdPatterns.begin();
                if (ppi >= nProducts || !pPats[ppi].isCompartmentPrefix()) continue;
                if (countMolecules(pPats[ppi].getGraph()) != rMolCount) continue;
                const std::string& compP = pPats[ppi].getCompartment();
                if (compP.empty() || compP == compR) continue;
                auto dR = compDims.find(compR);
                auto dP = compDims.find(compP);
                if (dR == compDims.end() || dP == compDims.end() || dR->second != dP->second) continue;

                PrefixTransportSpec pts;
                pts.rpi = rpi;
                pts.compMap[compR] = compP;
                if (dR->second == 2) {
                    const int cytosis = separatedByVolumeLocal(compR, compP);
                    if (cytosis == 0) {
                        pts.invalidCytosis = true;
                    } else {
                        std::string outsideR = getOutside(compR);
                        std::string insideR = getInside(compR);
                        std::string outsideP = getOutside(compP);
                        std::string insideP = getInside(compP);
                        if (cytosis == 1) std::swap(insideP, outsideP);
                        if (!outsideR.empty() && !outsideP.empty()) pts.compMap[outsideR] = outsideP;
                        if (!insideR.empty() && !insideP.empty()) pts.compMap[insideR] = insideP;
                    }
                }
                prefixTransports.push_back(std::move(pts));
            }
            for (const auto& [pRef, rRef] : molMappings) {
                if (pRef.patternIndex >= nProducts || rRef.patternIndex >= nReactants) continue;
                BNGcore::Node* pMol = resolvePatternMoleculeNode(pPats[pRef.patternIndex], pRef.moleculeIndex);
                BNGcore::Node* rMol = resolvePatternMoleculeNode(rPats[rRef.patternIndex], rRef.moleculeIndex);
                if (!pMol || !rMol) continue;
                const std::string& pComp = pMol->get_compartment();
                const std::string& rComp = rMol->get_compartment();
                if (pComp.empty() || pComp == rComp) continue;
                suffixTransports.push_back({rRef.patternIndex, rMol, pComp});
            }
            hasCompTransport = !prefixTransports.empty() || !suffixTransports.empty();
        }

        reactantScopePrefixes.resize(rule.getReactants().size());
        for (std::size_t i = 0; i < rule.getReactants().size(); ++i) {
            reactantScopePrefixes[i] = extractLeadingScopePrefix(rule.getReactants()[i]);
        }
        productScopePrefixes.resize(rule.getProducts().size());
        for (std::size_t i = 0; i < rule.getProducts().size(); ++i) {
            productScopePrefixes[i] = extractLeadingScopePrefix(rule.getProducts()[i]);
        }
        defaultChildName = rule.getRuleName() + "_v1";
        std::string::size_type revPos;
        while ((revPos = defaultChildName.find("(reverse)")) != std::string::npos) {
            defaultChildName.replace(revPos, 9, "_rev");
        }
        if (nProducts > 1) {
            prodPatMolTypes.resize(nProducts);
            for (std::size_t pi = 0; pi < nProducts; ++pi) {
                for (auto node = pPats[pi].getGraph().begin(); node != pPats[pi].getGraph().end(); ++node) {
                    if (isMoleculeNode(**node)) prodPatMolTypes[pi].push_back((*node)->get_type().get_type_name());
                }
                std::sort(prodPatMolTypes[pi].begin(), prodPatMolTypes[pi].end());
            }
        }
    }
};

struct RestrictedDraft {
    std::vector<SpeciesGraph> reactants;
    std::vector<SpeciesGraph> products;
    std::vector<std::string> filteredModifiers;
};

bool buildRestrictedDraft(
    const ReactionRule& rule,
    const CompiledRuleCtx& ctx,
    const std::vector<ReactionRule::EmbeddingResult>& ruleInstance,
    const Model& model,
    const RefineRuleParams& params,
    RestrictedDraft& outDraft);

std::unique_ptr<ReactionRule> finalizeRestrictedDraft(
    const ReactionRule& rule,
    const CompiledRuleCtx& ctx,
    RestrictedDraft&& draft,
    const RefineRuleParams& params,
    const std::string* overrideName = nullptr,
    std::vector<Expression>* overrideRates = nullptr);

// Analytically determine childScale for pure 1-node population reactant child rules
// OR mixed (1-mol distinct-site particle + distinct 1-node pop) non-deleting rules.
// Returns >0.0 when exact analytic value (and childWholeDelMask == 0 for self slots) is guaranteed.
double tryAnalyticPopChildScale(const RestrictedDraft& draft,
                                const CompiledRuleCtx& ctx,
                                const std::vector<ReactionRule::EmbeddingResult>& ruleInstance) {
    const std::size_t nR = draft.reactants.size();
    if (nR == 0 || nR > 2) return 0.0;
    if (nR == 1) {
        if (ruleInstance.size() >= 1 &&
            ruleInstance[0].speciesIndex != static_cast<std::size_t>(-1) &&
            isSimplePopGraph(draft.reactants[0])) {
            return 1.0;
        }
        if (ruleInstance.size() >= 1 &&
            ruleInstance[0].speciesIndex == static_cast<std::size_t>(-1) &&
            !ctx.hasAnyDeleteMolOp && !ctx.pureDegrad && ctx.nProducts > 0 &&
            !ctx.deletesSpecies[0] && ctx.selfIsSingleMolDistinctSites[0]) {
            return 1.0;
        }
        return 0.0;
    }
    // nR == 2
    if (ruleInstance.size() < 2) return 0.0;
    const bool pop0 = (ruleInstance[0].speciesIndex != static_cast<std::size_t>(-1)) &&
                      isSimplePopGraph(draft.reactants[0]);
    const bool pop1 = (ruleInstance[1].speciesIndex != static_cast<std::size_t>(-1)) &&
                      isSimplePopGraph(draft.reactants[1]);
    if (pop0 && pop1) {
        const BNGcore::Node* m0 = *draft.reactants[0].getGraph().begin();
        const BNGcore::Node* m1 = *draft.reactants[1].getGraph().begin();
        const std::string& n0 = m0->get_type().get_type_name();
        const std::string& n1 = m1->get_type().get_type_name();
        if (n0 != n1 || draft.reactants[0].getCompartment() != draft.reactants[1].getCompartment()) {
            return 1.0;
        }
        for (const auto& prod : draft.products) {
            for (auto it = prod.getGraph().begin(); it != prod.getGraph().end(); ++it) {
                if (isMoleculeNode(**it) && (*it)->get_type().get_type_name() == n0) {
                    return 0.0;
                }
            }
        }
        return 0.5;
    }
    // Mixed: one 1-node pop + one self-embedded single-molecule distinct-site pattern
    // on a non-deleting rule (e.g. A(a) + B0_pop() -> A(a!1).B(...) where A is kept in product).
    if ((pop0 ^ pop1) && !ctx.hasAnyDeleteMolOp && !ctx.pureDegrad && ctx.nProducts > 0) {
        const std::size_t popSlot = pop0 ? 0 : 1;
        const std::size_t selfSlot = pop0 ? 1 : 0;
        if (ruleInstance[selfSlot].speciesIndex == static_cast<std::size_t>(-1) &&
            !ctx.deletesSpecies[selfSlot] &&
            ctx.selfIsSingleMolDistinctSites[selfSlot]) {
            const BNGcore::Node* pm = *draft.reactants[popSlot].getGraph().begin();
            if (pm->get_type().get_type_name() != ctx.selfSingleMolTypeName[selfSlot]) {
                return 1.0;
            }
        }
    }
    return 0.0;
}

} // namespace

// ---- factorial ----
// Perl lines 756-761
double factorial(int n) {
    if (n <= 1) return 1.0;
    if (n > 170) return std::numeric_limits<double>::infinity();
    double result = 1.0;
    for (int i = 2; i <= n; ++i) {
        result *= static_cast<double>(i);
    }
    return result;
}


// ---- expandRule ----
// Faithful port of RefineRule.pm::expandRule (lines 295-425)
ExpandRuleResult expandRule(
    const ReactionRule& rule,
    const std::vector<SpeciesGraph>& sgList,
    const Model& model,
    Model& hybridModel,
    const RefineRuleParams& params)
{
    ExpandRuleResult result;

    // BNG2 refines the two directions of a reversible rule separately: the
    // reverse rule's reactant is the forward product, whose population
    // substitutions and embeddings differ from the forward reactants'.  A
    // child left bidirectional would reverse once per forward child, so a
    // complex matched by two forward children dissociated at twice the rate.
    // Children of the reverse direction are named _reverse_<rule>_v<n>.
    // Bidirectional Arrhenius rules carry one rate expression Arrhenius(phi, Ea0)
    // that encodes both forward (phi, +W) and reverse (1 - phi, -W).
    const bool singleArrheniusBidir =
        rule.isBidirectional() && rule.getRates().size() == 1 &&
        rule.getRates()[0].kind() == ExpressionKind::Function &&
        rule.getRates()[0].args().size() >= 2 && [&]() {
            std::string fn = rule.getRates()[0].name();
            std::transform(fn.begin(), fn.end(), fn.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return fn == "arrhenius";
        }();
    if (rule.isBidirectional() && (rule.getRates().size() == 2 || singleArrheniusBidir)) {
        std::vector<std::string> reverseModifiers;
        reverseModifiers.reserve(rule.getModifiers().size());
        for (const auto& mod : rule.getModifiers()) {
            std::string lowerMod = mod;
            std::transform(lowerMod.begin(), lowerMod.end(), lowerMod.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lowerMod == "matchonce") {
                // Forward reactant MatchOnce never leaks onto the reverse
                // direction; product-side {MatchOnce} travels on productPatterns.
                continue;
            }
            std::string transformed = mod;
            if (mod.find("exclude_reactants") == 0) {
                transformed.replace(0, 17, "exclude_products");
            } else if (mod.find("include_reactants") == 0) {
                transformed.replace(0, 17, "include_products");
            } else if (mod.find("exclude_products") == 0) {
                transformed.replace(0, 16, "exclude_reactants");
            } else if (mod.find("include_products") == 0) {
                transformed.replace(0, 16, "include_reactants");
            }
            reverseModifiers.push_back(std::move(transformed));
        }
        const Expression forwardRate = rule.getRates()[0];
        const Expression reverseRate = singleArrheniusBidir
            ? Expression::function(
                  forwardRate.name(),
                  {Expression::binary("-", Expression::number(1.0), forwardRate.args()[0]),
                   forwardRate.args()[1]})
            : rule.getRates()[1];
        ReactionRule forward(rule.getRuleName(), rule.getLabel(), rule.getReactants(),
                             rule.getProducts(), {forwardRate}, rule.getModifiers(),
                             false, rule.getReactantPatterns(), rule.getProductPatterns());
        ReactionRule reverse("_reverse_" + rule.getRuleName(), "_reverse_" + rule.getLabel(),
                             rule.getProducts(), rule.getReactants(), {reverseRate},
                             std::move(reverseModifiers), false, rule.getProductPatterns(),
                             rule.getReactantPatterns());
        forward.setHasScopePrefix(rule.hasScopePrefix());
        reverse.setHasScopePrefix(rule.hasScopePrefix());
        forward.setAbsoluteFlux(rule.isAbsoluteFlux());
        reverse.setAbsoluteFlux(rule.isAbsoluteFlux());
        if (rule.getDelayExpression()) {
            forward.setDelay(*rule.getDelayExpression(), rule.isNonConsuming());
            reverse.setDelay(*rule.getDelayExpression(), rule.isNonConsuming());
        }
        if (rule.hasDrivingWork()) {
            forward.setDrivingWorkExpression(rule.drivingWorkExpression());
            reverse.setDrivingWorkExpression(Expression::unary("-", rule.drivingWorkExpression()));
        }
        for (auto* direction : {&forward, &reverse}) {
            auto expanded = expandRule(*direction, sgList, model, hybridModel, params);
            if (!expanded.error.empty()) {
                result.error = expanded.error;
                return result;
            }
            for (auto& child : expanded.childRules) {
                result.childRules.push_back(std::move(child));
            }
        }
        return result;
    }

    const auto& reactantPatterns = rule.getReactantPatterns();
    const std::size_t nReactants = reactantPatterns.size();

    // Rmatches[ipatt] = list of embedding results for pattern ipatt
    std::vector<std::vector<ReactionRule::EmbeddingResult>> rmatches(nReactants);
    // Parallel orbit weight: product of exact Aut(sg)-orbit multiplicity and matchOnceWeight.
    std::vector<std::vector<double>> rmatchWeights(nReactants);

    // Build or reuse shared population/sgList index
    RefineRulePopulationIndex localSgIndex;
    const RefineRulePopulationIndex* sgIndexPtr = nullptr;
    if (params.populationIndex != nullptr && params.populationIndex->sourcePtr == &sgList) {
        sgIndexPtr = params.populationIndex;
    } else if (sgList.size() > 2) {
        localSgIndex.build(sgList);
        sgIndexPtr = &localSgIndex;
    }

    RefineRuleParams effectiveParams = params;
    RefineRulePopulationIndex localPopIndex;
    if (effectiveParams.populationParticleGraphs != nullptr &&
        effectiveParams.populationIndex == nullptr) {
        if (sgIndexPtr != nullptr && sgIndexPtr->sourcePtr == effectiveParams.populationParticleGraphs) {
            effectiveParams.populationIndex = sgIndexPtr;
        } else if (effectiveParams.populationParticleGraphs->size() > 2) {
            localPopIndex.build(*effectiveParams.populationParticleGraphs);
            effectiveParams.populationIndex = &localPopIndex;
        }
    }

    // Lazily cached exact automorphisms (reusing shared index cache across all rules!)
    const bool canQuotientOrbits =
        effectiveParams.populationParticleGraphs == &sgList &&
        effectiveParams.populationGraphs != nullptr;
    std::vector<std::uint8_t> localAutsComputed;
    std::vector<std::vector<BNGcore::Map>> localSgAuts;
    auto getSgAuts = [&](std::size_t si) -> const std::vector<BNGcore::Map>& {
        if (sgIndexPtr != nullptr) {
            return sgIndexPtr->getAuts(si, sgList);
        }
        if (localAutsComputed.empty()) {
            localAutsComputed.assign(sgList.size(), 0);
            localSgAuts.resize(sgList.size());
        }
        if (!localAutsComputed[si]) {
            localSgAuts[si] = findExactAutomorphismsBounded(
                sgList[si].getGraph(), sgList[si].getCompartment(), 128);
            localAutsComputed[si] = 1;
        }
        return localSgAuts[si];
    };

    // --- For each reactant pattern, find all embeddings (Perl lines 328-377) ---
    for (std::size_t ipatt = 0; ipatt < nReactants; ++ipatt) {
        const auto& patt = reactantPatterns[ipatt];
        const auto pattMolCounts = computeMolCountEntries(patt.getGraph());
        const std::size_t pattNodeCount = patt.getGraph().size();
        std::vector<BNGcore::Node*> patNodes;
        patNodes.reserve(pattNodeCount);
        for (auto nit = patt.getGraph().begin(); nit != patt.getGraph().end(); ++nit) {
            patNodes.push_back(*nit);
        }

        if (effectiveParams.safe) {
            if (!patt.getGraph().empty()) {
                ReactionRule::EmbeddingResult selfEmbed;
                selfEmbed.speciesIndex = static_cast<std::size_t>(-1);
                selfEmbed.multiplicity = 1;
                rmatches[ipatt].push_back(std::move(selfEmbed));
                rmatchWeights[ipatt].push_back(1.0);
            }
        } else {
            bool isIsomorph = false;
            if (sgIndexPtr != nullptr) {
                const std::uint64_t ph = structuralGraphHash64(patt.getGraph());
                auto hIt = sgIndexPtr->byStructHash.find(ph);
                if (hIt != sgIndexPtr->byStructHash.end()) {
                    for (std::size_t si : hIt->second) {
                        if (arePatternsExactlyIsomorphic(patt, sgList[si])) {
                            isIsomorph = true;
                            break;
                        }
                    }
                }
            } else {
                for (const auto& sg : sgList) {
                    if (arePatternsExactlyIsomorphic(patt, sg)) {
                        isIsomorph = true;
                        break;
                    }
                }
            }
            if (!isIsomorph && !patt.getGraph().empty()) {
                ReactionRule::EmbeddingResult selfEmbed;
                selfEmbed.speciesIndex = static_cast<std::size_t>(-1);
                selfEmbed.multiplicity = 1;
                rmatches[ipatt].push_back(std::move(selfEmbed));
                rmatchWeights[ipatt].push_back(1.0);
            }
        }

        // Find all embeddings via inverted molecule-type posting index
        const std::vector<std::size_t>* candList = nullptr;
        static const std::vector<std::size_t> kEmptyCands;
        if (sgIndexPtr != nullptr && !pattMolCounts.empty()) {
            for (const auto& mc : pattMolCounts) {
                auto it = sgIndexPtr->byMolType.find(mc.name);
                if (it == sgIndexPtr->byMolType.end()) {
                    candList = &kEmptyCands;
                    break;
                }
                if (!candList || it->second.size() < candList->size()) {
                    candList = &it->second;
                }
            }
        }
        const std::size_t nCands = candList ? candList->size() : sgList.size();
        for (std::size_t ci = 0; ci < nCands; ++ci) {
            const std::size_t si = candList ? (*candList)[ci] : ci;
            if (sgIndexPtr != nullptr) {
                if (pattNodeCount > sgIndexPtr->nodeCounts[si]) continue;
                if (!molCountsSubsetOf(pattMolCounts, sgIndexPtr->molCounts[si])) continue;
            }
            if (patt.isCompartmentPrefix() &&
                !patt.getCompartment().empty() &&
                patt.getCompartment() != sgList[si].getCompartment()) {
                continue;
            }
            const bool patMatchOnce = rule.isReactantMatchOnce(ipatt);
            auto countedMaps = rule.filterIdenticalByReactionCenterWithCounts(
                ipatt, findAllMaps(patt.getGraph(), sgList[si].getGraph()));
            if (countedMaps.empty()) continue;
            std::size_t totalMult = 0;
            for (const auto& entry : countedMaps) {
                totalMult += entry.second;
            }

            if (canQuotientOrbits && si < effectiveParams.populationGraphs->size() &&
                countedMaps.size() > 1) {
                const auto& auts = getSgAuts(si);
                if (auts.size() > 1) {
                    const std::size_t baseIdx = rmatches[ipatt].size();
                    for (auto& [m, mult] : countedMaps) {
                        const double w = (patMatchOnce && totalMult > 1)
                            ? (static_cast<double>(mult) / static_cast<double>(totalMult))
                            : 1.0;
                        bool collapsed = false;
                        for (std::size_t repIdx = baseIdx; repIdx < rmatches[ipatt].size(); ++repIdx) {
                            const auto& repMap = rmatches[ipatt][repIdx].map;
                            for (const auto& sigma : auts) {
                                bool sameOrbit = true;
                                for (BNGcore::Node* pn : patNodes) {
                                    BNGcore::Node* a = repMap.mapf(pn);
                                    BNGcore::Node* b = m.mapf(pn);
                                    if (!a || sigma.mapf(a) != b) {
                                        sameOrbit = false;
                                        break;
                                    }
                                }
                                if (sameOrbit) {
                                    rmatchWeights[ipatt][repIdx] += w;
                                    collapsed = true;
                                    break;
                                }
                            }
                            if (collapsed) break;
                        }
                        if (!collapsed) {
                            ReactionRule::EmbeddingResult embed;
                            embed.speciesIndex = si;
                            embed.map = std::move(m);
                            embed.multiplicity = mult;
                            embed.matchOnceWeight = w;
                            rmatches[ipatt].push_back(std::move(embed));
                            rmatchWeights[ipatt].push_back(w);
                        }
                    }
                    continue;
                }
            }

            for (auto& [m, mult] : countedMaps) {
                const double w = (patMatchOnce && totalMult > 1)
                    ? (static_cast<double>(mult) / static_cast<double>(totalMult))
                    : 1.0;
                ReactionRule::EmbeddingResult embed;
                embed.speciesIndex = si;
                embed.map = std::move(m);
                embed.multiplicity = mult;
                embed.matchOnceWeight = w;
                rmatches[ipatt].push_back(std::move(embed));
                rmatchWeights[ipatt].push_back(w);
            }
        }

        if (effectiveParams.verbose) {
            std::size_t total = rmatches[ipatt].size();
            std::cerr << effectiveParams.indent << "  ..found " << total
                      << " match" << (total == 1 ? "" : "es")
                      << " to reactant pattern " << (ipatt + 1) << "\n";
        }
    }

    // --- Single-pass Cartesian product: intrusive hash-bucket dedup & stat-factor accumulation ---
    struct ChildEntry {
        std::size_t idx = 0;
        double childScale = 1.0;
        std::uint64_t childWholeDelMask = 0;
        double factor = 0.0;
        bool deferred = false;
        RestrictedDraft deferredDraft;
        std::string exactStringID;
        ChildEntry* nextInBucket = nullptr;
    };
    std::deque<ChildEntry> childEntries;
    std::unordered_map<std::uint64_t, ChildEntry*> draftBuckets;
    std::vector<std::unique_ptr<ReactionRule>> builtChildren;

    const bool ruleIsTotalRate = std::any_of(
        rule.getModifiers().begin(), rule.getModifiers().end(),
        [](const std::string& mod) {
            std::string lower = mod;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return lower == "totalrate";
        });
    const bool skipScaling = ruleIsTotalRate || rule.isAbsoluteFlux();
    const double parentScale = skipScaling ? 1.0 : ruleSymmetryFactorForRefinement(rule);
    std::vector<bool> parentWholeDel(nReactants, false);
    std::vector<bool> patMatchOnceFlags(nReactants, false);
    std::vector<std::size_t> selfRxnCenterMult(nReactants, 0); // lazily computed
    for (std::size_t i = 0; i < nReactants; ++i) {
        parentWholeDel[i] = rule.deletesWholeReactantPattern(i);
        patMatchOnceFlags[i] = rule.isReactantMatchOnce(i);
    }
    auto getSelfRxnCenterMult = [&](std::size_t i) -> std::size_t {
        if (selfRxnCenterMult[i] != 0) return selfRxnCenterMult[i];
        std::size_t m = 1;
        if (!parentWholeDel[i] && !patMatchOnceFlags[i]) {
            BNGcore::PatternGraph copyGraph;
            (void)cloneGraphInto(reactantPatterns[i].getGraph(), copyGraph);
            const auto distinctSelf = rule.filterIdenticalByReactionCenter(
                i, findAllMaps(reactantPatterns[i].getGraph(), copyGraph));
            if (!distinctSelf.empty()) m = distinctSelf.size();
        }
        selfRxnCenterMult[i] = m;
        return m;
    };

    std::vector<std::size_t> indices(nReactants, 0);
    bool hasEmpty = false;
    for (std::size_t i = 0; i < nReactants; ++i) {
        if (rmatches[i].empty()) {
            hasEmpty = true;
            break;
        }
    }

    const CompiledRuleCtx ctx(rule, model);

    // Pre-filter concrete population rmatches against include_reactants/exclude_reactants
    // before forming the Cartesian product.
    for (const auto& cm : ctx.modifiers) {
        if (!cm.isFilter || cm.isProduct || cm.slotIdx >= nReactants) continue;
        auto& slotMatches = rmatches[cm.slotIdx];
        auto& slotWeights = rmatchWeights[cm.slotIdx];
        if (slotMatches.empty()) continue;
        std::unordered_map<std::size_t, bool> spPassCache;
        std::size_t writePos = 0;
        for (std::size_t readPos = 0; readPos < slotMatches.size(); ++readPos) {
            const auto spIdx = slotMatches[readPos].speciesIndex;
            bool passes = true;
            if (spIdx != static_cast<std::size_t>(-1)) {
                auto cIt = spPassCache.find(spIdx);
                if (cIt != spPassCache.end()) {
                    passes = cIt->second;
                } else {
                    const SpeciesGraph& sg = (params.populationParticleGraphs &&
                                              spIdx < params.populationParticleGraphs->size())
                        ? (*params.populationParticleGraphs)[spIdx]
                        : sgList[spIdx];
                    bool anyMatched = false;
                    for (const auto& tok : cm.tokens) {
                        if (parsedFilterTokenMatchesSpecies(tok, sg)) {
                            anyMatched = true;
                            break;
                        }
                    }
                    passes = cm.isInclude ? anyMatched : !anyMatched;
                    spPassCache.emplace(spIdx, passes);
                }
            }
            if (passes) {
                if (writePos != readPos) {
                    slotMatches[writePos] = std::move(slotMatches[readPos]);
                    slotWeights[writePos] = slotWeights[readPos];
                }
                ++writePos;
            }
        }
        slotMatches.erase(slotMatches.begin() + static_cast<std::ptrdiff_t>(writePos), slotMatches.end());
        slotWeights.erase(slotWeights.begin() + static_cast<std::ptrdiff_t>(writePos), slotWeights.end());
    }

    // Precompute effective compartment for each rmatch for fast interacting-set pre-check
    std::vector<std::vector<std::string>> rmatchComps(nReactants);
    if (nReactants > 1 && !model.getCompartments().empty()) {
        std::vector<std::string> popComps;
        if (params.populationParticleGraphs) {
            popComps.resize(params.populationParticleGraphs->size());
            for (std::size_t pi = 0; pi < params.populationParticleGraphs->size(); ++pi) {
                std::string c = (*params.populationParticleGraphs)[pi].getCompartment();
                if (c.empty()) c = (*params.populationParticleGraphs)[pi].inferCompartment(model.getCompartments());
                popComps[pi] = std::move(c);
            }
        }
        for (std::size_t i = 0; i < nReactants; ++i) {
            rmatchComps[i].reserve(rmatches[i].size());
            for (const auto& emb : rmatches[i]) {
                if (emb.speciesIndex == static_cast<std::size_t>(-1)) {
                    rmatchComps[i].push_back(ctx.selfCompartments[i]);
                } else if (emb.speciesIndex < popComps.size()) {
                    rmatchComps[i].push_back(popComps[emb.speciesIndex]);
                } else {
                    rmatchComps[i].emplace_back();
                }
            }
        }
    }

    if (nReactants == 0) {
        RestrictedDraft draft;
        if (buildRestrictedDraft(rule, ctx, {}, model, effectiveParams, draft)) {
            auto childRule = finalizeRestrictedDraft(rule, ctx, std::move(draft), effectiveParams);
            if (childRule) builtChildren.push_back(std::move(childRule));
        }
    } else if (!hasEmpty) {
        for (std::size_t i = 0; i < nReactants; ++i) {
            if (rmatches[i].empty()) { hasEmpty = true; break; }
        }
    }
    if (nReactants > 0 && !hasEmpty) {
        std::vector<ReactionRule::EmbeddingResult> ruleInstance(nReactants);
        std::vector<std::string> tupleComps;
        tupleComps.reserve(nReactants);
        const bool checkInteracting = (nReactants > 1 && !model.getCompartments().empty());
        const std::size_t nProdPats = rule.getProductPatterns().size();
        RestrictedDraft draft;

        auto insertNewChild = [&](ChildEntry*& bucketHead,
                                  const std::string* precomputedID) -> ChildEntry* {
            const double analyticScale = skipScaling
                ? 1.0
                : tryAnalyticPopChildScale(draft, ctx, ruleInstance);
            if (analyticScale > 0.0) {
                childEntries.emplace_back();
                ChildEntry& ne = childEntries.back();
                ne.idx = builtChildren.size();
                ne.childScale = analyticScale;
                ne.deferred = true;
                ne.deferredDraft = std::move(draft);
                if (precomputedID) ne.exactStringID = *precomputedID;
                ne.nextInBucket = bucketHead;
                bucketHead = &ne;
                builtChildren.push_back(nullptr);
                return &ne;
            }
            auto childRule = finalizeRestrictedDraft(
                rule, ctx, std::move(draft), effectiveParams);
            if (!childRule) return nullptr;
            childEntries.emplace_back();
            ChildEntry& ne = childEntries.back();
            ne.idx = builtChildren.size();
            if (precomputedID) ne.exactStringID = *precomputedID;
            if (!skipScaling) {
                ne.childScale = ruleSymmetryFactorForRefinement(*childRule);
                if (!std::isfinite(ne.childScale) || !(ne.childScale > 0.0)) {
                    throw std::runtime_error(
                        "RefineRule: non-positive or non-finite child symmetry scale for rule '" +
                        rule.getRuleName() + "'");
                }
                for (std::size_t i = 0; i < nReactants && i < 64; ++i) {
                    if (childRule->deletesWholeReactantPattern(i)) {
                        ne.childWholeDelMask |= (std::uint64_t{1} << i);
                    }
                }
            }
            ne.nextInBucket = bucketHead;
            bucketHead = &ne;
            builtChildren.push_back(std::move(childRule));
            return &ne;
        };

        bool done = false;
        while (!done) {
            bool compsOk = true;
            if (checkInteracting) {
                tupleComps.clear();
                for (std::size_t i = 0; i < nReactants; ++i) {
                    const auto& c = rmatchComps[i][indices[i]];
                    if (!c.empty()) tupleComps.push_back(c);
                }
                if (tupleComps.size() > 1 && !compartmentsFormInteractingSet(tupleComps)) {
                    compsOk = false;
                }
            }

            if (compsOk) {
                for (std::size_t i = 0; i < nReactants; ++i) {
                    ruleInstance[i] = rmatches[i][indices[i]];
                }

                if (buildRestrictedDraft(rule, ctx, ruleInstance, model, effectiveParams, draft)) {
                    const std::uint64_t h64 = draftFastHash64(
                        draft.reactants, draft.products, nProdPats);

                    ChildEntry*& bucketHead = draftBuckets[h64];
                    ChildEntry* entry = nullptr;
                    if (bucketHead != nullptr) {
                        const std::string candID = buildStringID(
                            draft.reactants, draft.products, nProdPats);
                        for (ChildEntry* existing = bucketHead; existing != nullptr;
                             existing = existing->nextInBucket) {
                            if (existing->exactStringID.empty()) {
                                if (existing->deferred) {
                                    existing->exactStringID = buildStringID(
                                        existing->deferredDraft.reactants,
                                        existing->deferredDraft.products,
                                        nProdPats);
                                } else {
                                    existing->exactStringID = buildStringID(
                                        builtChildren[existing->idx]->getReactantPatterns(),
                                        builtChildren[existing->idx]->getProductPatterns(),
                                        nProdPats);
                                }
                            }
                            if (existing->exactStringID == candID) {
                                entry = existing;
                                break;
                            }
                        }
                        if (!entry) {
                            entry = insertNewChild(bucketHead, &candID);
                        }
                    } else {
                        entry = insertNewChild(bucketHead, nullptr);
                    }

                    if (entry) {
                        if (skipScaling) {
                            entry->factor = 1.0;
                        } else {
                            double selfWholeDelCorrection = 1.0;
                            double tupleWeight = 1.0;
                            for (std::size_t i = 0; i < nReactants; ++i) {
                                tupleWeight *= rmatchWeights[i][indices[i]];
                                if (!patMatchOnceFlags[i] &&
                                    ruleInstance[i].speciesIndex == static_cast<std::size_t>(-1) &&
                                    !parentWholeDel[i]) {
                                    const bool childDel = (i < 64)
                                        ? ((entry->childWholeDelMask & (std::uint64_t{1} << i)) != 0)
                                        : builtChildren[entry->idx]->deletesWholeReactantPattern(i);
                                    if (childDel) {
                                        selfWholeDelCorrection *= static_cast<double>(getSelfRxnCenterMult(i));
                                    }
                                }
                            }
                            entry->factor += (parentScale / entry->childScale) * selfWholeDelCorrection * tupleWeight;
                        }
                    }
                }
            }

            std::size_t carry = nReactants;
            while (carry > 0) {
                --carry;
                ++indices[carry];
                if (indices[carry] < rmatches[carry].size()) break;
                indices[carry] = 0;
                if (carry == 0) done = true;
            }
        }
    }

    const std::string baseRuleName = [&]() {
        std::string bn = hybridRuleBaseName(rule);
        std::size_t reversePos = 0;
        while ((reversePos = bn.find("(reverse)", reversePos)) != std::string::npos) {
            bn.replace(reversePos, 9, "_rev");
            reversePos += 4;
        }
        return bn;
    }();

    std::unordered_set<std::string> takenNames;
    bool takenNamesBuilt = false;
    std::unordered_map<std::string, int> nextSuffixByBase;
    auto isHoistedNameTaken = [&](const std::string& candidate) -> bool {
        if (!takenNamesBuilt) {
            for (const auto& obs : model.getObservables()) takenNames.insert(obs.getName());
            for (const auto& obs : hybridModel.getObservables()) takenNames.insert(obs.getName());
            for (const auto& fn : model.getFunctions()) takenNames.insert(fn.getName());
            for (const auto& fn : hybridModel.getFunctions()) takenNames.insert(fn.getName());
            takenNamesBuilt = true;
        }
        return hybridModel.getParameters().contains(candidate) ||
               model.getParameters().contains(candidate) ||
               takenNames.count(candidate) != 0;
    };

    auto allocateHoistedName = [&](const std::string& baseParamName) -> std::string {
        int& suffix = nextSuffixByBase[baseParamName];
        if (suffix < 1) suffix = 1;
        std::string newParamName;
        for (;; ++suffix) {
            newParamName = baseParamName + "_" + std::to_string(suffix);
            if (!isHoistedNameTaken(newParamName)) {
                ++suffix;
                return newParamName;
            }
        }
    };

    auto computeScaledRates = [&](const std::vector<Expression>& rates, double factor) -> std::vector<Expression> {
        const Expression factorExpr = Expression::number(factor);
        const Expression origExpr = rates[0];
        auto hoistScaledParameter = [&](const Expression& baseExpr) -> Expression {
            const Expression scaled = Expression::binary("*", factorExpr, baseExpr);
            if (!expressionCanBeParameter(baseExpr, model)) {
                return scaled;
            }
            const std::string rawParamName = baseExpr.toString();
            const std::string baseParamName =
                isValidBnglIdentifier(rawParamName) ? rawParamName : "_rateLaw";
            std::string newParamName = allocateHoistedName(baseParamName);
            hybridModel.addParameter(Parameter(newParamName, scaled));
            return Expression::identifier(newParamName);
        };

        std::vector<Expression> newRates;
        newRates.reserve(rates.size());
        std::string origFnLower;
        if (origExpr.kind() == ExpressionKind::Function) {
            origFnLower = origExpr.name();
            std::transform(origFnLower.begin(), origFnLower.end(), origFnLower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        }
        if ((origFnLower == "sat" || origFnLower == "mm" || origFnLower == "hill") &&
            !origExpr.args().empty()) {
            std::vector<Expression> scaledArgs = origExpr.args();
            scaledArgs[0] = hoistScaledParameter(scaledArgs[0]);
            newRates.push_back(Expression::function(origExpr.name(), std::move(scaledArgs)));
        } else if (origFnLower == "arrhenius" && origExpr.args().size() >= 2 &&
                   factor > 0.0) {
            std::vector<Expression> scaledArgs = origExpr.args();
            const Expression shiftedEa = Expression::binary(
                "-", scaledArgs[1], Expression::number(std::log(factor)));
            if (expressionCanBeParameter(scaledArgs[1], model)) {
                const std::string rawParamName = scaledArgs[1].toString();
                const std::string baseParamName =
                    isValidBnglIdentifier(rawParamName) ? rawParamName : "_rateLaw";
                std::string newParamName = allocateHoistedName(baseParamName);
                hybridModel.addParameter(Parameter(newParamName, shiftedEa));
                scaledArgs[1] = Expression::identifier(newParamName);
            } else {
                scaledArgs[1] = shiftedEa;
            }
            newRates.push_back(Expression::function(origExpr.name(), std::move(scaledArgs)));
        } else {
            newRates.push_back(hoistScaledParameter(origExpr));
        }
        for (std::size_t i = 1; i < rates.size(); ++i) {
            newRates.push_back(rates[i]);
        }
        return newRates;
    };

    if (nReactants == 0) {
        result.childRules.reserve(builtChildren.size());
        for (std::size_t i = 0; i < builtChildren.size(); ++i) {
            std::string name = baseRuleName + "_v" + std::to_string(i + 1);
            builtChildren[i]->setRuleName(name);
            builtChildren[i]->setLabel(name);
            result.childRules.push_back(std::move(*builtChildren[i]));
        }
        return result;
    }

    // Materialize deferred children (single ReactionRule ctor!) & apply final names/rates
    result.childRules.reserve(childEntries.size());
    for (ChildEntry& entryRef : childEntries) {
        ChildEntry* entry = &entryRef;
        const std::size_t idx = entry->idx;
        const double factor = entry->factor;
        if (!skipScaling && !std::isfinite(factor)) {
            throw std::runtime_error(
                "RefineRule: non-finite statistical factor for rule '" +
                rule.getRuleName() + "'");
        }
        const std::string name = baseRuleName + "_v" + std::to_string(idx + 1);
        const bool needsScale = !skipScaling && std::abs(factor - 1.0) > 1e-12 && !rule.getRates().empty();

        if (entry->deferred) {
            std::vector<Expression> scaledRates;
            std::vector<Expression>* ratePtr = nullptr;
            if (needsScale) {
                scaledRates = computeScaledRates(rule.getRates(), factor);
                ratePtr = &scaledRates;
            }
            auto childRule = finalizeRestrictedDraft(
                rule, ctx, std::move(entry->deferredDraft), effectiveParams, &name, ratePtr);
            if (childRule) {
                result.childRules.push_back(std::move(*childRule));
            }
        } else {
            auto& childRule = *builtChildren[idx];
            childRule.setRuleName(name);
            childRule.setLabel(name);
            if (needsScale && !childRule.getRates().empty()) {
                std::vector<Expression> newRates = computeScaledRates(childRule.getRates(), factor);
                ReactionRule refinedRule(
                    childRule.getRuleName(),
                    childRule.getLabel(),
                    childRule.getReactants(),
                    childRule.getProducts(),
                    std::move(newRates),
                    childRule.getModifiers(),
                    childRule.isBidirectional(),
                    childRule.getReactantPatterns(),
                    childRule.getProductPatterns());
                refinedRule.setHasScopePrefix(childRule.hasScopePrefix());
                refinedRule.setAbsoluteFlux(childRule.isAbsoluteFlux());
                if (childRule.getDelayExpression()) {
                    refinedRule.setDelay(*childRule.getDelayExpression(),
                                         childRule.isNonConsuming());
                }
                if (childRule.hasDrivingWork()) {
                    refinedRule.setDrivingWorkExpression(childRule.drivingWorkExpression());
                }
                result.childRules.push_back(std::move(refinedRule));
            } else {
                result.childRules.push_back(std::move(childRule));
            }
        }
    }

    return result;
}


namespace {

bool buildRestrictedDraft(
    const ReactionRule& rule,
    const CompiledRuleCtx& ctx,
    const std::vector<ReactionRule::EmbeddingResult>& ruleInstance,
    const Model& model,
    const RefineRuleParams& params,
    RestrictedDraft& outDraft)
{
    const auto& reactantPatterns = rule.getReactantPatterns();
    const auto& productPatterns = rule.getProductPatterns();
    const std::size_t nReactants = ctx.nReactants;
    const std::size_t nProducts = ctx.nProducts;

    // ---- Step 1: Copy target reactants (single-clone direct path for known population slots) ----
    std::vector<SpeciesGraph> reactants;
    std::vector<BNGcore::Map> matches;
    std::size_t directPopStack[4] = {
        static_cast<std::size_t>(-1), static_cast<std::size_t>(-1),
        static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)
    };
    const BNGcore::PatternGraph* directTargetStack[4] = {nullptr, nullptr, nullptr, nullptr};
    std::vector<std::size_t> directPopHeap;
    std::vector<const BNGcore::PatternGraph*> directTargetHeap;
    std::size_t* directPopSlot = directPopStack;
    const BNGcore::PatternGraph** directTargetGraph = directTargetStack;
    if (nReactants > 4) {
        directPopHeap.assign(nReactants, static_cast<std::size_t>(-1));
        directTargetHeap.assign(nReactants, nullptr);
        directPopSlot = directPopHeap.data();
        directTargetGraph = directTargetHeap.data();
    }
    reactants.reserve(nReactants);
    matches.reserve(nReactants);

    const std::size_t popCount = (params.populationParticleGraphs && params.populationGraphs)
        ? std::min(params.populationParticleGraphs->size(), params.populationGraphs->size())
        : 0;

    for (std::size_t i = 0; i < ruleInstance.size(); ++i) {
        const auto& embed = ruleInstance[i];

        std::string compartment;
        if (embed.speciesIndex == static_cast<std::size_t>(-1)) {
            compartment = ctx.selfCompartments[i];
        } else if (params.populationParticleGraphs != nullptr &&
                   embed.speciesIndex < params.populationParticleGraphs->size()) {
            compartment = (*params.populationParticleGraphs)[embed.speciesIndex].getCompartment();
            if (compartment.empty() && !model.getCompartments().empty()) {
                compartment = (*params.populationParticleGraphs)[embed.speciesIndex].inferCompartment(
                    model.getCompartments());
            }
        }

        if (embed.speciesIndex != static_cast<std::size_t>(-1) &&
            embed.speciesIndex < popCount &&
            embed.map.get_target_graph() == &(*params.populationParticleGraphs)[embed.speciesIndex].getGraph()) {
            const auto& pp = (*params.populationParticleGraphs)[embed.speciesIndex];
            if (compartment.empty() || compartment == pp.getCompartment()) {
                directPopSlot[i] = embed.speciesIndex;
                directTargetGraph[i] = embed.map.get_target_graph();
                const auto& popG = (*params.populationGraphs)[embed.speciesIndex].getGraph();
                BNGcore::PatternGraph popCopy;
                if (popG.size() == 1) {
                    popCopy.add_node((*popG.begin())->clone());
                } else {
                    DenseNodeMap dm;
                    cloneGraphDense(popG, popCopy, dm);
                }
                std::string popComp = (*params.populationGraphs)[embed.speciesIndex].getCompartment();
                if (popComp.empty()) popComp = compartment;
                reactants.emplace_back(std::move(popCopy), std::move(popComp));
                matches.emplace_back();
                continue;
            }
        }

        BNGcore::PatternGraph targetCopy;
        BNGcore::Map mapCopy;

        if (embed.speciesIndex == static_cast<std::size_t>(-1)) {
            DenseNodeMap cloneMap;
            cloneGraphDense(reactantPatterns[i].getGraph(), targetCopy, cloneMap);
            mapCopy = BNGcore::Map();
            mapCopy.set_source_graph(const_cast<BNGcore::PatternGraph*>(&reactantPatterns[i].getGraph()));
            mapCopy.set_target_graph(&targetCopy);
            BNGcore::Node* const* sArr = cloneMap.srcData();
            BNGcore::Node* const* dArr = cloneMap.dstData();
            for (std::size_t k = 0; k < cloneMap.count; ++k) {
                mapCopy.insert(sArr[k], dArr[k]);
            }
        } else {
            const BNGcore::PatternGraph* targetGraph = embed.map.get_target_graph();
            if (!targetGraph) return false;
            DenseNodeMap cloneMap;
            cloneGraphDense(*targetGraph, targetCopy, cloneMap);
            mapCopy = BNGcore::Map();
            mapCopy.set_source_graph(const_cast<BNGcore::PatternGraph*>(
                embed.map.get_source_graph()));
            mapCopy.set_target_graph(&targetCopy);
            for (auto it = embed.map.begin(); it != embed.map.end(); ++it) {
                if (BNGcore::Node* cloned = cloneMap.find(it->second)) {
                    mapCopy.insert(it->first, cloned);
                }
            }
        }

        transferLabels(mapCopy);
        reactants.emplace_back(std::move(targetCopy), std::move(compartment));
        mapCopy.set_target_graph(&reactants.back().getGraph());
        matches.push_back(std::move(mapCopy));
    }

    // Reactant species must form an interacting set (RefineRule.pm 496-498,
    // SpeciesGraph::interactingSet): one surface and one volume at most, and
    // an adjacent pair if both.
    // A reactant without a compartment is a pattern copy that matches
    // particles in any compartment; network generation checks the species it
    // meets.  Here only reactants that are fixed to a compartment (named in
    // the rule, or a population) have to interact.  BNG2 also rejects the
    // mixture, which would drop L(r) + @PM:R_pop() although L particles in an
    // adjacent volume react with that population.
    if (reactants.size() > 1) {
        std::vector<std::string> compartments;
        compartments.reserve(reactants.size());
        for (const auto& reactant : reactants) {
            if (!reactant.getCompartment().empty()) {
                compartments.push_back(reactant.getCompartment());
            }
        }
        if (!compartmentsFormInteractingSet(compartments)) {
            if (params.verbose) {
                std::cerr << "Rule " << rule.getRuleName()
                          << ": reactant compartments do not interact\n";
            }
            return false;
        }
    }

    // ---- Step 2: Assign temp labels using precomputed usedLabels ----
    FastTempLabels tempLabels;
    for (std::size_t i = 0; i < reactants.size(); ++i) {
        if (directPopSlot[i] != static_cast<std::size_t>(-1)) {
            const auto& tg = *directTargetGraph[i];
            if (ctx.usedLabels.empty()) {
                tempLabels.nextIdx += static_cast<int>(tg.size());
            } else {
                for (auto it = tg.begin(); it != tg.end(); ++it) {
                    if ((*it)->get_label_tag().empty()) {
                        int chosen = tempLabels.nextIdx++;
                        while (ctx.usedLabels.count(tempLabelString(chosen))) {
                            chosen = tempLabels.nextIdx++;
                        }
                    }
                }
            }
        } else {
            tempLabels.assignToGraph(reactants[i].getGraph(), ctx.usedLabels);
        }
    }

    // ---- Step 3: Apply rule operations using pre-resolved node pointers & stack dense clone maps ----
    BNGcore::PatternGraph aggregateGraph;
    DenseNodeMap cloneMapsStack[2];
    std::vector<DenseNodeMap> cloneMapsHeap;
    DenseNodeMap* cloneMaps = cloneMapsStack;
    if (nReactants > 2) {
        cloneMapsHeap.resize(nReactants);
        cloneMaps = cloneMapsHeap.data();
    }
    for (std::size_t i = 0; i < reactants.size(); ++i) {
        if (directPopSlot[i] != static_cast<std::size_t>(-1)) {
            cloneGraphDense(*directTargetGraph[i], aggregateGraph, cloneMaps[i]);
            if (!ctx.usedLabels.empty()) {
                const auto& emap = ruleInstance[i].map;
                for (auto it = emap.begin(); it != emap.end(); ++it) {
                    if (!it->first->get_label_tag().empty()) {
                        if (BNGcore::Node* aggNode = cloneMaps[i].find(it->second)) {
                            aggNode->set_label_tag(it->first->get_label_tag());
                        }
                    }
                }
            }
        } else {
            cloneGraphDense(reactants[i].getGraph(), aggregateGraph, cloneMaps[i]);
        }
    }

    auto findAggByNode = [&](std::size_t patIdx, BNGcore::Node* patNode) -> BNGcore::Node* {
        if (!patNode || patIdx >= nReactants) return nullptr;
        BNGcore::Node* matched = (directPopSlot[patIdx] != static_cast<std::size_t>(-1))
            ? ruleInstance[patIdx].map.mapf(patNode)
            : matches[patIdx].mapf(patNode);
        if (!matched) return nullptr;
        return cloneMaps[patIdx].find(matched);
    };

    std::optional<std::unordered_map<const BNGcore::Node*, BNGcore::Node*>> addedProductBondsOpt;
    std::optional<std::map<ReactionRule::ComponentRef, BNGcore::Node*>> addedProductComponentsOpt;
    if (ctx.hasAnyAddMolOp) addedProductBondsOpt.emplace();
    if (!ctx.crossBonds.empty()) addedProductComponentsOpt.emplace();
    std::vector<BNGcore::Node*> molsToDelete;

    for (const auto& op : ctx.ops) {
        switch (op.type) {
        case ReactionRule::TransformOp::Type::ChangeState: {
            if (BNGcore::Node* aggNode = findAggByNode(op.srcPat, op.srcNode)) {
                const auto& stateType = aggNode->get_type().get_state_type();
                const auto& labelType = static_cast<const BNGcore::LabelStateType&>(stateType);
                BNGcore::LabelState state(labelType, op.newState);
                aggregateGraph.set_node_state(aggNode, state);
            }
            break;
        }
        case ReactionRule::TransformOp::Type::AddBond: {
            BNGcore::Node* lhs = findAggByNode(op.srcPat, op.srcNode);
            BNGcore::Node* rhs = findAggByNode(op.partnerPat, op.partnerNode);
            if (!lhs || !rhs) return false;

            auto removeUnbound = [&](BNGcore::Node* comp) {
                std::vector<BNGcore::Node*> toRemove;
                for (auto e = comp->edges_out_begin(); e != comp->edges_out_end(); ++e) {
                    if (isBondNode(**e) && (*e)->get_state() == BNGcore::UNBOUND_STATE) {
                        toRemove.push_back(*e);
                    }
                }
                for (auto* n : toRemove) safeDeleteNode(aggregateGraph, n);
            };
            removeUnbound(lhs);
            removeUnbound(rhs);

            auto* bondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            bondNode->set_state(BNGcore::BOUND_STATE);
            aggregateGraph.add_node(bondNode);
            aggregateGraph.add_edge(lhs, bondNode);
            aggregateGraph.add_edge(rhs, bondNode);
            break;
        }
        case ReactionRule::TransformOp::Type::DeleteBond: {
            BNGcore::Node* lhsNode = findAggByNode(op.srcPat, op.srcNode);
            BNGcore::Node* rhsNode = findAggByNode(op.partnerPat, op.partnerNode);
            if (!lhsNode || !rhsNode) return false;

            BNGcore::Node* sharedBond = nullptr;
            for (auto e1 = lhsNode->edges_out_begin(); e1 != lhsNode->edges_out_end(); ++e1) {
                if (!isBondNode(**e1)) continue;
                for (auto e2 = rhsNode->edges_out_begin(); e2 != rhsNode->edges_out_end(); ++e2) {
                    if (*e1 == *e2) { sharedBond = *e1; break; }
                }
                if (sharedBond) break;
            }
            if (sharedBond) {
                safeDeleteNode(aggregateGraph, sharedBond);
                auto* ub1 = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
                ub1->set_state(BNGcore::UNBOUND_STATE);
                aggregateGraph.add_node(ub1);
                aggregateGraph.add_edge(lhsNode, ub1);
                auto* ub2 = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
                ub2->set_state(BNGcore::UNBOUND_STATE);
                aggregateGraph.add_node(ub2);
                aggregateGraph.add_edge(rhsNode, ub2);
            } else {
                return false;
            }
            break;
        }
        case ReactionRule::TransformOp::Type::DeleteMolecule: {
            if (BNGcore::Node* aggMol = findAggByNode(op.srcPat, op.srcNode)) {
                molsToDelete.push_back(aggMol);
            }
            break;
        }
        case ReactionRule::TransformOp::Type::AddMolecule: {
            if (BNGcore::Node* prodMolNode = op.addMolNode) {
                auto* molClone = prodMolNode->clone();
                aggregateGraph.add_node(molClone);
                std::size_t ci = 0;
                for (auto e = prodMolNode->edges_out_begin(); e != prodMolNode->edges_out_end(); ++e) {
                    auto* compClone = (*e)->clone();
                    aggregateGraph.add_node(compClone);
                    aggregateGraph.add_edge(molClone, compClone);
                    const ReactionRule::ComponentRef prodCompRef{op.prodPat, op.prodMolIdx, ci};
                    const bool isCrossBondSite = !ctx.crossBondProductComponents.empty() &&
                        ctx.crossBondProductComponents.count(prodCompRef) != 0;
                    if (isComponentNode(**e)) {
                        if (addedProductComponentsOpt) {
                            (*addedProductComponentsOpt)[prodCompRef] = compClone;
                        }
                        ++ci;
                    }
                    for (auto be = (*e)->edges_out_begin(); be != (*e)->edges_out_end(); ++be) {
                        if (isBondNode(**be) && (*be)->in_degree() >= 2) {
                            if (isCrossBondSite) continue;
                            auto& sharedClone = (*addedProductBondsOpt)[*be];
                            if (!sharedClone) {
                                sharedClone = (*be)->clone();
                                aggregateGraph.add_node(sharedClone);
                            }
                            aggregateGraph.add_edge(compClone, sharedClone);
                        } else {
                            auto* bondClone = (*be)->clone();
                            aggregateGraph.add_node(bondClone);
                            aggregateGraph.add_edge(compClone, bondClone);
                        }
                    }
                }
            }
            break;
        }
        }
    }

    for (const auto& cb : ctx.crossBonds) {
        BNGcore::Node* lhs = findAggByNode(cb.rPat, cb.rCompNode);
        if (!addedProductComponentsOpt) return false;
        auto pIt = addedProductComponentsOpt->find(cb.pComp);
        if (!lhs || pIt == addedProductComponentsOpt->end()) return false;
        BNGcore::Node* rhs = pIt->second;
        std::vector<BNGcore::Node*> toRemove;
        for (auto e = lhs->edges_out_begin(); e != lhs->edges_out_end(); ++e) {
            if (isBondNode(**e) && (*e)->get_state() == BNGcore::UNBOUND_STATE) {
                toRemove.push_back(*e);
            }
        }
        for (auto* n : toRemove) safeDeleteNode(aggregateGraph, n);
        auto* bondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
        bondNode->set_state(BNGcore::BOUND_STATE);
        aggregateGraph.add_node(bondNode);
        aggregateGraph.add_edge(lhs, bondNode);
        aggregateGraph.add_edge(rhs, bondNode);
    }

    if (ctx.pureDegrad) {
        for (std::size_t i = 0; i < nReactants; ++i) {
            for (BNGcore::Node* molPatNode : ctx.degradMolNodes[i]) {
                if (BNGcore::Node* aggMol = findAggByNode(i, molPatNode)) {
                    molsToDelete.push_back(aggMol);
                }
            }
        }
    }

    removeNodesForDeletedMolecules(aggregateGraph, molsToDelete);

    for (std::size_t i = 0; i < nReactants; ++i) {
        if (!ctx.deletesSpecies[i]) continue;
        BNGcore::Node* const* dstArr = cloneMaps[i].dstData();
        for (std::size_t k = 0; k < cloneMaps[i].count; ++k) {
            safeDeleteNode(aggregateGraph, dstArr[k]);
        }
    }

    // ---- Step 3b: Compartment transport on aggregate graph (only if rule has transport) ----
    if (ctx.hasCompTransport) {
        std::unordered_set<BNGcore::Node*> aggNodes(aggregateGraph.begin(), aggregateGraph.end());

        for (const auto& pts : ctx.prefixTransports) {
            if (pts.invalidCytosis) return false;
            if (pts.rpi >= nReactants) continue;
            BNGcore::Node* const* dstArr = cloneMaps[pts.rpi].dstData();
            for (std::size_t k = 0; k < cloneMaps[pts.rpi].count; ++k) {
                BNGcore::Node* clonedNode = dstArr[k];
                if (aggNodes.count(clonedNode) == 0 || !isMoleculeNode(*clonedNode)) continue;
                const auto mapIt = pts.compMap.find(clonedNode->get_compartment());
                if (mapIt != pts.compMap.end()) {
                    clonedNode->set_compartment(mapIt->second);
                }
            }
        }

        if (!ctx.suffixTransports.empty()) {
            std::unordered_map<BNGcore::Node*, std::pair<std::string, std::string>> movedMols;
            for (const auto& sts : ctx.suffixTransports) {
                BNGcore::Node* aggMol = findAggByNode(sts.rpi, sts.rMolNode);
                if (!aggMol || aggNodes.count(aggMol) == 0) continue;
                const std::string origComp = aggMol->get_compartment();
                aggMol->set_compartment(sts.dstComp);
                if (ctx.hasMoveConnected) {
                    movedMols[aggMol] = {origComp, sts.dstComp};
                }
            }
            if (ctx.hasMoveConnected && !movedMols.empty()) {
                std::unordered_set<BNGcore::Node*> patternAggMols;
                for (std::size_t pi = 0; pi < nReactants; ++pi) {
                    for (auto it = reactantPatterns[pi].getGraph().begin();
                         it != reactantPatterns[pi].getGraph().end(); ++it) {
                        if (!isMoleculeNode(**it)) continue;
                        if (BNGcore::Node* am = findAggByNode(pi, *it)) {
                            patternAggMols.insert(am);
                        }
                    }
                }
                for (const auto& [seedMol, compPair] : movedMols) {
                    const std::string& origComp = compPair.first;
                    const std::string& dstComp = compPair.second;
                    std::queue<BNGcore::Node*> q;
                    std::unordered_set<BNGcore::Node*> visited;
                    q.push(seedMol);
                    visited.insert(seedMol);
                    while (!q.empty()) {
                        BNGcore::Node* mol = q.front();
                        q.pop();
                        for (auto ce = mol->edges_out_begin(); ce != mol->edges_out_end(); ++ce) {
                            if (!isComponentNode(**ce)) continue;
                            for (auto be = (*ce)->edges_out_begin(); be != (*ce)->edges_out_end(); ++be) {
                                if (!isBondNode(**be)) continue;
                                const std::string bs = (*be)->get_state().get_BNG2_string();
                                if (bs != "!+" && bs != "+") continue;
                                for (auto pce = (*be)->edges_in_begin(); pce != (*be)->edges_in_end(); ++pce) {
                                    if (*pce == *ce) continue;
                                    for (auto pme = (*pce)->edges_in_begin(); pme != (*pce)->edges_in_end(); ++pme) {
                                        if (!isMoleculeNode(**pme) || visited.count(*pme)) continue;
                                        visited.insert(*pme);
                                        if (patternAggMols.count(*pme)) continue;
                                        if (!origComp.empty() && (*pme)->get_compartment() != origComp) continue;
                                        (*pme)->set_compartment(dstComp);
                                        q.push(*pme);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Split aggregate into product species graphs (moving directly if single molecule)
    auto products = splitConnectedMoveIfSingleMol(aggregateGraph);

    // Self-embedding of an intramolecular bond-breaking rule (e.g.
    // A(r!1).A(l!1) -> A(r).A(l)): the parent's single product pattern is
    // intentionally disconnected (written with '.'), so preserve the aggregate
    // as one intramolecular product pattern rather than splitting into '+'.
    const bool allSelfEmbeddings = !ruleInstance.empty() &&
        std::all_of(ruleInstance.begin(), ruleInstance.end(),
                    [](const ReactionRule::EmbeddingResult& e) {
                        return e.speciesIndex == static_cast<std::size_t>(-1);
                    });
    if (allSelfEmbeddings && nProducts == 1 && products.size() > 1 &&
        products.size() == productPatterns[0].numComponents()) {
        products.clear();
        products.emplace_back(aggregateGraph);
    }

    // ---- Step 4: Validate products (Perl lines 503-582) ----
    if (products.size() != nProducts) {
        if (ctx.hasDeleteMolecules && products.size() > nProducts) {
            if (params.verbose) {
                std::cerr << "Deleting molecules in Rule " << rule.getRuleName() << "\n";
            }
        } else {
            if (params.verbose) {
                std::cerr << "Rule " << rule.getRuleName()
                          << ": n_sub (" << products.size()
                          << ") != n_prod (" << nProducts << ")\n";
            }
            return false;
        }
    }

    for (std::size_t ip = 0; ip < products.size(); ++ip) {
        const auto& p = products[ip];
        const auto& pg = p.getGraph();

        // Check max aggregation (Perl lines 528-532)
        if (countMolecules(pg) > params.maxAgg) {
            return false;
        }

        // Check max stoichiometry (Perl lines 535-544)
        for (const auto& [key, maxVal] : params.maxStoich) {
            if (maxVal < 0) continue; // "unlimited"
            if (static_cast<double>(stoich(pg, key)) > maxVal) {
                return false;
            }
        }

        // Note: sortLabel, Pexclude/Pinclude checks are omitted here because
        // the child rule construction below will handle them via the include/exclude
        // patterns set on the child rule. In the Perl code these are checked
        // against the specific product graphs, but in our architecture the
        // filtering happens during rule application.
    }

    // Canonically align split products to productPatterns order so compartment
    // assignment, include_products/exclude_products filters, and product scope
    // prefixes always see products[slotIdx] corresponding to rule.getProducts()[slotIdx].
    if (nProducts > 1 && products.size() >= nProducts) {
        const std::size_t nG = products.size();
        auto buildAlignment = [&](bool useSubgraphIso) -> std::optional<std::vector<std::size_t>> {
            auto moleculeTypes = [](const BNGcore::PatternGraph& graph) {
                std::vector<std::string> names;
                for (auto node = graph.begin(); node != graph.end(); ++node) {
                    if (isMoleculeNode(**node)) names.push_back((*node)->get_type().get_type_name());
                }
                std::sort(names.begin(), names.end());
                return names;
            };
            std::vector<std::vector<std::size_t>> candidates(nProducts);
            for (std::size_t pi = 0; pi < nProducts; ++pi) {
                const auto patTypes = useSubgraphIso ? std::vector<std::string>{}
                                                     : moleculeTypes(productPatterns[pi].getGraph());
                for (std::size_t gi = 0; gi < nG; ++gi) {
                    const bool ok = useSubgraphIso
                        ? hasSubgraphIso(productPatterns[pi].getGraph(), products[gi].getGraph())
                        : (moleculeTypes(products[gi].getGraph()) == patTypes);
                    if (ok) candidates[pi].push_back(gi);
                }
            }
            std::vector<std::size_t> matched(nProducts, nG);
            std::vector<bool> used(nG, false);
            std::function<bool(std::size_t)> backtrack = [&](std::size_t pi) -> bool {
                if (pi == nProducts) return true;
                for (const std::size_t gi : candidates[pi]) {
                    if (used[gi]) continue;
                    used[gi] = true;
                    matched[pi] = gi;
                    if (backtrack(pi + 1)) return true;
                    used[gi] = false;
                }
                return false;
            };
            if (backtrack(0)) return matched;
            return std::nullopt;
        };
        auto alignment = buildAlignment(true);
        if (!alignment) alignment = buildAlignment(false);
        if (alignment) {
            std::vector<SpeciesGraph> ordered;
            ordered.reserve(nG);
            std::vector<bool> used(nG, false);
            for (std::size_t pi = 0; pi < nProducts; ++pi) {
                const std::size_t gi = (*alignment)[pi];
                ordered.push_back(std::move(products[gi]));
                used[gi] = true;
            }
            for (std::size_t gi = 0; gi < nG; ++gi) {
                if (!used[gi]) ordered.push_back(std::move(products[gi]));
            }
            products = std::move(ordered);
        }
    }

    // Product species compartments.  A product pattern that names its
    // compartment (@EC:A()) places the product there; otherwise a product
    // stays where its reactants are when they share one compartment.
    {
        std::string sharedReactantCompartment;
        bool shared = !reactants.empty();
        for (std::size_t i = 0; i < reactants.size(); ++i) {
            if (i == 0) sharedReactantCompartment = reactants[i].getCompartment();
            else if (reactants[i].getCompartment() != sharedReactantCompartment) shared = false;
        }
        if (!shared) sharedReactantCompartment.clear();
        for (std::size_t ip = 0; ip < products.size(); ++ip) {
            std::string compartment;
            if (ip < nProducts) {
                compartment = productPatterns[ip].getCompartment();
            }
            if (compartment.empty()) {
                compartment = products[ip].inferCompartment(model.getCompartments());
            }
            if (compartment.empty()) compartment = sharedReactantCompartment;
            if (compartment.empty()) {
                // Reactants on a surface and in an adjacent volume make a
                // complex that lives on the surface (BNG2's cBNGL rule).
                std::vector<std::string> reactantCompartments;
                for (const auto& reactant : reactants) {
                    reactantCompartments.push_back(reactant.getCompartment());
                }
                compartment = surfaceOfInteractingSet(reactantCompartments);
            }
            if (!compartment.empty()) products[ip].setCompartment(compartment);
        }
    }

    // ---- Step 4b: Evaluate precompiled include/exclude filters using O(1) structural hash ----
    std::vector<std::size_t> productPopMatchIdx(products.size(), static_cast<std::size_t>(-1));
    if (params.populationParticleGraphs && params.populationGraphs) {
        const auto count = std::min(params.populationParticleGraphs->size(),
                                    params.populationGraphs->size());
        const bool usePopIdx = (params.populationIndex != nullptr &&
                                params.populationIndex->sourcePtr == params.populationParticleGraphs);
        for (std::size_t ip = 0; ip < products.size(); ++ip) {
            if (usePopIdx) {
                productPopMatchIdx[ip] = params.populationIndex->findMatchingPopulation(
                    products[ip], *params.populationParticleGraphs, count);
            } else {
                for (std::size_t i = 0; i < count; ++i) {
                    const auto& particlePattern = (*params.populationParticleGraphs)[i];
                    if ((!products[ip].getCompartment().empty() &&
                         products[ip].getCompartment() != particlePattern.getCompartment()) ||
                        !particlePattern.graphIsomorphicTo(products[ip].getGraph())) {
                        continue;
                    }
                    productPopMatchIdx[ip] = i;
                    break;
                }
            }
        }
    }
    const bool allReactantsConcrete = !ruleInstance.empty() &&
        std::all_of(ruleInstance.begin(), ruleInstance.end(),
                    [](const ReactionRule::EmbeddingResult& e) {
                        return e.speciesIndex != static_cast<std::size_t>(-1);
                    });

    std::vector<std::string> filteredModifiers;
    filteredModifiers.reserve(ctx.modifiers.size());
    for (const auto& cm : ctx.modifiers) {
        if (!cm.isFilter) {
            if (!cm.dropAlways) filteredModifiers.push_back(cm.raw);
            continue;
        }
        if (!cm.isProduct) {
            if (cm.slotIdx < reactants.size() && cm.slotIdx < ruleInstance.size() &&
                ruleInstance[cm.slotIdx].speciesIndex != static_cast<std::size_t>(-1)) {
                const SpeciesGraph& rSg = (directPopSlot[cm.slotIdx] != static_cast<std::size_t>(-1))
                    ? (*params.populationParticleGraphs)[directPopSlot[cm.slotIdx]]
                    : reactants[cm.slotIdx];
                bool anyMatched = false;
                for (const auto& tok : cm.tokens) {
                    if (parsedFilterTokenMatchesSpecies(tok, rSg)) {
                        anyMatched = true;
                        break;
                    }
                }
                const bool passes = cm.isInclude ? anyMatched : !anyMatched;
                if (!passes) return false;
                continue;
            }
        } else {
            const bool isPopProd = (cm.slotIdx < productPopMatchIdx.size() &&
                                    productPopMatchIdx[cm.slotIdx] != static_cast<std::size_t>(-1));
            if (cm.slotIdx < products.size() && (isPopProd || allReactantsConcrete)) {
                bool anyMatched = false;
                for (const auto& tok : cm.tokens) {
                    if (parsedFilterTokenMatchesSpecies(tok, products[cm.slotIdx])) {
                        anyMatched = true;
                        break;
                    }
                }
                const bool passes = cm.isInclude ? anyMatched : !anyMatched;
                if (!passes) return false;
                if (isPopProd) continue;
            }
        }
        filteredModifiers.push_back(cm.raw);
    }

    // ---- Step 5: Replace complete mapped complexes with populations ----
    if (params.populationParticleGraphs && params.populationGraphs) {
        const auto count = std::min(params.populationParticleGraphs->size(),
                                    params.populationGraphs->size());
        const bool usePopIdx = (params.populationIndex != nullptr &&
                                params.populationIndex->sourcePtr == params.populationParticleGraphs);
        auto applyPopReplacement = [&](SpeciesGraph& species, std::size_t popIdx) {
            const auto& popG = (*params.populationGraphs)[popIdx].getGraph();
            BNGcore::PatternGraph populationCopy;
            if (popG.size() == 1) {
                populationCopy.add_node((*popG.begin())->clone());
            } else {
                DenseNodeMap dm;
                cloneGraphDense(popG, populationCopy, dm);
            }
            std::string compartment = (*params.populationGraphs)[popIdx].getCompartment();
            if (compartment.empty()) compartment = species.getCompartment();
            species = SpeciesGraph(std::move(populationCopy), compartment);
        };
        for (std::size_t i = 0; i < reactants.size() && i < ruleInstance.size(); ++i) {
            if (directPopSlot[i] != static_cast<std::size_t>(-1)) continue;
            if (ruleInstance[i].speciesIndex != static_cast<std::size_t>(-1)) {
                const std::size_t matched = usePopIdx
                    ? params.populationIndex->findMatchingPopulation(
                          reactants[i], *params.populationParticleGraphs, count)
                    : [&]() -> std::size_t {
                        for (std::size_t k = 0; k < count; ++k) {
                            const auto& pp = (*params.populationParticleGraphs)[k];
                            if ((!reactants[i].getCompartment().empty() &&
                                 reactants[i].getCompartment() != pp.getCompartment()) ||
                                !pp.graphIsomorphicTo(reactants[i].getGraph())) {
                                continue;
                            }
                            return k;
                        }
                        return static_cast<std::size_t>(-1);
                    }();
                if (matched != static_cast<std::size_t>(-1)) {
                    applyPopReplacement(reactants[i], matched);
                }
            }
        }
        for (std::size_t ip = 0; ip < products.size(); ++ip) {
            if (productPopMatchIdx[ip] != static_cast<std::size_t>(-1)) {
                applyPopReplacement(products[ip], productPopMatchIdx[ip]);
            }
        }
    }

    // ---- Step 6: Remove redundant temp labels (Perl line 626) ----
    tempLabels.removeRedundant(reactants, products);

    // Apply per-reactant MatchOnce flags before StringID dedup so buildStringID
    // sees the exact same SpeciesGraph flags as the finalized child rule.
    for (std::size_t i = 0; i < reactants.size(); ++i) {
        if (i < ruleInstance.size() &&
            ruleInstance[i].speciesIndex == static_cast<std::size_t>(-1) &&
            rule.isReactantMatchOnce(i)) {
            reactants[i].setMatchOnce(true);
        }
    }

    outDraft.reactants = std::move(reactants);
    outDraft.products = std::move(products);
    outDraft.filteredModifiers = std::move(filteredModifiers);
    return true;
}

std::unique_ptr<ReactionRule> finalizeRestrictedDraft(
    const ReactionRule& rule,
    const CompiledRuleCtx& ctx,
    RestrictedDraft&& draft,
    const RefineRuleParams& params,
    const std::string* overrideName,
    std::vector<Expression>* overrideRates)
{
    auto reactants = std::move(draft.reactants);
    auto products = std::move(draft.products);
    auto filteredModifiers = std::move(draft.filteredModifiers);

    // ---- Step 7: Construct child rule (Perl lines 629-741) ----
    const std::string& childName = overrideName ? *overrideName : ctx.defaultChildName;

    bool allReactantsSingleNode = true;
    std::vector<std::string> reactantStrs, productStrs;
    reactantStrs.reserve(reactants.size());
    productStrs.reserve(products.size());
    for (std::size_t i = 0; i < reactants.size(); ++i) {
        if (reactants[i].getGraph().size() > 1) allReactantsSingleNode = false;
        std::string text = authoredPattern(reactants[i]);
        if (i < ctx.reactantScopePrefixes.size() && !ctx.reactantScopePrefixes[i].empty()) {
            text = ctx.reactantScopePrefixes[i] + text;
        }
        reactantStrs.push_back(std::move(text));
    }
    for (std::size_t i = 0; i < products.size(); ++i) {
        std::string text = authoredPattern(products[i]);
        if (i < ctx.productScopePrefixes.size() && !ctx.productScopePrefixes[i].empty()) {
            text = ctx.productScopePrefixes[i] + text;
        }
        productStrs.push_back(std::move(text));
    }

    std::vector<Expression> rates;
    if (overrideRates) {
        rates = std::move(*overrideRates);
    } else {
        rates = rule.getRates();
    }

    std::vector<std::string> modifiers = std::move(filteredModifiers);

    auto childRule = std::make_unique<ReactionRule>(
        childName,
        childName,
        std::move(reactantStrs),
        std::move(productStrs),
        std::move(rates),
        std::move(modifiers),
        rule.isBidirectional(),
        std::move(reactants),
        std::move(products));
    childRule->setHasScopePrefix(rule.hasScopePrefix());
    childRule->setAbsoluteFlux(rule.isAbsoluteFlux());
    if (rule.getDelayExpression()) {
        childRule->setDelay(*rule.getDelayExpression(), rule.isNonConsuming());
    }
    if (rule.hasDrivingWork()) {
        childRule->setDrivingWorkExpression(rule.drivingWorkExpression());
    }

    // ---- Step 8: Check DeleteMolecules flag (Perl lines 722-735) ----
    if (!ctx.hasDeleteMolecules && !allReactantsSingleNode) {
        bool deletesMoleculesFromKeptComplex = false;
        for (const auto& op : childRule->getOperations()) {
            if (op.type == ReactionRule::TransformOp::Type::DeleteMolecule &&
                !childRule->deletesWholeReactantPattern(op.patternIndex)) {
                deletesMoleculesFromKeptComplex = true;
                break;
            }
        }
        if (deletesMoleculesFromKeptComplex) {
            if (params.verbose) {
                std::cerr << "DeleteMolecules flag added to rule " << childName << ".\n";
            }
            auto flagged = childRule->getModifiers();
            flagged.push_back("DeleteMolecules");
            auto rebuilt = std::make_unique<ReactionRule>(
                childRule->getRuleName(),
                childRule->getLabel(),
                childRule->getReactants(),
                childRule->getProducts(),
                childRule->getRates(),
                std::move(flagged),
                childRule->isBidirectional(),
                childRule->getReactantPatterns(),
                childRule->getProductPatterns());
            rebuilt->setHasScopePrefix(childRule->hasScopePrefix());
            rebuilt->setAbsoluteFlux(childRule->isAbsoluteFlux());
            if (childRule->getDelayExpression()) {
                rebuilt->setDelay(*childRule->getDelayExpression(), childRule->isNonConsuming());
            }
            if (childRule->hasDrivingWork()) {
                rebuilt->setDrivingWorkExpression(childRule->drivingWorkExpression());
            }
            childRule = std::move(rebuilt);
        }
    }

    return childRule;
}

} // namespace

// ---- restrictRule ----
// Faithful port of RefineRule.pm::restrict_rule (lines 436-746)
std::unique_ptr<ReactionRule> restrictRule(
    const ReactionRule& rule,
    const std::vector<ReactionRule::EmbeddingResult>& ruleInstance,
    const Model& model,
    Model& /*hybridModel*/,
    const RefineRuleParams& params)
{
    const CompiledRuleCtx ctx(rule, model);
    RestrictedDraft draft;
    if (!buildRestrictedDraft(rule, ctx, ruleInstance, model, params, draft)) return nullptr;
    return finalizeRestrictedDraft(rule, ctx, std::move(draft), params);
}

} // namespace bng::ast
