#include "ReactionRule.hpp"
#include "MoleculeType.hpp"
#include "core/PatternMatching.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/BNGcore.hpp"
#include "core/Ullmann.hpp"

namespace bng::ast {

// Per-thread compartment dimensions for cross-compartment species assignment.
// Installed by NetworkGenerator while expanding rules.
static thread_local std::unordered_map<std::string, int> g_compartmentDimensions;
// Per-thread compartment parents: child → parent (e.g., PM→EC, CP→PM).
static thread_local std::unordered_map<std::string, std::string> g_compartmentParents;

void setCompartmentDimensions(const std::unordered_map<std::string, int>& dims) {
    g_compartmentDimensions = dims;
}

void setCompartmentParents(const std::unordered_map<std::string, std::string>& parents) {
    g_compartmentParents = parents;
}

CompartmentContextScope::CompartmentContextScope(
    const std::unordered_map<std::string, int>& dimensions,
    const std::unordered_map<std::string, std::string>& parents) {
    // Copy both incoming maps before changing the current context. The swaps
    // below are non-throwing, so construction either installs the full new
    // context or leaves the previous one untouched.
    auto activeDimensions = dimensions;
    auto activeParents = parents;
    previousDimensions_.swap(g_compartmentDimensions);
    previousParents_.swap(g_compartmentParents);
    g_compartmentDimensions.swap(activeDimensions);
    g_compartmentParents.swap(activeParents);
}

CompartmentContextScope::~CompartmentContextScope() {
    g_compartmentDimensions.swap(previousDimensions_);
    g_compartmentParents.swap(previousParents_);
}

// Get the "Outside" compartment for a given compartment.
// For 2D surfaces, Outside is the parent (e.g., PM.Outside = EC).
// For 3D volumes, Outside is the parent (e.g., CP.Outside = PM).
static std::string getOutside(const std::string& comp) {
    auto it = g_compartmentParents.find(comp);
    return it != g_compartmentParents.end() ? it->second : std::string();
}

// Get the "Inside" compartment: the child volume/surface that has this compartment as parent.
// For 2D surfaces, Inside is a 3D volume (e.g., PM.Inside = CP).
// Returns the first such child found.
static std::string getInside(const std::string& comp) {
    for (const auto& [child, parent] : g_compartmentParents) {
        if (parent == comp) return child;
    }
    return {};
}

// Determine transport type between two surface compartments.
// Returns: 1 = endocytosis (flip Outside/Inside), -1 = exocytosis (preserve), 0 = not connected.
// Perl: Compartment::separated_by_volume()
static int separatedByVolume(const std::string& comp1, const std::string& comp2) {
    auto dim1 = g_compartmentDimensions.find(comp1);
    auto dim2 = g_compartmentDimensions.find(comp2);
    if (dim1 == g_compartmentDimensions.end() || dim2 == g_compartmentDimensions.end()) return 0;
    if (dim1->second != 2 || dim2->second != 2) return 0;

    std::string out1 = getOutside(comp1);
    std::string out2 = getOutside(comp2);

    // Exocytosis: both surfaces share the same Outside (adjacent surfaces)
    if (!out1.empty() && !out2.empty() && out1 == out2 &&
        !getInside(comp1).empty() && !getInside(comp2).empty()) {
        return -1;
    }

    // Endocytosis: comp2.Outside.Outside == comp1 (nested)
    if (!out2.empty()) {
        std::string out2_out = getOutside(out2);
        if (!out2_out.empty() && out2_out == comp1 &&
            !getInside(comp2).empty() && !out1.empty()) {
            return 1;
        }
    }

    // Endocytosis reversed: comp1.Outside.Outside == comp2
    if (!out1.empty()) {
        std::string out1_out = getOutside(out1);
        if (!out1_out.empty() && out1_out == comp2 &&
            !getInside(comp1).empty() && !out2.empty()) {
            return 1;
        }
    }

    return 0;
}

// Check if a volume compartment is adjacent to a surface compartment.
// Adjacent means the volume is the immediate Inside or Outside of the surface.
// Perl: Compartment::adjacent()
static bool isAdjacentToSurface(const std::string& volume, const std::string& surface) {
    if (volume.empty() || surface.empty()) return false;
    auto dimV = g_compartmentDimensions.find(volume);
    auto dimS = g_compartmentDimensions.find(surface);
    if (dimV == g_compartmentDimensions.end() || dimS == g_compartmentDimensions.end()) return false;
    if (dimV->second != 3 || dimS->second != 2) return false;
    // Volume is Outside of surface (parent of surface == volume's parent? No, simpler:
    // surface.Outside == volume means volume is the outer compartment)
    std::string outside = getOutside(surface);
    if (outside == volume) return true;
    // Volume is Inside of surface
    std::string inside = getInside(surface);
    if (inside == volume) return true;
    return false;
}

bool compartmentsFormInteractingSet(const std::vector<std::string>& compartments) {
    if (g_compartmentDimensions.empty()) return true;
    std::string surface;
    std::string volume;
    std::size_t missing = 0;
    for (const auto& compartment : compartments) {
        if (compartment.empty()) {
            ++missing;
            continue;
        }
        const auto dimension = g_compartmentDimensions.find(compartment);
        if (dimension == g_compartmentDimensions.end()) continue;
        if (dimension->second == 2) {
            if (!surface.empty() && surface != compartment) return false;
            surface = compartment;
        } else if (dimension->second == 3) {
            if (!volume.empty() && volume != compartment) return false;
            volume = compartment;
        }
    }
    if (!surface.empty() && !volume.empty() && !isAdjacentToSurface(volume, surface)) {
        return false;
    }
    // A mixture of reactants with and without a compartment.
    return missing == 0 || missing == compartments.size();
}

std::string surfaceOfInteractingSet(const std::vector<std::string>& compartments) {
    if (!compartmentsFormInteractingSet(compartments)) return {};
    for (const auto& compartment : compartments) {
        const auto dimension = g_compartmentDimensions.find(compartment);
        if (dimension != g_compartmentDimensions.end() && dimension->second == 2) {
            return compartment;
        }
    }
    return {};
}


namespace {

struct ComponentInfo {
    BNGcore::Node* node = nullptr;
    std::vector<BNGcore::Node*> bondNodes;  // supports polyvalent (multi-bond) components
    std::string name;
    std::string state;
    bool explicitStateWildcard = false;
    std::vector<ReactionRule::ComponentRef> partners;  // one per bond partner
    std::string label;  // component tag label (e.g., "1", "2" from %1, %2)
    // Convenience accessors for single-bond backward compatibility
    BNGcore::Node* bondNode() const { return bondNodes.empty() ? nullptr : bondNodes.front(); }
    bool hasBond() const { return !bondNodes.empty(); }
    bool hasPartner() const { return !partners.empty(); }
};

struct MoleculeInfo {
    BNGcore::Node* node = nullptr;
    std::string name;
    std::string label;  // molecule tag label (e.g., "1", "2" from %1, %2)
    std::vector<ComponentInfo> components;
};

struct PatternInfo {
    std::vector<MoleculeInfo> molecules;
};

struct FlattenedMoleculeRef {
    ReactionRule::ComponentRef base;
    std::string name;
    std::vector<std::string> componentNames;
};

using BondPair = std::pair<ReactionRule::ComponentRef, ReactionRule::ComponentRef>;

bool isBondNode(const BNGcore::Node& node) {
    return node.get_type().is_bond_type();
}

bool isComponentNode(const BNGcore::Node& node) {
    if (isBondNode(node)) {
        return false;
    }
    for (auto edge = node.edges_in_begin(); edge != node.edges_in_end(); ++edge) {
        if (!isBondNode(**edge)) {
            return true;
        }
    }
    return false;
}

void clearComponentLabels(BNGcore::PatternGraph& graph) {
    for (auto node = graph.begin(); node != graph.end(); ++node) {
        if (!isBondNode(**node)) {
            (*node)->set_label_tag("");
        }
    }
    graph.reset_index();
}

bool isMoleculeNode(const BNGcore::Node& node) {
    return !isBondNode(node) && !isComponentNode(node);
}

bool nodeCompatible(const BNGcore::Node& patternNode, const BNGcore::Node& targetNode) {
    if (!(patternNode.get_type() == targetNode.get_type())) {
        return false;
    }
    return patternNode.get_state() == targetNode.get_state();
}

std::string stateToken(const BNGcore::Node& node) {
    const std::string text = node.get_state().get_BNG2_string();
    return text.empty() ? text : text.substr(1);
}

PatternInfo describePattern(const SpeciesGraph& patternGraph, std::size_t patternIndex) {
    PatternInfo info;
    std::unordered_map<BNGcore::Node*, ReactionRule::ComponentRef> componentRefs;

    for (auto nodeIter = patternGraph.getGraph().begin(); nodeIter != patternGraph.getGraph().end(); ++nodeIter) {
        if (!isMoleculeNode(**nodeIter)) {
            continue;
        }

        MoleculeInfo molecule;
        molecule.node = *nodeIter;
        molecule.name = molecule.node->get_type().get_type_name();
        molecule.label = molecule.node->get_label_tag();

        std::size_t componentIndex = 0;
        for (auto edge = molecule.node->edges_out_begin(); edge != molecule.node->edges_out_end(); ++edge) {
            if (!isComponentNode(**edge)) {
                continue;
            }
            ComponentInfo component;
            component.node = *edge;
            component.name = component.node->get_type().get_type_name();
            component.state = stateToken(*component.node);
            component.explicitStateWildcard = component.node->has_explicit_state_wildcard();
            component.label = component.node->get_label_tag();
            for (auto bondEdge = component.node->edges_out_begin(); bondEdge != component.node->edges_out_end(); ++bondEdge) {
                if (isBondNode(**bondEdge)) {
                    component.bondNodes.push_back(*bondEdge);
                }
            }
            molecule.components.push_back(component);
            componentRefs[component.node] = ReactionRule::ComponentRef {patternIndex, info.molecules.size(), componentIndex++};
        }

        info.molecules.push_back(std::move(molecule));
    }

    for (std::size_t moleculeIndex = 0; moleculeIndex < info.molecules.size(); ++moleculeIndex) {
        auto& molecule = info.molecules[moleculeIndex];
        for (std::size_t componentIndex = 0; componentIndex < molecule.components.size(); ++componentIndex) {
            auto& component = molecule.components[componentIndex];
            std::vector<const BNGcore::Node*> seenSelfBonds;
            for (auto* bn : component.bondNodes) {
                const auto& st = bn->get_state();
                if (st.is_wildcard() || !(st == BNGcore::BOUND_STATE)) {
                    continue;
                }
                std::size_t selfInCount = 0;
                BNGcore::Node* otherEndpoint = nullptr;
                for (auto inEdge = bn->edges_in_begin(); inEdge != bn->edges_in_end(); ++inEdge) {
                    if (*inEdge == component.node) {
                        ++selfInCount;
                    } else if (otherEndpoint == nullptr) {
                        otherEndpoint = *inEdge;
                    }
                }
                if (selfInCount >= 2) {
                    if (std::find(seenSelfBonds.begin(), seenSelfBonds.end(), bn) == seenSelfBonds.end()) {
                        seenSelfBonds.push_back(bn);
                        component.partners.push_back(
                            ReactionRule::ComponentRef{patternIndex, moleculeIndex, componentIndex});
                    }
                } else if (otherEndpoint != nullptr) {
                    const auto found = componentRefs.find(otherEndpoint);
                    if (found != componentRefs.end()) {
                        component.partners.push_back(found->second);
                    }
                }
            }
        }
    }

    return info;
}

std::vector<PatternInfo> describePatterns(const std::vector<SpeciesGraph>& patterns) {
    std::vector<PatternInfo> infos;
    infos.reserve(patterns.size());
    for (std::size_t i = 0; i < patterns.size(); ++i) {
        infos.push_back(describePattern(patterns[i], i));
    }
    return infos;
}

std::vector<FlattenedMoleculeRef> flattenMolecules(const std::vector<PatternInfo>& infos) {
    std::vector<FlattenedMoleculeRef> refs;
    for (std::size_t patternIndex = 0; patternIndex < infos.size(); ++patternIndex) {
        for (std::size_t moleculeIndex = 0; moleculeIndex < infos[patternIndex].molecules.size(); ++moleculeIndex) {
            FlattenedMoleculeRef ref;
            ref.base = ReactionRule::ComponentRef {patternIndex, moleculeIndex, 0};
            ref.name = infos[patternIndex].molecules[moleculeIndex].name;
            for (const auto& component : infos[patternIndex].molecules[moleculeIndex].components) {
                ref.componentNames.push_back(component.name);
            }
            refs.push_back(std::move(ref));
        }
    }
    return refs;
}

std::string moleculeKey(const FlattenedMoleculeRef& ref) {
    if (ref.componentNames.empty()) {
        return ref.name;
    }
    std::size_t totalLen = ref.name.size();
    for (const auto& name : ref.componentNames) {
        totalLen += 1 + name.size();
    }
    std::string out;
    out.reserve(totalLen);
    out += ref.name;
    if (ref.componentNames.size() == 1) {
        out.push_back('|');
        out += ref.componentNames[0];
        return out;
    }
    std::vector<const std::string*> sorted;
    sorted.reserve(ref.componentNames.size());
    for (const auto& name : ref.componentNames) {
        sorted.push_back(&name);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const std::string* a, const std::string* b) { return *a < *b; });
    for (const std::string* name : sorted) {
        out.push_back('|');
        out += *name;
    }
    return out;
}

BondPair canonicalBondPair(ReactionRule::ComponentRef lhs, ReactionRule::ComponentRef rhs) {
    if (rhs < lhs) {
        std::swap(lhs, rhs);
    }
    return {lhs, rhs};
}

std::map<BondPair, std::size_t> collectBonds(const std::vector<PatternInfo>& infos) {
    std::map<BondPair, std::size_t> bonds;
    for (std::size_t patternIndex = 0; patternIndex < infos.size(); ++patternIndex) {
        for (std::size_t moleculeIndex = 0; moleculeIndex < infos[patternIndex].molecules.size(); ++moleculeIndex) {
            const auto& molecule = infos[patternIndex].molecules[moleculeIndex];
            for (std::size_t componentIndex = 0; componentIndex < molecule.components.size(); ++componentIndex) {
                const auto& component = molecule.components[componentIndex];
                if (component.partners.empty()) {
                    continue;
                }
                const ReactionRule::ComponentRef selfRef{patternIndex, moleculeIndex, componentIndex};
                for (const auto& ptnr : component.partners) {
                    // Count each undirected bond once: self-bonds once on their
                    // single site, inter-site bonds only from the smaller ref.
                    if (selfRef == ptnr || selfRef < ptnr) {
                        ++bonds[canonicalBondPair(selfRef, ptnr)];
                    }
                }
            }
        }
    }
    return bonds;
}

const ComponentInfo& getComponentInfo(
    const std::vector<PatternInfo>& infos,
    const ReactionRule::ComponentRef& ref) {
    return infos.at(ref.patternIndex).molecules.at(ref.moleculeIndex).components.at(ref.componentIndex);
}

BNGcore::Node* getMoleculeNode(const std::vector<PatternInfo>& infos, std::size_t patternIndex, std::size_t moleculeIndex) {
    return infos.at(patternIndex).molecules.at(moleculeIndex).node;
}

inline void appendSizeT(std::string& out, std::size_t value) {
    char buf[24];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        out += std::to_string(value);
    }
}

inline void appendUintptr(std::string& out, std::uintptr_t value) {
    char buf[24];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        out += std::to_string(value);
    }
}

std::string reactionLabel(
    const ReactionRule& rule,
    const std::vector<std::size_t>& reactants,
    const std::vector<std::size_t>& productIndices,
    const SpeciesList& speciesList) {
    // Sort reactants for label/dedup (actual Rxn preserves BNGL pattern order)
    constexpr std::size_t kStackMax = 8;
    std::size_t rStack[kStackMax];
    std::vector<std::size_t> rHeap;
    const std::size_t nR = reactants.size();
    const std::size_t* rPtr = reactants.data();
    if (nR > 1) {
        std::size_t* dst = rStack;
        if (nR > kStackMax) {
            rHeap.resize(nR);
            dst = rHeap.data();
        }
        std::copy(reactants.begin(), reactants.end(), dst);
        if (nR == 2) {
            if (dst[0] > dst[1]) std::swap(dst[0], dst[1]);
        } else {
            std::sort(dst, dst + nR);
        }
        rPtr = dst;
    }

    const std::size_t nP = productIndices.size();
    const std::string* pStack[kStackMax];
    std::vector<const std::string*> pHeap;
    const std::string** pPtrs = pStack;
    if (nP > kStackMax) {
        pHeap.resize(nP);
        pPtrs = pHeap.data();
    }
    std::size_t reserveLen = rule.getLabel().size() + 16 + nR * 8;
    for (std::size_t i = 0; i < nP; ++i) {
        const std::string& lbl = speciesList.get(productIndices[i]).getSpeciesGraph().canonicalLabelRef();
        pPtrs[i] = &lbl;
        reserveLen += lbl.size() + 1;
    }
    if (nP == 2) {
        if (*pPtrs[1] < *pPtrs[0]) std::swap(pPtrs[0], pPtrs[1]);
    } else if (nP > 2) {
        std::sort(pPtrs, pPtrs + nP,
            [](const std::string* a, const std::string* b) { return *a < *b; });
    }

    std::string out;
    out.reserve(reserveLen);
    out += rule.getLabel();
    out.push_back('|');
    for (std::size_t i = 0; i < nR; ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        appendSizeT(out, rPtr[i]);
    }
    out += "->";
    for (std::size_t i = 0; i < nP; ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += *pPtrs[i];
    }
    return out;
}

// Find an unbound ("!-") marker bond node attached to a component.
// For polyvalent components, this finds the free site marker without touching real bonds.
BNGcore::Node* findAttachedUnboundBondNode(BNGcore::Node* componentNode) {
    if (componentNode == nullptr) return nullptr;
    for (auto edge = componentNode->edges_out_begin(); edge != componentNode->edges_out_end(); ++edge) {
        if (isBondNode(**edge)) {
            const auto& st = (*edge)->get_state();
            if (!st.is_wildcard() && st == BNGcore::UNBOUND_STATE) {
                return *edge;
            }
        }
    }
    return nullptr;
}

BNGcore::Node* findSharedBondNode(BNGcore::Node* lhsComponent, BNGcore::Node* rhsComponent) {
    if (lhsComponent == nullptr || rhsComponent == nullptr) {
        return nullptr;
    }
    if (lhsComponent == rhsComponent) {
        for (auto lhsEdge = lhsComponent->edges_out_begin(); lhsEdge != lhsComponent->edges_out_end(); ++lhsEdge) {
            if (!isBondNode(**lhsEdge) || (*lhsEdge)->get_state() != BNGcore::BOUND_STATE) {
                continue;
            }
            auto rhsEdge = lhsEdge;
            ++rhsEdge;
            for (; rhsEdge != lhsComponent->edges_out_end(); ++rhsEdge) {
                if (*lhsEdge == *rhsEdge) {
                    return *lhsEdge;
                }
            }
        }
        return nullptr;
    }
    for (auto lhsEdge = lhsComponent->edges_out_begin(); lhsEdge != lhsComponent->edges_out_end(); ++lhsEdge) {
        if (!isBondNode(**lhsEdge) || (*lhsEdge)->get_state() != BNGcore::BOUND_STATE) {
            continue;
        }
        for (auto rhsEdge = rhsComponent->edges_out_begin(); rhsEdge != rhsComponent->edges_out_end(); ++rhsEdge) {
            if (*lhsEdge == *rhsEdge) {
                return *lhsEdge;
            }
        }
    }
    return nullptr;
}

std::unordered_map<BNGcore::Node*, BNGcore::Node*> cloneProductMolecule(
    const PatternInfo& sourceInfo,
    std::size_t moleculeIndex,
    BNGcore::PatternGraph& target) {
    const auto& sourceMolecule = sourceInfo.molecules.at(moleculeIndex);
    std::unordered_map<BNGcore::Node*, BNGcore::Node*> clones;

    auto* moleculeClone = sourceMolecule.node->clone();
    target.add_node(moleculeClone);
    clones[sourceMolecule.node] = moleculeClone;

    for (const auto& component : sourceMolecule.components) {
        auto* componentClone = component.node->clone();
        target.add_node(componentClone);
        target.add_edge(moleculeClone, componentClone);
        clones[component.node] = componentClone;

        for (auto* bn : component.bondNodes) {
            auto bondFound = clones.find(bn);
            BNGcore::Node* bondClone = nullptr;
            if (bondFound == clones.end()) {
                bondClone = bn->clone();
                target.add_node(bondClone);
                clones[bn] = bondClone;
            } else {
                bondClone = bondFound->second;
            }
            target.add_edge(componentClone, bondClone);
        }
    }
    return clones;
}

struct FlatNodeMap {
    std::vector<std::pair<BNGcore::Node*, BNGcore::Node*>> entries;
    bool sorted = false;

    void finalize() {
        if (entries.size() > 24) {
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            sorted = true;
        }
    }

    BNGcore::Node* findNode(const BNGcore::Node* key) const {
        if (sorted) {
            auto it = std::lower_bound(
                entries.begin(), entries.end(), key,
                [](const auto& entry, const BNGcore::Node* k) { return entry.first < k; });
            return (it != entries.end() && it->first == key) ? it->second : nullptr;
        }
        for (const auto& [src, dst] : entries) {
            if (src == key) return dst;
        }
        return nullptr;
    }
};

struct FlatNodeIndexMap {
    std::vector<std::pair<BNGcore::Node*, std::size_t>> entries;
    bool sorted = false;

    void finalize() {
        if (entries.size() > 24) {
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            sorted = true;
        }
    }

    std::optional<std::size_t> findIndex(const BNGcore::Node* key) const {
        if (sorted) {
            auto it = std::lower_bound(
                entries.begin(), entries.end(), key,
                [](const auto& entry, const BNGcore::Node* k) { return entry.first < k; });
            if (it != entries.end() && it->first == key) return it->second;
            return std::nullopt;
        }
        for (const auto& [node, idx] : entries) {
            if (node == key) return idx;
        }
        return std::nullopt;
    }
};

FlatNodeMap cloneGraphIntoTarget(
    const BNGcore::PatternGraph& source,
    BNGcore::PatternGraph& target) {
    const std::size_t n = source.size();
    FlatNodeMap clones;
    clones.entries.reserve(n);
    if (n == 0) {
        return clones;
    }

    target.reserve_nodes(target.size() + n);
    std::vector<BNGcore::Node*> srcNodes;
    std::vector<int> savedIndices;
    srcNodes.reserve(n);
    savedIndices.reserve(n);
    for (auto nodeIter = source.begin(); nodeIter != source.end(); ++nodeIter) {
        BNGcore::Node* src = *nodeIter;
        savedIndices.push_back(src->get_index());
        src->set_index(static_cast<int>(srcNodes.size()));
        srcNodes.push_back(src);
        auto* clone = src->clone();
        clone->set_index(savedIndices.back());
        clone->reserve_edges(src->in_degree(), src->out_degree());
        target.add_node_bulk(clone);
        clones.entries.emplace_back(src, clone);
    }

    struct RestoreIndices {
        const std::vector<BNGcore::Node*>& nodes;
        const std::vector<int>& saved;
        ~RestoreIndices() {
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                nodes[i]->set_index(saved[i]);
            }
        }
    } restore{srcNodes, savedIndices};

    for (std::size_t idx = 0; idx < n; ++idx) {
        auto* srcNode = srcNodes[idx];
        auto* srcClone = clones.entries[idx].second;
        for (auto edge = srcNode->edges_out_begin(); edge != srcNode->edges_out_end(); ++edge) {
            const int dstIdx = (*edge)->get_index();
            if (dstIdx >= 0 && static_cast<std::size_t>(dstIdx) < n &&
                srcNodes[static_cast<std::size_t>(dstIdx)] == *edge) {
                target.add_edge_bulk(srcClone, clones.entries[static_cast<std::size_t>(dstIdx)].second);
            }
        }
    }
    target.finish_bulk_build();

    clones.finalize();
    return clones;
}

std::vector<SpeciesGraph> splitIntoSpeciesGraphsByMove(
    BNGcore::PatternGraph&& graph,
    FlatNodeIndexMap* nodeToComponentIndex) {
    std::vector<SpeciesGraph> products;
    if (nodeToComponentIndex != nullptr) {
        nodeToComponentIndex->entries.clear();
        nodeToComponentIndex->sorted = false;
    }
    BNGcore::node_container_t nodes = graph.release_nodes();
    const std::size_t n = nodes.size();
    if (n == 0) {
        return products;
    }

    // Ensure exception safety: any Node* not yet transferred to a product graph
    // is deleted on stack unwind.
    struct NodeCleanup {
        BNGcore::node_container_t& owned;
        ~NodeCleanup() {
            for (BNGcore::Node* ptr : owned) {
                delete ptr;
            }
        }
    } cleanup{nodes};

    std::vector<int> savedIndices;
    savedIndices.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        savedIndices.push_back(nodes[i]->get_index());
        nodes[i]->set_index(static_cast<int>(i));
    }

    if (nodeToComponentIndex != nullptr) {
        nodeToComponentIndex->entries.reserve(n);
    }

    const auto denseIndexOf = [&](const BNGcore::Node* node) -> int {
        const int idx = node->get_index();
        if (idx >= 0 && static_cast<std::size_t>(idx) < n && nodes[static_cast<std::size_t>(idx)] == node) {
            return idx;
        }
        return -1;
    };

    std::vector<unsigned char> visited(n, 0);
    std::vector<std::size_t> stack;
    std::vector<std::size_t> component;
    stack.reserve(n);
    component.reserve(n);

    for (std::size_t rootIdx = 0; rootIdx < n; ++rootIdx) {
        if (visited[rootIdx]) {
            continue;
        }

        const std::size_t compIndex = products.size();
        stack.clear();
        component.clear();
        stack.push_back(rootIdx);
        while (!stack.empty()) {
            const std::size_t idx = stack.back();
            stack.pop_back();
            if (visited[idx]) {
                continue;
            }
            visited[idx] = 1;
            BNGcore::Node* node = nodes[idx];
            component.push_back(idx);
            for (auto edge = node->edges_in_begin(); edge != node->edges_in_end(); ++edge) {
                const int eIdx = denseIndexOf(*edge);
                if (eIdx >= 0 && !visited[static_cast<std::size_t>(eIdx)]) {
                    stack.push_back(static_cast<std::size_t>(eIdx));
                }
            }
            for (auto edge = node->edges_out_begin(); edge != node->edges_out_end(); ++edge) {
                const int eIdx = denseIndexOf(*edge);
                if (eIdx >= 0 && !visited[static_cast<std::size_t>(eIdx)]) {
                    stack.push_back(static_cast<std::size_t>(eIdx));
                }
            }
        }

        BNGcore::PatternGraph componentGraph;
        componentGraph.reserve_nodes(component.size());
        for (const std::size_t idx : component) {
            BNGcore::Node* node = nodes[idx];
            node->set_index(savedIndices[idx]);
            componentGraph.add_node_bulk(node);
            nodes[idx] = nullptr;
            if (nodeToComponentIndex != nullptr) {
                nodeToComponentIndex->entries.emplace_back(node, compIndex);
            }
        }
        products.emplace_back(std::move(componentGraph));
    }

    if (nodeToComponentIndex != nullptr) {
        nodeToComponentIndex->finalize();
    }
    return products;
}

void safeDeleteNode(BNGcore::PatternGraph& graph, BNGcore::Node* node,
                    bool restoreUnboundMarkers = false,
                    const BNGcore::Node* moleculeBeingDeleted = nullptr) {
    if (node == nullptr) {
        return;
    }

    const bool isBoundBond = isBondNode(*node) && node->get_state() == BNGcore::BOUND_STATE;

    std::vector<BNGcore::Node*> incoming;
    std::vector<BNGcore::Node*> outgoing;
    for (auto edge = node->edges_in_begin(); edge != node->edges_in_end(); ++edge) {
        incoming.push_back(*edge);
    }
    for (auto edge = node->edges_out_begin(); edge != node->edges_out_end(); ++edge) {
        outgoing.push_back(*edge);
    }

    for (auto* src : incoming) {
        graph.delete_edge(src, node);
    }
    for (auto* dst : outgoing) {
        graph.delete_edge(node, dst);
    }
    graph.delete_node(node);

    // BNG2 represents a free component without an edge marker.  BNG3's
    // in-memory species graphs use an explicit UNBOUND bond node so that the
    // matcher can distinguish free sites from unspecified pattern sites.
    // Restore that marker on surviving endpoints when a bound bond is removed.
    if (restoreUnboundMarkers && isBoundBond) {
        for (auto* component : incoming) {
            if (!isComponentNode(*component)) {
                continue;
            }
            if (moleculeBeingDeleted != nullptr) {
                bool belongsToDeletedMolecule = false;
                for (auto edge = component->edges_in_begin(); edge != component->edges_in_end(); ++edge) {
                    if (*edge == moleculeBeingDeleted) {
                        belongsToDeletedMolecule = true;
                        break;
                    }
                }
                if (belongsToDeletedMolecule) {
                    continue;
                }
            }
            bool hasBoundBond = false;
            bool hasUnboundMarker = false;
            for (auto edge = component->edges_out_begin(); edge != component->edges_out_end(); ++edge) {
                if (!isBondNode(**edge)) {
                    continue;
                }
                if ((*edge)->get_state() == BNGcore::BOUND_STATE) {
                    hasBoundBond = true;
                } else if ((*edge)->get_state() == BNGcore::UNBOUND_STATE) {
                    hasUnboundMarker = true;
                }
            }
            if (hasBoundBond || hasUnboundMarker) {
                continue;
            }
            BNGcore::Node unboundNode(BNGcore::BOND_NODE_TYPE);
            auto* marker = graph.add_node(unboundNode);
            marker->set_state(BNGcore::UNBOUND_STATE);
            graph.add_edge(component, marker);
        }
    }
}

bool embeddingRespectsNodeStates(const BNGcore::PatternGraph& pattern, const BNGcore::Map& map) {
    for (auto nodeIter = pattern.begin(); nodeIter != pattern.end(); ++nodeIter) {
        auto* target = map.mapf(*nodeIter);
        if (target == nullptr) {
            return false;
        }
        if (!nodeCompatible(**nodeIter, *target)) {
            return false;
        }
        // Per-molecule compartment constraint: if the pattern molecule specifies a
        // compartment (e.g., TF(dna)@NU), the target molecule must be in that
        // compartment. Prevents cross-compartment reactions.
        if (isMoleculeNode(**nodeIter)) {
            const auto& patternComp = (*nodeIter)->get_compartment();
            if (!patternComp.empty()) {
                const auto& targetComp = target->get_compartment();
                if (!targetComp.empty() && patternComp != targetComp) {
                    return false;
                }
            }
        }

        // Ullmann intentionally checks only that target degrees are at least
        // the pattern degrees.  BNG2's SpeciesGraph matcher adds the bond
        // cardinality rule on top: an ordinary bond identifier (and an
        // explicitly unbound site) requires the exact number of edges, !+
        // requires at least one edge, and !? accepts any number.  Without
        // this check a reverse ring rule can delete one bond from a bridge,
        // yielding extra products that BNG2 rejects (SpeciesGraph.pm:
        // 3230-3262).
        if (isComponentNode(**nodeIter)) {
            std::vector<BNGcore::Node*> patternBonds;
            std::vector<BNGcore::Node*> targetBonds;
            for (auto edge = (*nodeIter)->edges_out_begin();
                 edge != (*nodeIter)->edges_out_end(); ++edge) {
                if (isBondNode(**edge)) patternBonds.push_back(*edge);
            }
            for (auto edge = target->edges_out_begin();
                 edge != target->edges_out_end(); ++edge) {
                if (isBondNode(**edge)) targetBonds.push_back(*edge);
            }
            bool hasAnyWildcard = false;
            bool hasBoundWildcard = false;
            for (const auto* pb : patternBonds) {
                const auto pbState = pb->get_state().get_BNG2_string();
                if (pbState == "!?") {
                    hasAnyWildcard = true;
                } else if (pbState == "!+" && pb->in_degree() == 1) {
                    hasBoundWildcard = true;
                }
            }
            if (hasAnyWildcard) {
                // Any target bond cardinality >= matched non-wildcard bonds is valid.
            } else if (hasBoundWildcard) {
                if (targetBonds.size() < patternBonds.size()) return false;
            } else if (targetBonds.size() != patternBonds.size()) {
                // Explicit bond IDs (in_degree >= 2) and !- both use exact edge counts.
                return false;
            }
        }
    }
    return true;
}

bool hasModifier(const std::vector<std::string>& modifiers, const std::string& name) {
    std::string needle = name;
    std::transform(needle.begin(), needle.end(), needle.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    for (auto modifier : modifiers) {
        std::transform(modifier.begin(), modifier.end(), modifier.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (modifier == needle) {
            return true;
        }
    }
    return false;
}

bool deleteMoleculesEnabled(
    const std::vector<std::string>& modifiers,
    const ReactionRule::ExecutionHooks* hooks,
    std::optional<bool> cachedModifier = std::nullopt) {
    if (hooks != nullptr && hooks->deleteMolecules.has_value()) {
        return *hooks->deleteMolecules;
    }
    return cachedModifier.has_value()
        ? *cachedModifier
        : hasModifier(modifiers, "deletemolecules");
}

bool deletesWholeReactantPatternForExecution(
    const ReactionRule& rule,
    std::size_t patternIndex,
    const ReactionRule::ExecutionHooks* hooks) {
    if (hooks != nullptr && hooks->wholeSpeciesDeletions.has_value()) {
        const auto& patterns = *hooks->wholeSpeciesDeletions;
        return std::find(patterns.begin(), patterns.end(), patternIndex) != patterns.end();
    }
    return rule.deletesWholeReactantPattern(patternIndex);
}

std::string canonicalNodeId(const BNGcore::Node* node) {
    // Create a canonical identifier based on node type, state, and adjacency.
    // This collapses symmetric nodes (same type/state/neighbors).
    std::ostringstream out;
    out << node->get_type().get_type_name() << "|" << node->get_state().get_BNG2_string();

    // Add sorted adjacency info for uniqueness
    std::vector<std::string> neighbors;
    for (auto edge = node->edges_in_begin(); edge != node->edges_in_end(); ++edge) {
        neighbors.push_back((*edge)->get_type().get_type_name() + ":" + (*edge)->get_state().get_BNG2_string());
    }
    for (auto edge = node->edges_out_begin(); edge != node->edges_out_end(); ++edge) {
        neighbors.push_back((*edge)->get_type().get_type_name() + ":" + (*edge)->get_state().get_BNG2_string());
    }
    std::sort(neighbors.begin(), neighbors.end());
    for (const auto& n : neighbors) {
        out << "~" << n;
    }
    return out.str();
}

std::string embeddingSignature(const BNGcore::PatternGraph& pattern, const BNGcore::Map& map,
                               const BNGcore::PatternGraph& /*targetGraph*/,
                               bool distinguishMolecules = false) {
    // Build a signature that identifies distinct embeddings.
    //
    // When distinguishMolecules is false (default — used for context-only
    // patterns that are not modified), canonicalNodeId collapses automorphic
    // target molecules so all automorphic embeddings collapse into one
    // EmbeddingResult.  This is the correct Perl behavior.
    //
    // When distinguishMolecules is true (used for -> 0 DeleteMolecules where
    // every pattern is reactive), use the target node's pointer address so
    // embeddings mapping to DIFFERENT molecules produce distinct signatures.
    // Embeddings mapping to the SAME set of molecules (symmetric pattern on
    // a complex) still collapse because the sorted pointer set is identical.
    std::vector<std::string> parts;
    for (auto nodeIter = pattern.begin(); nodeIter != pattern.end(); ++nodeIter) {
        auto* target = map.mapf(*nodeIter);
        if (target == nullptr) {
            continue;
        }
        std::ostringstream out;
        out << (*nodeIter)->get_type().get_type_name()
            << "|" << (*nodeIter)->get_state().get_BNG2_string()
            << "->";
        if (distinguishMolecules && isMoleculeNode(**nodeIter)) {
            out << reinterpret_cast<std::uintptr_t>(target);
        } else {
            out << canonicalNodeId(target);
        }
        parts.push_back(out.str());
    }
    std::sort(parts.begin(), parts.end());
    std::ostringstream joined;
    for (const auto& part : parts) {
        joined << part << ";";
    }
    return joined.str();
}

template <typename T>
void sortAndUnique(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

std::string reactionCenterSignature(
    const std::vector<PatternInfo>& infos,
    const std::vector<ReactionRule::ReactionCenterRef>& reactionCenter,
    const BNGcore::Map& map,
    const BNGcore::PatternGraph& /*targetGraph*/,
    std::size_t patternIndex = 0,
    const std::vector<ReactionRule::TransformOp>* operations = nullptr) {
    // Perl BNG2 convention (filter_identical_by_rxn_center) compares the
    // ordered image of each reaction-center node in the target graph: two
    // embeddings are identical up to the reaction center iff every source
    // reaction-center node maps to the exact same concrete target node.
    std::string joined;
    joined.reserve(reactionCenter.size() * 28);
    for (const auto& ref : reactionCenter) {
        BNGcore::Node* sourceNode = ref.isComponent
            ? infos.at(ref.patternIndex).molecules.at(ref.moleculeIndex).components.at(ref.componentIndex).node
            : infos.at(ref.patternIndex).molecules.at(ref.moleculeIndex).node;
        auto* target = map.mapf(sourceNode);
        if (target == nullptr) continue;
        appendSizeT(joined, ref.moleculeIndex);
        joined.push_back('.');
        joined.push_back(ref.isComponent ? '1' : '0');
        joined.push_back('.');
        appendSizeT(joined, ref.componentIndex);
        joined.push_back('=');
        appendUintptr(joined, reinterpret_cast<std::uintptr_t>(target));
        joined.push_back(';');
    }
    if (operations != nullptr && patternIndex < infos.size()) {
        struct PairCount {
            ReactionRule::ComponentRef a;
            ReactionRule::ComponentRef b;
            std::size_t deletes = 0;
        };
        std::vector<PairCount> deletedPairs;
        for (const auto& op : *operations) {
            if (op.type != ReactionRule::TransformOp::Type::DeleteBond ||
                op.source.patternIndex != patternIndex ||
                op.partner.patternIndex != patternIndex) {
                continue;
            }
            auto a = op.source;
            auto b = op.partner;
            if (b < a) std::swap(a, b);
            auto it = std::find_if(deletedPairs.begin(), deletedPairs.end(),
                [&](const PairCount& p) { return p.a == a && p.b == b; });
            if (it == deletedPairs.end()) {
                deletedPairs.push_back({a, b, 1});
            } else {
                ++it->deletes;
            }
        }
        std::sort(deletedPairs.begin(), deletedPairs.end(),
            [](const PairCount& lhs, const PairCount& rhs) {
                return std::tie(lhs.a, lhs.b) < std::tie(rhs.a, rhs.b);
            });
        const auto& info = infos.at(patternIndex);
        for (const auto& pair : deletedPairs) {
            if (pair.a.moleculeIndex >= info.molecules.size() ||
                pair.b.moleculeIndex >= info.molecules.size()) {
                continue;
            }
            const auto& molA = info.molecules[pair.a.moleculeIndex];
            const auto& molB = info.molecules[pair.b.moleculeIndex];
            if (pair.a.componentIndex >= molA.components.size() ||
                pair.b.componentIndex >= molB.components.size()) {
                continue;
            }
            const auto& bondsA = molA.components[pair.a.componentIndex].bondNodes;
            const auto& bondsB = molB.components[pair.b.componentIndex].bondNodes;
            std::vector<std::uintptr_t> targetBonds;
            for (auto* bn : bondsA) {
                if (bn == nullptr || bn->in_degree() < 2) continue;
                if (std::find(bondsB.begin(), bondsB.end(), bn) == bondsB.end()) continue;
                if (auto* targetBond = map.mapf(bn)) {
                    targetBonds.push_back(reinterpret_cast<std::uintptr_t>(targetBond));
                }
            }
            if (targetBonds.size() > 1 ||
                (targetBonds.size() == 1 && (bondsA.size() > 1 || bondsB.size() > 1))) {
                if (pair.deletes >= targetBonds.size()) {
                    std::sort(targetBonds.begin(), targetBonds.end());
                }
                joined += "db(";
                appendSizeT(joined, pair.a.moleculeIndex);
                joined.push_back('.');
                appendSizeT(joined, pair.a.componentIndex);
                joined.push_back(',');
                appendSizeT(joined, pair.b.moleculeIndex);
                joined.push_back('.');
                appendSizeT(joined, pair.b.componentIndex);
                joined += ")=";
                for (std::uintptr_t ptr : targetBonds) {
                    appendUintptr(joined, ptr);
                    joined.push_back(',');
                }
                joined.push_back(';');
            }
        }
    }
    return joined;
}

struct ExactCompSig {
    std::string name;
    std::string exactState;
    std::size_t explicitBonds = 0;
    std::size_t wildcardBound = 0;
    std::size_t wildcardAny = 0;
    std::size_t unbound = 0;

    bool operator==(const ExactCompSig& other) const {
        return std::tie(name, exactState, explicitBonds, wildcardBound, wildcardAny, unbound) ==
               std::tie(other.name, other.exactState, other.explicitBonds,
                        other.wildcardBound, other.wildcardAny, other.unbound);
    }
};

struct ExactMolSig {
    std::string name;
    std::string compartment;
    std::size_t numComponents = 0;

    bool operator==(const ExactMolSig& other) const {
        return std::tie(name, compartment, numComponents) ==
               std::tie(other.name, other.compartment, other.numComponents);
    }
};

ExactCompSig makeExactCompSig(const ComponentInfo& comp) {
    ExactCompSig sig;
    sig.name = comp.name;
    sig.exactState = comp.node->get_state().get_BNG2_string();
    for (const auto* bn : comp.bondNodes) {
        const std::string bs = bn->get_state().get_BNG2_string();
        if (bs == "!?") {
            ++sig.wildcardAny;
        } else if (bs == "!-") {
            ++sig.unbound;
        } else if (bs == "!+" && bn->in_degree() == 1) {
            ++sig.wildcardBound;
        } else if (bs == "!+") {
            ++sig.explicitBonds;
        }
    }
    return sig;
}

ExactMolSig makeExactMolSig(const MoleculeInfo& mol, const std::string& patternCompartment = {}) {
    const std::string& mc = mol.node->get_compartment();
    return ExactMolSig{mol.name, mc.empty() ? patternCompartment : mc, mol.components.size()};
}

std::size_t countComponentBondsBetween(
    const PatternInfo& info,
    std::size_t m1, std::size_t c1,
    std::size_t m2, std::size_t c2) {
    std::size_t count = 0;
    for (const auto& partner : info.molecules[m1].components[c1].partners) {
        if (partner.moleculeIndex == m2 && partner.componentIndex == c2) {
            ++count;
        }
    }
    return count;
}

std::size_t countMoleculeBondsBetween(
    const PatternInfo& info,
    std::size_t m1, std::size_t m2) {
    std::size_t count = 0;
    for (const auto& comp : info.molecules[m1].components) {
        for (const auto& partner : comp.partners) {
            if (partner.moleculeIndex == m2) {
                ++count;
            }
        }
    }
    return count;
}

struct PatternIsoMap {
    std::vector<std::size_t> molMap;
    std::vector<std::vector<std::size_t>> compMap;
};

std::vector<PatternIsoMap> enumerateExactPatternIsos(
    const SpeciesGraph& sgA, const PatternInfo& infoA,
    const std::vector<std::vector<bool>>& untouchedA,
    const SpeciesGraph& sgB, const PatternInfo& infoB,
    const std::vector<std::vector<bool>>& untouchedB) {
    std::vector<PatternIsoMap> results;
    if (sgA.getCompartment() != sgB.getCompartment() ||
        sgA.isCompartmentPrefix() != sgB.isCompartmentPrefix() ||
        infoA.molecules.size() != infoB.molecules.size()) {
        return results;
    }

    const std::size_t numMols = infoA.molecules.size();
    std::size_t totalComps = 0;
    for (std::size_t m = 0; m < numMols; ++m) {
        totalComps += infoA.molecules[m].components.size();
    }
    // Guard against stack overflow / combinatorial blowup on huge synthetic patterns
    // (e.g., thousands of molecules or hundreds of components in stress/overflow tests).
    constexpr std::size_t kMaxExactIsoMols = 64;
    constexpr std::size_t kMaxExactIsoComps = 256;
    constexpr std::size_t kMaxExactIsoResults = 4096;
    if (numMols > kMaxExactIsoMols || totalComps > kMaxExactIsoComps) {
        if (&sgA == &sgB) {
            PatternIsoMap identity;
            identity.molMap.resize(numMols);
            identity.compMap.resize(numMols);
            for (std::size_t m = 0; m < numMols; ++m) {
                identity.molMap[m] = m;
                const std::size_t nc = infoA.molecules[m].components.size();
                identity.compMap[m].resize(nc);
                for (std::size_t c = 0; c < nc; ++c) identity.compMap[m][c] = c;
            }
            results.push_back(std::move(identity));
        }
        return results;
    }

    std::vector<ExactMolSig> molSigsA(numMols), molSigsB(numMols);
    std::vector<std::vector<ExactCompSig>> compSigsA(numMols), compSigsB(numMols);
    for (std::size_t m = 0; m < numMols; ++m) {
        molSigsA[m] = makeExactMolSig(infoA.molecules[m], sgA.getCompartment());
        molSigsB[m] = makeExactMolSig(infoB.molecules[m], sgB.getCompartment());
        compSigsA[m].reserve(infoA.molecules[m].components.size());
        for (const auto& c : infoA.molecules[m].components) {
            compSigsA[m].push_back(makeExactCompSig(c));
        }
        compSigsB[m].reserve(infoB.molecules[m].components.size());
        for (const auto& c : infoB.molecules[m].components) {
            compSigsB[m].push_back(makeExactCompSig(c));
        }
    }

    // Flatten (molIdx, compIdx) pairs for component-level backtracking.
    std::vector<std::pair<std::size_t, std::size_t>> compOrder;
    for (std::size_t m = 0; m < numMols; ++m) {
        for (std::size_t c = 0; c < infoA.molecules[m].components.size(); ++c) {
            compOrder.emplace_back(m, c);
        }
    }

    std::vector<std::size_t> molMap(numMols, 0);
    std::vector<bool> molUsedB(numMols, false);
    std::vector<std::vector<std::size_t>> compMap(numMols);
    std::vector<std::vector<bool>> compUsedB(numMols);
    for (std::size_t m = 0; m < numMols; ++m) {
        compMap[m].assign(infoA.molecules[m].components.size(), 0);
        compUsedB[m].assign(infoB.molecules[m].components.size(), false);
    }

    std::function<void(std::size_t)> assignComponents = [&](std::size_t flatIdx) {
        if (results.size() >= kMaxExactIsoResults) return;
        if (flatIdx == compOrder.size()) {
            results.push_back(PatternIsoMap{molMap, compMap});
            return;
        }
        const auto [ma, ca] = compOrder[flatIdx];
        const std::size_t mb = molMap[ma];
        const std::size_t numCompsB = infoB.molecules[mb].components.size();
        for (std::size_t cb = 0; cb < numCompsB; ++cb) {
            if (compUsedB[mb][cb]) continue;
            if (!(compSigsA[ma][ca] == compSigsB[mb][cb])) continue;

            // Canonical coset representative for identical untouched context
            // components on the same molecule: preserves |RuleGroup|/|StabRxnCntr|
            // exactly while preventing k! blowup on multi-site context patterns.
            if (untouchedA[ma][ca] && untouchedB[mb][cb]) {
                bool outOfOrder = false;
                for (std::size_t caPrev = 0; caPrev < ca; ++caPrev) {
                    if (untouchedA[ma][caPrev] &&
                        compSigsA[ma][caPrev] == compSigsA[ma][ca] &&
                        untouchedB[mb][compMap[ma][caPrev]] &&
                        cb < compMap[ma][caPrev]) {
                        outOfOrder = true;
                        break;
                    }
                }
                if (outOfOrder) continue;
            }

            // Check self-bonds and bonds to all previously assigned components.
            if (countComponentBondsBetween(infoA, ma, ca, ma, ca) !=
                countComponentBondsBetween(infoB, mb, cb, mb, cb)) {
                continue;
            }
            bool bondsOk = true;
            for (std::size_t prev = 0; prev < flatIdx; ++prev) {
                const auto [ma2, ca2] = compOrder[prev];
                const std::size_t mb2 = molMap[ma2];
                const std::size_t cb2 = compMap[ma2][ca2];
                if (countComponentBondsBetween(infoA, ma, ca, ma2, ca2) !=
                    countComponentBondsBetween(infoB, mb, cb, mb2, cb2)) {
                    bondsOk = false;
                    break;
                }
            }
            if (!bondsOk) continue;

            compUsedB[mb][cb] = true;
            compMap[ma][ca] = cb;
            assignComponents(flatIdx + 1);
            compUsedB[mb][cb] = false;
        }
    };

    std::function<void(std::size_t)> assignMolecules = [&](std::size_t ma) {
        if (results.size() >= kMaxExactIsoResults) return;
        if (ma == numMols) {
            assignComponents(0);
            return;
        }
        for (std::size_t mb = 0; mb < numMols; ++mb) {
            if (molUsedB[mb]) continue;
            if (!(molSigsA[ma] == molSigsB[mb])) continue;
            if (countMoleculeBondsBetween(infoA, ma, ma) !=
                countMoleculeBondsBetween(infoB, mb, mb)) {
                continue;
            }
            bool molBondsOk = true;
            for (std::size_t ma2 = 0; ma2 < ma; ++ma2) {
                if (countMoleculeBondsBetween(infoA, ma, ma2) !=
                    countMoleculeBondsBetween(infoB, mb, molMap[ma2])) {
                    molBondsOk = false;
                    break;
                }
            }
            if (!molBondsOk) continue;

            molUsedB[mb] = true;
            molMap[ma] = mb;
            assignMolecules(ma + 1);
            molUsedB[mb] = false;
        }
    };

    assignMolecules(0);
    return results;
}

double computeRuleSymmetryFactor(
    const std::vector<SpeciesGraph>& reactantPatterns,
    const std::vector<SpeciesGraph>& productPatterns,
    const std::vector<PatternInfo>& reactantInfo,
    const std::vector<PatternInfo>& productInfo,
    const std::vector<std::pair<ReactionRule::ComponentRef, ReactionRule::ComponentRef>>& moleculeMappings,
    const std::map<ReactionRule::ComponentRef, ReactionRule::ComponentRef>& componentMappings,
    const std::vector<std::vector<ReactionRule::ReactionCenterRef>>& reactionCenter,
    const std::vector<std::optional<std::size_t>>& speciesTransportTarget,
    const std::vector<bool>& wholeSpeciesDeleted,
    const std::vector<bool>& reactantMatchOnce) {
    const std::size_t nR = reactantPatterns.size();
    const std::size_t nP = productPatterns.size();
    if (nR == 0) return 1.0;

    // Fast path: a single reactant pattern whose molecules have distinct names
    // and whose components within each molecule have distinct names has only
    // the identity pattern automorphism, so the rule symmetry factor is 1.0.
    if (nR == 1) {
        const auto& mols = reactantInfo[0].molecules;
        bool hasDuplicateName = false;
        for (std::size_t i = 0; i < mols.size() && !hasDuplicateName; ++i) {
            for (std::size_t j = i + 1; j < mols.size(); ++j) {
                if (mols[i].name == mols[j].name) {
                    hasDuplicateName = true;
                    break;
                }
            }
            if (hasDuplicateName) break;
            const auto& comps = mols[i].components;
            for (std::size_t ci = 0; ci < comps.size() && !hasDuplicateName; ++ci) {
                for (std::size_t cj = ci + 1; cj < comps.size(); ++cj) {
                    if (comps[ci].name == comps[cj].name) {
                        hasDuplicateName = true;
                        break;
                    }
                }
            }
        }
        if (!hasDuplicateName) {
            return 1.0;
        }
    }
    const bool allMatchOnce =
        reactantMatchOnce.size() >= nR &&
        std::all_of(reactantMatchOnce.begin(),
                    reactantMatchOnce.begin() + static_cast<std::ptrdiff_t>(nR),
                    [](bool flag) { return flag; });

    // Determine which reactant components are untouched pure-context sites.
    std::vector<std::vector<std::vector<bool>>> untouched(nR);
    for (std::size_t pi = 0; pi < nR; ++pi) {
        const std::size_t nMols = reactantInfo[pi].molecules.size();
        untouched[pi].resize(nMols);
        std::set<std::size_t> rxnCenterMols;
        std::set<std::pair<std::size_t, std::size_t>> rxnCenterComps;
        if (pi < reactionCenter.size()) {
            for (const auto& ref : reactionCenter[pi]) {
                if (ref.isComponent) {
                    rxnCenterComps.insert({ref.moleculeIndex, ref.componentIndex});
                } else {
                    rxnCenterMols.insert(ref.moleculeIndex);
                }
            }
        }
        for (std::size_t mi = 0; mi < nMols; ++mi) {
            const auto& mol = reactantInfo[pi].molecules[mi];
            untouched[pi][mi].assign(mol.components.size(), false);
            if (rxnCenterMols.count(mi) != 0) continue;
            for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
                if (mol.components[ci].partners.empty() &&
                    rxnCenterComps.count({mi, ci}) == 0) {
                    untouched[pi][mi][ci] = true;
                }
            }
        }
    }

    // Compute exact pattern-to-pattern isomorphisms among reactant patterns.
    std::vector<std::vector<std::vector<PatternIsoMap>>> isoMaps(
        nR, std::vector<std::vector<PatternIsoMap>>(nR));
    for (std::size_t i = 0; i < nR; ++i) {
        for (std::size_t j = 0; j < nR; ++j) {
            isoMaps[i][j] = enumerateExactPatternIsos(
                reactantPatterns[i], reactantInfo[i], untouched[i],
                reactantPatterns[j], reactantInfo[j], untouched[j]);
        }
    }

    const auto factorialDouble = [](std::size_t n) -> double {
        double f = 1.0;
        for (std::size_t k = 2; k <= n; ++k) f *= static_cast<double>(k);
        return f;
    };

    // Pure degradation (R1 + R2 + ... -> 0): partition reactant patterns into
    // exact-isomorphism classes (respecting compartments) and divide by prod(c!).
    if (nP == 0) {
        std::vector<bool> visited(nR, false);
        double divisor = 1.0;
        for (std::size_t i = 0; i < nR; ++i) {
            if (visited[i]) continue;
            std::size_t groupSize = 1;
            visited[i] = true;
            for (std::size_t j = i + 1; j < nR; ++j) {
                if (!visited[j] && !isoMaps[i][j].empty()) {
                    visited[j] = true;
                    ++groupSize;
                }
            }
            divisor *= factorialDouble(groupSize);
        }
        return 1.0 / divisor;
    }

    // Build reactant <-> product molecule and component maps.
    using MolKey = std::pair<std::size_t, std::size_t>;
    std::map<MolKey, MolKey> prodMolToReact;
    std::map<MolKey, MolKey> reactMolToProd;
    for (const auto& [pRef, rRef] : moleculeMappings) {
        const MolKey pKey{pRef.patternIndex, pRef.moleculeIndex};
        const MolKey rKey{rRef.patternIndex, rRef.moleculeIndex};
        prodMolToReact[pKey] = rKey;
        reactMolToProd[rKey] = pKey;
    }

    std::map<ReactionRule::ComponentRef, ReactionRule::ComponentRef> reactCompToProd;
    for (const auto& [pRef, rRef] : componentMappings) {
        reactCompToProd[rRef] = pRef;
    }

    // Precompute product signatures and per-product-pattern explicit bond multisets.
    std::vector<std::vector<ExactMolSig>> prodMolSigs(nP);
    std::vector<std::vector<std::vector<ExactCompSig>>> prodCompSigs(nP);
    for (std::size_t pi = 0; pi < nP; ++pi) {
        const std::size_t nM = productInfo[pi].molecules.size();
        prodMolSigs[pi].reserve(nM);
        prodCompSigs[pi].resize(nM);
        for (std::size_t mi = 0; mi < nM; ++mi) {
            const auto& mol = productInfo[pi].molecules[mi];
            prodMolSigs[pi].push_back(makeExactMolSig(mol, productPatterns[pi].getCompartment()));
            prodCompSigs[pi][mi].reserve(mol.components.size());
            for (const auto& comp : mol.components) {
                prodCompSigs[pi][mi].push_back(makeExactCompSig(comp));
            }
        }
    }

    std::map<BondPair, std::size_t> productBondCounts;
    std::vector<std::vector<std::pair<BondPair, std::size_t>>> productPatternBonds(nP);
    for (std::size_t pi = 0; pi < nP; ++pi) {
        std::map<BondPair, std::size_t> localBonds;
        for (std::size_t mi = 0; mi < productInfo[pi].molecules.size(); ++mi) {
            const auto& mol = productInfo[pi].molecules[mi];
            for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
                const ReactionRule::ComponentRef src{pi, mi, ci};
                for (const auto& partner : mol.components[ci].partners) {
                    if (src < partner || src == partner) {
                        const auto bp = canonicalBondPair(src, partner);
                        ++productBondCounts[bp];
                        ++localBonds[bp];
                    }
                }
            }
        }
        productPatternBonds[pi].assign(localBonds.begin(), localBonds.end());
    }

    // Factor RuleGroup and Stab(RxnCntr) exactly as a wreath product over
    // connected rule components (reactant patterns sharing a product pattern).
    // High-stoichiometry metabolic rules (e.g., 25 identical molecules) produce
    // singleton components whose k! permutations are counted analytically
    // instead of being enumerated into memory.
    std::vector<std::size_t> ufParent(nR);
    for (std::size_t i = 0; i < nR; ++i) ufParent[i] = i;
    const auto ufFind = [&](std::size_t x) {
        while (ufParent[x] != x) {
            ufParent[x] = ufParent[ufParent[x]];
            x = ufParent[x];
        }
        return x;
    };
    const auto ufUnion = [&](std::size_t a, std::size_t b) {
        a = ufFind(a);
        b = ufFind(b);
        if (a != b) ufParent[b] = a;
    };

    std::vector<std::vector<std::size_t>> prodToReactPats(nP);
    for (const auto& [pRef, rRef] : moleculeMappings) {
        if (pRef.patternIndex < nP && rRef.patternIndex < nR) {
            prodToReactPats[pRef.patternIndex].push_back(rRef.patternIndex);
        }
    }
    for (std::size_t ppi = 0; ppi < nP; ++ppi) {
        auto& rpats = prodToReactPats[ppi];
        std::sort(rpats.begin(), rpats.end());
        rpats.erase(std::unique(rpats.begin(), rpats.end()), rpats.end());
        for (std::size_t k = 1; k < rpats.size(); ++k) {
            ufUnion(rpats[0], rpats[k]);
        }
    }

    struct RuleComponent {
        std::vector<std::size_t> reactPats;
        std::vector<std::size_t> prodPats;
        bool hasUnmappedProdMol = false;
        bool hasCenter = false;
    };
    std::map<std::size_t, RuleComponent> compByRoot;
    for (std::size_t rpi = 0; rpi < nR; ++rpi) {
        auto& comp = compByRoot[ufFind(rpi)];
        comp.reactPats.push_back(rpi);
        const bool hasRxnCenter = (rpi < reactionCenter.size() && !reactionCenter[rpi].empty());
        const bool hasTransport = (rpi < speciesTransportTarget.size() && speciesTransportTarget[rpi].has_value());
        const bool hasWholeDel = (rpi < wholeSpeciesDeleted.size() && wholeSpeciesDeleted[rpi]);
        if (hasRxnCenter || hasTransport || hasWholeDel) {
            comp.hasCenter = true;
        }
    }
    for (std::size_t ppi = 0; ppi < nP; ++ppi) {
        if (prodToReactPats[ppi].empty()) continue;
        auto& comp = compByRoot[ufFind(prodToReactPats[ppi][0])];
        comp.prodPats.push_back(ppi);
        for (std::size_t mi = 0; mi < productInfo[ppi].molecules.size(); ++mi) {
            if (prodMolToReact.count({ppi, mi}) == 0) {
                comp.hasUnmappedProdMol = true;
            }
        }
    }

    std::vector<RuleComponent> components;
    components.reserve(compByRoot.size());
    for (auto& [root, comp] : compByRoot) {
        (void)root;
        components.push_back(std::move(comp));
    }

    struct ComponentIsoStats {
        std::size_t autCount = 0;
        std::size_t stabCount = 0;
        std::size_t patPermCount = 0;
    };

    const auto inspectComponentPair = [&](const RuleComponent& src,
                                          const RuleComponent& dst,
                                          bool selfCheck,
                                          bool stopOnFirst) -> ComponentIsoStats {
        ComponentIsoStats stats;
        const std::size_t mR = src.reactPats.size();
        const std::size_t mP = src.prodPats.size();
        if (mR != dst.reactPats.size() || mP != dst.prodPats.size()) {
            return stats;
        }
        if (!selfCheck && (src.hasUnmappedProdMol || dst.hasUnmappedProdMol)) {
            return stats;
        }

        std::vector<std::size_t> localPerm(mR, 0);
        std::vector<bool> localUsed(mR, false);
        std::vector<const PatternIsoMap*> localIsos(mR, nullptr);
        std::vector<std::size_t> globalPerm(nR, 0);
        std::vector<const PatternIsoMap*> globalIsos(nR, nullptr);
        std::set<std::vector<std::size_t>> localPatPerms;
        bool done = false;

        const auto evalLocal = [&]() {
            const auto mapReactMol = [&](const MolKey& r) -> MolKey {
                const std::size_t p2 = globalPerm[r.first];
                const std::size_t m2 = globalIsos[r.first]->molMap[r.second];
                return {p2, m2};
            };
            const auto mapReactComp = [&](const ReactionRule::ComponentRef& r) -> ReactionRule::ComponentRef {
                const std::size_t p2 = globalPerm[r.patternIndex];
                const std::size_t m2 = globalIsos[r.patternIndex]->molMap[r.moleculeIndex];
                const std::size_t c2 = globalIsos[r.patternIndex]->compMap[r.moleculeIndex][r.componentIndex];
                return {p2, m2, c2};
            };

            // 1. Preserve surviving vs deleted molecules and components.
            for (const std::size_t pi : src.reactPats) {
                for (std::size_t mi = 0; mi < reactantInfo[pi].molecules.size(); ++mi) {
                    const MolKey rMol{pi, mi};
                    const MolKey rMolImg = mapReactMol(rMol);
                    if ((reactMolToProd.count(rMol) != 0) != (reactMolToProd.count(rMolImg) != 0)) {
                        return;
                    }
                    for (std::size_t ci = 0; ci < reactantInfo[pi].molecules[mi].components.size(); ++ci) {
                        const ReactionRule::ComponentRef rComp{pi, mi, ci};
                        const ReactionRule::ComponentRef rCompImg = mapReactComp(rComp);
                        if ((reactCompToProd.count(rComp) != 0) != (reactCompToProd.count(rCompImg) != 0)) {
                            return;
                        }
                    }
                }
            }

            // 2. Construct induced product molecule mapping between src.prodPats and dst.prodPats.
            std::map<MolKey, MolKey> betaMol;
            std::set<MolKey> betaMolImages;
            std::map<std::size_t, std::size_t> prodPatImage;
            std::set<std::size_t> prodPatImageUsed;
            for (const std::size_t pi : src.prodPats) {
                for (std::size_t mi = 0; mi < productInfo[pi].molecules.size(); ++mi) {
                    const MolKey pMol{pi, mi};
                    MolKey img = pMol;
                    const auto invIt = prodMolToReact.find(pMol);
                    if (invIt != prodMolToReact.end()) {
                        const auto fwdIt = reactMolToProd.find(mapReactMol(invIt->second));
                        if (fwdIt == reactMolToProd.end()) return;
                        img = fwdIt->second;
                    }
                    if (!betaMolImages.insert(img).second) return;
                    if (!(prodMolSigs[pMol.first][pMol.second] == prodMolSigs[img.first][img.second])) {
                        return;
                    }
                    const auto patIt = prodPatImage.find(pi);
                    if (patIt == prodPatImage.end()) {
                        if (!prodPatImageUsed.insert(img.first).second) return;
                        if (productPatterns[pi].getCompartment() != productPatterns[img.first].getCompartment() ||
                            productPatterns[pi].isCompartmentPrefix() != productPatterns[img.first].isCompartmentPrefix() ||
                            productInfo[pi].molecules.size() != productInfo[img.first].molecules.size()) {
                            return;
                        }
                        prodPatImage[pi] = img.first;
                    } else if (patIt->second != img.first) {
                        return;
                    }
                    betaMol[pMol] = img;
                }
            }

            // 3. Construct induced product component mapping.
            std::map<ReactionRule::ComponentRef, ReactionRule::ComponentRef> betaComp;
            std::set<ReactionRule::ComponentRef> betaCompImages;
            std::vector<ReactionRule::ComponentRef> productOnlyComps;
            for (const std::size_t pi : src.prodPats) {
                for (std::size_t mi = 0; mi < productInfo[pi].molecules.size(); ++mi) {
                    const MolKey pMol{pi, mi};
                    const MolKey pMolImg = betaMol.at(pMol);
                    const bool isNewMol = (prodMolToReact.count(pMol) == 0);
                    for (std::size_t ci = 0; ci < productInfo[pi].molecules[mi].components.size(); ++ci) {
                        const ReactionRule::ComponentRef pComp{pi, mi, ci};
                        const auto invIt = componentMappings.find(pComp);
                        if (invIt != componentMappings.end()) {
                            const auto fwdIt = reactCompToProd.find(mapReactComp(invIt->second));
                            if (fwdIt == reactCompToProd.end()) return;
                            const auto& img = fwdIt->second;
                            if (img.patternIndex != pMolImg.first || img.moleculeIndex != pMolImg.second) {
                                return;
                            }
                            if (!betaCompImages.insert(img).second) return;
                            if (!(prodCompSigs[pi][mi][ci] ==
                                  prodCompSigs[img.patternIndex][img.moleculeIndex][img.componentIndex])) {
                                return;
                            }
                            betaComp[pComp] = img;
                        } else if (isNewMol) {
                            if (!betaCompImages.insert(pComp).second) return;
                            betaComp[pComp] = pComp;
                        } else {
                            productOnlyComps.push_back(pComp);
                        }
                    }
                }
            }
            for (const auto& pComp : productOnlyComps) {
                const MolKey pMolImg = betaMol.at({pComp.patternIndex, pComp.moleculeIndex});
                const auto& sig = prodCompSigs[pComp.patternIndex][pComp.moleculeIndex][pComp.componentIndex];
                bool matched = false;
                const auto& targetMol = productInfo[pMolImg.first].molecules[pMolImg.second];
                for (std::size_t ci = 0; ci < targetMol.components.size(); ++ci) {
                    const ReactionRule::ComponentRef cand{pMolImg.first, pMolImg.second, ci};
                    if (betaCompImages.count(cand) != 0) continue;
                    if (!(sig == prodCompSigs[pMolImg.first][pMolImg.second][ci])) continue;
                    betaCompImages.insert(cand);
                    betaComp[pComp] = cand;
                    matched = true;
                    break;
                }
                if (!matched) return;
            }

            // 4. Verify explicit bonds within src.prodPats are preserved with identical multiplicities.
            for (const std::size_t pi : src.prodPats) {
                for (const auto& [bond, count] : productPatternBonds[pi]) {
                    const auto img1 = betaComp.at(bond.first);
                    const auto img2 = betaComp.at(bond.second);
                    const auto found = productBondCounts.find(canonicalBondPair(img1, img2));
                    if (found == productBondCounts.end() || found->second != count) {
                        return;
                    }
                }
            }

            // Valid component isomorphism!
            ++stats.autCount;
            if (stopOnFirst) {
                done = true;
                return;
            }
            if (allMatchOnce) {
                localPatPerms.insert(localPerm);
            }
            if (selfCheck) {
                bool fixesCenter = true;
                for (const std::size_t pi : src.reactPats) {
                    const bool isWholeDel = (pi < wholeSpeciesDeleted.size() && wholeSpeciesDeleted[pi]);
                    const bool isMatchOncePat = (pi < reactantMatchOnce.size() && reactantMatchOnce[pi]);
                    if ((pi < speciesTransportTarget.size() && speciesTransportTarget[pi].has_value()) ||
                        isWholeDel || isMatchOncePat) {
                        if (globalPerm[pi] != pi) {
                            fixesCenter = false;
                            break;
                        }
                        if (isWholeDel || isMatchOncePat) {
                            continue;
                        }
                    }
                    if (pi < reactionCenter.size()) {
                        for (const auto& ref : reactionCenter[pi]) {
                            if (ref.isComponent) {
                                const ReactionRule::ComponentRef orig{pi, ref.moleculeIndex, ref.componentIndex};
                                if (!(mapReactComp(orig) == orig)) {
                                    fixesCenter = false;
                                    break;
                                }
                            } else {
                                const MolKey orig{pi, ref.moleculeIndex};
                                if (mapReactMol(orig) != orig) {
                                    fixesCenter = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!fixesCenter) break;
                }
                if (fixesCenter) {
                    ++stats.stabCount;
                }
            }
        };

        std::function<void(std::size_t)> chooseIsos = [&](std::size_t idx) {
            if (done) return;
            if (idx == mR) {
                evalLocal();
                return;
            }
            const std::size_t srcPat = src.reactPats[idx];
            const std::size_t dstPat = localPerm[idx];
            for (const auto& iso : isoMaps[srcPat][dstPat]) {
                localIsos[idx] = &iso;
                globalIsos[srcPat] = &iso;
                chooseIsos(idx + 1);
                if (done) return;
            }
        };

        std::function<void(std::size_t)> choosePatternPerm = [&](std::size_t idx) {
            if (done) return;
            if (idx == mR) {
                chooseIsos(0);
                return;
            }
            const std::size_t srcPat = src.reactPats[idx];
            for (std::size_t j = 0; j < mR; ++j) {
                if (localUsed[j]) continue;
                const std::size_t dstPat = dst.reactPats[j];
                if (isoMaps[srcPat][dstPat].empty()) continue;
                localUsed[j] = true;
                localPerm[idx] = dstPat;
                globalPerm[srcPat] = dstPat;
                choosePatternPerm(idx + 1);
                localUsed[j] = false;
                if (done) return;
            }
        };

        choosePatternPerm(0);
        stats.patPermCount = localPatPerms.size();
        return stats;
    };

    // Partition components into exact rule-isomorphism classes and multiply
    // wreath-product contributions analytically.
    const std::size_t nComp = components.size();
    std::vector<bool> compVisited(nComp, false);
    double orbitSize = 1.0;
    double patternSym = 1.0;
    for (std::size_t i = 0; i < nComp; ++i) {
        if (compVisited[i]) continue;
        compVisited[i] = true;
        std::size_t classSize = 1;
        for (std::size_t j = i + 1; j < nComp; ++j) {
            if (compVisited[j]) continue;
            const auto pairStats = inspectComponentPair(
                components[i], components[j], /*selfCheck=*/false, /*stopOnFirst=*/true);
            if (pairStats.autCount > 0) {
                compVisited[j] = true;
                ++classSize;
            }
        }
        const auto selfStats = inspectComponentPair(
            components[i], components[i], /*selfCheck=*/true, /*stopOnFirst=*/false);
        const double classFactorial = factorialDouble(classSize);
        if (allMatchOnce) {
            const double localPatSym = static_cast<double>(std::max<std::size_t>(1, selfStats.patPermCount));
            patternSym *= classFactorial * std::pow(localPatSym, static_cast<double>(classSize));
        } else if (components[i].hasCenter) {
            const double localOrbit = (selfStats.autCount > 0 && selfStats.stabCount > 0)
                ? (static_cast<double>(selfStats.autCount) / static_cast<double>(selfStats.stabCount))
                : 1.0;
            orbitSize *= classFactorial * std::pow(localOrbit, static_cast<double>(classSize));
        }
    }

    if (allMatchOnce) {
        // MatchOnce suppresses intra-pattern multiplicity (at most 1 embedding
        // per species per pattern), leaving only inter-pattern symmetries.
        return 1.0 / std::max(1.0, patternSym);
    }

    // Pure-context reactant patterns: no reaction center, no species-level
    // transport, and not whole-species deleted.
    std::vector<std::size_t> pureContextPatterns;
    for (std::size_t pi = 0; pi < nR; ++pi) {
        const bool hasCenter = (pi < reactionCenter.size() && !reactionCenter[pi].empty());
        const bool hasTransport = (pi < speciesTransportTarget.size() && speciesTransportTarget[pi].has_value());
        const bool hasWholeDel = (pi < wholeSpeciesDeleted.size() && wholeSpeciesDeleted[pi]);
        if (!hasCenter && !hasTransport && !hasWholeDel) {
            pureContextPatterns.push_back(pi);
        }
    }
    double crgPermutations = 1.0;
    std::vector<bool> ctxVisited(pureContextPatterns.size(), false);
    for (std::size_t a = 0; a < pureContextPatterns.size(); ++a) {
        if (ctxVisited[a]) continue;
        std::size_t groupSize = 1;
        ctxVisited[a] = true;
        for (std::size_t b = a + 1; b < pureContextPatterns.size(); ++b) {
            if (!ctxVisited[b] &&
                !isoMaps[pureContextPatterns[a]][pureContextPatterns[b]].empty()) {
                ctxVisited[b] = true;
                ++groupSize;
            }
        }
        crgPermutations *= factorialDouble(groupSize);
    }

    return 1.0 / (orbitSize * crgPermutations);
}

// Check if two compartments are compatible for a bond between them.
// Same compartment, or one is a surface adjacent to the other's volume.
bool bondCompatibleCompartments(const std::string& comp1, const std::string& comp2) {
    if (comp1 == comp2) return true;
    if (comp1.empty() || comp2.empty()) return true;
    auto dim1 = g_compartmentDimensions.find(comp1);
    auto dim2 = g_compartmentDimensions.find(comp2);
    if (dim1 == g_compartmentDimensions.end() || dim2 == g_compartmentDimensions.end()) return true;
    if (dim1->second == 2 && dim2->second == 3) return isAdjacentToSurface(comp2, comp1);
    if (dim1->second == 3 && dim2->second == 2) return isAdjacentToSurface(comp1, comp2);
    return false; // same dimension but different compartment
}

// Verify bond topology of a product graph (Perl's verifyTopology).
bool verifyBondTopology(const BNGcore::PatternGraph& graph) {
    if (g_compartmentDimensions.empty()) return true;
    for (auto nodeIter = graph.begin(); nodeIter != graph.end(); ++nodeIter) {
        if (!isMoleculeNode(**nodeIter)) continue;
        const auto& comp1 = (*nodeIter)->get_compartment();
        if (comp1.empty()) continue;
        for (auto ce = (*nodeIter)->edges_out_begin(); ce != (*nodeIter)->edges_out_end(); ++ce) {
            if (!isComponentNode(**ce)) continue;
            for (auto be = (*ce)->edges_out_begin(); be != (*ce)->edges_out_end(); ++be) {
                if (!isBondNode(**be)) continue;
                if (!((*be)->get_state() == BNGcore::BOUND_STATE)) continue;
                for (auto pce = (*be)->edges_in_begin(); pce != (*be)->edges_in_end(); ++pce) {
                    if (*pce == *ce) continue;
                    for (auto pme = (*pce)->edges_in_begin(); pme != (*pce)->edges_in_end(); ++pme) {
                        if (!isMoleculeNode(**pme)) continue;
                        const auto& comp2 = (*pme)->get_compartment();
                        if (comp2.empty()) continue;
                        if (!bondCompatibleCompartments(comp1, comp2)) return false;
                    }
                }
            }
        }
    }
    return true;
}

} // namespace

double identicalReactantPatternPermutationFactor(
    const std::vector<SpeciesGraph>& patterns) {
    std::unordered_map<std::string, std::size_t> counts;
    double factor = 1.0;
    for (const auto& pattern : patterns) {
        std::string key = pattern.canonicalLabel();
        key += "|comp:" + pattern.getCompartment();
        key += pattern.isCompartmentPrefix() ? "|P" : "|S";
        key += "|dedup:" + pattern.toStringForDedup();
        const auto count = ++counts[key];
        factor /= static_cast<double>(count);
    }
    return factor;
}

// Pattern metadata points into the immutable rule pattern graphs. Keeping it
// per rule avoids rebuilding the same molecule/component descriptions for
// every embedding search and generated reaction.
struct ReactantMatchPlan {
    struct MolReq {
        const BNGcore::NodeType* type;
        uint64_t typeHash;
        std::size_t needed;
    };
    struct StatefulCompReq {
        const BNGcore::Node* node;
        const BNGcore::NodeType* type;
        uint64_t typeHash;
        const BNGcore::StateType* stateType;
        const BNGcore::LabelState* labelState;
    };
    struct NodeCheck {
        bool isMol = false;
        bool isComp = false;
        // 0 = exact bond count, 1 = at least (!+), 2 = any (!?)
        uint8_t bondMode = 0;
        std::size_t patternBondCount = 0;
        const std::string* requiredComp = nullptr;
    };
    struct RxnCenterRow {
        std::size_t rowIdx = 0;
        std::size_t molIdx = 0;
        uint8_t isComp = 0;
        std::size_t compIdx = 0;
    };
    struct DeletedPairSpec {
        std::size_t molA = 0;
        std::size_t compA = 0;
        std::size_t molB = 0;
        std::size_t compB = 0;
        std::size_t deletes = 0;
        bool multiSideBond = false;
        std::vector<std::size_t> sharedBondRows;
    };
    struct MolRow {
        std::size_t rowIdx = 0;
        std::size_t molIdx = 0;
    };

    std::vector<MolReq> molReqs;
    std::vector<StatefulCompReq> requiredStatefulComps;
    std::size_t requiredExplicitBoundBonds = 0;
    std::size_t minBoundBondsNeeded = 0;
    bool needsAnyBoundBond = false;
    std::vector<NodeCheck> nodeChecks;
    std::vector<RxnCenterRow> rxnCenterRows;
    std::vector<DeletedPairSpec> deletedPairs;
    std::vector<MolRow> molRows;
};

struct ReactionRule::PatternCache {
    std::vector<PatternInfo> reactantInfo;
    std::vector<PatternInfo> productInfo;
    std::vector<std::optional<std::size_t>> speciesTransportTarget;
    double ruleSymmetryFactor = 1.0;
    std::string wildcardBondBreakError;
    // Rule-constant metadata precomputed in initialize() to avoid per-reaction recomputation.
    std::string baseRateLawStr;
    bool hasTotalRateModifier = false;
    bool hasDeleteMoleculesModifier = false;
    bool hasMoveConnectedModifier = false;
    bool hasAddMoleculeOp = false;
    bool hasDeleteMoleculeOp = false;
    bool isPureBondRule = true;
    std::vector<bool> deletesWholePattern;
    std::vector<std::vector<std::optional<ComponentRef>>> prodMolToReactRef;
    std::vector<ReactantMatchPlan> reactantMatchPlans;
};

struct ReactionRule::ExecutionState::Impl {
    const ReactionRule* owner = nullptr;
    std::vector<std::vector<EmbeddingResult>> patternMatches;
    bool matchesInitialized = false;
    bool synthesisApplied = false;
    std::size_t lastSpeciesListCapacity = 0;
    std::vector<std::size_t> lastProcessedInIteration;
    std::vector<std::uint32_t> alreadySearchedEpoch;
    std::uint32_t searchEpoch = 0;
    std::unique_ptr<ReactionRule> reverseRule;
    std::unique_ptr<ExecutionState> reverseState;
};

ReactionRule::ExecutionState::ExecutionState()
    : impl_(std::make_unique<Impl>()) {}

ReactionRule::ExecutionState::~ExecutionState() = default;
ReactionRule::ExecutionState::ExecutionState(ExecutionState&&) noexcept = default;
ReactionRule::ExecutionState& ReactionRule::ExecutionState::operator=(ExecutionState&&) noexcept = default;

ReactionRule::~ReactionRule() = default;
ReactionRule::ReactionRule(ReactionRule&&) noexcept = default;
ReactionRule& ReactionRule::operator=(ReactionRule&&) noexcept = default;

bool ReactionRule::ComponentRef::operator==(const ComponentRef& other) const {
    return std::tie(patternIndex, moleculeIndex, componentIndex) ==
           std::tie(other.patternIndex, other.moleculeIndex, other.componentIndex);
}

bool ReactionRule::ComponentRef::operator<(const ComponentRef& other) const {
    return std::tie(patternIndex, moleculeIndex, componentIndex) <
           std::tie(other.patternIndex, other.moleculeIndex, other.componentIndex);
}

ReactionRule::ReactionRule(
    std::string ruleName,
    std::string label,
    std::vector<std::string> reactants,
    std::vector<std::string> products,
    std::vector<Expression> rates,
    std::vector<std::string> modifiers,
    bool bidirectional,
    std::vector<SpeciesGraph> reactantPatterns,
    std::vector<SpeciesGraph> productPatterns)
    : ReactionRule(
          std::move(ruleName), std::move(label), std::move(reactants),
          std::move(products), std::move(rates), std::move(modifiers),
          bidirectional, std::move(reactantPatterns),
          std::move(productPatterns), true) {}

ReactionRule ReactionRule::fromResolvedPatterns(
    std::string ruleName,
    std::string label,
    std::vector<Expression> rates,
    std::vector<SpeciesGraph> reactantPatterns,
    std::vector<SpeciesGraph> productPatterns,
    bool bidirectional) {
    std::vector<std::string> reactants(reactantPatterns.size());
    std::vector<std::string> products(productPatterns.size());
    return ReactionRule(
        std::move(ruleName), std::move(label), std::move(reactants),
        std::move(products), std::move(rates), {}, bidirectional,
        std::move(reactantPatterns), std::move(productPatterns), false);
}

ReactionRule::ReactionRule(
    std::string ruleName,
    std::string label,
    std::vector<std::string> reactants,
    std::vector<std::string> products,
    std::vector<Expression> rates,
    std::vector<std::string> modifiers,
    bool bidirectional,
    std::vector<SpeciesGraph> reactantPatterns,
    std::vector<SpeciesGraph> productPatterns,
    bool parseTextModifiers)
    : ruleName_(std::move(ruleName)),
      label_(std::move(label)),
      reactants_(std::move(reactants)),
      products_(std::move(products)),
      rates_(std::move(rates)),
      modifiers_(std::move(modifiers)),
      bidirectional_(bidirectional),
      drivingWork_(Expression::number(0.0)),
      reactantPatterns_(std::move(reactantPatterns)),
      productPatterns_(std::move(productPatterns)) {
    if (parseTextModifiers) parseReactantFilters();
    initialize();
}

const std::string& ReactionRule::getRuleName() const {
    return ruleName_;
}

void ReactionRule::setRuleName(std::string ruleName) {
    ruleName_ = std::move(ruleName);
}

const std::string& ReactionRule::getLabel() const {
    return label_;
}

void ReactionRule::setLabel(std::string label) {
    label_ = std::move(label);
}

const std::vector<std::string>& ReactionRule::getReactants() const {
    return reactants_;
}

const std::vector<std::string>& ReactionRule::getProducts() const {
    return products_;
}

const std::vector<Expression>& ReactionRule::getRates() const {
    return rates_;
}

const std::vector<std::string>& ReactionRule::getModifiers() const {
    return modifiers_;
}

bool ReactionRule::isBidirectional() const {
    return bidirectional_;
}

const std::optional<Expression>& ReactionRule::getDelayExpression() const {
    return delayExpression_;
}

bool ReactionRule::isNonConsuming() const {
    return nonConsuming_;
}

void ReactionRule::setDelay(Expression expression, bool nonConsuming) {
    delayExpression_ = std::move(expression);
    nonConsuming_ = nonConsuming;
}

bool ReactionRule::hasDrivingWork() const {
    return hasDrivingWork_;
}

const Expression& ReactionRule::drivingWorkExpression() const {
    // Zero is the neutral element: dG - 0 recovers the undriven rate pair, so
    // callers that do not check hasDrivingWork() still get correct kinetics.
    return drivingWork_;
}

void ReactionRule::setDrivingWorkExpression(Expression expression) {
    drivingWork_ = std::move(expression);
    hasDrivingWork_ = true;
}

void ReactionRule::clearDrivingWork() {
    drivingWork_ = Expression::number(0.0);
    hasDrivingWork_ = false;
}

const std::vector<SpeciesGraph>& ReactionRule::getReactantPatterns() const {
    return reactantPatterns_;
}

const std::vector<SpeciesGraph>& ReactionRule::getProductPatterns() const {
    return productPatterns_;
}

bool ReactionRule::hasAnyPatternMatchOnce() const {
    for (const auto& pattern : reactantPatterns_) {
        if (pattern.isMatchOnce()) return true;
    }
    for (const auto& pattern : productPatterns_) {
        if (pattern.isMatchOnce()) return true;
    }
    return false;
}

bool ReactionRule::isReactantMatchOnce(std::size_t patternIndex) const {
    if (patternIndex >= reactantPatterns_.size()) return false;
    if (reactantPatterns_[patternIndex].isMatchOnce()) return true;
    return !hasAnyPatternMatchOnce() && hasModifier(modifiers_, "matchonce");
}

bool ReactionRule::isProductMatchOnce(std::size_t patternIndex) const {
    if (patternIndex >= productPatterns_.size()) return false;
    return productPatterns_[patternIndex].isMatchOnce();
}

const std::vector<ReactionRule::TransformOp>& ReactionRule::getOperations() const {
    return operations_;
}

const std::vector<std::pair<ReactionRule::ComponentRef, ReactionRule::ComponentRef>>&
ReactionRule::getMoleculeMappings() const {
    return moleculeMappings_;
}

const std::map<ReactionRule::ComponentRef, ReactionRule::ComponentRef>&
ReactionRule::getComponentMappings() const {
    return componentMappings_;
}

std::vector<std::pair<ReactionRule::ComponentRef, ReactionRule::ComponentRef>>
ReactionRule::getCrossBonds() const {
    std::vector<std::pair<ComponentRef, ComponentRef>> result;
    result.reserve(crossBonds_.size());
    for (const auto& bond : crossBonds_) {
        result.emplace_back(bond.reactantComponent, bond.productComponent);
    }
    return result;
}

std::vector<std::pair<ReactionRule::ComponentRef, ReactionRule::ComponentRef>>
ReactionRule::getNewMoleculeBonds() const {
    std::vector<std::pair<ComponentRef, ComponentRef>> result;
    result.reserve(newMoleculeBonds_.size());
    for (const auto& bond : newMoleculeBonds_) {
        result.emplace_back(bond.productComponent1, bond.productComponent2);
    }
    return result;
}

bool ReactionRule::patternMatchesSpecies(
    const SpeciesGraph& patternSpecies,
    const SpeciesGraph& species) {
    return core::patternMatchesSpecies(patternSpecies, species);
}

std::size_t ReactionRule::countPatternMatches(
    const SpeciesGraph& patternSpecies,
    const BNGcore::PatternGraph& target) {
    return core::countPatternMatches(patternSpecies, target);
}

std::size_t ReactionRule::countPatternMatchesForScopedMolecule(
    const SpeciesGraph& patternSpecies,
    const SpeciesGraph& species,
    const BNGcore::Node* scopedMolecule) {
    return core::countPatternMatchesForScopedMolecule(
        patternSpecies, species, scopedMolecule);
}

std::size_t ReactionRule::countPatternMatchesForScopedMolecule(
    const SpeciesGraph& patternSpecies,
    const BNGcore::PatternGraph& target,
    const BNGcore::Node* scopedMolecule) {
    return core::countPatternMatchesForScopedMolecule(
        patternSpecies, target, scopedMolecule);
}

ReactionRule::ExecutionState& ReactionRule::compatibilityState() const {
    if (!compatibilityState_) {
        compatibilityState_ = std::make_unique<ExecutionState>();
    }
    return *compatibilityState_;
}

std::unique_ptr<ReactionRule::ExecutionState> ReactionRule::createExecutionState() const {
    return std::make_unique<ExecutionState>();
}

void ReactionRule::prepareExecutionState(ExecutionState& state) const {
    if (!state.impl_) {
        state.impl_ = std::make_unique<ExecutionState::Impl>();
    }
    if (state.impl_->owner != this) {
        state.impl_->owner = this;
        state.impl_->patternMatches.clear();
        state.impl_->matchesInitialized = false;
        state.impl_->lastSpeciesListCapacity = 0;
        state.impl_->lastProcessedInIteration.clear();
        state.impl_->synthesisApplied = false;
        state.impl_->reverseRule.reset();
        state.impl_->reverseState.reset();
    }
    if (state.impl_->patternMatches.size() != reactantPatterns_.size()) {
        state.impl_->patternMatches.assign(reactantPatterns_.size(), {});
        state.impl_->matchesInitialized = false;
        state.impl_->lastSpeciesListCapacity = 0;
        state.impl_->lastProcessedInIteration.clear();
        state.impl_->synthesisApplied = false;
    }
}

void ReactionRule::initialize() {
    // Initialization replaces the compiled rule metadata; any legacy wrapper
    // context is now stale and must not retain matches for the old definition.
    compatibilityState_.reset();
    patternCache_ = std::make_unique<PatternCache>();
    patternCache_->reactantInfo = describePatterns(reactantPatterns_);
    patternCache_->productInfo = describePatterns(productPatterns_);
    patternCache_->baseRateLawStr = rates_.empty() ? "0" : rates_.front().toString();
    patternCache_->hasTotalRateModifier = hasModifier(modifiers_, "totalrate");
    patternCache_->hasDeleteMoleculesModifier = hasModifier(modifiers_, "deletemolecules");
    patternCache_->hasMoveConnectedModifier = hasModifier(modifiers_, "moveconnected");

    const auto finalizeRuleMetadataCache = [&]() {
        patternCache_->hasAddMoleculeOp = false;
        patternCache_->hasDeleteMoleculeOp = false;
        patternCache_->isPureBondRule = true;
        for (const auto& op : operations_) {
            if (op.type == TransformOp::Type::AddMolecule) {
                patternCache_->hasAddMoleculeOp = true;
                patternCache_->isPureBondRule = false;
            } else if (op.type == TransformOp::Type::DeleteMolecule) {
                patternCache_->hasDeleteMoleculeOp = true;
                patternCache_->isPureBondRule = false;
            }
        }
        patternCache_->deletesWholePattern.assign(reactantPatterns_.size(), false);
        for (std::size_t pi = 0; pi < reactantPatterns_.size(); ++pi) {
            patternCache_->deletesWholePattern[pi] = deletesWholeReactantPattern(pi);
        }
        patternCache_->prodMolToReactRef.assign(patternCache_->productInfo.size(), {});
        for (std::size_t pi = 0; pi < patternCache_->productInfo.size(); ++pi) {
            patternCache_->prodMolToReactRef[pi].assign(
                patternCache_->productInfo[pi].molecules.size(), std::nullopt);
        }
        for (const auto& [pRef, rRef] : moleculeMappings_) {
            if (pRef.patternIndex < patternCache_->prodMolToReactRef.size() &&
                pRef.moleculeIndex < patternCache_->prodMolToReactRef[pRef.patternIndex].size()) {
                patternCache_->prodMolToReactRef[pRef.patternIndex][pRef.moleculeIndex] = rRef;
            }
        }
        patternCache_->reactantMatchPlans.assign(reactantPatterns_.size(), {});
        for (std::size_t pi = 0; pi < reactantPatterns_.size(); ++pi) {
            auto& plan = patternCache_->reactantMatchPlans[pi];
            const auto& patGraph = reactantPatterns_[pi].getGraph();
            const auto& pNodes = patGraph.node_vector();
            const std::size_t pa = pNodes.size();
            plan.nodeChecks.resize(pa);

            auto findRow = [&](const BNGcore::Node* target) -> std::size_t {
                for (std::size_t r = 0; r < pa; ++r) {
                    if (pNodes[r] == target) return r;
                }
                return static_cast<std::size_t>(-1);
            };

            std::size_t molIdxCounter = 0;
            for (std::size_t r = 0; r < pa; ++r) {
                const BNGcore::Node* pNode = pNodes[r];
                auto& chk = plan.nodeChecks[r];
                if (isBondNode(*pNode)) {
                    if (!pNode->get_state().is_wildcard() &&
                        pNode->get_state() == BNGcore::BOUND_STATE) {
                        plan.needsAnyBoundBond = true;
                        if (pNode->in_degree() >= 2) {
                            ++plan.requiredExplicitBoundBonds;
                        }
                    }
                } else if (isMoleculeNode(*pNode)) {
                    chk.isMol = true;
                    if (!pNode->get_compartment().empty()) {
                        chk.requiredComp = &pNode->get_compartment();
                    }
                    plan.molRows.push_back({r, molIdxCounter++});
                    const BNGcore::NodeType* mt = &pNode->get_type();
                    bool found = false;
                    for (auto& req : plan.molReqs) {
                        if (req.type == mt || *req.type == *mt) {
                            ++req.needed;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        plan.molReqs.push_back({mt, mt->type_hash(), 1});
                    }
                } else {
                    chk.isComp = true;
                    if (!pNode->get_state().is_wildcard() &&
                        !pNode->get_state().get_BNG2_string().empty()) {
                        const auto& st = pNode->get_state();
                        const auto* nt = &pNode->get_type();
                        plan.requiredStatefulComps.push_back({
                            pNode,
                            nt,
                            nt->type_hash(),
                            &st.get_type(),
                            st.asLabelState()
                        });
                    }
                    bool hasAnyWild = false;
                    bool hasBoundWild = false;
                    std::size_t bondCount = 0;
                    for (auto edge = pNode->edges_out_begin();
                         edge != pNode->edges_out_end(); ++edge) {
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
                }
            }
            plan.minBoundBondsNeeded = plan.needsAnyBoundBond
                ? std::max<std::size_t>(1, plan.requiredExplicitBoundBonds)
                : 0;

            if (pi < reactionCenter_.size() && pi < patternCache_->reactantInfo.size()) {
                const auto& rInfo = patternCache_->reactantInfo;
                for (const auto& ref : reactionCenter_[pi]) {
                    const BNGcore::Node* sourceNode = ref.isComponent
                        ? rInfo.at(ref.patternIndex).molecules.at(ref.moleculeIndex).components.at(ref.componentIndex).node
                        : rInfo.at(ref.patternIndex).molecules.at(ref.moleculeIndex).node;
                    const std::size_t rowIdx = findRow(sourceNode);
                    if (rowIdx != static_cast<std::size_t>(-1)) {
                        plan.rxnCenterRows.push_back({
                            rowIdx,
                            ref.moleculeIndex,
                            static_cast<uint8_t>(ref.isComponent ? 1 : 0),
                            ref.componentIndex
                        });
                    }
                }

                struct PairCount {
                    ComponentRef a;
                    ComponentRef b;
                    std::size_t deletes = 0;
                };
                std::vector<PairCount> deletedPairs;
                for (const auto& op : operations_) {
                    if (op.type != TransformOp::Type::DeleteBond ||
                        op.source.patternIndex != pi ||
                        op.partner.patternIndex != pi) {
                        continue;
                    }
                    auto a = op.source;
                    auto b = op.partner;
                    if (b < a) std::swap(a, b);
                    auto it = std::find_if(deletedPairs.begin(), deletedPairs.end(),
                        [&](const PairCount& p) { return p.a == a && p.b == b; });
                    if (it == deletedPairs.end()) {
                        deletedPairs.push_back({a, b, 1});
                    } else {
                        ++it->deletes;
                    }
                }
                std::sort(deletedPairs.begin(), deletedPairs.end(),
                    [](const PairCount& lhs, const PairCount& rhs) {
                        return std::tie(lhs.a, lhs.b) < std::tie(rhs.a, rhs.b);
                    });
                const auto& info = rInfo.at(pi);
                for (const auto& pair : deletedPairs) {
                    if (pair.a.moleculeIndex >= info.molecules.size() ||
                        pair.b.moleculeIndex >= info.molecules.size()) {
                        continue;
                    }
                    const auto& molA = info.molecules[pair.a.moleculeIndex];
                    const auto& molB = info.molecules[pair.b.moleculeIndex];
                    if (pair.a.componentIndex >= molA.components.size() ||
                        pair.b.componentIndex >= molB.components.size()) {
                        continue;
                    }
                    const auto& bondsA = molA.components[pair.a.componentIndex].bondNodes;
                    const auto& bondsB = molB.components[pair.b.componentIndex].bondNodes;
                    ReactantMatchPlan::DeletedPairSpec spec;
                    spec.molA = pair.a.moleculeIndex;
                    spec.compA = pair.a.componentIndex;
                    spec.molB = pair.b.moleculeIndex;
                    spec.compB = pair.b.componentIndex;
                    spec.deletes = pair.deletes;
                    spec.multiSideBond = (bondsA.size() > 1 || bondsB.size() > 1);
                    for (auto* bn : bondsA) {
                        if (bn == nullptr || bn->in_degree() < 2) continue;
                        if (std::find(bondsB.begin(), bondsB.end(), bn) == bondsB.end()) continue;
                        const std::size_t rowIdx = findRow(bn);
                        if (rowIdx != static_cast<std::size_t>(-1)) {
                            spec.sharedBondRows.push_back(rowIdx);
                        }
                    }
                    if (!spec.sharedBondRows.empty()) {
                        plan.deletedPairs.push_back(std::move(spec));
                    }
                }
            }
        }
    };

    operations_.clear();
    moleculeMappings_.clear();
    componentMappings_.clear();
    productOnlyStateChanges_.clear();
    hasMoleculeTypeMismatch_ = false;
    reactionCenter_.assign(reactantPatterns_.size(), {});
    if (reactantPatterns_.empty()) {
        // Zero-order synthesis has no reactant-side graph to diff against, but
        // each product molecule still needs an explicit creation operation.
        // Besides driving direct AST expansion, XmlWriter uses these operations
        // to serialize the same product construction for the compatibility
        // loader.
        if (!productPatterns_.empty()) {
            const auto& productInfo = patternCache_->productInfo;
            const auto productMolecules = flattenMolecules(productInfo);
            for (const auto& productMolecule : productMolecules) {
                operations_.push_back(TransformOp {
                    TransformOp::Type::AddMolecule,
                    {},
                    {},
                    productMolecule.base.moleculeIndex,
                    productMolecule.base.patternIndex,
                    {},
                });
            }
        }
        finalizeRuleMetadataCache();
        return;
    }
    if (productPatterns_.empty()) {
        patternCache_->speciesTransportTarget.assign(reactantPatterns_.size(), std::nullopt);
        std::vector<bool> reactantMatchOnce(reactantPatterns_.size(), false);
        for (std::size_t rpi = 0; rpi < reactantPatterns_.size(); ++rpi) {
            reactantMatchOnce[rpi] = isReactantMatchOnce(rpi);
        }
        patternCache_->ruleSymmetryFactor = computeRuleSymmetryFactor(
            reactantPatterns_, productPatterns_,
            patternCache_->reactantInfo, patternCache_->productInfo,
            moleculeMappings_, componentMappings_,
            reactionCenter_, patternCache_->speciesTransportTarget,
            {}, reactantMatchOnce);
        finalizeRuleMetadataCache();
        return;
    }

    const auto& reactantInfo = patternCache_->reactantInfo;
    const auto& productInfo = patternCache_->productInfo;
    const auto reactantMolecules = flattenMolecules(reactantInfo);
    const auto productMolecules = flattenMolecules(productInfo);

    const auto effectiveMolCompartment = [](
        const std::vector<SpeciesGraph>& patterns,
        const std::vector<PatternInfo>& infos,
        const FlattenedMoleculeRef& ref) -> std::string {
        const auto& molComp = infos[ref.base.patternIndex].molecules[ref.base.moleculeIndex].node->get_compartment();
        return !molComp.empty() ? molComp : patterns[ref.base.patternIndex].getCompartment();
    };

    std::vector<std::optional<std::size_t>> productToReactant(productMolecules.size());
    std::vector<bool> reactantMatched(reactantMolecules.size(), false);

    // Pass 0: match explicitly tagged molecules (%tag) first so user-specified
    // molecule correspondence is honored regardless of list order.
    std::map<std::string, std::vector<std::size_t>> taggedReactantsByLabel;
    for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
        const auto& rBase = reactantMolecules[i].base;
        const auto& rLabel = reactantInfo[rBase.patternIndex].molecules[rBase.moleculeIndex].label;
        if (!rLabel.empty()) {
            taggedReactantsByLabel[rLabel].push_back(i);
        }
    }
    for (std::size_t i = 0; i < productMolecules.size(); ++i) {
        const auto& pBase = productMolecules[i].base;
        const auto& pLabel = productInfo[pBase.patternIndex].molecules[pBase.moleculeIndex].label;
        if (pLabel.empty()) continue;
        auto it = taggedReactantsByLabel.find(pLabel);
        if (it == taggedReactantsByLabel.end() || it->second.empty()) continue;
        const std::string pKey = moleculeKey(productMolecules[i]);
        for (auto cand = it->second.begin(); cand != it->second.end(); ++cand) {
            if (!reactantMatched[*cand] && moleculeKey(reactantMolecules[*cand]) == pKey) {
                productToReactant[i] = *cand;
                reactantMatched[*cand] = true;
                it->second.erase(cand);
                break;
            }
        }
        // Pass 0b: if an explicitly tagged molecule (%tag) has the same molecule
        // type name but differing component lists (e.g. A%1(x) -> A%1(x,y!1)),
        // still honor the tag mapping so component validation (#369) catches
        // unmapped product components instead of silently deleting/synthesizing.
        if (!productToReactant[i].has_value()) {
            const std::string& pName = productInfo[pBase.patternIndex].molecules[pBase.moleculeIndex].name;
            for (auto cand = it->second.begin(); cand != it->second.end(); ++cand) {
                const auto& rBase = reactantMolecules[*cand].base;
                const std::string& rName = reactantInfo[rBase.patternIndex].molecules[rBase.moleculeIndex].name;
                if (!reactantMatched[*cand] && rName == pName) {
                    productToReactant[i] = *cand;
                    reactantMatched[*cand] = true;
                    it->second.erase(cand);
                    break;
                }
            }
        }
    }

    std::map<std::pair<std::string, std::string>, std::vector<std::size_t>> unmatchedReactantsByKeyAndComp;
    for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
        if (reactantMatched[i]) continue;
        const std::string key = moleculeKey(reactantMolecules[i]);
        const std::string comp = effectiveMolCompartment(reactantPatterns_, reactantInfo, reactantMolecules[i]);
        unmatchedReactantsByKeyAndComp[{key, comp}].push_back(i);
    }

    // Pass 1: match by exact key (molecule name + sorted component names) AND
    // matching effective compartment so stationary catalysts stay paired with
    // themselves when products are reordered relative to reactants.
    for (std::size_t i = 0; i < productMolecules.size(); ++i) {
        if (productToReactant[i].has_value()) continue;
        const std::string key = moleculeKey(productMolecules[i]);
        const std::string comp = effectiveMolCompartment(productPatterns_, productInfo, productMolecules[i]);
        auto& bucket = unmatchedReactantsByKeyAndComp[{key, comp}];
        if (!bucket.empty()) {
            const std::size_t matchedIndex = bucket.front();
            bucket.erase(bucket.begin());
            productToReactant[i] = matchedIndex;
            reactantMatched[matchedIndex] = true;
        }
    }

    // Pass 2: match remaining transported molecules by exact key regardless of compartment.
    std::map<std::string, std::vector<std::size_t>> remainingReactantsByKey;
    for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
        if (!reactantMatched[i]) {
            remainingReactantsByKey[moleculeKey(reactantMolecules[i])].push_back(i);
        }
    }
    for (std::size_t i = 0; i < productMolecules.size(); ++i) {
        if (productToReactant[i].has_value()) continue;
        auto& bucket = remainingReactantsByKey[moleculeKey(productMolecules[i])];
        if (!bucket.empty()) {
            const std::size_t matchedIndex = bucket.front();
            bucket.erase(bucket.begin());
            productToReactant[i] = matchedIndex;
            reactantMatched[matchedIndex] = true;
        }
    }

    for (std::size_t productIndex = 0; productIndex < productMolecules.size();
         ++productIndex) {
        if (!productToReactant[productIndex].has_value()) continue;
        moleculeMappings_.emplace_back(
            productMolecules[productIndex].base,
            reactantMolecules[*productToReactant[productIndex]].base);
    }

    // NOTE: Perl BNG's findMaps uses labels that include all component names.
    // If reactant and product molecules of the same type have different component
    // sets, they do NOT match. The reactant is deleted and the product is added
    // fresh. We do NOT do a second pass matching by type name alone, as that
    // would incorrectly map molecules with differing component sets.

    // Detect molecule replacement: when there are BOTH unmatched reactant molecules
    // (deleted) AND unmatched product molecules (added), the rule effectively
    // replaces one molecule type with another.  Bonded partners of the deleted
    // molecule become orphan fragments that should NOT survive as products (the
    // new molecule does not inherit the old one's bonds).  This covers:
    //  - Same type name but different component sets (e.g., GPCR(b,loc) -> GPCR(l,b,loc,s))
    //  - Different type names entirely (e.g., FGFR(s~P) -> Internalized_Rec())
    //
    // When there are only unmatched reactant molecules and no unmatched products
    // (e.g., RevErb(b) + Bmal1() -> RevErb(b) + 0), the deletion is explicit
    // and orphan fragments should be KEPT as products (Perl behavior).
    hasMoleculeTypeMismatch_ = false;
    if (!hasModifier(modifiers_, "deletemolecules")) {
        bool hasUnmatchedReactant = false;
        bool hasUnmatchedProduct = false;
        for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
            if (!reactantMatched[i]) {
                hasUnmatchedReactant = true;
                break;
            }
        }
        for (std::size_t i = 0; i < productMolecules.size(); ++i) {
            if (!productToReactant[i].has_value()) {
                hasUnmatchedProduct = true;
                break;
            }
        }
        hasMoleculeTypeMismatch_ = hasUnmatchedReactant && hasUnmatchedProduct;
    }

    // Determine 1-to-1 reactant-pattern -> product-pattern species-level
    // compartment transport targets (Perl RxnRule.pm:2354-2355 mapPattR).
    patternCache_->speciesTransportTarget.assign(reactantPatterns_.size(), std::nullopt);
    for (std::size_t rpi = 0; rpi < reactantPatterns_.size(); ++rpi) {
        const std::size_t rMolCount = reactantInfo[rpi].molecules.size();
        if (rMolCount == 0) continue;
        std::set<std::size_t> mappedProductPatterns;
        std::size_t mappedReactantMols = 0;
        for (const auto& [pRef, rRef] : moleculeMappings_) {
            if (rRef.patternIndex == rpi) {
                mappedProductPatterns.insert(pRef.patternIndex);
                ++mappedReactantMols;
            }
        }
        if (mappedReactantMols != rMolCount || mappedProductPatterns.size() != 1) continue;
        const std::size_t ppi = *mappedProductPatterns.begin();
        const std::size_t pMolCount = productInfo[ppi].molecules.size();
        if (pMolCount != rMolCount) continue;
        std::size_t mappedProductMolsFromRpi = 0;
        for (const auto& [pRef, rRef] : moleculeMappings_) {
            if (pRef.patternIndex == ppi && rRef.patternIndex == rpi) {
                ++mappedProductMolsFromRpi;
            }
        }
        if (mappedProductMolsFromRpi != pMolCount) continue;
        const auto& compR = reactantPatterns_[rpi].getCompartment();
        const auto& compP = productPatterns_[ppi].getCompartment();
        if (reactantPatterns_[rpi].isCompartmentPrefix() &&
            productPatterns_[ppi].isCompartmentPrefix() &&
            !compR.empty() && !compP.empty() && compR != compP) {
            patternCache_->speciesTransportTarget[rpi] = ppi;
        }
    }

    // Build per-molecule compartment transport table: for each product molecule that
    // has an explicit compartment annotation (or inherits a species-level @COMP:
    // prefix when species-level 1-to-1 transport does not apply) AND maps to a
    // reactant molecule, record the mapping so buildReaction can apply it.
    moleculeCompartmentTransports_.clear();
    for (std::size_t i = 0; i < productMolecules.size(); ++i) {
        if (!productToReactant[i].has_value()) continue;
        const auto& pRef = productMolecules[i].base;
        const auto& pMol = productInfo[pRef.patternIndex].molecules[pRef.moleculeIndex];
        const auto& rRef = reactantMolecules[*productToReactant[i]].base;
        const auto& rMol = reactantInfo[rRef.patternIndex].molecules[rRef.moleculeIndex];
        std::string pComp = pMol.node->get_compartment();
        std::string rComp = rMol.node->get_compartment();
        bool fromSpeciesPrefix = false;
        if (pComp.empty()) {
            const bool handledBySpeciesTransport =
                rRef.patternIndex < patternCache_->speciesTransportTarget.size() &&
                patternCache_->speciesTransportTarget[rRef.patternIndex].has_value();
            if (!handledBySpeciesTransport &&
                pRef.patternIndex < productPatterns_.size() &&
                productPatterns_[pRef.patternIndex].isCompartmentPrefix() &&
                !productPatterns_[pRef.patternIndex].getCompartment().empty()) {
                pComp = productPatterns_[pRef.patternIndex].getCompartment();
                fromSpeciesPrefix = true;
                if (rComp.empty() &&
                    rRef.patternIndex < reactantPatterns_.size() &&
                    reactantPatterns_[rRef.patternIndex].isCompartmentPrefix()) {
                    rComp = reactantPatterns_[rRef.patternIndex].getCompartment();
                }
            }
        }
        if (pComp.empty()) continue;
        // Only record if compartments differ (actual transport) or if the reactant
        // molecule has no compartment but the product does (assignment).
        if (rComp != pComp) {
            moleculeCompartmentTransports_.push_back(MoleculeCompartmentTransport{
                pRef.patternIndex, pRef.moleculeIndex,
                pComp,
                rRef.patternIndex, rRef.moleculeIndex,
                fromSpeciesPrefix});
            reactionCenter_[rRef.patternIndex].push_back(
                ReactionCenterRef{rRef.patternIndex, rRef.moleculeIndex, false, 0});
        }
    }

    // Build global tag-to-reactant-component mapping across ALL reactant patterns
    std::unordered_map<std::string, ComponentRef> globalReactantComponentsByTag;
    for (std::size_t pi = 0; pi < reactantInfo.size(); ++pi) {
        for (std::size_t mi = 0; mi < reactantInfo[pi].molecules.size(); ++mi) {
            for (std::size_t ci = 0; ci < reactantInfo[pi].molecules[mi].components.size(); ++ci) {
                const auto& comp = reactantInfo[pi].molecules[mi].components[ci];
                if (!comp.label.empty()) {
                    globalReactantComponentsByTag[comp.label] = ComponentRef{pi, mi, ci};
                }
            }
        }
    }

    // Build tag mapping for ALL product components (including in new molecules)
    for (std::size_t pi = 0; pi < productInfo.size(); ++pi) {
        for (std::size_t mi = 0; mi < productInfo[pi].molecules.size(); ++mi) {
            for (std::size_t ci = 0; ci < productInfo[pi].molecules[mi].components.size(); ++ci) {
                const auto& comp = productInfo[pi].molecules[mi].components[ci];
                if (!comp.label.empty()) {
                    auto tagIt = globalReactantComponentsByTag.find(comp.label);
                    if (tagIt != globalReactantComponentsByTag.end()) {
                        tagComponentMap_[ComponentRef{pi, mi, ci}] = tagIt->second;
                    }
                }
            }
        }
    }

    std::map<ComponentRef, ComponentRef> productToReactantComponent;
    for (std::size_t productFlatIndex = 0; productFlatIndex < productMolecules.size(); ++productFlatIndex) {
        if (!productToReactant[productFlatIndex].has_value()) {
            continue;
        }

        const auto& productMolRef = productMolecules[productFlatIndex];
        const auto& reactantMolRef = reactantMolecules[*productToReactant[productFlatIndex]];
        const auto& productMol = productInfo[productMolRef.base.patternIndex].molecules[productMolRef.base.moleculeIndex];
        const auto& reactantMol = reactantInfo[reactantMolRef.base.patternIndex].molecules[reactantMolRef.base.moleculeIndex];

        std::map<std::string, std::vector<std::size_t>> reactantComponentsByName;
        for (std::size_t i = 0; i < reactantMol.components.size(); ++i) {
            reactantComponentsByName[reactantMol.components[i].name].push_back(i);
        }
        // A tag pins its product component to the tagged reactant component;
        // the untagged components then correspond in order among those left.
        // Claim the tagged reactant components before any untagged product
        // component takes the front of its name bucket: otherwise an untagged
        // product component listed before the tagged one is mapped onto the
        // tagged reactant component, which is then mapped twice.
        for (const auto& productComponent : productMol.components) {
            if (productComponent.label.empty()) continue;
            auto tagIt = globalReactantComponentsByTag.find(productComponent.label);
            if (tagIt == globalReactantComponentsByTag.end()) continue;
            const auto& tagged = tagIt->second;
            if (tagged.patternIndex != reactantMolRef.base.patternIndex ||
                tagged.moleculeIndex != reactantMolRef.base.moleculeIndex) {
                continue;
            }
            auto& bucket = reactantComponentsByName[productComponent.name];
            auto claimed = std::find(bucket.begin(), bucket.end(), tagged.componentIndex);
            if (claimed != bucket.end()) bucket.erase(claimed);
        }

        for (std::size_t i = 0; i < productMol.components.size(); ++i) {
            const auto& productComponent = productMol.components[i];
            ComponentRef productRef {productMolRef.base.patternIndex, productMolRef.base.moleculeIndex, i};

            // Check if product component has a tag label
            bool matchedByTag = false;
            ComponentRef reactantRef;
            if (!productComponent.label.empty()) {
                auto tagIt = globalReactantComponentsByTag.find(productComponent.label);
                if (tagIt != globalReactantComponentsByTag.end()) {
                    reactantRef = tagIt->second;
                    matchedByTag = true;
                    // Remove from name bucket to avoid double-matching
                    auto& bucket = reactantComponentsByName[productComponent.name];
                    // Find and remove the matched component from bucket if in same molecule
                    if (reactantRef.patternIndex == reactantMolRef.base.patternIndex &&
                        reactantRef.moleculeIndex == reactantMolRef.base.moleculeIndex) {
                        auto it = std::find(bucket.begin(), bucket.end(), reactantRef.componentIndex);
                        if (it != bucket.end()) bucket.erase(it);
                    }
                }
            }

            if (!matchedByTag) {
                auto& bucket = reactantComponentsByName[productComponent.name];
                if (bucket.empty()) {
                    // Product introduces a component not in the reactant pattern.
                    // Record a product-only state change to apply during buildReaction.
                    // Check if the product component has an actual bound bond (not just
                    // an unbound "!-" marker).  An unbound marker means "free" — any
                    // existing bond on the species component should be broken.
                    bool hasRealBound = false;
                    for (auto* bn : productComponent.bondNodes) {
                        const std::string bst = bn->get_state().get_BNG2_string();
                        if (bst != "!-") {
                            hasRealBound = true;
                            break;
                        }
                    }
                    if (hasRealBound) {
                        throw std::runtime_error(
                            "In reaction rule '" + ruleName_ + "': component '" +
                            productComponent.name + "' of mapped molecule '" +
                            productMol.name +
                            "' appears in product pattern with a bond but has no matching component in reactant pattern.");
                    }
                    const bool hasConcreteState =
                        !productComponent.state.empty() && productComponent.state != "?";
                    if (hasConcreteState || !hasRealBound) {
                        ProductOnlyStateChange posc;
                        posc.reactantPatternIndex = reactantMolRef.base.patternIndex;
                        posc.reactantMoleculeIndex = reactantMolRef.base.moleculeIndex;
                        posc.componentName = productComponent.name;
                        posc.newState = hasConcreteState ? productComponent.state : std::string();
                        posc.breakBond = !hasRealBound;  // product has no real bond → break existing
                        productOnlyStateChanges_.push_back(posc);
                        reactionCenter_[posc.reactantPatternIndex].push_back(
                            ReactionCenterRef{posc.reactantPatternIndex, posc.reactantMoleculeIndex, false, 0});
                    }
                    continue;
                }
                const std::size_t reactantComponentIndex = bucket.front();
                bucket.erase(bucket.begin());
                reactantRef = ComponentRef{reactantMolRef.base.patternIndex, reactantMolRef.base.moleculeIndex, reactantComponentIndex};
            }

            productToReactantComponent[productRef] = reactantRef;
            componentMappings_[productRef] = reactantRef;

            // Determine reactant component state
            const auto& reactantComponent = reactantInfo[reactantRef.patternIndex].molecules[reactantRef.moleculeIndex].components[reactantRef.componentIndex];

            if (!productComponent.state.empty() && !reactantComponent.state.empty() &&
                productComponent.state != reactantComponent.state) {
                if (productComponent.state == "?") {
                    throw std::runtime_error(
                        "Component '" + reactantComponent.name + "' in rule '" + ruleName_ +
                        "' cannot transform defined state '~" + reactantComponent.state +
                        "' to wildcard/unspecified state");
                }
                if (bidirectional_ && reactantComponent.state == "?") {
                    throw std::runtime_error(
                        "Component '" + reactantComponent.name +
                        "' in reverse of bidirectional rule '" + ruleName_ +
                        "' cannot transform defined state '~" + productComponent.state +
                        "' to wildcard/unspecified state");
                }
                operations_.push_back(TransformOp {
                    TransformOp::Type::ChangeState,
                    reactantRef,
                    {},
                    0,
                    0,
                    productComponent.state,
                });
                reactionCenter_[reactantRef.patternIndex].push_back(
                    ReactionCenterRef {reactantRef.patternIndex, reactantRef.moleculeIndex, true, reactantRef.componentIndex});
            }

            // BNG2 issue #368: reject explicit product state wildcard '~?' when
            // the corresponding reactant component has an unspecified state (no '~?').
            if (productComponent.explicitStateWildcard && !reactantComponent.explicitStateWildcard) {
                throw std::runtime_error(
                    "In reaction rule '" + ruleName_ + "': product component '" +
                    productComponent.name + "' has a state wildcard '~?', "
                    "but the corresponding reactant component does not.");
            }
            if (bidirectional_ && reactantComponent.explicitStateWildcard &&
                !productComponent.explicitStateWildcard) {
                throw std::runtime_error(
                    "In reverse of bidirectional rule '" + ruleName_ + "': product component '" +
                    reactantComponent.name + "' has a state wildcard '~?', "
                    "but the corresponding reactant component does not.");
            }
        }
    }

    // Validate mandatory `!+` wildcard bond preservation across mapped
    // components (BNG2 RxnRule::findMap): breaking a `!+` wildcard bond without
    // a corresponding `!+` wildcard bond on the product side is illegal during
    // network expansion because the unspecified partner cannot be detached.
    // Optional `!?` wildcards remain unconstrained and are valid on either side.
    patternCache_->wildcardBondBreakError.clear();
    {
        auto countMandatoryWildcards = [](const ComponentInfo& comp) -> std::size_t {
            std::size_t wildcards = 0;
            for (const auto* bn : comp.bondNodes) {
                if (bn->in_degree() == 1 && bn->get_state().get_BNG2_string() == "!+") {
                    ++wildcards;
                }
            }
            return wildcards;
        };
        auto countExplicitBonds = [](const ComponentInfo& comp) -> std::size_t {
            std::size_t bonds = 0;
            for (const auto* bn : comp.bondNodes) {
                if (bn->in_degree() >= 2) {
                    ++bonds;
                }
            }
            return bonds;
        };
        struct WildcardTotals {
            std::size_t rWild = 0;
            std::size_t pWild = 0;
            std::size_t rExplicit = 0;
        };
        using MolCompKey = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t, std::string>;
        std::map<MolCompKey, WildcardTotals> wildcardCounts;
        for (const auto& [pRef, rRef] : componentMappings_) {
            const auto& pComp = productInfo[pRef.patternIndex].molecules[pRef.moleculeIndex].components[pRef.componentIndex];
            const auto& rComp = reactantInfo[rRef.patternIndex].molecules[rRef.moleculeIndex].components[rRef.componentIndex];
            auto& entry = wildcardCounts[MolCompKey{
                rRef.patternIndex, rRef.moleculeIndex,
                pRef.patternIndex, pRef.moleculeIndex, rComp.name}];
            entry.rWild += countMandatoryWildcards(rComp);
            entry.pWild += countMandatoryWildcards(pComp);
            entry.rExplicit += countExplicitBonds(rComp);
        }
        for (const auto& [key, counts] : wildcardCounts) {
            (void)key;
            if (counts.rWild > counts.pWild) {
                patternCache_->wildcardBondBreakError =
                    "Found illegal wildcard bond breaking in rule '" + ruleName_ +
                    "': a wildcard bond in reactants does not have a corresponding wildcard bond in products";
                break;
            }
            if (counts.pWild > counts.rWild && (bidirectional_ || counts.rExplicit == 0)) {
                patternCache_->wildcardBondBreakError =
                    std::string("Found illegal wildcard bond ") +
                    (bidirectional_ ? "breaking in reverse of rule '" : "creation in rule '") +
                    ruleName_ +
                    "': a wildcard bond in products does not have a corresponding wildcard bond in reactants";
                break;
            }
        }
    }

    const auto reactantBonds = collectBonds(reactantInfo);
    std::map<BondPair, std::size_t> remappedProductBonds;
    crossBonds_.clear();
    newMoleculeBonds_.clear();
    for (const auto& [productBond, mult] : collectBonds(productInfo)) {
        const auto lhs = productToReactantComponent.find(productBond.first);
        const auto rhs = productToReactantComponent.find(productBond.second);
        if (lhs != productToReactantComponent.end() && rhs != productToReactantComponent.end()) {
            remappedProductBonds[canonicalBondPair(lhs->second, rhs->second)] += mult;
        } else if (lhs != productToReactantComponent.end() && rhs == productToReactantComponent.end()) {
            // Bond from matched reactant component to new product molecule component
            for (std::size_t m = 0; m < mult; ++m) {
                crossBonds_.push_back(CrossBondRef{lhs->second, productBond.second});
            }
            // The matched component gains a bond, so it is part of the
            // reaction center: A(b) -> A(b!1).B(a!1) on A(b,b) has one
            // reaction per b site, as BNG2 counts it (rate 2*k).
            reactionCenter_[lhs->second.patternIndex].push_back(ReactionCenterRef{
                lhs->second.patternIndex, lhs->second.moleculeIndex, true,
                lhs->second.componentIndex});
        } else if (lhs == productToReactantComponent.end() && rhs != productToReactantComponent.end()) {
            // Bond from new product molecule component to matched reactant component
            for (std::size_t m = 0; m < mult; ++m) {
                crossBonds_.push_back(CrossBondRef{rhs->second, productBond.first});
            }
            reactionCenter_[rhs->second.patternIndex].push_back(ReactionCenterRef{
                rhs->second.patternIndex, rhs->second.moleculeIndex, true,
                rhs->second.componentIndex});
        } else {
            // Both sides unmapped: bond between two newly-added molecules.
            // Only record inter-molecule bonds (different molecules); intra-molecule
            // bonds within the same new molecule are handled by cloneProductMolecule.
            if (productBond.first.patternIndex != productBond.second.patternIndex ||
                productBond.first.moleculeIndex != productBond.second.moleculeIndex) {
                for (std::size_t m = 0; m < mult; ++m) {
                    newMoleculeBonds_.push_back(NewMoleculeBondRef{productBond.first, productBond.second});
                }
            }
        }
    }

    for (const auto& [productBond, pCount] : remappedProductBonds) {
        const auto rIt = reactantBonds.find(productBond);
        const std::size_t rCount = (rIt != reactantBonds.end()) ? rIt->second : 0;
        for (std::size_t k = rCount; k < pCount; ++k) {
            operations_.push_back(TransformOp {
                TransformOp::Type::AddBond,
                productBond.first,
                productBond.second,
                0,
                0,
                {},
            });
            reactionCenter_[productBond.first.patternIndex].push_back(
                ReactionCenterRef {productBond.first.patternIndex, productBond.first.moleculeIndex, true, productBond.first.componentIndex});
            reactionCenter_[productBond.second.patternIndex].push_back(
                ReactionCenterRef {productBond.second.patternIndex, productBond.second.moleculeIndex, true, productBond.second.componentIndex});
        }
    }
    std::set<std::pair<std::size_t, std::size_t>> matchedReactantMols;
    for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
        if (reactantMatched[i]) {
            matchedReactantMols.insert(
                {reactantMolecules[i].base.patternIndex, reactantMolecules[i].base.moleculeIndex});
        }
    }
    for (const auto& [reactantBond, rCount] : reactantBonds) {
        const bool bothEndpointsMatched =
            matchedReactantMols.find(
                {reactantBond.first.patternIndex, reactantBond.first.moleculeIndex}) !=
                matchedReactantMols.end() &&
            matchedReactantMols.find(
                {reactantBond.second.patternIndex, reactantBond.second.moleculeIndex}) !=
                matchedReactantMols.end();
        const auto pIt = remappedProductBonds.find(reactantBond);
        const std::size_t pCount = (pIt != remappedProductBonds.end()) ? pIt->second : 0;
        for (std::size_t k = pCount; k < rCount; ++k) {
            operations_.push_back(TransformOp {
                TransformOp::Type::DeleteBond,
                reactantBond.first,
                reactantBond.second,
                0,
                0,
                {},
            });
            // BNG2 RxnRule.pm:2161: keep DeleteBond in operations_ for compiled
            // transformation programs (NFcore2/NFnext), but do not add bond
            // endpoints incident to a deleted molecule into reactionCenter_ so
            // DeleteMolecules does not inflate multiplicity by bond degree on
            // rings and hubs.
            if (bothEndpointsMatched) {
                reactionCenter_[reactantBond.first.patternIndex].push_back(
                    ReactionCenterRef {reactantBond.first.patternIndex, reactantBond.first.moleculeIndex, true, reactantBond.first.componentIndex});
                reactionCenter_[reactantBond.second.patternIndex].push_back(
                    ReactionCenterRef {reactantBond.second.patternIndex, reactantBond.second.moleculeIndex, true, reactantBond.second.componentIndex});
            }
        }
    }

    for (std::size_t i = 0; i < reactantMolecules.size(); ++i) {
        if (!reactantMatched[i]) {
            operations_.push_back(TransformOp {
                TransformOp::Type::DeleteMolecule,
                {},
                {},
                reactantMolecules[i].base.moleculeIndex,
                reactantMolecules[i].base.patternIndex,
                {},
            });
            reactionCenter_[reactantMolecules[i].base.patternIndex].push_back(
                ReactionCenterRef {reactantMolecules[i].base.patternIndex, reactantMolecules[i].base.moleculeIndex, false, 0});
        }
    }
    for (std::size_t i = 0; i < productMolecules.size(); ++i) {
        if (!productToReactant[i].has_value()) {
            operations_.push_back(TransformOp {
                TransformOp::Type::AddMolecule,
                {},
                {},
                productMolecules[i].base.moleculeIndex,
                productMolecules[i].base.patternIndex,
                {},
            });
        }
    }

    for (auto& refs : reactionCenter_) {
        std::sort(refs.begin(), refs.end(), [](const ReactionCenterRef& lhs, const ReactionCenterRef& rhs) {
            return std::tie(lhs.patternIndex, lhs.moleculeIndex, lhs.isComponent, lhs.componentIndex) <
                   std::tie(rhs.patternIndex, rhs.moleculeIndex, rhs.isComponent, rhs.componentIndex);
        });
        refs.erase(std::unique(refs.begin(), refs.end(), [](const ReactionCenterRef& lhs, const ReactionCenterRef& rhs) {
            return std::tie(lhs.patternIndex, lhs.moleculeIndex, lhs.isComponent, lhs.componentIndex) ==
                   std::tie(rhs.patternIndex, rhs.moleculeIndex, rhs.isComponent, rhs.componentIndex);
        }), refs.end());
    }

    std::vector<bool> wholeSpeciesDeleted(reactantPatterns_.size(), false);
    std::vector<bool> reactantMatchOnce(reactantPatterns_.size(), false);
    for (std::size_t rpi = 0; rpi < reactantPatterns_.size(); ++rpi) {
        wholeSpeciesDeleted[rpi] = deletesWholeReactantPattern(rpi);
        reactantMatchOnce[rpi] = isReactantMatchOnce(rpi);
    }

    patternCache_->ruleSymmetryFactor = computeRuleSymmetryFactor(
        reactantPatterns_, productPatterns_,
        patternCache_->reactantInfo, patternCache_->productInfo,
        moleculeMappings_, componentMappings_,
        reactionCenter_, patternCache_->speciesTransportTarget,
        wholeSpeciesDeleted, reactantMatchOnce);
    finalizeRuleMetadataCache();
}

void ReactionRule::validateSynthesizedProducts(
    const std::vector<MoleculeType>& moleculeTypes) const {
    if (!patternCache_) return;
    const auto findType = [&](const std::string& name) -> const MoleculeType* {
        for (const auto& mt : moleculeTypes) {
            if (mt.getName() == name) return &mt;
        }
        return nullptr;
    };
    const auto checkSynthesizedMolecule = [&](const MoleculeInfo& mol,
                                              std::size_t patternIndex,
                                              std::size_t moleculeIndex,
                                              bool checkForwardTagInheritance,
                                              bool checkReverseTagInheritance) {
        const auto* mt = findType(mol.name);
        if (mt == nullptr) return;
        std::vector<std::string> expectedNames;
        expectedNames.reserve(mt->getComponents().size());
        for (const auto& compType : mt->getComponents()) {
            expectedNames.push_back(compType.name);
        }
        std::vector<std::string> actualNames;
        actualNames.reserve(mol.components.size());
        for (const auto& comp : mol.components) {
            actualNames.push_back(comp.name);
        }
        std::sort(expectedNames.begin(), expectedNames.end());
        std::sort(actualNames.begin(), actualNames.end());
        if (expectedNames != actualNames) {
            throw std::runtime_error(
                "Synthesized molecule '" + mol.name + "' in rule '" + ruleName_ +
                "' must specify all declared components");
        }
        std::unordered_map<std::string, std::vector<const ComponentType*>> expectedByName;
        for (const auto& compType : mt->getComponents()) {
            expectedByName[compType.name].push_back(&compType);
        }
        for (std::size_t ci = 0; ci < mol.components.size(); ++ci) {
            const auto& comp = mol.components[ci];
            auto& bucket = expectedByName[comp.name];
            if (bucket.empty()) continue;
            const ComponentType* compType = bucket.front();
            bucket.erase(bucket.begin());
            if (!compType->allowedStates.empty()) {
                const ComponentRef compRef{patternIndex, moleculeIndex, ci};
                bool inheritedByTag = false;
                if (checkForwardTagInheritance) {
                    inheritedByTag = tagComponentMap_.find(compRef) != tagComponentMap_.end();
                } else if (checkReverseTagInheritance) {
                    inheritedByTag = std::any_of(
                        tagComponentMap_.begin(), tagComponentMap_.end(),
                        [&](const auto& entry) { return entry.second == compRef; });
                }
                if (!inheritedByTag && (comp.state.empty() || comp.state == "?")) {
                    throw std::runtime_error(
                        "Synthesized molecule '" + mol.name + "' component '" + comp.name +
                        "' in rule '" + ruleName_ + "' must specify a concrete state");
                }
            }
        }
        if (mol.node != nullptr && mol.node->requires_any_bond()) {
            throw std::runtime_error(
                "Synthesized molecule '" + mol.name + "' in rule '" + ruleName_ +
                "' cannot have molecule-level bond wildcard '!+'");
        }
        for (const auto& comp : mol.components) {
            for (const auto* bn : comp.bondNodes) {
                if (bn == nullptr) continue;
                const std::string bondState = bn->get_state().get_BNG2_string();
                if (bondState == "!?" || (bondState != "!-" && bn->in_degree() < 2)) {
                    throw std::runtime_error(
                        "Synthesized molecule '" + mol.name + "' component '" + comp.name +
                        "' in rule '" + ruleName_ +
                        "' cannot have wildcard or dangling bonds");
                }
            }
        }
    };

    for (const auto& op : operations_) {
        if (op.type == TransformOp::Type::AddMolecule) {
            if (op.patternIndex < patternCache_->productInfo.size() &&
                op.moleculeIndex < patternCache_->productInfo[op.patternIndex].molecules.size()) {
                checkSynthesizedMolecule(
                    patternCache_->productInfo[op.patternIndex].molecules[op.moleculeIndex],
                    op.patternIndex, op.moleculeIndex, true, false);
            }
        } else if (bidirectional_ && op.type == TransformOp::Type::DeleteMolecule) {
            if (op.patternIndex < patternCache_->reactantInfo.size() &&
                op.moleculeIndex < patternCache_->reactantInfo[op.patternIndex].molecules.size()) {
                checkSynthesizedMolecule(
                    patternCache_->reactantInfo[op.patternIndex].molecules[op.moleculeIndex],
                    op.patternIndex, op.moleculeIndex, false, true);
            }
        }
    }
    if (bidirectional_ && productPatterns_.empty()) {
        for (std::size_t rpi = 0; rpi < patternCache_->reactantInfo.size(); ++rpi) {
            for (std::size_t mi = 0; mi < patternCache_->reactantInfo[rpi].molecules.size(); ++mi) {
                checkSynthesizedMolecule(
                    patternCache_->reactantInfo[rpi].molecules[mi], rpi, mi, false, false);
            }
        }
    }
}

bool ReactionRule::removesWholeSpecies(bool deleteMolecules, std::size_t moleculeCount,
                                     std::size_t deletedCount, bool pureDegradation) {
    return !deleteMolecules && moleculeCount != 0 &&
           (pureDegradation || deletedCount == moleculeCount);
}

bool ReactionRule::deletesWholeReactantPattern(std::size_t patternIndex) const {
    const auto& pattern = reactantPatterns_.at(patternIndex).getGraph();

    std::size_t moleculeCount = 0;
    for (auto nodeIter = pattern.begin(); nodeIter != pattern.end(); ++nodeIter) {
        if (isMoleculeNode(**nodeIter)) ++moleculeCount;
    }

    std::unordered_set<std::size_t> deletedMolecules;
    for (const auto& operation : operations_) {
        if (operation.type == TransformOp::Type::DeleteMolecule &&
            operation.patternIndex == patternIndex) {
            deletedMolecules.insert(operation.moleculeIndex);
        }
    }
    // Pure degradation has no explicit mutation program in this compatibility
    // representation; its pattern still denotes whole-species deletion.
    return removesWholeSpecies(hasModifier(modifiers_, "deletemolecules"),
                               moleculeCount, deletedMolecules.size(),
                               operations_.empty() && productPatterns_.empty());
}

std::vector<ReactionRule::EmbeddingResult> ReactionRule::findEmbeddings(
    std::size_t patternIndex,
    const SpeciesList& speciesList) const {
    return findEmbeddings(patternIndex, speciesList, compatibilityState());
}

std::vector<ReactionRule::EmbeddingResult> ReactionRule::findEmbeddings(
    std::size_t patternIndex,
    const SpeciesList& speciesList,
    ExecutionState& state) const {
    prepareExecutionState(state);
    std::vector<std::size_t> allSpecies;
    for (std::size_t speciesIndex = 0; speciesIndex < speciesList.size(); ++speciesIndex) {
        allSpecies.push_back(speciesIndex);
    }
    return findEmbeddingsForSpecies(patternIndex, speciesList, allSpecies, state);
}

std::vector<std::pair<BNGcore::Map, std::size_t>>
ReactionRule::filterIdenticalByReactionCenterWithCounts(
    std::size_t patternIndex, std::vector<BNGcore::Map> maps) const {
    std::vector<std::pair<BNGcore::Map, std::size_t>> kept;
    if (maps.empty()) return kept;
    if (maps.size() == 1) {
        kept.emplace_back(std::move(maps.front()), 1);
        return kept;
    }
    if (!patternCache_ || patternIndex >= reactionCenter_.size()) {
        throw std::logic_error(
            "filterIdenticalByReactionCenter requires an initialized rule");
    }
    const auto& center = reactionCenter_[patternIndex];
    const bool isDeleteMoleculesDegradation =
        operations_.empty() && productPatterns_.empty() &&
        !reactantPatterns_.empty() && hasModifier(modifiers_, "deletemolecules");
    if (center.empty() && !isDeleteMoleculesDegradation) {
        kept.emplace_back(std::move(maps.front()), maps.size());
        return kept;
    }
    const auto& infos = patternCache_->reactantInfo;
    const auto& pattern = reactantPatterns_.at(patternIndex).getGraph();
    std::unordered_map<std::string, std::size_t> sigToIdx;
    for (auto& map : maps) {
        const auto* target = map.get_target_graph();
        if (target == nullptr) continue;
        const std::string sig = center.empty()
            ? embeddingSignature(pattern, map, *target, /*distinguishMolecules=*/true)
            : reactionCenterSignature(infos, center, map, *target, patternIndex, &operations_);
        auto it = sigToIdx.find(sig);
        if (it == sigToIdx.end()) {
            sigToIdx[sig] = kept.size();
            kept.emplace_back(std::move(map), 1);
        } else {
            ++kept[it->second].second;
        }
    }
    return kept;
}

std::vector<BNGcore::Map> ReactionRule::filterIdenticalByReactionCenter(
    std::size_t patternIndex, std::vector<BNGcore::Map> maps) const {
    auto counted = filterIdenticalByReactionCenterWithCounts(patternIndex, std::move(maps));
    std::vector<BNGcore::Map> kept;
    kept.reserve(counted.size());
    for (auto& [map, count] : counted) {
        (void)count;
        kept.push_back(std::move(map));
    }
    return kept;
}

std::vector<ReactionRule::EmbeddingResult> ReactionRule::findEmbeddingsForSpecies(
    std::size_t patternIndex,
    const SpeciesList& speciesList,
    const std::vector<std::size_t>& candidateSpecies,
    ExecutionState& state,
    const Model* /*model*/,
    const ExecutionHooks* hooks) const {
    prepareExecutionState(state);
    auto& execution = *state.impl_;
    std::vector<EmbeddingResult> results;
    const auto& reactantPattern = reactantPatterns_.at(patternIndex);
    const auto& pattern = reactantPattern.getGraph();
    const auto& plan = patternCache_->reactantMatchPlans.at(patternIndex);
    static const bool debug = std::getenv("BNG_DEBUG_EMBEDDINGS") != nullptr;

    // Reuse epoch-stamped searched-species array to avoid O(speciesList.size())
    // allocation and zero-fill on every findEmbeddingsForSpecies call.
    if (execution.alreadySearchedEpoch.size() < speciesList.size()) {
        execution.alreadySearchedEpoch.resize(speciesList.size(), 0);
    }
    if (++execution.searchEpoch == 0) {
        std::fill(execution.alreadySearchedEpoch.begin(),
                  execution.alreadySearchedEpoch.end(), 0);
        execution.searchEpoch = 1;
    }
    const std::uint32_t curEpoch = execution.searchEpoch;
    auto* epochArr = execution.alreadySearchedEpoch.data();
    const std::size_t epochLen = execution.alreadySearchedEpoch.size();
    if (patternIndex < execution.patternMatches.size()) {
        for (const auto& existing : execution.patternMatches[patternIndex]) {
            if (existing.speciesIndex < epochLen) {
                epochArr[existing.speciesIndex] = curEpoch;
            }
        }
    }

    const auto& patternMoleculeReqs = plan.molReqs;
    const auto& requiredStatefulComps = plan.requiredStatefulComps;
    const std::size_t minBoundBondsNeeded = plan.minBoundBondsNeeded;
    const bool needsAnyBoundBond = plan.needsAnyBoundBond;
    const bool hasPreFilter =
        !patternMoleculeReqs.empty() || needsAnyBoundBond || !requiredStatefulComps.empty();

    std::vector<std::size_t> sortedCandidatesStorage;
    const std::vector<std::size_t>* sortedCandidatesPtr = &candidateSpecies;
    if (!std::is_sorted(candidateSpecies.begin(), candidateSpecies.end())) {
        sortedCandidatesStorage.assign(candidateSpecies.begin(), candidateSpecies.end());
        std::sort(sortedCandidatesStorage.begin(), sortedCandidatesStorage.end());
        sortedCandidatesPtr = &sortedCandidatesStorage;
    }
    const auto& sortedCandidates = *sortedCandidatesPtr;

    // Precompute rule/pattern-constant flags outside the species loop.
    const bool speciesLevelTransport = reactantPattern.isCompartmentPrefix() &&
        patternIndex < patternCache_->speciesTransportTarget.size() &&
        patternCache_->speciesTransportTarget[patternIndex].has_value() &&
        productPatterns_[*patternCache_->speciesTransportTarget[patternIndex]].isCompartmentPrefix();
    const bool speciesLevelDeletion = deletesWholeReactantPatternForExecution(
        *this, patternIndex, hooks);
    const bool singleEmbeddingPerSpecies = speciesLevelTransport || speciesLevelDeletion;
    const bool matchOnce = isReactantMatchOnce(patternIndex);
    const bool rxnCenterEmpty = reactionCenter_.at(patternIndex).empty();
    const bool isDeleteMoleculesDegradation = operations_.empty()
        && productPatterns_.empty() && !reactantPatterns_.empty()
        && deleteMoleculesEnabled(modifiers_, hooks, patternCache_->hasDeleteMoleculesModifier);
    const bool hasCompiledFingerprint = hooks != nullptr &&
        static_cast<bool>(hooks->localRateFingerprint);
    const bool hasProductScopeSignature = hooks != nullptr &&
        static_cast<bool>(hooks->productScopeMatchSignature);
    const bool hasPrefixComp = reactantPattern.isCompartmentPrefix() &&
        !reactantPattern.getCompartment().empty();
    const std::string& patternPrefixComp = reactantPattern.getCompartment();

    // Reuse one UllmannSGIso instance across all candidate species so Ga metadata,
    // Ga adjacency, and internal bitset/stack buffers are allocated once.
    BNGcore::UllmannSGIso matcher(pattern);
    const std::size_t pa = pattern.size();

    auto matchRespectsPlan = [&](BNGcore::Node* const* cur, std::size_t n) -> bool {
        for (std::size_t i = 0; i < n; ++i) {
            const auto& chk = plan.nodeChecks[i];
            const BNGcore::Node* target = cur[i];
            if (target == nullptr) return false;
            if (chk.isMol) {
                if (chk.requiredComp != nullptr) {
                    const auto& targetComp = target->get_compartment();
                    if (!targetComp.empty() && *chk.requiredComp != targetComp) {
                        return false;
                    }
                }
            } else if (chk.isComp && chk.bondMode != 2) {
                std::size_t targetBonds = 0;
                for (auto edge = target->edges_out_begin();
                     edge != target->edges_out_end(); ++edge) {
                    if (isBondNode(**edge)) ++targetBonds;
                }
                if (chk.bondMode == 1) {
                    if (targetBonds < chk.patternBondCount) return false;
                } else if (targetBonds != chk.patternBondCount) {
                    return false;
                }
            }
        }
        return true;
    };

    // Hoisted buffers for multi-match species deduplication.
    std::string sigBuf;
    sigBuf.reserve(128);
    std::unordered_map<std::string, std::size_t> signatureToResultIndex;
    std::vector<BNGcore::Node*> firstMatchNodes;
    firstMatchNodes.reserve(pa);
    std::vector<std::uintptr_t> targetBondsScratch;

    auto buildSignature = [&](std::size_t speciesIndex,
                              const SpeciesGraph& candidateGraph,
                              const BNGcore::PatternGraph& targetGraph,
                              BNGcore::Node* const* cur,
                              const BNGcore::Map* existingMap) {
        sigBuf.clear();
        appendSizeT(sigBuf, speciesIndex);
        sigBuf.push_back('|');
        if (rxnCenterEmpty) {
            if (isDeleteMoleculesDegradation) {
                if (existingMap != nullptr) {
                    sigBuf += embeddingSignature(pattern, *existingMap, targetGraph, true);
                } else {
                    const auto tmpMap = matcher.materialize_map();
                    sigBuf += embeddingSignature(pattern, tmpMap, targetGraph, true);
                }
            }
        } else {
            for (const auto& rc : plan.rxnCenterRows) {
                const BNGcore::Node* target = cur[rc.rowIdx];
                if (target == nullptr) continue;
                appendSizeT(sigBuf, rc.molIdx);
                sigBuf.push_back('.');
                sigBuf.push_back(rc.isComp ? '1' : '0');
                sigBuf.push_back('.');
                appendSizeT(sigBuf, rc.compIdx);
                sigBuf.push_back('=');
                appendUintptr(sigBuf, reinterpret_cast<std::uintptr_t>(target));
                sigBuf.push_back(';');
            }
            for (const auto& pair : plan.deletedPairs) {
                targetBondsScratch.clear();
                for (std::size_t brow : pair.sharedBondRows) {
                    if (const BNGcore::Node* tb = cur[brow]) {
                        targetBondsScratch.push_back(reinterpret_cast<std::uintptr_t>(tb));
                    }
                }
                if (targetBondsScratch.size() > 1 ||
                    (targetBondsScratch.size() == 1 && pair.multiSideBond)) {
                    if (pair.deletes >= targetBondsScratch.size()) {
                        std::sort(targetBondsScratch.begin(), targetBondsScratch.end());
                    }
                    sigBuf += "db(";
                    appendSizeT(sigBuf, pair.molA);
                    sigBuf.push_back('.');
                    appendSizeT(sigBuf, pair.compA);
                    sigBuf.push_back(',');
                    appendSizeT(sigBuf, pair.molB);
                    sigBuf.push_back('.');
                    appendSizeT(sigBuf, pair.compB);
                    sigBuf += ")=";
                    for (std::uintptr_t ptr : targetBondsScratch) {
                        appendUintptr(sigBuf, ptr);
                        sigBuf.push_back(',');
                    }
                    sigBuf.push_back(';');
                }
            }
        }
        if (hasCompiledFingerprint) {
            for (const auto& mr : plan.molRows) {
                if (const BNGcore::Node* target = cur[mr.rowIdx]) {
                    const std::string fp = hooks->localRateFingerprint(
                        patternIndex, mr.molIdx, target, candidateGraph);
                    if (!fp.empty()) {
                        sigBuf += "|obs:";
                        sigBuf += fp;
                    }
                }
            }
        }
        if (hasProductScopeSignature) {
            for (const auto& mr : plan.molRows) {
                if (const BNGcore::Node* target = cur[mr.rowIdx]) {
                    const std::string signature = hooks->productScopeMatchSignature(
                        patternIndex, mr.molIdx, target, targetGraph);
                    if (!signature.empty()) {
                        sigBuf += "|product-scope:";
                        sigBuf += signature;
                    }
                }
            }
        }
    };

    for (std::size_t speciesIndex : sortedCandidates) {
        if (speciesIndex >= speciesList.size()) continue;

        // Skip species that have already been searched in previous iterations
        // (or repeated entries in candidateSpecies).
        if (epochArr[speciesIndex] == curEpoch) {
            continue;
        }
        epochArr[speciesIndex] = curEpoch;

        // Apply include/exclude reactant filters
        const auto& speciesObj = speciesList.get(speciesIndex);
        const auto& candidateGraph = speciesObj.getSpeciesGraph();
        const bool passesCompiledReactantFilter = hooks != nullptr && hooks->reactantFilter
            ? hooks->reactantFilter(patternIndex, candidateGraph)
            : passesReactantFilters(patternIndex, candidateGraph);
        if (!passesCompiledReactantFilter) {
            continue;
        }
        // Species-level compartment check: if reactant pattern has a species-level
        // PREFIX compartment (e.g., @PM:R.R or @EM:R with colon syntax), only match
        // species with the same species-level compartment. Suffix annotations like
        // TF(d~pY)@CP are per-molecule and handled by embeddingRespectsNodeStates.
        if (hasPrefixComp && speciesObj.getCompartment() != patternPrefixComp) {
            continue;
        }

        // Indexed structural pre-filter using targetGraph.match_index():
        // O(requirements) bucket lookups instead of scanning every node of targetGraph.
        const auto& targetGraph = candidateGraph.getGraph();
        if (!targetGraph.empty() && hasPreFilter) {
            const auto& gidx = targetGraph.match_index();
            const auto* entries = gidx.entries.data();
            bool prefilterOk = true;

            // 1. Required molecule counts (O(log K) bucket lookup per distinct molecule type).
            for (const auto& req : patternMoleculeReqs) {
                const auto* bucket = gidx.find_bucket(req.typeHash);
                if (bucket == nullptr || bucket->mol_count < req.needed) {
                    prefilterOk = false;
                    break;
                }
                if (bucket->uniform_type == req.type && !req.type->is_bond_type()) {
                    // Uniform bucket: bucket->mol_count is already the exact count of req.type molecules.
                    continue;
                }
                std::size_t matched = 0;
                for (uint32_t k = bucket->start; k < bucket->end; ++k) {
                    const auto& ent = entries[k];
                    if (ent.in_deg != 0) continue;
                    const BNGcore::NodeType* tt = ent.type;
                    if (tt->is_bond_type()) continue;
                    if (req.type == tt || req.type->equals_slow(*tt)) {
                        if (++matched >= req.needed) break;
                    }
                }
                if (matched < req.needed) {
                    prefilterOk = false;
                    break;
                }
            }
            if (!prefilterOk) continue;

            // 2. Required bound-bond count (scans only the bond-type bucket).
            if (minBoundBondsNeeded > 0) {
                if (gidx.bond_bucket_idx < 0) continue;
                const auto& bbucket = gidx.buckets[static_cast<std::size_t>(gidx.bond_bucket_idx)];
                if (static_cast<std::size_t>(bbucket.end - bbucket.start) < minBoundBondsNeeded) {
                    continue;
                }
                std::size_t targetBoundBonds = 0;
                for (uint32_t k = bbucket.start; k < bbucket.end; ++k) {
                    const auto& st = entries[k].node->get_state();
                    const bool isBound = (&st == &BNGcore::BOUND_STATE) ||
                        ((&st != &BNGcore::UNBOUND_STATE) &&
                         ((&st.get_type() == &BNGcore::BOND_STATE_TYPE)
                              ? static_cast<const BNGcore::LabelState&>(st).equals_same_type(BNGcore::BOUND_STATE)
                              : (st == BNGcore::BOUND_STATE)));
                    if (isBound) {
                        if (++targetBoundBonds >= minBoundBondsNeeded) break;
                    }
                }
                if (targetBoundBonds < minBoundBondsNeeded) continue;
            }

            // 3. Required concrete component states (scans only each component type's bucket).
            for (const auto& req : requiredStatefulComps) {
                const auto* bucket = gidx.find_bucket(req.typeHash);
                if (bucket == nullptr) {
                    prefilterOk = false;
                    break;
                }
                bool found = false;
                const bool uniformSame = (bucket->uniform_type == req.type);
                for (uint32_t k = bucket->start; k < bucket->end; ++k) {
                    const auto& ent = entries[k];
                    if (ent.in_deg == 0) continue;
                    if (uniformSame || req.type == ent.type || req.type->equals_slow(*ent.type)) {
                        const auto& ts = ent.node->get_state();
                        const bool stEq = (req.labelState != nullptr && &ts.get_type() == req.stateType)
                            ? req.labelState->equals_same_type(static_cast<const BNGcore::LabelState&>(ts))
                            : (req.node->get_state() == ts);
                        if (stEq) {
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    prefilterOk = false;
                    break;
                }
            }
            if (!prefilterOk) continue;
        }

        matcher.reset_target(targetGraph);

        const std::size_t speciesStart = results.size();
        std::size_t validMatches = 0;
        bool sigTableReady = false;

        const std::size_t mapsBeforeDedup = matcher.for_each_match(
            [&](BNGcore::Node* const* cur, std::size_t n) -> bool {
                if (!matchRespectsPlan(cur, n)) {
                    return true;
                }
                ++validMatches;
                if (validMatches == 1) {
                    results.push_back(EmbeddingResult {
                        speciesIndex, matcher.materialize_map(), 1, 1.0
                    });
                    if (singleEmbeddingPerSpecies) {
                        return false;
                    }
                    firstMatchNodes.assign(cur, cur + n);
                    return true;
                }

                if (!sigTableReady) {
                    signatureToResultIndex.clear();
                    buildSignature(
                        speciesIndex, candidateGraph, targetGraph,
                        firstMatchNodes.data(), &results[speciesStart].map);
                    signatureToResultIndex.emplace(sigBuf, speciesStart);
                    sigTableReady = true;
                }

                buildSignature(speciesIndex, candidateGraph, targetGraph, cur, nullptr);
                auto [it, inserted] = signatureToResultIndex.emplace(sigBuf, results.size());
                if (!inserted) {
                    if (it->second < results.size()) {
                        results[it->second].multiplicity++;
                    }
                    if (debug) {
                        std::cerr << "[DEBUG] Rule " << ruleName_ << " pattern " << patternIndex
                                  << " species " << speciesIndex << ": DUPLICATE signature " << sigBuf << "\n";
                    }
                    return true;
                }
                results.push_back(EmbeddingResult {
                    speciesIndex, matcher.materialize_map(), 1, 1.0
                });
                return true;
            });

        if (matchOnce && !singleEmbeddingPerSpecies && validMatches > 1) {
            std::size_t totalMultiplicity = 0;
            for (std::size_t i = speciesStart; i < results.size(); ++i) {
                totalMultiplicity += results[i].multiplicity;
            }
            if (totalMultiplicity > 1) {
                for (std::size_t i = speciesStart; i < results.size(); ++i) {
                    results[i].matchOnceWeight =
                        static_cast<double>(results[i].multiplicity) /
                        static_cast<double>(totalMultiplicity);
                }
            }
        }
        if (debug && mapsBeforeDedup > 0) {
            std::cerr << "[DEBUG] Rule " << ruleName_ << " pattern " << patternIndex
                      << " species " << speciesIndex << ": " << mapsBeforeDedup << " Ullmann maps → "
                      << results.size() << " unique embeddings\n";
        }
    }

    return results;
}

void ReactionRule::clearPatternMatchCache() const {
    clearPatternMatchCache(compatibilityState());
}

void ReactionRule::clearPatternMatchCache(ExecutionState& state) const {
    prepareExecutionState(state);
    auto& execution = *state.impl_;
    execution.patternMatches.assign(reactantPatterns_.size(), {});
    execution.matchesInitialized = false;
    execution.lastSpeciesListCapacity = 0;
    // Clear iteration tracking only on full cache reset (between generate_network calls),
    // not on vector reallocation within a single generation.
    execution.lastProcessedInIteration.clear();
    // Reset synthesis flag so zero-order rules fire again on re-generation
    execution.synthesisApplied = false;
    // Recursively clear the reverse rule's cache so that bidirectional rules
    // re-discover embeddings on the next generate_network call.
    if (execution.reverseRule && execution.reverseState) {
        execution.reverseRule->clearPatternMatchCache(*execution.reverseState);
    }
}

std::size_t ReactionRule::expandRule(
    SpeciesList& speciesList,
    RxnList& rxnList,
    std::size_t currentIteration,
    const std::function<bool(const SpeciesGraph&)>& productFilter,
    std::size_t speciesBoundary,
    const Model* model,
    const ExecutionHooks* hooks) const {
    return expandRule(
        speciesList,
        rxnList,
        currentIteration,
        compatibilityState(),
        productFilter,
        speciesBoundary,
        model,
        hooks);
}

std::size_t ReactionRule::expandRule(
    SpeciesList& speciesList,
    RxnList& rxnList,
    std::size_t currentIteration,
    ExecutionState& state,
    const std::function<bool(const SpeciesGraph&)>& productFilter,
    std::size_t speciesBoundary,
    const Model* model,
    const ExecutionHooks* hooks) const {
    prepareExecutionState(state);
    if (patternCache_ && !patternCache_->wildcardBondBreakError.empty()) {
        throw std::runtime_error(patternCache_->wildcardBondBreakError);
    }
    auto& execution = *state.impl_;

    // --- Reverse rule delegation ---
    if (bidirectional_ && !rates_.empty()) {
        if (!execution.reverseRule) {
            // Transform modifiers for reverse rule (Perl convention):
            // Forward's exclude_reactants → Reverse's exclude_products
            // Forward's include_reactants → Reverse's include_products
            // Forward's exclude_products → Reverse's exclude_reactants
            // Forward's include_products → Reverse's include_reactants
            std::vector<std::string> reverseModifiers;
            for (const auto& mod : modifiers_) {
                std::string lowerMod = mod;
                std::transform(lowerMod.begin(), lowerMod.end(), lowerMod.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (lowerMod == "matchonce") {
                    // Per-pattern MatchOnce on forward reactants never leaks onto
                    // the reverse direction; product-side {MatchOnce} is carried
                    // directly on productPatterns_[i].isMatchOnce().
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
            execution.reverseRule = std::make_unique<ReactionRule>(
                std::string("_reverse__") + ruleName_,
                label_.empty() ? std::string("_reverse") : std::string("_reverse__") + label_,
                products_,
                reactants_,
                std::vector<Expression>{rates_.size() > 1 ? rates_[1] : rates_.front()},
                std::move(reverseModifiers),
                false,
                productPatterns_,
                reactantPatterns_);
            execution.reverseRule->setHasScopePrefix(hasScopePrefix_);
            execution.reverseRule->setAbsoluteFlux(absoluteFlux_);
            if (delayExpression_.has_value()) {
                execution.reverseRule->setDelay(*delayExpression_, nonConsuming_);
            }
            if (hasDrivingWork_) {
                execution.reverseRule->setDrivingWorkExpression(
                    ast::Expression::unary("-", drivingWork_));
            }
            execution.reverseState = execution.reverseRule->createExecutionState();
        }
        const ExecutionHooks* reverseHooks = hooks != nullptr ? hooks->reverse : nullptr;
        execution.reverseRule->expandRule(
            speciesList,
            rxnList,
            currentIteration,
            *execution.reverseState,
            productFilter,
            speciesBoundary,
            model,
            reverseHooks);
    }

    if (reactantPatterns_.empty()) {
        // Synthesis rule (0th order): no reactants, just create products.
        // Fire once to add product species and the synthesis reaction.
        if (!execution.synthesisApplied) {
            execution.synthesisApplied = true;
            // Build product species from product patterns
            std::vector<std::size_t> productIndices;
            std::vector<std::string> productLabels;
            std::vector<SpeciesGraph> productGraphs;
            std::vector<std::size_t> productPatternIndices;
            productGraphs.reserve(productPatterns_.size());
            productPatternIndices.reserve(productPatterns_.size());
            for (std::size_t patternIndex = 0;
                 patternIndex < productPatterns_.size(); ++patternIndex) {
                const auto& productPattern = productPatterns_[patternIndex];
                BNGcore::PatternGraph productGraph;
                auto clones = cloneGraphIntoTarget(productPattern.getGraph(), productGraph);
                std::string compartmentToUse;
                const auto& patternCompartment = productPattern.getCompartment();
                if (!g_compartmentDimensions.empty()) {
                    std::set<std::string> surfaces, volumes;
                    for (auto nodeIter = productGraph.begin(); nodeIter != productGraph.end(); ++nodeIter) {
                        if (!isMoleculeNode(**nodeIter)) continue;
                        auto mc = (*nodeIter)->get_compartment();
                        if (mc.empty() && !patternCompartment.empty()) {
                            mc = patternCompartment;
                        }
                        if (mc.empty()) continue;
                        auto dimIt = g_compartmentDimensions.find(mc);
                        if (dimIt != g_compartmentDimensions.end()) {
                            if (dimIt->second == 2) surfaces.insert(mc);
                            else if (dimIt->second == 3) volumes.insert(mc);
                        }
                    }
                    if (surfaces.empty()) {
                        if (volumes.size() == 1) {
                            compartmentToUse = *volumes.begin();
                        } else if (volumes.size() > 1) {
                            return 0;
                        }
                    } else if (surfaces.size() == 1) {
                        const auto& surface = *surfaces.begin();
                        bool valid = true;
                        for (const auto& vol : volumes) {
                            if (!isAdjacentToSurface(vol, surface)) {
                                valid = false;
                                break;
                            }
                        }
                        if (!valid) {
                            return 0;
                        }
                        compartmentToUse = surface;
                    } else {
                        return 0;
                    }
                }
                if (compartmentToUse.empty()) {
                    compartmentToUse = patternCompartment;
                }
                if (!compartmentToUse.empty()) {
                    for (auto nodeIter = productGraph.begin(); nodeIter != productGraph.end(); ++nodeIter) {
                        if (isMoleculeNode(**nodeIter) && (*nodeIter)->get_compartment().empty()) {
                            (*nodeIter)->set_compartment(compartmentToUse);
                        }
                    }
                }
                clearComponentLabels(productGraph);
                if (!verifyBondTopology(productGraph)) {
                    return 0;
                }
                SpeciesGraph sg(productGraph, compartmentToUse);
                if (productFilter && !productFilter(sg)) {
                    return 0;
                }
                productGraphs.push_back(std::move(sg));
                productPatternIndices.push_back(patternIndex);
            }
            if (hooks != nullptr && hooks->rejectZeroRate) {
                RateCandidateContext candidate;
                candidate.productSpeciesGraphs.reserve(productGraphs.size());
                for (const auto& productGraph : productGraphs) {
                    candidate.productSpeciesGraphs.push_back(&productGraph);
                }
                candidate.productPatternIndices = productPatternIndices;
                if (hooks->rejectZeroRate(candidate)) return 0;
            }
            for (std::size_t productIndex = 0;
                 productIndex < productGraphs.size(); ++productIndex) {
                const std::string resolvedCompartment =
                    productGraphs[productIndex].getCompartment();
                auto product = Species(
                    std::move(productGraphs[productIndex]), 0.0, false,
                    resolvedCompartment);
                std::string exact;
                const auto exactIndex = speciesList.findExact(product, exact);
                std::size_t index;
                if (exactIndex) {
                    index = *exactIndex;
                } else {
                    product.getSpeciesGraph().canonicalLabel();
                    index = speciesList.addWithExactKey(std::move(product), std::move(exact)).first;
                }
                productLabels.push_back(speciesList.get(index).getSpeciesGraph().canonicalLabel());
                productIndices.push_back(index);
            }
            std::sort(productLabels.begin(), productLabels.end());
            std::sort(productIndices.begin(), productIndices.end());
            const std::string label = ruleName_ + "|synth->" + [&]{
                std::string s;
                for (const auto& l : productLabels) s += l + ";";
                return s;
            }();
            const bool hasTotalRate = std::any_of(
                modifiers_.begin(), modifiers_.end(), [](const std::string& mod) {
                    std::string lower = mod;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    return lower == "totalrate";
                });
            rxnList.add(Rxn(
                label,
                {},  // empty reactants
                productIndices,
                rates_.empty() ? "0" : rates_.front().toString(),
                1.0,
                ruleName_,
                rates_.empty() ? std::nullopt : std::optional<Expression>(rates_.front()),
                delayExpression_, nonConsuming_, absoluteFlux_, hasTotalRate));
            return 1;
        }
        return 0;
    }

    // --- Cache invalidation on vector reallocation ---
    if (speciesList.capacity() != execution.lastSpeciesListCapacity) {
        execution.patternMatches.assign(reactantPatterns_.size(), {});
        execution.matchesInitialized = false;
        execution.lastSpeciesListCapacity = speciesList.capacity();
        // NOTE: Do NOT clear lastProcessedInIteration here.
        // Pattern match cache uses pointers (invalidated by reallocation),
        // but iteration tracking uses species indices (still valid).
    }

    if (!execution.matchesInitialized || execution.patternMatches.size() != reactantPatterns_.size()) {
        execution.patternMatches.assign(reactantPatterns_.size(), {});
        execution.matchesInitialized = false;
    }

    // --- Collect new species (not processed by THIS RULE in current iteration) ---
    static const bool debug = std::getenv("BNG_DEBUG_RULES") != nullptr;
    const bool isBimolecular = reactantPatterns_.size() >= 2;

    std::vector<std::size_t> newSpecies;

    // Ensure the vector is sized appropriately (speciesBoundary defaults to SIZE_MAX).
    const std::size_t effectiveBoundary = std::min(speciesList.size(), speciesBoundary);
    if (execution.lastProcessedInIteration.size() < effectiveBoundary) {
        execution.lastProcessedInIteration.resize(effectiveBoundary, static_cast<std::size_t>(-1));
    }

    for (std::size_t i = 0; i < effectiveBoundary; ++i) {
        const bool hasIter = (i < execution.lastProcessedInIteration.size() && execution.lastProcessedInIteration[i] != static_cast<std::size_t>(-1));
        const std::size_t lastIter = hasIter ? execution.lastProcessedInIteration[i] : 0;

        const bool notYetProcessed = !speciesList.get(i).rulesApplied();
        const bool notProcessedByThisRuleInCurrentIteration = (!hasIter || lastIter < currentIteration);
        const bool neverProcessedByThisRule = !hasIter;

        // Unimolecular: only process species never seen by this rule before.
        // Using neverProcessedByThisRule (not just notProcessedInCurrentIteration)
        // prevents re-processing species across iterations, which would cause
        // duplicate reactions and doubled stat factors.
        // Bimolecular rules retain matches for species already processed.  A
        // new match is combined with those retained matches during the
        // trigger pass below, so old species must not be searched and
        // appended again.
        if (!isBimolecular) {
            // Unimolecular: process only never-before-seen species
            if (neverProcessedByThisRule && notYetProcessed) {
                newSpecies.push_back(i);
            }
        } else {
            // Search only species not yet marked RulesApplied.  This mirrors
            // BNG2's expand_rule/RuleInstances flow: find_embeddings searches
            // only the new species while RuleInstances retains old matches
            // (BNG2/Perl2/RxnRule.pm:2958-2984).
            if (notYetProcessed && notProcessedByThisRuleInCurrentIteration) {
                newSpecies.push_back(i);
            }
        }
    }
    if (debug) {
        std::cerr << "[DEBUG] Rule " << ruleName_ << " iter=" << currentIteration
                  << ": newSpecies={";
        for (auto idx : newSpecies) std::cerr << idx << ",";
        std::cerr << "} trackedCapacity=" << execution.lastProcessedInIteration.size() << "\n";
    }
    if (newSpecies.empty()) {
        return 0;
    }

    const bool cacheNeedsRebuild = !execution.matchesInitialized;
    const std::size_t nPatterns = reactantPatterns_.size();
    std::size_t created = 0;

    if (debug) {
        std::cerr << "[DEBUG] Rule " << ruleName_ << ": nPatterns=" << nPatterns
                  << " cacheNeedsRebuild=" << cacheNeedsRebuild << "\n";
    }

    // Two-phase: update all caches, then enumerate
    // Phase 1: Find new embeddings for ALL patterns and update caches.
    // Phase 2: For each pattern with new matches, enumerate combinations
    //          with that pattern as trigger.

    std::vector<std::size_t> firstNewPerPattern(nPatterns, 0);
    bool anyNewMatches = false;

    // Phase 1: Update all pattern caches
    for (std::size_t patternIndex = nPatterns; patternIndex-- > 0;) {
        std::vector<std::size_t> searchSet;
        if (cacheNeedsRebuild) {
            for (std::size_t i = 0; i < std::min(speciesList.size(), speciesBoundary); ++i) {
                searchSet.push_back(i);
            }
        } else {
            searchSet = newSpecies;
        }

        auto newMatches = findEmbeddingsForSpecies(patternIndex, speciesList, searchSet, state, model, hooks);

        firstNewPerPattern[patternIndex] = execution.patternMatches[patternIndex].size();

        if (cacheNeedsRebuild && !newMatches.empty()) {
            // Partition: "old" species (processed by this rule in a previous iteration)
            // go first; "new" species (never processed by this rule) go after.
            // This ensures the enumeration's trigger/non-trigger split correctly
            // avoids re-enumerating already-counted combinations.
            std::stable_partition(newMatches.begin(), newMatches.end(),
                [&execution](const EmbeddingResult& m) {
                    return m.speciesIndex < execution.lastProcessedInIteration.size() &&
                           execution.lastProcessedInIteration[m.speciesIndex] != static_cast<std::size_t>(-1);
                });

            std::size_t oldCount = 0;
            for (const auto& m : newMatches) {
                if (m.speciesIndex < execution.lastProcessedInIteration.size() &&
                    execution.lastProcessedInIteration[m.speciesIndex] != static_cast<std::size_t>(-1)) {
                    ++oldCount;
                }
            }
            firstNewPerPattern[patternIndex] = execution.patternMatches[patternIndex].size() + oldCount;
        }

        if (!newMatches.empty()) {
            anyNewMatches = true;
            execution.patternMatches[patternIndex].insert(
                execution.patternMatches[patternIndex].end(),
                std::make_move_iterator(newMatches.begin()),
                std::make_move_iterator(newMatches.end()));
        }
    }

    if (debug) {
        std::cerr << "[DEBUG] Rule " << ruleName_ << " after Phase 1: anyNewMatches=" << anyNewMatches << "\n";
        for (std::size_t i = 0; i < nPatterns; ++i) {
            std::cerr << "[DEBUG]   pattern[" << i << "]: " << execution.patternMatches[i].size() << " total matches\n";
        }
    }

    if (!anyNewMatches) {
        if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": no new matches, returning 0\n";
        execution.matchesInitialized = true;
        execution.lastSpeciesListCapacity = speciesList.capacity();
        // Mark processed even if no matches
        for (std::size_t idx : newSpecies) {
            if (idx >= execution.lastProcessedInIteration.size()) {
                execution.lastProcessedInIteration.resize(idx + 1, static_cast<std::size_t>(-1));
            }
            execution.lastProcessedInIteration[idx] = currentIteration;
        }
        return 0;
    }

    // Check if all patterns have at least one match
    bool allNonEmpty = true;
    for (const auto& matches : execution.patternMatches) {
        if (matches.empty()) {
            allNonEmpty = false;
            break;
        }
    }
    if (!allNonEmpty) {
        if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": not all patterns have matches, returning 0\n";
        execution.matchesInitialized = true;
        execution.lastSpeciesListCapacity = speciesList.capacity();
        // Mark processed even if not all patterns match
        for (std::size_t idx : newSpecies) {
            if (idx >= execution.lastProcessedInIteration.size()) {
                execution.lastProcessedInIteration.resize(idx + 1, static_cast<std::size_t>(-1));
            }
            execution.lastProcessedInIteration[idx] = currentIteration;
        }
        return 0;
    }

    // Phase 2: Enumerate for each pattern that has new matches.
    // Iterate triggers in reverse order (matching Perl's expand_rule).
    // To avoid double-counting (new×new) combinations:
    //   - The trigger pattern iterates from firstNew to end (new matches only).
    //   - Non-trigger patterns that were ALREADY processed as triggers
    //     iterate from 0 to firstNew (old matches only, since new×new was
    //     already counted when that pattern was the trigger).
    //   - Non-trigger patterns NOT YET processed iterate from 0 to end (all).
    std::unordered_set<std::size_t> alreadyTriggered;
    for (std::size_t patternIndex = nPatterns; patternIndex-- > 0;) {
        const std::size_t firstNew = firstNewPerPattern[patternIndex];
        if (firstNew >= execution.patternMatches[patternIndex].size()) {
            if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": pattern " << patternIndex << " has no new matches, skipping\n";
            continue;  // No new matches for this pattern
        }

        if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": enumerating with pattern " << patternIndex << " as trigger\n";

        std::vector<EmbeddingResult> matchSet(nPatterns);
        std::size_t enumerateCalls = 0;
        std::function<void(std::size_t)> enumerate = [&](std::size_t idx) {
            if (idx == nPatterns) {
                ++enumerateCalls;
                if (buildReaction(matchSet, speciesList, rxnList, productFilter, model, hooks)) {
                    ++created;
                    if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": created reaction #" << created << "\n";
                }
                return;
            }

            std::size_t begin = 0;
            std::size_t end = execution.patternMatches[idx].size();

            if (idx == patternIndex) {
                // Trigger: new matches only
                begin = firstNew;
            } else if (alreadyTriggered.count(idx)) {
                // Already triggered: use old matches only (new×new already counted)
                end = firstNewPerPattern[idx];
            }

            for (std::size_t i = begin; i < end; ++i) {
                matchSet[idx] = execution.patternMatches[idx][i];
                enumerate(idx + 1);
            }
        };

        enumerate(0);
        if (debug) std::cerr << "[DEBUG] Rule " << ruleName_ << ": enumerate called " << enumerateCalls << " times\n";
        alreadyTriggered.insert(patternIndex);
    }

    execution.matchesInitialized = true;
    execution.lastSpeciesListCapacity = speciesList.capacity();

    // Mark these species as processed by this rule in this iteration
    for (std::size_t idx : newSpecies) {
        if (idx >= execution.lastProcessedInIteration.size()) {
            execution.lastProcessedInIteration.resize(idx + 1, static_cast<std::size_t>(-1));
        }
        execution.lastProcessedInIteration[idx] = currentIteration;
    }

    return created;
}

bool ReactionRule::buildReaction(
    const std::vector<EmbeddingResult>& matchSet,
    SpeciesList& speciesList,
    RxnList& rxnList,
    const std::function<bool(const SpeciesGraph&)>& productFilter,
    const Model* /*model*/,
    const ExecutionHooks* hooks) const {
    static const bool debug = (std::getenv("BNG_DEBUG_BUILD_RXN") != nullptr);
    const auto& reactantInfo = patternCache_->reactantInfo;
    const auto& productInfo = patternCache_->productInfo;
    RateCandidateContext candidate;
    if (hooks != nullptr && hooks->rejectZeroRate) {
        candidate.speciesGraphs.reserve(matchSet.size());
        candidate.mappedMolecules.reserve(matchSet.size());
        for (std::size_t patternIndex = 0;
             patternIndex < matchSet.size() && patternIndex < reactantInfo.size();
             ++patternIndex) {
            const auto& speciesGraph =
                speciesList.get(matchSet[patternIndex].speciesIndex)
                    .getSpeciesGraph();
            candidate.speciesGraphs.push_back(&speciesGraph);
            candidate.mappedMolecules.emplace_back();
            auto& mappedMolecules = candidate.mappedMolecules.back();
            mappedMolecules.reserve(reactantInfo[patternIndex].molecules.size());
            for (const auto& molecule : reactantInfo[patternIndex].molecules) {
                mappedMolecules.push_back(
                    matchSet[patternIndex].map.mapf(molecule.node));
            }
        }
        if (hooks->rejectZeroRate(candidate)) {
            return false;
        }
    }
    std::vector<std::size_t> reactantIndices;
    reactantIndices.reserve(matchSet.size());
    std::vector<std::string> allReactantCompartments;
    allReactantCompartments.reserve(matchSet.size());
    std::string inferredCompartment;
    bool sameCompartment = true;

    BNGcore::PatternGraph aggregateGraph;
    std::vector<FlatNodeMap> cloneMaps;
    cloneMaps.reserve(matchSet.size());
    std::unordered_map<const BNGcore::Node*, std::string> aggMolSpeciesComp;

    for (const auto& match : matchSet) {
        const auto& matchedGraph = speciesList.get(match.speciesIndex).getSpeciesGraph().getGraph();
        auto cloneMap = cloneGraphIntoTarget(matchedGraph, aggregateGraph);
        const auto& compartment = speciesList.get(match.speciesIndex).getCompartment();
        if (!compartment.empty()) {
            for (const auto& [srcNode, dstNode] : cloneMap.entries) {
                (void)srcNode;
                if (dstNode != nullptr && isMoleculeNode(*dstNode) &&
                    dstNode->get_compartment().empty()) {
                    aggMolSpeciesComp[dstNode] = compartment;
                }
            }
        }
        cloneMaps.push_back(std::move(cloneMap));
        reactantIndices.push_back(match.speciesIndex);
        allReactantCompartments.push_back(compartment);
        if (reactantIndices.size() == 1) {
            inferredCompartment = compartment;
        } else if (compartment != inferredCompartment) {
            sameCompartment = false;
        }
    }

    // Perl's interactingSet check (SpeciesGraph.pm:955-1009):
    // Reactant species must be compartment-compatible:
    // - All surfaces must be the same, all volumes must be the same
    // - If surface + volume, they must be adjacent
    // - No mix of compartment/no-compartment species
    if (matchSet.size() > 1 && !g_compartmentDimensions.empty()) {
        std::vector<std::string> reactantCompartments;
        reactantCompartments.reserve(matchSet.size());
        bool allExplicit3DVolumes = true;
        for (const auto& match : matchSet) {
            const auto& comp = speciesList.get(match.speciesIndex).getCompartment();
            reactantCompartments.push_back(comp);
            if (comp.empty()) {
                allExplicit3DVolumes = false;
            } else {
                const auto dimIt = g_compartmentDimensions.find(comp);
                if (dimIt == g_compartmentDimensions.end() || dimIt->second != 3) {
                    allExplicit3DVolumes = false;
                }
            }
        }
        if (!compartmentsFormInteractingSet(reactantCompartments)) {
            // Only permit distinct 3D volumes for explicitly-compartmented
            // population replacement or SBML absolute-flux rules with no bond
            // operations (e.g. `@left:R() + @right:G() -> @left:RG()`).
            bool allPatternsExplicitlyCompartmented = !reactantPatterns_.empty();
            for (std::size_t pi = 0; pi < reactantPatterns_.size(); ++pi) {
                bool hasExplicitComp = !reactantPatterns_[pi].getCompartment().empty();
                if (!hasExplicitComp && pi < reactantInfo.size() &&
                    !reactantInfo[pi].molecules.empty()) {
                    hasExplicitComp = std::all_of(
                        reactantInfo[pi].molecules.begin(),
                        reactantInfo[pi].molecules.end(),
                        [](const MoleculeInfo& mol) {
                            return !mol.node->get_compartment().empty();
                        });
                }
                if (!hasExplicitComp) {
                    allPatternsExplicitlyCompartmented = false;
                    break;
                }
            }
            const auto effectivePatternComp = [&](
                const std::vector<SpeciesGraph>& patterns,
                const std::vector<PatternInfo>& infos,
                const ComponentRef& ref) -> std::string {
                if (ref.patternIndex < infos.size() &&
                    ref.moleculeIndex < infos[ref.patternIndex].molecules.size()) {
                    const auto& molComp =
                        infos[ref.patternIndex].molecules[ref.moleculeIndex].node->get_compartment();
                    if (!molComp.empty()) return molComp;
                }
                if (ref.patternIndex < patterns.size()) {
                    return patterns[ref.patternIndex].getCompartment();
                }
                return {};
            };
            bool hasCrossCompartmentBond = false;
            for (const auto& operation : operations_) {
                if (operation.type == TransformOp::Type::AddBond ||
                    operation.type == TransformOp::Type::DeleteBond) {
                    const auto c1 = effectivePatternComp(reactantPatterns_, reactantInfo, operation.source);
                    const auto c2 = effectivePatternComp(reactantPatterns_, reactantInfo, operation.partner);
                    if (c1.empty() || c2.empty() || c1 != c2) {
                        hasCrossCompartmentBond = true;
                        break;
                    }
                }
            }
            if (!hasCrossCompartmentBond) {
                for (const auto& cb : crossBonds_) {
                    const auto c1 = effectivePatternComp(reactantPatterns_, reactantInfo, cb.reactantComponent);
                    const auto c2 = effectivePatternComp(productPatterns_, productInfo, cb.productComponent);
                    if (c1.empty() || c2.empty() || c1 != c2) {
                        hasCrossCompartmentBond = true;
                        break;
                    }
                }
            }
            if (!hasCrossCompartmentBond) {
                for (const auto& nmb : newMoleculeBonds_) {
                    const auto c1 = effectivePatternComp(productPatterns_, productInfo, nmb.productComponent1);
                    const auto c2 = effectivePatternComp(productPatterns_, productInfo, nmb.productComponent2);
                    if (c1.empty() || c2.empty() || c1 != c2) {
                        hasCrossCompartmentBond = true;
                        break;
                    }
                }
            }
            bool hasCrossVolumeTransport = !moleculeCompartmentTransports_.empty();
            if (!hasCrossVolumeTransport) {
                for (const auto& [pRef, rRef] : moleculeMappings_) {
                    if (rRef.patternIndex < reactantPatterns_.size() &&
                        pRef.patternIndex < productPatterns_.size()) {
                        const auto& rComp = reactantPatterns_[rRef.patternIndex].getCompartment();
                        const auto& pComp = productPatterns_[pRef.patternIndex].getCompartment();
                        if (!rComp.empty() && !pComp.empty() && rComp != pComp) {
                            hasCrossVolumeTransport = true;
                            break;
                        }
                    }
                }
            }
            const bool hasAbsoluteOrTotalRate =
                absoluteFlux_ || patternCache_->hasTotalRateModifier;
            const bool allowedPopulationCrossVolume =
                allExplicit3DVolumes && !hasCrossCompartmentBond &&
                (!hasCrossVolumeTransport || hasAbsoluteOrTotalRate) &&
                allPatternsExplicitlyCompartmented;
            if (!allowedPopulationCrossVolume) {
                return false;
            }
        }
    }

    auto* graph = &aggregateGraph;

    const auto mapMatchedNodeToAggregate = [&](const ComponentRef& ref, BNGcore::Node* patternNode) -> BNGcore::Node* {
        if (ref.patternIndex >= matchSet.size() || ref.patternIndex >= cloneMaps.size()) {
            return nullptr;
        }
        auto* matchedNode = matchSet[ref.patternIndex].map.mapf(patternNode);
        if (matchedNode == nullptr) {
            return nullptr;
        }
        return cloneMaps[ref.patternIndex].findNode(matchedNode);
    };

    // Capture reactant component states BEFORE operations modify/delete them
    // (needed for tag-based state propagation after operations)
    std::map<ComponentRef, std::string> capturedReactantStates;
    if (!tagComponentMap_.empty()) {
        for (const auto& [productRef, reactantRef] : tagComponentMap_) {
            const auto& compInfo = getComponentInfo(reactantInfo, reactantRef);
            auto* node = mapMatchedNodeToAggregate(reactantRef, compInfo.node);
            if (node != nullptr) {
                std::string st = node->get_state().get_BNG2_string();
                if (!st.empty() && st[0] == '~') st = st.substr(1);
                capturedReactantStates[reactantRef] = st;
            }
        }
    }

    // Map from product pattern nodes to aggregate graph clones (populated by AddMolecule)
    std::unordered_map<BNGcore::Node*, BNGcore::Node*> productCloneMaps;

    const auto deleteAggregateMolecule = [&](BNGcore::Node* molecule) {
        std::vector<BNGcore::Node*> components;
        for (auto edge = molecule->edges_out_begin(); edge != molecule->edges_out_end(); ++edge) {
            components.push_back(*edge);
        }
        for (auto* component : components) {
            std::vector<BNGcore::Node*> bondNodes;
            for (auto edge = component->edges_out_begin(); edge != component->edges_out_end(); ++edge) {
                bondNodes.push_back(*edge);
            }
            for (auto* bondNode : bondNodes) {
                safeDeleteNode(*graph, bondNode, true, molecule);
            }
            safeDeleteNode(*graph, component);
        }
        safeDeleteNode(*graph, molecule);
    };

    const bool deleteMoleculesModifier = deleteMoleculesEnabled(
        modifiers_, hooks, patternCache_->hasDeleteMoleculesModifier);
    std::vector<BNGcore::Node*> wholePatternContextMolecules;
    if (!deleteMoleculesModifier) {
        for (std::size_t pi = 0; pi < reactantPatterns_.size() && pi < matchSet.size(); ++pi) {
            if (pi >= patternCache_->deletesWholePattern.size() ||
                !patternCache_->deletesWholePattern[pi]) {
                continue;
            }

            std::unordered_set<BNGcore::Node*> matchedPatternMolecules;
            for (const auto& molecule : reactantInfo[pi].molecules) {
                auto* targetMolecule = matchSet[pi].map.mapf(molecule.node);
                if (targetMolecule != nullptr) {
                    matchedPatternMolecules.insert(targetMolecule);
                }
            }

            const auto& speciesGraph =
                speciesList.get(matchSet[pi].speciesIndex).getSpeciesGraph().getGraph();
            for (auto nodeIter = speciesGraph.begin(); nodeIter != speciesGraph.end(); ++nodeIter) {
                auto* speciesMolecule = *nodeIter;
                if (!isMoleculeNode(*speciesMolecule) ||
                    matchedPatternMolecules.find(speciesMolecule) != matchedPatternMolecules.end()) {
                    continue;
                }
                if (auto* clonedMol = cloneMaps[pi].findNode(speciesMolecule)) {
                    wholePatternContextMolecules.push_back(clonedMol);
                }
            }
        }
    }

    for (const auto& operation : operations_) {
        switch (operation.type) {
        case TransformOp::Type::AddBond: {
            const auto& lhsInfo = getComponentInfo(reactantInfo, operation.source);
            const auto& rhsInfo = getComponentInfo(reactantInfo, operation.partner);
            if (!lhsInfo.hasBond() || !rhsInfo.hasBond()) {
                break;
            }
            auto* lhsComponent = mapMatchedNodeToAggregate(operation.source, lhsInfo.node);
            auto* rhsComponent = mapMatchedNodeToAggregate(operation.partner, rhsInfo.node);
            auto* lhsBond = findAttachedUnboundBondNode(lhsComponent);
            auto* rhsBond = findAttachedUnboundBondNode(rhsComponent);
            if (lhsComponent == nullptr || rhsComponent == nullptr) {
                return false;
            }
            // Remove unbound marker bonds if present (for components gaining a new bond)
            if (lhsBond) safeDeleteNode(*graph, lhsBond);
            if (rhsBond && rhsBond != lhsBond) safeDeleteNode(*graph, rhsBond);
            auto* bondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            bondNode->set_state(BNGcore::BOUND_STATE);
            graph->add_node(bondNode);
            graph->add_edge(lhsComponent, bondNode);
            graph->add_edge(rhsComponent, bondNode);
            break;
        }
        case TransformOp::Type::DeleteBond: {
            const auto& lhsInfo = getComponentInfo(reactantInfo, operation.source);
            const auto& rhsInfo = getComponentInfo(reactantInfo, operation.partner);
            if (!lhsInfo.hasBond()) {
                break;
            }
            auto* lhsComponent = mapMatchedNodeToAggregate(operation.source, lhsInfo.node);
            auto* rhsComponent = mapMatchedNodeToAggregate(operation.partner, rhsInfo.node);
            auto* bondNode = findSharedBondNode(lhsComponent, rhsComponent);
            if (lhsComponent == nullptr || rhsComponent == nullptr || bondNode == nullptr) {
                return false;
            }
            safeDeleteNode(*graph, bondNode, true);
            break;
        }
        case TransformOp::Type::ChangeState: {
            const auto& componentInfo = getComponentInfo(reactantInfo, operation.source);
            auto* componentNode = mapMatchedNodeToAggregate(operation.source, componentInfo.node);
            if (componentNode == nullptr) {
                return false;
            }
            const auto& stateType = componentNode->get_type().get_state_type();
            const auto& labelType = static_cast<const BNGcore::LabelStateType&>(stateType);
            BNGcore::LabelState state(labelType, operation.newState);
            graph->set_node_state(componentNode, state);
            break;
        }
        case TransformOp::Type::AddMolecule: {
            auto addMolClones = cloneProductMolecule(productInfo[operation.patternIndex], operation.moleculeIndex, aggregateGraph);
            // Merge into a global product→aggregate map for cross-bond application later
            for (auto& [src, dst] : addMolClones) {
                productCloneMaps[src] = dst;
            }
            break;
        }
        case TransformOp::Type::DeleteMolecule:
            {
                ComponentRef moleculeRef {operation.patternIndex, operation.moleculeIndex, 0};
                auto* mappedMolecule = mapMatchedNodeToAggregate(
                    moleculeRef,
                    getMoleculeNode(reactantInfo, operation.patternIndex, operation.moleculeIndex));
                if (mappedMolecule == nullptr) {
                    return false;
                }
                deleteAggregateMolecule(mappedMolecule);
            }
            break;
        }
    }

    // BNG2 records a whole-pattern MolDel when every molecule in a reactant
    // pattern is removed.  The matched species' unmentioned context then dies
    // with that whole pattern, even when a replacement molecule is added.  A
    // partial-pattern deletion retains that context and must pass the orphan
    // check below.  DeleteMolecules is an execution hook in compiled rules, so
    // its effective value must suppress this whole-pattern cleanup.
    for (auto* contextMolecule : wholePatternContextMolecules) {
        if (std::find(aggregateGraph.begin(), aggregateGraph.end(), contextMolecule) !=
            aggregateGraph.end()) {
            deleteAggregateMolecule(contextMolecule);
        }
    }

    // Apply product-only state changes: when the product pattern specifies a
    // component with an explicit state (e.g. s~U) or no bond that was NOT
    // mentioned in the reactant pattern, we must find that component on the
    // matched species molecule and apply the state change / break its bond.
    // Example: BetaR(l,g,loc~cyt) -> BetaR(l,g,loc~mem,s~U) — the 's' component
    // is absent from the reactant pattern but the product requires s~U and no bond.
    if (!productOnlyStateChanges_.empty()) {
        for (const auto& posc : productOnlyStateChanges_) {
            // Find the molecule node in the aggregate graph
            auto* moleculePatternNode = getMoleculeNode(reactantInfo, posc.reactantPatternIndex, posc.reactantMoleculeIndex);
            ComponentRef molRef{posc.reactantPatternIndex, posc.reactantMoleculeIndex, 0};
            auto* moleculeAggNode = mapMatchedNodeToAggregate(molRef, moleculePatternNode);
            if (moleculeAggNode == nullptr) continue;

            // Walk the component children of this molecule to find the named component
            for (auto edge = moleculeAggNode->edges_out_begin(); edge != moleculeAggNode->edges_out_end(); ++edge) {
                if (!isComponentNode(**edge)) continue;
                if ((*edge)->get_type().get_type_name() != posc.componentName) continue;

                // Apply state change if requested
                if (!posc.newState.empty() && posc.newState != "?") {
                    const auto& stateType = (*edge)->get_type().get_state_type();
                    if (const auto* labelType = stateType.asLabelStateType()) {
                        BNGcore::LabelState state(*labelType, posc.newState);
                        graph->set_node_state(*edge, state);
                    }
                }

                // Break bond if requested (product has no bond on this component)
                if (posc.breakBond) {
                    std::vector<BNGcore::Node*> boundBondNodes;
                    for (auto be = (*edge)->edges_out_begin(); be != (*edge)->edges_out_end(); ++be) {
                        if (isBondNode(**be)) {
                            // Only break actual bound bonds, not unbound "!-" markers
                            if ((*be)->get_state().get_BNG2_string() != "!-") {
                                boundBondNodes.push_back(*be);
                            }
                        }
                    }
                    for (auto* bn : boundBondNodes) {
                        for (auto pe = bn->edges_in_begin(); pe != bn->edges_in_end(); ++pe) {
                            if (*pe != *edge) {
                                auto* unbondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
                                unbondNode->set_state(BNGcore::UNBOUND_STATE);
                                graph->add_node(unbondNode);
                                graph->add_edge(*pe, unbondNode);
                            }
                        }
                        safeDeleteNode(*graph, bn);
                    }
                }
                break; // Only apply to the first matching component
            }
        }
    }

    // Apply cross-boundary bonds: connect existing (reactant-matched) components
    // to newly-added product molecule components. This handles rules like
    // A(x) -> A(x!1).B(y!1) where B is new and the bond between A.x and B.y
    // must be established after AddMolecule clones B into the aggregate graph.
    if (!crossBonds_.empty() && !productCloneMaps.empty()) {
        for (const auto& crossBond : crossBonds_) {
            // Find the reactant-side component in the aggregate graph
            const auto& reactantCompInfo = getComponentInfo(reactantInfo, crossBond.reactantComponent);
            auto* existingComp = mapMatchedNodeToAggregate(crossBond.reactantComponent, reactantCompInfo.node);
            if (existingComp == nullptr) continue;

            // Find the product-side component in the aggregate graph (cloned by AddMolecule)
            const auto& productCompInfo = getComponentInfo(productInfo, crossBond.productComponent);
            auto productCloneIt = productCloneMaps.find(productCompInfo.node);
            if (productCloneIt == productCloneMaps.end()) continue;
            auto* newComp = productCloneIt->second;

            // Remove any dangling unbound bond nodes on the existing component
            auto* existingBond = findAttachedUnboundBondNode(existingComp);
            if (existingBond) safeDeleteNode(*graph, existingBond);

            // Remove any dangling bond nodes on the new component (cloned from product pattern)
            // These are bond nodes that were cloned but not connected to the other side.
            {
                std::vector<BNGcore::Node*> danglingBonds;
                for (auto edge = newComp->edges_out_begin(); edge != newComp->edges_out_end(); ++edge) {
                    if (isBondNode(**edge)) {
                        danglingBonds.push_back(*edge);
                    }
                }
                for (auto* bn : danglingBonds) {
                    safeDeleteNode(*graph, bn);
                }
            }

            // Create a new bond connecting the two components
            auto* bondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            bondNode->set_state(BNGcore::BOUND_STATE);
            graph->add_node(bondNode);
            graph->add_edge(existingComp, bondNode);
            graph->add_edge(newComp, bondNode);
        }
    }

    // Apply bonds between two newly-added product molecules.
    // Both sides were cloned by separate AddMolecule operations.
    if (debug) {
        std::cerr << "[BUILD_RXN] newMoleculeBonds=" << newMoleculeBonds_.size()
                  << " productCloneMaps=" << productCloneMaps.size() << "\n";
    }
    if (!newMoleculeBonds_.empty() && !productCloneMaps.empty()) {
        for (const auto& nmBond : newMoleculeBonds_) {
            if (debug) {
                const auto& comp1Info = getComponentInfo(productInfo, nmBond.productComponent1);
                const auto& comp2Info = getComponentInfo(productInfo, nmBond.productComponent2);
                auto it1 = productCloneMaps.find(comp1Info.node);
                auto it2 = productCloneMaps.find(comp2Info.node);
                std::cerr << "[BUILD_RXN] nmBond: comp1.found=" << (it1 != productCloneMaps.end())
                          << " comp2.found=" << (it2 != productCloneMaps.end())
                          << " p1=" << nmBond.productComponent1.patternIndex << "." << nmBond.productComponent1.moleculeIndex << "." << nmBond.productComponent1.componentIndex
                          << " p2=" << nmBond.productComponent2.patternIndex << "." << nmBond.productComponent2.moleculeIndex << "." << nmBond.productComponent2.componentIndex << "\n";
            }
            const auto& comp1Info = getComponentInfo(productInfo, nmBond.productComponent1);
            const auto& comp2Info = getComponentInfo(productInfo, nmBond.productComponent2);
            auto it1 = productCloneMaps.find(comp1Info.node);
            auto it2 = productCloneMaps.find(comp2Info.node);
            if (it1 == productCloneMaps.end() || it2 == productCloneMaps.end()) continue;
            auto* comp1 = it1->second;
            auto* comp2 = it2->second;

            // Remove dangling bond nodes on both sides
            {
                std::vector<BNGcore::Node*> dangling;
                for (auto edge = comp1->edges_out_begin(); edge != comp1->edges_out_end(); ++edge) {
                    if (isBondNode(**edge)) dangling.push_back(*edge);
                }
                for (auto* bn : dangling) safeDeleteNode(*graph, bn);
            }
            {
                std::vector<BNGcore::Node*> dangling;
                for (auto edge = comp2->edges_out_begin(); edge != comp2->edges_out_end(); ++edge) {
                    if (isBondNode(**edge)) dangling.push_back(*edge);
                }
                for (auto* bn : dangling) safeDeleteNode(*graph, bn);
            }

            auto* bondNode = new BNGcore::Node(BNGcore::BOND_NODE_TYPE);
            bondNode->set_state(BNGcore::BOUND_STATE);
            graph->add_node(bondNode);
            graph->add_edge(comp1, bondNode);
            graph->add_edge(comp2, bondNode);
        }
    }

    // Apply tag-based state propagation for newly added product molecules
    if (!tagComponentMap_.empty() && !capturedReactantStates.empty()) {
        for (const auto& [productRef, reactantRef] : tagComponentMap_) {
            auto stateIt = capturedReactantStates.find(reactantRef);
            if (stateIt == capturedReactantStates.end()) continue;
            const std::string& reactantState = stateIt->second;
            if (reactantState.empty() || reactantState == "?") continue;

            // Look up the exact cloned product component node via productCloneMaps
            // so sibling newly-synthesized molecules of the same type receive
            // their own tagged states rather than overwriting each other.
            const auto& productCompInfo = getComponentInfo(productInfo, productRef);
            auto cloneIt = productCloneMaps.find(productCompInfo.node);
            if (cloneIt == productCloneMaps.end()) continue;
            BNGcore::Node* targetComp = cloneIt->second;
            const auto& stateType = targetComp->get_type().get_state_type();
            if (const auto* labelType = stateType.asLabelStateType()) {
                std::string currentState = targetComp->get_state().get_BNG2_string();
                if (currentState == "~?" || currentState == "?") {
                    BNGcore::LabelState state(*labelType, reactantState);
                    graph->set_node_state(targetComp, state);
                }
            }
        }
    }

    std::vector<std::size_t> productIndices;
  std::string productLocalRateContext;

  if (debug) {
        std::cerr << "[BUILD_RXN] rule=" << ruleName_ << " operations=" << operations_.size() << "\n";
        for (std::size_t i = 0; i < operations_.size(); ++i) {
            const auto& op = operations_[i];
            std::string opType = "Unknown";
            if (op.type == TransformOp::Type::AddBond) opType = "AddBond";
            else if (op.type == TransformOp::Type::DeleteBond) opType = "DeleteBond";
            else if (op.type == TransformOp::Type::ChangeState) opType = "ChangeState";
            else if (op.type == TransformOp::Type::AddMolecule) opType = "AddMolecule";
            else if (op.type == TransformOp::Type::DeleteMolecule) opType = "DeleteMolecule";
            std::cerr << "[BUILD_RXN]   op[" << i << "]=" << opType << "\n";
        }
    }

    // Check if rule has AddMolecule operations (synthesis-like: Source() -> NewComplex())
    const bool hasAddMolecule = patternCache_->hasAddMoleculeOp;

    // --- Compartment transport: update per-molecule compartments ---
    // When reactant and product patterns have different species-level compartments
    // (e.g., @PM:R.R -> @EM:R.R), update per-molecule compartments in the aggregate
    // graph before splitting. Uses Perl's separated_by_volume logic for surface transport.
    // Also handles peer-level transport (e.g., @Cell1 <-> @Cell2 with no parent/child).
    if (!g_compartmentDimensions.empty()) {
        auto endIt = g_compartmentDimensions.end();
        std::string lastCompR;
        std::string lastCompP;
        std::unordered_map<std::string, int>::const_iterator lastDimRIt = endIt;
        std::unordered_map<std::string, int>::const_iterator lastDimPIt = endIt;

        for (std::size_t rpi = 0; rpi < reactantPatterns_.size(); ++rpi) {
            if (rpi >= patternCache_->speciesTransportTarget.size() ||
                !patternCache_->speciesTransportTarget[rpi].has_value()) {
                continue;
            }
            const std::size_t ppi = *patternCache_->speciesTransportTarget[rpi];
            const auto& compR = reactantPatterns_[rpi].getCompartment();
            const auto& compP = productPatterns_[ppi].getCompartment();
            if (compR.empty() || compP.empty() || compR == compP) continue;

            auto dimRIt = lastDimRIt;
            if (lastCompR != compR) {
                dimRIt = g_compartmentDimensions.find(compR);
                lastCompR = compR;
                lastDimRIt = dimRIt;
            }

            auto dimPIt = lastDimPIt;
            if (lastCompP != compP) {
                dimPIt = g_compartmentDimensions.find(compP);
                lastCompP = compP;
                lastDimPIt = dimPIt;
            }

            if (dimRIt == endIt || dimPIt == endIt) continue;
            if (dimRIt->second != dimPIt->second) continue; // must be same dimension

            // Build compartment mapping based on transport type
            std::unordered_map<std::string, std::string> compMap;
            compMap[compR] = compP;

            if (dimRIt->second == 2) {
                // Surface-to-surface: determine endocytosis vs exocytosis
                int cytosis = separatedByVolume(compR, compP);
                if (cytosis == 0) {
                    throw std::runtime_error(
                        "Reaction Rule '" + ruleName_ +
                        "' attempts to transport a membrane species from '" + compR +
                        "' to '" + compP +
                        "', which is not connected to the source compartment by a volume");
                }
                std::string outsideR = getOutside(compR);
                std::string insideR = getInside(compR);
                std::string outsideP = getOutside(compP);
                std::string insideP = getInside(compP);
                if (cytosis == 1) {
                    // Endocytosis: flip outside/inside
                    std::swap(insideP, outsideP);
                }
                if (!outsideR.empty() && !outsideP.empty()) compMap[outsideR] = outsideP;
                if (!insideR.empty() && !insideP.empty()) compMap[insideR] = insideP;
            } else {
                // Volume-to-volume: simple mapping (all molecules → new compartment)
                // Already handled by compMap[compR] = compP above
            }

            // Apply compartment mapping to all molecule nodes in the aggregate graph
            // that came from reactant pattern rpi
            if (rpi < cloneMaps.size()) {
                const auto& speciesGraph = speciesList.get(matchSet[rpi].speciesIndex).getSpeciesGraph().getGraph();
                for (auto nodeIter = speciesGraph.begin(); nodeIter != speciesGraph.end(); ++nodeIter) {
                    if (!isMoleculeNode(**nodeIter)) continue;
                    auto* clonedMol = cloneMaps[rpi].findNode(*nodeIter);
                    if (clonedMol == nullptr) continue;
                    // A replacement rule may delete the matched reactant
                    // molecule before this transport pass (for example,
                    // `@outer:A() -> @inner:B()`).  cloneMaps intentionally
                    // retains the original correspondence, so its value can
                    // be a dangling pointer after DeleteMolecule.  Check
                    // ownership by address before dereferencing it; the
                    // replacement product already carries its own explicit
                    // compartment and needs no remapping here.
                    if (std::find(aggregateGraph.begin(), aggregateGraph.end(), clonedMol) ==
                        aggregateGraph.end()) {
                        continue;
                    }
                    const auto& molComp = clonedMol->get_compartment();
                    auto mapIt = compMap.find(molComp);
                    if (mapIt != compMap.end()) {
                        clonedMol->set_compartment(mapIt->second);
                    }
                }
            }
        }

        // --- Per-molecule compartment transport ---
        // Apply compartment changes from the pre-computed moleculeCompartmentTransports_
        // table.  This handles both same-pattern and cross-pattern molecule mappings
        // (e.g., R(l)@PM + L(r)@EC <-> R(l!1)@PM.L(r!1)@PM where L moves EC→PM).
        struct TransportedMolecule {
            std::string originalCompartment;
            std::string targetCompartment;
        };
        std::unordered_map<BNGcore::Node*, TransportedMolecule> moleculeTransported;
        auto effectiveAggComp = [&](const BNGcore::Node* node) -> std::string {
            if (node == nullptr) return {};
            const auto& molComp = node->get_compartment();
            if (!molComp.empty()) return molComp;
            const auto it = aggMolSpeciesComp.find(node);
            return it != aggMolSpeciesComp.end() ? it->second : std::string();
        };
        for (const auto& mct : moleculeCompartmentTransports_) {
            const std::size_t rpi = mct.reactantPatternIndex;
            const std::size_t rmi = mct.reactantMoleculeIndex;
            if (rpi >= cloneMaps.size() || rpi >= reactantInfo.size()) continue;
            if (rmi >= reactantInfo[rpi].molecules.size()) continue;
            auto* patternMolNode = reactantInfo[rpi].molecules[rmi].node;
            auto* targetMolNode = matchSet[rpi].map.mapf(patternMolNode);
            if (!targetMolNode) continue;
            auto* clonedMolNode = cloneMaps[rpi].findNode(targetMolNode);
            if (clonedMolNode == nullptr) continue;
            const std::string originalComp = effectiveAggComp(clonedMolNode);
            if (mct.fromSpeciesPrefix && !originalComp.empty()) {
                const auto origDimIt = g_compartmentDimensions.find(originalComp);
                const auto prodDimIt = g_compartmentDimensions.find(mct.productCompartment);
                if (origDimIt != g_compartmentDimensions.end() &&
                    prodDimIt != g_compartmentDimensions.end() &&
                    origDimIt->second != prodDimIt->second) {
                    continue;
                }
            }
            clonedMolNode->set_compartment(mct.productCompartment);
            moleculeTransported[clonedMolNode] =
                TransportedMolecule{originalComp, mct.productCompartment};
        }

        // --- MoveConnected: transport connected cargo molecules ---
        // Perl's MoveConnected: when a molecule changes compartment, all molecules
        // connected to it through bonds in the SAME original compartment also move,
        // UNLESS they are explicitly named in the reactant pattern.
        if (patternCache_->hasMoveConnectedModifier) {
            // Build set of PATTERN molecule clones (to exclude from BFS).
            // Only include molecules explicitly in the reactant PATTERN, not all
            // molecules in the matched species.
            std::unordered_set<BNGcore::Node*> patternMols;
            for (std::size_t pi = 0; pi < reactantInfo.size() && pi < cloneMaps.size(); ++pi) {
                for (const auto& molInfo : reactantInfo[pi].molecules) {
                    // Map pattern molecule → target molecule → aggregate clone
                    auto* targetMol = matchSet[pi].map.mapf(molInfo.node);
                    if (targetMol) {
                        if (auto* clonedMol = cloneMaps[pi].findNode(targetMol)) {
                            patternMols.insert(clonedMol);
                        }
                    }
                }
            }

            // For each molecule that was ACTUALLY transported, BFS to connected cargo
            // residing in the transported molecule's original compartment.
            for (auto& [seed, transport] : moleculeTransported) {
                const auto& originalComp = transport.originalCompartment;
                const auto& targetComp = transport.targetCompartment;
                // BFS through bonds in the aggregate graph
                std::queue<BNGcore::Node*> q;
                std::unordered_set<BNGcore::Node*> visited;
                q.push(seed);
                visited.insert(seed);

                while (!q.empty()) {
                    auto* mol = q.front();
                    q.pop();
                    // mol → out_edges → components → out_edges → bonds → in_edges → partner components → in_edges → partner molecules
                    for (auto ce = mol->edges_out_begin(); ce != mol->edges_out_end(); ++ce) {
                        if (!isComponentNode(**ce)) continue;
                        for (auto be = (*ce)->edges_out_begin(); be != (*ce)->edges_out_end(); ++be) {
                            if (!isBondNode(**be)) continue;
                            // Only follow real bonds (bound state "+"), not unbound markers
                            const auto& bs = (*be)->get_state().get_BNG2_string();
                            if (bs != "!+" && bs != "+") continue;
                            for (auto pce = (*be)->edges_in_begin(); pce != (*be)->edges_in_end(); ++pce) {
                                if (*pce == *ce) continue;
                                for (auto pme = (*pce)->edges_in_begin(); pme != (*pce)->edges_in_end(); ++pme) {
                                    if (!isMoleculeNode(**pme)) continue;
                                    if (visited.count(*pme)) continue;
                                    visited.insert(*pme);
                                    // Skip pattern molecules (they have their own compartment handling)
                                    if (patternMols.count(*pme)) continue;
                                    // Only move connected cargo in the same original compartment.
                                    const std::string cargoComp = effectiveAggComp(*pme);
                                    if (!originalComp.empty() && cargoComp != originalComp) {
                                        continue;
                                    }
                                    // Transport this cargo molecule
                                    (*pme)->set_compartment(targetComp);
                                    q.push(*pme);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (productPatterns_.empty() && !reactantPatterns_.empty()) {
        if (deleteMoleculesModifier) {
            // DeleteMolecules rule applied to a complex: delete the matched
            // molecules from the aggregate graph, then any remaining connected
            // components become product species.
            // E.g., VEGF(r!1).VEGFR2(l!1) -> 0 DeleteMolecules applied to a dimer
            // should leave the other half of the complex as a product.

            // Delete matched molecules from aggregate graph
            const auto& reactantInfoLocal = patternCache_->reactantInfo;
            for (std::size_t pi = 0; pi < reactantPatterns_.size(); ++pi) {
                for (const auto& molInfo : reactantInfoLocal[pi].molecules) {
                    auto* targetMol = matchSet[pi].map.mapf(molInfo.node);
                    if (!targetMol) continue;
                    // Find cloned node in aggregate graph
                    auto* clonedMol = cloneMaps[pi].findNode(targetMol);
                    if (clonedMol == nullptr) continue;
                    // Delete molecule and all its components/bonds
                    std::vector<BNGcore::Node*> components;
                    for (auto edge = clonedMol->edges_out_begin(); edge != clonedMol->edges_out_end(); ++edge) {
                        components.push_back(*edge);
                    }
                    for (auto* component : components) {
                        std::vector<BNGcore::Node*> bondNodes;
                        for (auto edge = component->edges_out_begin(); edge != component->edges_out_end(); ++edge) {
                            bondNodes.push_back(*edge);
                        }
                        for (auto* bondNode : bondNodes) {
                            safeDeleteNode(aggregateGraph, bondNode, true, clonedMol);
                        }
                        safeDeleteNode(aggregateGraph, component);
                    }
                    safeDeleteNode(aggregateGraph, clonedMol);
                }
            }

            auto remainingGraphs = splitIntoSpeciesGraphsByMove(std::move(aggregateGraph), nullptr);
            for (auto& productGraph : remainingGraphs) {
                if (productFilter && !productFilter(productGraph)) {
                    return false;
                }
                std::string compartmentToUse;
                if (!g_compartmentDimensions.empty()) {
                    std::set<std::string> surfaces, volumes;
                    for (auto nodeIter = productGraph.getGraph().begin(); nodeIter != productGraph.getGraph().end(); ++nodeIter) {
                        if (!isMoleculeNode(**nodeIter)) continue;
                        auto mc = (*nodeIter)->get_compartment();
                        if (mc.empty()) continue;
                        auto dimIt = g_compartmentDimensions.find(mc);
                        if (dimIt != g_compartmentDimensions.end()) {
                            if (dimIt->second == 2) surfaces.insert(mc);
                            else if (dimIt->second == 3) volumes.insert(mc);
                        }
                    }
                    if (surfaces.empty() && volumes.size() == 1) {
                        compartmentToUse = *volumes.begin();
                    } else if (surfaces.size() == 1) {
                        compartmentToUse = *surfaces.begin();
                    }
                }
                if (compartmentToUse.empty()) {
                    compartmentToUse = sameCompartment
                        ? inferredCompartment
                        : surfaceOfInteractingSet(allReactantCompartments);
                }
                if (!compartmentToUse.empty()) {
                    for (auto nodeIter = productGraph.getGraph().begin();
                         nodeIter != productGraph.getGraph().end(); ++nodeIter) {
                        if (isMoleculeNode(**nodeIter) && (*nodeIter)->get_compartment().empty()) {
                            (*nodeIter)->set_compartment(compartmentToUse);
                        }
                    }
                }
                clearComponentLabels(productGraph.getGraph());
                auto prodSp = Species(std::move(productGraph), 0.0, false, compartmentToUse);
                std::string exact;
                const auto exactIndex = speciesList.findExact(prodSp, exact);
                std::size_t index;
                if (exactIndex) {
                    index = *exactIndex;
                } else {
                    if (!speciesList.getCheckIso()) {
                        prodSp.getSpeciesGraph().canonicalLabelRef();
                    }
                    index = speciesList.addAfterExactMiss(std::move(prodSp), std::move(exact)).first;
                }
                productIndices.push_back(index);
            }
        }
        // else: Pure degradation rule (e.g., A() -> 0): no products
        // productIndices remain empty
    } else {
        FlatNodeIndexMap aggNodeToComp;
        auto productGraphs = splitIntoSpeciesGraphsByMove(std::move(aggregateGraph), &aggNodeToComp);
        bool rebuiltFromPatterns = false;

        // If the operation-based product construction produced the wrong number of
        // graphs AND the rule has AddMolecule operations, try building the "new" product
        // patterns directly (like synthesis). This handles rules like
        // Source() -> B(t!1).Receptor(Y!1) where bonds between new molecules are lost.
        // Only do this when the product graphs can't be matched to patterns via the
        // normal orphan handling (which handles DeleteMolecule cases correctly).
        if (hasAddMolecule && productGraphs.size() != productPatterns_.size()) {
            // First, try normal orphan handling (match patterns to graphs)
            bool orphanHandlingWorked = true;
            for (std::size_t pi = 0; pi < productPatterns_.size(); ++pi) {
                const auto& prodPat = productPatterns_[pi];
                bool found = false;
                for (std::size_t gi = 0; gi < productGraphs.size(); ++gi) {
                    BNGcore::UllmannSGIso matcher(prodPat.getGraph(), productGraphs[gi].getGraph());
                    BNGcore::List<BNGcore::Map> maps;
                    matcher.find_maps(maps);
                    if (maps.begin() != maps.end()) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    orphanHandlingWorked = false;
                    break;
                }
            }
            if (!orphanHandlingWorked) {
                // Orphan handling can't match all product patterns to graphs.
                // This means bonds between newly-added molecules were lost.
                // Rebuild products directly from product patterns.
                productGraphs.clear();
                for (const auto& productPattern : productPatterns_) {
                    BNGcore::PatternGraph productGraph;
                    cloneGraphIntoTarget(productPattern.getGraph(), productGraph);
                    productGraphs.emplace_back(productGraph);
                }
                rebuiltFromPatterns = true;
            }
        }

        if (debug) {
            std::cerr << "[BUILD_RXN] after splitIntoSpeciesGraphs: " << productGraphs.size() << " graphs\n";
        }

        // Track which product pattern each product graph corresponds to
        std::vector<std::size_t> productPatternIndices;

        // Check if the rule only has bond-related operations (DeleteBond, no DeleteMolecule/AddMolecule).
        // For pure bond-breaking rules (e.g., reverse of intramolecular rules), if breaking
        // the bond disconnects the complex into more fragments than product patterns, the
        // reaction is invalid (bridge bond in non-cyclic complex — not a ring opening).
        // Rules with DeleteMolecule operations (degradation) may legitimately produce orphan
        // fragments that should be discarded.
        const bool isPureBondRule = patternCache_->isPureBondRule;

        if (rebuiltFromPatterns) {
            productPatternIndices.reserve(productGraphs.size());
            for (std::size_t i = 0; i < productGraphs.size(); ++i) {
                productPatternIndices.push_back(i);
            }
        } else {
            // Product molecularity (`+`): every product pattern must land in its own
            // distinct connected component, even when DeleteMolecules is enabled.
            if (productGraphs.size() < productPatterns_.size()) {
                if (debug) {
                    std::cerr << "[BUILD_RXN] FAIL: rule=" << ruleName_
                              << " productGraphs.size()=" << productGraphs.size()
                              << " < productPatterns_.size()=" << productPatterns_.size()
                              << " hasMoleculeTypeMismatch=" << hasMoleculeTypeMismatch_ << "\n";
                }
                return false;
            }

            if (productGraphs.size() > productPatterns_.size()) {
                // BNG2 rejects a bond-only transformation when applying the
                // deletion splits one matched species into more connected
                // products than the rule declares (RxnRule.pm:3112-3129).
                if (isPureBondRule) {
                    return false;
                }
                const bool hasDeleteMoleculeOps = patternCache_->hasDeleteMoleculeOp;
                if (patternCache_->hasMoveConnectedModifier && !deleteMoleculesModifier) {
                    return false;
                }
                if ((hasDeleteMoleculeOps || hasMoleculeTypeMismatch_) &&
                    !deleteMoleculesModifier) {
                    return false;
                }
            }

            // Map each product pattern directly to the connected component containing
            // its molecules using exact rule provenance (precomputed prodMolToReactRef
            // + productCloneMaps). This enforces product molecularity (`+`) strictly
            // (even when DeleteMolecules releases an orphan) and eliminates greedy
            // pattern-ordering mismatches for include_products/exclude_products.
            const auto& prodMolToReactRef = patternCache_->prodMolToReactRef;

            std::vector<std::size_t> matchedGraphIndices(productPatterns_.size(), productGraphs.size());
            bool provenanceComplete = true;
            std::vector<unsigned char> usedProvenanceComps(productGraphs.size(), 0);

            for (std::size_t pi = 0; pi < productPatterns_.size(); ++pi) {
                std::optional<std::size_t> compForPattern;
                if (productInfo[pi].molecules.empty()) {
                    provenanceComplete = false;
                    break;
                }
                for (std::size_t mi = 0; mi < productInfo[pi].molecules.size(); ++mi) {
                    BNGcore::Node* aggMolNode = nullptr;
                    if (pi < prodMolToReactRef.size() && mi < prodMolToReactRef[pi].size() &&
                        prodMolToReactRef[pi][mi].has_value()) {
                        const auto& rRef = *prodMolToReactRef[pi][mi];
                        aggMolNode = mapMatchedNodeToAggregate(
                            rRef, getMoleculeNode(reactantInfo, rRef.patternIndex, rRef.moleculeIndex));
                    } else {
                        const auto cloneIt = productCloneMaps.find(productInfo[pi].molecules[mi].node);
                        if (cloneIt != productCloneMaps.end()) {
                            aggMolNode = cloneIt->second;
                        }
                    }
                    if (aggMolNode == nullptr) {
                        provenanceComplete = false;
                        break;
                    }
                    const auto compIdx = aggNodeToComp.findIndex(aggMolNode);
                    if (!compIdx.has_value()) {
                        provenanceComplete = false;
                        break;
                    }
                    if (!compForPattern.has_value()) {
                        compForPattern = *compIdx;
                    } else if (*compForPattern != *compIdx) {
                        // Molecules belonging to the same connected product pattern
                        // ended up in different connected components.
                        return false;
                    }
                }
                if (!provenanceComplete) break;
                if (!compForPattern.has_value() ||
                    *compForPattern >= usedProvenanceComps.size() ||
                    usedProvenanceComps[*compForPattern]) {
                    // Distinct product patterns (`+`) landed in the same connected
                    // component (e.g., ring-keeping bond break masked by a
                    // DeleteMolecules orphan) — violates product molecularity.
                    return false;
                }
                usedProvenanceComps[*compForPattern] = 1;
                matchedGraphIndices[pi] = *compForPattern;
            }

            if (!provenanceComplete) {
                // Defensive exact bipartite backtracking fallback (respecting
                // BioNetGen node states/bonds/compartments).
                const std::size_t nP = productPatterns_.size();
                const std::size_t nG = productGraphs.size();
                std::vector<std::vector<std::size_t>> candidates(nP);
                for (std::size_t pi = 0; pi < nP; ++pi) {
                    const auto& prodPat = productPatterns_[pi];
                    for (std::size_t gi = 0; gi < nG; ++gi) {
                        BNGcore::UllmannSGIso matcher(prodPat.getGraph(), productGraphs[gi].getGraph());
                        BNGcore::List<BNGcore::Map> maps;
                        matcher.find_maps(maps);
                        for (auto mIt = maps.begin(); mIt != maps.end(); ++mIt) {
                            if (embeddingRespectsNodeStates(prodPat.getGraph(), *mIt)) {
                                candidates[pi].push_back(gi);
                                break;
                            }
                        }
                    }
                }
                std::vector<bool> usedGraph(nG, false);
                matchedGraphIndices.assign(nP, nG);
                std::function<bool(std::size_t)> backtrack = [&](std::size_t pi) -> bool {
                    if (pi == nP) return true;
                    for (const std::size_t gi : candidates[pi]) {
                        if (usedGraph[gi]) continue;
                        usedGraph[gi] = true;
                        matchedGraphIndices[pi] = gi;
                        if (backtrack(pi + 1)) return true;
                        usedGraph[gi] = false;
                    }
                    return false;
                };
                if (!backtrack(0)) {
                    return false;
                }
            }

            std::vector<SpeciesGraph> orderedProducts;
            orderedProducts.reserve(productGraphs.size());
            std::vector<bool> used(productGraphs.size(), false);
            for (std::size_t pi = 0; pi < productPatterns_.size(); ++pi) {
                const std::size_t gi = matchedGraphIndices[pi];
                orderedProducts.push_back(std::move(productGraphs[gi]));
                productPatternIndices.push_back(pi);
                used[gi] = true;
            }
            // Append allowed orphan fragments after the matched products.
            for (std::size_t gi = 0; gi < productGraphs.size(); ++gi) {
                if (!used[gi]) {
                    orderedProducts.push_back(std::move(productGraphs[gi]));
                    productPatternIndices.push_back(productPatterns_.size());
                }
            }
            productGraphs = std::move(orderedProducts);
        }

        // Infer and validate product species compartments BEFORE product filters
        // so include_products/exclude_products with @COMP: prefixes see the
        // resolved species-level compartments and invalid products are rejected
        // atomically before mutating speciesList.
        std::vector<std::string> productCompartments(productGraphs.size());
        for (std::size_t i = 0; i < productGraphs.size(); ++i) {
            auto& productGraph = productGraphs[i];
            if (productFilter && !productFilter(productGraph)) {
                return false;
            }
            // Perl-faithful inferSpeciesCompartment (SpeciesGraph.pm:795-893):
            // Collect unique 2D surfaces and 3D volumes from molecule compartments.
            std::string compartmentToUse;
            const auto& patternCompartment = productPatternIndices[i] < productPatterns_.size()
                ? productPatterns_[productPatternIndices[i]].getCompartment()
                : std::string();
            if (!g_compartmentDimensions.empty()) {
                std::set<std::string> surfaces, volumes;
                for (auto nodeIter = productGraph.getGraph().begin(); nodeIter != productGraph.getGraph().end(); ++nodeIter) {
                    if (!isMoleculeNode(**nodeIter)) continue;
                    auto mc = (*nodeIter)->get_compartment();
                    if (mc.empty() && !patternCompartment.empty()) {
                        mc = patternCompartment;
                    }
                    if (mc.empty()) continue;
                    auto dimIt = g_compartmentDimensions.find(mc);
                    if (dimIt != g_compartmentDimensions.end()) {
                        if (dimIt->second == 2) surfaces.insert(mc);
                        else if (dimIt->second == 3) volumes.insert(mc);
                    }
                }
                if (surfaces.empty()) {
                    if (volumes.size() == 1) {
                        compartmentToUse = *volumes.begin();
                    } else if (volumes.size() > 1) {
                        return false;
                    }
                } else if (surfaces.size() == 1) {
                    const auto& surface = *surfaces.begin();
                    bool valid = true;
                    for (const auto& vol : volumes) {
                        if (!isAdjacentToSurface(vol, surface)) {
                            valid = false;
                            break;
                        }
                    }
                    if (!valid) {
                        return false; // Invalid species — reject like Perl
                    }
                    compartmentToUse = surface;
                } else {
                    return false;
                }
            }
            // Fallback: use product pattern compartment, shared reactant compartment,
            // or the surface compartment of the interacting reactant set (cBNGL).
            if (compartmentToUse.empty()) {
                if (!patternCompartment.empty()) {
                    compartmentToUse = patternCompartment;
                } else if (sameCompartment) {
                    compartmentToUse = inferredCompartment;
                } else {
                    compartmentToUse = surfaceOfInteractingSet(allReactantCompartments);
                }
            }
            // Assign inferred compartment to the SpeciesGraph and molecules with
            // empty compartments (mirrors Perl's assignCompartment).
            if (!compartmentToUse.empty()) {
                productGraph.setCompartment(compartmentToUse);
                for (auto nodeIter = productGraph.getGraph().begin();
                     nodeIter != productGraph.getGraph().end(); ++nodeIter) {
                    if (isMoleculeNode(**nodeIter) && (*nodeIter)->get_compartment().empty()) {
                        (*nodeIter)->set_compartment(compartmentToUse);
                    }
                }
            }
            // Perl's verifyTopology: reject products with cross-compartment bonds
            if (!verifyBondTopology(productGraph.getGraph())) {
                return false;
            }
            productCompartments[i] = std::move(compartmentToUse);
        }

        // Apply product-side filters (from reverse rule modifier transformation)
        const bool passesCompiledProductFilters = hooks != nullptr && hooks->productFilter
            ? hooks->productFilter(productGraphs)
            : passesProductFilters(productGraphs);
        if (!passesCompiledProductFilters) {
            return false;
        }

        if (hooks != nullptr && hooks->rejectZeroRate) {
            candidate.productSpeciesGraphs.reserve(productGraphs.size());
            for (const auto& productGraph : productGraphs) {
                candidate.productSpeciesGraphs.push_back(&productGraph);
            }
            candidate.productPatternIndices = productPatternIndices;
            if (hooks->rejectZeroRate(candidate)) return false;
        }

        if (hooks != nullptr && hooks->productLocalRateFingerprint) {
            productLocalRateContext = hooks->productLocalRateFingerprint(
                productGraphs, productPatternIndices);
        }

        for (std::size_t i = 0; i < productGraphs.size(); ++i) {
            auto& productGraph = productGraphs[i];
            clearComponentLabels(productGraph.getGraph());
            auto prodSp = Species(std::move(productGraph), 0.0, false, productCompartments[i]);
            std::string exact;
            const auto exactIndex = speciesList.findExact(prodSp, exact);
            std::size_t index;
            if (exactIndex) {
                index = *exactIndex;
            } else {
                prodSp.getSpeciesGraph().canonicalLabel();
                index = speciesList.addAfterExactMiss(std::move(prodSp), std::move(exact)).first;
            }
            productIndices.push_back(index);
        }
    }

    // Do NOT sort reactantIndices or productIndices — preserve BNGL pattern order (Perl compatibility)

    // Statistical symmetry factor (Perl BNG2 MultScale = 1 / ((|RuleGroup|/|StabRxnCntr|) * crg_permutations)):
    // Accounts for exact rule automorphisms preserving compartments, molecule/component
    // types, states, bonds, and product transformations rather than blindly dividing by
    // n! for identical compartment-blind reactant labels.
    // An absolute-flux (SBML) rule states the complete extent rate in its rate expression.
    double factor = absoluteFlux_
                        ? 1.0
                        : patternCache_->ruleSymmetryFactor;
    if (!absoluteFlux_) {
        for (const auto& match : matchSet) {
            factor *= match.matchOnceWeight;
        }
    }
    // NOTE: For -> 0 DeleteMolecules rules (operations_ empty, productPatterns_
    // empty), we intentionally do NOT apply the embedding multiplicity as a stat
    // factor.  The multiplicity counts automorphic embeddings that map the pattern
    // to the same set of species molecules in different orientations.  When
    // embeddings map to DIFFERENT molecules (e.g., A() on a symmetric dimer picks
    // one A or the other), they produce separate EmbeddingResults (distinct
    // signatures), each calling buildReaction independently; the reactions get
    // merged by RxnList dedup with additive factors.  When embeddings map to the
    // SAME set of molecules (e.g., EGFR symmetric dimer pattern on a non-symmetric
    // complex), they collapse into one EmbeddingResult with multiplicity>1.  These
    // represent the same physical reaction and should have factor 1, not
    // multiplicity.  In Perl each automorphic embedding carries a 1/auto_pattern
    // correction that exactly cancels the multiplicity, yielding factor 1.
    // For scope-prefix rules, compute observable-count fingerprint for the scoped molecule
    // and include it in the rate law string. This prevents RxnList from merging
    // reactions with different local function contexts.
    std::string rateLawStr = patternCache_->baseRateLawStr;
    const bool hasCompiledFingerprint = hooks != nullptr &&
        static_cast<bool>(hooks->localRateFingerprint);
    if (hasCompiledFingerprint && !matchSet.empty()) {
        for (std::size_t patternIndex = 0;
             patternIndex < reactantPatterns_.size() && patternIndex < matchSet.size();
             ++patternIndex) {
            const auto& speciesGraph =
                speciesList.get(matchSet[patternIndex].speciesIndex).getSpeciesGraph();
            std::size_t moleculeIndex = 0;
            for (auto pn = reactantPatterns_[patternIndex].getGraph().begin();
                 pn != reactantPatterns_[patternIndex].getGraph().end(); ++pn) {
                if (!isMoleculeNode(**pn)) continue;
                auto* target = matchSet[patternIndex].map.mapf(*pn);
                if (target) {
                    const std::string fp = hooks->localRateFingerprint(
                        patternIndex, moleculeIndex, target, speciesGraph);
                    if (!fp.empty()) rateLawStr += "|local:" + fp;
                }
                ++moleculeIndex;
            }
        }
    }
  if (!productLocalRateContext.empty()) {
    rateLawStr += "|local:" + productLocalRateContext;
  }

  const bool hasTotalRate = patternCache_->hasTotalRateModifier;
  const std::string label = reactionLabel(*this, reactantIndices, productIndices, speciesList);
    const bool added = rxnList.add(Rxn(
        label,
        reactantIndices,
        productIndices,
        rateLawStr,
        factor,
        ruleName_,
        rates_.empty() ? std::nullopt : std::optional<Expression>(rates_.front()),
        delayExpression_, nonConsuming_, absoluteFlux_, hasTotalRate));
    return added;
}

void ReactionRule::parseReactantFilters() {
    reactantFilters_.clear();
    productFilters_.clear();
    for (const auto& mod : modifiers_) {
        ReactantFilter::Type type;
        ReactantFilter::Side side;
        if (mod.find("include_reactants(") == 0 || mod.find("include_reactants (") == 0) {
            type = ReactantFilter::Type::Include;
            side = ReactantFilter::Side::Reactant;
        } else if (mod.find("exclude_reactants(") == 0 || mod.find("exclude_reactants (") == 0) {
            type = ReactantFilter::Type::Exclude;
            side = ReactantFilter::Side::Reactant;
        } else if (mod.find("include_products(") == 0 || mod.find("include_products (") == 0) {
            type = ReactantFilter::Type::Include;
            side = ReactantFilter::Side::Product;
        } else if (mod.find("exclude_products(") == 0 || mod.find("exclude_products (") == 0) {
            type = ReactantFilter::Type::Exclude;
            side = ReactantFilter::Side::Product;
        } else {
            continue;
        }
        // Parse: prefix(INT,PATTERN)
        const auto lparen = mod.find('(');
        const auto rparen = mod.rfind(')');
        if (lparen == std::string::npos || rparen == std::string::npos || rparen <= lparen) continue;
        const auto inner = mod.substr(lparen + 1, rparen - lparen - 1);
        const auto comma = inner.find(',');
        if (comma == std::string::npos) continue;
        const auto indexStr = inner.substr(0, comma);
        const auto patternsStr = inner.substr(comma + 1);
        std::vector<std::string> patternParts;
        {
            int depth = 0;
            std::size_t partStart = 0;
            for (std::size_t i = 0; i <= patternsStr.size(); ++i) {
                if (i == patternsStr.size()) {
                    patternParts.push_back(patternsStr.substr(partStart));
                } else if (patternsStr[i] == '(') {
                    ++depth;
                } else if (patternsStr[i] == ')' && depth > 0) {
                    --depth;
                } else if (patternsStr[i] == ',' && depth == 0) {
                    patternParts.push_back(patternsStr.substr(partStart, i - partStart));
                    partStart = i + 1;
                }
            }
        }
        try {
            std::string trimmedIndex = indexStr;
            const auto idxFirst = trimmedIndex.find_first_not_of(" \t\r\n");
            if (idxFirst == std::string::npos) continue;
            trimmedIndex.erase(0, idxFirst);
            trimmedIndex.erase(trimmedIndex.find_last_not_of(" \t\r\n") + 1);
            if (trimmedIndex.empty() ||
                !std::all_of(trimmedIndex.begin(), trimmedIndex.end(), [](unsigned char c) {
                    return std::isdigit(c) != 0;
                })) {
                continue;
            }
            std::size_t consumed = 0;
            const unsigned long long rawIdx = std::stoull(trimmedIndex, &consumed);
            if (consumed != trimmedIndex.size() || rawIdx == 0 ||
                rawIdx > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
                continue;
            }
            const std::size_t idx = static_cast<std::size_t>(rawIdx - 1); // Convert 1-based to 0-based
            for (auto molName : patternParts) {
                const auto first = molName.find_first_not_of(" \t");
                if (first == std::string::npos) continue;
                molName.erase(0, first);
                molName.erase(molName.find_last_not_of(" \t") + 1);
                // Remove any trailing component list like "()" for simple molecule name matching
                const auto parenPos = molName.find('(');
                if (parenPos != std::string::npos) {
                    molName = molName.substr(0, parenPos);
                }
                if (molName.empty()) continue;
                ReactantFilter filter{type, side, idx, std::move(molName)};
                if (side == ReactantFilter::Side::Reactant) {
                    reactantFilters_.push_back(std::move(filter));
                } else {
                    productFilters_.push_back(std::move(filter));
                }
            }
        } catch (...) {}
    }
}

bool ReactionRule::passesReactantFilters(std::size_t patternIndex, const SpeciesGraph& species) const {
    bool hasInclude = false;
    bool includeMatched = false;
    const auto& graph = species.getGraph();
    for (const auto& filter : reactantFilters_) {
        if (filter.patternIndex != patternIndex) continue;

        bool containsMolecule = false;
        for (auto nodeIter = graph.begin(); nodeIter != graph.end(); ++nodeIter) {
            if (isMoleculeNode(**nodeIter) &&
                (*nodeIter)->get_type().get_type_name() == filter.moleculeName) {
                containsMolecule = true;
                break;
            }
        }

        if (filter.type == ReactantFilter::Type::Include) {
            hasInclude = true;
            if (containsMolecule) includeMatched = true;
        } else if (filter.type == ReactantFilter::Type::Exclude && containsMolecule) {
            return false; // Must not contain molecule but does
        }
    }
    return !hasInclude || includeMatched;
}

bool ReactionRule::passesProductFilters(const std::vector<SpeciesGraph>& products) const {
    std::unordered_map<std::size_t, bool> includeMatchedByPattern;
    for (const auto& filter : productFilters_) {
        if (filter.patternIndex >= products.size()) continue;
        const auto& product = products[filter.patternIndex];

        bool containsMolecule = false;
        const auto& graph = product.getGraph();
        for (auto nodeIter = graph.begin(); nodeIter != graph.end(); ++nodeIter) {
            if (isMoleculeNode(**nodeIter) &&
                (*nodeIter)->get_type().get_type_name() == filter.moleculeName) {
                containsMolecule = true;
                break;
            }
        }

        if (filter.type == ReactantFilter::Type::Include) {
            auto& matched = includeMatchedByPattern[filter.patternIndex];
            if (containsMolecule) matched = true;
        } else if (filter.type == ReactantFilter::Type::Exclude && containsMolecule) {
            return false; // Product must not contain molecule but does
        }
    }
    for (const auto& [patternIdx, matched] : includeMatchedByPattern) {
        (void)patternIdx;
        if (!matched) return false;
    }
    return true;
}

double ruleSymmetryFactorForRefinement(const ReactionRule& rule) {
    const auto& reactantPatterns = rule.getReactantPatterns();
    const auto& productPatterns = rule.getProductPatterns();
    if (reactantPatterns.empty()) return 1.0;

    const auto reactantInfo = describePatterns(reactantPatterns);
    const auto productInfo = describePatterns(productPatterns);
    const auto& moleculeMappings = rule.getMoleculeMappings();
    const auto& componentMappings = rule.getComponentMappings();

    std::vector<std::vector<ReactionRule::ReactionCenterRef>> reactionCenter(reactantPatterns.size());
    for (const auto& op : rule.getOperations()) {
        switch (op.type) {
        case ReactionRule::TransformOp::Type::ChangeState:
            if (op.source.patternIndex < reactionCenter.size()) {
                reactionCenter[op.source.patternIndex].push_back(
                    {op.source.patternIndex, op.source.moleculeIndex, true, op.source.componentIndex});
            }
            break;
        case ReactionRule::TransformOp::Type::AddBond:
        case ReactionRule::TransformOp::Type::DeleteBond:
            if (op.source.patternIndex < reactionCenter.size()) {
                reactionCenter[op.source.patternIndex].push_back(
                    {op.source.patternIndex, op.source.moleculeIndex, true, op.source.componentIndex});
            }
            if (op.partner.patternIndex < reactionCenter.size()) {
                reactionCenter[op.partner.patternIndex].push_back(
                    {op.partner.patternIndex, op.partner.moleculeIndex, true, op.partner.componentIndex});
            }
            break;
        case ReactionRule::TransformOp::Type::DeleteMolecule:
            if (op.patternIndex < reactionCenter.size()) {
                reactionCenter[op.patternIndex].push_back(
                    {op.patternIndex, op.moleculeIndex, false, 0});
            }
            break;
        case ReactionRule::TransformOp::Type::AddMolecule:
            break;
        }
    }
    for (const auto& [rComp, pComp] : rule.getCrossBonds()) {
        (void)pComp;
        if (rComp.patternIndex < reactionCenter.size()) {
            reactionCenter[rComp.patternIndex].push_back(
                {rComp.patternIndex, rComp.moleculeIndex, true, rComp.componentIndex});
        }
    }
    for (const auto& [pRef, rRef] : moleculeMappings) {
        if (pRef.patternIndex >= productInfo.size() ||
            pRef.moleculeIndex >= productInfo[pRef.patternIndex].molecules.size() ||
            rRef.patternIndex >= reactantInfo.size() ||
            rRef.moleculeIndex >= reactantInfo[rRef.patternIndex].molecules.size()) {
            continue;
        }
        const std::string pComp = productInfo[pRef.patternIndex].molecules[pRef.moleculeIndex].node->get_compartment();
        const std::string rComp = reactantInfo[rRef.patternIndex].molecules[rRef.moleculeIndex].node->get_compartment();
        if (!pComp.empty() && rComp != pComp) {
            reactionCenter[rRef.patternIndex].push_back(
                {rRef.patternIndex, rRef.moleculeIndex, false, 0});
        }
    }
    for (auto& refs : reactionCenter) {
        std::sort(refs.begin(), refs.end(), [](const auto& lhs, const auto& rhs) {
            return std::tie(lhs.patternIndex, lhs.moleculeIndex, lhs.isComponent, lhs.componentIndex) <
                   std::tie(rhs.patternIndex, rhs.moleculeIndex, rhs.isComponent, rhs.componentIndex);
        });
        refs.erase(std::unique(refs.begin(), refs.end(), [](const auto& lhs, const auto& rhs) {
            return std::tie(lhs.patternIndex, lhs.moleculeIndex, lhs.isComponent, lhs.componentIndex) ==
                   std::tie(rhs.patternIndex, rhs.moleculeIndex, rhs.isComponent, rhs.componentIndex);
        }), refs.end());
    }

    std::vector<std::optional<std::size_t>> speciesTransportTarget(reactantPatterns.size(), std::nullopt);
    for (std::size_t rpi = 0; rpi < reactantPatterns.size(); ++rpi) {
        const std::size_t rMolCount = reactantInfo[rpi].molecules.size();
        if (rMolCount == 0) continue;
        std::set<std::size_t> mappedProductPatterns;
        std::size_t mappedReactantMols = 0;
        for (const auto& [pRef, rRef] : moleculeMappings) {
            if (rRef.patternIndex == rpi) {
                mappedProductPatterns.insert(pRef.patternIndex);
                ++mappedReactantMols;
            }
        }
        if (mappedReactantMols != rMolCount || mappedProductPatterns.size() != 1) continue;
        const std::size_t ppi = *mappedProductPatterns.begin();
        if (ppi >= productInfo.size() || productInfo[ppi].molecules.size() != rMolCount) continue;
        std::size_t mappedProductMolsFromRpi = 0;
        for (const auto& [pRef, rRef] : moleculeMappings) {
            if (pRef.patternIndex == ppi && rRef.patternIndex == rpi) ++mappedProductMolsFromRpi;
        }
        if (mappedProductMolsFromRpi != rMolCount) continue;
        const auto& compR = reactantPatterns[rpi].getCompartment();
        const auto& compP = productPatterns[ppi].getCompartment();
        if (reactantPatterns[rpi].isCompartmentPrefix() &&
            productPatterns[ppi].isCompartmentPrefix() &&
            !compR.empty() && !compP.empty() && compR != compP) {
            speciesTransportTarget[rpi] = ppi;
        }
    }

    std::vector<bool> wholeSpeciesDeleted(reactantPatterns.size(), false);
    std::vector<bool> reactantMatchOnce(reactantPatterns.size(), false);
    for (std::size_t rpi = 0; rpi < reactantPatterns.size(); ++rpi) {
        wholeSpeciesDeleted[rpi] = rule.deletesWholeReactantPattern(rpi);
        reactantMatchOnce[rpi] = rule.isReactantMatchOnce(rpi);
    }

    return computeRuleSymmetryFactor(
        reactantPatterns, productPatterns,
        reactantInfo, productInfo,
        moleculeMappings, componentMappings,
        reactionCenter, speciesTransportTarget,
        wholeSpeciesDeleted, reactantMatchOnce);
}

} // namespace bng::ast
