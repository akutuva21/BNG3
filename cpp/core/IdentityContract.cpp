#include "IdentityContract.hpp"

#include <algorithm>

#include "BNGcore.hpp"
#include "List.hpp"
#include "Ullmann.hpp"

namespace bng::identity {

const char* layerName(Layer layer) {
    switch (layer) {
        case Layer::Structure:
            return "structure";
        case Layer::Compartment:
            return "structure+compartment";
        case Layer::Species:
            return "species";
    }
    return "unknown";
}

bool layerIncludes(Layer outer, Layer inner) {
    if (outer == inner) {
        return true;
    }
    switch (outer) {
        case Layer::Structure:
            return false;
        case Layer::Compartment:
            return inner == Layer::Structure;
        case Layer::Species:
            return true;
    }
    return false;
}

bool isBondNode(const BNGcore::Node& node) {
    return node.get_type().get_type_name() == BNGcore::BOND_NODE_TYPE.get_type_name();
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

bool isMoleculeNode(const BNGcore::Node& node) {
    return !isBondNode(node) && !isComponentNode(node);
}

bool MoleculeKey::operator==(const MoleculeKey& other) const {
    return type == other.type && components == other.components;
}

bool MoleculeKey::operator<(const MoleculeKey& other) const {
    if (type != other.type) {
        return type < other.type;
    }
    return components < other.components;
}

std::vector<MoleculeKey> moleculeKeys(const BNGcore::PatternGraph& graph) {
    std::vector<MoleculeKey> keys;
    for (auto node = graph.begin(); node != graph.end(); ++node) {
        if (!isMoleculeNode(**node)) {
            continue;
        }
        MoleculeKey key;
        key.type = (*node)->get_type().get_type_name();
        for (auto edge = (*node)->edges_out_begin();
             edge != (*node)->edges_out_end(); ++edge) {
            if (!isComponentNode(**edge)) {
                continue;
            }
            // The bond state of a site is part of the molecule's content: a
            // bound site, a free site and a wildcard bond are different.
            int bonds = 0;
            for (auto bond = (*edge)->edges_out_begin();
                 bond != (*edge)->edges_out_end(); ++bond) {
                if (!isBondNode(**bond)) {
                    continue;
                }
                const std::string state = (*bond)->get_state().get_BNG2_string();
                if (state == "!+") {
                    bonds = 1;
                } else if (state == "!-") {
                    bonds = 0;
                } else {
                    bonds = -1;
                }
            }
            key.components.emplace_back((*edge)->get_type().get_type_name(), bonds);
        }
        std::sort(key.components.begin(), key.components.end());
        keys.push_back(std::move(key));
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::vector<std::string> moleculeCompartments(const BNGcore::PatternGraph& graph) {
    std::vector<std::string> compartments;
    for (auto node = graph.begin(); node != graph.end(); ++node) {
        if (!isMoleculeNode(**node)) {
            continue;
        }
        compartments.push_back((*node)->get_compartment());
    }
    return compartments;
}

namespace {

bool statesExactlyEqual(const BNGcore::State& lhs, const BNGcore::State& rhs) {
    return !lhs.less(rhs) && !rhs.less(lhs);
}

// A verified index-for-index correspondence avoids the general search for
// already aligned graphs. Every node label, compartment, degree, and outgoing
// edge is checked, so this is a sufficient witness rather than a heuristic.
bool indexCorrespondenceIsWitness(const BNGcore::PatternGraph& lhs,
                                  const BNGcore::PatternGraph& rhs) {
    const std::size_t n = lhs.size();
    if (n != rhs.size()) {
        return false;
    }

    constexpr std::size_t kStackMax = 128;
    const BNGcore::Node* lhsStack[kStackMax];
    const BNGcore::Node* rhsStack[kStackMax];
    std::vector<const BNGcore::Node*> lhsHeap;
    std::vector<const BNGcore::Node*> rhsHeap;
    const BNGcore::Node** lhsNodes = lhsStack;
    const BNGcore::Node** rhsNodes = rhsStack;
    if (n > kStackMax) {
        lhsHeap.assign(n, nullptr);
        rhsHeap.assign(n, nullptr);
        lhsNodes = lhsHeap.data();
        rhsNodes = rhsHeap.data();
    } else {
        std::fill_n(lhsNodes, n, nullptr);
        std::fill_n(rhsNodes, n, nullptr);
    }
    const auto indexNodes = [n](const BNGcore::PatternGraph& graph,
                                const BNGcore::Node** slots) {
        for (auto it = graph.begin(); it != graph.end(); ++it) {
            const int index = (*it)->get_index();
            if (index < 0 || static_cast<std::size_t>(index) >= n ||
                slots[index] != nullptr) {
                return false;
            }
            slots[index] = *it;
        }
        return true;
    };
    if (!indexNodes(lhs, lhsNodes) || !indexNodes(rhs, rhsNodes)) {
        return false;
    }

    int leftStack[16];
    int rightStack[16];
    std::vector<int> leftTargets;
    std::vector<int> rightTargets;
    for (std::size_t i = 0; i < n; ++i) {
        const BNGcore::Node* left = lhsNodes[i];
        const BNGcore::Node* right = rhsNodes[i];
        if (left == nullptr || right == nullptr ||
            !(left->get_type() == right->get_type()) ||
            !statesExactlyEqual(left->get_state(), right->get_state()) ||
            left->get_compartment() != right->get_compartment() ||
            left->out_degree() != right->out_degree()) {
            return false;
        }
        const std::size_t deg = left->out_degree();
        if (deg == 0) {
            continue;
        }
        if (deg == 1) {
            const auto* lEdge = *left->edges_out_begin();
            const auto* rEdge = *right->edges_out_begin();
            const int lTarget = lEdge->get_index();
            const int rTarget = rEdge->get_index();
            if (lTarget != rTarget ||
                lTarget < 0 || static_cast<std::size_t>(lTarget) >= n ||
                lhsNodes[static_cast<std::size_t>(lTarget)] != lEdge ||
                rhsNodes[static_cast<std::size_t>(rTarget)] != rEdge) {
                return false;
            }
            continue;
        }
        if (deg <= 16) {
            std::size_t k = 0;
            for (auto edge = left->edges_out_begin(); edge != left->edges_out_end(); ++edge) {
                const int target = (*edge)->get_index();
                if (target < 0 || static_cast<std::size_t>(target) >= n ||
                    lhsNodes[static_cast<std::size_t>(target)] != *edge) {
                    return false;
                }
                leftStack[k++] = target;
            }
            k = 0;
            for (auto edge = right->edges_out_begin(); edge != right->edges_out_end(); ++edge) {
                const int target = (*edge)->get_index();
                if (target < 0 || static_cast<std::size_t>(target) >= n ||
                    rhsNodes[static_cast<std::size_t>(target)] != *edge) {
                    return false;
                }
                rightStack[k++] = target;
            }
            std::sort(leftStack, leftStack + deg);
            std::sort(rightStack, rightStack + deg);
            if (!std::equal(leftStack, leftStack + deg, rightStack)) {
                return false;
            }
            continue;
        }
        leftTargets.clear();
        rightTargets.clear();
        leftTargets.reserve(deg);
        rightTargets.reserve(deg);
        for (auto edge = left->edges_out_begin(); edge != left->edges_out_end(); ++edge) {
            const int target = (*edge)->get_index();
            if (target < 0 || static_cast<std::size_t>(target) >= n ||
                lhsNodes[static_cast<std::size_t>(target)] != *edge) {
                return false;
            }
            leftTargets.push_back(target);
        }
        for (auto edge = right->edges_out_begin(); edge != right->edges_out_end(); ++edge) {
            const int target = (*edge)->get_index();
            if (target < 0 || static_cast<std::size_t>(target) >= n ||
                rhsNodes[static_cast<std::size_t>(target)] != *edge) {
                return false;
            }
            rightTargets.push_back(target);
        }
        std::sort(leftTargets.begin(), leftTargets.end());
        std::sort(rightTargets.begin(), rightTargets.end());
        if (leftTargets != rightTargets) {
            return false;
        }
    }
    return true;
}

bool mapIsExactLabeledIsomorphism(const BNGcore::PatternGraph& lhs,
                                  const BNGcore::PatternGraph& rhs,
                                  const BNGcore::Map& map) {
    std::vector<const BNGcore::Node*> mappedNodes;
    mappedNodes.reserve(lhs.size());
    std::vector<const BNGcore::Node*> expectedEdges;
    std::vector<const BNGcore::Node*> actualEdges;
    for (auto node = lhs.begin(); node != lhs.end(); ++node) {
        const auto* mapped = map.mapf(*node);
        if (mapped == nullptr ||
            !((*node)->get_type() == mapped->get_type()) ||
            !statesExactlyEqual((*node)->get_state(), mapped->get_state()) ||
            (*node)->get_compartment() != mapped->get_compartment() ||
            (*node)->out_degree() != mapped->out_degree()) {
            return false;
        }
        mappedNodes.push_back(mapped);

        const std::size_t deg = (*node)->out_degree();
        if (deg == 0) {
            continue;
        }
        if (deg == 1) {
            const auto* mappedTarget = map.mapf(*(*node)->edges_out_begin());
            if (mappedTarget == nullptr || mappedTarget != *mapped->edges_out_begin()) {
                return false;
            }
            continue;
        }
        expectedEdges.clear();
        actualEdges.clear();
        expectedEdges.reserve(deg);
        actualEdges.reserve(deg);
        for (auto edge = (*node)->edges_out_begin();
             edge != (*node)->edges_out_end(); ++edge) {
            const auto* mappedTarget = map.mapf(*edge);
            if (mappedTarget == nullptr) {
                return false;
            }
            expectedEdges.push_back(mappedTarget);
        }
        for (auto edge = mapped->edges_out_begin();
             edge != mapped->edges_out_end(); ++edge) {
            actualEdges.push_back(*edge);
        }
        std::sort(expectedEdges.begin(), expectedEdges.end());
        std::sort(actualEdges.begin(), actualEdges.end());
        if (expectedEdges != actualEdges) {
            return false;
        }
    }
    if (mappedNodes.size() != rhs.size()) {
        return false;
    }
    std::sort(mappedNodes.begin(), mappedNodes.end());
    return std::adjacent_find(mappedNodes.begin(), mappedNodes.end()) == mappedNodes.end();
}

} // namespace

bool sameMoleculeGraph(const BNGcore::PatternGraph& lhs,
                        const BNGcore::PatternGraph& rhs) {
    if (lhs.empty() || rhs.empty()) {
        return lhs.get_BNG2_string() == rhs.get_BNG2_string();
    }
    if (lhs.size() != rhs.size()) {
        return false;
    }
    if (indexCorrespondenceIsWitness(lhs, rhs)) {
        return true;
    }

    BNGcore::UllmannSGIso matcher(lhs, rhs);
    const auto& lhsNodes = lhs.node_vector();
    const std::size_t n = lhsNodes.size();
    bool found = false;
    matcher.for_each_match([&](BNGcore::Node* const* cur, std::size_t pa) -> bool {
        if (pa != n) return true;
        // Quick node-level exact check before materializing edge checks.
        for (std::size_t i = 0; i < n; ++i) {
            const auto* left = lhsNodes[i];
            const auto* mapped = cur[i];
            if (mapped == nullptr ||
                !(left->get_type() == mapped->get_type()) ||
                !statesExactlyEqual(left->get_state(), mapped->get_state()) ||
                left->get_compartment() != mapped->get_compartment() ||
                left->out_degree() != mapped->out_degree()) {
                return true;
            }
        }
        if (mapIsExactLabeledIsomorphism(lhs, rhs, matcher.materialize_map())) {
            found = true;
            return false;
        }
        return true;
    });
    return found;
}

} // namespace bng::identity
