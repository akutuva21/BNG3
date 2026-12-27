#include "nfnext/generic_matcher.hpp"

#include "ternary_match_count.hpp"

#include "nfnext/validator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace nfnext {
namespace {

using detail::TernaryMatchCount;

const MoleculeTypeIR* findType(const ModelIR& model, TypeId id) {
    if (id < model.molecule_types.size() && model.molecule_types[id].id == id) {
        return &model.molecule_types[id];
    }
    for (const auto& type : model.molecule_types)
        if (type.id == id) return &type;
    return nullptr;
}

bool typeHasDuplicateSiteNames(const MoleculeTypeIR& type) {
    for (std::size_t i = 0; i < type.sites.size(); ++i) {
        for (std::size_t j = i + 1; j < type.sites.size(); ++j) {
            if (type.sites[i].name == type.sites[j].name) return true;
        }
    }
    return false;
}

bool contains(const std::vector<std::int32_t>& states, std::int32_t value) {
    return std::find(states.begin(), states.end(), value) != states.end();
}

bool sameSiteConstraint(const PatternIR::SiteConstraint& a,
                        const PatternIR::SiteConstraint& b) {
    return a.site == b.site;
}

bool aliases(const PatternIR& pattern, std::size_t a, std::size_t b) {
    if (a == b) return true;
    return std::any_of(pattern.aliases.begin(), pattern.aliases.end(),
                       [a, b](const auto& pair) {
                           return (pair.first == a && pair.second == b) ||
                                  (pair.first == b && pair.second == a);
                       });
}

void validatePatternOnly(const PatternIR& pattern, const ModelIR& model) {
    auto requireNode = [&pattern](std::size_t node, const char* what) {
        if (node >= pattern.nodes.size()) {
            throw PatternCompileError(std::string(what) + " references unknown pattern node");
        }
    };

    for (std::size_t node_index = 0; node_index < pattern.nodes.size(); ++node_index) {
        const auto& node = pattern.nodes[node_index];
        const auto* type = findType(model, node.molecule_type);
        if (type == nullptr) {
            throw PatternCompileError("pattern node references unknown molecule type");
        }
        for (const auto& constraint : node.constraints) {
            if (constraint.site >= type->sites.size()) {
                throw PatternCompileError("pattern site constraint references unknown site");
            }
            if (constraint.kind == PatternIR::SiteConstraintKind::StateSet &&
                constraint.states.empty()) {
                throw PatternCompileError("pattern state set cannot be empty");
            }
            const auto& states = type->sites[constraint.site].states;
            auto validState = [&states](std::int32_t state) {
                return states.empty() || (state >= 0 &&
                    static_cast<std::size_t>(state) < states.size());
            };
            if (constraint.kind == PatternIR::SiteConstraintKind::State &&
                !validState(constraint.state)) {
                throw PatternCompileError("pattern state constraint is outside the site schema");
            }
            if (constraint.kind == PatternIR::SiteConstraintKind::StateSet) {
                for (const auto state : constraint.states)
                    if (!validState(state))
                        throw PatternCompileError("pattern state set is outside the site schema");
            }
        }
        for (std::size_t i = 0; i < node.constraints.size(); ++i) {
            for (std::size_t j = i + 1; j < node.constraints.size(); ++j) {
                const auto& left = node.constraints[i];
                const auto& right = node.constraints[j];
                if (!sameSiteConstraint(left, right)) continue;
                const bool left_state = left.kind == PatternIR::SiteConstraintKind::State;
                const bool right_state = right.kind == PatternIR::SiteConstraintKind::State;
                const bool left_set = left.kind == PatternIR::SiteConstraintKind::StateSet;
                const bool right_set = right.kind == PatternIR::SiteConstraintKind::StateSet;
                if (left_state && right_state && left.state != right.state)
                    throw PatternCompileError("pattern has conflicting state constraints");
                if (left_state && right_set && !contains(right.states, left.state))
                    throw PatternCompileError("pattern state is absent from its state set");
                if (right_state && left_set && !contains(left.states, right.state))
                    throw PatternCompileError("pattern state is absent from its state set");
                if (left_set && right_set) {
                    const bool overlap = std::any_of(left.states.begin(), left.states.end(),
                        [&right](auto state) { return contains(right.states, state); });
                    if (!overlap) throw PatternCompileError("pattern state sets do not overlap");
                }
                if ((left.kind == PatternIR::SiteConstraintKind::Free &&
                     right.kind == PatternIR::SiteConstraintKind::Bound) ||
                    (left.kind == PatternIR::SiteConstraintKind::Bound &&
                     right.kind == PatternIR::SiteConstraintKind::Free))
                    throw PatternCompileError("pattern site cannot be both free and bound");
            }
        }
    }

    for (const auto& bond : pattern.bonds) {
        requireNode(bond.first, "bond");
        requireNode(bond.second, "bond");
        const auto* first_type = findType(model, pattern.nodes[bond.first].molecule_type);
        const auto* second_type = findType(model, pattern.nodes[bond.second].molecule_type);
        if (bond.first_site >= first_type->sites.size() ||
            bond.second_site >= second_type->sites.size())
            throw PatternCompileError("pattern bond references unknown site");
        if (bond.first == bond.second && bond.first_site == bond.second_site)
            throw PatternCompileError("pattern bond cannot connect a site to itself");
    }
    for (const auto& pair : pattern.aliases) {
        requireNode(pair.first, "alias");
        requireNode(pair.second, "alias");
    }
    for (const auto& constraint : pattern.molecularity) {
        requireNode(constraint.left, "molecularity");
        requireNode(constraint.right, "molecularity");
    }
    for (const auto& pair : pattern.connected_to) {
        requireNode(pair.first, "connected-to");
        requireNode(pair.second, "connected-to");
    }
    for (const auto& sc : pattern.species_compartments) {
        requireNode(sc.first, "species-compartment");
    }
    for (const auto& group : pattern.interchangeable) {
        for (const auto node : group) requireNode(node, "interchangeable group");
        for (std::size_t i = 0; i < group.size(); ++i) {
            for (std::size_t j = i + 1; j < group.size(); ++j) {
                if (group[i] == group[j])
                    throw PatternCompileError("interchangeable group repeats a node");
                if (pattern.nodes[group[i]].molecule_type != pattern.nodes[group[j]].molecule_type)
                    throw PatternCompileError("interchangeable nodes must have the same molecule type");
            }
        }
    }

    for (std::size_t node = 0; node < pattern.nodes.size(); ++node) {
        for (const auto& constraint : pattern.nodes[node].constraints) {
            const bool free = constraint.kind == PatternIR::SiteConstraintKind::Free;
            if (!free && constraint.kind != PatternIR::SiteConstraintKind::Bound) continue;
            for (const auto& bond : pattern.bonds) {
                const bool endpoint =
                    (bond.first == node && bond.first_site == constraint.site) ||
                    (bond.second == node && bond.second_site == constraint.site);
                if (endpoint && free)
                    throw PatternCompileError("pattern site is required free but has a bond");
            }
        }
    }
}

void validatePattern(const PatternIR& pattern, const ModelIR& model) {
    validateModel(model);
    validatePatternOnly(pattern, model);
}

std::optional<CompartmentId> complexSpeciesCompartment(const GenericGraphState& state,
                                                       const ModelIR& model,
                                                       ParticleId root,
                                                       std::vector<ParticleId>& scratch) {
    state.complexMembers(root, scratch);
    if (scratch.empty()) return std::nullopt;
    const CompartmentId firstComp = state.compartment(scratch.front());
    bool allSame = true;
    for (std::size_t i = 1; i < scratch.size(); ++i) {
        if (state.compartment(scratch[i]) != firstComp) {
            allSame = false;
            break;
        }
    }
    if (allSame) return firstComp;

    std::optional<CompartmentId> surface;
    for (const auto p : scratch) {
        const CompartmentId cid = state.compartment(p);
        if (cid >= model.compartments.size()) return std::nullopt;
        if (model.compartments[cid].dimensions == 2) {
            if (surface.has_value() && *surface != cid) return std::nullopt;
            surface = cid;
        }
    }
    if (!surface.has_value()) {
        // Cross-3D complex with no 2D surface (e.g. @CP:R(l!1).L(r!1)@CP.K(l!2)@EC):
        // resolve to the matched particle's compartment while still rejecting any
        // complex anchored on a 2D surface above.
        return state.compartment(root);
    }
    const auto& sRec = model.compartments[*surface];
    for (const auto p : scratch) {
        const CompartmentId cid = state.compartment(p);
        if (cid == *surface) continue;
        if (sRec.parent.has_value() && *sRec.parent == cid) continue;
        if (cid < model.compartments.size() &&
            model.compartments[cid].parent.has_value() &&
            *model.compartments[cid].parent == *surface) continue;
        return std::nullopt;
    }
    return surface;
}

inline bool siteConstraintMatchesAtOffset(const PatternIR::SiteConstraint& constraint,
                                          std::size_t base_offset,
                                          std::uint16_t concrete_site,
                                          const GenericGraphState& state) noexcept {
    const std::size_t off = base_offset + concrete_site;
    switch (constraint.kind) {
        case PatternIR::SiteConstraintKind::State:
            return state.siteStateAtOffset(off) == constraint.state;
        case PatternIR::SiteConstraintKind::StateSet:
            return contains(constraint.states, state.siteStateAtOffset(off));
        case PatternIR::SiteConstraintKind::Free:
            return !state.boundAtOffset(off);
        case PatternIR::SiteConstraintKind::Bound:
            return state.boundAtOffset(off);
    }
    return false;
}

inline bool nodeMatchesSlotKnownType(const PatternIR::Node& node, std::uint32_t slot,
                                     const GenericGraphState& state) noexcept {
    if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment)
        return false;
    if (node.constraints.empty()) return true;
    const std::size_t base = state.slotBase(slot);
    for (const auto& constraint : node.constraints) {
        if (!siteConstraintMatchesAtOffset(constraint, base,
                                           static_cast<std::uint16_t>(constraint.site), state)) {
            return false;
        }
    }
    return true;
}

inline bool nodeMatchesSlot(const PatternIR::Node& node, std::uint32_t slot,
                            const GenericGraphState& state) noexcept {
    if (state.typeAtSlot(slot) != node.molecule_type) return false;
    return nodeMatchesSlotKnownType(node, slot, state);
}

std::vector<std::uint16_t> mentionedSitesForNode(const PatternIR& pattern, std::size_t node_index) {
    std::vector<std::uint16_t> sites;
    for (const auto& c : pattern.nodes[node_index].constraints) {
        sites.push_back(static_cast<std::uint16_t>(c.site));
    }
    for (const auto s : pattern.nodes[node_index].mentioned_sites) {
        sites.push_back(static_cast<std::uint16_t>(s));
    }
    for (const auto& b : pattern.bonds) {
        if (b.first == node_index) sites.push_back(static_cast<std::uint16_t>(b.first_site));
        if (b.second == node_index) sites.push_back(static_cast<std::uint16_t>(b.second_site));
    }
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    return sites;
}

struct NodeSiteSpec {
    std::uint16_t total_sites{0};
    std::vector<std::uint16_t> mentioned;
    std::vector<std::vector<std::size_t>> constraints_by_site;
    std::vector<std::vector<std::uint16_t>> same_name_sites;
};

NodeSiteSpec buildNodeSiteSpec(const PatternIR& pattern,
                               std::size_t node_index,
                               const MoleculeTypeIR& type) {
    NodeSiteSpec spec;
    spec.total_sites = static_cast<std::uint16_t>(type.sites.size());
    spec.mentioned = mentionedSitesForNode(pattern, node_index);
    spec.constraints_by_site.resize(spec.total_sites);
    const auto& node = pattern.nodes[node_index];
    for (std::size_t ci = 0; ci < node.constraints.size(); ++ci) {
        spec.constraints_by_site[node.constraints[ci].site].push_back(ci);
    }
    spec.same_name_sites.resize(spec.total_sites);
    for (std::uint16_t ps = 0; ps < spec.total_sites; ++ps) {
        const auto& target_name = type.sites[ps].name;
        for (std::uint16_t cs = 0; cs < spec.total_sites; ++cs) {
            if (type.sites[cs].name == target_name) {
                spec.same_name_sites[ps].push_back(cs);
            }
        }
    }
    return spec;
}

inline bool concreteSiteSatisfiesAtOffset(const PatternIR::Node& node,
                                          const NodeSiteSpec& spec,
                                          std::uint16_t pat_site,
                                          std::uint16_t conc_site,
                                          std::size_t base_offset,
                                          const GenericGraphState& state) noexcept {
    for (const auto ci : spec.constraints_by_site[pat_site]) {
        if (!siteConstraintMatchesAtOffset(node.constraints[ci], base_offset, conc_site, state))
            return false;
    }
    return true;
}

template <class Callback>
void enumerateNodeSiteMapsWithSpec(const PatternIR::Node& node,
                                   const NodeSiteSpec& spec,
                                   ParticleId particle,
                                   const GenericGraphState& state,
                                   std::optional<std::pair<std::uint16_t, std::uint16_t>> pinned_site,
                                   Callback&& on_map) {
    const std::uint32_t slot = particle.index;
    if (state.typeAtSlot(slot) != node.molecule_type) return;
    if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) return;
    const std::size_t base_offset = state.slotBase(slot);

    const std::size_t total_sites = spec.total_sites;
    std::array<std::uint16_t, 16> smap_stack{};
    std::array<std::uint8_t, 16> used_stack{};
    std::vector<std::uint16_t> smap_heap;
    std::vector<std::uint8_t> used_heap;
    std::uint16_t* site_map = smap_stack.data();
    std::uint8_t* used = used_stack.data();
    if (total_sites > smap_stack.size()) {
        smap_heap.resize(total_sites, 0);
        used_heap.resize(total_sites, 0);
        site_map = smap_heap.data();
        used = used_heap.data();
    }
    for (std::size_t s = 0; s < total_sites; ++s) site_map[s] = static_cast<std::uint16_t>(s);

    if (spec.mentioned.empty()) {
        on_map(site_map, total_sites);
        return;
    }

    if (pinned_site.has_value()) {
        if (pinned_site->first >= total_sites || pinned_site->second >= total_sites) return;
        const auto& allowed = spec.same_name_sites[pinned_site->first];
        if (std::find(allowed.begin(), allowed.end(), pinned_site->second) == allowed.end()) return;
        if (!concreteSiteSatisfiesAtOffset(node, spec, pinned_site->first, pinned_site->second,
                                           base_offset, state)) return;
        site_map[pinned_site->first] = pinned_site->second;
        used[pinned_site->second] = 1;
    }

    // Fast path for a single mentioned site (avoids recursion completely).
    if (spec.mentioned.size() == 1) {
        const std::uint16_t pat_site = spec.mentioned[0];
        if (pinned_site.has_value() && pat_site == pinned_site->first) {
            on_map(site_map, total_sites);
            return;
        }
        for (const std::uint16_t conc : spec.same_name_sites[pat_site]) {
            if (used[conc]) continue;
            if (!concreteSiteSatisfiesAtOffset(node, spec, pat_site, conc, base_offset, state)) continue;
            site_map[pat_site] = conc;
            on_map(site_map, total_sites);
        }
        return;
    }

    // Fast path for 2 mentioned sites (common in bivalent molecules like R(l,l), Lig(l,l)).
    if (spec.mentioned.size() == 2) {
        const std::uint16_t p0 = spec.mentioned[0];
        const std::uint16_t p1 = spec.mentioned[1];
        const bool pin0 = pinned_site.has_value() && pinned_site->first == p0;
        const bool pin1 = pinned_site.has_value() && pinned_site->first == p1;
        if (pin0 && pin1) {
            on_map(site_map, total_sites);
            return;
        }
        if (pin0) {
            for (const std::uint16_t c1 : spec.same_name_sites[p1]) {
                if (used[c1]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, p1, c1, base_offset, state)) continue;
                site_map[p1] = c1;
                on_map(site_map, total_sites);
            }
            return;
        }
        if (pin1) {
            for (const std::uint16_t c0 : spec.same_name_sites[p0]) {
                if (used[c0]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, p0, c0, base_offset, state)) continue;
                site_map[p0] = c0;
                on_map(site_map, total_sites);
            }
            return;
        }
        for (const std::uint16_t c0 : spec.same_name_sites[p0]) {
            if (used[c0]) continue;
            if (!concreteSiteSatisfiesAtOffset(node, spec, p0, c0, base_offset, state)) continue;
            site_map[p0] = c0;
            used[c0] = 1;
            for (const std::uint16_t c1 : spec.same_name_sites[p1]) {
                if (used[c1]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, p1, c1, base_offset, state)) continue;
                site_map[p1] = c1;
                on_map(site_map, total_sites);
            }
            used[c0] = 0;
        }
        return;
    }

    struct Rec {
        const PatternIR::Node& node;
        const NodeSiteSpec& spec;
        std::size_t base_offset;
        const GenericGraphState& state;
        std::optional<std::pair<std::uint16_t, std::uint16_t>> pinned;
        std::uint16_t* site_map;
        std::uint8_t* used;
        std::size_t total_sites;
        Callback& on_map;

        void run(std::size_t idx) const {
            if (idx == spec.mentioned.size()) {
                on_map(site_map, total_sites);
                return;
            }
            const std::uint16_t pat_site = spec.mentioned[idx];
            if (pinned.has_value() && pat_site == pinned->first) {
                run(idx + 1);
                return;
            }
            for (const std::uint16_t conc : spec.same_name_sites[pat_site]) {
                if (used[conc]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, pat_site, conc, base_offset, state)) continue;
                site_map[pat_site] = conc;
                used[conc] = 1;
                run(idx + 1);
                used[conc] = 0;
            }
        }
    };
    Rec{node, spec, base_offset, state, pinned_site, site_map, used, total_sites, on_map}.run(0);
}

inline bool exactBondMapped(const PatternIR::Bond& bond,
                            const ParticleId* assignment,
                            const std::uint16_t* flat_site_maps,
                            const std::uint16_t* site_map_offsets,
                            bool use_site_maps,
                            const GenericGraphState& state) noexcept {
    const std::uint16_t s1 = use_site_maps
        ? flat_site_maps[site_map_offsets[bond.first] + bond.first_site]
        : static_cast<std::uint16_t>(bond.first_site);
    const std::uint16_t s2 = use_site_maps
        ? flat_site_maps[site_map_offsets[bond.second] + bond.second_site]
        : static_cast<std::uint16_t>(bond.second_site);
    const auto first = state.bondAtSlot(assignment[bond.first].index, s1);
    return first.particle == assignment[bond.second] && first.site == s2;
}

bool partialTopologyMatchesForNode(const PatternIR& pattern,
                                   std::size_t current_node,
                                   const std::uint8_t* assigned,
                                   const ParticleId* assignment,
                                   const std::uint16_t* flat_site_maps,
                                   const std::uint16_t* site_map_offsets,
                                   bool use_site_maps,
                                   const GenericGraphState& state,
                                   const ModelIR& model,
                                   std::vector<ParticleId>& scratch) {
    for (const auto& bond : pattern.bonds) {
        if (bond.first != current_node && bond.second != current_node) continue;
        if (!assigned[bond.first] || !assigned[bond.second]) continue;
        if (!exactBondMapped(bond, assignment, flat_site_maps, site_map_offsets, use_site_maps, state)) return false;
    }
    if (!pattern.molecularity.empty()) {
        for (const auto& constraint : pattern.molecularity) {
            if (constraint.left != current_node && constraint.right != current_node) continue;
            if (!assigned[constraint.left] || !assigned[constraint.right]) continue;
            const bool same = state.sameComplex(assignment[constraint.left], assignment[constraint.right]);
            if ((constraint.kind == MolecularityKind::SameComplex && !same) ||
                (constraint.kind == MolecularityKind::DifferentComplex && same)) return false;
        }
    }
    if (!pattern.connected_to.empty()) {
        for (const auto& pair : pattern.connected_to) {
            if (pair.first != current_node && pair.second != current_node) continue;
            if (!assigned[pair.first] || !assigned[pair.second]) continue;
            if (!state.sameComplex(assignment[pair.first], assignment[pair.second])) return false;
        }
    }
    if (!pattern.species_compartments.empty()) {
        for (const auto& sc : pattern.species_compartments) {
            if (sc.first != current_node) continue;
            const auto comp = complexSpeciesCompartment(state, model, assignment[current_node], scratch);
            if (!comp.has_value() || *comp != sc.second) return false;
        }
    }
    return true;
}

bool idLess(const ParticleId& a, const ParticleId& b) {
    return std::tie(a.index, a.generation) < std::tie(b.index, b.generation);
}

bool embeddingLess(const Embedding& a, const Embedding& b) {
    for (std::size_t i = 0; i < a.particles().size() && i < b.particles().size(); ++i) {
        if (a.particles()[i] == b.particles()[i]) continue;
        return idLess(a.particles()[i], b.particles()[i]);
    }
    if (a.particles().size() != b.particles().size())
        return a.particles().size() < b.particles().size();
    if (a.typeSignature() != b.typeSignature())
        return a.typeSignature() < b.typeSignature();
    return a.siteMaps() < b.siteMaps();
}

bool embeddingEqual(const Embedding& a, const Embedding& b) { return a == b; }

std::vector<Embedding> canonicalizeForPattern(const PatternIR& pattern,
                                               const std::vector<Embedding>& embeddings) {
    if (pattern.interchangeable.empty()) return embeddings;
    const std::size_t nNodes = pattern.nodes.size();

    // Group interchangeable node slots that span the same set of connected
    // pattern components into coupled copy-tuples, so swapping duplicate
    // multi-molecule reactant patterns permutes whole complexes together
    // instead of sorting individual molecule slots independently across complexes.
    std::vector<std::size_t> parent(nNodes);
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&](std::size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](std::size_t a, std::size_t b) {
        if (a >= nNodes || b >= nNodes) return;
        const std::size_t ra = findRoot(a);
        const std::size_t rb = findRoot(b);
        if (ra != rb) parent[rb] = ra;
    };
    for (const auto& bond : pattern.bonds) {
        unite(bond.first, bond.second);
    }
    for (const auto& conn : pattern.connected_to) {
        unite(conn.first, conn.second);
    }
    for (const auto& mol : pattern.molecularity) {
        if (mol.kind == MolecularityKind::SameComplex) {
            unite(mol.left, mol.right);
        }
    }

    struct CoupledBundle {
        // tuples[copyIdx] lists the pattern nodes belonging to copy `copyIdx`,
        // in matched slot order across all copies.
        std::vector<std::vector<std::size_t>> tuples;
    };
    std::vector<CoupledBundle> bundles;
    std::map<std::vector<std::size_t>, std::size_t> compKeyToBundle;
    for (const auto& group : pattern.interchangeable) {
        if (group.size() <= 1) continue;
        std::vector<std::pair<std::size_t, std::size_t>> compNodes;
        compNodes.reserve(group.size());
        std::set<std::size_t> distinctComps;
        for (const auto node : group) {
            const std::size_t root = node < nNodes ? findRoot(node) : nNodes;
            compNodes.emplace_back(root, node);
            distinctComps.insert(root);
        }
        if (distinctComps.size() == group.size()) {
            std::sort(compNodes.begin(), compNodes.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::size_t> compKey;
            compKey.reserve(compNodes.size());
            for (const auto& cn : compNodes) compKey.push_back(cn.first);
            auto [it, inserted] = compKeyToBundle.emplace(compKey, bundles.size());
            if (inserted) {
                CoupledBundle b;
                b.tuples.resize(compNodes.size());
                bundles.push_back(std::move(b));
            }
            auto& bundle = bundles[it->second];
            for (std::size_t r = 0; r < compNodes.size(); ++r) {
                bundle.tuples[r].push_back(compNodes[r].second);
            }
        } else {
            CoupledBundle b;
            b.tuples.reserve(group.size());
            for (const auto node : group) {
                b.tuples.push_back({node});
            }
            bundles.push_back(std::move(b));
        }
    }

    struct Entry {
        ParticleId particle;
        TypeId type;
        std::vector<std::uint16_t> site_map;
    };

    std::vector<Embedding> canonical;
    canonical.reserve(embeddings.size());
    for (const auto& original : embeddings) {
        Embedding embedding = original;
        const bool hasMaps = embedding.hasSiteMaps();
        for (const auto& bundle : bundles) {
            const std::size_t k = bundle.tuples.size();
            std::vector<std::vector<Entry>> copyTuples(k);
            for (std::size_t r = 0; r < k; ++r) {
                copyTuples[r].reserve(bundle.tuples[r].size());
                for (const auto node : bundle.tuples[r]) {
                    Entry e;
                    e.particle = embedding.particle(node);
                    e.type = embedding.typeSignature()[node];
                    if (hasMaps && node < embedding.siteMaps().size()) {
                        e.site_map = embedding.siteMaps()[node];
                    }
                    copyTuples[r].push_back(std::move(e));
                }
            }
            std::sort(copyTuples.begin(), copyTuples.end(),
                      [](const std::vector<Entry>& left, const std::vector<Entry>& right) {
                          const std::size_t len = std::min(left.size(), right.size());
                          for (std::size_t i = 0; i < len; ++i) {
                              if (!(left[i].particle == right[i].particle)) {
                                  return idLess(left[i].particle, right[i].particle);
                              }
                              if (left[i].site_map != right[i].site_map) {
                                  return left[i].site_map < right[i].site_map;
                              }
                          }
                          return left.size() < right.size();
                      });
            for (std::size_t r = 0; r < k; ++r) {
                for (std::size_t j = 0; j < bundle.tuples[r].size(); ++j) {
                    const auto node = bundle.tuples[r][j];
                    embedding.setNode(node, copyTuples[r][j].particle, copyTuples[r][j].type);
                    if (hasMaps) embedding.setSiteMap(node, std::move(copyTuples[r][j].site_map));
                }
            }
        }
        canonical.push_back(std::move(embedding));
    }
    std::sort(canonical.begin(), canonical.end(), embeddingLess);
    canonical.erase(std::unique(canonical.begin(), canonical.end(), embeddingEqual), canonical.end());
    return canonical;
}

struct BondKey {
    std::size_t first{0};
    std::uint32_t first_site{0};
    std::size_t second{0};
    std::uint32_t second_site{0};
    bool operator<(const BondKey& other) const noexcept {
        return std::tie(first, first_site, second, second_site) <
               std::tie(other.first, other.first_site, other.second, other.second_site);
    }
    bool operator==(const BondKey& other) const noexcept {
        return first == other.first && first_site == other.first_site &&
               second == other.second && second_site == other.second_site;
    }
};

BondKey normalizeBond(std::size_t first, std::uint32_t first_site,
                      std::size_t second, std::uint32_t second_site) {
    if (std::tie(second, second_site) < std::tie(first, first_site))
        return {second, second_site, first, first_site};
    return {first, first_site, second, second_site};
}

std::vector<BondKey> bondKeys(const PatternIR& pattern,
                              const std::vector<std::size_t>* permutation = nullptr) {
    std::vector<BondKey> keys;
    keys.reserve(pattern.bonds.size());
    for (const auto& bond : pattern.bonds) {
        const auto first = permutation == nullptr ? bond.first : permutation->at(bond.first);
        const auto second = permutation == nullptr ? bond.second : permutation->at(bond.second);
        keys.push_back(normalizeBond(first, bond.first_site, second, bond.second_site));
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

using PairKey = std::pair<std::size_t, std::size_t>;

std::vector<PairKey> pairKeys(const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
                              const std::vector<std::size_t>* permutation = nullptr) {
    std::vector<PairKey> keys;
    keys.reserve(pairs.size());
    for (const auto& pair : pairs) {
        auto first = permutation == nullptr ? pair.first : permutation->at(pair.first);
        auto second = permutation == nullptr ? pair.second : permutation->at(pair.second);
        if (second < first) std::swap(first, second);
        keys.emplace_back(first, second);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::vector<std::tuple<unsigned, std::size_t, std::size_t>> molecularityKeys(
    const PatternIR& pattern, const std::vector<std::size_t>* permutation = nullptr) {
    std::vector<std::tuple<unsigned, std::size_t, std::size_t>> keys;
    keys.reserve(pattern.molecularity.size());
    for (const auto& constraint : pattern.molecularity) {
        auto first = permutation == nullptr ? constraint.left : permutation->at(constraint.left);
        auto second = permutation == nullptr ? constraint.right : permutation->at(constraint.right);
        if (second < first) std::swap(first, second);
        keys.emplace_back(static_cast<unsigned>(constraint.kind), first, second);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

bool nodeEquivalent(const PatternIR::Node& a, const PatternIR::Node& b) {
    if (a.molecule_type != b.molecule_type || a.compartment != b.compartment ||
        a.constraints.size() != b.constraints.size() ||
        a.mentioned_sites != b.mentioned_sites) return false;
    return std::equal(a.constraints.begin(), a.constraints.end(), b.constraints.begin(),
        [](const auto& left, const auto& right) {
            return left.kind == right.kind && left.site == right.site &&
                   left.state == right.state && left.states == right.states;
        });
}

bool equivalentUnder(const PatternIR& pattern, const std::vector<std::size_t>& permutation) {
    for (std::size_t node = 0; node < pattern.nodes.size(); ++node)
        if (!nodeEquivalent(pattern.nodes[node], pattern.nodes[permutation[node]])) return false;
    if (bondKeys(pattern, &permutation) != bondKeys(pattern)) return false;
    if (pairKeys(pattern.aliases, &permutation) != pairKeys(pattern.aliases)) return false;
    if (pairKeys(pattern.connected_to, &permutation) != pairKeys(pattern.connected_to)) return false;
    if (molecularityKeys(pattern, &permutation) != molecularityKeys(pattern)) return false;
    return true;
}

// Fast pruned backtracking automorphism count (exact equivalent of enumerating all
// permutations satisfying equivalentUnder, but O(k) on chains/asymmetric graphs
// instead of O(k!)).
std::size_t prunedAutomorphismCount(const PatternIR& pattern) {
    const std::size_t n = pattern.nodes.size();
    if (n <= 1) return 1;

    struct IncidentBond {
        std::size_t neighbor;
        std::uint32_t my_site;
        std::uint32_t neighbor_site;
    };
    std::vector<std::vector<IncidentBond>> bond_adj(n);
    std::vector<std::size_t> same_deg(n, 0), diff_deg(n, 0), alias_deg(n, 0), conn_deg(n, 0);
    for (const auto& b : pattern.bonds) {
        bond_adj[b.first].push_back({b.second, b.first_site, b.second_site});
        if (b.first != b.second) {
            bond_adj[b.second].push_back({b.first, b.second_site, b.first_site});
        }
    }
    for (const auto& c : pattern.molecularity) {
        if (c.kind == MolecularityKind::SameComplex) {
            ++same_deg[c.left]; ++same_deg[c.right];
        } else {
            ++diff_deg[c.left]; ++diff_deg[c.right];
        }
    }
    for (const auto& p : pattern.aliases) { ++alias_deg[p.first]; ++alias_deg[p.second]; }
    for (const auto& p : pattern.connected_to) { ++conn_deg[p.first]; ++conn_deg[p.second]; }

    // Precompute candidate targets per node using invariants.
    std::vector<std::vector<std::size_t>> candidates(n);
    for (std::size_t u = 0; u < n; ++u) {
        std::vector<std::pair<std::uint32_t, std::uint32_t>> u_sig;
        for (const auto& ib : bond_adj[u]) u_sig.emplace_back(ib.my_site, ib.neighbor_site);
        std::sort(u_sig.begin(), u_sig.end());
        for (std::size_t v = 0; v < n; ++v) {
            if (!nodeEquivalent(pattern.nodes[u], pattern.nodes[v])) continue;
            if (bond_adj[u].size() != bond_adj[v].size()) continue;
            if (same_deg[u] != same_deg[v] || diff_deg[u] != diff_deg[v] ||
                alias_deg[u] != alias_deg[v] || conn_deg[u] != conn_deg[v]) continue;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> v_sig;
            for (const auto& ib : bond_adj[v]) v_sig.emplace_back(ib.my_site, ib.neighbor_site);
            std::sort(v_sig.begin(), v_sig.end());
            if (u_sig != v_sig) continue;
            candidates[u].push_back(v);
        }
    }

    // Order nodes by BFS along bonds, starting each component from the node with
    // fewest candidates (e.g. endpoints of a chain have 2 candidates!).
    struct ParentLink {
        bool has{false};
        std::size_t parent{0};
        std::uint32_t parent_site{0};
        std::uint32_t my_site{0};
    };
    std::vector<std::size_t> order;
    order.reserve(n);
    std::vector<ParentLink> parent_link(n);
    std::vector<bool> in_order(n, false);
    while (order.size() < n) {
        std::size_t best = n;
        for (std::size_t u = 0; u < n; ++u) {
            if (in_order[u]) continue;
            if (best == n || candidates[u].size() < candidates[best].size()) best = u;
        }
        std::vector<std::size_t> queue{best};
        in_order[best] = true;
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const std::size_t cur = queue[head];
            order.push_back(cur);
            for (const auto& ib : bond_adj[cur]) {
                if (in_order[ib.neighbor]) continue;
                in_order[ib.neighbor] = true;
                parent_link[ib.neighbor] = {true, cur, ib.my_site, ib.neighbor_site};
                queue.push_back(ib.neighbor);
            }
        }
    }

    const auto base_bonds = bondKeys(pattern);
    const auto base_aliases = pairKeys(pattern.aliases);
    const auto base_conn = pairKeys(pattern.connected_to);
    const auto base_mol = molecularityKeys(pattern);

    // Quick lookup sets for incremental edge checks.
    std::set<BondKey> bond_set(base_bonds.begin(), base_bonds.end());
    std::set<PairKey> alias_set(base_aliases.begin(), base_aliases.end());
    std::set<PairKey> conn_set(base_conn.begin(), base_conn.end());
    std::set<std::tuple<unsigned, std::size_t, std::size_t>> mol_set(base_mol.begin(), base_mol.end());

    std::vector<std::size_t> perm(n, n);
    std::vector<bool> assigned(n, false);
    std::vector<bool> used(n, false);
    std::size_t count = 0;

    auto partialConsistent = [&](std::size_t u, std::size_t pu) -> bool {
        for (const auto& ib : bond_adj[u]) {
            if (!assigned[ib.neighbor]) continue;
            const std::size_t pv = perm[ib.neighbor];
            if (!bond_set.count(normalizeBond(pu, ib.my_site, pv, ib.neighbor_site))) return false;
        }
        for (const auto& p : pattern.aliases) {
            if (p.first != u && p.second != u) continue;
            const std::size_t other = (p.first == u) ? p.second : p.first;
            if (!assigned[other]) continue;
            auto a = pu, b = perm[other];
            if (b < a) std::swap(a, b);
            if (!alias_set.count({a, b})) return false;
        }
        for (const auto& p : pattern.connected_to) {
            if (p.first != u && p.second != u) continue;
            const std::size_t other = (p.first == u) ? p.second : p.first;
            if (!assigned[other]) continue;
            auto a = pu, b = perm[other];
            if (b < a) std::swap(a, b);
            if (!conn_set.count({a, b})) return false;
        }
        for (const auto& c : pattern.molecularity) {
            if (c.left != u && c.right != u) continue;
            const std::size_t other = (c.left == u) ? c.right : c.left;
            if (!assigned[other]) continue;
            auto a = pu, b = perm[other];
            if (b < a) std::swap(a, b);
            if (!mol_set.count({static_cast<unsigned>(c.kind), a, b})) return false;
        }
        return true;
    };

    std::function<void(std::size_t)> dfs = [&](std::size_t depth) {
        if (depth == n) {
            if (bondKeys(pattern, &perm) == base_bonds &&
                pairKeys(pattern.aliases, &perm) == base_aliases &&
                pairKeys(pattern.connected_to, &perm) == base_conn &&
                molecularityKeys(pattern, &perm) == base_mol) {
                ++count;
            }
            return;
        }
        const std::size_t u = order[depth];
        if (parent_link[u].has) {
            const std::size_t p_parent = perm[parent_link[u].parent];
            for (const auto& ib : bond_adj[p_parent]) {
                if (ib.my_site != parent_link[u].parent_site ||
                    ib.neighbor_site != parent_link[u].my_site) continue;
                const std::size_t pu = ib.neighbor;
                if (used[pu]) continue;
                if (std::find(candidates[u].begin(), candidates[u].end(), pu) == candidates[u].end())
                    continue;
                perm[u] = pu;
                assigned[u] = true;
                used[pu] = true;
                if (partialConsistent(u, pu)) dfs(depth + 1);
                assigned[u] = false;
                used[pu] = false;
            }
            return;
        }
        for (const std::size_t pu : candidates[u]) {
            if (used[pu]) continue;
            perm[u] = pu;
            assigned[u] = true;
            used[pu] = true;
            if (partialConsistent(u, pu)) dfs(depth + 1);
            assigned[u] = false;
            used[pu] = false;
        }
    };
    dfs(0);
    return count;
}

std::size_t bruteForcePermutationCount(const PatternIR& pattern) {
    if (pattern.nodes.size() > 6) return prunedAutomorphismCount(pattern);
    std::vector<std::size_t> permutation(pattern.nodes.size());
    std::iota(permutation.begin(), permutation.end(), 0);
    std::size_t count = 0;
    do {
        if (equivalentUnder(pattern, permutation)) ++count;
    } while (std::next_permutation(permutation.begin(), permutation.end()));
    return count;
}

// Compute the full (node_perm, site_perm) automorphism count of a pattern,
// treating SameComplex as transitive connected-component equivalence and allowing
// same-name sites on each molecule to permute.
std::size_t fullPatternAutomorphismCount(const PatternIR& pattern, const ModelIR& model) {
    const std::size_t n = pattern.nodes.size();
    if (n == 0) return 1;

    // Build SameComplex equivalence component ID per node (including bonds and SameComplex).
    std::vector<std::size_t> comp(n);
    std::iota(comp.begin(), comp.end(), 0);
    std::function<std::size_t(std::size_t)> findRep = [&](std::size_t x) -> std::size_t {
        while (comp[x] != x) { comp[x] = comp[comp[x]]; x = comp[x]; }
        return x;
    };
    auto unite = [&](std::size_t a, std::size_t b) {
        a = findRep(a); b = findRep(b);
        if (a != b) comp[b] = a;
    };
    for (const auto& b : pattern.bonds) unite(b.first, b.second);
    for (const auto& c : pattern.molecularity) {
        if (c.kind == MolecularityKind::SameComplex) unite(c.left, c.right);
    }
    for (std::size_t i = 0; i < n; ++i) comp[i] = findRep(i);

    std::vector<std::vector<std::uint16_t>> mentioned(n);
    for (std::size_t u = 0; u < n; ++u) mentioned[u] = mentionedSitesForNode(pattern, u);

    // Precompute canonical per-site constraint signature for each node/site.
    using ConstraintSig = std::vector<std::tuple<int, std::int32_t, std::vector<std::int32_t>>>;
    std::vector<std::map<std::uint16_t, ConstraintSig>> node_site_sigs(n);
    for (std::size_t u = 0; u < n; ++u) {
        for (const auto& c : pattern.nodes[u].constraints) {
            node_site_sigs[u][static_cast<std::uint16_t>(c.site)].emplace_back(
                static_cast<int>(c.kind), c.state, c.states);
        }
        for (auto& [_, sig] : node_site_sigs[u]) std::sort(sig.begin(), sig.end());
    }

    // Build undirected bond lookup set.
    struct UndirBond {
        std::size_t a; std::uint16_t sa;
        std::size_t b; std::uint16_t sb;
        bool operator<(const UndirBond& o) const noexcept {
            return std::tie(a, sa, b, sb) < std::tie(o.a, o.sa, o.b, o.sb);
        }
        bool operator==(const UndirBond& o) const noexcept {
            return a == o.a && sa == o.sa && b == o.b && sb == o.sb;
        }
    };
    auto makeUndirBond = [](std::size_t a, std::uint16_t sa, std::size_t b, std::uint16_t sb) {
        if (std::tie(b, sb) < std::tie(a, sa)) return UndirBond{b, sb, a, sa};
        return UndirBond{a, sa, b, sb};
    };
    std::vector<UndirBond> base_bonds;
    std::vector<std::vector<std::size_t>> bond_neighbors(n);
    for (const auto& b : pattern.bonds) {
        base_bonds.push_back(makeUndirBond(b.first, static_cast<std::uint16_t>(b.first_site),
                                           b.second, static_cast<std::uint16_t>(b.second_site)));
        bond_neighbors[b.first].push_back(b.second);
        if (b.first != b.second) bond_neighbors[b.second].push_back(b.first);
    }
    std::sort(base_bonds.begin(), base_bonds.end());
    std::set<UndirBond> bond_set(base_bonds.begin(), base_bonds.end());

    // Species-compartment per node.
    std::vector<std::optional<CompartmentId>> node_species_comp(n);
    for (const auto& sc : pattern.species_compartments) {
        const auto c = comp[sc.first];
        for (std::size_t u = 0; u < n; ++u) {
            if (comp[u] == c) node_species_comp[u] = sc.second;
        }
    }

    // Order nodes by BFS along bonds.
    std::vector<std::size_t> order;
    std::vector<std::optional<std::size_t>> parent_node(n);
    std::vector<bool> in_order(n, false);
    while (order.size() < n) {
        std::size_t start = 0;
        while (in_order[start]) ++start;
        std::vector<std::size_t> q{start};
        in_order[start] = true;
        for (std::size_t h = 0; h < q.size(); ++h) {
            const std::size_t cur = q[h];
            order.push_back(cur);
            for (const std::size_t nb : bond_neighbors[cur]) {
                if (!in_order[nb]) {
                    in_order[nb] = true;
                    parent_node[nb] = cur;
                    q.push_back(nb);
                }
            }
        }
    }

    std::vector<std::size_t> perm(n, n);
    std::vector<std::vector<std::uint16_t>> site_maps(n);
    std::vector<bool> assigned(n, false);
    std::vector<bool> used(n, false);
    std::size_t total = 0;

    auto enumerateValidSiteMaps = [&](std::size_t u, std::size_t pu, auto&& cb) {
        const auto* type = findType(model, pattern.nodes[u].molecule_type);
        if (!type) return;
        const auto& uSites = mentioned[u];
        const auto& puSites = mentioned[pu];
        if (uSites.size() != puSites.size()) return;
        std::vector<std::uint16_t> smap(type->sites.size(), 0);
        std::iota(smap.begin(), smap.end(), static_cast<std::uint16_t>(0));
        if (uSites.empty()) {
            cb(smap);
            return;
        }
        std::vector<std::uint8_t> usedTarget(puSites.size(), 0);
        std::function<void(std::size_t)> assignSite = [&](std::size_t idx) {
            if (idx == uSites.size()) {
                cb(smap);
                return;
            }
            const std::uint16_t us = uSites[idx];
            const auto& uSig = node_site_sigs[u][us];
            for (std::size_t j = 0; j < puSites.size(); ++j) {
                if (usedTarget[j]) continue;
                const std::uint16_t ps = puSites[j];
                if (type->sites[us].name != type->sites[ps].name) continue;
                if (uSig != node_site_sigs[pu][ps]) continue;
                smap[us] = ps;
                usedTarget[j] = 1;
                assignSite(idx + 1);
                usedTarget[j] = 0;
            }
        };
        assignSite(0);
    };

    auto checkBondsWithAssigned = [&](std::size_t u) -> bool {
        const std::size_t pu = perm[u];
        for (const auto& b : pattern.bonds) {
            if (b.first != u && b.second != u) continue;
            if (!assigned[b.first] || !assigned[b.second]) continue;
            const std::size_t a = perm[b.first];
            const std::uint16_t sa = site_maps[b.first][b.first_site];
            const std::size_t c = perm[b.second];
            const std::uint16_t sc = site_maps[b.second][b.second_site];
            if (!bond_set.count(makeUndirBond(a, sa, c, sc))) return false;
        }
        for (std::size_t prev = 0; prev < n; ++prev) {
            if (!assigned[prev] || prev == u) continue;
            if ((comp[u] == comp[prev]) != (comp[pu] == comp[perm[prev]])) return false;
        }
        return true;
    };

    std::function<void(std::size_t)> dfs = [&](std::size_t depth) {
        if (depth == n) {
            ++total;
            return;
        }
        const std::size_t u = order[depth];
        auto tryTarget = [&](std::size_t pu) {
            if (used[pu]) return;
            if (pattern.nodes[u].molecule_type != pattern.nodes[pu].molecule_type) return;
            if (pattern.nodes[u].compartment != pattern.nodes[pu].compartment) return;
            if (node_species_comp[u] != node_species_comp[pu]) return;
            if (bond_neighbors[u].size() != bond_neighbors[pu].size()) return;
            if (mentioned[u].size() != mentioned[pu].size()) return;
            perm[u] = pu;
            assigned[u] = true;
            used[pu] = true;
            enumerateValidSiteMaps(u, pu, [&](const std::vector<std::uint16_t>& smap) {
                site_maps[u] = smap;
                if (checkBondsWithAssigned(u)) dfs(depth + 1);
            });
            assigned[u] = false;
            used[pu] = false;
        };

        if (parent_node[u].has_value()) {
            const std::size_t p_parent = perm[*parent_node[u]];
            std::unordered_set<std::size_t> tried;
            for (const std::size_t nb : bond_neighbors[p_parent]) {
                if (tried.insert(nb).second) tryTarget(nb);
            }
        } else {
            for (std::size_t pu = 0; pu < n; ++pu) tryTarget(pu);
        }
    };

    dfs(0);
    return total == 0 ? 1 : total;
}

std::vector<Embedding> enumerateCore(const PatternIR& pattern,
                                     const ModelIR& model,
                                     const GenericGraphState& state,
                                     const std::vector<ParticleId>* allowed_particles,
                                     bool stop_on_first,
                                     std::size_t* count_only = nullptr,
                                     const std::vector<const MoleculeTypeIR*>* types_by_id = nullptr,
                                     const std::vector<std::uint8_t>* type_has_dup = nullptr) {
    validatePatternOnly(pattern, model);
    const std::size_t n = pattern.nodes.size();
    std::vector<Embedding> matches;
    if (n == 0) {
        if (count_only != nullptr) {
            *count_only = 1;
        } else {
            matches.emplace_back();
        }
        return matches;
    }

    // Build optional per-type filtered allowed particle lists.
    std::unordered_map<TypeId, std::vector<ParticleId>> allowed_by_type;
    std::unordered_set<std::uint64_t> allowed_set;
    auto particleKey = [](ParticleId p) -> std::uint64_t {
        return (static_cast<std::uint64_t>(p.index) << 32) | p.generation;
    };
    if (allowed_particles != nullptr) {
        for (const auto p : *allowed_particles) {
            if (!state.alive(p)) continue;
            allowed_by_type[state.type(p)].push_back(p);
            allowed_set.insert(particleKey(p));
        }
    }

    auto candidatePoolSize = [&](std::size_t u) -> std::size_t {
        const TypeId t = pattern.nodes[u].molecule_type;
        if (allowed_particles != nullptr) {
            const auto it = allowed_by_type.find(t);
            return it == allowed_by_type.end() ? 0 : it->second.size();
        }
        return state.liveSlotsOfType(t).size();
    };

    // Quick empty check BEFORE allocating specs or adjacency!
    for (std::size_t u = 0; u < n; ++u) {
        if (candidatePoolSize(u) == 0) return matches;
    }

    // Check if any node's molecule type has duplicate site names using cached metadata.
    constexpr std::size_t kStackN = 16;
    std::array<const MoleculeTypeIR*, kStackN> node_types_stack{};
    std::vector<const MoleculeTypeIR*> node_types_heap;
    const MoleculeTypeIR** node_types = node_types_stack.data();
    std::array<std::uint8_t, kStackN> node_dup_stack{};
    std::vector<std::uint8_t> node_dup_heap;
    std::uint8_t* node_dup_sites = node_dup_stack.data();
    std::array<std::uint16_t, kStackN> smap_off_stack{};
    std::vector<std::uint16_t> smap_off_heap;
    std::uint16_t* site_map_offsets = smap_off_stack.data();
    if (n > kStackN) {
        node_types_heap.assign(n, nullptr);
        node_dup_heap.assign(n, 0);
        smap_off_heap.assign(n, 0);
        node_types = node_types_heap.data();
        node_dup_sites = node_dup_heap.data();
        site_map_offsets = smap_off_heap.data();
    }

    bool use_site_maps = false;
    std::uint16_t total_smap_len = 0;
    for (std::size_t u = 0; u < n; ++u) {
        const TypeId tid = pattern.nodes[u].molecule_type;
        const MoleculeTypeIR* mt = (types_by_id && tid < types_by_id->size())
            ? (*types_by_id)[tid] : findType(model, tid);
        node_types[u] = mt;
        const bool dup = (type_has_dup && tid < type_has_dup->size())
            ? ((*type_has_dup)[tid] != 0)
            : (mt && typeHasDuplicateSiteNames(*mt));
        if (dup) {
            node_dup_sites[u] = 1;
            use_site_maps = true;
        }
        site_map_offsets[u] = total_smap_len;
        if (mt) total_smap_len += static_cast<std::uint16_t>(mt->sites.size());
    }
    std::vector<NodeSiteSpec> node_specs;
    if (use_site_maps) {
        node_specs.resize(n);
        for (std::size_t u = 0; u < n; ++u) {
            if (node_dup_sites[u] && node_types[u]) {
                node_specs[u] = buildNodeSiteSpec(pattern, u, *node_types[u]);
            }
        }
    }

    // Build bond and same-complex adjacency for spanning-tree traversal order.
    struct BondEdge {
        std::size_t neighbor;
        std::uint16_t my_site;
        std::uint16_t neighbor_site;
    };
    std::vector<std::vector<BondEdge>> bond_adj(n);
    std::vector<std::vector<std::size_t>> complex_adj;
    std::array<std::uint8_t, kStackN> node_needs_bond_stack{};
    std::vector<std::uint8_t> node_needs_bond_heap;
    std::uint8_t* node_needs_bond_arr = node_needs_bond_stack.data();
    if (n > kStackN) {
        node_needs_bond_heap.assign(n, 0);
        node_needs_bond_arr = node_needs_bond_heap.data();
    }
    for (const auto& b : pattern.bonds) {
        if (b.first != b.second) {
            bond_adj[b.first].push_back({b.second, static_cast<std::uint16_t>(b.first_site),
                                         static_cast<std::uint16_t>(b.second_site)});
            bond_adj[b.second].push_back({b.first, static_cast<std::uint16_t>(b.second_site),
                                          static_cast<std::uint16_t>(b.first_site)});
            node_needs_bond_arr[b.first] = 1;
            node_needs_bond_arr[b.second] = 1;
        }
    }
    const bool has_complex_edges = !pattern.connected_to.empty() ||
        std::any_of(pattern.molecularity.begin(), pattern.molecularity.end(),
                    [](const auto& c) { return c.kind == MolecularityKind::SameComplex && c.left != c.right; });
    if (has_complex_edges) {
        complex_adj.resize(n);
        for (const auto& c : pattern.molecularity) {
            if (c.kind == MolecularityKind::SameComplex && c.left != c.right) {
                complex_adj[c.left].push_back(c.right);
                complex_adj[c.right].push_back(c.left);
            }
        }
        for (const auto& p : pattern.connected_to) {
            if (p.first != p.second) {
                complex_adj[p.first].push_back(p.second);
                complex_adj[p.second].push_back(p.first);
            }
        }
    }

    struct TraversalStep {
        std::size_t node{0};
        bool via_bond{false};
        std::size_t parent{0};
        std::uint16_t parent_site{0};
        std::uint16_t my_site{0};
        bool via_complex{false};
        std::size_t complex_anchor{0};
    };
    std::array<TraversalStep, kStackN> plan_stack{};
    std::vector<TraversalStep> plan_heap;
    TraversalStep* plan = plan_stack.data();
    std::array<std::uint8_t, kStackN> in_plan_stack{};
    std::vector<std::uint8_t> in_plan_heap;
    std::uint8_t* in_plan = in_plan_stack.data();
    std::array<std::size_t, kStackN> queue_stack{};
    std::vector<std::size_t> queue_heap;
    std::size_t* queue = queue_stack.data();
    if (n > kStackN) {
        plan_heap.resize(n);
        in_plan_heap.assign(n, 0);
        queue_heap.resize(n);
        plan = plan_heap.data();
        in_plan = in_plan_heap.data();
        queue = queue_heap.data();
    }
    std::size_t plan_len = 0;

    while (plan_len < n) {
        std::size_t best = n;
        std::size_t best_size = std::numeric_limits<std::size_t>::max();
        for (std::size_t u = 0; u < n; ++u) {
            if (in_plan[u]) continue;
            const auto sz = candidatePoolSize(u);
            if (best == n || sz < best_size ||
                (sz == best_size && pattern.nodes[u].constraints.size() > pattern.nodes[best].constraints.size())) {
                best = u;
                best_size = sz;
            }
        }
        std::size_t q_len = 0;
        queue[q_len++] = best;
        in_plan[best] = 1;
        plan[plan_len++] = TraversalStep{best};
        for (std::size_t head = 0; head < q_len; ++head) {
            const std::size_t cur = queue[head];
            for (const auto& edge : bond_adj[cur]) {
                if (in_plan[edge.neighbor]) continue;
                in_plan[edge.neighbor] = 1;
                TraversalStep step;
                step.node = edge.neighbor;
                step.via_bond = true;
                step.parent = cur;
                step.parent_site = edge.my_site;
                step.my_site = edge.neighbor_site;
                plan[plan_len++] = step;
                queue[q_len++] = edge.neighbor;
            }
            if (has_complex_edges) {
                for (const auto nb : complex_adj[cur]) {
                    if (in_plan[nb]) continue;
                    in_plan[nb] = 1;
                    TraversalStep step;
                    step.node = nb;
                    step.via_complex = true;
                    step.complex_anchor = cur;
                    plan[plan_len++] = step;
                    queue[q_len++] = nb;
                }
            }
        }
    }

    std::array<ParticleId, kStackN> assign_stack{};
    std::vector<ParticleId> assign_heap;
    ParticleId* assignment = assign_stack.data();
    std::array<TypeId, kStackN> types_stack{};
    std::vector<TypeId> types_heap;
    TypeId* types = types_stack.data();
    std::array<std::uint8_t, kStackN> assigned_stack{};
    std::vector<std::uint8_t> assigned_heap;
    std::uint8_t* assigned = assigned_stack.data();
    if (n > kStackN) {
        assign_heap.resize(n);
        types_heap.assign(n, 0);
        assigned_heap.assign(n, 0);
        assignment = assign_heap.data();
        types = types_heap.data();
        assigned = assigned_heap.data();
    }

    std::array<std::uint16_t, 64> flat_smap_stack{};
    std::vector<std::uint16_t> flat_smap_heap;
    std::uint16_t* flat_site_maps = flat_smap_stack.data();
    if (use_site_maps) {
        if (total_smap_len > flat_smap_stack.size()) {
            flat_smap_heap.resize(total_smap_len);
            flat_site_maps = flat_smap_heap.data();
        }
        for (std::size_t u = 0; u < n; ++u) {
            if (node_types[u]) {
                const std::size_t sc = node_types[u]->sites.size();
                std::uint16_t* dst = flat_site_maps + site_map_offsets[u];
                for (std::size_t s = 0; s < sc; ++s) dst[s] = static_cast<std::uint16_t>(s);
            }
        }
    }

    std::vector<ParticleId> scratch;
    std::vector<std::vector<ParticleId>> complex_members_by_depth;
    if (has_complex_edges) complex_members_by_depth.resize(n);
    bool found_any = false;
    const bool has_aliases = !pattern.aliases.empty();

    auto visit = [&](auto& self, std::size_t depth) -> void {
        if (stop_on_first && found_any) return;
        if (depth == n) {
            if (count_only != nullptr) {
                ++(*count_only);
            } else if (use_site_maps) {
                std::vector<std::vector<std::uint16_t>> smaps(n);
                for (std::size_t u = 0; u < n; ++u) {
                    const std::size_t sc = node_types[u] ? node_types[u]->sites.size() : 0;
                    const std::uint16_t* src = flat_site_maps + site_map_offsets[u];
                    smaps[u].assign(src, src + sc);
                }
                matches.emplace_back(
                    std::vector<ParticleId>(assignment, assignment + n),
                    std::vector<TypeId>(types, types + n),
                    std::move(smaps));
            } else {
                matches.emplace_back(
                    std::vector<ParticleId>(assignment, assignment + n),
                    std::vector<TypeId>(types, types + n));
            }
            found_any = true;
            return;
        }

        const auto& step = plan[depth];
        const std::size_t node = step.node;
        const bool node_needs_bond = node_needs_bond_arr[node] != 0;

        auto tryParticle = [&](ParticleId particle,
                               std::optional<std::pair<std::uint16_t, std::uint16_t>> pinned_site,
                               bool known_alive_and_typed) {
            if (stop_on_first && found_any) return;
            const std::uint32_t slot = particle.index;
            if (!known_alive_and_typed) {
                if (!state.alive(particle)) return;
            }
            if (node_needs_bond && !state.anySiteBoundAtSlot(slot)) return;
            if (allowed_particles != nullptr && !allowed_set.count(particleKey(particle))) return;
            for (std::size_t prev = 0; prev < depth; ++prev) {
                const std::size_t pu = plan[prev].node;
                if (assignment[pu] == particle && (!has_aliases || !aliases(pattern, pu, node))) {
                    return;
                }
            }

            if (!node_dup_sites[node]) {
                if (known_alive_and_typed) {
                    if (!nodeMatchesSlotKnownType(pattern.nodes[node], slot, state)) return;
                } else {
                    if (!nodeMatchesSlot(pattern.nodes[node], slot, state)) return;
                }
                if (pinned_site.has_value() && pinned_site->first != pinned_site->second) return;
                assignment[node] = particle;
                types[node] = pattern.nodes[node].molecule_type;
                assigned[node] = 1;
                if (partialTopologyMatchesForNode(pattern, node, assigned, assignment,
                                                  flat_site_maps, site_map_offsets,
                                                  use_site_maps, state, model, scratch)) {
                    self(self, depth + 1);
                }
                assigned[node] = 0;
                return;
            }

            std::uint16_t* node_smap = flat_site_maps + site_map_offsets[node];
            enumerateNodeSiteMapsWithSpec(
                pattern.nodes[node], node_specs[node],
                particle, state, pinned_site,
                [&](const std::uint16_t* smap, std::size_t smap_len) {
                    if (stop_on_first && found_any) return;
                    assignment[node] = particle;
                    types[node] = pattern.nodes[node].molecule_type;
                    for (std::size_t si = 0; si < smap_len; ++si) node_smap[si] = smap[si];
                    assigned[node] = 1;
                    if (partialTopologyMatchesForNode(pattern, node, assigned, assignment,
                                                      flat_site_maps, site_map_offsets,
                                                      use_site_maps, state, model, scratch)) {
                        self(self, depth + 1);
                    }
                    assigned[node] = 0;
                });
        };

        if (step.via_bond) {
            const std::uint16_t p_conc_site =
                use_site_maps ? flat_site_maps[site_map_offsets[step.parent] + step.parent_site]
                              : step.parent_site;
            const auto bond_info = state.bondAtSlot(assignment[step.parent].index, p_conc_site);
            if (!bond_info.particle.valid()) return;
            tryParticle(bond_info.particle,
                        std::make_pair(step.my_site, bond_info.site),
                        false);
            return;
        }

        if (step.via_complex) {
            auto& members = complex_members_by_depth[depth];
            state.complexMembers(assignment[step.complex_anchor], members);
            const TypeId target_type = pattern.nodes[node].molecule_type;
            for (const auto particle : members) {
                if (state.typeAtSlot(particle.index) != target_type) continue;
                tryParticle(particle, std::nullopt, true);
                if (stop_on_first && found_any) return;
            }
            return;
        }

        const TypeId target_type = pattern.nodes[node].molecule_type;
        if (allowed_particles != nullptr) {
            const auto it = allowed_by_type.find(target_type);
            if (it == allowed_by_type.end()) return;
            for (const auto particle : it->second) {
                tryParticle(particle, std::nullopt, true);
                if (stop_on_first && found_any) return;
            }
        } else {
            const auto& slots = state.liveSlotsOfType(target_type);
            for (const auto slot : slots) {
                if (node_needs_bond && !state.anySiteBoundAtSlot(slot)) continue;
                tryParticle(state.particleAtSlot(slot), std::nullopt, true);
                if (stop_on_first && found_any) return;
            }
        }
    };

    visit(visit, 0);
    if (stop_on_first || count_only != nullptr) return matches;
    return canonicalizeForPattern(pattern, matches);
}

} // namespace

std::size_t MatchPlan::automorphismCount() const { return prunedAutomorphismCount(pattern_); }

MatchPlan compileMatchPlan(const PatternIR& pattern, const ModelIR& model) {
    validatePattern(pattern, model);
    return MatchPlan(pattern, model);
}

std::size_t bruteForceAutomorphismCount(const PatternIR& pattern, const ModelIR& model) {
    validatePattern(pattern, model);
    return bruteForcePermutationCount(pattern);
}

GenericMatcher::GenericMatcher(const ModelIR& model) : model_(&model) {
    TypeId max_id = 0;
    for (const auto& mt : model.molecule_types) max_id = std::max(max_id, mt.id);
    types_by_id_.assign(static_cast<std::size_t>(max_id) + 1, nullptr);
    type_has_dup_sites_.assign(static_cast<std::size_t>(max_id) + 1, 0);
    for (const auto& mt : model.molecule_types) {
        types_by_id_[mt.id] = &mt;
        type_has_dup_sites_[mt.id] = typeHasDuplicateSiteNames(mt) ? 1 : 0;
    }
}

std::size_t GenericMatcher::fullAutomorphismCount(const PatternIR& pattern) const {
    validatePatternOnly(pattern, *model_);
    return fullPatternAutomorphismCount(pattern, *model_);
}

bool GenericMatcher::collectSingleNodeCandidates(
    const PatternIR& pattern,
    std::size_t nodeIdx,
    const GenericGraphState& state,
    const std::vector<std::uint16_t>* relPtr,
    NodeCandidatePool& out) const {
    out.particles.clear();
    out.flat_site_maps.clear();
    out.site_map_stride = 0;
    out.single_mentioned_site = 0xFFFFu;
    out.concrete_sites.clear();
    if (nodeIdx >= pattern.nodes.size()) return false;
    const auto& node = pattern.nodes[nodeIdx];
    const auto* type = lookupType(node.molecule_type);
    if (!type) return false;
    const bool dupSites = hasDuplicateSiteNames(node.molecule_type);
    const auto& slots = state.liveSlotsOfType(node.molecule_type);
    if (!dupSites) {
        out.particles.reserve(slots.size());
        for (const auto slot : slots) {
            if (nodeMatchesSlotKnownType(node, slot, state))
                out.particles.push_back(state.particleAtSlot(slot));
        }
        return true;
    }
    const NodeSiteSpec spec = buildNodeSiteSpec(pattern, nodeIdx, *type);
    if (spec.mentioned.size() == 1) {
        const std::uint16_t pat_site = spec.mentioned[0];
        out.single_mentioned_site = pat_site;
        const bool siteIsRelevant = (relPtr == nullptr) ||
            std::find(relPtr->begin(), relPtr->end(), pat_site) != relPtr->end();
        const auto& same_sites = spec.same_name_sites[pat_site];
        out.particles.reserve(slots.size() * (siteIsRelevant ? same_sites.size() : 1));
        out.concrete_sites.reserve(slots.size() * (siteIsRelevant ? same_sites.size() : 1));
        const bool has_comp = node.compartment.has_value();
        const CompartmentId req_comp = has_comp ? *node.compartment : 0;
        for (const auto slot : slots) {
            if (has_comp && state.compartmentAtSlot(slot) != req_comp) continue;
            const std::size_t base_offset = state.slotBase(slot);
            for (const std::uint16_t conc : same_sites) {
                if (concreteSiteSatisfiesAtOffset(node, spec, pat_site, conc, base_offset, state)) {
                    out.particles.push_back(state.particleAtSlot(slot));
                    out.concrete_sites.push_back(conc);
                    if (!siteIsRelevant) break;
                }
            }
        }
        return true;
    }
    out.site_map_stride = spec.total_sites;
    out.particles.reserve(slots.size());
    out.flat_site_maps.reserve(slots.size() * spec.total_sites);
    const std::size_t relLen = (relPtr != nullptr) ? relPtr->size() : 0;
    std::array<std::uint16_t, 16> relKeyStack{};
    std::vector<std::uint16_t> relKeyHeap;
    std::uint16_t* relKey = relKeyStack.data();
    if (relLen > relKeyStack.size()) {
        relKeyHeap.resize(relLen);
        relKey = relKeyHeap.data();
    }
    auto& seenFlat = seen_rel_flat_scratch_;
    for (const auto slot : slots) {
        const auto p = state.particleAtSlot(slot);
        if (relPtr != nullptr && relLen == 0) {
            bool foundForP = false;
            enumerateNodeSiteMapsWithSpec(
                node, spec, p, state, std::nullopt,
                [&](const std::uint16_t* smap, std::size_t smap_len) {
                    if (foundForP) return;
                    foundForP = true;
                    out.particles.push_back(p);
                    out.flat_site_maps.insert(out.flat_site_maps.end(), smap, smap + smap_len);
                });
        } else if (relPtr != nullptr) {
            seenFlat.clear();
            enumerateNodeSiteMapsWithSpec(
                node, spec, p, state, std::nullopt,
                [&](const std::uint16_t* smap, std::size_t smap_len) {
                    for (std::size_t ri = 0; ri < relLen; ++ri) {
                        const auto rs = (*relPtr)[ri];
                        relKey[ri] = rs < smap_len ? smap[rs] : rs;
                    }
                    bool dup = false;
                    for (std::size_t off = 0; off < seenFlat.size(); off += relLen) {
                        bool eq = true;
                        for (std::size_t ri = 0; ri < relLen; ++ri) {
                            if (seenFlat[off + ri] != relKey[ri]) { eq = false; break; }
                        }
                        if (eq) { dup = true; break; }
                    }
                    if (!dup) {
                        seenFlat.insert(seenFlat.end(), relKey, relKey + relLen);
                        out.particles.push_back(p);
                        out.flat_site_maps.insert(out.flat_site_maps.end(), smap, smap + smap_len);
                    }
                });
        } else {
            enumerateNodeSiteMapsWithSpec(
                node, spec, p, state, std::nullopt,
                [&](const std::uint16_t* smap, std::size_t smap_len) {
                    out.particles.push_back(p);
                    out.flat_site_maps.insert(out.flat_site_maps.end(), smap, smap + smap_len);
                });
        }
    }
    return true;
}

std::optional<IndependentMatchCount> GenericMatcher::countIndependent(
    const PatternIR& pattern, const GenericGraphState& state,
    const std::vector<std::vector<std::uint16_t>>* relevant_sites) const {
    IndependentMatchCount result;
    if (!countIndependentInto(pattern, state, relevant_sites, result)) return std::nullopt;
    return result;
}

bool GenericMatcher::countIndependentInto(
    const PatternIR& pattern, const GenericGraphState& state,
    const std::vector<std::vector<std::uint16_t>>* relevant_sites,
    IndependentMatchCount& result) const {
    if (!pattern.bonds.empty() || !pattern.aliases.empty() ||
        !pattern.connected_to.empty() || !pattern.species_compartments.empty() ||
        pattern.nodes.empty()) {
        return false;
    }
    for (const auto& constraint : pattern.molecularity) {
        if (constraint.kind != MolecularityKind::DifferentComplex) return false;
    }

    const std::size_t n = pattern.nodes.size();
    const bool has_interchangeable = !pattern.interchangeable.empty();
    std::size_t interchangeable_divisor = 1;
    std::array<std::size_t, 4> copy_from_stack{4, 4, 4, 4};
    std::vector<std::size_t> copy_from_heap;
    std::size_t* copy_from_node = copy_from_stack.data();
    if (n > copy_from_stack.size()) {
        copy_from_heap.assign(n, n);
        copy_from_node = copy_from_heap.data();
    } else {
        for (std::size_t i = 0; i < n; ++i) copy_from_node[i] = n;
    }
    if (has_interchangeable) {
        if (n == 2) {
            if (pattern.interchangeable.size() != 1 ||
                pattern.interchangeable[0].size() != 2) {
                return false;
            }
            const auto a = pattern.interchangeable[0][0];
            const auto b = pattern.interchangeable[0][1];
            if (!((a == 0 && b == 1) || (a == 1 && b == 0))) return false;
            interchangeable_divisor = 2;
        } else if (n == 3) {
            std::array<std::uint8_t, 3> seen{0, 0, 0};
            for (const auto& group : pattern.interchangeable) {
                if (group.size() < 2 || group.size() > n) return false;
                std::size_t rep = n;
                for (const auto idx : group) {
                    if (idx >= n || seen[idx]) return false;
                    seen[idx] = 1;
                    if (rep == n) rep = idx;
                    else copy_from_node[idx] = rep;
                }
                for (std::size_t f = 2; f <= group.size(); ++f) interchangeable_divisor *= f;
            }
        } else {
            return false;
        }
    }

    auto relForNode = [&](std::size_t nodeIdx) -> const std::vector<std::uint16_t>* {
        return (relevant_sites != nullptr && nodeIdx < relevant_sites->size())
            ? &(*relevant_sites)[nodeIdx]
            : nullptr;
    };

    // 1-node independent pattern (handles duplicate sites too!).
    if (n == 1) {
        result.count = 0;
        result.interchangeable_pair = false;
        result.different_complex = false;
        result.same_type_pair = false;
        result.interchangeable_divisor = 1;
        if (result.pools.size() < 1) result.pools.resize(1);
        if (!collectSingleNodeCandidates(pattern, 0, state, relForNode(0), result.pools[0]))
            return false;
        result.count = result.pools[0].particles.size();
        return true;
    }

    // 2-node independent pattern: supports distinct types, same-type pairs,
    // interchangeable identical pairs, duplicate-site molecules, and
    // DifferentComplex molecularity in O(N) time without materializing O(N^2) pairs!
    if (n == 2) {
        result.count = 0;
        result.interchangeable_pair = has_interchangeable;
        result.different_complex = !pattern.molecularity.empty();
        result.same_type_pair = (pattern.nodes[0].molecule_type == pattern.nodes[1].molecule_type);
        result.interchangeable_divisor = has_interchangeable ? 2 : 1;
        if (result.pools.size() < 2) result.pools.resize(2);

        if (!collectSingleNodeCandidates(pattern, 0, state, relForNode(0), result.pools[0]))
            return false;
        if (result.pools[0].particles.empty()) {
            result.count = 0;
            return true;
        }
        if (has_interchangeable) {
            result.pools[1] = result.pools[0];
        } else {
            if (!collectSingleNodeCandidates(pattern, 1, state, relForNode(1), result.pools[1]))
                return false;
            if (result.pools[1].particles.empty()) {
                result.count = 0;
                return true;
            }
        }

        // If the model has compartments, bail out to the general path whenever
        // candidates span more than one compartment so compartment adjacency and
        // per-match volume scaling are handled with full fidelity.
        if (!model_->compartments.empty()) {
            const CompartmentId refComp = state.compartmentAtSlot(result.pools[0].particles.front().index);
            for (const auto p : result.pools[0].particles) {
                if (state.compartmentAtSlot(p.index) != refComp) return false;
            }
            if (!has_interchangeable) {
                for (const auto p : result.pools[1].particles) {
                    if (state.compartmentAtSlot(p.index) != refComp) return false;
                }
            }
        }

        const std::size_t c0 = result.pools[0].particles.size();
        const std::size_t c1 = result.pools[1].particles.size();
        if (c0 != 0 && c1 > std::numeric_limits<std::size_t>::max() / c0) {
            return false;
        }
        std::size_t invalid_pairs = 0;
        if (result.different_complex || result.same_type_pair) {
            const std::size_t cap = state.capacity();
            if (freq_stamp_.size() < cap) {
                freq_stamp_.resize(cap, 0);
                freq_count_.resize(cap, 0);
            }
            if (++freq_epoch_ == 0) {
                std::fill(freq_stamp_.begin(), freq_stamp_.end(), 0);
                freq_epoch_ = 1;
            }
            const std::uint32_t ep = freq_epoch_;
            const bool use_complex = result.different_complex;
            const bool skip_unbound = use_complex && !result.same_type_pair;

            if (has_interchangeable) {
                auto& touched = freq_touched_scratch_;
                touched.clear();
                for (const auto p : result.pools[0].particles) {
                    const std::uint32_t k = use_complex ? state.complexIdAtSlot(p.index) : p.index;
                    if (freq_stamp_[k] != ep) {
                        freq_stamp_[k] = ep;
                        freq_count_[k] = 1;
                        touched.push_back(k);
                    } else {
                        ++freq_count_[k];
                    }
                }
                for (const auto k : touched) {
                    const std::size_t f = freq_count_[k];
                    invalid_pairs += f * f;
                }
            } else {
                const auto& build_vec = (c1 < c0) ? result.pools[1].particles : result.pools[0].particles;
                const auto& probe_vec = (c1 < c0) ? result.pools[0].particles : result.pools[1].particles;
                std::size_t stamped = 0;
                for (const auto p : build_vec) {
                    if (skip_unbound && !state.anySiteBoundAtSlot(p.index)) continue;
                    const std::uint32_t k = use_complex ? state.complexIdAtSlot(p.index) : p.index;
                    if (freq_stamp_[k] != ep) {
                        freq_stamp_[k] = ep;
                        freq_count_[k] = 1;
                    } else {
                        ++freq_count_[k];
                    }
                    ++stamped;
                }
                if (stamped > 0) {
                    for (const auto p : probe_vec) {
                        if (skip_unbound && !state.anySiteBoundAtSlot(p.index)) continue;
                        const std::uint32_t k = use_complex ? state.complexIdAtSlot(p.index) : p.index;
                        if (freq_stamp_[k] == ep) invalid_pairs += freq_count_[k];
                    }
                }
            }
        }
        const std::size_t ordered = (c0 * c1 >= invalid_pairs) ? (c0 * c1 - invalid_pairs) : 0;
        result.count = has_interchangeable ? (ordered / 2) : ordered;
        return true;
    }

    // 3-node independent pattern (A02-10 / BUG-A20-04): exact O(N) inclusion-exclusion
    // for pairwise DifferentComplex or same-type 3-body rules (including A+A+A, A+A+B,
    // and duplicate-site trimolecular rules) without materializing O(N^3) triples.
    if (n == 3) {
        auto hasDiffPair = [&](std::size_t a, std::size_t b) -> bool {
            for (const auto& mc : pattern.molecularity) {
                if (mc.kind == MolecularityKind::DifferentComplex &&
                    ((mc.left == a && mc.right == b) || (mc.left == b && mc.right == a))) {
                    return true;
                }
            }
            return false;
        };
        const bool allPairwiseDiff =
            hasDiffPair(0, 1) && hasDiffPair(0, 2) && hasDiffPair(1, 2);
        const bool anySameType =
            (pattern.nodes[0].molecule_type == pattern.nodes[1].molecule_type) ||
            (pattern.nodes[0].molecule_type == pattern.nodes[2].molecule_type) ||
            (pattern.nodes[1].molecule_type == pattern.nodes[2].molecule_type);
        const bool allSameType =
            (pattern.nodes[0].molecule_type == pattern.nodes[1].molecule_type) &&
            (pattern.nodes[0].molecule_type == pattern.nodes[2].molecule_type);
        const bool canUse3WayIE =
            allPairwiseDiff || (pattern.molecularity.empty() && (!anySameType || allSameType));
        if (canUse3WayIE) {
            result.count = 0;
            result.interchangeable_pair = false;
            result.different_complex = allPairwiseDiff;
            result.same_type_pair = anySameType;
            result.interchangeable_divisor = interchangeable_divisor;
            if (result.pools.size() < 3) result.pools.resize(3);

            for (std::size_t i = 0; i < 3; ++i) {
                if (copy_from_node[i] < i) {
                    result.pools[i] = result.pools[copy_from_node[i]];
                } else {
                    if (!collectSingleNodeCandidates(pattern, i, state, relForNode(i), result.pools[i]))
                        return false;
                }
                if (result.pools[i].particles.empty()) {
                    result.count = 0;
                    return true;
                }
            }
            if (!model_->compartments.empty()) {
                const CompartmentId refComp = state.compartmentAtSlot(result.pools[0].particles.front().index);
                for (std::size_t i = 0; i < 3; ++i) {
                    for (const auto p : result.pools[i].particles) {
                        if (state.compartmentAtSlot(p.index) != refComp) return false;
                    }
                }
            }

            const std::size_t count0 = result.pools[0].particles.size();
            const std::size_t count1 = result.pools[1].particles.size();
            const std::size_t count2 = result.pools[2].particles.size();
            if (!detail::ternaryMatchCountFits(count0, count1, count2)) {
                return false;
            }
            const auto n0 = static_cast<TernaryMatchCount>(count0);
            const auto n1 = static_cast<TernaryMatchCount>(count1);
            const auto n2 = static_cast<TernaryMatchCount>(count2);
            TernaryMatchCount ordered = 0;
            if (!allPairwiseDiff && !anySameType) {
                ordered = n0 * n1 * n2;
            } else {
                const bool use_complex = allPairwiseDiff;
                std::unordered_map<std::uint32_t, std::array<std::size_t, 3>> freq;
                freq.reserve(std::max({count0, count1, count2}));
                for (std::size_t i = 0; i < 3; ++i) {
                    for (const auto p : result.pools[i].particles) {
                        const std::uint32_t k = use_complex ? state.complexIdAtSlot(p.index) : p.index;
                        ++freq[k][i];
                    }
                }
                TernaryMatchCount sum01 = 0, sum02 = 0, sum12 = 0, sum012 = 0;
                for (const auto& [_, f] : freq) {
                    const auto f0 = static_cast<TernaryMatchCount>(f[0]);
                    const auto f1 = static_cast<TernaryMatchCount>(f[1]);
                    const auto f2 = static_cast<TernaryMatchCount>(f[2]);
                    sum01 += f0 * f1;
                    sum02 += f0 * f2;
                    sum12 += f1 * f2;
                    sum012 += f0 * f1 * f2;
                }
                const TernaryMatchCount pos = n0 * n1 * n2 + 2 * sum012;
                const TernaryMatchCount neg = n2 * sum01 + n1 * sum02 + n0 * sum12;
                ordered = (pos >= neg) ? (pos - neg) : 0;
            }
            const TernaryMatchCount finalCount = ordered / static_cast<TernaryMatchCount>(interchangeable_divisor);
            if (finalCount > static_cast<TernaryMatchCount>(std::numeric_limits<std::size_t>::max())) {
                return false;
            }
            result.count = static_cast<std::size_t>(finalCount);
            return true;
        }
    }

    // 4+ node independent patterns: require distinct molecule types and isolated
    // particles when DifferentComplex molecularity is present.
    std::set<TypeId> types;
    for (const auto& node : pattern.nodes)
        if (!types.insert(node.molecule_type).second) return false;

    if (!model_->compartments.empty()) return false;

    result.count = 0;
    result.interchangeable_pair = false;
    result.different_complex = !pattern.molecularity.empty();
    result.same_type_pair = false;
    result.interchangeable_divisor = 1;
    if (result.pools.size() < n) result.pools.resize(n);
    std::size_t product = 1;
    for (std::size_t i = 0; i < n; ++i) {
        if (!collectSingleNodeCandidates(pattern, i, state, relForNode(i), result.pools[i]))
            return false;
        if (!pattern.molecularity.empty()) {
            for (const auto p : result.pools[i].particles) {
                if (state.anySiteBoundAtSlot(p.index)) return false;
            }
        }
        const std::size_t candidate_count = result.pools[i].particles.size();
        if (candidate_count == 0) {
            result.count = 0;
            return true;
        }
        if (candidate_count > std::numeric_limits<std::size_t>::max() / product)
            return false;
        product *= candidate_count;
    }
    result.count = product;
    return true;
}

std::size_t GenericMatcher::countMatches(const PatternIR& pattern,
                                         const GenericGraphState& state) const {
    if (pattern.nodes.size() == 1 && pattern.bonds.empty() && pattern.aliases.empty() &&
        pattern.connected_to.empty() && pattern.species_compartments.empty() &&
        pattern.molecularity.empty() && pattern.interchangeable.empty()) {
        const auto& node = pattern.nodes[0];
        const auto* type = lookupType(node.molecule_type);
        if (!type) return 0;
        const auto& slots = state.liveSlotsOfType(node.molecule_type);
        if (!hasDuplicateSiteNames(node.molecule_type)) {
            if (!node.compartment.has_value() && node.constraints.empty()) {
                return slots.size();
            }
            std::size_t total = 0;
            for (const auto slot : slots) {
                if (nodeMatchesSlotKnownType(node, slot, state)) ++total;
            }
            return total;
        }
        const NodeSiteSpec spec = buildNodeSiteSpec(pattern, 0, *type);
        std::size_t total = 0;
        for (const auto slot : slots) {
            const auto p = state.particleAtSlot(slot);
            enumerateNodeSiteMapsWithSpec(
                node, spec, p, state, std::nullopt,
                [&](const std::uint16_t*, std::size_t) { ++total; });
        }
        return total;
    }
    if (pattern.bonds.empty() && pattern.nodes.size() >= 2) {
        if (const auto independent = countIndependent(pattern, state)) {
            return independent->count;
        }
        // O(N) fast path for 2-node 0-bond SameComplex patterns (e.g. Dimers egfr().egfr()).
        if (pattern.nodes.size() == 2 && pattern.aliases.empty() &&
            pattern.connected_to.empty() && pattern.species_compartments.empty() &&
            !pattern.molecularity.empty()) {
            bool allSame = true;
            for (const auto& mc : pattern.molecularity) {
                if (mc.kind != MolecularityKind::SameComplex) { allSame = false; break; }
            }
            bool interOk = pattern.interchangeable.empty();
            bool isInter = false;
            if (!interOk && pattern.interchangeable.size() == 1 &&
                pattern.interchangeable[0].size() == 2) {
                const auto a = pattern.interchangeable[0][0];
                const auto b = pattern.interchangeable[0][1];
                if ((a == 0 && b == 1) || (a == 1 && b == 0)) {
                    interOk = true;
                    isInter = true;
                }
            }
            const auto& n0 = pattern.nodes[0];
            const auto& n1 = pattern.nodes[1];
            if (allSame && interOk &&
                !hasDuplicateSiteNames(n0.molecule_type) &&
                !hasDuplicateSiteNames(n1.molecule_type) &&
                lookupType(n0.molecule_type) && lookupType(n1.molecule_type)) {
                if (state.hasNoBonds()) return 0;
                const auto& s0 = state.liveSlotsOfType(n0.molecule_type);
                const auto& s1 = state.liveSlotsOfType(n1.molecule_type);
                if (s0.empty() || s1.empty()) return 0;
                state.ensureComplexTrackingReady();
                const std::size_t cap = std::max(state.capacity(), state.complexIdCapacity());
                if (freq_stamp_.size() < cap) {
                    freq_stamp_.resize(cap, 0);
                    freq_count_.resize(cap, 0);
                }
                if (++freq_epoch_ == 0) {
                    std::fill(freq_stamp_.begin(), freq_stamp_.end(), 0);
                    freq_epoch_ = 1;
                }
                const std::uint32_t ep = freq_epoch_;
                std::size_t total = 0;
                if (n0.molecule_type != n1.molecule_type) {
                    const bool s0Smaller = (s0.size() <= s1.size());
                    const auto& buildSlots = s0Smaller ? s0 : s1;
                    const auto& probeSlots = s0Smaller ? s1 : s0;
                    const auto& buildNode = s0Smaller ? n0 : n1;
                    const auto& probeNode = s0Smaller ? n1 : n0;
                    for (const auto slot : buildSlots) {
                        if (!state.anySiteBoundAtSlot(slot)) continue;
                        if (!nodeMatchesSlotKnownType(buildNode, slot, state)) continue;
                        const std::uint32_t cid = state.complexIdAtSlot(slot);
                        if (freq_stamp_[cid] != ep) {
                            freq_stamp_[cid] = ep;
                            freq_count_[cid] = 1;
                        } else {
                            ++freq_count_[cid];
                        }
                    }
                    for (const auto slot : probeSlots) {
                        if (!state.anySiteBoundAtSlot(slot)) continue;
                        if (!nodeMatchesSlotKnownType(probeNode, slot, state)) continue;
                        const std::uint32_t cid = state.complexIdAtSlot(slot);
                        if (freq_stamp_[cid] == ep) total += freq_count_[cid];
                    }
                    return total;
                }
                // Same-type pair: pack (c0 << 32) | c1 per complex in a single pass.
                if (isInter) {
                    // Interchangeable nodes may still have identical or distinct constraints;
                    // for identical constraints (standard BNGL), ordered pairs / 2 is exact.
                    const bool sameNode =
                        n0.compartment == n1.compartment &&
                        n0.constraints.size() == n1.constraints.size() &&
                        std::equal(n0.constraints.begin(), n0.constraints.end(),
                                   n1.constraints.begin(),
                                   [](const auto& a, const auto& b) {
                                       return a.kind == b.kind && a.site == b.site &&
                                              a.state == b.state && a.states == b.states;
                                   });
                    if (sameNode) {
                        for (const auto slot : s0) {
                            if (!state.anySiteBoundAtSlot(slot)) continue;
                            if (!nodeMatchesSlotKnownType(n0, slot, state)) continue;
                            const std::uint32_t cid = state.complexIdAtSlot(slot);
                            if (freq_stamp_[cid] != ep) {
                                freq_stamp_[cid] = ep;
                                freq_count_[cid] = 1;
                            } else {
                                total += freq_count_[cid];
                                ++freq_count_[cid];
                            }
                        }
                        return total;
                    }
                } else {
                    for (const auto slot : s0) {
                        if (!state.anySiteBoundAtSlot(slot)) continue;
                        const bool m0 = nodeMatchesSlotKnownType(n0, slot, state);
                        const bool m1 = nodeMatchesSlotKnownType(n1, slot, state);
                        if (!m0 && !m1) continue;
                        const std::uint32_t cid = state.complexIdAtSlot(slot);
                        std::size_t packed = 0;
                        if (freq_stamp_[cid] != ep) {
                            freq_stamp_[cid] = ep;
                        } else {
                            packed = freq_count_[cid];
                            if (m0) total += (packed & 0xFFFFFFFFu);
                            if (m1) total += (packed >> 32);
                        }
                        freq_count_[cid] = packed + (m0 ? (std::size_t{1} << 32) : 0) + (m1 ? 1u : 0);
                    }
                    return total;
                }
            }
        }
    }
    // Zero-alloc O(N) fast path for 2-node 1-bond patterns (mirrors countAndSampleSimpleBond).
    if (pattern.nodes.size() == 2 && pattern.bonds.size() == 1 &&
        pattern.aliases.empty() && pattern.connected_to.empty() &&
        pattern.species_compartments.empty() && pattern.interchangeable.empty()) {
        bool allSame = true;
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) { allSame = false; break; }
        }
        const auto& bond = pattern.bonds.front();
        if (allSame && bond.first != bond.second) {
            const auto* type0 = lookupType(pattern.nodes[0].molecule_type);
            const auto* type1 = lookupType(pattern.nodes[1].molecule_type);
            if (type0 && type1) {
                if (state.hasNoBonds()) return 0;
                const bool dup0 = hasDuplicateSiteNames(pattern.nodes[0].molecule_type);
                const bool dup1 = hasDuplicateSiteNames(pattern.nodes[1].molecule_type);
                bool simpleOk = true;
                NodeSiteSpec spec0, spec1;
                if (dup0) {
                    spec0 = buildNodeSiteSpec(pattern, 0, *type0);
                    if (spec0.mentioned.size() > 1) simpleOk = false;
                }
                if (simpleOk && dup1) {
                    spec1 = buildNodeSiteSpec(pattern, 1, *type1);
                    if (spec1.mentioned.size() > 1) simpleOk = false;
                }
                if (simpleOk) {
                    const std::size_t sz0 = state.liveSlotsOfType(pattern.nodes[0].molecule_type).size();
                    const std::size_t sz1 = state.liveSlotsOfType(pattern.nodes[1].molecule_type).size();
                    if (sz0 == 0 || sz1 == 0) return 0;
                    const std::size_t aNode = (sz1 < sz0) ? 1 : 0;
                    const std::size_t bNode = 1 - aNode;
                    const std::uint16_t aPatSite = static_cast<std::uint16_t>(
                        (bond.first == aNode) ? bond.first_site : bond.second_site);
                    const std::uint16_t bPatSite = static_cast<std::uint16_t>(
                        (bond.first == aNode) ? bond.second_site : bond.first_site);
                    const auto& nodeA = pattern.nodes[aNode];
                    const auto& nodeB = pattern.nodes[bNode];
                    const bool dupA = (aNode == 0) ? dup0 : dup1;
                    const bool dupB = (bNode == 0) ? dup0 : dup1;
                    const NodeSiteSpec& specA = (aNode == 0) ? spec0 : spec1;
                    const NodeSiteSpec& specB = (bNode == 0) ? spec0 : spec1;
                    const auto& slotsA = state.liveSlotsOfType(nodeA.molecule_type);
                    std::array<std::uint16_t, 1> singleA{aPatSite};
                    const std::uint16_t* aSitesData = dupA ? specA.same_name_sites[aPatSite].data() : singleA.data();
                    const std::size_t aSitesLen = dupA ? specA.same_name_sites[aPatSite].size() : 1;
                    const bool hasCompA = nodeA.compartment.has_value();
                    const CompartmentId reqCompA = hasCompA ? *nodeA.compartment : 0;
                    const bool hasCompB = nodeB.compartment.has_value();
                    const CompartmentId reqCompB = hasCompB ? *nodeB.compartment : 0;
                    std::size_t count = 0;
                    for (const auto slot : slotsA) {
                        if (!state.anySiteBoundAtSlot(slot)) continue;
                        if (hasCompA && state.compartmentAtSlot(slot) != reqCompA) continue;
                        if (!dupA && !nodeMatchesSlotKnownType(nodeA, slot, state)) continue;
                        const std::size_t baseA = state.slotBase(slot);
                        for (std::size_t ai = 0; ai < aSitesLen; ++ai) {
                            const std::uint16_t sA = aSitesData[ai];
                            const auto bi = state.bondAtOffset(baseA + sA);
                            if (!bi.particle.valid() || bi.particle.index == slot) continue;
                            const auto pB = bi.particle;
                            if (!state.alive(pB) || state.typeAtSlot(pB.index) != nodeB.molecule_type) continue;
                            if (hasCompB && state.compartmentAtSlot(pB.index) != reqCompB) continue;
                            if (dupA && !concreteSiteSatisfiesAtOffset(nodeA, specA, aPatSite, sA, baseA, state)) continue;
                            const std::uint16_t sB = bi.site;
                            if (!dupB) {
                                if (sB != bPatSite) continue;
                                if (!nodeMatchesSlotKnownType(nodeB, pB.index, state)) continue;
                            } else {
                                const auto& allowedB = specB.same_name_sites[bPatSite];
                                if (std::find(allowedB.begin(), allowedB.end(), sB) == allowedB.end()) continue;
                                if (!concreteSiteSatisfiesAtOffset(nodeB, specB, bPatSite, sB,
                                                                   state.slotBase(pB.index), state)) continue;
                            }
                            ++count;
                        }
                    }
                    return count;
                }
            }
        }
    }
    // Zero-alloc O(min-pop) spanning-tree counter for non-dup k-node connected bond patterns (3 <= k <= 16).
    if (pattern.nodes.size() >= 3 && pattern.nodes.size() <= 16 &&
        !pattern.bonds.empty() && pattern.aliases.empty() &&
        pattern.connected_to.empty() && pattern.species_compartments.empty() &&
        pattern.interchangeable.empty()) {
        bool ok = true;
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) { ok = false; break; }
        }
        const std::size_t n = pattern.nodes.size();
        for (std::size_t u = 0; u < n && ok; ++u) {
            const TypeId tid = pattern.nodes[u].molecule_type;
            if (!lookupType(tid) || hasDuplicateSiteNames(tid)) ok = false;
        }
        if (ok) {
            if (state.hasNoBonds()) return 0;
            // Pick anchor with smallest live population.
            std::size_t anchor = 0;
            std::size_t bestPop = state.liveSlotsOfType(pattern.nodes[0].molecule_type).size();
            for (std::size_t u = 1; u < n; ++u) {
                const std::size_t pop = state.liveSlotsOfType(pattern.nodes[u].molecule_type).size();
                if (pop < bestPop) { bestPop = pop; anchor = u; }
            }
            if (bestPop == 0) return 0;

            struct Step { std::uint16_t node; std::uint16_t parent; std::uint16_t pSite; std::uint16_t mSite; };
            struct ExBond { std::uint16_t a; std::uint16_t sa; std::uint16_t b; std::uint16_t sb; };
            std::array<Step, 16> plan{};
            std::array<std::uint8_t, 16> inPlan{};
            std::array<std::uint16_t, 16> depthOf{};
            std::size_t planLen = 0;
            inPlan[anchor] = 1;
            depthOf[anchor] = 0;
            plan[planLen++] = {static_cast<std::uint16_t>(anchor), 0, 0, 0};
            for (std::size_t head = 0; head < planLen; ++head) {
                const std::uint16_t cur = plan[head].node;
                for (const auto& b : pattern.bonds) {
                    if (b.first == b.second) continue;
                    std::uint16_t nb = 0, pS = 0, mS = 0;
                    if (b.first == cur) {
                        nb = static_cast<std::uint16_t>(b.second);
                        pS = static_cast<std::uint16_t>(b.first_site);
                        mS = static_cast<std::uint16_t>(b.second_site);
                    } else if (b.second == cur) {
                        nb = static_cast<std::uint16_t>(b.first);
                        pS = static_cast<std::uint16_t>(b.second_site);
                        mS = static_cast<std::uint16_t>(b.first_site);
                    } else {
                        continue;
                    }
                    if (!inPlan[nb]) {
                        inPlan[nb] = 1;
                        depthOf[nb] = static_cast<std::uint16_t>(planLen);
                        plan[planLen++] = {nb, cur, pS, mS};
                    }
                }
            }
            if (planLen == n) {
                std::vector<ExBond> extraBonds;
                for (const auto& b : pattern.bonds) {
                    const std::uint16_t deeper = std::max(depthOf[b.first], depthOf[b.second]);
                    bool isTree = false;
                    if (deeper > 0 && b.first != b.second) {
                        const auto& st = plan[deeper];
                        if ((st.node == b.first && st.parent == b.second &&
                             st.mSite == b.first_site && st.pSite == b.second_site) ||
                            (st.node == b.second && st.parent == b.first &&
                             st.mSite == b.second_site && st.pSite == b.first_site)) {
                            isTree = true;
                        }
                    }
                    if (!isTree) {
                        extraBonds.push_back({static_cast<std::uint16_t>(b.first),
                                              static_cast<std::uint16_t>(b.first_site),
                                              static_cast<std::uint16_t>(b.second),
                                              static_cast<std::uint16_t>(b.second_site)});
                    }
                }
                const auto& anchorNode = pattern.nodes[anchor];
                const auto& anchorSlots = state.liveSlotsOfType(anchorNode.molecule_type);
                std::size_t count = 0;
                ParticleId assign[16];
                for (const auto slot : anchorSlots) {
                    if (!state.anySiteBoundAtSlot(slot)) continue;
                    if (!nodeMatchesSlotKnownType(anchorNode, slot, state)) continue;
                    assign[anchor] = state.particleAtSlot(slot);
                    bool matched = true;
                    for (std::size_t d = 1; d < n; ++d) {
                        const auto& st = plan[d];
                        const auto bi = state.bondAtSlot(assign[st.parent].index, st.pSite);
                        if (!bi.particle.valid() || bi.site != st.mSite || !state.alive(bi.particle)) {
                            matched = false;
                            break;
                        }
                        if (state.typeAtSlot(bi.particle.index) != pattern.nodes[st.node].molecule_type) {
                            matched = false;
                            break;
                        }
                        for (std::size_t prev = 0; prev < d; ++prev) {
                            if (assign[plan[prev].node] == bi.particle) {
                                matched = false;
                                break;
                            }
                        }
                        if (!matched || !nodeMatchesSlotKnownType(pattern.nodes[st.node], bi.particle.index, state)) {
                            matched = false;
                            break;
                        }
                        assign[st.node] = bi.particle;
                    }
                    if (!matched) continue;
                    for (const auto& eb : extraBonds) {
                        const auto bi = state.bondAtSlot(assign[eb.a].index, eb.sa);
                        if (bi.particle != assign[eb.b] || bi.site != eb.sb) {
                            matched = false;
                            break;
                        }
                    }
                    if (matched) ++count;
                }
                return count;
            }
        }
    }
    if (pattern.interchangeable.empty()) {
        std::size_t count = 0;
        enumerateCore(pattern, *model_, state, nullptr, false, &count, &types_by_id_, &type_has_dup_sites_);
        return count;
    }
    return enumerateCore(pattern, *model_, state, nullptr, false, nullptr, &types_by_id_, &type_has_dup_sites_).size();
}

std::optional<std::pair<std::size_t, Embedding>> GenericMatcher::countAndSampleSimpleBond(
    const PatternIR& pattern, const GenericGraphState& state, double u01) const {
    if (pattern.nodes.size() != 2 || pattern.bonds.size() != 1 ||
        !pattern.aliases.empty() || !pattern.connected_to.empty() ||
        !pattern.species_compartments.empty() || !pattern.interchangeable.empty()) {
        return std::nullopt;
    }
    for (const auto& mc : pattern.molecularity) {
        if (mc.kind != MolecularityKind::SameComplex) return std::nullopt;
    }
    const auto& bond = pattern.bonds.front();
    if (bond.first == bond.second) return std::nullopt;

    const auto* type0 = lookupType(pattern.nodes[0].molecule_type);
    const auto* type1 = lookupType(pattern.nodes[1].molecule_type);
    if (!type0 || !type1) return std::nullopt;

    const bool dup0 = hasDuplicateSiteNames(pattern.nodes[0].molecule_type);
    const bool dup1 = hasDuplicateSiteNames(pattern.nodes[1].molecule_type);
    NodeSiteSpec spec0;
    NodeSiteSpec spec1;
    if (dup0) {
        spec0 = buildNodeSiteSpec(pattern, 0, *type0);
        if (spec0.mentioned.size() > 1) return std::nullopt;
    }
    if (dup1) {
        spec1 = buildNodeSiteSpec(pattern, 1, *type1);
        if (spec1.mentioned.size() > 1) return std::nullopt;
    }

    const std::size_t sz0 = state.liveSlotsOfType(pattern.nodes[0].molecule_type).size();
    const std::size_t sz1 = state.liveSlotsOfType(pattern.nodes[1].molecule_type).size();
    const std::size_t aNode = (sz1 < sz0) ? 1 : 0;
    const std::size_t bNode = 1 - aNode;

    const std::uint16_t aPatSite = static_cast<std::uint16_t>(
        (bond.first == aNode) ? bond.first_site : bond.second_site);
    const std::uint16_t bPatSite = static_cast<std::uint16_t>(
        (bond.first == aNode) ? bond.second_site : bond.first_site);
    const auto& nodeA = pattern.nodes[aNode];
    const auto& nodeB = pattern.nodes[bNode];
    const bool dupA = (aNode == 0) ? dup0 : dup1;
    const bool dupB = (bNode == 0) ? dup0 : dup1;
    const NodeSiteSpec& specA = (aNode == 0) ? spec0 : spec1;
    const NodeSiteSpec& specB = (bNode == 0) ? spec0 : spec1;
    const auto& slotsA = state.liveSlotsOfType(nodeA.molecule_type);

    auto& hits = bond_hits_scratch_;
    hits.clear();

    std::array<std::uint16_t, 1> singleA{aPatSite};
    const std::uint16_t* aSitesData = dupA ? specA.same_name_sites[aPatSite].data() : singleA.data();
    const std::size_t aSitesLen = dupA ? specA.same_name_sites[aPatSite].size() : 1;

    const bool hasCompA = nodeA.compartment.has_value();
    const CompartmentId reqCompA = hasCompA ? *nodeA.compartment : 0;
    const bool hasCompB = nodeB.compartment.has_value();
    const CompartmentId reqCompB = hasCompB ? *nodeB.compartment : 0;

    for (const auto slot : slotsA) {
        if (!state.anySiteBoundAtSlot(slot)) continue;
        if (hasCompA && state.compartmentAtSlot(slot) != reqCompA) continue;
        if (!dupA && !nodeMatchesSlotKnownType(nodeA, slot, state)) continue;
        const std::size_t baseA = state.slotBase(slot);
        const auto pA = state.particleAtSlot(slot);

        for (std::size_t ai = 0; ai < aSitesLen; ++ai) {
            const std::uint16_t sA = aSitesData[ai];
            const auto bi = state.bondAtOffset(baseA + sA);
            if (!bi.particle.valid() || bi.particle == pA) continue;
            const auto pB = bi.particle;
            if (!state.alive(pB) || state.typeAtSlot(pB.index) != nodeB.molecule_type) continue;
            if (hasCompB && state.compartmentAtSlot(pB.index) != reqCompB) continue;
            if (dupA && !concreteSiteSatisfiesAtOffset(nodeA, specA, aPatSite, sA, baseA, state)) continue;
            const std::uint16_t sB = bi.site;
            if (!dupB) {
                if (sB != bPatSite) continue;
                if (!nodeMatchesSlotKnownType(nodeB, pB.index, state)) continue;
            } else {
                const auto& allowedB = specB.same_name_sites[bPatSite];
                if (std::find(allowedB.begin(), allowedB.end(), sB) == allowedB.end()) continue;
                if (!concreteSiteSatisfiesAtOffset(nodeB, specB, bPatSite, sB,
                                                   state.slotBase(pB.index), state)) continue;
            }
            hits.push_back({pA, pB, sA, sB});
        }
    }

    const std::size_t count = hits.size();
    if (count == 0) {
        return std::make_pair(std::size_t{0}, Embedding{});
    }
    std::size_t pick = 0;
    if (!(u01 >= 0.0)) {
        pick = 0;
    } else if (!(u01 < 1.0)) {
        pick = count - 1;
    } else {
        pick = static_cast<std::size_t>(u01 * static_cast<double>(count));
        if (pick >= count) pick = count - 1;
    }
    const auto& chosen = hits[pick];

    std::vector<ParticleId> particles(2);
    std::vector<TypeId> types(2);
    particles[aNode] = chosen.pA;
    particles[bNode] = chosen.pB;
    types[aNode] = nodeA.molecule_type;
    types[bNode] = nodeB.molecule_type;

    if (dup0 || dup1) {
        std::vector<std::vector<std::uint16_t>> smaps(2);
        smaps[0].resize(type0->sites.size());
        std::iota(smaps[0].begin(), smaps[0].end(), static_cast<std::uint16_t>(0));
        smaps[1].resize(type1->sites.size());
        std::iota(smaps[1].begin(), smaps[1].end(), static_cast<std::uint16_t>(0));
        if (dupA) smaps[aNode][aPatSite] = chosen.sA;
        if (dupB) smaps[bNode][bPatSite] = chosen.sB;
        return std::make_pair(count, Embedding(std::move(particles), std::move(types), std::move(smaps)));
    }
    return std::make_pair(count, Embedding(std::move(particles), std::move(types)));
}

std::vector<Embedding> GenericMatcher::enumerate(const PatternIR& pattern,
                                                 const GenericGraphState& state,
                                                 MatchMode mode) const {
    (void)mode;
    return enumerateCore(pattern, *model_, state, nullptr, false, nullptr, &types_by_id_, &type_has_dup_sites_);
}

std::vector<Embedding> GenericMatcher::enumerateInParticles(
    const PatternIR& pattern,
    const GenericGraphState& state,
    const std::vector<ParticleId>& allowed_particles) const {
    return enumerateCore(pattern, *model_, state, &allowed_particles, false, nullptr, &types_by_id_, &type_has_dup_sites_);
}

bool GenericMatcher::hasMatchInParticles(
    const PatternIR& pattern,
    const GenericGraphState& state,
    const std::vector<ParticleId>& allowed_particles) const {
    return !enumerateCore(pattern, *model_, state, &allowed_particles, true, nullptr, &types_by_id_, &type_has_dup_sites_).empty();
}

std::vector<Embedding> GenericMatcher::canonicalEmbeddings(const PatternIR& pattern,
                                                           const GenericGraphState& state) const {
    return canonicalize(enumerate(pattern, state, MatchMode::CompiledPlan));
}

std::vector<Embedding> GenericMatcher::canonicalize(const std::vector<Embedding>& embeddings) const {
    std::vector<Embedding> canonical = embeddings;
    std::sort(canonical.begin(), canonical.end(), embeddingLess);
    canonical.erase(std::unique(canonical.begin(), canonical.end(), embeddingEqual), canonical.end());
    return canonical;
}

std::size_t GenericMatcher::embeddingMultiplicity(const PatternIR& pattern,
                                                  const GenericGraphState& state) const {
    return enumerate(pattern, state).size();
}

} // namespace nfnext
