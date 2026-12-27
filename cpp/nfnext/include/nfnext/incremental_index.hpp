#pragma once

#include "nfnext/generic_matcher.hpp"
#include "nfnext/generic_state.hpp"
#include "nfnext/nfir.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace nfnext {

namespace detail {
inline unsigned ctz64(std::uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<unsigned>(idx);
#else
    unsigned n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}
} // namespace detail

// O(1)-per-event incremental candidate and simple-bond match index driven by
// GenericGraphState dirty-slot tracking. Preserves exact match sets and counts
// while avoiding O(N) full-state rescans on every SSA event.
class IncrementalRuleIndex {
public:
    static constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
    static constexpr TypeId kNoType = std::numeric_limits<TypeId>::max();

    struct CompactConstraint {
        std::uint16_t site{0};
        std::uint8_t kind{0}; // 0=State, 1=Free, 2=Bound, 3=StateSet
        std::uint8_t fallback_idx{0};
        std::int32_t state{0};
    };

    struct CompactNodeMatcher {
        std::array<CompactConstraint, 4> inline_c{};
        std::uint8_t count{0};
        bool overflow{false};
        bool has_comp{false};
        CompartmentId req_comp{0};

        void init(const PatternIR::Node& node) {
            has_comp = node.compartment.has_value();
            req_comp = has_comp ? *node.compartment : 0;
            if (node.constraints.size() > inline_c.size()) {
                overflow = true;
                count = 0;
                return;
            }
            overflow = false;
            count = static_cast<std::uint8_t>(node.constraints.size());
            for (std::size_t i = 0; i < node.constraints.size(); ++i) {
                const auto& c = node.constraints[i];
                CompactConstraint cc{};
                cc.site = static_cast<std::uint16_t>(c.site);
                cc.fallback_idx = static_cast<std::uint8_t>(i);
                cc.state = c.state;
                switch (c.kind) {
                    case PatternIR::SiteConstraintKind::State: cc.kind = 0; break;
                    case PatternIR::SiteConstraintKind::Free: cc.kind = 1; break;
                    case PatternIR::SiteConstraintKind::Bound: cc.kind = 2; break;
                    case PatternIR::SiteConstraintKind::StateSet: cc.kind = 3; break;
                }
                inline_c[i] = cc;
            }
        }
    };

    struct NodeSpec {
        std::uint16_t total_sites{0};
        std::vector<std::uint16_t> mentioned;
        std::vector<std::vector<std::size_t>> constraints_by_site;
        std::vector<std::vector<std::uint16_t>> same_name_sites;
        std::vector<std::uint64_t> same_name_mask;
    };

    // Flat intrusive slot-keyed pool supporting multiple entries per slot
    // (duplicate-site molecules) with O(1) swap-remove and zero per-slot allocs.
    struct IntrusiveSlotPool {
        std::vector<ParticleId> particles;
        std::vector<std::uint16_t> concrete_sites;
        std::vector<std::uint16_t> flat_site_maps;
        std::uint16_t site_map_stride{0};
        std::uint16_t single_mentioned_site{0xFFFFu};

        std::vector<std::uint32_t> slot_head;
        std::vector<std::uint16_t> slot_count;
        std::vector<std::uint32_t> entry_slot;
        std::vector<std::uint32_t> entry_prev;
        std::vector<std::uint32_t> entry_next;

        std::size_t size() const noexcept { return particles.size(); }
        bool empty() const noexcept { return particles.empty(); }
        bool hasFlatSiteMaps() const noexcept { return site_map_stride != 0 && !flat_site_maps.empty(); }
        std::uint16_t countForSlot(std::uint32_t slot) const noexcept {
            return (slot < slot_count.size()) ? slot_count[slot] : 0;
        }

        void ensureSlotCapacity(std::size_t cap) {
            if (slot_head.size() < cap) {
                slot_head.resize(cap, kNone);
                slot_count.resize(cap, 0);
            }
        }

        void removeEntryAt(std::uint32_t idx) {
            const std::uint32_t s_idx = entry_slot[idx];
            if (s_idx < slot_count.size() && slot_count[s_idx] > 0) --slot_count[s_idx];
            const std::uint32_t p_idx = entry_prev[idx];
            const std::uint32_t n_idx = entry_next[idx];
            if (p_idx != kNone) entry_next[p_idx] = n_idx;
            else slot_head[s_idx] = n_idx;
            if (n_idx != kNone) entry_prev[n_idx] = p_idx;

            const std::uint32_t last = static_cast<std::uint32_t>(particles.size() - 1);
            if (idx != last) {
                particles[idx] = particles[last];
                if (single_mentioned_site != 0xFFFFu) {
                    concrete_sites[idx] = concrete_sites[last];
                } else if (site_map_stride != 0) {
                    std::copy_n(
                        flat_site_maps.data() + static_cast<std::size_t>(last) * site_map_stride,
                        site_map_stride,
                        flat_site_maps.data() + static_cast<std::size_t>(idx) * site_map_stride);
                }
                const std::uint32_t s_last = entry_slot[last];
                const std::uint32_t p_last = entry_prev[last];
                const std::uint32_t n_last = entry_next[last];
                entry_slot[idx] = s_last;
                entry_prev[idx] = p_last;
                entry_next[idx] = n_last;
                if (p_last != kNone) entry_next[p_last] = idx;
                else slot_head[s_last] = idx;
                if (n_last != kNone) entry_prev[n_last] = idx;
            }
            particles.pop_back();
            if (single_mentioned_site != 0xFFFFu) concrete_sites.pop_back();
            else if (site_map_stride != 0) flat_site_maps.resize(particles.size() * site_map_stride);
            entry_slot.pop_back();
            entry_prev.pop_back();
            entry_next.pop_back();
        }

        void removeAllForSlot(std::uint32_t slot) {
            if (slot >= slot_head.size()) return;
            while (slot_head[slot] != kNone) {
                removeEntryAt(slot_head[slot]);
            }
        }

        void addParticleOnly(std::uint32_t slot, ParticleId p) {
            ensureSlotCapacity(static_cast<std::size_t>(slot) + 1);
            const std::uint32_t idx = static_cast<std::uint32_t>(particles.size());
            particles.push_back(p);
            const std::uint32_t oldHead = slot_head[slot];
            entry_slot.push_back(slot);
            entry_prev.push_back(kNone);
            entry_next.push_back(oldHead);
            if (oldHead != kNone) entry_prev[oldHead] = idx;
            slot_head[slot] = idx;
            ++slot_count[slot];
        }

        void addConcreteSite(std::uint32_t slot, ParticleId p, std::uint16_t concSite) {
            addParticleOnly(slot, p);
            concrete_sites.push_back(concSite);
        }

        void addSiteMap(std::uint32_t slot, ParticleId p, const std::uint16_t* smap, std::size_t len) {
            addParticleOnly(slot, p);
            flat_site_maps.insert(flat_site_maps.end(), smap, smap + len);
        }
    };

    struct SingleNodeList {
        PatternIR::Node node;
        CompactNodeMatcher compact_node;
        bool dup_sites{false};
        bool has_rel_filter{false};
        bool single_site_relevant{true};
        bool track_bound{true};
        bool requires_bound{false};
        bool all_sites_free{false};
        std::uint64_t watched_mask{GenericGraphState::kDirtyLifeMask};
        std::vector<std::uint16_t> relevant_sites;
        NodeSpec spec;

        // Non-dup-site fast path (<=1 entry per slot, O(1) direct pos array).
        std::vector<ParticleId> fast_particles;
        std::vector<std::uint32_t> fast_pos;
        std::vector<ParticleId> fast_bound;
        std::vector<std::uint32_t> fast_bound_pos;

        // Dup-site path (0..k entries per slot).
        IntrusiveSlotPool dup_pool;
        IntrusiveSlotPool dup_bound;

        // Opt-in incremental per-complex multiplicity tracking (for O(1) DifferentComplex / SameComplex counts).
        bool track_complex{false};
        std::vector<std::uint16_t> slot_mult;
        std::vector<std::uint32_t> cid_count;
        std::vector<std::uint32_t> pair_ids;

        std::uint16_t currentSlotMult(std::uint32_t slot) const noexcept {
            if (!dup_sites) {
                return (slot < fast_pos.size() && fast_pos[slot] != kNone) ? 1u : 0u;
            }
            return dup_pool.countForSlot(slot);
        }
        std::uint32_t nthEntryForSlot(std::uint32_t slot, std::uint32_t n) const noexcept {
            if (!dup_sites) {
                return (slot < fast_pos.size()) ? fast_pos[slot] : kNone;
            }
            std::uint32_t cur = (slot < dup_pool.slot_head.size()) ? dup_pool.slot_head[slot] : kNone;
            while (cur != kNone && n > 0) {
                cur = dup_pool.entry_next[cur];
                --n;
            }
            return cur;
        }

        const std::vector<ParticleId>& particles() const noexcept {
            return dup_sites ? dup_pool.particles : fast_particles;
        }
        const std::vector<ParticleId>& boundParticles() const noexcept {
            return dup_sites ? dup_bound.particles : fast_bound;
        }
        std::size_t size() const noexcept { return particles().size(); }
        bool empty() const noexcept { return particles().empty(); }
        bool isDupSites() const noexcept { return dup_sites; }
        bool allSitesFree() const noexcept { return all_sites_free; }
        bool hasSiteMaps() const noexcept {
            return dup_sites && (dup_pool.hasFlatSiteMaps() || dup_pool.single_mentioned_site != 0xFFFFu);
        }

        void appendSiteMapAt(std::size_t idx, const MoleculeTypeIR& mt,
                             std::vector<std::uint16_t>& out) const {
            if (dup_sites && dup_pool.hasFlatSiteMaps()) {
                const std::size_t stride = dup_pool.site_map_stride;
                const std::size_t off = idx * stride;
                out.assign(
                    dup_pool.flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off),
                    dup_pool.flat_site_maps.begin() + static_cast<std::ptrdiff_t>(off + stride));
            } else {
                out.resize(mt.sites.size());
                std::iota(out.begin(), out.end(), static_cast<std::uint16_t>(0));
                if (dup_sites && dup_pool.single_mentioned_site != 0xFFFFu) {
                    out[dup_pool.single_mentioned_site] = dup_pool.concrete_sites[idx];
                }
            }
        }
    };

    struct SimpleBondHit {
        ParticleId pA;
        ParticleId pB;
        std::uint16_t sA{0};
        std::uint16_t sB{0};
    };

    struct ComplexPair {
        std::uint32_t list0{kNone};
        std::uint32_t list1{kNone};
        bool same_list{false};
        bool track_active{false};
        std::uint64_t pair_sum{0};
        std::vector<std::uint32_t> active_cids;
        std::vector<std::uint32_t> active_pos;
    };

    struct SimpleBondList {
        PatternIR::Node nodeA;
        PatternIR::Node nodeB;
        CompactNodeMatcher compactA;
        CompactNodeMatcher compactB;
        std::uint16_t aPatSite{0};
        std::uint16_t bPatSite{0};
        bool dupA{false};
        bool dupB{false};
        NodeSpec specA;
        NodeSpec specB;
        std::vector<std::uint16_t> aSites;
        std::vector<std::uint16_t> bSites;
        std::vector<std::uint8_t> aSiteMask;
        std::vector<std::uint8_t> bSiteMask;
        bool hasCompA{false};
        CompartmentId reqCompA{0};
        bool hasCompB{false};
        CompartmentId reqCompB{0};
        std::uint16_t typeASitesCount{0};
        std::uint16_t typeBSitesCount{0};

        std::uint64_t watched_a_mask{GenericGraphState::kDirtyLifeMask};
        std::uint64_t watched_b_mask{GenericGraphState::kDirtyLifeMask};

        std::vector<SimpleBondHit> hits;
        std::vector<std::uint32_t> pos_by_hb; // indexed by slotA * stride + sA

        std::size_t size() const noexcept { return hits.size(); }
        bool empty() const noexcept { return hits.empty(); }

        Embedding buildEmbeddingAt(std::size_t pick) const {
            const auto& h = hits[pick];
            std::vector<ParticleId> parts{h.pA, h.pB};
            std::vector<TypeId> types{nodeA.molecule_type, nodeB.molecule_type};
            if (dupA || dupB) {
                std::vector<std::vector<std::uint16_t>> smaps(2);
                smaps[0].resize(typeASitesCount);
                std::iota(smaps[0].begin(), smaps[0].end(), static_cast<std::uint16_t>(0));
                smaps[1].resize(typeBSitesCount);
                std::iota(smaps[1].begin(), smaps[1].end(), static_cast<std::uint16_t>(0));
                if (dupA) smaps[0][aPatSite] = h.sA;
                if (dupB) smaps[1][bPatSite] = h.sB;
                return Embedding(std::move(parts), std::move(types), std::move(smaps));
            }
            return Embedding(std::move(parts), std::move(types));
        }
    };

    // Anchor-keyed flat intrusive match pool for arbitrary k-node connected bond patterns
    // (including duplicate-site bonds and unmodified reaction-context deduplication).
    struct ConnectedPatternList {
        struct PlanStep {
            std::uint16_t node{0};
            std::uint16_t parent{0};
            std::uint16_t parent_site{0};
            std::uint16_t my_site{0};
        };
        struct ExtraBond {
            std::uint16_t first{0};
            std::uint16_t first_site{0};
            std::uint16_t second{0};
            std::uint16_t second_site{0};
        };

        struct DetDupInfo {
            bool is_det_dup{false};
            std::uint16_t pin_pat{0};
            std::uint16_t other_pat{0xFFFFu};
            std::uint16_t site_a{0};
            std::uint16_t site_b{0};
            bool has_pin_constraints{false};
            bool has_other_constraints{false};
            bool has_comp{false};
            CompartmentId req_comp{0};
        };

        PatternIR pattern;
        std::uint16_t n_nodes{0};
        std::uint16_t anchor_node{0};
        TypeId anchor_type{0};
        std::uint16_t radius{0};
        bool use_site_maps{false};
        bool deterministic_tree{false};
        bool single_match_dedup{false};
        std::uint16_t total_smap_len{0};
        bool has_dedup{false};
        bool is_closed_complex{false};
        std::vector<std::uint64_t> watched_mask_by_type; // indexed by TypeId (0 = type not involved)
        std::vector<TypeId> node_types;
        std::vector<std::uint8_t> node_dup;
        std::vector<std::uint16_t> site_counts;
        std::vector<std::uint16_t> smap_offsets;
        std::vector<CompactNodeMatcher> compact_nodes;
        std::vector<DetDupInfo> det_dup;
        std::vector<NodeSpec> node_specs;
        std::vector<PlanStep> plan;
        std::vector<std::vector<ExtraBond>> extra_bonds_at_depth;
        std::vector<std::uint16_t> dedup_nodes;
        std::vector<std::pair<std::uint16_t, std::uint16_t>> dedup_sites; // (node, pattern_site)
        std::uint16_t dedup_key_len{0};

        // Flat intrusive storage keyed by anchor slot (O(1) swap-remove).
        std::vector<ParticleId> flat_particles; // size = count * n_nodes
        std::vector<std::uint16_t> flat_site_maps; // size = count * total_smap_len (if use_site_maps)
        std::vector<std::uint32_t> slot_head;
        std::vector<std::uint32_t> entry_slot;
        std::vector<std::uint32_t> entry_prev;
        std::vector<std::uint32_t> entry_next;
        std::uint64_t version{0};

        std::size_t size() const noexcept { return entry_slot.size(); }
        bool empty() const noexcept { return entry_slot.empty(); }
        bool isClosedComplex() const noexcept { return is_closed_complex; }

        void ensureSlotCapacity(std::size_t cap) {
            if (slot_head.size() < cap) slot_head.resize(cap, kNone);
        }

        void removeEntryAt(std::uint32_t idx) {
            const std::uint32_t s_idx = entry_slot[idx];
            const std::uint32_t p_idx = entry_prev[idx];
            const std::uint32_t n_idx = entry_next[idx];
            if (p_idx != kNone) entry_next[p_idx] = n_idx;
            else slot_head[s_idx] = n_idx;
            if (n_idx != kNone) entry_prev[n_idx] = p_idx;

            const std::uint32_t last = static_cast<std::uint32_t>(entry_slot.size() - 1);
            if (idx != last) {
                std::copy_n(
                    flat_particles.data() + static_cast<std::size_t>(last) * n_nodes,
                    n_nodes,
                    flat_particles.data() + static_cast<std::size_t>(idx) * n_nodes);
                if (use_site_maps) {
                    std::copy_n(
                        flat_site_maps.data() + static_cast<std::size_t>(last) * total_smap_len,
                        total_smap_len,
                        flat_site_maps.data() + static_cast<std::size_t>(idx) * total_smap_len);
                }
                const std::uint32_t s_last = entry_slot[last];
                const std::uint32_t p_last = entry_prev[last];
                const std::uint32_t n_last = entry_next[last];
                entry_slot[idx] = s_last;
                entry_prev[idx] = p_last;
                entry_next[idx] = n_last;
                if (p_last != kNone) entry_next[p_last] = idx;
                else slot_head[s_last] = idx;
                if (n_last != kNone) entry_prev[n_last] = idx;
            }
            entry_slot.pop_back();
            entry_prev.pop_back();
            entry_next.pop_back();
            flat_particles.resize(entry_slot.size() * n_nodes);
            if (use_site_maps) flat_site_maps.resize(entry_slot.size() * total_smap_len);
            ++version;
        }

        void removeAllForSlot(std::uint32_t slot) {
            if (slot >= slot_head.size()) return;
            while (slot_head[slot] != kNone) {
                removeEntryAt(slot_head[slot]);
            }
        }

        void addMatch(std::uint32_t anchorSlot, const ParticleId* parts, const std::uint16_t* smaps) {
            ensureSlotCapacity(static_cast<std::size_t>(anchorSlot) + 1);
            const std::uint32_t idx = static_cast<std::uint32_t>(entry_slot.size());
            const std::uint32_t oldHead = slot_head[anchorSlot];
            entry_slot.push_back(anchorSlot);
            entry_prev.push_back(kNone);
            entry_next.push_back(oldHead);
            if (oldHead != kNone) entry_prev[oldHead] = idx;
            slot_head[anchorSlot] = idx;
            flat_particles.insert(flat_particles.end(), parts, parts + n_nodes);
            if (use_site_maps) {
                flat_site_maps.insert(flat_site_maps.end(), smaps, smaps + total_smap_len);
            }
            ++version;
        }

        Embedding buildEmbeddingAt(std::size_t pick) const {
            const ParticleId* pPtr = flat_particles.data() + pick * n_nodes;
            std::vector<ParticleId> parts(pPtr, pPtr + n_nodes);
            std::vector<TypeId> types = node_types;
            if (use_site_maps) {
                const std::uint16_t* sPtr = flat_site_maps.data() + pick * total_smap_len;
                std::vector<std::vector<std::uint16_t>> smaps(n_nodes);
                for (std::uint16_t u = 0; u < n_nodes; ++u) {
                    const std::uint16_t* uPtr = sPtr + smap_offsets[u];
                    smaps[u].assign(uPtr, uPtr + site_counts[u]);
                }
                return Embedding(std::move(parts), std::move(types), std::move(smaps));
            }
            return Embedding(std::move(parts), std::move(types));
        }
    };

    explicit IncrementalRuleIndex(const ModelIR& model) : model_(&model) {
        TypeId max_id = 0;
        for (const auto& mt : model.molecule_types) max_id = std::max(max_id, mt.id);
        const std::size_t nTypes = static_cast<std::size_t>(max_id) + 1;
        types_by_id_.assign(nTypes, nullptr);
        type_has_dup_.assign(nTypes, 0);
        single_by_type_.resize(nTypes);
        single_by_type_site_.resize(nTypes);
        bond_a_by_type_.resize(nTypes);
        bond_a_by_type_site_.resize(nTypes);
        bond_b_by_type_.resize(nTypes);
        bond_b_by_type_site_.resize(nTypes);
        conn_by_anchor_type_.resize(nTypes);
        conn_by_involved_type_.resize(nTypes);
        conn_by_type_site_.resize(nTypes);
        for (const auto& mt : model.molecule_types) {
            types_by_id_[mt.id] = &mt;
            single_by_type_site_[mt.id].resize(mt.sites.size());
            bond_a_by_type_site_[mt.id].resize(mt.sites.size());
            bond_b_by_type_site_[mt.id].resize(mt.sites.size());
            conn_by_type_site_[mt.id].resize(mt.sites.size());
            bool dup = false;
            for (std::size_t i = 0; i < mt.sites.size() && !dup; ++i) {
                for (std::size_t j = i + 1; j < mt.sites.size(); ++j) {
                    if (mt.sites[i].name == mt.sites[j].name) { dup = true; break; }
                }
            }
            type_has_dup_[mt.id] = dup ? 1 : 0;
        }
    }

    // Register (or deduplicate) a single-node pattern list. Returns list ID or kNone if unsupported.
    std::uint32_t registerSingleNode(const PatternIR& pattern,
                                     std::size_t nodeIdx,
                                     const std::vector<std::uint16_t>* relevantSites) {
        if (nodeIdx >= pattern.nodes.size()) return kNone;
        const auto& node = pattern.nodes[nodeIdx];
        if (node.molecule_type >= types_by_id_.size() || !types_by_id_[node.molecule_type]) {
            return kNone;
        }
        const auto& mt = *types_by_id_[node.molecule_type];
        const bool dup = type_has_dup_[node.molecule_type] != 0;

        // Deduplicate against already registered lists of the same molecule type.
        for (const std::uint32_t existingId : single_by_type_[node.molecule_type]) {
            const auto& existing = single_lists_[existingId];
            if (sameSingleNodeKey(existing, node, dup, relevantSites)) {
                return existingId;
            }
        }

        const std::uint32_t id = static_cast<std::uint32_t>(single_lists_.size());
        single_lists_.emplace_back();
        auto& lst = single_lists_.back();
        lst.node = node;
        lst.compact_node.init(node);
        lst.dup_sites = dup;
        if (relevantSites != nullptr) {
            lst.has_rel_filter = true;
            lst.relevant_sites = *relevantSites;
        }
        if (dup) {
            lst.spec = buildNodeSpec(pattern, nodeIdx, mt);
            if (lst.spec.mentioned.size() == 1) {
                const std::uint16_t ps = lst.spec.mentioned[0];
                lst.dup_pool.single_mentioned_site = ps;
                lst.single_site_relevant = !lst.has_rel_filter ||
                    std::find(lst.relevant_sites.begin(), lst.relevant_sites.end(), ps) !=
                        lst.relevant_sites.end();
            } else {
                lst.dup_pool.site_map_stride = lst.spec.total_sites;
            }
        }
        for (const auto& c : node.constraints) {
            if (c.kind == PatternIR::SiteConstraintKind::Bound) {
                lst.requires_bound = true;
                break;
            }
        }
        {
            const std::size_t nSites = mt.sites.size();
            std::vector<std::uint8_t> siteHasFree(nSites, 0);
            for (const auto& c : node.constraints) {
                if (c.kind == PatternIR::SiteConstraintKind::Free && c.site < nSites) {
                    siteHasFree[c.site] = 1;
                }
            }
            if (!dup) {
                std::size_t freeCnt = 0;
                for (std::size_t s = 0; s < nSites; ++s) freeCnt += siteHasFree[s];
                lst.all_sites_free = (freeCnt == nSites);
            } else {
                bool allFree = true;
                for (std::size_t s = 0; s < nSites; ++s) {
                    if (!siteHasFree[s]) { allFree = false; break; }
                }
                lst.all_sites_free = allFree;
            }
            if (lst.all_sites_free) {
                lst.track_bound = false;
            }
        }
        std::uint64_t wmask = GenericGraphState::kDirtyLifeMask;
        if (lst.track_bound) wmask |= GenericGraphState::kDirtyBoundMask;
        if (node.compartment.has_value()) wmask |= GenericGraphState::kDirtyCompMask;
        if (!dup) {
            for (const auto& c : node.constraints) {
                wmask |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(c.site));
            }
        } else {
            for (const auto ps : lst.spec.mentioned) {
                for (const auto cs : lst.spec.same_name_sites[ps]) {
                    wmask |= GenericGraphState::siteDirtyBit(cs);
                }
            }
        }
        lst.watched_mask = wmask;
        single_by_type_[node.molecule_type].push_back(id);
        {
            auto& bySite = single_by_type_site_[node.molecule_type];
            for (std::size_t s = 0; s < bySite.size() && s < 59; ++s) {
                if ((wmask & GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(s))) != 0) {
                    bySite[s].push_back(id);
                }
            }
        }
        return id;
    }

    // Register a simple 2-node 1-bond pattern. Returns bond list ID or kNone if ineligible.
    std::uint32_t registerSimpleBond(const PatternIR& pattern) {
        if (pattern.nodes.size() != 2 || pattern.bonds.size() != 1 ||
            !pattern.aliases.empty() || !pattern.connected_to.empty() ||
            !pattern.species_compartments.empty() || !pattern.interchangeable.empty()) {
            return kNone;
        }
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) return kNone;
        }
        const auto& bond = pattern.bonds.front();
        if (bond.first == bond.second) return kNone;

        const TypeId t0 = pattern.nodes[0].molecule_type;
        const TypeId t1 = pattern.nodes[1].molecule_type;
        if (t0 >= types_by_id_.size() || !types_by_id_[t0] ||
            t1 >= types_by_id_.size() || !types_by_id_[t1]) {
            return kNone;
        }
        const auto& mt0 = *types_by_id_[t0];
        const auto& mt1 = *types_by_id_[t1];
        const bool dup0 = type_has_dup_[t0] != 0;
        const bool dup1 = type_has_dup_[t1] != 0;
        NodeSpec spec0, spec1;
        if (dup0) {
            spec0 = buildNodeSpec(pattern, 0, mt0);
            if (spec0.mentioned.size() > 1) return kNone;
        }
        if (dup1) {
            spec1 = buildNodeSpec(pattern, 1, mt1);
            if (spec1.mentioned.size() > 1) return kNone;
        }

        const std::uint16_t aPatSite = static_cast<std::uint16_t>(bond.first == 0 ? bond.first_site : bond.second_site);
        const std::uint16_t bPatSite = static_cast<std::uint16_t>(bond.first == 0 ? bond.second_site : bond.first_site);
        for (const std::uint32_t existingId : bond_a_by_type_[t0]) {
            const auto& existing = bond_lists_[existingId];
            if (existing.aPatSite == aPatSite && existing.bPatSite == bPatSite &&
                sameNodeDef(existing.nodeA, pattern.nodes[0]) &&
                sameNodeDef(existing.nodeB, pattern.nodes[1])) {
                return existingId;
            }
        }

        const std::uint32_t id = static_cast<std::uint32_t>(bond_lists_.size());
        bond_lists_.emplace_back();
        auto& bl = bond_lists_.back();
        bl.nodeA = pattern.nodes[0];
        bl.nodeB = pattern.nodes[1];
        bl.compactA.init(bl.nodeA);
        bl.compactB.init(bl.nodeB);
        bl.aPatSite = aPatSite;
        bl.bPatSite = bPatSite;
        bl.dupA = dup0;
        bl.dupB = dup1;
        bl.specA = std::move(spec0);
        bl.specB = std::move(spec1);
        bl.typeASitesCount = static_cast<std::uint16_t>(mt0.sites.size());
        bl.typeBSitesCount = static_cast<std::uint16_t>(mt1.sites.size());
        bl.hasCompA = bl.nodeA.compartment.has_value();
        bl.reqCompA = bl.hasCompA ? *bl.nodeA.compartment : 0;
        bl.hasCompB = bl.nodeB.compartment.has_value();
        bl.reqCompB = bl.hasCompB ? *bl.nodeB.compartment : 0;

        bl.aSiteMask.assign(mt0.sites.size(), 0);
        if (dup0) {
            bl.aSites = bl.specA.same_name_sites[bl.aPatSite];
        } else {
            bl.aSites = {bl.aPatSite};
        }
        for (const auto s : bl.aSites) bl.aSiteMask[s] = 1;

        bl.bSiteMask.assign(mt1.sites.size(), 0);
        if (dup1) {
            bl.bSites = bl.specB.same_name_sites[bl.bPatSite];
        } else {
            bl.bSites = {bl.bPatSite};
        }
        for (const auto s : bl.bSites) bl.bSiteMask[s] = 1;

        std::uint64_t wA = GenericGraphState::kDirtyLifeMask;
        if (bl.hasCompA) wA |= GenericGraphState::kDirtyCompMask;
        for (const auto s : bl.aSites) wA |= GenericGraphState::siteDirtyBit(s);
        if (!dup0) {
            for (const auto& c : bl.nodeA.constraints) {
                wA |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(c.site));
            }
        }
        bl.watched_a_mask = wA;

        std::uint64_t wB = GenericGraphState::kDirtyLifeMask;
        if (bl.hasCompB) wB |= GenericGraphState::kDirtyCompMask;
        for (const auto s : bl.bSites) wB |= GenericGraphState::siteDirtyBit(s);
        if (!dup1) {
            for (const auto& c : bl.nodeB.constraints) {
                wB |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(c.site));
            }
        }
        bl.watched_b_mask = wB;

        bond_a_by_type_[t0].push_back(id);
        bond_b_by_type_[t1].push_back(id);
        {
            auto& bySiteA = bond_a_by_type_site_[t0];
            for (std::size_t s = 0; s < bySiteA.size() && s < 59; ++s) {
                if ((wA & GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(s))) != 0) {
                    bySiteA[s].push_back(id);
                }
            }
            auto& bySiteB = bond_b_by_type_site_[t1];
            for (std::size_t s = 0; s < bySiteB.size() && s < 59; ++s) {
                if ((wB & GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(s))) != 0) {
                    bySiteB[s].push_back(id);
                }
            }
        }
        return id;
    }

    // Register a general k-node connected bond pattern (k >= 2) with optional
    // relevant-node / relevant-site deduplication. Returns list ID or kNone.
    std::uint32_t registerConnectedPattern(
        const PatternIR& pattern,
        const std::vector<bool>* relNodes,
        const std::vector<std::vector<std::uint16_t>>* relSites) {
        const std::size_t n = pattern.nodes.size();
        if (n < 2 || n > 16 || pattern.bonds.empty() ||
            !pattern.aliases.empty() || !pattern.connected_to.empty() ||
            !pattern.species_compartments.empty() || !pattern.interchangeable.empty()) {
            return kNone;
        }
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) return kNone;
        }
        for (std::size_t u = 0; u < n; ++u) {
            const TypeId tid = pattern.nodes[u].molecule_type;
            if (tid >= types_by_id_.size() || !types_by_id_[tid]) return kNone;
        }

        // Build adjacency list and verify single connected component.
        struct AdjEdge { std::uint16_t nb; std::uint16_t my_site; std::uint16_t nb_site; };
        std::vector<std::vector<AdjEdge>> adj(n);
        for (const auto& b : pattern.bonds) {
            if (b.first >= n || b.second >= n) return kNone;
            if (b.first != b.second) {
                adj[b.first].push_back({static_cast<std::uint16_t>(b.second),
                                        static_cast<std::uint16_t>(b.first_site),
                                        static_cast<std::uint16_t>(b.second_site)});
                adj[b.second].push_back({static_cast<std::uint16_t>(b.first),
                                         static_cast<std::uint16_t>(b.second_site),
                                         static_cast<std::uint16_t>(b.first_site)});
            }
        }
        // Check connectivity from node 0 and compute eccentricities for eligible anchors.
        auto computeEccentricity = [&](std::size_t root) -> int {
            std::array<int, 16> dist{};
            dist.fill(-1);
            std::array<std::size_t, 16> q{};
            std::size_t qh = 0, qt = 0;
            dist[root] = 0;
            q[qt++] = root;
            int maxD = 0;
            while (qh < qt) {
                const std::size_t cur = q[qh++];
                for (const auto& e : adj[cur]) {
                    if (dist[e.nb] < 0) {
                        dist[e.nb] = dist[cur] + 1;
                        if (dist[e.nb] > maxD) maxD = dist[e.nb];
                        q[qt++] = e.nb;
                    }
                }
            }
            return (qt == n) ? maxD : -1;
        };
        if (computeEccentricity(0) < 0) return kNone; // Disconnected

        // Choose anchor among relevant nodes (when deduplicating) to guarantee
        // deduplication keys never collide across different anchor slots.
        std::size_t bestAnchor = n;
        int bestEcc = 999;
        std::size_t bestConstraints = 0;
        for (std::size_t u = 0; u < n; ++u) {
            if (relNodes != nullptr && u < relNodes->size() && !(*relNodes)[u]) continue;
            const int ecc = computeEccentricity(u);
            if (ecc < 0) continue;
            const std::size_t csz = pattern.nodes[u].constraints.size();
            if (bestAnchor == n || ecc < bestEcc || (ecc == bestEcc && csz > bestConstraints)) {
                bestAnchor = u;
                bestEcc = ecc;
                bestConstraints = csz;
            }
        }
        if (bestAnchor == n) return kNone;

        // Deduplicate against already registered connected patterns on the same anchor type.
        bool candUseSiteMaps = false;
        for (std::size_t u = 0; u < n; ++u) {
            if (type_has_dup_[pattern.nodes[u].molecule_type]) { candUseSiteMaps = true; break; }
        }
        bool candHasDedup = false;
        std::vector<std::uint16_t> candDedupNodes;
        std::vector<std::pair<std::uint16_t, std::uint16_t>> candDedupSites;
        if (relNodes != nullptr) {
            bool hasContextNode = false;
            for (std::size_t u = 0; u < n; ++u) {
                if (u < relNodes->size() && !(*relNodes)[u]) {
                    hasContextNode = true;
                } else {
                    candDedupNodes.push_back(static_cast<std::uint16_t>(u));
                }
            }
            if (hasContextNode || candUseSiteMaps) {
                candHasDedup = true;
                if (candUseSiteMaps && relSites != nullptr) {
                    for (const std::uint16_t u : candDedupNodes) {
                        const std::size_t nSites = types_by_id_[pattern.nodes[u].molecule_type]->sites.size();
                        if (u < relSites->size()) {
                            for (const std::uint16_t rs : (*relSites)[u]) {
                                if (rs < nSites) candDedupSites.emplace_back(u, rs);
                            }
                        }
                    }
                }
            }
        }
        const TypeId candAnchorType = pattern.nodes[bestAnchor].molecule_type;
        for (const std::uint32_t existingId : conn_by_anchor_type_[candAnchorType]) {
            const auto& ex = connected_lists_[existingId];
            if (ex.n_nodes != n || ex.pattern.bonds.size() != pattern.bonds.size() ||
                ex.has_dedup != candHasDedup) {
                continue;
            }
            if (candHasDedup && (ex.dedup_nodes != candDedupNodes || ex.dedup_sites != candDedupSites)) {
                continue;
            }
            bool samePat = true;
            for (std::size_t u = 0; u < n; ++u) {
                if (!sameNodeDef(ex.pattern.nodes[u], pattern.nodes[u])) { samePat = false; break; }
            }
            if (!samePat) continue;
            for (std::size_t bi = 0; bi < pattern.bonds.size(); ++bi) {
                const auto& eb = ex.pattern.bonds[bi];
                const auto& cb = pattern.bonds[bi];
                if (eb.first != cb.first || eb.first_site != cb.first_site ||
                    eb.second != cb.second || eb.second_site != cb.second_site) {
                    samePat = false;
                    break;
                }
            }
            if (samePat) return existingId;
        }

        const std::uint32_t id = static_cast<std::uint32_t>(connected_lists_.size());
        connected_lists_.emplace_back();
        auto& cl = connected_lists_.back();
        cl.pattern = pattern;
        cl.n_nodes = static_cast<std::uint16_t>(n);
        cl.anchor_node = static_cast<std::uint16_t>(bestAnchor);
        cl.anchor_type = candAnchorType;
        cl.radius = static_cast<std::uint16_t>(bestEcc);
        cl.node_types.resize(n);
        cl.node_dup.resize(n, 0);
        cl.site_counts.resize(n, 0);
        cl.smap_offsets.resize(n, 0);
        cl.compact_nodes.resize(n);
        cl.node_specs.resize(n);
        std::uint16_t totalSmap = 0;
        for (std::size_t u = 0; u < n; ++u) {
            const TypeId tid = pattern.nodes[u].molecule_type;
            const auto& mt = *types_by_id_[tid];
            cl.node_types[u] = tid;
            cl.site_counts[u] = static_cast<std::uint16_t>(mt.sites.size());
            cl.smap_offsets[u] = totalSmap;
            cl.compact_nodes[u].init(pattern.nodes[u]);
            totalSmap += cl.site_counts[u];
            if (type_has_dup_[tid]) {
                cl.node_dup[u] = 1;
                cl.use_site_maps = true;
                cl.node_specs[u] = buildNodeSpec(pattern, u, mt);
            }
        }
        cl.total_smap_len = totalSmap;

        // Build BFS spanning tree from bestAnchor.
        std::array<std::uint8_t, 16> inPlan{};
        std::array<std::uint16_t, 16> depthOf{};
        std::array<std::size_t, 16> q{};
        std::size_t qh = 0, qt = 0;
        inPlan[bestAnchor] = 1;
        depthOf[bestAnchor] = 0;
        q[qt++] = bestAnchor;
        cl.plan.push_back({static_cast<std::uint16_t>(bestAnchor), 0, 0, 0});
        while (qh < qt) {
            const std::size_t cur = q[qh++];
            for (const auto& e : adj[cur]) {
                if (inPlan[e.nb]) continue;
                inPlan[e.nb] = 1;
                depthOf[e.nb] = static_cast<std::uint16_t>(cl.plan.size());
                cl.plan.push_back({e.nb, static_cast<std::uint16_t>(cur), e.my_site, e.nb_site});
                q[qt++] = e.nb;
            }
        }

        // Record non-tree / cycle-closing / self bonds to verify at the deeper endpoint.
        cl.extra_bonds_at_depth.resize(n);
        for (const auto& b : pattern.bonds) {
            const std::uint16_t d1 = depthOf[b.first];
            const std::uint16_t d2 = depthOf[b.second];
            const std::uint16_t deeper = std::max(d1, d2);
            bool isTreeEdge = false;
            if (deeper > 0 && b.first != b.second) {
                const auto& st = cl.plan[deeper];
                if ((st.node == b.first && st.parent == b.second &&
                     st.my_site == b.first_site && st.parent_site == b.second_site) ||
                    (st.node == b.second && st.parent == b.first &&
                     st.my_site == b.second_site && st.parent_site == b.first_site)) {
                    isTreeEdge = true;
                }
            }
            if (!isTreeEdge) {
                cl.extra_bonds_at_depth[deeper].push_back({
                    static_cast<std::uint16_t>(b.first),
                    static_cast<std::uint16_t>(b.first_site),
                    static_cast<std::uint16_t>(b.second),
                    static_cast<std::uint16_t>(b.second_site)});
            }
        }

        // Configure local per-anchor relevant-node / relevant-site deduplication.
        if (relNodes != nullptr) {
            bool hasContextNode = false;
            for (std::size_t u = 0; u < n; ++u) {
                if (u < relNodes->size() && !(*relNodes)[u]) {
                    hasContextNode = true;
                } else {
                    cl.dedup_nodes.push_back(static_cast<std::uint16_t>(u));
                }
            }
            if (hasContextNode || cl.use_site_maps) {
                cl.has_dedup = true;
                if (cl.use_site_maps && relSites != nullptr) {
                    for (const std::uint16_t u : cl.dedup_nodes) {
                        if (u < relSites->size()) {
                            for (const std::uint16_t rs : (*relSites)[u]) {
                                if (rs < cl.site_counts[u]) {
                                    cl.dedup_sites.emplace_back(u, rs);
                                }
                            }
                        }
                    }
                }
                cl.dedup_key_len = static_cast<std::uint16_t>(
                    cl.dedup_nodes.size() + cl.dedup_sites.size());
                cl.single_match_dedup =
                    (cl.dedup_nodes.size() == 1 &&
                     cl.dedup_nodes[0] == cl.anchor_node &&
                     cl.dedup_sites.empty());
            }
        }

        // Check whether every step in cl.plan is deterministic (0-or-1 choice per anchor):
        // anchor is non-dup, and every non-anchor node is either non-dup or a 2-copy dup-site
        // node whose mentioned sites all belong to the pinned site's 2-element name group
        // (e.g., bivalent Lig(l!1,l!2) in fceri_ji / fceri_fyn).
        cl.det_dup.resize(n);
        if (!cl.node_dup[cl.anchor_node]) {
            bool det = true;
            for (std::size_t depth = 1; depth < n; ++depth) {
                const auto& st = cl.plan[depth];
                const std::uint16_t u = st.node;
                if (!cl.node_dup[u]) continue;
                const auto& spec = cl.node_specs[u];
                const std::uint16_t pinPat = st.my_site;
                if (pinPat >= spec.same_name_sites.size() ||
                    spec.same_name_sites[pinPat].size() != 2 ||
                    spec.mentioned.empty() || spec.mentioned.size() > 2) {
                    det = false;
                    break;
                }
                const auto& grp = spec.same_name_sites[pinPat];
                std::uint16_t otherPat = 0xFFFFu;
                bool groupOk = true;
                for (const std::uint16_t ms : spec.mentioned) {
                    if (ms == pinPat) continue;
                    if (ms >= spec.same_name_sites.size() || spec.same_name_sites[ms] != grp) {
                        groupOk = false;
                        break;
                    }
                    otherPat = ms;
                }
                if (!groupOk) { det = false; break; }
                auto& dd = cl.det_dup[u];
                dd.is_det_dup = true;
                dd.pin_pat = pinPat;
                dd.other_pat = otherPat;
                dd.site_a = grp[0];
                dd.site_b = grp[1];
                dd.has_pin_constraints = !spec.constraints_by_site[pinPat].empty();
                dd.has_other_constraints = (otherPat != 0xFFFFu && !spec.constraints_by_site[otherPat].empty());
                dd.has_comp = pattern.nodes[u].compartment.has_value();
                dd.req_comp = dd.has_comp ? *pattern.nodes[u].compartment : 0;
            }
            cl.deterministic_tree = det;
        }

        // Determine whether every site of every node in the pattern is either explicitly
        // constrained Free or bound by an internal pattern bond, proving that any match is
        // an entire closed connected complex with no external bonds.
        {
            bool closed = true;
            for (std::size_t u = 0; u < n && closed; ++u) {
                const std::uint16_t nSites = cl.site_counts[u];
                std::vector<std::uint8_t> covered(nSites, 0);
                for (const auto& c : pattern.nodes[u].constraints) {
                    if (c.kind == PatternIR::SiteConstraintKind::Free && c.site < nSites) {
                        covered[c.site] = 1;
                    }
                }
                for (const auto& b : pattern.bonds) {
                    if (b.first == u && b.first_site < nSites) covered[b.first_site] = 1;
                    if (b.second == u && b.second_site < nSites) covered[b.second_site] = 1;
                }
                for (std::uint16_t s = 0; s < nSites; ++s) {
                    if (!covered[s]) { closed = false; break; }
                }
            }
            cl.is_closed_complex = closed;
        }

        conn_by_anchor_type_[cl.anchor_type].push_back(id);
        if (cl.radius > max_connected_radius_) max_connected_radius_ = cl.radius;

        // Precompute exact per-type dirty bitmasks watched by this connected pattern so
        // sync() skips BFS expansion and anchor re-sync for unrelated site mutations.
        cl.watched_mask_by_type.assign(types_by_id_.size(), 0ULL);
        for (std::size_t u = 0; u < n; ++u) {
            const TypeId tid = cl.node_types[u];
            std::uint64_t m = GenericGraphState::kDirtyLifeMask;
            const auto& nd = pattern.nodes[u];
            if (nd.compartment.has_value()) m |= GenericGraphState::kDirtyCompMask;
            if (cl.node_dup[u]) {
                for (const auto ps : cl.node_specs[u].mentioned) {
                    for (const auto cs : cl.node_specs[u].same_name_sites[ps]) {
                        m |= GenericGraphState::siteDirtyBit(cs);
                    }
                }
            } else {
                for (const auto& c : nd.constraints) {
                    m |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(c.site));
                }
                for (const auto& b : pattern.bonds) {
                    if (b.first == u) m |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(b.first_site));
                    if (b.second == u) m |= GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(b.second_site));
                }
            }
            cl.watched_mask_by_type[tid] |= m;
        }
        for (TypeId tid = 0; tid < cl.watched_mask_by_type.size(); ++tid) {
            const std::uint64_t wm = cl.watched_mask_by_type[tid];
            if (wm != 0ULL) {
                conn_by_involved_type_[tid].push_back(id);
                auto& bySite = conn_by_type_site_[tid];
                for (std::size_t s = 0; s < bySite.size() && s < 59; ++s) {
                    if ((wm & GenericGraphState::siteDirtyBit(static_cast<std::uint16_t>(s))) != 0ULL) {
                        bySite[s].push_back(id);
                    }
                }
            }
        }
        return id;
    }

    // Lookup an already-registered SimpleBondList matching pattern (exact or reversed endpoints
    // when allowReversed is true, suitable for pure count queries like Molecules observables).
    std::uint32_t findExistingSimpleBond(const PatternIR& pattern, bool allowReversed = false) const {
        if (pattern.nodes.size() != 2 || pattern.bonds.size() != 1 ||
            !pattern.aliases.empty() || !pattern.connected_to.empty() ||
            !pattern.species_compartments.empty() || !pattern.interchangeable.empty()) {
            return kNone;
        }
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) return kNone;
        }
        const auto& bond = pattern.bonds.front();
        if (bond.first == bond.second) return kNone;
        const TypeId t0 = pattern.nodes[0].molecule_type;
        const TypeId t1 = pattern.nodes[1].molecule_type;
        const std::uint16_t s0 = static_cast<std::uint16_t>(bond.first == 0 ? bond.first_site : bond.second_site);
        const std::uint16_t s1 = static_cast<std::uint16_t>(bond.first == 0 ? bond.second_site : bond.first_site);
        if (t0 < bond_a_by_type_.size()) {
            for (const std::uint32_t id : bond_a_by_type_[t0]) {
                const auto& bl = bond_lists_[id];
                if (bl.aPatSite == s0 && bl.bPatSite == s1 &&
                    sameNodeDef(bl.nodeA, pattern.nodes[0]) &&
                    sameNodeDef(bl.nodeB, pattern.nodes[1])) {
                    return id;
                }
            }
        }
        if (allowReversed && t1 < bond_a_by_type_.size()) {
            for (const std::uint32_t id : bond_a_by_type_[t1]) {
                const auto& bl = bond_lists_[id];
                if (bl.aPatSite == s1 && bl.bPatSite == s0 &&
                    sameNodeDef(bl.nodeA, pattern.nodes[1]) &&
                    sameNodeDef(bl.nodeB, pattern.nodes[0])) {
                    return id;
                }
            }
        }
        return kNone;
    }

    // Lookup an already-registered non-dedup ConnectedPatternList matching pattern exactly.
    std::uint32_t findExistingConnectedPattern(const PatternIR& pattern) const {
        const std::size_t n = pattern.nodes.size();
        if (n < 2 || n > 16 || pattern.bonds.empty() ||
            !pattern.aliases.empty() || !pattern.connected_to.empty() ||
            !pattern.species_compartments.empty() || !pattern.interchangeable.empty()) {
            return kNone;
        }
        for (const auto& mc : pattern.molecularity) {
            if (mc.kind != MolecularityKind::SameComplex) return kNone;
        }
        for (std::uint32_t id = 0; id < connected_lists_.size(); ++id) {
            const auto& ex = connected_lists_[id];
            if (ex.has_dedup || ex.n_nodes != n || ex.pattern.bonds.size() != pattern.bonds.size()) {
                continue;
            }
            bool same = true;
            for (std::size_t u = 0; u < n; ++u) {
                if (!sameNodeDef(ex.pattern.nodes[u], pattern.nodes[u])) { same = false; break; }
            }
            if (!same) continue;
            for (std::size_t bi = 0; bi < pattern.bonds.size(); ++bi) {
                const auto& eb = ex.pattern.bonds[bi];
                const auto& cb = pattern.bonds[bi];
                if (eb.first != cb.first || eb.first_site != cb.first_site ||
                    eb.second != cb.second || eb.second_site != cb.second_site) {
                    same = false;
                    break;
                }
            }
            if (same) return id;
        }
        return kNone;
    }

    void setTrackBound(std::uint32_t listId, bool enable) {
        if (listId >= single_lists_.size()) return;
        auto& lst = single_lists_[listId];
        const bool effEnable = enable && !lst.all_sites_free;
        lst.track_bound = effEnable;
        if (effEnable) lst.watched_mask |= GenericGraphState::kDirtyBoundMask;
        else lst.watched_mask &= ~GenericGraphState::kDirtyBoundMask;
    }

    std::uint32_t registerComplexPair(std::uint32_t list0, std::uint32_t list1, bool trackActive) {
        if (list0 >= single_lists_.size() || list1 >= single_lists_.size()) return kNone;
        const std::uint32_t a = (list0 <= list1) ? list0 : list1;
        const std::uint32_t b = (list0 <= list1) ? list1 : list0;
        for (std::uint32_t id = 0; id < complex_pairs_.size(); ++id) {
            auto& cp = complex_pairs_[id];
            const std::uint32_t ca = (cp.list0 <= cp.list1) ? cp.list0 : cp.list1;
            const std::uint32_t cb = (cp.list0 <= cp.list1) ? cp.list1 : cp.list0;
            if (ca == a && cb == b) {
                if (trackActive) cp.track_active = true;
                return id;
            }
        }
        const std::uint32_t id = static_cast<std::uint32_t>(complex_pairs_.size());
        ComplexPair cp;
        cp.list0 = list0;
        cp.list1 = list1;
        cp.same_list = (list0 == list1);
        cp.track_active = trackActive;
        complex_pairs_.push_back(std::move(cp));
        single_lists_[list0].track_complex = true;
        single_lists_[list0].pair_ids.push_back(id);
        if (list1 != list0) {
            single_lists_[list1].track_complex = true;
            single_lists_[list1].pair_ids.push_back(id);
        }
        return id;
    }

    std::uint64_t complexPairSum(std::uint32_t pairId) const noexcept {
        return complex_pairs_[pairId].pair_sum;
    }

    // Sample the target-th ordered (entry0, entry1) pair in the same complex for pairId.
    // Returns {entryIndexInList0, entryIndexInList1} matching (list0, list1) passed to registerComplexPair
    // (or swapped if caller passes reverse order; caller should pass list0/list1 to disambiguate).
    std::pair<std::uint32_t, std::uint32_t> sampleComplexPair(
        std::uint32_t pairId, std::uint32_t list0, std::uint32_t list1,
        std::uint64_t target, const GenericGraphState& state) const noexcept {
        const auto& cp = complex_pairs_[pairId];
        const auto& l0 = single_lists_[list0];
        const auto& l1 = single_lists_[list1];
        std::uint32_t chosenCid = kNone;
        std::uint64_t rem = target;
        for (const std::uint32_t cid : cp.active_cids) {
            const std::uint64_t c0 = l0.cid_count[cid];
            const std::uint64_t c1 = l1.cid_count[cid];
            const std::uint64_t w = c0 * c1;
            if (rem < w) {
                chosenCid = cid;
                break;
            }
            rem -= w;
        }
        if (chosenCid == kNone) return {kNone, kNone};
        const std::uint64_t c1 = l1.cid_count[chosenCid];
        std::uint64_t idx0 = rem / c1;
        std::uint64_t idx1 = rem % c1;
        std::uint32_t e0 = kNone;
        std::uint32_t e1 = kNone;
        const std::uint32_t head = state.complexHead(chosenCid);
        std::uint32_t cur = head;
        do {
            if (e0 == kNone) {
                const std::uint16_t m0 = l0.currentSlotMult(cur);
                if (m0 > 0) {
                    if (idx0 < m0) e0 = l0.nthEntryForSlot(cur, static_cast<std::uint32_t>(idx0));
                    else idx0 -= m0;
                }
            }
            if (e1 == kNone) {
                const std::uint16_t m1 = l1.currentSlotMult(cur);
                if (m1 > 0) {
                    if (idx1 < m1) e1 = l1.nthEntryForSlot(cur, static_cast<std::uint32_t>(idx1));
                    else idx1 -= m1;
                }
            }
            if (e0 != kNone && e1 != kNone) break;
            cur = state.complexNext(cur);
        } while (cur != head);
        return {e0, e1};
    }

    // Build initial index from full state and activate dirty-slot tracking on state.
    void initialize(GenericGraphState& state) {
        stride_ = state.stride();
        const std::size_t cap = state.capacity();
        slot_type_.assign(cap, kNoType);
        single_dirty_stamp_.assign(single_lists_.size(), 0);
        bond_dirty_stamp_.assign(bond_lists_.size(), 0);
        conn_dirty_stamp_.assign(connected_lists_.size(), 0);
        single_bound_by_type_.assign(types_by_id_.size(), {});
        complex_lists_by_type_.assign(types_by_id_.size(), {});
        for (std::uint32_t lid = 0; lid < single_lists_.size(); ++lid) {
            if (single_lists_[lid].track_bound) {
                single_bound_by_type_[single_lists_[lid].node.molecule_type].push_back(lid);
            }
            if (single_lists_[lid].track_complex) {
                complex_lists_by_type_[single_lists_[lid].node.molecule_type].push_back(lid);
            }
        }
        const bool hasComplexPairs = !complex_pairs_.empty();
        if (hasComplexPairs) {
            state.enableComplexMoveTracking(true);
            slot_cid_.assign(cap, kNone);
        }
        const bool noBonds = state.hasNoBonds();
        for (TypeId t = 0; t < static_cast<TypeId>(types_by_id_.size()); ++t) {
            if (!types_by_id_[t]) continue;
            const auto& slots = state.liveSlotsOfType(t);
            if (slots.empty()) continue;
            const bool hasSingle = (t < single_by_type_.size() && !single_by_type_[t].empty());
            const bool hasBondA = (t < bond_a_by_type_.size() && !bond_a_by_type_[t].empty());
            const bool hasConn = (t < conn_by_anchor_type_.size() && !conn_by_anchor_type_[t].empty());
            if (noBonds) {
                std::uint32_t maxSlotForType = 0;
                for (const std::uint32_t slot : slots) {
                    slot_type_[slot] = t;
                    if (slot > maxSlotForType) maxSlotForType = slot;
                }
                const std::size_t typeSlotCap = static_cast<std::size_t>(maxSlotForType) + 1;
                if (hasSingle) {
                    for (const auto listId : single_by_type_[t]) {
                        auto& lst = single_lists_[listId];
                        if (lst.requires_bound) continue;
                        if (!lst.dup_sites) {
                            if (lst.fast_pos.size() < typeSlotCap) lst.fast_pos.resize(typeSlotCap, kNone);
                            lst.fast_particles.reserve(slots.size());
                            for (const std::uint32_t slot : slots) {
                                if (nodeMatchesSlotKnownType(lst.node, slot, state)) {
                                    lst.fast_pos[slot] = static_cast<std::uint32_t>(lst.fast_particles.size());
                                    lst.fast_particles.push_back(state.particleAtSlot(slot));
                                }
                            }
                        } else {
                            lst.dup_pool.ensureSlotCapacity(typeSlotCap);
                            std::size_t estEntries = slots.size();
                            if (lst.dup_pool.single_mentioned_site != 0xFFFFu && lst.single_site_relevant) {
                                const std::size_t mult =
                                    lst.spec.same_name_sites[lst.dup_pool.single_mentioned_site].size();
                                if (mult > 1) estEntries = slots.size() * mult;
                            }
                            lst.dup_pool.particles.reserve(estEntries);
                            lst.dup_pool.entry_slot.reserve(estEntries);
                            lst.dup_pool.entry_prev.reserve(estEntries);
                            lst.dup_pool.entry_next.reserve(estEntries);
                            if (lst.dup_pool.site_map_stride > 0) {
                                lst.dup_pool.flat_site_maps.reserve(estEntries * lst.dup_pool.site_map_stride);
                            } else if (lst.dup_pool.single_mentioned_site != 0xFFFFu) {
                                lst.dup_pool.concrete_sites.reserve(estEntries);
                            }
                            if (lst.spec.mentioned.size() == 1) {
                                const bool hasComp = lst.node.compartment.has_value();
                                const CompartmentId reqComp = hasComp ? *lst.node.compartment : 0;
                                const std::uint16_t ps = lst.spec.mentioned[0];
                                const auto& sameSites = lst.spec.same_name_sites[ps];
                                const bool takeAll = lst.single_site_relevant;
                                auto& pool = lst.dup_pool;
                                const std::size_t maxEntries = slots.size() * (takeAll ? sameSites.size() : 1u);
                                pool.particles.resize(maxEntries);
                                pool.concrete_sites.resize(maxEntries);
                                pool.entry_slot.resize(maxEntries);
                                pool.entry_prev.resize(maxEntries);
                                pool.entry_next.resize(maxEntries);
                                ParticleId* __restrict pOut = pool.particles.data();
                                std::uint16_t* __restrict cOut = pool.concrete_sites.data();
                                std::uint32_t* __restrict esOut = pool.entry_slot.data();
                                std::uint32_t* __restrict epOut = pool.entry_prev.data();
                                std::uint32_t* __restrict enOut = pool.entry_next.data();
                                std::uint32_t* __restrict shOut = pool.slot_head.data();
                                std::uint16_t* __restrict scOut = pool.slot_count.data();
                                std::uint32_t idx = 0;
                                for (const std::uint32_t slot : slots) {
                                    if (hasComp && state.compartmentAtSlot(slot) != reqComp) continue;
                                    const ParticleId p = state.particleAtSlot(slot);
                                    const std::size_t base = state.slotBase(slot);
                                    std::uint32_t head = shOut[slot];
                                    std::uint16_t cnt = scOut[slot];
                                    for (const std::uint16_t cs : sameSites) {
                                        if (concreteSiteSatisfiesAtOffset(lst.node, lst.spec, ps, cs, base, state)) {
                                            pOut[idx] = p;
                                            cOut[idx] = cs;
                                            esOut[idx] = slot;
                                            epOut[idx] = kNone;
                                            enOut[idx] = head;
                                            if (head != kNone) epOut[head] = idx;
                                            head = idx;
                                            ++cnt;
                                            ++idx;
                                            if (!takeAll) break;
                                        }
                                    }
                                    shOut[slot] = head;
                                    scOut[slot] = cnt;
                                }
                                pool.particles.resize(idx);
                                pool.concrete_sites.resize(idx);
                                pool.entry_slot.resize(idx);
                                pool.entry_prev.resize(idx);
                                pool.entry_next.resize(idx);
                            } else {
                                for (const std::uint32_t slot : slots) {
                                    syncSingleSlot(lst, slot, state, true);
                                }
                            }
                        }
                    }
                }
            } else {
                if (hasSingle) {
                    for (const auto listId : single_by_type_[t]) {
                        auto& lst = single_lists_[listId];
                        if (!lst.dup_sites) {
                            if (lst.fast_pos.size() < cap) lst.fast_pos.resize(cap, kNone);
                            lst.fast_particles.reserve(slots.size());
                            if (lst.track_bound && lst.fast_bound_pos.size() < cap) {
                                lst.fast_bound_pos.resize(cap, kNone);
                            }
                        } else {
                            lst.dup_pool.ensureSlotCapacity(cap);
                            std::size_t estEntries = slots.size();
                            if (lst.dup_pool.single_mentioned_site != 0xFFFFu && lst.single_site_relevant) {
                                const std::size_t mult =
                                    lst.spec.same_name_sites[lst.dup_pool.single_mentioned_site].size();
                                if (mult > 1) estEntries = slots.size() * mult;
                            }
                            lst.dup_pool.particles.reserve(estEntries);
                            lst.dup_pool.entry_slot.reserve(estEntries);
                            lst.dup_pool.entry_prev.reserve(estEntries);
                            lst.dup_pool.entry_next.reserve(estEntries);
                            if (lst.dup_pool.site_map_stride > 0) {
                                lst.dup_pool.flat_site_maps.reserve(estEntries * lst.dup_pool.site_map_stride);
                            } else if (lst.dup_pool.single_mentioned_site != 0xFFFFu) {
                                lst.dup_pool.concrete_sites.reserve(estEntries);
                            }
                            if (lst.track_bound) {
                                lst.dup_bound.ensureSlotCapacity(cap);
                            }
                        }
                    }
                }
                for (const std::uint32_t slot : slots) {
                    slot_type_[slot] = t;
                    if (hasSingle) {
                        for (const auto listId : single_by_type_[t]) {
                            syncSingleSlot(single_lists_[listId], slot, state, true);
                        }
                    }
                    if (!state.anySiteBoundAtSlot(slot)) continue;
                    if (hasComplexPairs) {
                        const std::uint32_t cid = state.complexIdAtSlot(slot);
                        slot_cid_[slot] = cid;
                        if (t < complex_lists_by_type_.size()) {
                            for (const auto listId : complex_lists_by_type_[t]) {
                                auto& lst = single_lists_[listId];
                                const std::uint16_t m = lst.currentSlotMult(slot);
                                if (m > 0) {
                                    if (lst.slot_mult.size() <= slot) lst.slot_mult.resize(cap, 0);
                                    lst.slot_mult[slot] = m;
                                    applyComplexDelta(listId, cid, static_cast<std::int32_t>(m));
                                }
                            }
                        }
                    }
                    if (hasBondA) {
                        for (const auto blId : bond_a_by_type_[t]) {
                            auto& bl = bond_lists_[blId];
                            for (const auto sA : bl.aSites) {
                                syncHalfBond(bl, slot, sA, state);
                            }
                        }
                    }
                    if (hasConn) {
                        for (const auto clId : conn_by_anchor_type_[t]) {
                            syncConnectedAnchor(connected_lists_[clId], slot, state);
                        }
                    }
                }
            }
        }
        state.enableDirtyTracking(true);
        initialized_ = true;
    }

    // Incrementally update all affected lists for dirty slots recorded since last sync.
    void sync(GenericGraphState& state) {
        if (!initialized_) return;
        const auto& dirty = state.dirtySlots();
        const bool hasComplexPairs = !complex_pairs_.empty();
        if (dirty.empty() && (!hasComplexPairs || state.complexMovedSlots().empty())) return;

        if (++sync_epoch_ == 0) {
            std::fill(single_dirty_stamp_.begin(), single_dirty_stamp_.end(), 0);
            std::fill(bond_dirty_stamp_.begin(), bond_dirty_stamp_.end(), 0);
            std::fill(conn_dirty_stamp_.begin(), conn_dirty_stamp_.end(), 0);
            sync_epoch_ = 1;
        }
        dirty_single_lists_.clear();
        dirty_bond_lists_.clear();
        dirty_conn_lists_.clear();

        const std::size_t cap = state.capacity();
        if (slot_type_.size() < cap) slot_type_.resize(cap, kNoType);
        if (hasComplexPairs && slot_cid_.size() < cap) slot_cid_.resize(cap, kNone);

        const bool hasConnected = !connected_lists_.empty();
        std::uint64_t affectedConnMask = 0ULL;
        bool affectedConnOverflow = false;
        std::uint16_t neededConnRadius = 0;
        if (hasConnected) {
            if (conn_bfs_stamp_.size() < cap) conn_bfs_stamp_.resize(cap, 0);
            if (++conn_bfs_epoch_ == 0) {
                std::fill(conn_bfs_stamp_.begin(), conn_bfs_stamp_.end(), 0);
                conn_bfs_epoch_ = 1;
            }
            conn_bfs_queue_.clear();
        }

        for (const std::uint32_t slot : dirty) {
            const TypeId oldType = slot_type_[slot];
            const bool alive = state.slotAlive(slot);
            const TypeId newType = alive ? state.typeAtSlot(slot) : kNoType;
            const std::uint64_t dmask = state.dirtyMaskAtSlot(slot);

            // 1. Update SingleNodeLists.
            if (oldType != kNoType && oldType != newType && oldType < single_by_type_.size()) {
                for (const auto listId : single_by_type_[oldType]) {
                    auto& lst = single_lists_[listId];
                    const std::size_t prevSz = lst.size();
                    const std::size_t prevB = lst.boundParticles().size();
                    removeSingleSlot(lst, slot);
                    if (lst.size() != prevSz || lst.boundParticles().size() != prevB) {
                        markSingleListDirty(listId);
                    }
                }
            }
            const bool typeChanged = (oldType != newType);
            const bool siteOnlyMask = !typeChanged &&
                ((dmask & (GenericGraphState::kDirtyLifeMask | GenericGraphState::kDirtyCompMask |
                           (1ULL << 59))) == 0);
            if (newType != kNoType && newType < single_by_type_.size()) {
                if (siteOnlyMask) {
                    const auto& bySite = single_by_type_site_[newType];
                    const std::uint64_t siteBits = dmask & ((1ULL << 59) - 1ULL);
                    std::uint64_t bits = siteBits;
                    while (bits != 0) {
                        const unsigned s = detail::ctz64(bits);
                        bits &= bits - 1;
                        if (s >= bySite.size()) continue;
                        for (const auto listId : bySite[s]) {
                            auto& lst = single_lists_[listId];
                            const std::size_t prevSz = lst.size();
                            const std::size_t prevB = lst.boundParticles().size();
                            syncSingleSlot(lst, slot, state, true);
                            if (lst.size() != prevSz || lst.boundParticles().size() != prevB) {
                                markSingleListDirty(listId);
                            }
                        }
                    }
                    if ((dmask & GenericGraphState::kDirtyBoundMask) != 0 &&
                        newType < single_bound_by_type_.size()) {
                        for (const auto listId : single_bound_by_type_[newType]) {
                            auto& lst = single_lists_[listId];
                            if ((siteBits & lst.watched_mask) != 0) continue;
                            const std::size_t prevSz = lst.size();
                            const std::size_t prevB = lst.boundParticles().size();
                            syncSingleSlot(lst, slot, state, true);
                            if (lst.size() != prevSz || lst.boundParticles().size() != prevB) {
                                markSingleListDirty(listId);
                            }
                        }
                    }
                } else {
                    for (const auto listId : single_by_type_[newType]) {
                        auto& lst = single_lists_[listId];
                        if (typeChanged || (dmask & lst.watched_mask) != 0) {
                            const std::size_t prevSz = lst.size();
                            const std::size_t prevB = lst.boundParticles().size();
                            syncSingleSlot(lst, slot, state, true);
                            if (lst.size() != prevSz || lst.boundParticles().size() != prevB) {
                                markSingleListDirty(listId);
                            }
                        }
                    }
                }
            }

            if (hasComplexPairs) {
                const std::uint32_t oldCid = slot_cid_[slot];
                const std::uint32_t newCid = (alive && state.anySiteBoundAtSlot(slot))
                    ? state.complexIdAtSlot(slot) : kNone;
                if (oldType != kNoType && oldType != newType && oldType < complex_lists_by_type_.size()) {
                    for (const auto listId : complex_lists_by_type_[oldType]) {
                        auto& lst = single_lists_[listId];
                        const std::uint16_t oldM = (slot < lst.slot_mult.size()) ? lst.slot_mult[slot] : 0;
                        if (oldM != 0) {
                            if (oldCid != kNone) applyComplexDelta(listId, oldCid, -static_cast<std::int32_t>(oldM));
                            lst.slot_mult[slot] = 0;
                        }
                    }
                }
                if (newType != kNoType && newType < complex_lists_by_type_.size()) {
                    for (const auto listId : complex_lists_by_type_[newType]) {
                        auto& lst = single_lists_[listId];
                        const std::uint16_t oldM = (slot < lst.slot_mult.size()) ? lst.slot_mult[slot] : 0;
                        const std::uint16_t newM = (newCid != kNone) ? lst.currentSlotMult(slot) : 0;
                        if (oldCid == newCid) {
                            if (newCid != kNone && newM != oldM) {
                                applyComplexDelta(listId, newCid,
                                    static_cast<std::int32_t>(newM) - static_cast<std::int32_t>(oldM));
                            }
                        } else {
                            if (oldCid != kNone && oldM != 0) {
                                applyComplexDelta(listId, oldCid, -static_cast<std::int32_t>(oldM));
                            }
                            if (newCid != kNone && newM != 0) {
                                applyComplexDelta(listId, newCid, static_cast<std::int32_t>(newM));
                            }
                        }
                        if (newM != oldM) {
                            if (lst.slot_mult.size() <= slot) lst.slot_mult.resize(cap, 0);
                            lst.slot_mult[slot] = newM;
                        }
                    }
                }
                slot_cid_[slot] = newCid;
            }

            // 2. Update SimpleBondLists.
            if (oldType != kNoType && oldType != newType && oldType < bond_a_by_type_.size()) {
                for (const auto blId : bond_a_by_type_[oldType]) {
                    auto& bl = bond_lists_[blId];
                    const std::size_t prevSz = bl.size();
                    for (const auto sA : bl.aSites) {
                        removeHalfBond(bl, slot, sA);
                    }
                    if (bl.size() != prevSz) markBondListDirty(blId);
                }
            }
            if (newType != kNoType) {
                const bool bondSiteOnly = !typeChanged &&
                    ((dmask & (GenericGraphState::kDirtyLifeMask | GenericGraphState::kDirtyCompMask |
                               (1ULL << 59))) == 0);
                if (newType < bond_a_by_type_.size()) {
                    if (bondSiteOnly) {
                        const auto& bySiteA = bond_a_by_type_site_[newType];
                        std::uint64_t bits = dmask & ((1ULL << 59) - 1ULL);
                        while (bits != 0) {
                            const unsigned s = detail::ctz64(bits);
                            bits &= bits - 1;
                            if (s >= bySiteA.size()) continue;
                            for (const auto blId : bySiteA[s]) {
                                auto& bl = bond_lists_[blId];
                                const std::size_t prevSz = bl.size();
                                if (!bl.dupA) {
                                    syncHalfBondKnownAliveType(bl, slot, bl.aPatSite, state);
                                } else {
                                    for (const auto sA : bl.aSites) syncHalfBondKnownAliveType(bl, slot, sA, state);
                                }
                                if (bl.size() != prevSz) markBondListDirty(blId);
                            }
                        }
                    } else {
                        for (const auto blId : bond_a_by_type_[newType]) {
                            auto& bl = bond_lists_[blId];
                            if (typeChanged || (dmask & bl.watched_a_mask) != 0) {
                                const std::size_t prevSz = bl.size();
                                if (!bl.dupA) {
                                    syncHalfBondKnownAliveType(bl, slot, bl.aPatSite, state);
                                } else {
                                    for (const auto sA : bl.aSites) syncHalfBondKnownAliveType(bl, slot, sA, state);
                                }
                                if (bl.size() != prevSz) markBondListDirty(blId);
                            }
                        }
                    }
                }
                if (state.anySiteBoundAtSlot(slot) && newType < bond_b_by_type_.size()) {
                    const std::size_t baseB = state.slotBase(slot);
                    auto syncBondB = [&](std::uint32_t blId) {
                        auto& bl = bond_lists_[blId];
                        const std::size_t prevSz = bl.size();
                        if (!bl.dupB) {
                            const auto bi = state.bondAtOffset(baseB + bl.bPatSite);
                            if (bi.particle.valid() && bi.particle.index != slot && state.alive(bi.particle)) {
                                const std::uint32_t slotA = bi.particle.index;
                                if (state.typeAtSlot(slotA) == bl.nodeA.molecule_type &&
                                    ((!bl.dupA && bi.site == bl.aPatSite) ||
                                     (bl.dupA && bi.site < bl.aSiteMask.size() && bl.aSiteMask[bi.site]))) {
                                    syncHalfBondKnownAliveType(bl, slotA, bi.site, state);
                                }
                            }
                        } else {
                            for (const auto sB : bl.bSites) {
                                const auto bi = state.bondAtOffset(baseB + sB);
                                if (!bi.particle.valid() || bi.particle.index == slot) continue;
                                if (!state.alive(bi.particle)) continue;
                                const std::uint32_t slotA = bi.particle.index;
                                if (state.typeAtSlot(slotA) != bl.nodeA.molecule_type) continue;
                                if ((!bl.dupA && bi.site == bl.aPatSite) ||
                                    (bl.dupA && bi.site < bl.aSiteMask.size() && bl.aSiteMask[bi.site])) {
                                    syncHalfBondKnownAliveType(bl, slotA, bi.site, state);
                                }
                            }
                        }
                        if (bl.size() != prevSz) markBondListDirty(blId);
                    };
                    if (bondSiteOnly) {
                        const auto& bySiteB = bond_b_by_type_site_[newType];
                        std::uint64_t bits = dmask & ((1ULL << 59) - 1ULL);
                        while (bits != 0) {
                            const unsigned s = detail::ctz64(bits);
                            bits &= bits - 1;
                            if (s >= bySiteB.size()) continue;
                            for (const auto blId : bySiteB[s]) syncBondB(blId);
                        }
                    } else {
                        for (const auto blId : bond_b_by_type_[newType]) {
                            auto& bl = bond_lists_[blId];
                            if (typeChanged || (dmask & bl.watched_b_mask) != 0) syncBondB(blId);
                        }
                    }
                }
            }

            // 3. Seed bounded BFS for ConnectedPatternLists only if dirty slot matches an involved type/site.
            if (hasConnected) {
                bool slotAffectsAnyConn = false;
                auto markConnAffected = [&](std::uint32_t clId) {
                    slotAffectsAnyConn = true;
                    const auto r = connected_lists_[clId].radius;
                    if (r > neededConnRadius) neededConnRadius = r;
                    if (clId < 64) affectedConnMask |= (1ULL << clId);
                    else affectedConnOverflow = true;
                };
                if (oldType != kNoType && oldType != newType) {
                    if (oldType < conn_by_anchor_type_.size()) {
                        for (const auto clId : conn_by_anchor_type_[oldType]) {
                            auto& cl = connected_lists_[clId];
                            const std::size_t prevSz = cl.size();
                            cl.removeAllForSlot(slot);
                            if (cl.size() != prevSz) markConnListDirty(clId);
                        }
                    }
                    if (oldType < conn_by_involved_type_.size()) {
                        for (const auto clId : conn_by_involved_type_[oldType]) markConnAffected(clId);
                    }
                }
                if (newType != kNoType && newType < conn_by_involved_type_.size()) {
                    if (siteOnlyMask) {
                        const auto& bySite = conn_by_type_site_[newType];
                        std::uint64_t bits = dmask & ((1ULL << 59) - 1ULL);
                        while (bits != 0) {
                            const unsigned s = detail::ctz64(bits);
                            bits &= bits - 1;
                            if (s >= bySite.size()) continue;
                            for (const auto clId : bySite[s]) markConnAffected(clId);
                        }
                    } else {
                        for (const auto clId : conn_by_involved_type_[newType]) {
                            const auto& cl = connected_lists_[clId];
                            if (typeChanged || (dmask & cl.watched_mask_by_type[newType]) != 0ULL) {
                                markConnAffected(clId);
                            }
                        }
                    }
                }
                if (alive && slotAffectsAnyConn && conn_bfs_stamp_[slot] != conn_bfs_epoch_) {
                    conn_bfs_stamp_[slot] = conn_bfs_epoch_;
                    conn_bfs_queue_.push_back({slot, 0});
                }
            }
            slot_type_[slot] = newType;
        }

        // Expand shared radius-bounded neighborhood around affected dirty slots and sync affected anchors.
        if (hasConnected && !conn_bfs_queue_.empty()) {
            const std::uint32_t ep = conn_bfs_epoch_;
            for (std::size_t head = 0; head < conn_bfs_queue_.size(); ++head) {
                const auto [cur, dist] = conn_bfs_queue_[head];
                if (dist >= neededConnRadius) continue;
                if (!state.anySiteBoundAtSlot(cur)) continue;
                const TypeId ct = state.typeAtSlot(cur);
                const auto* mt = (ct < types_by_id_.size()) ? types_by_id_[ct] : nullptr;
                if (!mt) continue;
                const std::uint16_t nSites = static_cast<std::uint16_t>(mt->sites.size());
                const std::size_t base = state.slotBase(cur);
                for (std::uint16_t s = 0; s < nSites; ++s) {
                    const auto bi = state.bondAtOffset(base + s);
                    if (!bi.particle.valid() || !state.alive(bi.particle)) continue;
                    const std::uint32_t nb = bi.particle.index;
                    if (conn_bfs_stamp_[nb] != ep) {
                        conn_bfs_stamp_[nb] = ep;
                        conn_bfs_queue_.push_back({nb, static_cast<std::uint16_t>(dist + 1)});
                    }
                }
            }
            for (const auto& [slot, dist] : conn_bfs_queue_) {
                const TypeId t = state.typeAtSlot(slot);
                if (t >= conn_by_anchor_type_.size()) continue;
                for (const auto clId : conn_by_anchor_type_[t]) {
                    if (!affectedConnOverflow && (clId >= 64 || ((affectedConnMask & (1ULL << clId)) == 0ULL))) {
                        continue;
                    }
                    auto& cl = connected_lists_[clId];
                    if (dist <= cl.radius) {
                        const std::size_t prevSz = cl.size();
                        syncConnectedAnchor(cl, slot, state);
                        if (cl.size() != prevSz) markConnListDirty(clId);
                    }
                }
            }
        }
        if (hasComplexPairs) {
            for (const std::uint32_t slot : state.complexMovedSlots()) {
                if (slot >= slot_cid_.size()) continue;
                const std::uint32_t oldCid = slot_cid_[slot];
                const bool alive = state.slotAlive(slot);
                const std::uint32_t newCid = (alive && state.anySiteBoundAtSlot(slot))
                    ? state.complexIdAtSlot(slot) : kNone;
                if (oldCid == newCid) continue;
                const TypeId t = slot_type_[slot];
                if (t != kNoType && t < complex_lists_by_type_.size()) {
                    for (const auto listId : complex_lists_by_type_[t]) {
                        auto& lst = single_lists_[listId];
                        const std::uint16_t m = (slot < lst.slot_mult.size()) ? lst.slot_mult[slot] : 0;
                        if (m != 0) {
                            if (oldCid != kNone) applyComplexDelta(listId, oldCid, -static_cast<std::int32_t>(m));
                            if (newCid != kNone) applyComplexDelta(listId, newCid, static_cast<std::int32_t>(m));
                            else lst.slot_mult[slot] = 0;
                        }
                    }
                }
                slot_cid_[slot] = newCid;
            }
            state.clearComplexMovedSlots();
        }
        state.clearDirtySlots();
    }

    const SingleNodeList& singleList(std::uint32_t id) const noexcept { return single_lists_[id]; }
    const SimpleBondList& bondList(std::uint32_t id) const noexcept { return bond_lists_[id]; }
    const ConnectedPatternList& connectedList(std::uint32_t id) const noexcept { return connected_lists_[id]; }
    std::size_t singleListCount() const noexcept { return single_lists_.size(); }
    std::size_t bondListCount() const noexcept { return bond_lists_.size(); }
    std::size_t connectedListCount() const noexcept { return connected_lists_.size(); }
    const std::vector<std::uint32_t>& lastDirtySingleLists() const noexcept { return dirty_single_lists_; }
    const std::vector<std::uint32_t>& lastDirtyBondLists() const noexcept { return dirty_bond_lists_; }
    const std::vector<std::uint32_t>& lastDirtyConnectedLists() const noexcept { return dirty_conn_lists_; }

private:
    static bool containsState(const std::vector<std::int32_t>& states, std::int32_t val) noexcept {
        return std::find(states.begin(), states.end(), val) != states.end();
    }

    static bool siteConstraintMatchesAtOffset(const PatternIR::SiteConstraint& c,
                                              std::size_t base,
                                              std::uint16_t site,
                                              const GenericGraphState& state) noexcept {
        const std::size_t off = base + site;
        switch (c.kind) {
            case PatternIR::SiteConstraintKind::State:
                return state.siteStateAtOffset(off) == c.state;
            case PatternIR::SiteConstraintKind::StateSet:
                return containsState(c.states, state.siteStateAtOffset(off));
            case PatternIR::SiteConstraintKind::Free:
                return !state.boundAtOffset(off);
            case PatternIR::SiteConstraintKind::Bound:
                return state.boundAtOffset(off);
        }
        return false;
    }

    static bool nodeMatchesCompact(const CompactNodeMatcher& cm,
                                   const PatternIR::Node& fallbackNode,
                                   std::uint32_t slot,
                                   const GenericGraphState& state) noexcept {
        if (cm.has_comp && state.compartmentAtSlot(slot) != cm.req_comp) return false;
        if (cm.overflow) return nodeMatchesSlotKnownType(fallbackNode, slot, state);
        const std::uint8_t n = cm.count;
        if (n == 0) return true;
        const std::size_t base = state.slotBase(slot);
        for (std::uint8_t i = 0; i < n; ++i) {
            const auto& c = cm.inline_c[i];
            const std::size_t off = base + c.site;
            if (c.kind == 0) {
                if (state.siteStateAtOffset(off) != c.state) return false;
            } else if (c.kind == 1) {
                if (state.boundAtOffset(off)) return false;
            } else if (c.kind == 2) {
                if (!state.boundAtOffset(off)) return false;
            } else {
                if (!containsState(fallbackNode.constraints[c.fallback_idx].states,
                                   state.siteStateAtOffset(off))) {
                    return false;
                }
            }
        }
        return true;
    }

    static bool nodeMatchesSlotKnownType(const PatternIR::Node& node,
                                         std::uint32_t slot,
                                         const GenericGraphState& state) noexcept {
        if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) {
            return false;
        }
        if (node.constraints.empty()) return true;
        const std::size_t base = state.slotBase(slot);
        for (const auto& c : node.constraints) {
            if (!siteConstraintMatchesAtOffset(c, base, static_cast<std::uint16_t>(c.site), state)) {
                return false;
            }
        }
        return true;
    }

    static bool concreteSiteSatisfiesAtOffset(const PatternIR::Node& node,
                                              const NodeSpec& spec,
                                              std::uint16_t patSite,
                                              std::uint16_t concSite,
                                              std::size_t base,
                                              const GenericGraphState& state) noexcept {
        for (const auto ci : spec.constraints_by_site[patSite]) {
            if (!siteConstraintMatchesAtOffset(node.constraints[ci], base, concSite, state)) {
                return false;
            }
        }
        return true;
    }

    static NodeSpec buildNodeSpec(const PatternIR& pattern,
                                  std::size_t nodeIdx,
                                  const MoleculeTypeIR& type) {
        NodeSpec spec;
        spec.total_sites = static_cast<std::uint16_t>(type.sites.size());
        const auto& node = pattern.nodes[nodeIdx];
        for (const auto& c : node.constraints) {
            spec.mentioned.push_back(static_cast<std::uint16_t>(c.site));
        }
        for (const auto s : node.mentioned_sites) {
            spec.mentioned.push_back(static_cast<std::uint16_t>(s));
        }
        for (const auto& b : pattern.bonds) {
            if (b.first == nodeIdx) spec.mentioned.push_back(static_cast<std::uint16_t>(b.first_site));
            if (b.second == nodeIdx) spec.mentioned.push_back(static_cast<std::uint16_t>(b.second_site));
        }
        std::sort(spec.mentioned.begin(), spec.mentioned.end());
        spec.mentioned.erase(std::unique(spec.mentioned.begin(), spec.mentioned.end()), spec.mentioned.end());
        spec.constraints_by_site.resize(spec.total_sites);
        for (std::size_t ci = 0; ci < node.constraints.size(); ++ci) {
            spec.constraints_by_site[node.constraints[ci].site].push_back(ci);
        }
        spec.same_name_sites.resize(spec.total_sites);
        spec.same_name_mask.assign(spec.total_sites, 0ULL);
        for (std::uint16_t ps = 0; ps < spec.total_sites; ++ps) {
            const auto& name = type.sites[ps].name;
            std::uint64_t m = 0ULL;
            for (std::uint16_t cs = 0; cs < spec.total_sites; ++cs) {
                if (type.sites[cs].name == name) {
                    spec.same_name_sites[ps].push_back(cs);
                    if (cs < 64) m |= (1ULL << cs);
                }
            }
            spec.same_name_mask[ps] = m;
        }
        return spec;
    }

    static bool sameNodeDef(const PatternIR::Node& a, const PatternIR::Node& b) {
        if (a.molecule_type != b.molecule_type || a.compartment != b.compartment ||
            a.constraints.size() != b.constraints.size() ||
            a.mentioned_sites != b.mentioned_sites) {
            return false;
        }
        for (std::size_t i = 0; i < a.constraints.size(); ++i) {
            const auto& ca = a.constraints[i];
            const auto& cb = b.constraints[i];
            if (ca.kind != cb.kind || ca.site != cb.site || ca.state != cb.state ||
                ca.states != cb.states) {
                return false;
            }
        }
        return true;
    }

    static bool sameSingleNodeKey(const SingleNodeList& existing,
                                  const PatternIR::Node& node,
                                  bool dup,
                                  const std::vector<std::uint16_t>* relSites) {
        if (existing.dup_sites != dup) return false;
        if (!sameNodeDef(existing.node, node)) return false;
        if (dup) {
            const bool wantRel = (relSites != nullptr);
            if (existing.has_rel_filter != wantRel) return false;
            if (wantRel && existing.relevant_sites != *relSites) return false;
        }
        return true;
    }

    static void removeFastVec(std::vector<ParticleId>& vec,
                              std::vector<std::uint32_t>& posBySlot,
                              std::uint32_t slot) noexcept {
        if (slot >= posBySlot.size()) return;
        const std::uint32_t pos = posBySlot[slot];
        if (pos == kNone) return;
        const std::uint32_t last = static_cast<std::uint32_t>(vec.size() - 1);
        if (pos != last) {
            const ParticleId moved = vec[last];
            vec[pos] = moved;
            posBySlot[moved.index] = pos;
        }
        vec.pop_back();
        posBySlot[slot] = kNone;
    }

    static void upsertFastVec(std::vector<ParticleId>& vec,
                              std::vector<std::uint32_t>& posBySlot,
                              std::uint32_t slot,
                              ParticleId p) {
        if (slot >= posBySlot.size()) posBySlot.resize(static_cast<std::size_t>(slot) + 1, kNone);
        const std::uint32_t pos = posBySlot[slot];
        if (pos == kNone) {
            posBySlot[slot] = static_cast<std::uint32_t>(vec.size());
            vec.push_back(p);
        } else {
            vec[pos] = p;
        }
    }

    void removeSingleSlot(SingleNodeList& lst, std::uint32_t slot) {
        if (!lst.dup_sites) {
            removeFastVec(lst.fast_particles, lst.fast_pos, slot);
            removeFastVec(lst.fast_bound, lst.fast_bound_pos, slot);
        } else {
            lst.dup_pool.removeAllForSlot(slot);
            lst.dup_bound.removeAllForSlot(slot);
        }
    }

    template <class Callback>
    void enumerateDupSiteMaps(const PatternIR::Node& node,
                              const NodeSpec& spec,
                              std::uint32_t slot,
                              const GenericGraphState& state,
                              Callback&& onMap) const {
        if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) {
            return;
        }
        const std::size_t base = state.slotBase(slot);
        const std::size_t totalSites = spec.total_sites;
        std::array<std::uint16_t, 16> smapStack{};
        std::array<std::uint8_t, 16> usedStack{};
        std::vector<std::uint16_t> smapHeap;
        std::vector<std::uint8_t> usedHeap;
        std::uint16_t* smap = smapStack.data();
        std::uint8_t* used = usedStack.data();
        if (totalSites > smapStack.size()) {
            smapHeap.resize(totalSites, 0);
            usedHeap.resize(totalSites, 0);
            smap = smapHeap.data();
            used = usedHeap.data();
        }
        for (std::size_t s = 0; s < totalSites; ++s) smap[s] = static_cast<std::uint16_t>(s);
        if (spec.mentioned.empty()) {
            onMap(smap, totalSites);
            return;
        }
        if (spec.mentioned.size() == 2) {
            const std::uint16_t p0 = spec.mentioned[0];
            const std::uint16_t p1 = spec.mentioned[1];
            for (const std::uint16_t c0 : spec.same_name_sites[p0]) {
                if (!concreteSiteSatisfiesAtOffset(node, spec, p0, c0, base, state)) continue;
                smap[p0] = c0;
                used[c0] = 1;
                for (const std::uint16_t c1 : spec.same_name_sites[p1]) {
                    if (used[c1]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, p1, c1, base, state)) continue;
                    smap[p1] = c1;
                    onMap(smap, totalSites);
                }
                used[c0] = 0;
            }
            return;
        }
        struct Rec {
            const PatternIR::Node& node;
            const NodeSpec& spec;
            std::size_t base;
            const GenericGraphState& state;
            std::uint16_t* smap;
            std::uint8_t* used;
            std::size_t totalSites;
            Callback& onMap;
            void run(std::size_t idx) const {
                if (idx == spec.mentioned.size()) {
                    onMap(smap, totalSites);
                    return;
                }
                const std::uint16_t ps = spec.mentioned[idx];
                for (const std::uint16_t cs : spec.same_name_sites[ps]) {
                    if (used[cs]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, ps, cs, base, state)) continue;
                    smap[ps] = cs;
                    used[cs] = 1;
                    run(idx + 1);
                    used[cs] = 0;
                }
            }
        };
        Rec{node, spec, base, state, smap, used, totalSites, onMap}.run(0);
    }

    void syncSingleSlot(SingleNodeList& lst, std::uint32_t slot,
                        const GenericGraphState& state, bool knownAliveAndType) {
        const bool aliveAndType = knownAliveAndType ||
            (state.slotAlive(slot) && state.typeAtSlot(slot) == lst.node.molecule_type);
        if (!aliveAndType) {
            removeSingleSlot(lst, slot);
            return;
        }
        const ParticleId p = state.particleAtSlot(slot);
        const bool isBound = lst.track_bound && state.anySiteBoundAtSlot(slot);
        if (!lst.dup_sites) {
            if (nodeMatchesCompact(lst.compact_node, lst.node, slot, state)) {
                upsertFastVec(lst.fast_particles, lst.fast_pos, slot, p);
                if (lst.track_bound) {
                    if (isBound) upsertFastVec(lst.fast_bound, lst.fast_bound_pos, slot, p);
                    else removeFastVec(lst.fast_bound, lst.fast_bound_pos, slot);
                }
            } else {
                removeFastVec(lst.fast_particles, lst.fast_pos, slot);
                if (lst.track_bound) removeFastVec(lst.fast_bound, lst.fast_bound_pos, slot);
            }
            return;
        }

        // Duplicate-site single-node update.
        lst.dup_pool.removeAllForSlot(slot);
        lst.dup_bound.removeAllForSlot(slot);
        if (lst.spec.mentioned.size() == 1) {
            if (lst.node.compartment.has_value() &&
                state.compartmentAtSlot(slot) != *lst.node.compartment) {
                return;
            }
            const std::uint16_t ps = lst.spec.mentioned[0];
            const std::size_t base = state.slotBase(slot);
            for (const std::uint16_t cs : lst.spec.same_name_sites[ps]) {
                if (concreteSiteSatisfiesAtOffset(lst.node, lst.spec, ps, cs, base, state)) {
                    lst.dup_pool.addConcreteSite(slot, p, cs);
                    if (isBound) lst.dup_bound.addParticleOnly(slot, p);
                    if (!lst.single_site_relevant) break;
                }
            }
            return;
        }
        if (lst.has_rel_filter && lst.relevant_sites.empty()) {
            bool found = false;
            enumerateDupSiteMaps(lst.node, lst.spec, slot, state,
                                 [&](const std::uint16_t* smap, std::size_t len) {
                                     if (found) return;
                                     found = true;
                                     lst.dup_pool.addSiteMap(slot, p, smap, len);
                                     if (isBound) lst.dup_bound.addParticleOnly(slot, p);
                                 });
        } else if (lst.has_rel_filter) {
            const std::size_t relLen = lst.relevant_sites.size();
            std::array<std::uint16_t, 16> keyStack{};
            std::vector<std::uint16_t> keyHeap;
            std::uint16_t* key = keyStack.data();
            if (relLen > keyStack.size()) {
                keyHeap.resize(relLen);
                key = keyHeap.data();
            }
            seen_rel_scratch_.clear();
            enumerateDupSiteMaps(lst.node, lst.spec, slot, state,
                                 [&](const std::uint16_t* smap, std::size_t len) {
                                     for (std::size_t ri = 0; ri < relLen; ++ri) {
                                         const auto rs = lst.relevant_sites[ri];
                                         key[ri] = rs < len ? smap[rs] : rs;
                                     }
                                     bool dup = false;
                                     for (std::size_t off = 0; off < seen_rel_scratch_.size(); off += relLen) {
                                         bool eq = true;
                                         for (std::size_t ri = 0; ri < relLen; ++ri) {
                                             if (seen_rel_scratch_[off + ri] != key[ri]) { eq = false; break; }
                                         }
                                         if (eq) { dup = true; break; }
                                     }
                                     if (!dup) {
                                         seen_rel_scratch_.insert(seen_rel_scratch_.end(), key, key + relLen);
                                         lst.dup_pool.addSiteMap(slot, p, smap, len);
                                         if (isBound) lst.dup_bound.addParticleOnly(slot, p);
                                     }
                                 });
        } else {
            enumerateDupSiteMaps(lst.node, lst.spec, slot, state,
                                 [&](const std::uint16_t* smap, std::size_t len) {
                                     lst.dup_pool.addSiteMap(slot, p, smap, len);
                                     if (isBound) lst.dup_bound.addParticleOnly(slot, p);
                                 });
        }
    }

    void removeHalfBond(SimpleBondList& bl, std::uint32_t slotA, std::uint16_t sA) noexcept {
        const std::size_t hb = static_cast<std::size_t>(slotA) * stride_ + sA;
        if (hb >= bl.pos_by_hb.size()) return;
        const std::uint32_t pos = bl.pos_by_hb[hb];
        if (pos == kNone) return;
        const std::uint32_t last = static_cast<std::uint32_t>(bl.hits.size() - 1);
        if (pos != last) {
            const auto moved = bl.hits[last];
            bl.hits[pos] = moved;
            const std::size_t movedHb = static_cast<std::size_t>(moved.pA.index) * stride_ + moved.sA;
            bl.pos_by_hb[movedHb] = pos;
        }
        bl.hits.pop_back();
        bl.pos_by_hb[hb] = kNone;
    }

    void syncHalfBondKnownAliveType(SimpleBondList& bl, std::uint32_t slotA, std::uint16_t sA,
                                    const GenericGraphState& state) {
        const std::size_t baseA = state.slotBase(slotA);
        const auto bi = state.bondAtOffset(baseA + sA);
        if (!bi.particle.valid() || bi.particle.index == slotA) {
            removeHalfBond(bl, slotA, sA);
            return;
        }
        bool valid = false;
        SimpleBondHit hit{};
        if (((!bl.dupB && bi.site == bl.bPatSite) ||
             (bl.dupB && bi.site < bl.bSiteMask.size() && bl.bSiteMask[bi.site])) &&
            state.alive(bi.particle) &&
            state.typeAtSlot(bi.particle.index) == bl.nodeB.molecule_type &&
            (!bl.hasCompA || state.compartmentAtSlot(slotA) == bl.reqCompA) &&
            (!bl.hasCompB || state.compartmentAtSlot(bi.particle.index) == bl.reqCompB) &&
            (bl.dupA
                 ? concreteSiteSatisfiesAtOffset(bl.nodeA, bl.specA, bl.aPatSite, sA, baseA, state)
                 : nodeMatchesCompact(bl.compactA, bl.nodeA, slotA, state))) {
            const std::uint32_t slotB = bi.particle.index;
            const bool bOk = bl.dupB
                ? concreteSiteSatisfiesAtOffset(bl.nodeB, bl.specB, bl.bPatSite, bi.site,
                                                state.slotBase(slotB), state)
                : nodeMatchesCompact(bl.compactB, bl.nodeB, slotB, state);
            if (bOk) {
                valid = true;
                hit = SimpleBondHit{state.particleAtSlot(slotA), bi.particle, sA, bi.site};
            }
        }
        if (!valid) {
            removeHalfBond(bl, slotA, sA);
            return;
        }
        const std::size_t hb = static_cast<std::size_t>(slotA) * stride_ + sA;
        if (hb >= bl.pos_by_hb.size()) bl.pos_by_hb.resize(hb + 1, kNone);
        const std::uint32_t pos = bl.pos_by_hb[hb];
        if (pos == kNone) {
            bl.pos_by_hb[hb] = static_cast<std::uint32_t>(bl.hits.size());
            bl.hits.push_back(hit);
        } else {
            bl.hits[pos] = hit;
        }
    }

    void syncHalfBond(SimpleBondList& bl, std::uint32_t slotA, std::uint16_t sA,
                      const GenericGraphState& state) {
        if (!state.slotAlive(slotA) || state.typeAtSlot(slotA) != bl.nodeA.molecule_type) {
            removeHalfBond(bl, slotA, sA);
            return;
        }
        syncHalfBondKnownAliveType(bl, slotA, sA, state);
    }

    template <class Callback>
    void enumerateDupSiteMapsPinned(const PatternIR::Node& node,
                                    const NodeSpec& spec,
                                    std::uint32_t slot,
                                    const GenericGraphState& state,
                                    bool hasPinned,
                                    std::uint16_t pinnedPatSite,
                                    std::uint16_t pinnedConcSite,
                                    Callback&& onMap) const {
        if (node.compartment.has_value() && state.compartmentAtSlot(slot) != *node.compartment) {
            return;
        }
        const std::size_t base = state.slotBase(slot);
        const std::size_t totalSites = spec.total_sites;
        std::array<std::uint16_t, 16> smapStack{};
        std::array<std::uint8_t, 16> usedStack{};
        std::vector<std::uint16_t> smapHeap;
        std::vector<std::uint8_t> usedHeap;
        std::uint16_t* smap = smapStack.data();
        std::uint8_t* used = usedStack.data();
        if (totalSites > smapStack.size()) {
            smapHeap.resize(totalSites, 0);
            usedHeap.resize(totalSites, 0);
            smap = smapHeap.data();
            used = usedHeap.data();
        }
        for (std::size_t s = 0; s < totalSites; ++s) smap[s] = static_cast<std::uint16_t>(s);
        if (hasPinned) {
            if (pinnedPatSite >= totalSites || pinnedConcSite >= totalSites) return;
            if (pinnedConcSite < 64) {
                if ((spec.same_name_mask[pinnedPatSite] & (1ULL << pinnedConcSite)) == 0ULL) return;
            } else {
                const auto& allowed = spec.same_name_sites[pinnedPatSite];
                if (std::find(allowed.begin(), allowed.end(), pinnedConcSite) == allowed.end()) return;
            }
            if (!concreteSiteSatisfiesAtOffset(node, spec, pinnedPatSite, pinnedConcSite, base, state)) return;
            smap[pinnedPatSite] = pinnedConcSite;
            used[pinnedConcSite] = 1;
        }
        if (spec.mentioned.empty()) {
            onMap(smap, totalSites);
            return;
        }
        if (spec.mentioned.size() == 1) {
            const std::uint16_t ps = spec.mentioned[0];
            if (hasPinned && ps == pinnedPatSite) {
                onMap(smap, totalSites);
                return;
            }
            for (const std::uint16_t cs : spec.same_name_sites[ps]) {
                if (used[cs]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, ps, cs, base, state)) continue;
                smap[ps] = cs;
                onMap(smap, totalSites);
            }
            return;
        }
        if (spec.mentioned.size() == 2) {
            const std::uint16_t p0 = spec.mentioned[0];
            const std::uint16_t p1 = spec.mentioned[1];
            const bool pin0 = hasPinned && pinnedPatSite == p0;
            const bool pin1 = hasPinned && pinnedPatSite == p1;
            if (pin0 && pin1) {
                onMap(smap, totalSites);
                return;
            }
            if (pin0) {
                for (const std::uint16_t c1 : spec.same_name_sites[p1]) {
                    if (used[c1]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, p1, c1, base, state)) continue;
                    smap[p1] = c1;
                    onMap(smap, totalSites);
                }
                return;
            }
            if (pin1) {
                for (const std::uint16_t c0 : spec.same_name_sites[p0]) {
                    if (used[c0]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, p0, c0, base, state)) continue;
                    smap[p0] = c0;
                    onMap(smap, totalSites);
                }
                return;
            }
            for (const std::uint16_t c0 : spec.same_name_sites[p0]) {
                if (used[c0]) continue;
                if (!concreteSiteSatisfiesAtOffset(node, spec, p0, c0, base, state)) continue;
                smap[p0] = c0;
                used[c0] = 1;
                for (const std::uint16_t c1 : spec.same_name_sites[p1]) {
                    if (used[c1]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, p1, c1, base, state)) continue;
                    smap[p1] = c1;
                    onMap(smap, totalSites);
                }
                used[c0] = 0;
            }
            return;
        }
        struct Rec {
            const PatternIR::Node& node;
            const NodeSpec& spec;
            std::size_t base;
            const GenericGraphState& state;
            bool hasPinned;
            std::uint16_t pinnedPat;
            std::uint16_t* smap;
            std::uint8_t* used;
            std::size_t totalSites;
            Callback& onMap;
            void run(std::size_t idx) const {
                if (idx == spec.mentioned.size()) {
                    onMap(smap, totalSites);
                    return;
                }
                const std::uint16_t ps = spec.mentioned[idx];
                if (hasPinned && ps == pinnedPat) {
                    run(idx + 1);
                    return;
                }
                for (const std::uint16_t cs : spec.same_name_sites[ps]) {
                    if (used[cs]) continue;
                    if (!concreteSiteSatisfiesAtOffset(node, spec, ps, cs, base, state)) continue;
                    smap[ps] = cs;
                    used[cs] = 1;
                    run(idx + 1);
                    used[cs] = 0;
                }
            }
        };
        Rec{node, spec, base, state, hasPinned, pinnedPatSite, smap, used, totalSites, onMap}.run(0);
    }

    void syncConnectedAnchor(ConnectedPatternList& cl, std::uint32_t anchorSlot,
                             const GenericGraphState& state) {
        cl.removeAllForSlot(anchorSlot);
        if (!state.slotAlive(anchorSlot) ||
            state.typeAtSlot(anchorSlot) != cl.anchor_type ||
            !state.anySiteBoundAtSlot(anchorSlot)) {
            return;
        }
        // Early anchor reject before initializing site-map scratch or recursing.
        const std::uint16_t aNodeIdx = cl.anchor_node;
        if (!cl.node_dup[aNodeIdx] &&
            !nodeMatchesCompact(cl.compact_nodes[aNodeIdx], cl.pattern.nodes[aNodeIdx], anchorSlot, state)) {
            return;
        }

        const std::uint16_t n = cl.n_nodes;
        // Zero-recursion flat spanning-tree fast path for deterministic connected patterns
        // (non-dup patterns and bivalent 2-copy dup-site nodes like Lig(l!1,l!2)).
        if (cl.deterministic_tree) {
            ParticleId assignment[16];
            std::uint16_t detPinConc[16];
            std::uint16_t detOtherConc[16];
            assignment[aNodeIdx] = state.particleAtSlot(anchorSlot);
            auto resolveDetSite = [&](std::uint16_t u, std::uint16_t ps) -> std::uint16_t {
                const auto& dd = cl.det_dup[u];
                if (!dd.is_det_dup) return ps;
                if (ps == dd.pin_pat) return detPinConc[u];
                if (ps == dd.other_pat) return detOtherConc[u];
                return ps;
            };
            for (const auto& eb : cl.extra_bonds_at_depth[0]) {
                const auto bi = state.bondAtSlot(assignment[eb.first].index, eb.first_site);
                if (bi.particle != assignment[eb.second] || bi.site != eb.second_site) return;
            }
            for (std::uint16_t depth = 1; depth < n; ++depth) {
                const auto& step = cl.plan[depth];
                const std::uint16_t nodeIdx = step.node;
                const std::uint16_t pSite = resolveDetSite(step.parent, step.parent_site);
                const auto bi = state.bondAtSlot(assignment[step.parent].index, pSite);
                if (!bi.particle.valid() || !state.alive(bi.particle)) return;
                if (state.typeAtSlot(bi.particle.index) != cl.node_types[nodeIdx]) return;
                for (std::uint16_t prev = 0; prev < depth; ++prev) {
                    if (assignment[cl.plan[prev].node] == bi.particle) return;
                }
                const auto& dd = cl.det_dup[nodeIdx];
                if (!dd.is_det_dup) {
                    if (bi.site != step.my_site) return;
                    if (!nodeMatchesCompact(cl.compact_nodes[nodeIdx], cl.pattern.nodes[nodeIdx],
                                            bi.particle.index, state)) {
                        return;
                    }
                } else {
                    if (bi.site != dd.site_a && bi.site != dd.site_b) return;
                    const std::uint32_t slotU = bi.particle.index;
                    if (dd.has_comp && state.compartmentAtSlot(slotU) != dd.req_comp) return;
                    const std::uint16_t otherConc = (bi.site == dd.site_a) ? dd.site_b : dd.site_a;
                    if (dd.has_pin_constraints || dd.has_other_constraints) {
                        const std::size_t baseU = state.slotBase(slotU);
                        if (dd.has_pin_constraints &&
                            !concreteSiteSatisfiesAtOffset(cl.pattern.nodes[nodeIdx], cl.node_specs[nodeIdx],
                                                           dd.pin_pat, bi.site, baseU, state)) {
                            return;
                        }
                        if (dd.has_other_constraints &&
                            !concreteSiteSatisfiesAtOffset(cl.pattern.nodes[nodeIdx], cl.node_specs[nodeIdx],
                                                           dd.other_pat, otherConc, baseU, state)) {
                            return;
                        }
                    }
                    detPinConc[nodeIdx] = bi.site;
                    detOtherConc[nodeIdx] = otherConc;
                }
                assignment[nodeIdx] = bi.particle;
                for (const auto& eb : cl.extra_bonds_at_depth[depth]) {
                    const std::uint16_t s1 = resolveDetSite(eb.first, eb.first_site);
                    const std::uint16_t s2 = resolveDetSite(eb.second, eb.second_site);
                    const auto ebi = state.bondAtSlot(assignment[eb.first].index, s1);
                    if (ebi.particle != assignment[eb.second] || ebi.site != s2) return;
                }
            }
            if (!cl.use_site_maps) {
                cl.addMatch(anchorSlot, assignment, nullptr);
            } else {
                std::uint16_t smapStack[64];
                std::vector<std::uint16_t> smapHeap;
                std::uint16_t* flatSmap = smapStack;
                if (cl.total_smap_len > 64) {
                    smapHeap.resize(cl.total_smap_len);
                    flatSmap = smapHeap.data();
                }
                for (std::uint16_t u = 0; u < n; ++u) {
                    std::uint16_t* dst = flatSmap + cl.smap_offsets[u];
                    for (std::uint16_t s = 0; s < cl.site_counts[u]; ++s) dst[s] = s;
                    const auto& dd = cl.det_dup[u];
                    if (dd.is_det_dup) {
                        dst[dd.pin_pat] = detPinConc[u];
                        if (dd.other_pat != 0xFFFFu) dst[dd.other_pat] = detOtherConc[u];
                    }
                }
                cl.addMatch(anchorSlot, assignment, flatSmap);
            }
            return;
        }

        ParticleId assignment[16];
        std::uint16_t smapStack[64];
        std::vector<std::uint16_t> smapHeap;
        std::uint16_t* flatSmap = smapStack;
        if (cl.total_smap_len > 64) {
            smapHeap.resize(cl.total_smap_len);
            flatSmap = smapHeap.data();
        }
        for (std::uint16_t u = 0; u < n; ++u) {
            std::uint16_t* dst = flatSmap + cl.smap_offsets[u];
            for (std::uint16_t s = 0; s < cl.site_counts[u]; ++s) dst[s] = s;
        }
        if (cl.has_dedup && !cl.single_match_dedup) conn_seen_dedup_keys_.clear();
        std::uint32_t keyStack[32];
        std::vector<std::uint32_t> keyHeap;
        std::uint32_t* keyBuf = keyStack;
        if (cl.has_dedup && !cl.single_match_dedup && cl.dedup_key_len > 32) {
            keyHeap.resize(cl.dedup_key_len);
            keyBuf = keyHeap.data();
        }

        bool foundSingleMatch = false;
        auto checkExtraBonds = [&](std::size_t depth) -> bool {
            for (const auto& eb : cl.extra_bonds_at_depth[depth]) {
                const std::uint16_t s1 = flatSmap[cl.smap_offsets[eb.first] + eb.first_site];
                const std::uint16_t s2 = flatSmap[cl.smap_offsets[eb.second] + eb.second_site];
                const auto bi = state.bondAtSlot(assignment[eb.first].index, s1);
                if (bi.particle != assignment[eb.second] || bi.site != s2) return false;
            }
            return true;
        };

        auto dfs = [&](auto& self, std::size_t depth) -> void {
            if (foundSingleMatch) return;
            if (depth == n) {
                if (cl.single_match_dedup) {
                    cl.addMatch(anchorSlot, assignment, flatSmap);
                    foundSingleMatch = true;
                    return;
                }
                if (cl.has_dedup) {
                    std::size_t kw = 0;
                    for (const std::uint16_t u : cl.dedup_nodes) {
                        keyBuf[kw++] = assignment[u].index;
                    }
                    for (const auto& [u, rs] : cl.dedup_sites) {
                        keyBuf[kw++] = flatSmap[cl.smap_offsets[u] + rs];
                    }
                    const std::size_t klen = kw;
                    for (std::size_t off = 0; off < conn_seen_dedup_keys_.size(); off += klen) {
                        bool eq = true;
                        for (std::size_t i = 0; i < klen; ++i) {
                            if (conn_seen_dedup_keys_[off + i] != keyBuf[i]) { eq = false; break; }
                        }
                        if (eq) return;
                    }
                    conn_seen_dedup_keys_.insert(conn_seen_dedup_keys_.end(), keyBuf, keyBuf + klen);
                }
                cl.addMatch(anchorSlot, assignment, flatSmap);
                return;
            }

            const auto& step = cl.plan[depth];
            const std::uint16_t nodeIdx = step.node;
            const auto& node = cl.pattern.nodes[nodeIdx];

            ParticleId particle{};
            bool hasPinned = false;
            std::uint16_t pinPat = 0;
            std::uint16_t pinConc = 0;
            if (depth == 0) {
                particle = state.particleAtSlot(anchorSlot);
            } else {
                const std::uint16_t pSite = flatSmap[cl.smap_offsets[step.parent] + step.parent_site];
                const auto bi = state.bondAtSlot(assignment[step.parent].index, pSite);
                if (!bi.particle.valid() || !state.alive(bi.particle)) return;
                if (state.typeAtSlot(bi.particle.index) != cl.node_types[nodeIdx]) return;
                for (std::size_t prev = 0; prev < depth; ++prev) {
                    if (assignment[cl.plan[prev].node] == bi.particle) return;
                }
                particle = bi.particle;
                hasPinned = true;
                pinPat = step.my_site;
                pinConc = bi.site;
            }

            if (!cl.node_dup[nodeIdx]) {
                if (hasPinned && pinPat != pinConc) return;
                if (depth != 0 &&
                    !nodeMatchesCompact(cl.compact_nodes[nodeIdx], node, particle.index, state)) {
                    return;
                }
                assignment[nodeIdx] = particle;
                if (checkExtraBonds(depth)) self(self, depth + 1);
                return;
            }

            std::uint16_t* dst = flatSmap + cl.smap_offsets[nodeIdx];
            enumerateDupSiteMapsPinned(
                node, cl.node_specs[nodeIdx], particle.index, state,
                hasPinned, pinPat, pinConc,
                [&](const std::uint16_t* smap, std::size_t smapLen) {
                    assignment[nodeIdx] = particle;
                    for (std::size_t si = 0; si < smapLen; ++si) dst[si] = smap[si];
                    if (checkExtraBonds(depth)) self(self, depth + 1);
                });
        };

        dfs(dfs, 0);
    }

    void applyComplexDelta(std::uint32_t listId, std::uint32_t cid, std::int32_t delta) {
        auto& lst = single_lists_[listId];
        if (lst.cid_count.size() <= cid) lst.cid_count.resize(static_cast<std::size_t>(cid) + 1, 0);
        const std::uint32_t oldC = lst.cid_count[cid];
        const std::uint32_t newC = static_cast<std::uint32_t>(static_cast<std::int64_t>(oldC) + delta);
        lst.cid_count[cid] = newC;
        for (const std::uint32_t pairId : lst.pair_ids) {
            auto& cp = complex_pairs_[pairId];
            if (cp.same_list) {
                cp.pair_sum = cp.pair_sum - static_cast<std::uint64_t>(oldC) * oldC
                                          + static_cast<std::uint64_t>(newC) * newC;
            } else {
                const std::uint32_t otherList = (cp.list0 == listId) ? cp.list1 : cp.list0;
                const auto& ol = single_lists_[otherList];
                const std::uint64_t otherC = (cid < ol.cid_count.size()) ? ol.cid_count[cid] : 0;
                if (otherC != 0) {
                    cp.pair_sum = static_cast<std::uint64_t>(
                        static_cast<std::int64_t>(cp.pair_sum) +
                        static_cast<std::int64_t>(delta) * static_cast<std::int64_t>(otherC));
                    if (cp.track_active) {
                        if (oldC == 0 && newC > 0) {
                            if (cp.active_pos.size() <= cid) cp.active_pos.resize(static_cast<std::size_t>(cid) + 1, kNone);
                            if (cp.active_pos[cid] == kNone) {
                                cp.active_pos[cid] = static_cast<std::uint32_t>(cp.active_cids.size());
                                cp.active_cids.push_back(cid);
                            }
                        } else if (oldC > 0 && newC == 0) {
                            if (cid < cp.active_pos.size() && cp.active_pos[cid] != kNone) {
                                const std::uint32_t pos = cp.active_pos[cid];
                                const std::uint32_t backCid = cp.active_cids.back();
                                cp.active_cids[pos] = backCid;
                                cp.active_pos[backCid] = pos;
                                cp.active_cids.pop_back();
                                cp.active_pos[cid] = kNone;
                            }
                        }
                    }
                }
            }
        }
    }

    void markSingleListDirty(std::uint32_t listId) {
        if (single_dirty_stamp_[listId] != sync_epoch_) {
            single_dirty_stamp_[listId] = sync_epoch_;
            dirty_single_lists_.push_back(listId);
        }
    }
    void markBondListDirty(std::uint32_t blId) {
        if (bond_dirty_stamp_[blId] != sync_epoch_) {
            bond_dirty_stamp_[blId] = sync_epoch_;
            dirty_bond_lists_.push_back(blId);
        }
    }
    void markConnListDirty(std::uint32_t clId) {
        if (conn_dirty_stamp_[clId] != sync_epoch_) {
            conn_dirty_stamp_[clId] = sync_epoch_;
            dirty_conn_lists_.push_back(clId);
        }
    }

    const ModelIR* model_;
    std::uint16_t stride_{1};
    bool initialized_{false};
    std::vector<const MoleculeTypeIR*> types_by_id_;
    std::vector<std::uint8_t> type_has_dup_;
    std::vector<TypeId> slot_type_;

    std::vector<SingleNodeList> single_lists_;
    std::vector<SimpleBondList> bond_lists_;
    std::vector<ConnectedPatternList> connected_lists_;
    std::vector<ComplexPair> complex_pairs_;
    std::vector<std::uint32_t> slot_cid_;
    std::vector<std::vector<std::uint32_t>> complex_lists_by_type_;
    std::vector<std::vector<std::uint32_t>> single_by_type_;
    std::vector<std::vector<std::uint32_t>> single_bound_by_type_;
    std::vector<std::vector<std::vector<std::uint32_t>>> single_by_type_site_;
    std::vector<std::vector<std::uint32_t>> bond_a_by_type_;
    std::vector<std::vector<std::vector<std::uint32_t>>> bond_a_by_type_site_;
    std::vector<std::vector<std::uint32_t>> bond_b_by_type_;
    std::vector<std::vector<std::vector<std::uint32_t>>> bond_b_by_type_site_;
    std::vector<std::vector<std::uint32_t>> conn_by_anchor_type_;
    std::vector<std::vector<std::uint32_t>> conn_by_involved_type_;
    std::vector<std::vector<std::vector<std::uint32_t>>> conn_by_type_site_;
    std::vector<std::uint32_t> single_dirty_stamp_;
    std::vector<std::uint32_t> bond_dirty_stamp_;
    std::vector<std::uint32_t> conn_dirty_stamp_;
    std::uint32_t sync_epoch_{0};
    std::vector<std::uint32_t> dirty_single_lists_;
    std::vector<std::uint32_t> dirty_bond_lists_;
    std::vector<std::uint32_t> dirty_conn_lists_;
    std::uint16_t max_connected_radius_{0};
    std::vector<std::uint32_t> conn_bfs_stamp_;
    std::uint32_t conn_bfs_epoch_{0};
    std::vector<std::pair<std::uint32_t, std::uint16_t>> conn_bfs_queue_;
    std::vector<std::uint32_t> conn_seen_dedup_keys_;
    mutable std::vector<std::uint16_t> seen_rel_scratch_;
};

} // namespace nfnext
