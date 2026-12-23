#pragma once

#include "nfnext/nfir.hpp"
#include "nfnext/types.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nfnext {

struct SiteBond {
    ParticleId particle{};
    std::uint16_t site{0};
};

// Generic compact graph state for non-lattice models. Slots are fixed-width by
// the maximum site count in the compiled model, giving direct array indexing
// without per-Molecule site allocations.
class GenericGraphState {
public:
    explicit GenericGraphState(const ModelIR& model);
    GenericGraphState(const ModelIR& model, const GenericGraphState& previous);

    void reserve(std::size_t expected_particles);
    void reserveType(TypeId type, std::size_t expected_count);
    ParticleId create(TypeId type, CompartmentId comp = 0);
    void createMonomerBatch(TypeId type, CompartmentId comp, std::size_t count,
                            const std::vector<std::pair<std::uint16_t, std::int32_t>>& site_states);
    void destroy(ParticleId id);
    bool alive(ParticleId id) const noexcept {
        return id.index < alive_.size() && alive_[id.index] != 0 && generations_[id.index] == id.generation;
    }

    TypeId type(ParticleId id) const;
    CompartmentId compartment(ParticleId id) const;
    void setCompartment(ParticleId id, CompartmentId comp);
    std::int32_t siteState(ParticleId id, std::uint16_t site) const;
    void setSiteState(ParticleId id, std::uint16_t site, std::int32_t state);
    // Fast unchecked mutation helpers for callers holding validated live particles & sites.
    void setSiteStateUnchecked(ParticleId id, std::uint16_t site, std::int32_t state) {
        site_states_[static_cast<std::size_t>(id.index) * stride_ + site] = state;
        if (complex_epoch_tracking_) {
            const std::uint32_t cid = complex_id_[id.index];
            complex_epochs_[cid].mut = ++state_mut_epoch_;
            markComplexMutDirty(cid);
        }
        markSlotDirty(id.index, siteDirtyBit(site));
    }
    void bindUnchecked(ParticleId a, std::uint16_t sa, ParticleId b, std::uint16_t sb);
    void unbindUnchecked(ParticleId a, std::uint16_t sa);
    bool bound(ParticleId id, std::uint16_t site) const;
    SiteBond bond(ParticleId id, std::uint16_t site) const;
    void bind(ParticleId a, std::uint16_t sa, ParticleId b, std::uint16_t sb);
    void unbind(ParticleId a, std::uint16_t sa);

    std::vector<ParticleId> liveParticles() const;
    const std::vector<std::uint32_t>& liveSlotsOfType(TypeId type) const;
    ParticleId particleAtSlot(std::uint32_t slot) const noexcept {
        return ParticleId{slot, generations_[slot]};
    }
    // Fast unchecked slot-indexed accessors for callers holding validated live slots.
    bool slotAlive(std::uint32_t slot) const noexcept {
        return slot < alive_.size() && alive_[slot] != 0;
    }
    TypeId typeAtSlot(std::uint32_t slot) const noexcept { return types_[slot]; }
    CompartmentId compartmentAtSlot(std::uint32_t slot) const noexcept {
        return slot < compartments_.size() ? compartments_[slot] : 0;
    }
    std::size_t slotBase(std::uint32_t slot) const noexcept {
        return static_cast<std::size_t>(slot) * stride_;
    }
    std::int32_t siteStateAtOffset(std::size_t off) const noexcept { return site_states_[off]; }
    bool boundAtOffset(std::size_t off) const noexcept { return bond_particles_[off].valid(); }
    SiteBond bondAtOffset(std::size_t off) const noexcept {
        return SiteBond{bond_particles_[off], bond_sites_[off]};
    }
    std::int32_t siteStateAtSlot(std::uint32_t slot, std::uint16_t site) const noexcept {
        return site_states_[static_cast<std::size_t>(slot) * stride_ + site];
    }
    bool boundAtSlot(std::uint32_t slot, std::uint16_t site) const noexcept {
        return bond_particles_[static_cast<std::size_t>(slot) * stride_ + site].valid();
    }
    SiteBond bondAtSlot(std::uint32_t slot, std::uint16_t site) const noexcept {
        const auto o = static_cast<std::size_t>(slot) * stride_ + site;
        return SiteBond{bond_particles_[o], bond_sites_[o]};
    }
    bool anySiteBoundAtSlot(std::uint32_t slot) const noexcept {
        return bound_site_counts_[slot] != 0;
    }
    std::uint16_t boundSiteCountAtSlot(std::uint32_t slot) const noexcept {
        return bound_site_counts_[slot];
    }
    void ensureComplexTrackingReady() const {
        if (!complex_tracking_) ensureComplexTracking();
    }
    std::uint32_t complexIdAtSlot(std::uint32_t slot) const {
        if (!complex_tracking_) ensureComplexTracking();
        return complex_id_[slot];
    }
    static constexpr std::uint32_t kNoSlot = 0xFFFFFFFFu;
    std::uint32_t complexHead(std::uint32_t cid) const noexcept { return complex_head_[cid]; }
    std::uint32_t complexNext(std::uint32_t slot) const noexcept { return complex_next_[slot]; }
    std::uint32_t complexSize(std::uint32_t cid) const noexcept { return complex_size_[cid]; }
    std::size_t complexIdCapacity() const noexcept { return complex_head_.size(); }
    struct ComplexEpochs {
        std::uint32_t topo{1};
        std::uint32_t mut{1};
    };
    void enableComplexEpochTracking(bool enable = true) const {
        if (enable) {
            if (!complex_tracking_) ensureComplexTracking();
            if (!complex_epoch_tracking_) {
                complex_epochs_.assign(complex_head_.size(), ComplexEpochs{bond_topology_epoch_, state_mut_epoch_});
                complex_epoch_tracking_ = true;
                clearDirtyComplexEpochs();
            }
        } else {
            complex_epoch_tracking_ = false;
        }
    }
    bool complexEpochTrackingEnabled() const noexcept { return complex_epoch_tracking_; }
    const std::vector<std::uint32_t>& dirtyMutComplexIds() const noexcept { return dirty_mut_cids_; }
    const std::vector<std::uint32_t>& dirtyTopoComplexIds() const noexcept { return dirty_topo_cids_; }
    void clearDirtyComplexEpochs() const noexcept {
        dirty_mut_cids_.clear();
        if (++dirty_mut_epoch_ == 0) {
            std::fill(dirty_mut_stamp_.begin(), dirty_mut_stamp_.end(), 0);
            dirty_mut_epoch_ = 1;
        }
        dirty_topo_cids_.clear();
        if (++dirty_topo_epoch_ == 0) {
            std::fill(dirty_topo_stamp_.begin(), dirty_topo_stamp_.end(), 0);
            dirty_topo_epoch_ = 1;
        }
    }
    std::uint32_t bondTopologyEpoch() const noexcept { return bond_topology_epoch_; }
    std::uint32_t complexTopoEpochAtSlot(std::uint32_t slot) const noexcept {
        return complex_epochs_[complex_id_[slot]].topo;
    }
    std::uint32_t stateMutationEpoch() const noexcept { return state_mut_epoch_; }
    std::uint32_t complexMutEpochAtSlot(std::uint32_t slot) const noexcept {
        return complex_epochs_[complex_id_[slot]].mut;
    }
    void enableComplexMoveTracking(bool enable = true) {
        if (enable && !complex_tracking_) ensureComplexTracking();
        complex_move_tracking_ = enable;
        clearComplexMovedSlots();
    }
    const std::vector<std::uint32_t>& complexMovedSlots() const noexcept { return complex_moved_slots_; }
    void clearComplexMovedSlots() noexcept {
        complex_moved_slots_.clear();
        if (++complex_move_epoch_ == 0) {
            std::fill(complex_move_stamp_.begin(), complex_move_stamp_.end(), 0);
            complex_move_epoch_ = 1;
        }
    }
    bool anySiteBound(ParticleId id) const noexcept {
        return alive(id) && bound_site_counts_[id.index] != 0;
    }
    std::uint16_t boundSiteCount(ParticleId id) const noexcept {
        return alive(id) ? bound_site_counts_[id.index] : 0;
    }
    bool sameComplex(ParticleId a, ParticleId b) const;
    bool stillConnectedWithoutBond(ParticleId a, std::uint16_t sa,
                                   ParticleId b, std::uint16_t sb) const;
    bool hasCycleInCurrentState() const;
    std::uint32_t complexId(ParticleId id) const;
    void complexMembers(ParticleId root, std::vector<ParticleId>& out) const;
    std::string snapshot() const;
    std::string canonicalState() const;

    bool matchesLocal(ParticleId id, const std::vector<PredicateIR>& predicates) const;
    std::vector<FamilyId> affectedFamilies(TypeId type, std::uint16_t site,
                                           PredicateKind kind, std::int32_t value) const;

    std::size_t liveCount() const noexcept { return live_count_; }
    bool hasNoBonds() const noexcept { return total_bound_sites_ == 0; }
    std::size_t capacity() const noexcept { return types_.size(); }
    std::uint16_t stride() const noexcept { return stride_; }
    const ModelIR& model() const noexcept { return *model_; }

    // Opt-in dirty-slot tracking with per-slot 64-bit mutation bitmasks for O(1)
    // fine-grained incremental rule/observable index updates.
    static constexpr std::uint64_t kDirtyBoundMask = 1ULL << 60;
    static constexpr std::uint64_t kDirtyCompMask = 1ULL << 61;
    static constexpr std::uint64_t kDirtyLifeMask = 1ULL << 62;
    static constexpr std::uint64_t kDirtyAllMask = ~0ULL;

    static constexpr std::uint64_t siteDirtyBit(std::uint16_t site) noexcept {
        return (site < 60) ? (1ULL << site) : (1ULL << 59);
    }

    void enableDirtyTracking(bool enable = true) {
        dirty_tracking_ = enable;
        clearDirtySlots();
    }
    bool dirtyTrackingEnabled() const noexcept { return dirty_tracking_; }
    const std::vector<std::uint32_t>& dirtySlots() const noexcept { return dirty_slots_; }
    std::uint64_t dirtyMaskAtSlot(std::uint32_t slot) const noexcept {
        return (slot < dirty_mask_.size()) ? dirty_mask_[slot] : kDirtyAllMask;
    }
    void clearDirtySlots() noexcept {
        dirty_slots_.clear();
        if (++dirty_epoch_ == 0) {
            std::fill(dirty_stamp_.begin(), dirty_stamp_.end(), 0);
            dirty_epoch_ = 1;
        }
    }

private:
    void markSlotDirty(std::uint32_t slot, std::uint64_t mask = kDirtyAllMask) {
        if (!dirty_tracking_) return;
        if (slot >= dirty_stamp_.size()) {
            dirty_stamp_.resize(static_cast<std::size_t>(slot) + 1, 0);
            dirty_mask_.resize(static_cast<std::size_t>(slot) + 1, 0);
        }
        if (dirty_stamp_[slot] != dirty_epoch_) {
            dirty_stamp_[slot] = dirty_epoch_;
            dirty_mask_[slot] = mask;
            dirty_slots_.push_back(slot);
        } else {
            dirty_mask_[slot] |= mask;
        }
    }
    void markComplexMutDirty(std::uint32_t cid) const {
        if (cid >= dirty_mut_stamp_.size()) dirty_mut_stamp_.resize(static_cast<std::size_t>(cid) + 1, 0);
        if (dirty_mut_stamp_[cid] != dirty_mut_epoch_) {
            dirty_mut_stamp_[cid] = dirty_mut_epoch_;
            dirty_mut_cids_.push_back(cid);
        }
    }
    void markComplexTopoDirty(std::uint32_t cid) const {
        if (cid >= dirty_topo_stamp_.size()) dirty_topo_stamp_.resize(static_cast<std::size_t>(cid) + 1, 0);
        if (dirty_topo_stamp_[cid] != dirty_topo_epoch_) {
            dirty_topo_stamp_[cid] = dirty_topo_epoch_;
            dirty_topo_cids_.push_back(cid);
        }
        markComplexMutDirty(cid);
    }
    void markComplexMoved(std::uint32_t slot) const {
        if (!complex_move_tracking_) return;
        if (slot >= complex_move_stamp_.size()) {
            complex_move_stamp_.resize(static_cast<std::size_t>(slot) + 1, 0);
        }
        if (complex_move_stamp_[slot] != complex_move_epoch_) {
            complex_move_stamp_[slot] = complex_move_epoch_;
            complex_moved_slots_.push_back(slot);
        }
    }
    std::size_t offset(ParticleId id, std::uint16_t site) const;
    void require(ParticleId id) const;
    void requireSite(ParticleId id, std::uint16_t site) const;
    std::uint16_t typeSiteCount(TypeId type) const;
    std::uint32_t nextBfsEpoch() const;

    void ensureComplexTracking() const;
    std::uint32_t allocComplexId() const;
    void freeComplexId(std::uint32_t cid) const;
    void unlinkSlotFromComplex(std::uint32_t slot) const;
    void assignSubcomponentNewComplex(const std::vector<std::uint32_t>& slots) const;

    const ModelIR* model_;
    std::uint16_t stride_{0};
    std::vector<std::uint16_t> type_site_counts_;
    std::vector<TypeId> types_;
    std::vector<std::uint32_t> generations_;
    std::vector<std::uint8_t> alive_;
    std::vector<std::uint16_t> bound_site_counts_;
    std::vector<std::uint32_t> free_;
    std::vector<std::int32_t> site_states_;
    std::vector<ParticleId> bond_particles_;
    std::vector<std::uint16_t> bond_sites_;
    std::vector<CompartmentId> compartments_;
    std::vector<std::vector<std::uint32_t>> slots_by_type_;
    std::vector<std::uint32_t> type_slot_pos_;
    mutable std::vector<std::uint32_t> bfs_stamp_;
    mutable std::uint32_t bfs_epoch_{0};
    mutable std::vector<ParticleId> bfs_queue_;
    mutable std::vector<std::uint32_t> split_qa_;
    mutable std::vector<std::uint32_t> split_qb_;
    // Lazily activated incremental exact complex connectivity: zero overhead on
    // models that never query complex identity, O(1) queries + small-to-large
    // merge / O(1) leaf detach / bidirectional-BFS split once activated.
    mutable bool complex_tracking_{false};
    mutable std::vector<std::uint32_t> complex_id_;
    mutable std::vector<std::uint32_t> complex_next_;
    mutable std::vector<std::uint32_t> complex_prev_;
    mutable std::vector<std::uint32_t> complex_head_;
    mutable std::vector<std::uint32_t> complex_size_;
    mutable bool complex_epoch_tracking_{false};
    mutable std::vector<ComplexEpochs> complex_epochs_;
    mutable std::vector<std::uint32_t> dirty_mut_cids_;
    mutable std::vector<std::uint32_t> dirty_mut_stamp_;
    mutable std::uint32_t dirty_mut_epoch_{1};
    mutable std::vector<std::uint32_t> dirty_topo_cids_;
    mutable std::vector<std::uint32_t> dirty_topo_stamp_;
    mutable std::uint32_t dirty_topo_epoch_{1};
    mutable std::vector<std::uint32_t> free_cids_;
    mutable std::uint32_t bond_topology_epoch_{1};
    mutable std::uint32_t state_mut_epoch_{1};
    mutable bool complex_move_tracking_{false};
    mutable std::vector<std::uint32_t> complex_moved_slots_;
    mutable std::vector<std::uint32_t> complex_move_stamp_;
    mutable std::uint32_t complex_move_epoch_{1};
    bool dirty_tracking_{false};
    std::vector<std::uint32_t> dirty_slots_;
    std::vector<std::uint32_t> dirty_stamp_;
    std::vector<std::uint64_t> dirty_mask_;
    std::uint32_t dirty_epoch_{1};
    std::size_t live_count_{0};
    std::size_t total_bound_sites_{0};
};

} // namespace nfnext
