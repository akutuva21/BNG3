#include "nfnext/generic_state.hpp"
#include "nfnext/nfir.hpp"

#include <algorithm>
#include <queue>
#include <sstream>
#include <unordered_map>

namespace nfnext {

GenericGraphState::GenericGraphState(const ModelIR& model) : model_(&model) {
    TypeId max_id = 0;
    for (const auto& mt : model.molecule_types) max_id = std::max(max_id, mt.id);
    type_site_counts_.assign(static_cast<std::size_t>(max_id) + 1, 0);
    slots_by_type_.resize(static_cast<std::size_t>(max_id) + 1);
    for (const auto& mt : model.molecule_types) {
        if (mt.sites.size() > 65535) throw std::invalid_argument("too many sites for compact graph backend");
        type_site_counts_[mt.id] = static_cast<std::uint16_t>(mt.sites.size());
        stride_ = std::max(stride_, static_cast<std::uint16_t>(mt.sites.size()));
    }
    if (stride_ == 0) stride_ = 1;
}

std::uint16_t GenericGraphState::typeSiteCount(TypeId type) const {
    if (type >= type_site_counts_.size()) throw std::out_of_range("unknown molecule type");
    return type_site_counts_[type];
}

GenericGraphState::GenericGraphState(const ModelIR& model, const GenericGraphState& previous)
    : GenericGraphState(previous) {
    const auto& old = previous.model();
    if (old.molecule_types.size() != model.molecule_types.size() ||
        old.compartments.size() != model.compartments.size()) {
        throw std::invalid_argument("NFnext continuation requires the same model topology");
    }
    for (std::size_t i = 0; i < model.molecule_types.size(); ++i) {
        const auto& a = old.molecule_types[i];
        const auto& b = model.molecule_types[i];
        if (a.id != b.id || a.name != b.name || a.is_population != b.is_population ||
            a.sites.size() != b.sites.size()) {
            throw std::invalid_argument("NFnext continuation requires the same molecule types");
        }
        for (std::size_t j = 0; j < a.sites.size(); ++j) {
            if (a.sites[j].name != b.sites[j].name || a.sites[j].states != b.sites[j].states) {
                throw std::invalid_argument("NFnext continuation requires the same site layout");
            }
        }
    }
    for (std::size_t i = 0; i < model.compartments.size(); ++i) {
        const auto& a = old.compartments[i];
        const auto& b = model.compartments[i];
        if (a.id != b.id || a.name != b.name || a.parent != b.parent || a.dimensions != b.dimensions) {
            throw std::invalid_argument("NFnext continuation requires the same compartment layout");
        }
    }
    model_ = &model;
    dirty_tracking_ = false;
    dirty_slots_.clear();
}

std::uint32_t GenericGraphState::allocComplexId() const {
    if (!free_cids_.empty()) {
        const std::uint32_t cid = free_cids_.back();
        free_cids_.pop_back();
        return cid;
    }
    const std::uint32_t cid = static_cast<std::uint32_t>(complex_head_.size());
    complex_head_.push_back(kNoSlot);
    complex_size_.push_back(0);
    if (complex_epoch_tracking_) complex_epochs_.push_back(ComplexEpochs{bond_topology_epoch_, state_mut_epoch_});
    return cid;
}

void GenericGraphState::freeComplexId(std::uint32_t cid) const {
    complex_head_[cid] = kNoSlot;
    complex_size_[cid] = 0;
    free_cids_.push_back(cid);
}

void GenericGraphState::unlinkSlotFromComplex(std::uint32_t slot) const {
    const std::uint32_t cid = complex_id_[slot];
    const std::uint32_t p = complex_prev_[slot];
    const std::uint32_t n = complex_next_[slot];
    if (p == slot) {
        freeComplexId(cid);
    } else {
        complex_next_[p] = n;
        complex_prev_[n] = p;
        if (complex_head_[cid] == slot) complex_head_[cid] = n;
        --complex_size_[cid];
        if (complex_epoch_tracking_) {
            complex_epochs_[cid] = ComplexEpochs{++bond_topology_epoch_, ++state_mut_epoch_};
            markComplexTopoDirty(cid);
        }
    }
}

void GenericGraphState::assignSubcomponentNewComplex(const std::vector<std::uint32_t>& slots) const {
    if (slots.empty()) return;
    const std::uint32_t oldCid = complex_id_[slots.front()];
    for (const std::uint32_t s : slots) {
        const std::uint32_t p = complex_prev_[s];
        const std::uint32_t n = complex_next_[s];
        complex_next_[p] = n;
        complex_prev_[n] = p;
        if (complex_head_[oldCid] == s) complex_head_[oldCid] = n;
    }
    complex_size_[oldCid] -= static_cast<std::uint32_t>(slots.size());
    const std::uint32_t newCid = allocComplexId();
    complex_head_[newCid] = slots.front();
    complex_size_[newCid] = static_cast<std::uint32_t>(slots.size());
    if (complex_epoch_tracking_) {
        complex_epochs_[newCid] = ComplexEpochs{bond_topology_epoch_, state_mut_epoch_};
        markComplexTopoDirty(newCid);
    }
    const std::size_t m = slots.size();
    for (std::size_t i = 0; i < m; ++i) {
        const std::uint32_t s = slots[i];
        complex_id_[s] = newCid;
        complex_next_[s] = slots[(i + 1 == m) ? 0 : (i + 1)];
        complex_prev_[s] = slots[(i == 0) ? (m - 1) : (i - 1)];
        markComplexMoved(s);
    }
}

void GenericGraphState::ensureComplexTracking() const {
    if (complex_tracking_) return;
    const std::size_t cap = types_.size();
    free_cids_.clear();

    if (total_bound_sites_ == 0 && live_count_ == cap) {
        complex_id_.resize(cap);
        complex_next_.resize(cap);
        complex_prev_.resize(cap);
        complex_head_.resize(cap);
        complex_size_.resize(cap);
        if (complex_epoch_tracking_) {
            complex_epochs_.assign(cap, ComplexEpochs{bond_topology_epoch_, state_mut_epoch_});
        }
        for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(cap); ++slot) {
            complex_id_[slot] = slot;
            complex_next_[slot] = slot;
            complex_prev_[slot] = slot;
            complex_head_[slot] = slot;
            complex_size_[slot] = 1;
        }
        complex_tracking_ = true;
        return;
    }

    complex_id_.assign(cap, kNoSlot);
    complex_next_.assign(cap, kNoSlot);
    complex_prev_.assign(cap, kNoSlot);
    complex_head_.assign(cap, kNoSlot);
    complex_size_.assign(cap, 0);
    if (complex_epoch_tracking_) {
        complex_epochs_.assign(cap, ComplexEpochs{bond_topology_epoch_, state_mut_epoch_});
    }

    std::uint32_t nextCid = 0;
    if (total_bound_sites_ == 0) {
        for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(cap); ++slot) {
            if (alive_[slot] == 0) continue;
            const std::uint32_t cid = nextCid++;
            complex_id_[slot] = cid;
            complex_next_[slot] = slot;
            complex_prev_[slot] = slot;
            complex_head_[cid] = slot;
            complex_size_[cid] = 1;
        }
    } else {
        const auto epoch = nextBfsEpoch();
        for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(cap); ++slot) {
            if (alive_[slot] == 0) continue;
            if (bound_site_counts_[slot] == 0) {
                const std::uint32_t cid = nextCid++;
                complex_id_[slot] = cid;
                complex_next_[slot] = slot;
                complex_prev_[slot] = slot;
                complex_head_[cid] = slot;
                complex_size_[cid] = 1;
                continue;
            }
            if (bfs_stamp_[slot] == epoch) continue;
            const std::uint32_t cid = nextCid++;
            split_qa_.clear();
            split_qa_.push_back(slot);
            bfs_stamp_[slot] = epoch;
            for (std::size_t head = 0; head < split_qa_.size(); ++head) {
                const std::uint32_t cur = split_qa_[head];
                const auto count = type_site_counts_[types_[cur]];
                const auto base = static_cast<std::size_t>(cur) * stride_;
                for (std::uint16_t site = 0; site < count; ++site) {
                    const auto partner = bond_particles_[base + site];
                    if (!alive(partner)) continue;
                    const std::uint32_t ps = partner.index;
                    if (bfs_stamp_[ps] != epoch) {
                        bfs_stamp_[ps] = epoch;
                        split_qa_.push_back(ps);
                    }
                }
            }
            const std::size_t m = split_qa_.size();
            complex_head_[cid] = split_qa_.front();
            complex_size_[cid] = static_cast<std::uint32_t>(m);
            for (std::size_t i = 0; i < m; ++i) {
                const std::uint32_t s = split_qa_[i];
                complex_id_[s] = cid;
                complex_next_[s] = split_qa_[(i + 1 == m) ? 0 : (i + 1)];
                complex_prev_[s] = split_qa_[(i == 0) ? (m - 1) : (i - 1)];
            }
        }
    }
    if (nextCid < cap) {
        free_cids_.reserve(cap - nextCid);
        for (std::size_t i = cap; i-- > nextCid;) {
            free_cids_.push_back(static_cast<std::uint32_t>(i));
        }
    }
    complex_tracking_ = true;
}

void GenericGraphState::reserve(std::size_t expected_particles) {
    if (expected_particles <= types_.capacity()) return;
    types_.reserve(expected_particles);
    generations_.reserve(expected_particles);
    alive_.reserve(expected_particles);
    bound_site_counts_.reserve(expected_particles);
    compartments_.reserve(expected_particles);
    type_slot_pos_.reserve(expected_particles);
    const std::size_t site_cap = expected_particles * static_cast<std::size_t>(stride_);
    site_states_.reserve(site_cap);
    bond_particles_.reserve(site_cap);
    bond_sites_.reserve(site_cap);
    if (complex_tracking_) {
        complex_id_.reserve(expected_particles);
        complex_next_.reserve(expected_particles);
        complex_prev_.reserve(expected_particles);
        complex_head_.reserve(expected_particles);
        complex_size_.reserve(expected_particles);
        if (complex_epoch_tracking_) complex_epochs_.reserve(expected_particles);
    }
}

void GenericGraphState::reserveType(TypeId type, std::size_t expected_count) {
    if (type < slots_by_type_.size() && expected_count > slots_by_type_[type].capacity()) {
        slots_by_type_[type].reserve(expected_count);
    }
}

ParticleId GenericGraphState::create(TypeId type, CompartmentId comp) {
    const auto sites = typeSiteCount(type);
    std::uint32_t slot;
    const bool reused = !free_.empty();
    if (reused) {
        slot = free_.back(); free_.pop_back(); alive_[slot] = 1; types_[slot] = type;
        bound_site_counts_[slot] = 0;
        if (slot >= compartments_.size()) compartments_.resize(slot + 1, 0);
        compartments_[slot] = comp;
    } else {
        slot = static_cast<std::uint32_t>(types_.size());
        types_.push_back(type); generations_.push_back(1); alive_.push_back(1);
        bound_site_counts_.push_back(0);
        compartments_.push_back(comp);
        type_slot_pos_.push_back(0);
        site_states_.resize((static_cast<std::size_t>(slot) + 1) * stride_, 0);
        bond_particles_.resize((static_cast<std::size_t>(slot) + 1) * stride_);
        bond_sites_.resize((static_cast<std::size_t>(slot) + 1) * stride_, 0);
    }
    if (complex_tracking_) {
        if (!reused) {
            complex_id_.push_back(0);
            complex_next_.push_back(slot);
            complex_prev_.push_back(slot);
            complex_head_.push_back(kNoSlot);
            complex_size_.push_back(0);
            if (complex_epoch_tracking_) {
                complex_epochs_.push_back(ComplexEpochs{bond_topology_epoch_, state_mut_epoch_});
            }
            free_cids_.push_back(slot);
        }
        const std::uint32_t cid = allocComplexId();
        complex_id_[slot] = cid;
        complex_next_[slot] = slot;
        complex_prev_[slot] = slot;
        complex_head_[cid] = slot;
        complex_size_[cid] = 1;
        if (complex_epoch_tracking_) {
            complex_epochs_[cid] = ComplexEpochs{bond_topology_epoch_, state_mut_epoch_};
            markComplexTopoDirty(cid);
        }
    }
    auto& typeSlots = slots_by_type_[type];
    type_slot_pos_[slot] = static_cast<std::uint32_t>(typeSlots.size());
    typeSlots.push_back(slot);
    const ParticleId id{slot, generations_[slot]};
    if (reused) {
        for (std::uint16_t s = 0; s < stride_; ++s) {
            const auto o = static_cast<std::size_t>(slot) * stride_ + s;
            site_states_[o] = 0; bond_particles_[o] = {}; bond_sites_[o] = 0;
        }
    }
    (void)sites;
    ++live_count_;
    markSlotDirty(slot);
    return id;
}

void GenericGraphState::createMonomerBatch(
    TypeId type, CompartmentId comp, std::size_t count,
    const std::vector<std::pair<std::uint16_t, std::int32_t>>& site_states) {
    if (count == 0) return;
    const auto nSites = typeSiteCount(type);
    for (const auto& [s, _] : site_states) {
        if (s >= nSites) throw std::out_of_range("invalid molecule site");
    }
    if (!free_.empty() || complex_tracking_ || dirty_tracking_) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto p = create(type, comp);
            for (const auto& [s, val] : site_states) {
                setSiteStateUnchecked(p, s, val);
            }
        }
        return;
    }
    const std::size_t baseSlot = types_.size();
    const std::size_t newCap = baseSlot + count;
    types_.resize(newCap, type);
    generations_.resize(newCap, 1);
    alive_.resize(newCap, 1);
    bound_site_counts_.resize(newCap, 0);
    compartments_.resize(newCap, comp);
    type_slot_pos_.resize(newCap);

    auto& typeSlots = slots_by_type_[type];
    const std::size_t baseTypePos = typeSlots.size();
    typeSlots.resize(baseTypePos + count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t slot = static_cast<std::uint32_t>(baseSlot + i);
        typeSlots[baseTypePos + i] = slot;
        type_slot_pos_[slot] = static_cast<std::uint32_t>(baseTypePos + i);
    }

    const std::size_t newSiteCap = newCap * static_cast<std::size_t>(stride_);
    site_states_.resize(newSiteCap, 0);
    bond_particles_.resize(newSiteCap);
    bond_sites_.resize(newSiteCap, 0);
    if (!site_states.empty()) {
        const std::size_t stride = stride_;
        for (const auto& [s, val] : site_states) {
            if (val == 0) continue;
            std::size_t off = baseSlot * stride + s;
            for (std::size_t i = 0; i < count; ++i, off += stride) {
                site_states_[off] = val;
            }
        }
    }
    live_count_ += count;
}

void GenericGraphState::require(ParticleId id) const {
    if (!alive(id)) throw std::out_of_range("stale or invalid ParticleId");
}

void GenericGraphState::requireSite(ParticleId id, std::uint16_t site) const {
    require(id);
    if (site >= typeSiteCount(types_[id.index])) throw std::out_of_range("invalid molecule site");
}

std::size_t GenericGraphState::offset(ParticleId id, std::uint16_t site) const {
    requireSite(id, site);
    return static_cast<std::size_t>(id.index) * stride_ + site;
}

void GenericGraphState::destroy(ParticleId id) {
    require(id);
    const TypeId oldType = types_[id.index];
    if (bound_site_counts_[id.index] != 0) {
        const auto count = typeSiteCount(oldType);
        for (std::uint16_t s = 0; s < count; ++s) {
            if (boundAtSlot(id.index, s)) unbind(id, s);
        }
    }
    auto& typeSlots = slots_by_type_[oldType];
    const std::uint32_t pos = type_slot_pos_[id.index];
    const std::uint32_t backSlot = typeSlots.back();
    typeSlots[pos] = backSlot;
    type_slot_pos_[backSlot] = pos;
    typeSlots.pop_back();
    if (id.index < compartments_.size()) compartments_[id.index] = 0;
    if (complex_tracking_) unlinkSlotFromComplex(id.index);
    alive_[id.index] = 0; ++generations_[id.index]; free_.push_back(id.index); --live_count_;
    markSlotDirty(id.index);
}

TypeId GenericGraphState::type(ParticleId id) const { require(id); return types_[id.index]; }
CompartmentId GenericGraphState::compartment(ParticleId id) const {
    require(id);
    return id.index < compartments_.size() ? compartments_[id.index] : 0;
}
void GenericGraphState::setCompartment(ParticleId id, CompartmentId comp) {
    require(id);
    if (id.index >= compartments_.size()) compartments_.resize(id.index + 1, 0);
    compartments_[id.index] = comp;
    if (complex_epoch_tracking_) {
        const std::uint32_t cid = complex_id_[id.index];
        complex_epochs_[cid].mut = ++state_mut_epoch_;
        markComplexMutDirty(cid);
    }
    markSlotDirty(id.index, kDirtyCompMask);
}
std::int32_t GenericGraphState::siteState(ParticleId id, std::uint16_t site) const { return site_states_[offset(id, site)]; }
void GenericGraphState::setSiteState(ParticleId id, std::uint16_t site, std::int32_t state) {
    site_states_[offset(id, site)] = state;
    if (complex_epoch_tracking_) {
        const std::uint32_t cid = complex_id_[id.index];
        complex_epochs_[cid].mut = ++state_mut_epoch_;
        markComplexMutDirty(cid);
    }
    markSlotDirty(id.index, siteDirtyBit(site));
}
bool GenericGraphState::bound(ParticleId id, std::uint16_t site) const { return bond_particles_[offset(id, site)].valid(); }

SiteBond GenericGraphState::bond(ParticleId id, std::uint16_t site) const {
    const auto o = offset(id, site);
    return SiteBond{bond_particles_[o], bond_sites_[o]};
}

void GenericGraphState::bind(ParticleId a, std::uint16_t sa, ParticleId b, std::uint16_t sb) {
    (void)offset(a, sa);
    (void)offset(b, sb);
    bindUnchecked(a, sa, b, sb);
}

void GenericGraphState::bindUnchecked(ParticleId a, std::uint16_t sa, ParticleId b, std::uint16_t sb) {
    const auto oa = static_cast<std::size_t>(a.index) * stride_ + sa;
    const auto ob = static_cast<std::size_t>(b.index) * stride_ + sb;
    if (bond_particles_[oa].valid() || bond_particles_[ob].valid()) throw std::invalid_argument("site already bound");
    bond_particles_[oa] = b; bond_sites_[oa] = sb;
    bond_particles_[ob] = a; bond_sites_[ob] = sa;
    const std::uint64_t baMask = (bound_site_counts_[a.index]++ == 0) ? kDirtyBoundMask : 0ULL;
    const std::uint64_t bbMask = (bound_site_counts_[b.index]++ == 0) ? kDirtyBoundMask : 0ULL;
    total_bound_sites_ += 2;
    if (complex_tracking_) {
        std::uint32_t cidA = complex_id_[a.index];
        std::uint32_t cidB = complex_id_[b.index];
        if (cidA != cidB) {
            if (complex_size_[cidA] < complex_size_[cidB]) std::swap(cidA, cidB);
            const std::uint32_t headB = complex_head_[cidB];
            std::uint32_t cur = headB;
            do {
                complex_id_[cur] = cidA;
                markComplexMoved(cur);
                cur = complex_next_[cur];
            } while (cur != headB);
            const std::uint32_t headA = complex_head_[cidA];
            const std::uint32_t tailA = complex_prev_[headA];
            const std::uint32_t tailB = complex_prev_[headB];
            complex_next_[tailA] = headB;
            complex_prev_[headB] = tailA;
            complex_next_[tailB] = headA;
            complex_prev_[headA] = tailB;
            complex_size_[cidA] += complex_size_[cidB];
            freeComplexId(cidB);
        }
        if (complex_epoch_tracking_) {
            complex_epochs_[cidA] = ComplexEpochs{++bond_topology_epoch_, ++state_mut_epoch_};
            markComplexTopoDirty(cidA);
        }
    }
    markSlotDirty(a.index, siteDirtyBit(sa) | baMask);
    markSlotDirty(b.index, siteDirtyBit(sb) | bbMask);
}

void GenericGraphState::unbind(ParticleId a, std::uint16_t sa) {
    (void)offset(a, sa);
    unbindUnchecked(a, sa);
}

void GenericGraphState::unbindUnchecked(ParticleId a, std::uint16_t sa) {
    const auto oa = static_cast<std::size_t>(a.index) * stride_ + sa;
    if (!bond_particles_[oa].valid()) return;
    const ParticleId b = bond_particles_[oa]; const std::uint16_t sb = bond_sites_[oa];
    bond_particles_[oa] = {}; bond_sites_[oa] = 0;
    std::uint64_t baMask = 0ULL;
    if (bound_site_counts_[a.index] > 0) {
        if (--bound_site_counts_[a.index] == 0) baMask = kDirtyBoundMask;
        if (total_bound_sites_ > 0) --total_bound_sites_;
    }
    markSlotDirty(a.index, siteDirtyBit(sa) | baMask);
    bool bAlive = false;
    if (alive(b) && sb < typeSiteCount(types_[b.index])) {
        bAlive = true;
        const auto ob = static_cast<std::size_t>(b.index) * stride_ + sb;
        if (bond_particles_[ob] == a) {
            bond_particles_[ob] = {}; bond_sites_[ob] = 0;
            std::uint64_t bbMask = 0ULL;
            if (bound_site_counts_[b.index] > 0) {
                if (--bound_site_counts_[b.index] == 0) bbMask = kDirtyBoundMask;
                if (total_bound_sites_ > 0) --total_bound_sites_;
            }
            markSlotDirty(b.index, siteDirtyBit(sb) | bbMask);
        }
    }
    if (!complex_tracking_) return;
    const std::uint32_t slotA = a.index;
    const std::uint32_t cid = complex_id_[slotA];
    if (complex_epoch_tracking_) {
        complex_epochs_[cid] = ComplexEpochs{++bond_topology_epoch_, ++state_mut_epoch_};
        markComplexTopoDirty(cid);
    }
    if (!bAlive || a.index == b.index) return;
    const std::uint32_t slotB = b.index;
    if (complex_size_[cid] <= 1) return;
    // O(1) leaf / dimer detach fast paths (no BFS needed).
    if (bound_site_counts_[slotA] == 0) {
        unlinkSlotFromComplex(slotA);
        const std::uint32_t newCid = allocComplexId();
        complex_id_[slotA] = newCid;
        complex_next_[slotA] = slotA;
        complex_prev_[slotA] = slotA;
        complex_head_[newCid] = slotA;
        complex_size_[newCid] = 1;
        if (complex_epoch_tracking_) {
            complex_epochs_[newCid] = ComplexEpochs{bond_topology_epoch_, state_mut_epoch_};
            markComplexTopoDirty(newCid);
        }
        markComplexMoved(slotA);
        return;
    }
    if (bound_site_counts_[slotB] == 0) {
        unlinkSlotFromComplex(slotB);
        const std::uint32_t newCid = allocComplexId();
        complex_id_[slotB] = newCid;
        complex_next_[slotB] = slotB;
        complex_prev_[slotB] = slotB;
        complex_head_[newCid] = slotB;
        complex_size_[newCid] = 1;
        if (complex_epoch_tracking_) {
            complex_epochs_[newCid] = ComplexEpochs{bond_topology_epoch_, state_mut_epoch_};
            markComplexTopoDirty(newCid);
        }
        markComplexMoved(slotB);
        return;
    }
    // General internal edge: interleaved bidirectional BFS from slotA and slotB.
    if (bfs_stamp_.size() < types_.size()) bfs_stamp_.resize(types_.size(), 0);
    if (bfs_epoch_ >= std::numeric_limits<std::uint32_t>::max() - 2) {
        std::fill(bfs_stamp_.begin(), bfs_stamp_.end(), 0);
        bfs_epoch_ = 0;
    }
    const std::uint32_t epA = ++bfs_epoch_;
    const std::uint32_t epB = ++bfs_epoch_;
    split_qa_.clear();
    split_qb_.clear();
    split_qa_.push_back(slotA);
    split_qb_.push_back(slotB);
    bfs_stamp_[slotA] = epA;
    bfs_stamp_[slotB] = epB;
    std::size_t headA = 0, headB = 0;
    while (headA < split_qa_.size() && headB < split_qb_.size()) {
        // Expand one vertex from side A
        {
            const std::uint32_t cur = split_qa_[headA++];
            const auto count = type_site_counts_[types_[cur]];
            const auto base = static_cast<std::size_t>(cur) * stride_;
            for (std::uint16_t site = 0; site < count; ++site) {
                const auto partner = bond_particles_[base + site];
                if (!alive(partner)) continue;
                const std::uint32_t ps = partner.index;
                const std::uint32_t st = bfs_stamp_[ps];
                if (st == epB) return; // Still connected via cycle
                if (st != epA) {
                    bfs_stamp_[ps] = epA;
                    split_qa_.push_back(ps);
                }
            }
        }
        if (headA >= split_qa_.size()) break;
        // Expand one vertex from side B
        {
            const std::uint32_t cur = split_qb_[headB++];
            const auto count = type_site_counts_[types_[cur]];
            const auto base = static_cast<std::size_t>(cur) * stride_;
            for (std::uint16_t site = 0; site < count; ++site) {
                const auto partner = bond_particles_[base + site];
                if (!alive(partner)) continue;
                const std::uint32_t ps = partner.index;
                const std::uint32_t st = bfs_stamp_[ps];
                if (st == epA) return; // Still connected via cycle
                if (st != epB) {
                    bfs_stamp_[ps] = epB;
                    split_qb_.push_back(ps);
                }
            }
        }
    }
    if (headA >= split_qa_.size()) {
        assignSubcomponentNewComplex(split_qa_);
    } else {
        assignSubcomponentNewComplex(split_qb_);
    }
}

std::vector<ParticleId> GenericGraphState::liveParticles() const {
    std::vector<ParticleId> particles;
    particles.reserve(live_count_);
    for (std::size_t index = 0; index < alive_.size(); ++index)
        if (alive_[index] != 0) particles.push_back({static_cast<std::uint32_t>(index), generations_[index]});
    return particles;
}

const std::vector<std::uint32_t>& GenericGraphState::liveSlotsOfType(TypeId type) const {
    static const std::vector<std::uint32_t> empty;
    if (type >= slots_by_type_.size()) return empty;
    return slots_by_type_[type];
}

std::uint32_t GenericGraphState::nextBfsEpoch() const {
    if (bfs_stamp_.size() < types_.size()) bfs_stamp_.resize(types_.size(), 0);
    if (++bfs_epoch_ == 0) {
        std::fill(bfs_stamp_.begin(), bfs_stamp_.end(), 0);
        bfs_epoch_ = 1;
    }
    return bfs_epoch_;
}

bool GenericGraphState::sameComplex(ParticleId a, ParticleId b) const {
    require(a);
    require(b);
    if (a == b) return true;
    if (!anySiteBound(a) || !anySiteBound(b)) return false;
    if (!complex_tracking_) ensureComplexTracking();
    return complex_id_[a.index] == complex_id_[b.index];
}

bool GenericGraphState::stillConnectedWithoutBond(ParticleId a, std::uint16_t sa,
                                                  ParticleId b, std::uint16_t sb) const {
    require(a);
    require(b);
    if (a == b) return true;
    if (bound_site_counts_[a.index] <= 1 || bound_site_counts_[b.index] <= 1) return false;
    if (bound_site_counts_[a.index] > bound_site_counts_[b.index]) {
        std::swap(a, b);
        std::swap(sa, sb);
    }
    const std::uint32_t slotA = a.index;
    const std::uint32_t slotB = b.index;
    // Fast 1-hop parallel-bond check from the lower-degree endpoint (and 2-hop triangle
    // check when the lower-degree endpoint has degree 2, avoiding BFS/stamp traffic).
    {
        const auto countA = type_site_counts_[types_[slotA]];
        const auto baseA = static_cast<std::size_t>(slotA) * stride_;
        ParticleId onlyOther{};
        for (std::uint16_t site = 0; site < countA; ++site) {
            if (site == sa) continue;
            const auto partner = bond_particles_[baseA + site];
            if (!alive(partner)) continue;
            if (partner == b) return true;
            onlyOther = partner;
        }
        if (bound_site_counts_[slotA] == 2 && onlyOther.valid()) {
            const std::uint32_t slotC = onlyOther.index;
            const auto countC = type_site_counts_[types_[slotC]];
            const auto baseC = static_cast<std::size_t>(slotC) * stride_;
            for (std::uint16_t site = 0; site < countC; ++site) {
                const auto partner = bond_particles_[baseC + site];
                if (partner == b && alive(partner)) return true;
            }
            // If slotC also has degree <= 2, its only two bonds are to slotA and a non-b node
            // (or none); fall through to BFS only if slotC has degree >= 2.
            if (bound_site_counts_[slotC] <= 1) return false;
        }
    }
    // Interleaved bidirectional BFS explores O(min(|compA|, |compB|)).
    if (bfs_stamp_.size() < types_.size()) bfs_stamp_.resize(types_.size(), 0);
    if (bfs_epoch_ >= std::numeric_limits<std::uint32_t>::max() - 2) {
        std::fill(bfs_stamp_.begin(), bfs_stamp_.end(), 0);
        bfs_epoch_ = 0;
    }
    const std::uint32_t epA = ++bfs_epoch_;
    const std::uint32_t epB = ++bfs_epoch_;
    split_qa_.clear();
    split_qb_.clear();
    split_qa_.push_back(slotA);
    split_qb_.push_back(slotB);
    bfs_stamp_[slotA] = epA;
    bfs_stamp_[slotB] = epB;
    std::size_t headA = 0, headB = 0;
    while (headA < split_qa_.size() && headB < split_qb_.size()) {
        {
            const std::uint32_t cur = split_qa_[headA++];
            const auto count = type_site_counts_[types_[cur]];
            const auto base = static_cast<std::size_t>(cur) * stride_;
            for (std::uint16_t site = 0; site < count; ++site) {
                if (cur == slotA && site == sa) continue;
                const auto partner = bond_particles_[base + site];
                if (!alive(partner)) continue;
                const std::uint32_t ps = partner.index;
                const std::uint32_t st = bfs_stamp_[ps];
                if (st == epB) return true;
                if (st != epA) {
                    bfs_stamp_[ps] = epA;
                    split_qa_.push_back(ps);
                }
            }
        }
        if (headA >= split_qa_.size()) break;
        {
            const std::uint32_t cur = split_qb_[headB++];
            const auto count = type_site_counts_[types_[cur]];
            const auto base = static_cast<std::size_t>(cur) * stride_;
            for (std::uint16_t site = 0; site < count; ++site) {
                if (cur == slotB && site == sb) continue;
                const auto partner = bond_particles_[base + site];
                if (!alive(partner)) continue;
                const std::uint32_t ps = partner.index;
                const std::uint32_t st = bfs_stamp_[ps];
                if (st == epA) return true;
                if (st != epB) {
                    bfs_stamp_[ps] = epB;
                    split_qb_.push_back(ps);
                }
            }
        }
    }
    return false;
}

bool GenericGraphState::hasCycleInCurrentState() const {
    if (total_bound_sites_ == 0) return false;
    const auto epoch = nextBfsEpoch();
    for (std::uint32_t slot = 0; slot < static_cast<std::uint32_t>(alive_.size()); ++slot) {
        if (alive_[slot] == 0 || bound_site_counts_[slot] == 0 || bfs_stamp_[slot] == epoch) continue;
        const ParticleId root{slot, generations_[slot]};
        bfs_queue_.clear();
        bfs_queue_.push_back(root);
        bfs_stamp_[slot] = epoch;
        std::size_t half_edges = 0;
        for (std::size_t head = 0; head < bfs_queue_.size(); ++head) {
            const auto current = bfs_queue_[head];
            const auto count = type_site_counts_[types_[current.index]];
            const auto base = static_cast<std::size_t>(current.index) * stride_;
            for (std::uint16_t site = 0; site < count; ++site) {
                const auto partner = bond_particles_[base + site];
                if (!alive(partner)) continue;
                ++half_edges;
                if (partner == current) return true; // self-bond cycle
                if (bfs_stamp_[partner.index] != epoch) {
                    bfs_stamp_[partner.index] = epoch;
                    bfs_queue_.push_back(partner);
                }
            }
        }
        const std::size_t edges = half_edges / 2;
        if (edges >= bfs_queue_.size()) return true;
    }
    return false;
}

std::uint32_t GenericGraphState::complexId(ParticleId id) const {
    require(id);
    if (!complex_tracking_) ensureComplexTracking();
    return complex_id_[id.index];
}

void GenericGraphState::complexMembers(ParticleId root, std::vector<ParticleId>& out) const {
    require(root);
    if (!complex_tracking_) ensureComplexTracking();
    out.clear();
    const std::uint32_t start = root.index;
    std::uint32_t cur = start;
    do {
        out.push_back(ParticleId{cur, generations_[cur]});
        cur = complex_next_[cur];
    } while (cur != start);
}

std::string GenericGraphState::snapshot() const {
    std::ostringstream out;
    out << stride_ << ':' << live_count_ << ':' << types_.size() << ';';
    for (std::size_t i = 0; i < types_.size(); ++i) {
        out << types_[i] << ':' << generations_[i] << ':' << static_cast<unsigned>(alive_[i]) << ';';
        for (std::uint16_t site = 0; site < stride_; ++site) {
            const auto offset = i * stride_ + site;
            out << site_states_[offset] << ':' << bond_particles_[offset].index << ':'
                << bond_particles_[offset].generation << ':' << bond_sites_[offset] << ';';
        }
    }
    out << "free:" << free_.size() << ':';
    for (const auto slot : free_) out << slot << ',';
    return out.str();
}

std::string GenericGraphState::canonicalState() const {
    auto particles = liveParticles();
    std::sort(particles.begin(), particles.end(), [this](ParticleId a, ParticleId b) {
        if (type(a) != type(b)) return type(a) < type(b);
        if (a.index != b.index) return a.index < b.index;
        return a.generation < b.generation;
    });
    std::unordered_map<std::uint64_t, std::size_t> positions;
    for (std::size_t i = 0; i < particles.size(); ++i) {
        const auto key = (static_cast<std::uint64_t>(particles[i].index) << 32) |
                         particles[i].generation;
        positions.emplace(key, i);
    }
    std::ostringstream out;
    for (const auto particle : particles) {
        out << type(particle) << '[';
        const auto count = typeSiteCount(type(particle));
        for (std::uint16_t site = 0; site < count; ++site) {
            if (site != 0) out << ',';
            out << siteState(particle, site) << '/';
            const auto bond_info = bond(particle, site);
            if (!bond_info.particle.valid()) {
                out << '-';
            } else {
                const auto key = (static_cast<std::uint64_t>(bond_info.particle.index) << 32) |
                                 bond_info.particle.generation;
                const auto found = positions.find(key);
                out << (found == positions.end() ? std::numeric_limits<std::size_t>::max() : found->second)
                    << '.' << bond_info.site;
            }
        }
        out << "]";
    }
    return out.str();
}

bool GenericGraphState::matchesLocal(ParticleId id, const std::vector<PredicateIR>& predicates) const {
    require(id);
    for (const auto& p : predicates) {
        if (p.molecule_type != type(id)) return false;
        switch (p.kind) {
            case PredicateKind::SiteStateEq:
                if (siteState(id, p.site) != p.value) return false;
                break;
            case PredicateKind::SiteBound:
                if (!bound(id, p.site)) return false;
                break;
            case PredicateKind::SiteFree:
                if (bound(id, p.site)) return false;
                break;
            default:
                return false; // non-local/topological predicate needs a specialized matcher
        }
    }
    return true;
}

std::vector<FamilyId> GenericGraphState::affectedFamilies(TypeId type, std::uint16_t site,
                                                           PredicateKind kind, std::int32_t value) const {
    const auto it = model_->dependencies.feature_to_families.find(encodeFeature(type, site, kind, value));
    return it == model_->dependencies.feature_to_families.end() ? std::vector<FamilyId>{} : it->second;
}

} // namespace nfnext
