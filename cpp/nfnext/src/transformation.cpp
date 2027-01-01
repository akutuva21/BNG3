#include "nfnext/transformation.hpp"

#include "nfnext/generic_state.hpp"
#include "nfnext/nfir.hpp"
#include "nfnext/validator.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <sstream>

namespace nfnext {
namespace {

const MoleculeTypeIR& typeFor(const ModelIR& model, TypeId type) {
    if (type < model.molecule_types.size() && model.molecule_types[type].id == type) {
        return model.molecule_types[type];
    }
    for (const auto& declaration : model.molecule_types)
        if (declaration.id == type) return declaration;
    throw TransformationCompileError("transformation references unknown molecule type");
}

void validateState(const MoleculeTypeIR& type, std::uint32_t site, std::int32_t state) {
    if (site >= type.sites.size())
        throw TransformationCompileError("transformation references unknown site");
    if (!type.sites[site].states.empty() &&
        (state < 0 || static_cast<std::size_t>(state) >= type.sites[site].states.size()))
        throw TransformationCompileError("transformation sets an invalid site state");
}

ParticleId embedded(const MatchEmbedding& embedding, std::size_t node,
                    const GenericGraphState& state) {
    ParticleId particle;
    try {
        particle = embedding.particle(node);
    } catch (const std::out_of_range&) {
        throw TransformationError("transformation references an unbound embedding node");
    }
    if (!state.alive(particle)) throw StaleEmbeddingError("transformation embedding is stale");
    return particle;
}

void recordBond(MutationSet& mutations, Mutation::Kind kind,
                ParticleId first, std::uint32_t first_site,
                ParticleId second, std::uint32_t second_site,
                const GenericGraphState& state) {
    Mutation mutation;
    mutation.kind = kind;
    mutation.first = {state.type(first), first_site};
    mutation.second = {state.type(second), second_site};
    mutation.first_particle = first;
    mutation.second_particle = second;
    mutations.record(std::move(mutation));
}

bool validateBeforeExecute(const TransformationIR& transformation, const MatchEmbedding& embedding,
                           const GenericGraphState& state) {
    for (const auto particle : embedding.particles()) {
        if (!particle.valid() || !state.alive(particle))
            throw StaleEmbeddingError("transformation embedding is stale");
    }
    std::set<std::pair<ParticleId, std::uint16_t>> unbound_in_tx;
    std::set<std::pair<ParticleId, std::uint16_t>> bound_in_tx;
    std::set<CreatedMoleculeId> created_in_tx;
    std::set<std::pair<CreatedMoleculeId, std::uint16_t>> created_bound_in_tx;
    std::set<ParticleId> destroyed_in_tx;

    auto siteCurrentlyBound = [&](ParticleId p, std::uint16_t s) -> bool {
        if (bound_in_tx.count({p, s})) return true;
        if (unbound_in_tx.count({p, s})) return false;
        return state.bound(p, s);
    };

    const auto& ops = transformation.operations();
    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        const auto& op = ops[idx];
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto particle = embedded(embedding, op.first_node, state);
                if (destroyed_in_tx.count(particle))
                    throw StaleEmbeddingError("transformation embedding is stale");
                const auto site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto& type = typeFor(state.model(), state.type(particle));
                validateState(type, site, op.state);
                break;
            }
            case TransformationOpKind::AddBond: {
                const auto first = embedded(embedding, op.first_node, state);
                const auto second = embedded(embedding, op.second_node, state);
                if (destroyed_in_tx.count(first) || destroyed_in_tx.count(second))
                    throw StaleEmbeddingError("transformation embedding is stale");
                const auto first_site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto second_site = embedding.mappedSite(op.second_node, static_cast<std::uint16_t>(op.second_site));
                if ((first == second && first_site == second_site) ||
                    siteCurrentlyBound(first, first_site) ||
                    siteCurrentlyBound(second, second_site))
                    throw TransformationError("transformation binds an already-bound site");
                unbound_in_tx.erase({first, first_site});
                unbound_in_tx.erase({second, second_site});
                bound_in_tx.emplace(first, first_site);
                bound_in_tx.emplace(second, second_site);
                break;
            }
            case TransformationOpKind::DeleteBond: {
                const auto first = embedded(embedding, op.first_node, state);
                const auto second = embedded(embedding, op.second_node, state);
                if (destroyed_in_tx.count(first) || destroyed_in_tx.count(second))
                    throw StaleEmbeddingError("transformation embedding is stale");
                const auto first_site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto second_site = embedding.mappedSite(op.second_node, static_cast<std::uint16_t>(op.second_site));
                if (bound_in_tx.count({first, first_site}) || bound_in_tx.count({second, second_site})) {
                    // Deleting a bond added earlier in the same tx is rare; fall back to transactional copy.
                    return false;
                }
                if (unbound_in_tx.count({first, first_site}) || unbound_in_tx.count({second, second_site}))
                    throw TransformationError("transformation deletes a missing bond");
                const auto first_bond = state.bond(first, first_site);
                const auto second_bond = state.bond(second, second_site);
                if (first_bond.particle != second || first_bond.site != second_site ||
                    second_bond.particle != first || second_bond.site != first_site)
                    throw TransformationError("transformation deletes a missing bond");
                unbound_in_tx.emplace(first, first_site);
                unbound_in_tx.emplace(second, second_site);
                break;
            }
            case TransformationOpKind::CreateMolecule: {
                const auto& type = typeFor(state.model(), op.molecule_type);
                for (const auto& initial : op.initial_states) validateState(type, initial.first, initial.second);
                created_in_tx.insert(op.created);
                break;
            }
            case TransformationOpKind::AddBondExistingToCreated: {
                const auto first = embedded(embedding, op.first_node, state);
                if (destroyed_in_tx.count(first))
                    throw StaleEmbeddingError("transformation embedding is stale");
                if (!created_in_tx.count(op.created))
                    throw TransformationError("bond references a molecule not yet created");
                const auto first_site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto created_site = static_cast<std::uint16_t>(op.second_site);
                if (siteCurrentlyBound(first, first_site) ||
                    created_bound_in_tx.count({op.created, created_site}))
                    throw TransformationError("transformation binds an already-bound site");
                unbound_in_tx.erase({first, first_site});
                bound_in_tx.emplace(first, first_site);
                created_bound_in_tx.emplace(op.created, created_site);
                break;
            }
            case TransformationOpKind::AddBondCreated: {
                if (!created_in_tx.count(op.created) || !created_in_tx.count(op.second_created))
                    throw TransformationError("bond references a molecule not yet created");
                const auto s1 = static_cast<std::uint16_t>(op.first_site);
                const auto s2 = static_cast<std::uint16_t>(op.second_site);
                if ((op.created == op.second_created && s1 == s2) ||
                    created_bound_in_tx.count({op.created, s1}) ||
                    created_bound_in_tx.count({op.second_created, s2}))
                    throw TransformationError("transformation binds an already-bound site");
                created_bound_in_tx.emplace(op.created, s1);
                created_bound_in_tx.emplace(op.second_created, s2);
                break;
            }
            case TransformationOpKind::DestroyMolecule: {
                const auto particle = embedded(embedding, op.first_node, state);
                if (destroyed_in_tx.count(particle))
                    throw StaleEmbeddingError("transformation embedding is stale");
                destroyed_in_tx.insert(particle);
                break;
            }
            case TransformationOpKind::DestroyComplex: {
                const auto root = embedded(embedding, op.first_node, state);
                if (destroyed_in_tx.count(root))
                    throw StaleEmbeddingError("transformation embedding is stale");
                // If there are more ops after DestroyComplex, validate via copy to be 100% safe.
                if (idx + 1 < ops.size()) return false;
                destroyed_in_tx.insert(root);
                break;
            }
        }
    }
    return true;
}

void execute(const TransformationIR& transformation, const MatchEmbedding& embedding,
             GenericGraphState& state, TransformationResult& result) {
    for (const auto particle : embedding.particles()) {
        if (!particle.valid() || !state.alive(particle))
            throw StaleEmbeddingError("transformation embedding is stale");
    }
    result.setReactantParticles(embedding.particles());
    std::map<CreatedMoleculeId, ParticleId> created;
    std::vector<ParticleId> complex_members_scratch;
    for (const auto& op : transformation.operations()) {
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto particle = embedded(embedding, op.first_node, state);
                const auto site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto& type = typeFor(state.model(), state.type(particle));
                validateState(type, site, op.state);
                const auto old_state = state.siteState(particle, site);
                state.setSiteState(particle, site, op.state);
                result.mutations.record(Mutation::siteStateChanged(
                    particle, site, old_state, op.state));
                break;
            }
            case TransformationOpKind::AddBond:
            case TransformationOpKind::DeleteBond: {
                const auto first = embedded(embedding, op.first_node, state);
                const auto second = embedded(embedding, op.second_node, state);
                const auto first_site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto second_site = embedding.mappedSite(op.second_node, static_cast<std::uint16_t>(op.second_site));
                if (op.kind == TransformationOpKind::AddBond) {
                    if (state.bound(first, first_site) || state.bound(second, second_site))
                        throw TransformationError("transformation binds an already-bound site");
                    state.bind(first, first_site, second, second_site);
                    recordBond(result.mutations, Mutation::Kind::Bind, first, first_site,
                               second, second_site, state);
                } else {
                    const auto first_bond = state.bond(first, first_site);
                    const auto second_bond = state.bond(second, second_site);
                    if (first_bond.particle != second || first_bond.site != second_site ||
                        second_bond.particle != first || second_bond.site != first_site)
                        throw TransformationError("transformation deletes a missing bond");
                    state.unbind(first, first_site);
                    recordBond(result.mutations, Mutation::Kind::Unbind, first, first_site,
                               second, second_site, state);
                }
                break;
            }
            case TransformationOpKind::CreateMolecule: {
                const auto& type = typeFor(state.model(), op.molecule_type);
                for (const auto& initial : op.initial_states) validateState(type, initial.first, initial.second);
                const auto particle = state.create(op.molecule_type, op.initial_compartment);
                created.emplace(op.created, particle);
                result.recordCreated(op.created, particle);
                for (const auto& initial : op.initial_states)
                    state.setSiteState(particle, static_cast<std::uint16_t>(initial.first), initial.second);
                break;
            }
            case TransformationOpKind::AddBondExistingToCreated: {
                const auto first = embedded(embedding, op.first_node, state);
                const auto found = created.find(op.created);
                if (found == created.end()) throw TransformationError("bond references a molecule not yet created");
                const auto first_site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto second_site = static_cast<std::uint16_t>(op.second_site);
                if (state.bound(first, first_site) || state.bound(found->second, second_site))
                    throw TransformationError("transformation binds an already-bound site");
                state.bind(first, first_site, found->second, second_site);
                recordBond(result.mutations, Mutation::Kind::Bind, first, first_site,
                           found->second, op.second_site, state);
                break;
            }
            case TransformationOpKind::AddBondCreated: {
                const auto first = created.find(op.created);
                const auto second = created.find(op.second_created);
                if (first == created.end() || second == created.end())
                    throw TransformationError("bond references a molecule not yet created");
                if (state.bound(first->second, static_cast<std::uint16_t>(op.first_site)) ||
                    state.bound(second->second, static_cast<std::uint16_t>(op.second_site)))
                    throw TransformationError("transformation binds an already-bound site");
                state.bind(first->second, static_cast<std::uint16_t>(op.first_site), second->second,
                           static_cast<std::uint16_t>(op.second_site));
                recordBond(result.mutations, Mutation::Kind::Bind, first->second, op.first_site,
                           second->second, op.second_site, state);
                break;
            }
            case TransformationOpKind::DestroyMolecule: {
                const auto particle = embedded(embedding, op.first_node, state);
                state.destroy(particle);
                break;
            }
            case TransformationOpKind::DestroyComplex: {
                const auto root = embedded(embedding, op.first_node, state);
                state.complexMembers(root, complex_members_scratch);
                for (const auto particle : complex_members_scratch) {
                    if (state.alive(particle)) state.destroy(particle);
                }
                break;
            }
        }
    }
}

} // namespace

CompiledTransformation compileTransformation(const TransformationIR& transformation,
                                             const ModelIR& model) {
    validateModel(model);
    std::set<CreatedMoleculeId> created;
    std::set<std::pair<CreatedMoleculeId, std::uint32_t>> occupied_created_sites;
    std::vector<std::pair<std::size_t, std::uint32_t>> write_set;
    for (const auto& op : transformation.operations()) {
        switch (op.kind) {
            case TransformationOpKind::SetState:
                if (std::find(write_set.begin(), write_set.end(),
                              std::make_pair(op.first_node, op.first_site)) == write_set.end())
                    write_set.emplace_back(op.first_node, op.first_site);
                break;
            case TransformationOpKind::CreateMolecule: {
                if (!created.insert(op.created).second)
                    throw TransformationCompileError("duplicate created-molecule ID");
                const auto& type = typeFor(model, op.molecule_type);
                std::set<std::uint32_t> initial_sites;
                for (const auto& initial : op.initial_states) {
                    if (!initial_sites.insert(initial.first).second)
                        throw TransformationCompileError("duplicate initial site state");
                    validateState(type, initial.first, initial.second);
                }
                break;
            }
            case TransformationOpKind::AddBondExistingToCreated:
                if (!created.count(op.created))
                    throw TransformationCompileError("bond references a molecule not yet created");
                if (!occupied_created_sites.emplace(op.created, op.second_site).second)
                    throw TransformationCompileError("created molecule site is bound twice");
                break;
            case TransformationOpKind::AddBondCreated:
                if (!created.count(op.created) || !created.count(op.second_created))
                    throw TransformationCompileError("bond references a molecule not yet created");
                if (!occupied_created_sites.emplace(op.created, op.first_site).second ||
                    !occupied_created_sites.emplace(op.second_created, op.second_site).second)
                    throw TransformationCompileError("created molecule site is bound twice");
                break;
            case TransformationOpKind::AddBond:
            case TransformationOpKind::DeleteBond:
            case TransformationOpKind::DestroyMolecule:
            case TransformationOpKind::DestroyComplex:
                break;
        }
    }
    const auto& ops = transformation.operations();
    bool saw_add_bond = false;
    bool fast_direct_ok = (ops.size() <= 16);
    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        const auto& op = ops[idx];
        if (op.kind == TransformationOpKind::AddBond ||
            op.kind == TransformationOpKind::AddBondExistingToCreated) {
            saw_add_bond = true;
        } else if (op.kind == TransformationOpKind::DeleteBond && saw_add_bond) {
            fast_direct_ok = false;
        } else if (op.kind == TransformationOpKind::DestroyComplex && idx + 1 < ops.size()) {
            fast_direct_ok = false;
        }
    }
    return CompiledTransformation(transformation, model, std::move(write_set), fast_direct_ok);
}

CompiledTransformation CompiledTransformation::inverseFor(const MatchEmbedding& embedding,
                                                           const GenericGraphState& state) const {
    TransformationIR inverse;
    for (auto it = ir_.ops_.rbegin(); it != ir_.ops_.rend(); ++it) {
        const auto& op = *it;
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto particle = embedded(embedding, op.first_node, state);
                const auto site = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                inverse.setState(op.first_node, site, state.siteState(particle, site));
                break;
            }
            case TransformationOpKind::AddBond: {
                const auto s1 = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto s2 = embedding.mappedSite(op.second_node, static_cast<std::uint16_t>(op.second_site));
                inverse.deleteBond(op.first_node, s1, op.second_node, s2);
                break;
            }
            case TransformationOpKind::DeleteBond: {
                const auto s1 = embedding.mappedSite(op.first_node, static_cast<std::uint16_t>(op.first_site));
                const auto s2 = embedding.mappedSite(op.second_node, static_cast<std::uint16_t>(op.second_site));
                inverse.addBond(op.first_node, s1, op.second_node, s2);
                break;
            }
            default:
                throw TransformationError("inverse is not defined for this transformation");
        }
    }
    return compileTransformation(inverse, *model_);
}

TransformationResult applyTransformation(const TransformationIR& transformation,
                                          const MatchEmbedding& embedding,
                                          GenericGraphState& state) {
    return applyTransformation(compileTransformation(transformation, state.model()), embedding, state);
}

TransformationResult applyTransformation(const CompiledTransformation& transformation,
                                          const MatchEmbedding& embedding,
                                          GenericGraphState& state) {
    TransformationResult result;
    if (validateBeforeExecute(transformation.ir_, embedding, state)) {
        execute(transformation.ir_, embedding, state, result);
        return result;
    }
    GenericGraphState candidate = state;
    execute(transformation.ir_, embedding, candidate, result);
    state = std::move(candidate);
    return result;
}

void applyTransformationDirect(
    const CompiledTransformation& transformation,
    const ParticleId* reactant_particles,
    std::size_t reactant_count,
    const std::vector<std::vector<std::uint16_t>>* site_maps,
    GenericGraphState& state,
    std::vector<std::pair<CreatedMoleculeId, ParticleId>>* created_out) {
    if (created_out != nullptr) created_out->clear();
    const auto& ops = transformation.ir_.operations();

    auto fallbackFull = [&]() {
        MatchEmbedding emb;
        for (std::size_t node = 0; node < reactant_count; ++node) {
            emb.bindNode(node, reactant_particles[node]);
        }
        if (site_maps != nullptr && !site_maps->empty()) {
            emb.setSiteMaps(*site_maps);
        }
        const auto res = applyTransformation(transformation, emb, state);
        if (created_out != nullptr) {
            created_out->reserve(res.created_.size());
            for (const auto& kv : res.created_) created_out->push_back(kv);
        }
    };

    if (!transformation.fast_direct_ok_) {
        fallbackFull();
        return;
    }

    for (std::size_t i = 0; i < reactant_count; ++i) {
        const auto p = reactant_particles[i];
        if (!p.valid() || !state.alive(p)) {
            throw StaleEmbeddingError("transformation embedding is stale");
        }
    }

    auto mappedSite = [&](std::size_t node, std::uint32_t pat_site) noexcept -> std::uint16_t {
        if (site_maps != nullptr && node < site_maps->size() &&
            pat_site < (*site_maps)[node].size()) {
            return (*site_maps)[node][pat_site];
        }
        return static_cast<std::uint16_t>(pat_site);
    };

    auto embeddedDirect = [&](std::size_t node) -> ParticleId {
        if (node >= reactant_count) {
            throw TransformationError("transformation references an unbound embedding node");
        }
        const auto p = reactant_particles[node];
        if (!state.alive(p)) throw StaleEmbeddingError("transformation embedding is stale");
        return p;
    };

    const auto& model = state.model();

    // Fast single-op paths (zero heap allocations, O(1) inline validation).
    if (ops.size() == 1) {
        const auto& op = ops[0];
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto p = embeddedDirect(op.first_node);
                const auto site = mappedSite(op.first_node, op.first_site);
                const auto& type = typeFor(model, state.typeAtSlot(p.index));
                validateState(type, site, op.state);
                state.setSiteState(p, site, op.state);
                return;
            }
            case TransformationOpKind::AddBond: {
                const auto first = embeddedDirect(op.first_node);
                const auto second = embeddedDirect(op.second_node);
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = mappedSite(op.second_node, op.second_site);
                if (first == second && s1 == s2) {
                    throw TransformationError("transformation binds an already-bound site");
                }
                const auto& t1 = typeFor(model, state.typeAtSlot(first.index));
                const auto& t2 = typeFor(model, state.typeAtSlot(second.index));
                if (s1 >= t1.sites.size() || s2 >= t2.sites.size()) {
                    throw std::out_of_range("invalid site index");
                }
                if (state.boundAtOffset(state.slotBase(first.index) + s1) ||
                    state.boundAtOffset(state.slotBase(second.index) + s2)) {
                    throw TransformationError("transformation binds an already-bound site");
                }
                state.bind(first, s1, second, s2);
                return;
            }
            case TransformationOpKind::DeleteBond: {
                const auto first = embeddedDirect(op.first_node);
                const auto second = embeddedDirect(op.second_node);
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = mappedSite(op.second_node, op.second_site);
                const auto& t1 = typeFor(model, state.typeAtSlot(first.index));
                const auto& t2 = typeFor(model, state.typeAtSlot(second.index));
                if (s1 >= t1.sites.size() || s2 >= t2.sites.size()) {
                    throw std::out_of_range("invalid site index");
                }
                const auto b1 = state.bondAtOffset(state.slotBase(first.index) + s1);
                const auto b2 = state.bondAtOffset(state.slotBase(second.index) + s2);
                if (b1.particle != second || b1.site != s2 ||
                    b2.particle != first || b2.site != s1) {
                    throw TransformationError("transformation deletes a missing bond");
                }
                state.unbind(first, s1);
                return;
            }
            case TransformationOpKind::CreateMolecule: {
                const auto& type = typeFor(model, op.molecule_type);
                for (const auto& initial : op.initial_states) {
                    validateState(type, initial.first, initial.second);
                }
                const auto p = state.create(op.molecule_type, op.initial_compartment);
                for (const auto& initial : op.initial_states) {
                    state.setSiteState(p, static_cast<std::uint16_t>(initial.first), initial.second);
                }
                if (created_out != nullptr) created_out->emplace_back(op.created, p);
                return;
            }
            case TransformationOpKind::DestroyMolecule: {
                const auto p = embeddedDirect(op.first_node);
                state.destroy(p);
                return;
            }
            case TransformationOpKind::DestroyComplex: {
                const auto root = embeddedDirect(op.first_node);
                std::vector<ParticleId> members;
                state.complexMembers(root, members);
                for (const auto p : members) {
                    if (state.alive(p)) state.destroy(p);
                }
                return;
            }
            case TransformationOpKind::AddBondExistingToCreated:
            case TransformationOpKind::AddBondCreated:
                throw TransformationError("bond references a molecule not yet created");
        }
    }

    // Multi-op fast path (ops.size() <= 16): stack-array validation, zero std::set/std::map allocs.
    using SiteKey = std::pair<ParticleId, std::uint16_t>;
    using CreatedSiteKey = std::pair<CreatedMoleculeId, std::uint16_t>;
    std::array<SiteKey, 32> unbound_arr{};
    std::size_t n_unbound = 0;
    std::array<SiteKey, 32> bound_arr{};
    std::size_t n_bound = 0;
    std::array<CreatedMoleculeId, 16> created_ids{};
    std::size_t n_created_ids = 0;
    std::array<CreatedSiteKey, 32> created_bound_arr{};
    std::size_t n_created_bound = 0;
    std::array<ParticleId, 16> destroyed_arr{};
    std::size_t n_destroyed = 0;

    auto containsSite = [](const std::array<SiteKey, 32>& arr, std::size_t n, SiteKey key) noexcept {
        for (std::size_t i = 0; i < n; ++i) if (arr[i] == key) return true;
        return false;
    };
    auto eraseSite = [](std::array<SiteKey, 32>& arr, std::size_t& n, SiteKey key) noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            if (arr[i] == key) { arr[i] = arr[--n]; return; }
        }
    };
    auto pushSite = [&](std::array<SiteKey, 32>& arr, std::size_t& n, SiteKey key) noexcept {
        if (!containsSite(arr, n, key) && n < arr.size()) arr[n++] = key;
    };
    auto isDestroyed = [&](ParticleId p) noexcept {
        for (std::size_t i = 0; i < n_destroyed; ++i) if (destroyed_arr[i] == p) return true;
        return false;
    };
    auto hasCreatedId = [&](CreatedMoleculeId id) noexcept {
        for (std::size_t i = 0; i < n_created_ids; ++i) if (created_ids[i] == id) return true;
        return false;
    };
    auto hasCreatedBound = [&](CreatedSiteKey k) noexcept {
        for (std::size_t i = 0; i < n_created_bound; ++i) if (created_bound_arr[i] == k) return true;
        return false;
    };
    auto siteCurrentlyBound = [&](ParticleId p, std::uint16_t s) -> bool {
        if (containsSite(bound_arr, n_bound, {p, s})) return true;
        if (containsSite(unbound_arr, n_unbound, {p, s})) return false;
        const auto& t = typeFor(model, state.typeAtSlot(p.index));
        if (s >= t.sites.size()) throw std::out_of_range("invalid site index");
        return state.boundAtOffset(state.slotBase(p.index) + s);
    };

    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        const auto& op = ops[idx];
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto p = embeddedDirect(op.first_node);
                if (isDestroyed(p)) throw StaleEmbeddingError("transformation embedding is stale");
                const auto site = mappedSite(op.first_node, op.first_site);
                validateState(typeFor(model, state.typeAtSlot(p.index)), site, op.state);
                break;
            }
            case TransformationOpKind::AddBond: {
                const auto first = embeddedDirect(op.first_node);
                const auto second = embeddedDirect(op.second_node);
                if (isDestroyed(first) || isDestroyed(second))
                    throw StaleEmbeddingError("transformation embedding is stale");
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = mappedSite(op.second_node, op.second_site);
                if ((first == second && s1 == s2) ||
                    siteCurrentlyBound(first, s1) || siteCurrentlyBound(second, s2))
                    throw TransformationError("transformation binds an already-bound site");
                eraseSite(unbound_arr, n_unbound, {first, s1});
                eraseSite(unbound_arr, n_unbound, {second, s2});
                pushSite(bound_arr, n_bound, {first, s1});
                pushSite(bound_arr, n_bound, {second, s2});
                break;
            }
            case TransformationOpKind::DeleteBond: {
                const auto first = embeddedDirect(op.first_node);
                const auto second = embeddedDirect(op.second_node);
                if (isDestroyed(first) || isDestroyed(second))
                    throw StaleEmbeddingError("transformation embedding is stale");
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = mappedSite(op.second_node, op.second_site);
                if (containsSite(bound_arr, n_bound, {first, s1}) ||
                    containsSite(bound_arr, n_bound, {second, s2})) {
                    fallbackFull();
                    return;
                }
                if (containsSite(unbound_arr, n_unbound, {first, s1}) ||
                    containsSite(unbound_arr, n_unbound, {second, s2}))
                    throw TransformationError("transformation deletes a missing bond");
                const auto& t1 = typeFor(model, state.typeAtSlot(first.index));
                const auto& t2 = typeFor(model, state.typeAtSlot(second.index));
                if (s1 >= t1.sites.size() || s2 >= t2.sites.size())
                    throw std::out_of_range("invalid site index");
                const auto b1 = state.bondAtOffset(state.slotBase(first.index) + s1);
                const auto b2 = state.bondAtOffset(state.slotBase(second.index) + s2);
                if (b1.particle != second || b1.site != s2 ||
                    b2.particle != first || b2.site != s1)
                    throw TransformationError("transformation deletes a missing bond");
                pushSite(unbound_arr, n_unbound, {first, s1});
                pushSite(unbound_arr, n_unbound, {second, s2});
                break;
            }
            case TransformationOpKind::CreateMolecule: {
                const auto& type = typeFor(model, op.molecule_type);
                for (const auto& initial : op.initial_states) validateState(type, initial.first, initial.second);
                if (!hasCreatedId(op.created)) created_ids[n_created_ids++] = op.created;
                break;
            }
            case TransformationOpKind::AddBondExistingToCreated: {
                const auto first = embeddedDirect(op.first_node);
                if (isDestroyed(first)) throw StaleEmbeddingError("transformation embedding is stale");
                if (!hasCreatedId(op.created))
                    throw TransformationError("bond references a molecule not yet created");
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = static_cast<std::uint16_t>(op.second_site);
                if (siteCurrentlyBound(first, s1) || hasCreatedBound({op.created, s2}))
                    throw TransformationError("transformation binds an already-bound site");
                eraseSite(unbound_arr, n_unbound, {first, s1});
                pushSite(bound_arr, n_bound, {first, s1});
                created_bound_arr[n_created_bound++] = {op.created, s2};
                break;
            }
            case TransformationOpKind::AddBondCreated: {
                if (!hasCreatedId(op.created) || !hasCreatedId(op.second_created))
                    throw TransformationError("bond references a molecule not yet created");
                const auto s1 = static_cast<std::uint16_t>(op.first_site);
                const auto s2 = static_cast<std::uint16_t>(op.second_site);
                if ((op.created == op.second_created && s1 == s2) ||
                    hasCreatedBound({op.created, s1}) || hasCreatedBound({op.second_created, s2}))
                    throw TransformationError("transformation binds an already-bound site");
                created_bound_arr[n_created_bound++] = {op.created, s1};
                created_bound_arr[n_created_bound++] = {op.second_created, s2};
                break;
            }
            case TransformationOpKind::DestroyMolecule: {
                const auto p = embeddedDirect(op.first_node);
                if (isDestroyed(p)) throw StaleEmbeddingError("transformation embedding is stale");
                destroyed_arr[n_destroyed++] = p;
                break;
            }
            case TransformationOpKind::DestroyComplex: {
                const auto root = embeddedDirect(op.first_node);
                if (isDestroyed(root)) throw StaleEmbeddingError("transformation embedding is stale");
                destroyed_arr[n_destroyed++] = root;
                break;
            }
        }
    }

    // All ops pre-validated; execute directly with zero MutationSet/std::map allocations.
    std::array<std::pair<CreatedMoleculeId, ParticleId>, 16> created_map{};
    std::size_t n_created_map = 0;
    auto findCreated = [&](CreatedMoleculeId id) -> ParticleId {
        for (std::size_t i = 0; i < n_created_map; ++i) {
            if (created_map[i].first == id) return created_map[i].second;
        }
        throw TransformationError("bond references a molecule not yet created");
    };

    for (const auto& op : ops) {
        switch (op.kind) {
            case TransformationOpKind::SetState: {
                const auto p = reactant_particles[op.first_node];
                const auto site = mappedSite(op.first_node, op.first_site);
                state.setSiteState(p, site, op.state);
                break;
            }
            case TransformationOpKind::AddBond: {
                const auto first = reactant_particles[op.first_node];
                const auto second = reactant_particles[op.second_node];
                const auto s1 = mappedSite(op.first_node, op.first_site);
                const auto s2 = mappedSite(op.second_node, op.second_site);
                state.bind(first, s1, second, s2);
                break;
            }
            case TransformationOpKind::DeleteBond: {
                const auto first = reactant_particles[op.first_node];
                const auto s1 = mappedSite(op.first_node, op.first_site);
                state.unbind(first, s1);
                break;
            }
            case TransformationOpKind::CreateMolecule: {
                const auto p = state.create(op.molecule_type, op.initial_compartment);
                created_map[n_created_map++] = {op.created, p};
                if (created_out != nullptr) created_out->emplace_back(op.created, p);
                for (const auto& initial : op.initial_states) {
                    state.setSiteState(p, static_cast<std::uint16_t>(initial.first), initial.second);
                }
                break;
            }
            case TransformationOpKind::AddBondExistingToCreated: {
                const auto first = reactant_particles[op.first_node];
                const auto s1 = mappedSite(op.first_node, op.first_site);
                state.bind(first, s1, findCreated(op.created), static_cast<std::uint16_t>(op.second_site));
                break;
            }
            case TransformationOpKind::AddBondCreated: {
                state.bind(findCreated(op.created), static_cast<std::uint16_t>(op.first_site),
                           findCreated(op.second_created), static_cast<std::uint16_t>(op.second_site));
                break;
            }
            case TransformationOpKind::DestroyMolecule: {
                state.destroy(reactant_particles[op.first_node]);
                break;
            }
            case TransformationOpKind::DestroyComplex: {
                std::vector<ParticleId> members;
                state.complexMembers(reactant_particles[op.first_node], members);
                for (const auto p : members) {
                    if (state.alive(p)) state.destroy(p);
                }
                break;
            }
        }
    }
}

void DependencyDagBuilder::familyReads(FamilyId family, const Feature& feature) {
    auto& families = reads_[feature.key()];
    if (std::find(families.begin(), families.end(), family) == families.end())
        families.push_back(family);
}

DependencyDag DependencyDagBuilder::build() const {
    auto copy = reads_;
    for (auto& entry : copy)
        std::sort(entry.second.begin(), entry.second.end());
    return DependencyDag(std::move(copy));
}

std::vector<FamilyId> DependencyDag::affectedBy(const Mutation& mutation) const {
    std::set<FamilyId> affected;
    auto add = [this, &affected](const Feature& feature) {
        const auto found = reads_.find(feature.key());
        if (found != reads_.end()) affected.insert(found->second.begin(), found->second.end());
    };
    switch (mutation.kind) {
        case Mutation::Kind::SetSiteState:
            add(Feature::siteState(mutation.first.type, mutation.first.site, mutation.old_state));
            add(Feature::siteState(mutation.first.type, mutation.first.site, mutation.new_state));
            break;
        case Mutation::Kind::Bind:
        case Mutation::Kind::Unbind:
            for (const auto site : {mutation.first, mutation.second}) {
                add(Feature::siteBound(site.type, site.site));
                add(Feature::siteFree(site.type, site.site));
            }
            break;
        case Mutation::Kind::DestroyType:
            for (const auto& entry : reads_) {
                if (std::get<1>(entry.first) == mutation.first.type) {
                    affected.insert(entry.second.begin(), entry.second.end());
                }
            }
            break;
        case Mutation::Kind::MovePosition: {
            const auto addNeighborhood = [&add, &mutation](Position center) {
                const auto begin = center > mutation.radius ? center - mutation.radius : 0;
                const auto end = center > (std::numeric_limits<Position>::max() - mutation.radius)
                    ? std::numeric_limits<Position>::max() : center + mutation.radius;
                for (Position position = begin;; ++position) {
                    add(Feature::neighborFree(mutation.first.type, position));
                    add(Feature::neighborOccupied(mutation.first.type, position));
                    if (position == end) break;
                }
            };
            addNeighborhood(mutation.from);
            addNeighborhood(mutation.to);
            break;
        }
        case Mutation::Kind::ObservableChanged:
            add(Feature::observable(mutation.id));
            break;
    }
    return {affected.begin(), affected.end()};
}

} // namespace nfnext
