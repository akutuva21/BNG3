#include "SpeciesList.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace bng::ast {

const char* SpeciesList::identityLayer() {
    // The species identity compares the canonical label, the structural
    // isomorphism and both compartment scopes, so it decides the species
    // layer of the shared identity contract.
    return bng::identity::layerName(bng::identity::Layer::Species);
}

void SpeciesList::setCheckIso(bool enabled) {
    if (checkIso_ != enabled &&
        (exactIndexedUpTo_ < species_.size() || (checkIso_ && labelIndexedUpTo_ < species_.size()))) {
        ensureIndicesPopulated();
    }
    checkIso_ = enabled;
}

bool SpeciesList::getCheckIso() const {
    return checkIso_;
}

std::optional<std::size_t> SpeciesList::findExact(const Species& species) const {
    std::string exact;
    return findExact(species, exact);
}

std::optional<std::size_t> SpeciesList::findExact(
    const Species& species, std::string& exact) const {
    if (exactIndexedUpTo_ < species_.size()) {
        ensureExactIndexPopulated();
    }
    exact = species.getSpeciesGraph().toStringForDedup();
    if (exact.empty()) {
        return std::nullopt;
    }

    const auto exactBucket = indicesByExactString_.find(exact);
    if (exactBucket == indicesByExactString_.end()) {
        return std::nullopt;
    }

    for (const auto index : exactBucket->second) {
        if (species_[index].getCompartment() == species.getCompartment()) {
            return index;
        }
    }
    return std::nullopt;
}

std::pair<std::size_t, bool> SpeciesList::add(Species species) {
    // When check_iso is disabled, direct add() preserves all explicitly added
    // rows (e.g. .net import and seed loading) while still indexing non-empty
    // exact keys so product lookup via findExact()/addWithExactKey() deduplicates
    // by exact string without running graph isomorphism.
    if (!checkIso_) {
        if (exactIndexedUpTo_ < species_.size()) {
            ensureExactIndexPopulated();
        }
        const std::string exact = species.getSpeciesGraph().toStringForDedup();
        const std::size_t index = species_.size();
        species.setIndex(index);
        species_.push_back(std::move(species));
        if (!exact.empty()) {
            indicesByExactString_[exact].push_back(index);
        }
        exactIndexedUpTo_ = species_.size();
        return {index, true};
    }

    return addChecked(std::move(species), {}, false);
}

std::pair<std::size_t, bool> SpeciesList::addWithExactKey(
    Species species, std::string exact) {
    return addChecked(std::move(species), std::move(exact), true, false);
}

std::pair<std::size_t, bool> SpeciesList::addAfterExactMiss(
    Species species, std::string exact) {
    return addChecked(std::move(species), std::move(exact), true, true);
}

std::size_t SpeciesList::addKnownUnique(Species species) {
    const std::size_t index = species_.size();
    species.setIndex(index);
    species_.push_back(std::move(species));
    return index;
}

void SpeciesList::ensureExactIndexPopulated() const {
    for (std::size_t i = exactIndexedUpTo_; i < species_.size(); ++i) {
        const std::string preExact = species_[i].getSpeciesGraph().toStringForDedup();
        if (!preExact.empty()) {
            auto& bucket = indicesByExactString_[preExact];
            if (std::find(bucket.begin(), bucket.end(), i) == bucket.end()) {
                bucket.push_back(i);
            }
        }
    }
    exactIndexedUpTo_ = species_.size();
}

void SpeciesList::ensureIndicesPopulated() const {
    if (exactIndexedUpTo_ < species_.size()) {
        ensureExactIndexPopulated();
    }
    if (!checkIso_) {
        labelIndexedUpTo_ = species_.size();
        return;
    }
    for (std::size_t i = labelIndexedUpTo_; i < species_.size(); ++i) {
        const auto& sp = species_[i];
        const std::string& label = sp.getSpeciesGraph().canonicalLabelRef();
        indicesByLabel_[label].push_back(i);
        if (!sp.getCompartment().empty()) {
            const std::string postExact = sp.getSpeciesGraph().toStringForDedup();
            if (!postExact.empty()) {
                auto& bucket = indicesByExactString_[postExact];
                if (std::find(bucket.begin(), bucket.end(), i) == bucket.end()) {
                    bucket.push_back(i);
                }
            }
        }
        if (hasNonNautyCompleteSpecies_) {
            indicesByFingerprint_[sp.getSpeciesGraph().fingerprint()].push_back(i);
        }
    }
    labelIndexedUpTo_ = species_.size();
}

void SpeciesList::ensureFingerprintIndexPopulated() {
    if (labelIndexedUpTo_ < species_.size() || exactIndexedUpTo_ < species_.size()) {
        ensureIndicesPopulated();
    }
    if (hasNonNautyCompleteSpecies_) {
        return;
    }
    hasNonNautyCompleteSpecies_ = true;
    for (std::size_t i = 0; i < species_.size(); ++i) {
        indicesByFingerprint_[species_[i].getSpeciesGraph().fingerprint()].push_back(i);
    }
}

std::pair<std::size_t, bool> SpeciesList::addChecked(
    Species species, std::string exact, bool hasExact, bool skipInitialExactLookup) {
    if (exactIndexedUpTo_ < species_.size()) {
        ensureExactIndexPopulated();
    }
    // Use compartment-aware string for dedup to distinguish species that differ
    // only by per-molecule compartments (e.g., Im@CP.NP vs Im@NU.NP).
    if (!hasExact) {
        exact = species.getSpeciesGraph().toStringForDedup();
    }

    // Fast path 1: exact string match (O(1))
    if (!skipInitialExactLookup && !exact.empty()) {
        const auto exactBucket = indicesByExactString_.find(exact);
        if (exactBucket != indicesByExactString_.end()) {
            for (const auto index : exactBucket->second) {
                auto& existingSpecies = species_[index];
                if (existingSpecies.getCompartment() != species.getCompartment()) {
                    continue;
                }
                return {index, false};
            }
        }
    }

    // When check_iso is disabled (check_iso=>0), skip graph isomorphism checks
    // after exact-string deduplication. Re-check the current printed dedup key
    // (the caller may have canonicalized the graph after findExact()) so two
    // species with identical printed strings are never inserted as duplicates.
    if (!checkIso_) {
        const std::string currentExact = species.getSpeciesGraph().toStringForDedup();
        if (!currentExact.empty() && currentExact != exact) {
            const auto currentBucket = indicesByExactString_.find(currentExact);
            if (currentBucket != indicesByExactString_.end()) {
                for (const auto index : currentBucket->second) {
                    auto& existingSpecies = species_[index];
                    if (existingSpecies.getCompartment() != species.getCompartment()) {
                        continue;
                    }
                    return {index, false};
                }
            }
        }
        const std::size_t index = species_.size();
        species.setIndex(index);
        species_.push_back(std::move(species));
        if (!exact.empty()) {
            indicesByExactString_[exact].push_back(index);
        }
        if (!currentExact.empty() && currentExact != exact) {
            indicesByExactString_[currentExact].push_back(index);
        }
        exactIndexedUpTo_ = species_.size();
        return {index, true};
    }

    if (labelIndexedUpTo_ < species_.size()) {
        ensureIndicesPopulated();
    }

    // Canonical labeling is substantially more expensive than exact string
    // serialization. Only compute it after the exact-key fast path misses;
    // product graphs are frequently exact duplicates of an existing species.
    const std::string preCanonicalExact = exact;
    const std::string& label = species.getSpeciesGraph().canonicalLabelRef();
    // Canonical labeling may change node-index tie breakers used by the
    // serializer, so use the canonicalized key for compartmented fallback and
    // insert paths. Unscoped species retain the pre-label exact key and avoid
    // serializing every new species a second time.
    if (!species.getCompartment().empty()) {
        exact = species.getSpeciesGraph().toStringForDedup();
    }

    const auto recordExactAlias = [&](const std::string& key, std::size_t idx) {
        if (key.empty()) {
            return;
        }
        auto& bucket = indicesByExactString_[key];
        if (std::find(bucket.begin(), bucket.end(), idx) == bucket.end()) {
            bucket.push_back(idx);
        }
    };

    // Canonical labeling can reorder symmetric nodes and change the
    // compartment-aware serialization. Check that normalized key before
    // falling back to graph isomorphism (skip if exact did not change).
    if (!exact.empty() && exact != preCanonicalExact) {
        const auto canonicalExactBucket = indicesByExactString_.find(exact);
        if (canonicalExactBucket != indicesByExactString_.end()) {
            for (const auto index : canonicalExactBucket->second) {
                if (species_[index].getCompartment() == species.getCompartment()) {
                    recordExactAlias(preCanonicalExact, index);
                    return {index, false};
                }
            }
        }
    }

    // Fast path 2: canonical label match (O(1))
    // Note: canonical label is compartment-blind. Species with same graph structure
    // and same species-level compartment but different per-molecule compartments
    // (e.g., Im@CP.NP vs Im@NU.NP, both at species @NM) must NOT be merged.
    // Check graph isomorphism (which checks compartments too) to distinguish them.
    const auto existing = indicesByLabel_.find(label);
    if (existing != indicesByLabel_.end()) {
        for (const auto index : existing->second) {
            auto& existingSpecies = species_[index];
            if (existingSpecies.getCompartment() != species.getCompartment()) {
                continue;
            }
            // Confirm graph isomorphism and molecule compartments directly.
            if (!existingSpecies.getSpeciesGraph().graphIsomorphicTo(
                    species.getSpeciesGraph().getGraph())) {
                continue;
            }
            recordExactAlias(preCanonicalExact, index);
            if (exact != preCanonicalExact) {
                recordExactAlias(exact, index);
            }
            return {index, false};
        }
    }

    // Fast path 3: structural fingerprint fallback.
    // When both this species and every existing species in SpeciesList have
    // Nauty-complete canonical labels (empty rawString_ and no edges between
    // same-typed nodes, which holds for 100% of BioNetGen species graphs),
    // structural isomorphism implies identical canonicalLabel(), so a label
    // miss already proves non-isomorphism without computing fingerprints or
    // running UllmannSGIso against fingerprint-colliding non-isomorphic species.
    const bool nautyComplete = species.getSpeciesGraph().getGraph().has_nauty_complete_label();
    if (!nautyComplete) {
        ensureFingerprintIndexPopulated();
    }
    std::string fp;
    if (hasNonNautyCompleteSpecies_) {
        fp = species.getSpeciesGraph().fingerprint();
        const auto fpBucket = indicesByFingerprint_.find(fp);
        if (fpBucket != indicesByFingerprint_.end()) {
            for (const auto index : fpBucket->second) {
                auto& existingSpecies = species_[index];
                if (existingSpecies.getCompartment() != species.getCompartment()) {
                    continue;
                }
                if (!existingSpecies.getSpeciesGraph().graphIsomorphicTo(
                        species.getSpeciesGraph().getGraph())) {
                    continue;
                }
                indicesByLabel_[label].push_back(index);
                recordExactAlias(preCanonicalExact, index);
                if (exact != preCanonicalExact) {
                    recordExactAlias(exact, index);
                }
                return {index, false};
            }
        }
    }

    const std::size_t index = species_.size();
    species.setIndex(index);
    species_.push_back(std::move(species));
    const std::string& storedLabel = species_[index].getSpeciesGraph().canonicalLabelRef();
    indicesByLabel_[storedLabel].push_back(index);
    recordExactAlias(exact, index);
    if (preCanonicalExact != exact) {
        recordExactAlias(preCanonicalExact, index);
    }
    if (hasNonNautyCompleteSpecies_) {
        indicesByFingerprint_[fp].push_back(index);
    }
    exactIndexedUpTo_ = species_.size();
    labelIndexedUpTo_ = species_.size();
    return {index, true};
}

const Species& SpeciesList::get(std::size_t index) const {
    return species_.at(index);
}

Species& SpeciesList::get(std::size_t index) {
    return species_.at(index);
}

bool SpeciesList::containsLabel(const std::string& canonicalLabel) const {
    if (labelIndexedUpTo_ < species_.size() || exactIndexedUpTo_ < species_.size()) {
        ensureIndicesPopulated();
    }
    const auto found = indicesByLabel_.find(canonicalLabel);
    return found != indicesByLabel_.end() && !found->second.empty();
}

std::size_t SpeciesList::indexOfLabel(const std::string& canonicalLabel) const {
    if (labelIndexedUpTo_ < species_.size() || exactIndexedUpTo_ < species_.size()) {
        ensureIndicesPopulated();
    }
    const auto found = indicesByLabel_.find(canonicalLabel);
    if (found == indicesByLabel_.end() || found->second.empty()) {
        throw std::runtime_error("Unknown species label: " + canonicalLabel);
    }
    return found->second.front();
}

std::size_t SpeciesList::size() const {
    return species_.size();
}

std::size_t SpeciesList::capacity() const {
    return species_.capacity();
}

const std::vector<Species>& SpeciesList::all() const {
    return species_;
}

} // namespace bng::ast
