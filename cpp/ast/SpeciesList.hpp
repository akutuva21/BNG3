#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "Species.hpp"
#include "core/IdentityContract.hpp"

namespace bng::ast {

class SpeciesList {
public:
    std::pair<std::size_t, bool> add(Species species);
    // The layer of the shared identity contract (core/IdentityContract.hpp)
    // that this list's species identity decides: the species layer.
    static const char* identityLayer();
    // Insert using an exact key already computed by findExact().
    std::pair<std::size_t, bool> addWithExactKey(Species species, std::string exact);
    // Insert when caller already called findExact() and observed a miss on `exact`.
    std::pair<std::size_t, bool> addAfterExactMiss(Species species, std::string exact);
    // Insert a species already proven unique by an exact external canonical index
    // (defers string/Nauty index population until a lookup or add() needs it).
    std::size_t addKnownUnique(Species species);
    // Check the exact compartment-aware key without canonicalizing the graph.
    std::optional<std::size_t> findExact(const Species& species) const;
    std::optional<std::size_t> findExact(const Species& species, std::string& exact) const;
    const Species& get(std::size_t index) const;
    Species& get(std::size_t index);
    bool containsLabel(const std::string& canonicalLabel) const;
    std::size_t indexOfLabel(const std::string& canonicalLabel) const;
    std::size_t size() const;
    std::size_t capacity() const;
    const std::vector<Species>& all() const;

    /// When false, skip isomorphism/dedup checks during add().
    /// Species are added unconditionally (useful for debugging/speed).
    void setCheckIso(bool enabled);
    bool getCheckIso() const;

private:
    std::pair<std::size_t, bool> addChecked(
        Species species, std::string exact, bool hasExact, bool skipInitialExactLookup = false);
    void ensureExactIndexPopulated() const;
    void ensureIndicesPopulated() const;
    void ensureFingerprintIndexPopulated();
    std::vector<Species> species_;
    mutable std::unordered_map<std::string, std::vector<std::size_t>> indicesByLabel_;
    mutable std::unordered_map<std::string, std::vector<std::size_t>> indicesByExactString_;
    mutable std::unordered_map<std::string, std::vector<std::size_t>> indicesByFingerprint_;
    mutable std::size_t exactIndexedUpTo_ = 0;
    mutable std::size_t labelIndexedUpTo_ = 0;
    bool checkIso_ = true;
    bool hasNonNautyCompleteSpecies_ = false;
};

} // namespace bng::ast
