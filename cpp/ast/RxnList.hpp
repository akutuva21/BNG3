#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "Rxn.hpp"

namespace bng::ast {

class RxnList {
public:
    bool add(Rxn reaction);
    void reserve(std::size_t expectedTotal);
    bool containsLabel(const std::string& label) const;
    std::size_t size() const;
    const std::vector<Rxn>& all() const;

private:
    // Compact 32-byte trivially-copyable open-addressed slot for the common case
    // (<=2 reactants, <=2 products, 32-bit indices, no delay expression, and no
    // rule-origin signature boundary). Rate-law equality checks reactions_[rxnIdx]
    // directly on key match, avoiding duplicating std::string in every slot.
    struct FastSlot {
        std::uint64_t hash = 0;
        std::uint32_t r0 = 0;
        std::uint32_t r1 = 0;
        std::uint32_t p0 = 0;
        std::uint32_t p1 = 0;
        std::uint32_t rxnIdx = 0;
        std::uint8_t nR = 0;
        std::uint8_t nP = 0;
        std::uint8_t flags = 0;
        std::uint8_t occupied = 0;
    };

    void growFastTable(std::size_t minCap = 0);

    std::vector<Rxn> reactions_;
    std::vector<FastSlot> fastTable_;
    std::size_t fastCount_ = 0;
    std::unordered_map<std::string, std::size_t> indexBySignature_;
};

} // namespace bng::ast
