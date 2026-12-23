#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "Rxn.hpp"

namespace bng::ast {

class RxnList {
public:
    struct CompiledRxnSpec {
        std::array<std::size_t, 2> r{0, 0};
        std::array<std::size_t, 2> p{0, 0};
        double factor = 0.0;
        std::uint8_t nR = 0;
        std::uint8_t nP = 0;
    };

    static std::uint64_t hashRateLaw(std::string_view rateLaw) noexcept;

    bool add(Rxn reaction);
    // Fast-path insertion for compiled <=2-reactant, <=2-product, non-delayed
    // reactions without per-rule origin separation, using precomputed hashRateLaw(rateLaw).
    // Avoids constructing Rxn/vectors/label when merging into an existing entry.
    bool addCompiled(
        const std::array<std::size_t, 2>& reactants,
        std::uint8_t nR,
        const std::array<std::size_t, 2>& products,
        std::uint8_t nP,
        std::string_view ruleLabel,
        const std::string& rateLaw,
        std::uint64_t rateLawHash,
        double factor,
        const std::string& originRuleName,
        const std::shared_ptr<const std::optional<Expression>>& sharedRateExpression,
        bool totalRate,
        bool keepOriginRule = false);
    // Batched fast-path insertion for compiled reactions sharing a rule/rate law,
    // hoisting capacity checks and prefetching open-addressed hash slots ahead.
    std::size_t addCompiledBatch(
        const CompiledRxnSpec* specs,
        std::size_t count,
        std::string_view ruleLabel,
        const std::string& rateLaw,
        std::uint64_t rateLawHash,
        const std::string& originRuleName,
        const std::shared_ptr<const std::optional<Expression>>& sharedRateExpression,
        bool totalRate,
        bool keepOriginRule = false);
    void reserve(std::size_t expectedTotal);
    bool containsLabel(const std::string& label) const;
    std::size_t size() const;
    const std::vector<Rxn>& all() const;

private:
    // Compact 32-byte trivially-copyable open-addressed slot for the common case
    // (<=2 reactants, <=2 products, 32-bit indices, no delay expression, and no
    // per-rule origin separation). Rate-law equality checks reactions_[rxnIdx]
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
