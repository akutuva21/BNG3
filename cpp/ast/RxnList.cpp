#include "RxnList.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string_view>
#include <utility>

namespace bng::ast {

namespace {

inline bool asciiEqualsIgnoreCase(std::string_view lhs, std::string_view rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
            std::tolower(static_cast<unsigned char>(rhs[i]))) {
            return false;
        }
    }
    return true;
}

inline void appendSizeT(std::string& out, std::size_t value) {
    char buf[24];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        out += std::to_string(value);
    }
}

bool keepOriginRuleInSignature(const Rxn& reaction) {
    if (reaction.getRateLaw().find("|local:") != std::string::npos) {
        return true;
    }
    if (const auto& rateExpr = reaction.getRateExpression();
        rateExpr.has_value() && rateExpr->kind() == ExpressionKind::Function) {
        const auto& fnName = rateExpr->name();
        if (asciiEqualsIgnoreCase(fnName, "arrhenius") ||
            asciiEqualsIgnoreCase(fnName, "functionproduct")) {
            return true;
        }
    }
    return false;
}

std::string reactionSignature(
    const Rxn& reaction,
    const std::size_t* sortedReactants,
    std::size_t nReactants,
    const std::size_t* sortedProducts,
    std::size_t nProducts) {
    std::string out;
    out.reserve(64 + reaction.getRateLaw().size());
    for (std::size_t i = 0; i < nReactants; ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        appendSizeT(out, sortedReactants[i]);
    }
    out += "->";
    for (std::size_t i = 0; i < nProducts; ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        appendSizeT(out, sortedProducts[i]);
    }
    out.push_back('@');
    out += reaction.getRateLaw();
    out += "@totalRate=";
    out.push_back(reaction.isTotalRate() ? '1' : '0');
    out += "@absoluteFlux=";
    out.push_back(reaction.isAbsoluteFlux() ? '1' : '0');
    if (reaction.getDelayExpression()) {
        out += "@delay=";
        out += reaction.getDelayExpression()->toString();
        out += (reaction.isNonConsuming() ? ":nonconsuming" : ":consuming");
    }
    // Fold byte-identical reactions across rules when their rate laws are
    // structurally equivalent (matching BNG2 RxnList::add / RateLaw::equivalent,
    // RuleWorld/bionetgen 3513bca766). Conservatively preserve rule boundaries
    // for per-rule local contexts, Arrhenius, and FunctionProduct rates.
    if (keepOriginRuleInSignature(reaction) && !reaction.getOriginRuleName().empty()) {
        out.push_back('#');
        out += reaction.getOriginRuleName();
    }
    return out;
}

inline std::uint64_t hashFastRxn(
    std::size_t r0, std::size_t r1,
    std::size_t p0, std::size_t p1,
    std::uint8_t nR, std::uint8_t nP, std::uint8_t flags,
    std::uint64_t rateLawHash) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix = [&](std::uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(r0);
    mix(r1);
    mix(p0);
    mix(p1);
    mix((static_cast<std::uint64_t>(nR) << 16) |
        (static_cast<std::uint64_t>(nP) << 8) |
        static_cast<std::uint64_t>(flags));
    mix(rateLawHash);
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

} // namespace

std::uint64_t RxnList::hashRateLaw(std::string_view rateLaw) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : rateLaw) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

void RxnList::growFastTable(std::size_t minCap) {
    std::size_t newCap = fastTable_.empty() ? 64 : (fastTable_.size() * 2);
    while (newCap < minCap) {
        newCap *= 2;
    }
    std::vector<FastSlot> next(newCap);
    const std::size_t mask = newCap - 1;
    for (const auto& old : fastTable_) {
        if (!old.occupied) continue;
        std::size_t pos = static_cast<std::size_t>(old.hash) & mask;
        while (next[pos].occupied) {
            pos = (pos + 1) & mask;
        }
        next[pos] = old;
    }
    fastTable_.swap(next);
}

void RxnList::reserve(std::size_t expectedTotal) {
    if (expectedTotal > reactions_.capacity()) {
        std::size_t newCap = std::max<std::size_t>(64, reactions_.capacity());
        while (newCap < expectedTotal) {
            newCap *= 2;
        }
        reactions_.reserve(newCap);
    }
    if (expectedTotal > 0) {
        const std::size_t neededSlots = (expectedTotal * 10) / 7 + 2;
        if (fastTable_.size() < neededSlots) {
            growFastTable(neededSlots);
        }
    }
}

bool RxnList::add(Rxn reaction) {
    // BNG2 (Perl2/RxnList.pm::add) drops null reactions whose reactant and
    // product multisets are identical (e.g. a wildcard-state rule matching
    // a species already in the target state, as in Hawse_full). Skip before
    // dedup so generated and loaded networks match Perl on both paths.
    // Zero-effect rules (0 -> 0, from SBML import of empty reactions) are
    // exempt: BNG3 deliberately preserves them as rate-carrying no-ops.
    const auto& rawReactants = reaction.getReactants();
    const auto& rawProducts = reaction.getProducts();
    const std::size_t nR = rawReactants.size();
    const std::size_t nP = rawProducts.size();

    constexpr std::size_t kStackMax = 8;
    std::size_t rStack[kStackMax];
    std::size_t pStack[kStackMax];
    std::vector<std::size_t> rHeap;
    std::vector<std::size_t> pHeap;

    const std::size_t* rPtr = rawReactants.data();
    if (nR > 1) {
        std::size_t* dst = rStack;
        if (nR > kStackMax) {
            rHeap.resize(nR);
            dst = rHeap.data();
        }
        std::copy(rawReactants.begin(), rawReactants.end(), dst);
        if (nR == 2) {
            if (dst[0] > dst[1]) std::swap(dst[0], dst[1]);
        } else {
            std::sort(dst, dst + nR);
        }
        rPtr = dst;
    }

    const std::size_t* pPtr = rawProducts.data();
    if (nP > 1) {
        std::size_t* dst = pStack;
        if (nP > kStackMax) {
            pHeap.resize(nP);
            dst = pHeap.data();
        }
        std::copy(rawProducts.begin(), rawProducts.end(), dst);
        if (nP == 2) {
            if (dst[0] > dst[1]) std::swap(dst[0], dst[1]);
        } else {
            std::sort(dst, dst + nP);
        }
        pPtr = dst;
    }

    const bool isConsumingDelayed =
        reaction.getDelayExpression().has_value() && !reaction.isNonConsuming();
    if (nR > 0 && nR == nP && !isConsumingDelayed && std::equal(rPtr, rPtr + nR, pPtr)) {
        return false;
    }

    // Fast path: <=2 reactants, <=2 products, 32-bit indices, and no delay expression
    // (strictly disjoint from the general string-signature table). Bit 2 of `flags`
    // encodes keepOriginRuleInSignature with non-empty originRuleName so local-rate,
    // Arrhenius, and FunctionProduct reactions also use the compact open-addressed table.
    constexpr std::size_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    if (nR <= 2 && nP <= 2 && !reaction.getDelayExpression().has_value() &&
        reactions_.size() <= kMaxU32) {
        const std::size_t r0 = (nR >= 1) ? rPtr[0] : 0;
        const std::size_t r1 = (nR == 2) ? rPtr[1] : 0;
        const std::size_t p0 = (nP >= 1) ? pPtr[0] : 0;
        const std::size_t p1 = (nP == 2) ? pPtr[1] : 0;
        if (r0 <= kMaxU32 && r1 <= kMaxU32 && p0 <= kMaxU32 && p1 <= kMaxU32) {
            const std::string& originName = reaction.getOriginRuleName();
            const bool keepOrigin = !originName.empty() && keepOriginRuleInSignature(reaction);
            const std::uint8_t flags =
                (reaction.isTotalRate() ? 1u : 0u) |
                (reaction.isAbsoluteFlux() ? 2u : 0u) |
                (keepOrigin ? 4u : 0u);
            const std::string& rateLaw = reaction.getRateLaw();
            std::uint64_t keyRateHash = hashRateLaw(rateLaw);
            if (keepOrigin) {
                keyRateHash ^= hashRateLaw(originName) * 0x9e3779b97f4a7c15ULL;
            }
            const std::uint64_t h = hashFastRxn(
                r0, r1, p0, p1,
                static_cast<std::uint8_t>(nR),
                static_cast<std::uint8_t>(nP),
                flags, keyRateHash);

            if (fastTable_.empty() || (fastCount_ + 1) * 10 >= fastTable_.size() * 7) {
                growFastTable();
            }
            const std::size_t mask = fastTable_.size() - 1;
            std::size_t pos = static_cast<std::size_t>(h) & mask;
            const auto ur0 = static_cast<std::uint32_t>(r0);
            const auto ur1 = static_cast<std::uint32_t>(r1);
            const auto up0 = static_cast<std::uint32_t>(p0);
            const auto up1 = static_cast<std::uint32_t>(p1);
            while (fastTable_[pos].occupied) {
                const auto& slot = fastTable_[pos];
                if (slot.hash == h &&
                    slot.nR == nR && slot.nP == nP && slot.flags == flags &&
                    slot.r0 == ur0 && slot.r1 == ur1 &&
                    slot.p0 == up0 && slot.p1 == up1 &&
                    reactions_[slot.rxnIdx].getRateLaw() == rateLaw &&
                    (!keepOrigin || reactions_[slot.rxnIdx].getOriginRuleName() == originName)) {
                    reactions_[slot.rxnIdx].addFactor(reaction.getFactor());
                    reactions_[slot.rxnIdx].addOriginRuleName(originName);
                    return false;
                }
                pos = (pos + 1) & mask;
            }

            auto& dst = fastTable_[pos];
            dst.hash = h;
            dst.r0 = ur0;
            dst.r1 = ur1;
            dst.p0 = up0;
            dst.p1 = up1;
            dst.rxnIdx = static_cast<std::uint32_t>(reactions_.size());
            dst.nR = static_cast<std::uint8_t>(nR);
            dst.nP = static_cast<std::uint8_t>(nP);
            dst.flags = flags;
            dst.occupied = 1;
            ++fastCount_;
            reactions_.push_back(std::move(reaction));
            return true;
        }
    }

    const auto signature = reactionSignature(reaction, rPtr, nR, pPtr, nP);
    const auto existing = indexBySignature_.find(signature);
    if (existing != indexBySignature_.end()) {
        static const bool debugFactors = (std::getenv("BNG_DEBUG_FACTORS") != nullptr);
        if (debugFactors) {
            std::cerr << "[FACTOR] Merging dup: sig=" << signature
                      << " existing_factor=" << reactions_[existing->second].getFactor()
                      << " + incoming=" << reaction.getFactor()
                      << " rule=" << reaction.getOriginRuleName() << "\n";
        }
        reactions_[existing->second].addFactor(reaction.getFactor());
        reactions_[existing->second].addOriginRuleName(reaction.getOriginRuleName());
        return false;
    }
    indexBySignature_[signature] = reactions_.size();
    reactions_.push_back(std::move(reaction));
    return true;
}

bool RxnList::addCompiled(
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
    bool keepOriginRule) {
    std::array<std::size_t, 2> sortedR = reactants;
    if (nR == 2 && sortedR[0] > sortedR[1]) {
        std::swap(sortedR[0], sortedR[1]);
    }
    std::array<std::size_t, 2> sortedP = products;
    if (nP == 2 && sortedP[0] > sortedP[1]) {
        std::swap(sortedP[0], sortedP[1]);
    }
    const std::size_t r0 = (nR >= 1) ? sortedR[0] : 0;
    const std::size_t r1 = (nR == 2) ? sortedR[1] : 0;
    const std::size_t p0 = (nP >= 1) ? sortedP[0] : 0;
    const std::size_t p1 = (nP == 2) ? sortedP[1] : 0;
    if (nR > 0 && nR == nP && r0 == p0 && (nR == 1 || r1 == p1)) {
        return false;
    }

    constexpr std::size_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    if (nR <= 2 && nP <= 2 && reactions_.size() <= kMaxU32 &&
        r0 <= kMaxU32 && r1 <= kMaxU32 && p0 <= kMaxU32 && p1 <= kMaxU32) {
        const bool keepOrigin = keepOriginRule && !originRuleName.empty();
        const std::uint8_t flags = (totalRate ? 1u : 0u) | (keepOrigin ? 4u : 0u);
        std::uint64_t keyRateHash = rateLawHash;
        if (keepOrigin) {
            keyRateHash ^= hashRateLaw(originRuleName) * 0x9e3779b97f4a7c15ULL;
        }
        const std::uint64_t h = hashFastRxn(r0, r1, p0, p1, nR, nP, flags, keyRateHash);
        if (fastTable_.empty() || (fastCount_ + 1) * 10 >= fastTable_.size() * 7) {
            growFastTable();
        }
        const std::size_t mask = fastTable_.size() - 1;
        std::size_t pos = static_cast<std::size_t>(h) & mask;
        const auto ur0 = static_cast<std::uint32_t>(r0);
        const auto ur1 = static_cast<std::uint32_t>(r1);
        const auto up0 = static_cast<std::uint32_t>(p0);
        const auto up1 = static_cast<std::uint32_t>(p1);
        while (fastTable_[pos].occupied) {
            const auto& slot = fastTable_[pos];
            if (slot.hash == h &&
                slot.nR == nR && slot.nP == nP && slot.flags == flags &&
                slot.r0 == ur0 && slot.r1 == ur1 &&
                slot.p0 == up0 && slot.p1 == up1 &&
                reactions_[slot.rxnIdx].getRateLaw() == rateLaw &&
                (!keepOrigin || reactions_[slot.rxnIdx].getOriginRuleName() == originRuleName)) {
                reactions_[slot.rxnIdx].addFactor(factor);
                reactions_[slot.rxnIdx].addOriginRuleName(originRuleName);
                return false;
            }
            pos = (pos + 1) & mask;
        }

        auto& dst = fastTable_[pos];
        dst.hash = h;
        dst.r0 = ur0;
        dst.r1 = ur1;
        dst.p0 = up0;
        dst.p1 = up1;
        dst.rxnIdx = static_cast<std::uint32_t>(reactions_.size());
        dst.nR = nR;
        dst.nP = nP;
        dst.flags = flags;
        dst.occupied = 1;
        ++fastCount_;

        reactions_.emplace_back(
            Rxn::CompiledLazyLabelTag{},
            ruleLabel,
            reactants.data(),
            nR,
            products.data(),
            nP,
            rateLaw,
            factor,
            originRuleName,
            sharedRateExpression,
            totalRate);
        return true;
    }

    return add(Rxn(
        Rxn::CompiledLazyLabelTag{},
        ruleLabel,
        reactants.data(),
        nR,
        products.data(),
        nP,
        rateLaw,
        factor,
        originRuleName,
        sharedRateExpression,
        totalRate));
}

std::size_t RxnList::addCompiledBatch(
    const CompiledRxnSpec* specs,
    std::size_t count,
    std::string_view ruleLabel,
    const std::string& rateLaw,
    std::uint64_t rateLawHash,
    const std::string& originRuleName,
    const std::shared_ptr<const std::optional<Expression>>& sharedRateExpression,
    bool totalRate,
    bool keepOriginRule) {
    if (count == 0) return 0;

    constexpr std::size_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    if (reactions_.size() + count > kMaxU32) {
        std::size_t created = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (addCompiled(specs[i].r, specs[i].nR, specs[i].p, specs[i].nP,
                            ruleLabel, rateLaw, rateLawHash, specs[i].factor,
                            originRuleName, sharedRateExpression, totalRate, keepOriginRule)) {
                ++created;
            }
        }
        return created;
    }

    reserve(reactions_.size() + count);
    if (fastTable_.empty() || (fastCount_ + count) * 10 >= fastTable_.size() * 7) {
        const std::size_t neededSlots = ((fastCount_ + count) * 10) / 7 + 2;
        growFastTable(neededSlots);
    }

    const bool keepOrigin = keepOriginRule && !originRuleName.empty();
    const std::uint8_t flags = (totalRate ? 1u : 0u) | (keepOrigin ? 4u : 0u);
    std::uint64_t keyRateHash = rateLawHash;
    if (keepOrigin) {
        keyRateHash ^= hashRateLaw(originRuleName) * 0x9e3779b97f4a7c15ULL;
    }
    const std::size_t mask = fastTable_.size() - 1;
    FastSlot* __restrict slots = fastTable_.data();

    struct Prep {
        std::uint64_t h;
        std::uint32_t r0, r1, p0, p1;
        std::uint8_t nR, nP;
        bool skip;
        bool fallback;
    };

    constexpr std::size_t kPrefetchDist = 8;
    constexpr std::size_t kRingSize = 16;
    constexpr std::size_t kRingMask = kRingSize - 1;
    Prep ring[kRingSize];

    auto prepareOne = [&](std::size_t idx) -> Prep {
        const auto& sp = specs[idx];
        const std::uint8_t nR = sp.nR;
        const std::uint8_t nP = sp.nP;
        std::size_t r0 = (nR >= 1) ? sp.r[0] : 0;
        std::size_t r1 = (nR == 2) ? sp.r[1] : 0;
        if (nR == 2 && r0 > r1) std::swap(r0, r1);
        std::size_t p0 = (nP >= 1) ? sp.p[0] : 0;
        std::size_t p1 = (nP == 2) ? sp.p[1] : 0;
        if (nP == 2 && p0 > p1) std::swap(p0, p1);
        if (nR > 0 && nR == nP && r0 == p0 && (nR == 1 || r1 == p1)) {
            return Prep{0, 0, 0, 0, 0, nR, nP, true, false};
        }
        if (nR > 2 || nP > 2 || r0 > kMaxU32 || r1 > kMaxU32 || p0 > kMaxU32 || p1 > kMaxU32) {
            return Prep{0, 0, 0, 0, 0, nR, nP, false, true};
        }
        const std::uint64_t h = hashFastRxn(r0, r1, p0, p1, nR, nP, flags, keyRateHash);
        return Prep{
            h,
            static_cast<std::uint32_t>(r0),
            static_cast<std::uint32_t>(r1),
            static_cast<std::uint32_t>(p0),
            static_cast<std::uint32_t>(p1),
            nR,
            nP,
            false,
            false,
        };
    };

    const std::size_t prefill = std::min(count, kPrefetchDist);
    for (std::size_t i = 0; i < prefill; ++i) {
        ring[i & kRingMask] = prepareOne(i);
#if defined(__GNUC__) || defined(__clang__)
        if (!ring[i & kRingMask].skip && !ring[i & kRingMask].fallback) {
            __builtin_prefetch(&slots[static_cast<std::size_t>(ring[i & kRingMask].h) & mask], 1, 1);
        }
#endif
    }

    std::size_t created = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (i + kPrefetchDist < count) {
            const std::size_t ahead = i + kPrefetchDist;
            Prep pAhead = prepareOne(ahead);
            ring[ahead & kRingMask] = pAhead;
#if defined(__GNUC__) || defined(__clang__)
            if (!pAhead.skip && !pAhead.fallback) {
                __builtin_prefetch(&slots[static_cast<std::size_t>(pAhead.h) & mask], 1, 1);
            }
#endif
        }
        const Prep& cur = ring[i & kRingMask];
        if (cur.skip) continue;
        const auto& sp = specs[i];
        if (cur.fallback) {
            if (addCompiled(sp.r, sp.nR, sp.p, sp.nP, ruleLabel, rateLaw, rateLawHash,
                            sp.factor, originRuleName, sharedRateExpression, totalRate, keepOriginRule)) {
                ++created;
            }
            continue;
        }
        std::size_t pos = static_cast<std::size_t>(cur.h) & mask;
        bool merged = false;
        while (slots[pos].occupied) {
            const auto& slot = slots[pos];
            if (slot.hash == cur.h &&
                slot.nR == cur.nR && slot.nP == cur.nP && slot.flags == flags &&
                slot.r0 == cur.r0 && slot.r1 == cur.r1 &&
                slot.p0 == cur.p0 && slot.p1 == cur.p1 &&
                reactions_[slot.rxnIdx].getRateLaw() == rateLaw &&
                (!keepOrigin || reactions_[slot.rxnIdx].getOriginRuleName() == originRuleName)) {
                reactions_[slot.rxnIdx].addFactor(sp.factor);
                reactions_[slot.rxnIdx].addOriginRuleName(originRuleName);
                merged = true;
                break;
            }
            pos = (pos + 1) & mask;
        }
        if (merged) continue;

        auto& dst = slots[pos];
        dst.hash = cur.h;
        dst.r0 = cur.r0;
        dst.r1 = cur.r1;
        dst.p0 = cur.p0;
        dst.p1 = cur.p1;
        dst.rxnIdx = static_cast<std::uint32_t>(reactions_.size());
        dst.nR = cur.nR;
        dst.nP = cur.nP;
        dst.flags = flags;
        dst.occupied = 1;
        ++fastCount_;

        reactions_.emplace_back(
            Rxn::CompiledLazyLabelTag{},
            ruleLabel,
            sp.r.data(),
            cur.nR,
            sp.p.data(),
            cur.nP,
            rateLaw,
            sp.factor,
            originRuleName,
            sharedRateExpression,
            totalRate);
        ++created;
    }
    return created;
}

bool RxnList::containsLabel(const std::string& label) const {
    for (const auto& reaction : reactions_) {
        if (reaction.getLabel() == label) {
            return true;
        }
    }
    return false;
}

std::size_t RxnList::size() const {
    return reactions_.size();
}

const std::vector<Rxn>& RxnList::all() const {
    return reactions_;
}

} // namespace bng::ast
