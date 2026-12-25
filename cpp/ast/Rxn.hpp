#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Expression.hpp"

namespace bng::ast {

// Compact 24-byte index list storing up to 2 species indices inline with zero
// heap allocation (covering >=99.9% of elementary BNGL reactions) and spilling
// to a heap std::vector<std::size_t> only when size > 2.
class RxnIndexList {
public:
    using value_type = std::size_t;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using const_iterator = const std::size_t*;
    using iterator = std::size_t*;

    RxnIndexList() noexcept = default;

    RxnIndexList(const std::size_t* ptr, std::size_t n) {
        if (n <= 2U) {
            tag_ = static_cast<std::uintptr_t>(n);
            if (n >= 1U) inline_[0] = ptr[0];
            if (n == 2U) inline_[1] = ptr[1];
        } else {
            tag_ = reinterpret_cast<std::uintptr_t>(new std::vector<std::size_t>(ptr, ptr + n));
        }
    }

    RxnIndexList(std::vector<std::size_t> vec) {
        const std::size_t n = vec.size();
        if (n <= 2U) {
            tag_ = static_cast<std::uintptr_t>(n);
            if (n >= 1U) inline_[0] = vec[0];
            if (n == 2U) inline_[1] = vec[1];
        } else {
            tag_ = reinterpret_cast<std::uintptr_t>(new std::vector<std::size_t>(std::move(vec)));
        }
    }

    RxnIndexList(const RxnIndexList& other) {
        if (other.isInline()) {
            inline_[0] = other.inline_[0];
            inline_[1] = other.inline_[1];
            tag_ = other.tag_;
        } else {
            tag_ = reinterpret_cast<std::uintptr_t>(new std::vector<std::size_t>(*other.heapPtr()));
        }
    }

    RxnIndexList(RxnIndexList&& other) noexcept
        : inline_{other.inline_[0], other.inline_[1]}, tag_(other.tag_) {
        other.tag_ = 0U;
    }

    RxnIndexList& operator=(const RxnIndexList& other) {
        if (this == &other) return *this;
        if (!isInline()) {
            delete heapPtr();
            tag_ = 0U;
        }
        if (other.isInline()) {
            inline_[0] = other.inline_[0];
            inline_[1] = other.inline_[1];
            tag_ = other.tag_;
        } else {
            tag_ = reinterpret_cast<std::uintptr_t>(new std::vector<std::size_t>(*other.heapPtr()));
        }
        return *this;
    }

    RxnIndexList& operator=(RxnIndexList&& other) noexcept {
        if (this == &other) return *this;
        if (!isInline()) {
            delete heapPtr();
        }
        inline_[0] = other.inline_[0];
        inline_[1] = other.inline_[1];
        tag_ = other.tag_;
        other.tag_ = 0U;
        return *this;
    }

    ~RxnIndexList() noexcept {
        if (!isInline()) {
            delete heapPtr();
        }
    }

    bool empty() const noexcept { return tag_ == 0U; }

    std::size_t size() const noexcept {
        return isInline() ? static_cast<std::size_t>(tag_) : heapPtr()->size();
    }

    std::size_t* data() noexcept {
        return isInline() ? inline_ : heapPtr()->data();
    }

    const std::size_t* data() const noexcept {
        return isInline() ? inline_ : heapPtr()->data();
    }

    iterator begin() noexcept { return data(); }
    iterator end() noexcept { return data() + size(); }
    const_iterator begin() const noexcept { return data(); }
    const_iterator end() const noexcept { return data() + size(); }
    const_iterator cbegin() const noexcept { return data(); }
    const_iterator cend() const noexcept { return data() + size(); }

    std::size_t& operator[](std::size_t i) noexcept { return data()[i]; }
    std::size_t operator[](std::size_t i) const noexcept { return data()[i]; }

    std::size_t at(std::size_t i) const {
        if (i >= size()) {
            throw std::out_of_range("RxnIndexList::at");
        }
        return data()[i];
    }

    std::size_t& front() noexcept { return data()[0]; }
    std::size_t front() const noexcept { return data()[0]; }
    std::size_t& back() noexcept { return data()[size() - 1]; }
    std::size_t back() const noexcept { return data()[size() - 1]; }

    operator std::vector<std::size_t>() const {
        const std::size_t* p = data();
        return std::vector<std::size_t>(p, p + size());
    }

    bool operator==(const RxnIndexList& other) const noexcept {
        const std::size_t n = size();
        return n == other.size() && std::equal(data(), data() + n, other.data());
    }

    bool operator!=(const RxnIndexList& other) const noexcept { return !(*this == other); }

    bool operator==(const std::vector<std::size_t>& other) const noexcept {
        const std::size_t n = size();
        return n == other.size() && std::equal(data(), data() + n, other.data());
    }

    bool operator!=(const std::vector<std::size_t>& other) const noexcept {
        return !(*this == other);
    }

    friend bool operator==(const std::vector<std::size_t>& lhs, const RxnIndexList& rhs) noexcept {
        return rhs == lhs;
    }

    friend bool operator!=(const std::vector<std::size_t>& lhs, const RxnIndexList& rhs) noexcept {
        return !(rhs == lhs);
    }

private:
    bool isInline() const noexcept { return tag_ <= 2U; }
    const std::vector<std::size_t>* heapPtr() const noexcept {
        return reinterpret_cast<const std::vector<std::size_t>*>(tag_);
    }
    std::vector<std::size_t>* heapPtr() noexcept {
        return reinterpret_cast<std::vector<std::size_t>*>(tag_);
    }

    std::size_t inline_[2]{0, 0};
    std::uintptr_t tag_ = 0U;  // 0, 1, 2 => inline count; >2 => std::vector<std::size_t>*
};

class Rxn {
public:
    struct CompiledLazyLabelTag {};

    Rxn(
        std::string label,
        std::vector<std::size_t> reactants,
        std::vector<std::size_t> products,
        std::string rateLaw,
        double factor = 1.0,
        std::string originRuleName = {},
        std::optional<Expression> rateExpression = std::nullopt,
        std::optional<Expression> delayExpression = std::nullopt,
        bool nonConsuming = false,
        bool absoluteFlux = false,
        bool totalRate = false);

    // Overload taking a pre-allocated shared rateExpression so rules generating
    // many reactions avoid deep-copying the AST expression tree per reaction.
    Rxn(
        std::string label,
        std::vector<std::size_t> reactants,
        std::vector<std::size_t> products,
        std::string rateLaw,
        double factor,
        std::string originRuleName,
        std::shared_ptr<const std::optional<Expression>> sharedRateExpression,
        std::optional<Expression> delayExpression = std::nullopt,
        bool nonConsuming = false,
        bool absoluteFlux = false,
        bool totalRate = false);

    // Inline fast-path constructor for compiled non-delayed reactions: zero heap
    // allocation for <=2 reactants/products, defers label formatting until getLabel().
    Rxn(
        CompiledLazyLabelTag,
        std::string_view ruleLabel,
        const std::size_t* reactants,
        std::uint8_t nR,
        const std::size_t* products,
        std::uint8_t nP,
        const std::string& rateLaw,
        double factor,
        const std::string& originRuleName,
        const std::shared_ptr<const std::optional<Expression>>& sharedRateExpression,
        bool totalRate)
        : label_(ruleLabel),
          reactants_(reactants, nR),
          products_(products, nP),
          rateLaw_(rateLaw),
          factor_(factor),
          originRuleName_(originRuleName),
          rateExpression_(sharedRateExpression),
          cold_(nullptr),
          nonConsuming_(false),
          absoluteFlux_(false),
          totalRate_(totalRate),
          lazyCompiledLabel_(true) {}

    Rxn(const Rxn& other);
    Rxn& operator=(const Rxn& other);

    Rxn(Rxn&& other) noexcept
        : label_(std::move(other.label_)),
          reactants_(std::move(other.reactants_)),
          products_(std::move(other.products_)),
          rateLaw_(std::move(other.rateLaw_)),
          factor_(other.factor_),
          originRuleName_(std::move(other.originRuleName_)),
          rateExpression_(std::move(other.rateExpression_)),
          cold_(std::exchange(other.cold_, nullptr)),
          nonConsuming_(other.nonConsuming_),
          absoluteFlux_(other.absoluteFlux_),
          totalRate_(other.totalRate_),
          lazyCompiledLabel_(other.lazyCompiledLabel_) {}

    Rxn& operator=(Rxn&& other) noexcept {
        if (this == &other) return *this;
        delete cold_;
        label_ = std::move(other.label_);
        reactants_ = std::move(other.reactants_);
        products_ = std::move(other.products_);
        rateLaw_ = std::move(other.rateLaw_);
        factor_ = other.factor_;
        originRuleName_ = std::move(other.originRuleName_);
        rateExpression_ = std::move(other.rateExpression_);
        cold_ = std::exchange(other.cold_, nullptr);
        nonConsuming_ = other.nonConsuming_;
        absoluteFlux_ = other.absoluteFlux_;
        totalRate_ = other.totalRate_;
        lazyCompiledLabel_ = other.lazyCompiledLabel_;
        return *this;
    }

    ~Rxn() noexcept { delete cold_; }

    const std::string& getLabel() const;
    const RxnIndexList& getReactants() const noexcept { return reactants_; }
    const RxnIndexList& getProducts() const noexcept { return products_; }
    const std::string& getRateLaw() const noexcept { return rateLaw_; }
    const std::string& getOriginRuleName() const noexcept { return originRuleName_; }
    const std::vector<std::string>& getOriginRuleNames() const;
    std::string getOriginRuleComment() const;
    void addOriginRuleName(const std::string& name);
    double getFactor() const noexcept { return factor_; }
    void addFactor(double factor) noexcept { factor_ += factor; }
    const std::optional<Expression>& getRateExpression() const;
    const std::optional<Expression>& getDelayExpression() const;
    bool isNonConsuming() const noexcept { return nonConsuming_; }
    bool isAbsoluteFlux() const noexcept { return absoluteFlux_; }
    bool isTotalRate() const noexcept { return totalRate_; }

private:
    struct ColdExtra {
        std::vector<std::string> originRuleNames;
        std::shared_ptr<const std::optional<Expression>> delayExpression;
    };

    ColdExtra& ensureCold() const {
        if (!cold_) cold_ = new ColdExtra();
        return *cold_;
    }

    mutable std::string label_;
    RxnIndexList reactants_;
    RxnIndexList products_;
    std::string rateLaw_;
    double factor_;
    std::string originRuleName_;
    std::shared_ptr<const std::optional<Expression>> rateExpression_;
    mutable ColdExtra* cold_ = nullptr;
    bool nonConsuming_;
    bool absoluteFlux_;
    bool totalRate_;
    mutable bool lazyCompiledLabel_ = false;
};

} // namespace bng::ast
