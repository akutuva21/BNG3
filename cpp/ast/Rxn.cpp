#include "Rxn.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <utility>

namespace bng::ast {

namespace {

void appendSizeTLabel(std::string& out, std::size_t value) {
    char buf[24];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
    if (ec == std::errc()) {
        out.append(buf, ptr);
    } else {
        out += std::to_string(value);
    }
}

std::string formatCompiledLabel(
    std::string_view ruleLabel,
    const RxnIndexList& reactants,
    const RxnIndexList& products) {
    std::size_t r0 = reactants.size() >= 1 ? reactants[0] : 0;
    std::size_t r1 = reactants.size() >= 2 ? reactants[1] : 0;
    if (reactants.size() == 2 && r0 > r1) {
        std::swap(r0, r1);
    }
    char stackLabel[128];
    if (reactants.size() <= 2 && products.size() <= 2 &&
        ruleLabel.size() + 64 <= sizeof(stackLabel)) {
        char* out = stackLabel;
        if (!ruleLabel.empty()) {
            std::memcpy(out, ruleLabel.data(), ruleLabel.size());
            out += ruleLabel.size();
        }
        *out++ = '|';
        for (std::size_t i = 0; i < reactants.size(); ++i) {
            if (i != 0) *out++ = ',';
            const std::size_t val = (i == 0) ? r0 : r1;
            auto [ptr, ec] = std::to_chars(out, stackLabel + sizeof(stackLabel), val);
            if (ec == std::errc()) out = ptr;
        }
        *out++ = '-';
        *out++ = '>';
        for (std::size_t i = 0; i < products.size(); ++i) {
            if (i != 0) *out++ = ',';
            auto [ptr, ec] = std::to_chars(out, stackLabel + sizeof(stackLabel), products[i]);
            if (ec == std::errc()) out = ptr;
        }
        return std::string(stackLabel, static_cast<std::size_t>(out - stackLabel));
    }
    std::vector<std::size_t> sortedR(reactants.begin(), reactants.end());
    if (sortedR.size() > 1) {
        std::sort(sortedR.begin(), sortedR.end());
    }
    std::string rxnLabel;
    rxnLabel.reserve(ruleLabel.size() + 24);
    rxnLabel.append(ruleLabel.data(), ruleLabel.size());
    rxnLabel.push_back('|');
    for (std::size_t i = 0; i < sortedR.size(); ++i) {
        if (i != 0) rxnLabel.push_back(',');
        appendSizeTLabel(rxnLabel, sortedR[i]);
    }
    rxnLabel += "->";
    for (std::size_t i = 0; i < products.size(); ++i) {
        if (i != 0) rxnLabel.push_back(',');
        appendSizeTLabel(rxnLabel, products[i]);
    }
    return rxnLabel;
}

} // namespace

Rxn::Rxn(
    std::string label,
    std::vector<std::size_t> reactants,
    std::vector<std::size_t> products,
    std::string rateLaw,
    double factor,
    std::string originRuleName,
    std::optional<Expression> rateExpression,
    std::optional<Expression> delayExpression,
    bool nonConsuming,
    bool absoluteFlux,
    bool totalRate)
    : label_(std::move(label)),
      reactants_(std::move(reactants)),
      products_(std::move(products)),
      rateLaw_(std::move(rateLaw)),
      factor_(factor),
      originRuleName_(std::move(originRuleName)),
      rateExpression_(rateExpression.has_value()
                          ? std::make_shared<const std::optional<Expression>>(std::move(rateExpression))
                          : nullptr),
      cold_(delayExpression.has_value()
                ? new ColdExtra{{}, std::make_shared<const std::optional<Expression>>(std::move(delayExpression))}
                : nullptr),
      nonConsuming_(nonConsuming),
      absoluteFlux_(absoluteFlux),
      totalRate_(totalRate),
      lazyCompiledLabel_(false) {}

Rxn::Rxn(
    std::string label,
    std::vector<std::size_t> reactants,
    std::vector<std::size_t> products,
    std::string rateLaw,
    double factor,
    std::string originRuleName,
    std::shared_ptr<const std::optional<Expression>> sharedRateExpression,
    std::optional<Expression> delayExpression,
    bool nonConsuming,
    bool absoluteFlux,
    bool totalRate)
    : label_(std::move(label)),
      reactants_(std::move(reactants)),
      products_(std::move(products)),
      rateLaw_(std::move(rateLaw)),
      factor_(factor),
      originRuleName_(std::move(originRuleName)),
      rateExpression_(std::move(sharedRateExpression)),
      cold_(delayExpression.has_value()
                ? new ColdExtra{{}, std::make_shared<const std::optional<Expression>>(std::move(delayExpression))}
                : nullptr),
      nonConsuming_(nonConsuming),
      absoluteFlux_(absoluteFlux),
      totalRate_(totalRate),
      lazyCompiledLabel_(false) {}

Rxn::Rxn(const Rxn& other)
    : label_(other.label_),
      reactants_(other.reactants_),
      products_(other.products_),
      rateLaw_(other.rateLaw_),
      factor_(other.factor_),
      originRuleName_(other.originRuleName_),
      rateExpression_(other.rateExpression_),
      cold_(other.cold_ ? new ColdExtra(*other.cold_) : nullptr),
      nonConsuming_(other.nonConsuming_),
      absoluteFlux_(other.absoluteFlux_),
      totalRate_(other.totalRate_),
      lazyCompiledLabel_(other.lazyCompiledLabel_) {}

Rxn& Rxn::operator=(const Rxn& other) {
    if (this == &other) return *this;
    ColdExtra* newCold = other.cold_ ? new ColdExtra(*other.cold_) : nullptr;
    delete cold_;
    label_ = other.label_;
    reactants_ = other.reactants_;
    products_ = other.products_;
    rateLaw_ = other.rateLaw_;
    factor_ = other.factor_;
    originRuleName_ = other.originRuleName_;
    rateExpression_ = other.rateExpression_;
    cold_ = newCold;
    nonConsuming_ = other.nonConsuming_;
    absoluteFlux_ = other.absoluteFlux_;
    totalRate_ = other.totalRate_;
    lazyCompiledLabel_ = other.lazyCompiledLabel_;
    return *this;
}

const std::string& Rxn::getLabel() const {
    if (lazyCompiledLabel_) {
        label_ = formatCompiledLabel(label_, reactants_, products_);
        lazyCompiledLabel_ = false;
    }
    return label_;
}

const std::vector<std::string>& Rxn::getOriginRuleNames() const {
    if ((!cold_ || cold_->originRuleNames.empty()) && !originRuleName_.empty()) {
        ensureCold().originRuleNames.push_back(originRuleName_);
    }
    if (!cold_) {
        static const std::vector<std::string> kEmpty;
        return kEmpty;
    }
    return cold_->originRuleNames;
}

std::string Rxn::getOriginRuleComment() const {
    if (!cold_ || cold_->originRuleNames.empty()) return originRuleName_;
    std::string joined;
    for (std::size_t i = 0; i < cold_->originRuleNames.size(); ++i) {
        if (i != 0) joined += ",";
        joined += cold_->originRuleNames[i];
    }
    return joined;
}

void Rxn::addOriginRuleName(const std::string& name) {
    if (name.empty()) return;
    if (!cold_ || cold_->originRuleNames.empty()) {
        if (originRuleName_.empty()) {
            originRuleName_ = name;
            return;
        }
        if (name == originRuleName_) return;
        auto& names = ensureCold().originRuleNames;
        names.reserve(2);
        names.push_back(originRuleName_);
        names.push_back(name);
        return;
    }
    auto& names = cold_->originRuleNames;
    if (std::find(names.begin(), names.end(), name) == names.end()) {
        names.push_back(name);
    }
}

const std::optional<Expression>& Rxn::getRateExpression() const {
    static const std::optional<Expression> kEmpty;
    return rateExpression_ ? *rateExpression_ : kEmpty;
}

const std::optional<Expression>& Rxn::getDelayExpression() const {
    static const std::optional<Expression> kEmpty;
    return (cold_ && cold_->delayExpression) ? *cold_->delayExpression : kEmpty;
}

} // namespace bng::ast
