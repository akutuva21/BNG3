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
    const std::vector<std::size_t>& reactants,
    const std::vector<std::size_t>& products) {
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
    std::vector<std::size_t> sortedR = reactants;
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
      delayExpression_(delayExpression.has_value()
                           ? std::make_shared<const std::optional<Expression>>(std::move(delayExpression))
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
      delayExpression_(delayExpression.has_value()
                           ? std::make_shared<const std::optional<Expression>>(std::move(delayExpression))
                           : nullptr),
      nonConsuming_(nonConsuming),
      absoluteFlux_(absoluteFlux),
      totalRate_(totalRate),
      lazyCompiledLabel_(false) {}

Rxn::Rxn(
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
      reactants_(reactants, reactants + nR),
      products_(products, products + nP),
      rateLaw_(rateLaw),
      factor_(factor),
      originRuleName_(originRuleName),
      rateExpression_(sharedRateExpression),
      delayExpression_(nullptr),
      nonConsuming_(false),
      absoluteFlux_(false),
      totalRate_(totalRate),
      lazyCompiledLabel_(true) {}

const std::string& Rxn::getLabel() const {
    if (lazyCompiledLabel_) {
        label_ = formatCompiledLabel(label_, reactants_, products_);
        lazyCompiledLabel_ = false;
    }
    return label_;
}

const std::vector<std::size_t>& Rxn::getReactants() const {
    return reactants_;
}

const std::vector<std::size_t>& Rxn::getProducts() const {
    return products_;
}

const std::string& Rxn::getRateLaw() const {
    return rateLaw_;
}

const std::string& Rxn::getOriginRuleName() const {
    return originRuleName_;
}

const std::vector<std::string>& Rxn::getOriginRuleNames() const {
    if (originRuleNames_.empty() && !originRuleName_.empty()) {
        originRuleNames_.push_back(originRuleName_);
    }
    return originRuleNames_;
}

std::string Rxn::getOriginRuleComment() const {
    if (originRuleNames_.empty()) return originRuleName_;
    std::string joined;
    for (std::size_t i = 0; i < originRuleNames_.size(); ++i) {
        if (i != 0) joined += ",";
        joined += originRuleNames_[i];
    }
    return joined;
}

void Rxn::addOriginRuleName(const std::string& name) {
    if (name.empty()) return;
    if (originRuleNames_.empty()) {
        if (originRuleName_.empty()) {
            originRuleName_ = name;
            return;
        }
        if (name == originRuleName_) return;
        originRuleNames_.reserve(2);
        originRuleNames_.push_back(originRuleName_);
        originRuleNames_.push_back(name);
        return;
    }
    if (std::find(originRuleNames_.begin(), originRuleNames_.end(), name) ==
        originRuleNames_.end()) {
        originRuleNames_.push_back(name);
    }
}

double Rxn::getFactor() const {
    return factor_;
}

void Rxn::addFactor(double factor) {
    factor_ += factor;
}

const std::optional<Expression>& Rxn::getRateExpression() const {
    static const std::optional<Expression> kEmpty;
    return rateExpression_ ? *rateExpression_ : kEmpty;
}

const std::optional<Expression>& Rxn::getDelayExpression() const {
    static const std::optional<Expression> kEmpty;
    return delayExpression_ ? *delayExpression_ : kEmpty;
}

bool Rxn::isNonConsuming() const {
    return nonConsuming_;
}

bool Rxn::isAbsoluteFlux() const {
    return absoluteFlux_;
}

bool Rxn::isTotalRate() const {
    return totalRate_;
}

} // namespace bng::ast
