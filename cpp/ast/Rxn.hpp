#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "Expression.hpp"

namespace bng::ast {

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

    // Fast-path constructor for compiled non-delayed reactions: defers formatting
    // the "ruleLabel|sortedR->products" label string until getLabel() is called.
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
        bool totalRate);

    Rxn(const Rxn&) = default;
    Rxn& operator=(const Rxn&) = default;
    Rxn(Rxn&&) noexcept = default;
    Rxn& operator=(Rxn&&) noexcept = default;

    const std::string& getLabel() const;
    const std::vector<std::size_t>& getReactants() const;
    const std::vector<std::size_t>& getProducts() const;
    const std::string& getRateLaw() const;
    const std::string& getOriginRuleName() const;
    const std::vector<std::string>& getOriginRuleNames() const;
    std::string getOriginRuleComment() const;
    void addOriginRuleName(const std::string& name);
    double getFactor() const;
    void addFactor(double factor);
    const std::optional<Expression>& getRateExpression() const;
    const std::optional<Expression>& getDelayExpression() const;
    bool isNonConsuming() const;
    bool isAbsoluteFlux() const;
    bool isTotalRate() const;

private:
    mutable std::string label_;
    std::vector<std::size_t> reactants_;
    std::vector<std::size_t> products_;
    std::string rateLaw_;
    double factor_;
    std::string originRuleName_;
    mutable std::vector<std::string> originRuleNames_;
    std::shared_ptr<const std::optional<Expression>> rateExpression_;
    std::shared_ptr<const std::optional<Expression>> delayExpression_;
    bool nonConsuming_;
    bool absoluteFlux_;
    bool totalRate_;
    mutable bool lazyCompiledLabel_ = false;
};

} // namespace bng::ast
