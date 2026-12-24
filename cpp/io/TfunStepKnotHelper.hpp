#pragma once

#include "ast/Expression.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bng::io::detail {

struct AffineTimeCounter {
    ast::Expression slope;
    ast::Expression offset;
    bool hasTime = false;
};

inline bool isZeroNumber(const ast::Expression& expr) {
    return expr.kind() == ast::ExpressionKind::Number && expr.numberValue() == 0.0;
}

inline bool isOneNumber(const ast::Expression& expr) {
    return expr.kind() == ast::ExpressionKind::Number && expr.numberValue() == 1.0;
}

inline ast::Expression makeNeg(ast::Expression e) {
    if (isZeroNumber(e)) return ast::Expression::number(0.0);
    if (e.kind() == ast::ExpressionKind::Number) {
        return ast::Expression::number(-e.numberValue());
    }
    return ast::Expression::unary("-", std::move(e));
}

inline ast::Expression makeAdd(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a)) return b;
    if (isZeroNumber(b)) return a;
    return ast::Expression::binary("+", std::move(a), std::move(b));
}

inline ast::Expression makeSub(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(b)) return a;
    if (isZeroNumber(a)) return makeNeg(std::move(b));
    return ast::Expression::binary("-", std::move(a), std::move(b));
}

inline ast::Expression makeMul(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a) || isZeroNumber(b)) return ast::Expression::number(0.0);
    if (isOneNumber(a)) return b;
    if (isOneNumber(b)) return a;
    return ast::Expression::binary("*", std::move(a), std::move(b));
}

inline ast::Expression makeDiv(ast::Expression a, ast::Expression b) {
    if (isZeroNumber(a)) return ast::Expression::number(0.0);
    if (isOneNumber(b)) return a;
    return ast::Expression::binary("/", std::move(a), std::move(b));
}

inline std::optional<AffineTimeCounter> extractAffineTimeRec(
    const ast::Expression& expr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_set<std::string>& timeDependentParams) {
    using Kind = ast::ExpressionKind;
    switch (expr.kind()) {
    case Kind::Number:
        return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
    case Kind::Identifier: {
        const auto& name = expr.name();
        if (name == "time" || name == "t") {
            return AffineTimeCounter{
                ast::Expression::number(1.0), ast::Expression::number(0.0), true};
        }
        if (name.rfind("__bng_sp_", 0) == 0 || obsIndex.count(name) != 0) {
            return std::nullopt;
        }
        if (paramIndex.count(name) != 0) {
            if (timeDependentParams.count(name) != 0) {
                return std::nullopt;
            }
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        if (name == "_pi" || name == "pi" || name == "_PI" || name == "_e" || name == "e") {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Unary: {
        if (expr.args().size() != 1) return std::nullopt;
        auto sub = extractAffineTimeRec(
            expr.args().front(), paramIndex, obsIndex, timeDependentParams);
        if (!sub) return std::nullopt;
        if (expr.name() == "+") return sub;
        if (expr.name() == "-") {
            return AffineTimeCounter{
                makeNeg(std::move(sub->slope)),
                makeNeg(std::move(sub->offset)),
                sub->hasTime};
        }
        if (!sub->hasTime) {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Binary: {
        if (expr.args().size() != 2) return std::nullopt;
        auto lhs = extractAffineTimeRec(
            expr.args()[0], paramIndex, obsIndex, timeDependentParams);
        auto rhs = extractAffineTimeRec(
            expr.args()[1], paramIndex, obsIndex, timeDependentParams);
        if (!lhs || !rhs) return std::nullopt;
        const auto& op = expr.name();
        if (op == "+") {
            return AffineTimeCounter{
                makeAdd(std::move(lhs->slope), std::move(rhs->slope)),
                makeAdd(std::move(lhs->offset), std::move(rhs->offset)),
                lhs->hasTime || rhs->hasTime};
        }
        if (op == "-") {
            return AffineTimeCounter{
                makeSub(std::move(lhs->slope), std::move(rhs->slope)),
                makeSub(std::move(lhs->offset), std::move(rhs->offset)),
                lhs->hasTime || rhs->hasTime};
        }
        if (op == "*") {
            if (!lhs->hasTime) {
                return AffineTimeCounter{
                    makeMul(lhs->offset, std::move(rhs->slope)),
                    makeMul(lhs->offset, std::move(rhs->offset)),
                    rhs->hasTime};
            }
            if (!rhs->hasTime) {
                return AffineTimeCounter{
                    makeMul(std::move(lhs->slope), rhs->offset),
                    makeMul(std::move(lhs->offset), rhs->offset),
                    lhs->hasTime};
            }
            return std::nullopt;
        }
        if (op == "/") {
            if (!rhs->hasTime) {
                return AffineTimeCounter{
                    makeDiv(std::move(lhs->slope), rhs->offset),
                    makeDiv(std::move(lhs->offset), rhs->offset),
                    lhs->hasTime};
            }
            return std::nullopt;
        }
        if (!lhs->hasTime && !rhs->hasTime) {
            return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
        }
        return std::nullopt;
    }
    case Kind::Function:
    case Kind::ObservableRef: {
        const auto& name = expr.name();
        if (expr.args().empty()) {
            if (name == "time" || name == "t") {
                return AffineTimeCounter{
                    ast::Expression::number(1.0), ast::Expression::number(0.0), true};
            }
            if (obsIndex.count(name) != 0) {
                return std::nullopt;
            }
            if (paramIndex.count(name) != 0) {
                if (timeDependentParams.count(name) != 0) {
                    return std::nullopt;
                }
                return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
            }
            if (name == "_pi" || name == "pi" || name == "_PI" || name == "_e" || name == "e") {
                return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
            }
            return std::nullopt;
        }
        for (const auto& arg : expr.args()) {
            auto sub = extractAffineTimeRec(arg, paramIndex, obsIndex, timeDependentParams);
            if (!sub || sub->hasTime) {
                return std::nullopt;
            }
        }
        return AffineTimeCounter{ast::Expression::number(0.0), expr, false};
    }
    case Kind::TableFunction:
        return std::nullopt;
    }
    return std::nullopt;
}

/// Decompose a step-TFUN counter expression `counter(t)` as `slope * t + offset`
/// whenever it is affine in simulation time and independent of species,
/// observables, and time-dependent parameters.
inline std::optional<AffineTimeCounter> tryExtractAffineTimeCounter(
    const ast::Expression& counterExpr,
    const std::unordered_map<std::string, std::size_t>& paramIndex,
    const std::unordered_map<std::string, std::size_t>& obsIndex,
    const std::unordered_set<std::string>& timeDependentParams) {
    auto res = extractAffineTimeRec(counterExpr, paramIndex, obsIndex, timeDependentParams);
    if (!res || !res->hasTime) {
        return std::nullopt;
    }
    res->slope = ast::partialEvaluate(res->slope);
    res->offset = ast::partialEvaluate(res->offset);
    if (isZeroNumber(res->slope)) {
        return std::nullopt;
    }
    return res;
}

inline std::vector<double> collectStepJumpKnots(
    const std::vector<double>& xs,
    const std::vector<double>& ys) {
    std::vector<double> jumps;
    for (std::size_t i = 1; i < xs.size() && i < ys.size(); ++i) {
        if (std::isfinite(xs[i]) && ys[i] != ys[i - 1]) {
            jumps.push_back(xs[i]);
        }
    }
    return jumps;
}

} // namespace bng::io::detail
