#include "Expression.hpp"

#include "ExpressionBuiltins.hpp"
#include "Function.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace bng::ast {

// TEMPORARY attribution instrumentation (env BNG3_EXPR_PROF=1); removed
// before this lane's trial is scored.
namespace profiling {

using Clock = std::chrono::steady_clock;

bool enabled() {
    static const bool value = std::getenv("BNG3_EXPR_PROF") != nullptr;
    return value;
}

std::atomic<std::uint64_t> g_topCalls{0};
std::atomic<std::uint64_t> g_nodes{0};
std::atomic<std::uint64_t> g_sampled{0};
std::atomic<std::uint64_t> g_sampledNs{0};
std::atomic<std::uint64_t> g_sampledCbNs{0};
std::atomic<std::uint64_t> g_sampledCbCalls{0};
std::atomic<std::uint64_t> g_cbCalls{0};
std::atomic<std::uint64_t> g_toCalls{0};
std::atomic<std::uint64_t> g_toNs{0};

struct ThreadState {
    unsigned evalDepth = 0;
    unsigned toDepth = 0;
    bool sampled = false;
    Clock::time_point t0{};
    long long cbNs = 0;
    std::uint64_t cbCalls = 0;
};

ThreadState& tls() {
    static thread_local ThreadState state;
    return state;
}

struct EvalScope {
    EvalScope() : active_(enabled()) {
        if (!active_) return;
        ThreadState& s = tls();
        ++g_nodes;
        if (s.evalDepth++ == 0) {
            const std::uint64_t n = g_topCalls.fetch_add(1) + 1;
            s.sampled = (n <= 4096) || (n % 1024 == 0);
            if (s.sampled) {
                s.t0 = Clock::now();
                s.cbNs = 0;
                s.cbCalls = 0;
            }
        }
    }
    ~EvalScope() {
        if (!active_) return;
        ThreadState& s = tls();
        if (--s.evalDepth == 0 && s.sampled) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                Clock::now() - s.t0)
                                .count();
            g_sampled.fetch_add(1);
            g_sampledNs.fetch_add(static_cast<std::uint64_t>(ns));
            g_sampledCbNs.fetch_add(static_cast<std::uint64_t>(s.cbNs));
            g_sampledCbCalls.fetch_add(s.cbCalls);
        }
    }

private:
    bool active_;
};

struct ToScope {
    ToScope() : active_(enabled()) {
        if (!active_) return;
        if (tls().toDepth++ == 0) t0_ = Clock::now();
    }
    ~ToScope() {
        if (!active_) return;
        if (--tls().toDepth == 0) {
            g_toCalls.fetch_add(1);
            g_toNs.fetch_add(static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0_)
                    .count()));
        }
    }

private:
    bool active_;
    Clock::time_point t0_{};
};

template <class F>
double timedCallback(F&& f) {
    if (enabled()) {
        g_cbCalls.fetch_add(1);
        ThreadState& s = tls();
        if (s.evalDepth > 0 && s.sampled) {
            const auto t0 = Clock::now();
            double value = f();
            s.cbNs += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0)
                          .count();
            ++s.cbCalls;
            return value;
        }
    }
    return f();
}

struct Reporter {
    ~Reporter() {
        if (!enabled()) return;
        const auto top = g_topCalls.load();
        const auto sampled = g_sampled.load();
        const auto sampledNs = g_sampledNs.load();
        const auto sampledCbNs = g_sampledCbNs.load();
        const double estTotal = sampled ? static_cast<double>(sampledNs) / sampled * top / 1e9
                                        : 0.0;
        const double estCb = sampled ? static_cast<double>(sampledCbNs) / sampled * top / 1e9
                                     : 0.0;
        std::fprintf(stderr,
                     "[BNG3_EXPR_PROF] eval top=%llu nodes=%llu sampled=%llu "
                     "sampled_s=%.6f est_total_s=%.6f est_cb_s=%.6f "
                     "sampled_cb_calls=%llu cb_total_calls=%llu\n",
                     static_cast<unsigned long long>(top),
                     static_cast<unsigned long long>(g_nodes.load()),
                     static_cast<unsigned long long>(sampled),
                     sampledNs / 1e9, estTotal, estCb,
                     static_cast<unsigned long long>(g_sampledCbCalls.load()),
                     static_cast<unsigned long long>(g_cbCalls.load()));
        std::fprintf(stderr, "[BNG3_EXPR_PROF] toString calls=%llu seconds=%.6f\n",
                     static_cast<unsigned long long>(g_toCalls.load()), g_toNs.load() / 1e9);
        std::fflush(stderr);
    }
};

Reporter g_reporter{};

} // namespace profiling

namespace {

double requireArity(const std::string& name, const std::vector<Expression>& args, std::size_t arity) {
    if (args.size() != arity) {
        throw std::runtime_error("Function '" + name + "' expects " + std::to_string(arity) + " argument(s)");
    }
    return 0.0;
}

// The BNGL spellings of the function-call keywords the grammar spells in
// mixed case. The parser lower-cases every function name it reads, but the
// grammar's keywords are 'Sat', 'MM', 'Hill', 'Arrhenius' and
// 'FunctionProduct', so a lower-cased name is not a function call when the
// text is read back: it is an ordinary identifier, and the model then fails
// to execute with "unresolved expression symbol". The canonical spelling is
// what the BNGL reader -- and canonical BioNetGen -- accept.
const char* canonicalBnglFunctionName(const std::string& name) {
    if (name == "sat") return "Sat";
    if (name == "mm") return "MM";
    if (name == "hill") return "Hill";
    if (name == "arrhenius") return "Arrhenius";
    if (name == "functionproduct") return "FunctionProduct";
    return nullptr;
}

std::string encodeHex(const std::string& value) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string encoded;
    encoded.reserve(value.size() * 2);
    for (const unsigned char byte : value) {
        encoded.push_back(digits[byte >> 4]);
        encoded.push_back(digits[byte & 0x0f]);
    }
    return encoded;
}

double interpolateTable(const std::vector<double>& xs,
                        const std::vector<double>& ys,
                        const std::string& method,
                        double x) {
    if (xs.empty() || xs.size() != ys.size()) {
        throw std::runtime_error("TFUN table is empty or has mismatched columns");
    }
    for (std::size_t i = 0; i < xs.size(); ++i) {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
            throw std::runtime_error("TFUN table contains non-finite values");
        }
        if (i > 0 && xs[i] < xs[i - 1]) {
            throw std::runtime_error("TFUN x-values must be monotonically non-decreasing");
        }
    }
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (xs.size() == 1) return ys.front();
    if (x < xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();

    const auto upper = std::upper_bound(xs.begin(), xs.end(), x);
    if (upper == xs.begin()) return ys.front();
    if (upper == xs.end()) return ys.back();
    const std::size_t right = static_cast<std::size_t>(upper - xs.begin());
    const std::size_t left = right - 1;
    if (method == "step" || xs[right] == xs[left] || x == xs[left] || ys[left] == ys[right]) {
        return ys[left];
    }

    const double dx = xs[right] - xs[left];
    double fraction = 0.0;
    if (std::isfinite(dx)) {
        fraction = (x - xs[left]) / dx;
    } else {
        const double halfLeft = 0.5 * xs[left];
        const double halfRight = 0.5 * xs[right];
        fraction = (0.5 * x - halfLeft) / (halfRight - halfLeft);
    }
    return (1.0 - fraction) * ys[left] + fraction * ys[right];
}

bool numericValue(const Expression& expression, double& value) {
    if (expression.kind() != ExpressionKind::Number) return false;
    value = expression.numberValue();
    return true;
}

bool isTruthy(double value) noexcept {
    return value != 0.0 && !std::isnan(value);
}

constexpr std::size_t kMaxPartialEvalDepth = 512;
constexpr std::size_t kMaxPartialEvalNodes = 200000;
constexpr std::size_t kMaxInlineTreeNodes = 4096;

bool containsScopedObservableRef(const Expression& expression, std::size_t depth = 0) {
    if (depth > kMaxPartialEvalDepth) {
        return true;
    }
    const Expression* current = &expression;
    while (current->kind() == ExpressionKind::Function &&
           current->name() == "if" && current->args().size() == 3) {
        if (containsScopedObservableRef(current->args()[0], depth + 1) ||
            containsScopedObservableRef(current->args()[1], depth + 1)) {
            return true;
        }
        current = &current->args()[2];
    }
    if (current->kind() == ExpressionKind::ObservableRef &&
        !current->args().empty()) {
        return true;
    }
    for (const auto& arg : current->args()) {
        if (containsScopedObservableRef(arg, depth + 1)) {
            return true;
        }
    }
    return false;
}

std::size_t countExpressionNodesCapped(const Expression& expression,
                                       std::size_t limit,
                                       std::size_t depth = 0) {
    if (depth > kMaxPartialEvalDepth) {
        return limit;
    }
    std::size_t total = 0;
    const Expression* current = &expression;
    while (current->kind() == ExpressionKind::Function &&
           current->name() == "if" && current->args().size() == 3) {
        if (++total >= limit) return limit;
        total += countExpressionNodesCapped(current->args()[0], limit - total, depth + 1);
        if (total >= limit) return limit;
        total += countExpressionNodesCapped(current->args()[1], limit - total, depth + 1);
        if (total >= limit) return limit;
        current = &current->args()[2];
    }
    if (++total >= limit) return limit;
    for (const auto& arg : current->args()) {
        if (total >= limit) return limit;
        total += countExpressionNodesCapped(arg, limit - total, depth + 1);
    }
    return total > limit ? limit : total;
}

bool isSpecialFunction(const std::string& name) {
    return name == "time" || name == "t" || name == "TFUN" ||
           name == "tfun" || name == "_pi" || name == "_PI" || name == "_e";
}

Expression substituteIdentifiers(
    const Expression& expression,
    const std::unordered_map<std::string, Expression>& substitutions,
    std::size_t depth = 0) {
    if (depth > kMaxPartialEvalDepth) {
        throw std::runtime_error(
            "Maximum expression substitution depth (" +
            std::to_string(kMaxPartialEvalDepth) + ") exceeded");
    }
    switch (expression.kind()) {
    case ExpressionKind::Number:
        return expression;
    case ExpressionKind::Identifier: {
        const auto replacement = substitutions.find(expression.name());
        return replacement == substitutions.end() ? expression
                                                  : replacement->second;
    }
    case ExpressionKind::Unary:
        return Expression::unary(
            expression.name(),
            substituteIdentifiers(expression.args().front(), substitutions, depth + 1));
    case ExpressionKind::Binary:
        return Expression::binary(
            expression.name(),
            substituteIdentifiers(expression.args()[0], substitutions, depth + 1),
            substituteIdentifiers(expression.args()[1], substitutions, depth + 1));
    case ExpressionKind::Function:
    case ExpressionKind::ObservableRef: {
        if (expression.kind() == ExpressionKind::Function &&
            expression.name() == "if" && expression.args().size() == 3) {
            std::vector<std::pair<Expression, Expression>> branches;
            const Expression* current = &expression;
            while (current->kind() == ExpressionKind::Function &&
                   current->name() == "if" && current->args().size() == 3) {
                branches.emplace_back(
                    substituteIdentifiers(current->args()[0], substitutions, depth + 1),
                    substituteIdentifiers(current->args()[1], substitutions, depth + 1));
                current = &current->args()[2];
            }
            Expression result = substituteIdentifiers(*current, substitutions, depth + 1);
            for (auto it = branches.rbegin(); it != branches.rend(); ++it) {
                result = Expression::function(
                    "if", {std::move(it->first), std::move(it->second), std::move(result)});
            }
            return result;
        }
        std::vector<Expression> arguments;
        arguments.reserve(expression.args().size());
        for (const auto& argument : expression.args()) {
            arguments.push_back(substituteIdentifiers(argument, substitutions, depth + 1));
        }
        return expression.kind() == ExpressionKind::Function
                   ? Expression::function(expression.name(), std::move(arguments))
                   : Expression::observableRef(expression.name(),
                                               std::move(arguments));
    }
    case ExpressionKind::TableFunction:
        if (expression.args().size() != 1) return expression;
        return Expression::tableFunction(
            expression.tableXValues(), expression.tableYValues(),
            expression.tableFilePath(),
            substituteIdentifiers(expression.args().front(), substitutions, depth + 1),
            expression.tableMethod());
    }
    return expression;
}

struct PartialEvalState {
    std::unordered_set<std::string> expanding;
    struct MemoEntry {
        bool inlined = false;
        Expression result;
        std::size_t treeNodes = 1;
    };
    std::unordered_map<std::string, MemoEntry> nullaryMemo;
    std::size_t visitedNodes = 0;
};

Expression partialEvaluateImpl(const Expression& expression,
                                const FunctionExpander& expandFunction,
                                PartialEvalState& state,
                                std::size_t depth,
                                bool& folded) {
    if (depth > kMaxPartialEvalDepth) {
        throw std::runtime_error(
            "Maximum expression evaluation depth (" +
            std::to_string(kMaxPartialEvalDepth) + ") exceeded");
    }
    if (++state.visitedNodes > kMaxPartialEvalNodes) {
        throw std::runtime_error(
            "Maximum expression expansion node budget (" +
            std::to_string(kMaxPartialEvalNodes) + ") exceeded");
    }
    switch (expression.kind()) {
    case ExpressionKind::Number:
    case ExpressionKind::Identifier:
        return expression;
    case ExpressionKind::Unary: {
        const auto operand = partialEvaluateImpl(
            expression.args().front(), expandFunction, state, depth + 1, folded);
        double value = 0.0;
        if (numericValue(operand, value)) {
            try {
                const auto foldedValue = Expression::unary(expression.name(), operand)
                                        .evaluate([](const std::string& name) -> double {
                                            throw std::runtime_error(
                                                "Cannot resolve symbol '" + name + "'");
                                        });
                if (std::isfinite(foldedValue)) {
                    folded = true;
                    return Expression::number(foldedValue);
                }
            } catch (const std::exception&) {
                // Keep expressions whose constant evaluation is undefined or
                // outside the evaluator's supported domain intact.
            }
        }
        if (expression.name() == "+") {
            folded = true;
            return operand;
        }
        return Expression::unary(expression.name(), operand);
    }
    case ExpressionKind::Binary: {
        const auto lhs = partialEvaluateImpl(
            expression.args()[0], expandFunction, state, depth + 1, folded);
        double left = 0.0;
        const bool leftIsNumber = numericValue(lhs, left);
        if (leftIsNumber && expression.name() == "&&" && !isTruthy(left)) {
            folded = true;
            return Expression::number(0.0);
        }
        if (leftIsNumber && expression.name() == "||" && isTruthy(left)) {
            folded = true;
            return Expression::number(1.0);
        }

        const auto rhs = partialEvaluateImpl(
            expression.args()[1], expandFunction, state, depth + 1, folded);
        double right = 0.0;
        const bool rightIsNumber = numericValue(rhs, right);

        if (leftIsNumber && rightIsNumber) {
            try {
                const auto foldedValue = Expression::binary(expression.name(), lhs, rhs)
                                        .evaluate([](const std::string& name) -> double {
                                            throw std::runtime_error(
                                                "Cannot resolve symbol '" + name + "'");
                                        });
                if (std::isfinite(foldedValue)) {
                    folded = true;
                    return Expression::number(foldedValue);
                }
            } catch (const std::exception&) {
                // Preserve invalid or unsupported constant operations for the
                // normal expression validator/evaluator to diagnose.
            }
        }

        if ((expression.name() == "+" || expression.name() == "-") &&
            rightIsNumber && right == 0.0) {
            folded = true;
            return lhs;
        }
        if (expression.name() == "+" && leftIsNumber && left == 0.0) {
            folded = true;
            return rhs;
        }
        if ((expression.name() == "*" || expression.name() == "/") &&
            rightIsNumber && right == 1.0) {
            folded = true;
            return lhs;
        }
        if (expression.name() == "*" && leftIsNumber && left == 1.0) {
            folded = true;
            return rhs;
        }
        if ((expression.name() == "^" || expression.name() == "**") &&
            rightIsNumber && right == 1.0) {
            folded = true;
            return lhs;
        }
        return Expression::binary(expression.name(), lhs, rhs);
    }
    case ExpressionKind::Function: {
        if (expression.name() == "if" && expression.args().size() == 3) {
            std::vector<std::pair<Expression, Expression>> branches;
            const Expression* current = &expression;
            std::optional<Expression> resolvedTail;
            while (current->kind() == ExpressionKind::Function &&
                   current->name() == "if" && current->args().size() == 3) {
                if (current != &expression && ++state.visitedNodes > kMaxPartialEvalNodes) {
                    throw std::runtime_error(
                        "Maximum expression expansion node budget (" +
                        std::to_string(kMaxPartialEvalNodes) + ") exceeded");
                }
                const auto condition = partialEvaluateImpl(
                    current->args()[0], expandFunction, state, depth + 1, folded);
                double value = 0.0;
                if (numericValue(condition, value)) {
                    folded = true;
                    if (isTruthy(value)) {
                        resolvedTail = partialEvaluateImpl(
                            current->args()[1], expandFunction, state, depth + 1, folded);
                        break;
                    }
                    current = &current->args()[2];
                    continue;
                }
                auto thenBranch = partialEvaluateImpl(
                    current->args()[1], expandFunction, state, depth + 1, folded);
                branches.emplace_back(condition, std::move(thenBranch));
                current = &current->args()[2];
            }
            Expression result = resolvedTail.has_value()
                ? std::move(*resolvedTail)
                : partialEvaluateImpl(*current, expandFunction, state, depth + 1, folded);
            for (auto it = branches.rbegin(); it != branches.rend(); ++it) {
                result = Expression::function(
                    "if", {std::move(it->first), std::move(it->second), std::move(result)});
            }
            return result;
        }

        std::vector<Expression> arguments;
        arguments.reserve(expression.args().size());
        bool allNumeric = true;
        for (const auto& argument : expression.args()) {
            arguments.push_back(
                partialEvaluateImpl(argument, expandFunction, state, depth + 1, folded));
            double unused = 0.0;
            allNumeric = allNumeric && numericValue(arguments.back(), unused);
        }
        const auto rebuilt = Expression::function(expression.name(), arguments);

        if (allNumeric && !isSpecialFunction(expression.name()) &&
            builtins::isSharedEvaluable(expression.name()) &&
            builtins::acceptsArgumentCount(expression.name(), arguments.size())) {
            try {
                const auto foldedValue = rebuilt.evaluate(
                    [](const std::string& name) -> double {
                        throw std::runtime_error("Cannot resolve symbol '" + name + "'");
                    });
                if (std::isfinite(foldedValue)) {
                    folded = true;
                    return Expression::number(foldedValue);
                }
            } catch (...) {
                // Keep domain errors (for example sqrt(-1)) in the expression.
            }
        }

        if (expandFunction && !builtins::isBuiltin(expression.name()) &&
            !isSpecialFunction(expression.name()) &&
            state.expanding.count(expression.name()) == 0) {
            if (arguments.empty()) {
                const auto cached = state.nullaryMemo.find(expression.name());
                if (cached != state.nullaryMemo.end()) {
                    if (cached->second.inlined) {
                        state.visitedNodes += cached->second.treeNodes;
                        if (state.visitedNodes > kMaxPartialEvalNodes) {
                            throw std::runtime_error(
                                "Maximum expression expansion node budget (" +
                                std::to_string(kMaxPartialEvalNodes) + ") exceeded");
                        }
                        folded = true;
                        return cached->second.result;
                    }
                    return rebuilt;
                }
            }
            const auto expanded = expandFunction(expression.name(), arguments);
            if (expanded.has_value()) {
                state.expanding.insert(expression.name());
                bool expansionFolded = false;
                const auto result = partialEvaluateImpl(
                    *expanded, expandFunction, state, depth + 1, expansionFolded);
                state.expanding.erase(expression.name());
                double constantValue = 0.0;
                // Keep dynamic function identity for downstream consumers;
                // expand only when it enables an actual fold within size limits.
                const bool canInline =
                    (expansionFolded || numericValue(result, constantValue)) &&
                    !containsScopedObservableRef(result);
                const std::size_t treeNodes = canInline
                    ? countExpressionNodesCapped(result, kMaxInlineTreeNodes + 1)
                    : 1;
                if (canInline && treeNodes <= kMaxInlineTreeNodes) {
                    if (arguments.empty()) {
                        state.nullaryMemo[expression.name()] =
                            PartialEvalState::MemoEntry{true, result, treeNodes};
                    }
                    folded = true;
                    return result;
                }
                if (arguments.empty()) {
                    state.nullaryMemo[expression.name()] =
                        PartialEvalState::MemoEntry{false, rebuilt, 1};
                }
            }
        }
        return rebuilt;
    }
    case ExpressionKind::ObservableRef: {
        std::vector<Expression> arguments;
        arguments.reserve(expression.args().size());
        for (const auto& argument : expression.args()) {
            arguments.push_back(
                partialEvaluateImpl(argument, expandFunction, state, depth + 1, folded));
        }
        const auto rebuilt =
            Expression::observableRef(expression.name(), arguments);
        if (expandFunction && !isSpecialFunction(expression.name()) &&
            state.expanding.count(expression.name()) == 0) {
            if (arguments.empty()) {
                const auto cached = state.nullaryMemo.find(expression.name());
                if (cached != state.nullaryMemo.end()) {
                    if (cached->second.inlined) {
                        state.visitedNodes += cached->second.treeNodes;
                        if (state.visitedNodes > kMaxPartialEvalNodes) {
                            throw std::runtime_error(
                                "Maximum expression expansion node budget (" +
                                std::to_string(kMaxPartialEvalNodes) + ") exceeded");
                        }
                        folded = true;
                        return cached->second.result;
                    }
                    return rebuilt;
                }
            }
            const auto expanded = expandFunction(expression.name(), arguments);
            if (expanded.has_value()) {
                state.expanding.insert(expression.name());
                bool expansionFolded = false;
                const auto result = partialEvaluateImpl(
                    *expanded, expandFunction, state, depth + 1, expansionFolded);
                state.expanding.erase(expression.name());
                double constantValue = 0.0;
                const bool canInline =
                    (expansionFolded || numericValue(result, constantValue)) &&
                    !containsScopedObservableRef(result);
                const std::size_t treeNodes = canInline
                    ? countExpressionNodesCapped(result, kMaxInlineTreeNodes + 1)
                    : 1;
                if (canInline && treeNodes <= kMaxInlineTreeNodes) {
                    if (arguments.empty()) {
                        state.nullaryMemo[expression.name()] =
                            PartialEvalState::MemoEntry{true, result, treeNodes};
                    }
                    folded = true;
                    return result;
                }
                if (arguments.empty()) {
                    state.nullaryMemo[expression.name()] =
                        PartialEvalState::MemoEntry{false, rebuilt, 1};
                }
            }
        }
        return rebuilt;
    }
    case ExpressionKind::TableFunction: {
        if (expression.args().size() != 1) return expression;
        const auto counter = partialEvaluateImpl(
            expression.args().front(), expandFunction, state, depth + 1, folded);
        return Expression::tableFunction(
            expression.tableXValues(), expression.tableYValues(),
            expression.tableFilePath(), counter, expression.tableMethod());
    }
    }
    return expression;
}

} // namespace

Expression::Expression()
    : kind_(ExpressionKind::Number), numberValue_(0.0) {}

Expression Expression::number(double value) {
    Expression expr;
    expr.kind_ = ExpressionKind::Number;
    expr.numberValue_ = value;
    return expr;
}

Expression Expression::identifier(std::string name) {
    Expression expr;
    expr.kind_ = ExpressionKind::Identifier;
    expr.text_ = std::move(name);
    return expr;
}

Expression Expression::unary(std::string op, Expression operand) {
    Expression expr;
    expr.kind_ = ExpressionKind::Unary;
    expr.text_ = std::move(op);
    expr.children_.push_back(std::move(operand));
    return expr;
}

Expression Expression::binary(std::string op, Expression lhs, Expression rhs) {
    Expression expr;
    expr.kind_ = ExpressionKind::Binary;
    expr.text_ = std::move(op);
    expr.children_.push_back(std::move(lhs));
    expr.children_.push_back(std::move(rhs));
    return expr;
}

Expression Expression::function(std::string name, std::vector<Expression> args) {
    Expression expr;
    expr.kind_ = ExpressionKind::Function;
    expr.text_ = std::move(name);
    expr.children_ = std::move(args);
    return expr;
}

Expression Expression::observableRef(std::string name, std::vector<Expression> args) {
    Expression expr;
    expr.kind_ = ExpressionKind::ObservableRef;
    expr.text_ = std::move(name);
    expr.children_ = std::move(args);
    return expr;
}

Expression Expression::tableFunction(std::vector<double> xValues,
                                     std::vector<double> yValues,
                                     std::string filePath,
                                     Expression counter,
                                     std::string method) {
    Expression expr;
    expr.kind_ = ExpressionKind::TableFunction;
    expr.text_ = "tfun";
    expr.children_.push_back(std::move(counter));
    expr.tableXValues_ = std::move(xValues);
    expr.tableYValues_ = std::move(yValues);
    expr.tableFilePath_ = std::move(filePath);
    std::transform(method.begin(), method.end(), method.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    expr.tableMethod_ = method.empty() ? "linear" : std::move(method);
    return expr;
}

std::string Expression::tableFileKey() const {
    const std::string base = "file_hex_" + encodeHex(tableFilePath_);
    if (tableMethod_.empty() || tableMethod_ == "linear") {
        return base;
    }
    return base + "_" + encodeHex(tableMethod_);
}

double Expression::evaluate(const std::function<double(const std::string&)>& resolveIdentifier, double t) const {
    return evaluateWithFunctions(resolveIdentifier, t, FunctionResolver());
}

double Expression::evaluateWithFunctions(
    const std::function<double(const std::string&)>& resolveIdentifier,
    double t, const FunctionResolver& resolveFunction) const {
    return evaluateWithFunctions(resolveIdentifier, t, resolveFunction,
                                 FunctionPredicate{});
}

double Expression::evaluateWithFunctions(
    const std::function<double(const std::string&)>& resolveIdentifier,
    double t, const FunctionResolver& resolveFunction,
    const FunctionPredicate& isUserFunction) const {
    return evaluateWithFunctions(resolveIdentifier, t, resolveFunction,
                                 isUserFunction, DelayedEvaluator{});
}

double Expression::evaluateWithFunctions(
    const std::function<double(const std::string&)>& resolveIdentifier,
    double t, const FunctionResolver& resolveFunction,
    const FunctionPredicate& isUserFunction,
    const DelayedEvaluator& evaluateDelayed) const {
    switch (kind_) {
    case ExpressionKind::Number:
        return numberValue_;
    case ExpressionKind::Identifier:
        if (text_ == "time") {
            return t;
        }
        if (text_ == "t") {
            if (resolveIdentifier) {
                try {
                    return resolveIdentifier(text_);
                } catch (const std::exception& error) {
                    const std::string msg = error.what();
                    const std::string selfRef = "referenced by '" + text_ + "'";
                    const bool unresolvedSelf =
                        (msg.find("Unknown") != std::string::npos ||
                         msg.find("unknown") != std::string::npos ||
                         msg.find("Cannot resolve") != std::string::npos ||
                         msg.find("unresolved") != std::string::npos) &&
                        msg.find(selfRef) == std::string::npos;
                    if (!unresolvedSelf) throw;
                    return t;
                }
            }
            return t;
        }
        return resolveIdentifier(text_);
    case ExpressionKind::Unary: {
        const double value = children_.front().evaluateWithFunctions(
            resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
        if (text_ == "+") {
            return value;
        }
        if (text_ == "-") {
            return -value;
        }
        if (text_ == "!" || text_ == "~") {
            return !isTruthy(value) ? 1.0 : 0.0;
        }
        throw std::runtime_error("Unsupported unary operator '" + text_ + "'");
    }
    case ExpressionKind::Binary: {
        const double lhs = children_[0].evaluateWithFunctions(
            resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
        if (text_ == "&&") {
            if (!isTruthy(lhs)) return 0.0;
            const double rhs = children_[1].evaluateWithFunctions(
                resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
            return isTruthy(rhs) ? 1.0 : 0.0;
        }
        if (text_ == "||") {
            if (isTruthy(lhs)) return 1.0;
            const double rhs = children_[1].evaluateWithFunctions(
                resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
            return isTruthy(rhs) ? 1.0 : 0.0;
        }
        const double rhs = children_[1].evaluateWithFunctions(
            resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);

        if (text_ == "+") return lhs + rhs;
        if (text_ == "-") return lhs - rhs;
        if (text_ == "*") return lhs * rhs;
        if (text_ == "/") return lhs / rhs;
        if (text_ == "%") return std::fmod(lhs, rhs);
        if (text_ == "^" || text_ == "**") return std::pow(lhs, rhs);
        if (text_ == "==") return lhs == rhs ? 1.0 : 0.0;
        if (text_ == "!=" || text_ == "~=") return lhs != rhs ? 1.0 : 0.0;
        if (text_ == ">") return lhs > rhs ? 1.0 : 0.0;
        if (text_ == ">=") return lhs >= rhs ? 1.0 : 0.0;
        if (text_ == "<") return lhs < rhs ? 1.0 : 0.0;
        if (text_ == "<=") return lhs <= rhs ? 1.0 : 0.0;
        if (text_ == "^^") return (isTruthy(lhs) != isTruthy(rhs)) ? 1.0 : 0.0;
        throw std::runtime_error("Unsupported binary operator '" + text_ + "'");
    }
    case ExpressionKind::Function: {
        const auto evalArg = [&](std::size_t index) {
            return children_[index].evaluateWithFunctions(
                resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
        };

        if (text_ == "delay") {
            requireArity(text_, children_, 2);
            const double duration = evalArg(1);
            if (!std::isfinite(duration) || duration < 0.0) {
                throw std::runtime_error(
                    "delay duration must be finite and nonnegative");
            }
            if (duration == 0.0) return evalArg(0);
            if (!evaluateDelayed) {
                throw std::runtime_error(
                    "delay(expr, tau) requires a historical-state evaluator");
            }
            return evaluateDelayed(children_[0], t - duration);
        }

        if (text_ == "time") {
            requireArity(text_, children_, 0);
            return t;
        }
        if (text_ == "t") {
            if (resolveFunction && isUserFunction && isUserFunction(text_)) {
                std::vector<double> values;
                values.reserve(children_.size());
                for (const auto& child : children_) {
                    values.push_back(child.evaluateWithFunctions(
                        resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed));
                }
                return resolveFunction(text_, values);
            }
            requireArity(text_, children_, 0);
            return t;
        }
        if (text_ == "exp") { requireArity(text_, children_, 1); return std::exp(evalArg(0)); }
        if (text_ == "ln") { requireArity(text_, children_, 1); return std::log(evalArg(0)); }
        if (text_ == "log10") { requireArity(text_, children_, 1); return std::log10(evalArg(0)); }
        if (text_ == "log2") { requireArity(text_, children_, 1); return std::log2(evalArg(0)); }
        if (text_ == "sqrt") { requireArity(text_, children_, 1); return std::sqrt(evalArg(0)); }
        if (text_ == "abs") { requireArity(text_, children_, 1); return std::abs(evalArg(0)); }
        if (text_ == "sin") { requireArity(text_, children_, 1); return std::sin(evalArg(0)); }
        if (text_ == "cos") { requireArity(text_, children_, 1); return std::cos(evalArg(0)); }
        if (text_ == "tan") { requireArity(text_, children_, 1); return std::tan(evalArg(0)); }
        if (text_ == "asin") { requireArity(text_, children_, 1); return std::asin(evalArg(0)); }
        if (text_ == "acos") { requireArity(text_, children_, 1); return std::acos(evalArg(0)); }
        if (text_ == "atan") { requireArity(text_, children_, 1); return std::atan(evalArg(0)); }
        if (text_ == "sinh") { requireArity(text_, children_, 1); return std::sinh(evalArg(0)); }
        if (text_ == "cosh") { requireArity(text_, children_, 1); return std::cosh(evalArg(0)); }
        if (text_ == "tanh") { requireArity(text_, children_, 1); return std::tanh(evalArg(0)); }
        if (text_ == "asinh") { requireArity(text_, children_, 1); return std::asinh(evalArg(0)); }
        if (text_ == "acosh") { requireArity(text_, children_, 1); return std::acosh(evalArg(0)); }
        if (text_ == "atanh") { requireArity(text_, children_, 1); return std::atanh(evalArg(0)); }
        // rint: round-half-UP, matching the BNG2 oracle exactly.
        //   legacy/perl/Perl2/Expression.pm:74
        //     "rint" => { FPTR => sub { floor( $_[0] + 0.5 ) }, NARGS => 1 }
        // std::rint() is round-half-to-EVEN under the default FE_TONEAREST
        // mode, so it disagreed with the oracle at every half-integer with an
        // even floor: rint(2.5) gave 2 where BNG2 gives 3. std::round() is
        // round-half-AWAY-from-zero and disagrees on the negative side:
        // rint(-1.5) gives -2 where BNG2 gives -1. Neither is correct; the
        // oracle's floor(x + 0.5) is. Keep this identical to the NFsim-side
        // definition in cpp/nfsim/NFfunction/nfsim_funcparser.h.
        if (text_ == "rint") { requireArity(text_, children_, 1); return builtins::evaluateRintHalfUp(evalArg(0)); }
        if (text_ == "floor") { requireArity(text_, children_, 1); return std::floor(evalArg(0)); }
        if (text_ == "ceil") { requireArity(text_, children_, 1); return std::ceil(evalArg(0)); }
        if (text_ == "factorial") {
            requireArity(text_, children_, 1);
            const double value = evalArg(0);
            if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value) {
                throw std::domain_error("Function 'factorial' expects a non-negative integer");
            }
            if (value > 170.0) {
                throw std::overflow_error("Function 'factorial' overflows double precision");
            }
            double result = 1.0;
            for (double i = 2.0; i <= value; i += 1.0) {
                result *= i;
            }
            return result;
        }

        // sign: a BNG3 extension (absent from the BNG2 table), but the NFsim
        // direct-path gate already admitted it and the ExprTk shim already
        // registered an adapter for it. Only the shared evaluator was missing
        // it, so `sign(x)` evaluated under NFsim and fell through to the
        // user-function resolver under ODE/SSA. Definition matches
        // detail::SignFunction in cpp/nfsim/NFfunction/nfsim_funcparser.h.
        if (text_ == "sign") {
            requireArity(text_, children_, 1);
            const double value = evalArg(0);
            if (std::isnan(value)) return value;
            return (value > 0.0) ? 1.0 : ((value < 0.0) ? -1.0 : 0.0);
        }
        if (text_ == "min") {
            if (children_.empty()) throw std::runtime_error("Function 'min' expects at least one argument");
            double value = evalArg(0);
            for (std::size_t i = 1; i < children_.size(); ++i) {
                const double next = evalArg(i);
                value = (std::isnan(value) || std::isnan(next))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::min(value, next);
            }
            return value;
        }
        if (text_ == "max") {
            if (children_.empty()) throw std::runtime_error("Function 'max' expects at least one argument");
            double value = evalArg(0);
            for (std::size_t i = 1; i < children_.size(); ++i) {
                const double next = evalArg(i);
                value = (std::isnan(value) || std::isnan(next))
                    ? std::numeric_limits<double>::quiet_NaN()
                    : std::max(value, next);
            }
            return value;
        }
        if (text_ == "sum") {
            double total = 0.0;
            for (std::size_t i = 0; i < children_.size(); ++i) total += evalArg(i);
            return total;
        }
        if (text_ == "avg") {
            if (children_.empty()) throw std::runtime_error("Function 'avg' expects at least one argument");
            std::vector<double> values;
            values.reserve(children_.size());
            double total = 0.0;
            bool allFinite = true;
            for (std::size_t i = 0; i < children_.size(); ++i) {
                const double v = evalArg(i);
                values.push_back(v);
                total += v;
                if (!std::isfinite(v)) allFinite = false;
            }
            const double count = static_cast<double>(values.size());
            if (std::isfinite(total) || !allFinite) {
                return total / count;
            }
            double maxAbs = 0.0;
            for (const double v : values) {
                maxAbs = std::max(maxAbs, std::abs(v));
            }
            if (maxAbs == 0.0) {
                return 0.0;
            }
            double normalizedTotal = 0.0;
            for (const double v : values) {
                normalizedTotal += v / maxAbs;
            }
            const double normalizedAvg = std::clamp(normalizedTotal / count, -1.0, 1.0);
            return normalizedAvg * maxAbs;
        }
        if (text_ == "if") {
            const Expression* current = this;
            while (current->kind_ == ExpressionKind::Function && current->text_ == "if") {
                requireArity(current->text_, current->children_, 3);
                const double cond = current->children_[0].evaluateWithFunctions(
                    resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
                if (isTruthy(cond)) {
                    return current->children_[1].evaluateWithFunctions(
                        resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
                }
                current = &current->children_[2];
            }
            return current->evaluateWithFunctions(
                resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
        }
        if (text_ == "mratio") {
            requireArity(text_, children_, 3);
            return builtins::evaluateMratio(evalArg(0), evalArg(1), evalArg(2));
        }
        if (text_ == "quotient") {
            requireArity(text_, children_, 2);
            return builtins::evaluateQuotient(evalArg(0), evalArg(1));
        }
        if (text_ == "rem") {
            requireArity(text_, children_, 2);
            return builtins::evaluateRemainder(evalArg(0), evalArg(1));
        }
        if (text_ == "piecewise_undefined") {
            requireArity(text_, children_, 0);
            throw std::runtime_error(builtins::kPiecewiseUndefinedMessage);
        }
        // Rate law functions: Sat/MM/Hill/Arrhenius/FunctionProduct
        // Sat(Vmax, Km, S) -> Vmax * S / (Km + S)
        if (text_ == "Sat" || text_ == "sat") {
            requireArity(text_, children_, 3);
            return builtins::evaluateSaturation(evalArg(0), evalArg(1), evalArg(2));
        }
        // MM(kcat, Km, St, Et) -> self-consistent Michaelis-Menten (BNG2 parity)
        if (text_ == "MM" || text_ == "mm") {
            if (children_.size() == 4) {
                return builtins::evaluateMichaelisMenten4(
                    evalArg(0), evalArg(1), evalArg(2), evalArg(3));
            }
            // Fallback for 3-arg form (legacy): Vmax * S / (Km + S)
            requireArity(text_, children_, 3);
            return builtins::evaluateSaturation(evalArg(0), evalArg(1), evalArg(2));
        }
        // Hill(Vmax, Kh, n, S) -> Vmax * S^n / (Kh^n + S^n)
        if (text_ == "Hill" || text_ == "hill") {
            requireArity(text_, children_, 4);
            const double Vmax = evalArg(0);
            const double Kh = evalArg(1);
            const double n = evalArg(2);
            const double S = evalArg(3);
            return builtins::evaluateHillRate(Vmax, Kh, n, S);
        }
        // Arrhenius(phi, Ea0) -> exp(-Ea0) in dimensionless RT units (dG = 0)
        if (text_ == "Arrhenius" || text_ == "arrhenius") {
            requireArity(text_, children_, 2);
            const double phi = evalArg(0);
            const double Ea = evalArg(1);
            if (std::isnan(phi)) return phi;
            return std::exp(-Ea);
        }
        // FunctionProduct(v1, v2) -> v1 * v2
        if (text_ == "FunctionProduct" || text_ == "functionproduct") {
            requireArity(text_, children_, 2);
            return evalArg(0) * evalArg(1);
        }
        // TFUN(indexValue, tfunName) -> piecewise-linear interpolation
        // If only 1 arg: TFUN(tfunName) uses current time t as index
        if (text_ == "TFUN" || text_ == "tfun") {
            if (children_.empty()) throw std::runtime_error("Function 'TFUN' expects at least 1 argument");
            if (children_.size() == 1) {
                // TFUN(tfunName) - interpolate at current time
                std::string tfunKey = "__tfun_" + children_[0].name() + "__";
                try { return resolveIdentifier(tfunKey); } catch (...) {}
                return evalArg(0);
            }
            // TFUN(indexValue, tfunName) - indexValue is the lookup key
            // The resolver should handle __tfun_NAME_AT_value__ or we pass through
            double indexVal = evalArg(0);
            // Try to resolve via special key that the ODE integrator sets up
            if (children_[1].kind() == ExpressionKind::Identifier) {
                std::ostringstream valStr;
                valStr << std::scientific << std::setprecision(17) << indexVal;
                std::string tfunKey = "__tfun_" + children_[1].name() + "_AT_" + valStr.str() + "__";
                try { return resolveIdentifier(tfunKey); } catch (...) {}
                
                std::string fallbackKey = "__tfun_" + children_[1].name() + "__";
                try { return resolveIdentifier(fallbackKey); } catch (...) {}
            }
            return indexVal;
        }
        // Constants
        if (text_ == "_pi" || text_ == "_PI") { requireArity(text_, children_, 0); return M_PI; }
        if (text_ == "_e") { requireArity(text_, children_, 0); return M_E; }

        // Names this platform deliberately does not accept as built-ins must
        // not silently reach the user-function resolver, where they either
        // throw a generic "unknown function" or, worse, bind to a same-named
        // model function. `log` is the motivating case: BNG2 has no bare
        // `log`, and ExprTk's `log` is natural, so admitting it meant a model
        // written expecting base 10 silently got base e.
        if (const std::string hint = builtins::rejectionHint(text_); !hint.empty()) {
            throw std::runtime_error("Unsupported function '" + text_ + "': " + hint);
        }

        // Try resolving as user-defined function (zero-arg call like myFunc())
        if (resolveFunction) {
            std::vector<double> values;
            values.reserve(children_.size());
            for (const auto& child : children_)
                values.push_back(child.evaluateWithFunctions(
                    resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed));
            return resolveFunction(text_, values);
        }
        if (children_.empty()) return resolveIdentifier(text_);
        throw std::runtime_error("Unsupported function '" + text_ + "'");
    }
    case ExpressionKind::ObservableRef:
        // The parser represents named user-function calls with this same node
        // when their name is not a built-in token. Resolve declared functions
        // with their arguments, but keep BNG2 observable references name-only.
        if (resolveFunction && isUserFunction && isUserFunction(text_)) {
            std::vector<double> values;
            values.reserve(children_.size());
            for (const auto& child : children_) {
                values.push_back(child.evaluateWithFunctions(
                    resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed));
            }
            return resolveFunction(text_, values);
        }
        if (!children_.empty() &&
            !(children_.size() == 1 && children_[0].kind() == ExpressionKind::Identifier)) {
            throw std::runtime_error(
                "Unsupported function '" + text_ + "' called with " +
                std::to_string(children_.size()) + " argument(s)");
        }
        return resolveIdentifier(text_);
    case ExpressionKind::TableFunction: {
        if (children_.size() != 1) {
            throw std::runtime_error("TFUN expression must have one counter expression");
        }
        const double counter = children_.front().evaluateWithFunctions(
            resolveIdentifier, t, resolveFunction, isUserFunction, evaluateDelayed);
        if (!tableFilePath_.empty()) {
            std::ostringstream value;
            value << std::scientific << std::setprecision(17) << counter;
            return resolveIdentifier("__tfun_" + tableFileKey() + "_AT_" + value.str() + "__");
        }
        return interpolateTable(tableXValues_, tableYValues_, tableMethod_, counter);
    }
    }

    throw std::runtime_error("Unsupported expression kind");
}

double Expression::evaluateLocal(const std::function<double(const std::string&)>& resolveIdentifier,
                                  const std::unordered_map<std::string, double>& localContext,
                                  double t) const {
    auto localResolver = [&](const std::string& name) -> double {
        auto it = localContext.find(name);
        if (it != localContext.end()) return it->second;
        return resolveIdentifier(name);
    };
    return evaluate(localResolver, t);
}

bool Expression::checkLocalDependency(const std::set<std::string>& localNames) const {
    auto deps = getDependencies();
    for (const auto& dep : deps) {
        if (localNames.count(dep) > 0) return true;
    }
    return false;
}

std::set<std::string> Expression::getDependencies() const {
    std::set<std::string> deps;
    if ((kind_ == ExpressionKind::Identifier ||
         kind_ == ExpressionKind::ObservableRef) &&
        text_ != "time" && text_ != "t") {
        deps.insert(text_);
    }
    for (const auto& child : children_) {
        const auto childDeps = child.getDependencies();
        deps.insert(childDeps.begin(), childDeps.end());
    }
    return deps;
}

std::string Expression::toString() const {
    return renderExpression(false);
}

std::string Expression::toBnglString() const {
    return renderExpression(true);
}

namespace {

void appendRenderedDouble(std::string& out, double value) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", value);
    if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
        out.append(buf, static_cast<std::size_t>(n));
        return;
    }
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    out.append(oss.str());
}

void appendExpressionRendered(std::string& out,
                              const Expression& expr,
                              bool canonicalFunctionNames) {
    const auto appendJoined = [&](const std::vector<Expression>& args) {
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i > 0) {
                out.append(", ", 2);
            }
            appendExpressionRendered(out, args[i], canonicalFunctionNames);
        }
    };
    switch (expr.kind()) {
    case ExpressionKind::Number:
        appendRenderedDouble(out, expr.numberValue());
        return;
    case ExpressionKind::Identifier:
        out.append(expr.name());
        return;
    case ExpressionKind::Unary: {
        out.append(expr.name());
        const Expression& child = expr.args().front();
        const bool wrap = child.kind() == ExpressionKind::Unary ||
            (child.kind() == ExpressionKind::Number &&
             (child.numberValue() < 0.0 || std::signbit(child.numberValue())));
        if (wrap) out.push_back('(');
        appendExpressionRendered(out, child, canonicalFunctionNames);
        if (wrap) out.push_back(')');
        return;
    }
    case ExpressionKind::Binary: {
        out.push_back('(');
        const Expression& lhs = expr.args()[0];
        const auto& op = expr.name();
        const bool wrapLhs = (op == "^" || op == "**") &&
            (lhs.kind() == ExpressionKind::Unary ||
             (lhs.kind() == ExpressionKind::Number &&
              (lhs.numberValue() < 0.0 || std::signbit(lhs.numberValue()))));
        if (wrapLhs) out.push_back('(');
        appendExpressionRendered(out, lhs, canonicalFunctionNames);
        if (wrapLhs) out.push_back(')');
        out.push_back(' ');
        out.append(op);
        out.push_back(' ');
        appendExpressionRendered(out, expr.args()[1], canonicalFunctionNames);
        out.push_back(')');
        return;
    }
    case ExpressionKind::Function: {
        const char* canonical =
            canonicalFunctionNames ? canonicalBnglFunctionName(expr.name()) : nullptr;
        if (canonical != nullptr) {
            out.append(canonical);
        } else {
            out.append(expr.name());
        }
        out.push_back('(');
        appendJoined(expr.args());
        out.push_back(')');
        return;
    }
    case ExpressionKind::ObservableRef:
        out.append(expr.name());
        out.push_back('(');
        appendJoined(expr.args());
        out.push_back(')');
        return;
    case ExpressionKind::TableFunction: {
        out.append("tfun(", 5);
        const auto& filePath = expr.tableFilePath();
        if (!filePath.empty()) {
            const char quote = (filePath.find('\'') == std::string::npos) ? '\'' : '"';
            out.push_back(quote);
            out.append(filePath);
            out.push_back(quote);
        } else {
            const auto writeValues = [&](const std::vector<double>& values) {
                out.push_back('[');
                for (std::size_t i = 0; i < values.size(); ++i) {
                    if (i > 0) out.append(", ", 2);
                    appendRenderedDouble(out, values[i]);
                }
                out.push_back(']');
            };
            writeValues(expr.tableXValues());
            out.append(", ", 2);
            writeValues(expr.tableYValues());
        }
        if (!expr.args().empty()) {
            out.append(", ", 2);
            appendExpressionRendered(out, expr.args().front(), canonicalFunctionNames);
        }
        if (expr.tableMethod() != "linear") {
            out.append(", method=>\"", 11);
            out.append(expr.tableMethod());
            out.push_back('"');
        }
        out.push_back(')');
        return;
    }
    }
}

} // namespace

std::string Expression::renderExpression(bool canonicalFunctionNames) const {
    if (kind_ == ExpressionKind::Identifier) {
        return text_;
    }
    std::string out;
    out.reserve(kind_ == ExpressionKind::Number ? 24 : 48);
    appendExpressionRendered(out, *this, canonicalFunctionNames);
    return out;
}

Expression partialEvaluate(const Expression& expression,
                           const FunctionExpander& expandFunction) {
    PartialEvalState state;
    bool folded = false;
    return partialEvaluateImpl(expression, expandFunction, state, 0, folded);
}

Expression partialEvaluate(const Expression& expression,
                           const std::vector<Function>& functions) {
    const FunctionExpander expandFunction = [&functions](
        const std::string& name,
        const std::vector<Expression>& arguments) -> std::optional<Expression> {
        const auto function = std::find_if(
            functions.begin(), functions.end(), [&](const auto& candidate) {
                return candidate.getName() == name &&
                       candidate.getArgs().size() == arguments.size();
            });
        if (function == functions.end()) return std::nullopt;

        std::unordered_map<std::string, Expression> substitutions;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            substitutions.emplace(function->getArgs()[i], arguments[i]);
        }
        return substituteIdentifiers(function->getExpression(), substitutions);
    };
    return partialEvaluate(expression, expandFunction);
}

} // namespace bng::ast
