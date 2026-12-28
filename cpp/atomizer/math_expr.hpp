#pragma once

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace bng::atomizer {

struct MathExpr;
using MathExprPtr = std::shared_ptr<const MathExpr>;

enum class UnaryOpKind { Plus, Minus, Not };
enum class BinOpKind { Add, Sub, Mul, Div, Pow, Mod };
enum class CmpOpKind { Lt, Le, Gt, Ge, Eq, Ne };
enum class BoolOpKind { And, Or };

struct NumberExpr {
    double value = 0.0;
    std::string raw;
    bool is_int = false;
};

struct SymbolExpr {
    std::string name;
};

struct UnaryOpExpr {
    UnaryOpKind op = UnaryOpKind::Minus;
    MathExprPtr operand;
};

struct BinOpExpr {
    BinOpKind op = BinOpKind::Add;
    MathExprPtr left;
    MathExprPtr right;
};

struct CompareExpr {
    std::vector<CmpOpKind> ops;
    std::vector<MathExprPtr> operands; // size == ops.size() + 1
};

struct BoolOpExpr {
    BoolOpKind op = BoolOpKind::And;
    std::vector<MathExprPtr> values;
};

struct CallExpr {
    std::string func;
    std::vector<MathExprPtr> args;
};

struct IfExpr {
    MathExprPtr test;
    MathExprPtr body;
    MathExprPtr orelse;
};

using MathExprVariant = std::variant<
    NumberExpr,
    SymbolExpr,
    UnaryOpExpr,
    BinOpExpr,
    CompareExpr,
    BoolOpExpr,
    CallExpr,
    IfExpr
>;

struct MathExpr {
    MathExprVariant node;
};

// Constructors
MathExprPtr make_number(double value, std::string raw = {}, bool is_int = false);
MathExprPtr make_symbol(std::string name);
MathExprPtr make_unary(UnaryOpKind op, MathExprPtr operand);
MathExprPtr make_binop(BinOpKind op, MathExprPtr left, MathExprPtr right);
MathExprPtr make_compare(std::vector<CmpOpKind> ops, std::vector<MathExprPtr> operands);
MathExprPtr make_boolop(BoolOpKind op, std::vector<MathExprPtr> values);
MathExprPtr make_call(std::string func, std::vector<MathExprPtr> args);
MathExprPtr make_if_expr(MathExprPtr test, MathExprPtr body, MathExprPtr orelse);

// Parse an infix math expression (accepts both `^` and `**`, `and`/`&&`, `or`/`||`, `not`/`!`,
// as well as function calls `if(...)`, `and(...)`, `or(...)`, `not(...)`).
MathExprPtr parse_math_expr(std::string_view input, std::string* error_out = nullptr);

struct UnparseOptions {
    bool caret_power = true;      // emit `^` instead of `**`
    bool unwrap_bng_prefix = true; // unwrap `bng_if`, `bng_and`, `bng_or`, `bng_not`
    bool c_logical_ops = false;   // emit `&&` / `||` / `!` instead of `and` / `or` / `not`
    bool normalize_numbers = true; // format numbers via IEEE-754 double (matching Python ast.unparse)
};

std::string unparse_math_expr(const MathExprPtr& expr, const UnparseOptions& opts = {});

// AST utilities
MathExprPtr clone_expr(const MathExprPtr& expr);
bool expr_equal(const MathExprPtr& a, const MathExprPtr& b);
void collect_symbols(const MathExprPtr& expr, std::set<std::string>& out);
std::set<std::string> collect_symbols(const MathExprPtr& expr);

MathExprPtr substitute_symbols(const MathExprPtr& expr,
                               const std::unordered_map<std::string, MathExprPtr>& replacements);

MathExprPtr transform_expr(
    const MathExprPtr& expr,
    const std::function<MathExprPtr(const MathExprPtr&)>& fn);

} // namespace bng::atomizer
