#include "atomizer/math_expr.hpp"

#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>

namespace bng::atomizer {

MathExprPtr make_number(double value, std::string raw, bool is_int) {
    if (raw.empty()) {
        if (!std::isfinite(value)) {
            raw = std::isnan(value) ? "nan" : (value > 0 ? "inf" : "-inf");
        } else if (value == 0.0) {
            raw = "0";
            is_int = true;
        } else if (std::trunc(value) == value && std::abs(value) < 1e15) {
            char buf[32];
            auto r = std::to_chars(buf, buf + sizeof(buf), static_cast<long long>(value));
            raw.assign(buf, r.ptr);
            is_int = true;
        } else {
            char buf[64];
            auto r = bng::atomizer::double_to_chars_general(buf, buf + sizeof(buf), value);
            raw.assign(buf, r.ptr);
        }
    }
    return std::make_shared<MathExpr>(MathExpr{NumberExpr{value, std::move(raw), is_int}});
}

MathExprPtr make_symbol(std::string name) {
    return std::make_shared<MathExpr>(MathExpr{SymbolExpr{std::move(name)}});
}

MathExprPtr make_unary(UnaryOpKind op, MathExprPtr operand) {
    return std::make_shared<MathExpr>(MathExpr{UnaryOpExpr{op, std::move(operand)}});
}

MathExprPtr make_binop(BinOpKind op, MathExprPtr left, MathExprPtr right) {
    return std::make_shared<MathExpr>(MathExpr{BinOpExpr{op, std::move(left), std::move(right)}});
}

MathExprPtr make_compare(std::vector<CmpOpKind> ops, std::vector<MathExprPtr> operands) {
    return std::make_shared<MathExpr>(MathExpr{CompareExpr{std::move(ops), std::move(operands)}});
}

MathExprPtr make_boolop(BoolOpKind op, std::vector<MathExprPtr> values) {
    return std::make_shared<MathExpr>(MathExpr{BoolOpExpr{op, std::move(values)}});
}

MathExprPtr make_call(std::string func, std::vector<MathExprPtr> args) {
    return std::make_shared<MathExpr>(MathExpr{CallExpr{std::move(func), std::move(args)}});
}

MathExprPtr make_if_expr(MathExprPtr test, MathExprPtr body, MathExprPtr orelse) {
    return std::make_shared<MathExpr>(
        MathExpr{IfExpr{std::move(test), std::move(body), std::move(orelse)}});
}

namespace {

enum class TokKind {
    End,
    Number,
    Ident,
    LParen,
    RParen,
    Comma,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Power,
    Bang,
    AndAnd,
    OrOr,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
};

struct Token {
    TokKind kind = TokKind::End;
    std::string text;
    bool is_int = false;
};

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_ident_cont(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool tokenize(std::string_view input, std::vector<Token>& out, std::string& error) {
    out.clear();
    std::size_t i = 0;
    const std::size_t n = input.size();
    while (i < n) {
        char c = input[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
            ++i;
            continue;
        }
        if (is_digit(c) || (c == '.' && i + 1 < n && is_digit(input[i + 1]))) {
            std::size_t start = i;
            bool has_dot = false;
            bool has_exp = false;
            while (i < n && is_digit(input[i])) ++i;
            if (i < n && input[i] == '.') {
                has_dot = true;
                ++i;
                while (i < n && is_digit(input[i])) ++i;
            }
            if (i < n && (input[i] == 'e' || input[i] == 'E')) {
                std::size_t exp_pos = i + 1;
                if (exp_pos < n && (input[exp_pos] == '+' || input[exp_pos] == '-')) {
                    ++exp_pos;
                }
                if (exp_pos < n && is_digit(input[exp_pos])) {
                    has_exp = true;
                    i = exp_pos;
                    while (i < n && is_digit(input[i])) ++i;
                }
            }
            out.push_back(Token{TokKind::Number, std::string(input.substr(start, i - start)), !has_dot && !has_exp});
            continue;
        }
        if (is_ident_start(c)) {
            std::size_t start = i;
            ++i;
            while (i < n && is_ident_cont(input[i])) ++i;
            out.push_back(Token{TokKind::Ident, std::string(input.substr(start, i - start)), false});
            continue;
        }
        switch (c) {
            case '(': out.push_back({TokKind::LParen, "(", false}); ++i; break;
            case ')': out.push_back({TokKind::RParen, ")", false}); ++i; break;
            case ',': out.push_back({TokKind::Comma, ",", false}); ++i; break;
            case '+': out.push_back({TokKind::Plus, "+", false}); ++i; break;
            case '-': out.push_back({TokKind::Minus, "-", false}); ++i; break;
            case '/': out.push_back({TokKind::Slash, "/", false}); ++i; break;
            case '%': out.push_back({TokKind::Percent, "%", false}); ++i; break;
            case '^': out.push_back({TokKind::Power, "^", false}); ++i; break;
            case '*':
                if (i + 1 < n && input[i + 1] == '*') {
                    out.push_back({TokKind::Power, "**", false});
                    i += 2;
                } else {
                    out.push_back({TokKind::Star, "*", false});
                    ++i;
                }
                break;
            case '<':
                if (i + 1 < n && input[i + 1] == '=') {
                    out.push_back({TokKind::Le, "<=", false});
                    i += 2;
                } else {
                    out.push_back({TokKind::Lt, "<", false});
                    ++i;
                }
                break;
            case '>':
                if (i + 1 < n && input[i + 1] == '=') {
                    out.push_back({TokKind::Ge, ">=", false});
                    i += 2;
                } else {
                    out.push_back({TokKind::Gt, ">", false});
                    ++i;
                }
                break;
            case '=':
                if (i + 1 < n && input[i + 1] == '=') {
                    out.push_back({TokKind::EqEq, "==", false});
                    i += 2;
                } else {
                    error = "Unexpected '=' (expected '==')";
                    return false;
                }
                break;
            case '!':
                if (i + 1 < n && input[i + 1] == '=') {
                    out.push_back({TokKind::BangEq, "!=", false});
                    i += 2;
                } else {
                    out.push_back({TokKind::Bang, "!", false});
                    ++i;
                }
                break;
            case '&':
                if (i + 1 < n && input[i + 1] == '&') {
                    out.push_back({TokKind::AndAnd, "&&", false});
                    i += 2;
                } else {
                    error = "Unexpected '&' (expected '&&')";
                    return false;
                }
                break;
            case '|':
                if (i + 1 < n && input[i + 1] == '|') {
                    out.push_back({TokKind::OrOr, "||", false});
                    i += 2;
                } else {
                    error = "Unexpected '|' (expected '||')";
                    return false;
                }
                break;
            default:
                error = std::string("Unexpected character '") + c + "' in math expression";
                return false;
        }
    }
    out.push_back({TokKind::End, "", false});
    return true;
}

class Parser {
public:
    explicit Parser(const std::vector<Token>& tokens) : tokens_(tokens) {}

    MathExprPtr parse(std::string& error) {
        try {
            auto expr = parse_if_expr();
            if (peek().kind != TokKind::End) {
                error = "Unexpected trailing token '" + peek().text + "'";
                return nullptr;
            }
            return expr;
        } catch (const std::runtime_error& ex) {
            error = ex.what();
            return nullptr;
        }
    }

private:
    const std::vector<Token>& tokens_;
    std::size_t pos_ = 0;

    const Token& peek(std::size_t offset = 0) const noexcept {
        if (pos_ + offset >= tokens_.size()) return tokens_.back();
        return tokens_[pos_ + offset];
    }

    const Token& advance() noexcept {
        const Token& cur = peek();
        if (pos_ + 1 < tokens_.size()) ++pos_;
        return cur;
    }

    bool is_kw(std::string_view kw, std::size_t offset = 0) const noexcept {
        const Token& t = peek(offset);
        if (t.kind != TokKind::Ident || t.text != kw) return false;
        // When followed by '(', `if(...)`, `and(...)`, `or(...)`, `not(...)` are function calls
        return peek(offset + 1).kind != TokKind::LParen;
    }

    MathExprPtr parse_if_expr() {
        auto body = parse_or();
        if (is_kw("if")) {
            advance();
            auto test = parse_or();
            if (!is_kw("else")) {
                throw std::runtime_error("Expected 'else' in conditional expression");
            }
            advance();
            auto orelse = parse_if_expr();
            return make_if_expr(std::move(test), std::move(body), std::move(orelse));
        }
        return body;
    }

    MathExprPtr parse_or() {
        auto first = parse_and();
        std::vector<MathExprPtr> values;
        while (peek().kind == TokKind::OrOr || is_kw("or")) {
            advance();
            if (values.empty()) values.push_back(std::move(first));
            values.push_back(parse_and());
        }
        if (values.empty()) return first;
        return make_boolop(BoolOpKind::Or, std::move(values));
    }

    MathExprPtr parse_and() {
        auto first = parse_not();
        std::vector<MathExprPtr> values;
        while (peek().kind == TokKind::AndAnd || is_kw("and")) {
            advance();
            if (values.empty()) values.push_back(std::move(first));
            values.push_back(parse_not());
        }
        if (values.empty()) return first;
        return make_boolop(BoolOpKind::And, std::move(values));
    }

    MathExprPtr parse_not() {
        if (peek().kind == TokKind::Bang || is_kw("not")) {
            advance();
            return make_unary(UnaryOpKind::Not, parse_not());
        }
        return parse_compare();
    }

    std::optional<CmpOpKind> peek_cmp_op() const noexcept {
        switch (peek().kind) {
            case TokKind::Lt: return CmpOpKind::Lt;
            case TokKind::Le: return CmpOpKind::Le;
            case TokKind::Gt: return CmpOpKind::Gt;
            case TokKind::Ge: return CmpOpKind::Ge;
            case TokKind::EqEq: return CmpOpKind::Eq;
            case TokKind::BangEq: return CmpOpKind::Ne;
            default: return std::nullopt;
        }
    }

    MathExprPtr parse_compare() {
        auto first = parse_add();
        std::vector<CmpOpKind> ops;
        std::vector<MathExprPtr> operands;
        while (auto op = peek_cmp_op()) {
            advance();
            if (operands.empty()) operands.push_back(std::move(first));
            ops.push_back(*op);
            operands.push_back(parse_add());
        }
        if (ops.empty()) return first;
        return make_compare(std::move(ops), std::move(operands));
    }

    MathExprPtr parse_add() {
        auto left = parse_mul();
        while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            TokKind k = advance().kind;
            auto right = parse_mul();
            left = make_binop(k == TokKind::Plus ? BinOpKind::Add : BinOpKind::Sub,
                              std::move(left), std::move(right));
        }
        return left;
    }

    MathExprPtr parse_mul() {
        auto left = parse_unary();
        while (peek().kind == TokKind::Star ||
               peek().kind == TokKind::Slash ||
               peek().kind == TokKind::Percent) {
            TokKind k = advance().kind;
            auto right = parse_unary();
            BinOpKind op = BinOpKind::Mul;
            if (k == TokKind::Slash) op = BinOpKind::Div;
            else if (k == TokKind::Percent) op = BinOpKind::Mod;
            left = make_binop(op, std::move(left), std::move(right));
        }
        return left;
    }

    MathExprPtr parse_unary() {
        if (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            TokKind k = advance().kind;
            return make_unary(k == TokKind::Plus ? UnaryOpKind::Plus : UnaryOpKind::Minus,
                              parse_unary());
        }
        return parse_power();
    }

    MathExprPtr parse_power() {
        auto base = parse_primary();
        if (peek().kind == TokKind::Power) {
            advance();
            auto exp = parse_unary();
            return make_binop(BinOpKind::Pow, std::move(base), std::move(exp));
        }
        return base;
    }

    MathExprPtr parse_primary() {
        const Token& t = peek();
        if (t.kind == TokKind::Number) {
            std::string raw = t.text;
            bool is_int = t.is_int;
            advance();
            char* endptr = nullptr;
            double val = std::strtod(raw.c_str(), &endptr);
            return make_number(val, std::move(raw), is_int);
        }
        if (t.kind == TokKind::Ident) {
            if (is_kw("else")) {
                throw std::runtime_error("Unexpected 'else' keyword");
            }
            std::string name = t.text;
            advance();
            if (peek().kind == TokKind::LParen) {
                advance(); // '('
                std::vector<MathExprPtr> args;
                if (peek().kind != TokKind::RParen) {
                    while (true) {
                        args.push_back(parse_if_expr());
                        if (peek().kind == TokKind::Comma) {
                            advance();
                            continue;
                        }
                        break;
                    }
                }
                if (peek().kind != TokKind::RParen) {
                    throw std::runtime_error("Expected ')' in call to '" + name + "'");
                }
                advance();
                return make_call(std::move(name), std::move(args));
            }
            return make_symbol(std::move(name));
        }
        if (t.kind == TokKind::LParen) {
            advance();
            auto inner = parse_if_expr();
            if (peek().kind != TokKind::RParen) {
                throw std::runtime_error("Expected ')'");
            }
            advance();
            return inner;
        }
        throw std::runtime_error("Expected expression, got '" + t.text + "'");
    }
};

constexpr int PREC_TEST = 1;
constexpr int PREC_OR = 2;
constexpr int PREC_AND = 3;
constexpr int PREC_NOT = 4;
constexpr int PREC_CMP = 5;
constexpr int PREC_ARITH = 6;
constexpr int PREC_TERM = 7;
constexpr int PREC_FACTOR = 8;
constexpr int PREC_POWER = 9;
constexpr int PREC_ATOM = 10;

int expr_precedence(const MathExpr& e) noexcept {
    return std::visit([](const auto& n) -> int {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, NumberExpr> ||
                      std::is_same_v<T, SymbolExpr> ||
                      std::is_same_v<T, CallExpr>) {
            return PREC_ATOM;
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            return n.op == UnaryOpKind::Not ? PREC_NOT : PREC_FACTOR;
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            switch (n.op) {
                case BinOpKind::Add:
                case BinOpKind::Sub:
                    return PREC_ARITH;
                case BinOpKind::Mul:
                case BinOpKind::Div:
                case BinOpKind::Mod:
                    return PREC_TERM;
                case BinOpKind::Pow:
                    return PREC_POWER;
            }
            return PREC_ATOM;
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            return PREC_CMP;
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            return n.op == BoolOpKind::Or ? PREC_OR : PREC_AND;
        } else {
            return PREC_TEST;
        }
    }, e.node);
}

std::string unwrap_func_name(std::string_view name, bool unwrap) {
    if (unwrap && name.size() > 4 && name.compare(0, 4, "bng_") == 0) {
        std::string_view tail = name.substr(4);
        if (tail == "if" || tail == "and" || tail == "or" || tail == "not") {
            return std::string(tail);
        }
    }
    return std::string(name);
}

std::string format_python_float(double value) {
    if (std::isnan(value)) return "(1e309-1e309)";
    if (std::isinf(value)) return value > 0.0 ? "1e309" : "-1e309";
    if (value == 0.0) return std::signbit(value) ? "-0.0" : "0.0";

    char buf[64];
    auto r = bng::atomizer::double_to_chars_scientific(buf, buf + sizeof(buf), value);
    std::string_view sci(buf, static_cast<std::size_t>(r.ptr - buf));

    bool negative = false;
    if (!sci.empty() && sci.front() == '-') {
        negative = true;
        sci.remove_prefix(1);
    }
    std::size_t epos = sci.find('e');
    if (epos == std::string_view::npos) {
        return std::string(buf, r.ptr);
    }
    std::string_view mant = sci.substr(0, epos);
    std::string_view exp_sv = sci.substr(epos + 1);
    if (!exp_sv.empty() && exp_sv.front() == '+') {
        exp_sv.remove_prefix(1);
    }
    int exp10 = 0;
    std::from_chars(exp_sv.data(), exp_sv.data() + exp_sv.size(), exp10);

    std::string digits;
    digits.reserve(mant.size());
    for (char c : mant) {
        if (c != '.') digits.push_back(c);
    }
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }

    std::string out;
    if (negative) out.push_back('-');

    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 < 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-exp10 - 1), '0');
            out += digits;
        } else {
            std::size_t int_digits = static_cast<std::size_t>(exp10 + 1);
            if (digits.size() <= int_digits) {
                out += digits;
                out.append(int_digits - digits.size(), '0');
                out += ".0";
            } else {
                out.append(digits.data(), int_digits);
                out.push_back('.');
                out.append(digits.data() + int_digits, digits.size() - int_digits);
            }
        }
    } else {
        out.push_back(digits[0]);
        if (digits.size() > 1) {
            out.push_back('.');
            out.append(digits.data() + 1, digits.size() - 1);
        }
        out.push_back('e');
        out.push_back(exp10 >= 0 ? '+' : '-');
        int abs_exp = exp10 >= 0 ? exp10 : -exp10;
        if (abs_exp < 10) out.push_back('0');
        out += std::to_string(abs_exp);
    }
    return out;
}

std::string format_number_for_unparse(const NumberExpr& n, bool normalize) {
    if (!normalize) {
        return n.raw;
    }
    if (n.is_int) {
        if (!n.raw.empty()) {
            bool all_digits = true;
            for (char c : n.raw) {
                if (c < '0' || c > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits && n.raw.size() > 1 && n.raw[0] == '0') {
                std::size_t first_nz = n.raw.find_first_not_of('0');
                return first_nz == std::string::npos ? std::string("0") : n.raw.substr(first_nz);
            }
            return n.raw;
        }
        if (std::isfinite(n.value) && std::trunc(n.value) == n.value && std::abs(n.value) < 1e15) {
            char buf[32];
            auto r = std::to_chars(buf, buf + sizeof(buf), static_cast<long long>(n.value));
            return std::string(buf, r.ptr);
        }
    }
    return format_python_float(n.value);
}

void unparse_impl(const MathExprPtr& expr, int min_prec, const UnparseOptions& opts, std::string& out) {
    if (!expr) return;
    int prec = expr_precedence(*expr);
    bool need_parens = prec < min_prec;
    if (need_parens) out.push_back('(');

    std::visit([&](const auto& n) {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, NumberExpr>) {
            out += format_number_for_unparse(n, opts.normalize_numbers);
        } else if constexpr (std::is_same_v<T, SymbolExpr>) {
            out += n.name;
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            const int unary_child_prec =
                opts.caret_power ? (PREC_POWER + 1) : (PREC_FACTOR + 1);
            switch (n.op) {
                case UnaryOpKind::Plus:
                    out.push_back('+');
                    unparse_impl(n.operand, unary_child_prec, opts, out);
                    break;
                case UnaryOpKind::Minus:
                    out.push_back('-');
                    unparse_impl(n.operand, unary_child_prec, opts, out);
                    break;
                case UnaryOpKind::Not:
                    out += opts.c_logical_ops ? "!" : "not ";
                    unparse_impl(n.operand, PREC_NOT, opts, out);
                    break;
            }
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            if (n.op == BinOpKind::Pow) {
                unparse_impl(n.left, PREC_POWER + 1, opts, out);
                out += opts.caret_power ? " ^ " : " ** ";
                unparse_impl(n.right, PREC_POWER, opts, out);
            } else if (n.op == BinOpKind::Add || n.op == BinOpKind::Sub) {
                unparse_impl(n.left, PREC_ARITH, opts, out);
                out += (n.op == BinOpKind::Add ? " + " : " - ");
                unparse_impl(n.right, PREC_ARITH + 1, opts, out);
            } else {
                unparse_impl(n.left, PREC_TERM, opts, out);
                if (n.op == BinOpKind::Mul) out += " * ";
                else if (n.op == BinOpKind::Div) out += " / ";
                else out += " % ";
                unparse_impl(n.right, PREC_TERM + 1, opts, out);
            }
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            for (std::size_t i = 0; i < n.operands.size(); ++i) {
                if (i > 0) {
                    switch (n.ops[i - 1]) {
                        case CmpOpKind::Lt: out += " < "; break;
                        case CmpOpKind::Le: out += " <= "; break;
                        case CmpOpKind::Gt: out += " > "; break;
                        case CmpOpKind::Ge: out += " >= "; break;
                        case CmpOpKind::Eq: out += " == "; break;
                        case CmpOpKind::Ne: out += " != "; break;
                    }
                }
                unparse_impl(n.operands[i], PREC_CMP + 1, opts, out);
            }
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            int sub_prec = (n.op == BoolOpKind::Or ? PREC_OR : PREC_AND) + 1;
            const char* sep = n.op == BoolOpKind::Or
                ? (opts.c_logical_ops ? " || " : " or ")
                : (opts.c_logical_ops ? " && " : " and ");
            for (std::size_t i = 0; i < n.values.size(); ++i) {
                if (i > 0) out += sep;
                unparse_impl(n.values[i], sub_prec, opts, out);
            }
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            out += unwrap_func_name(n.func, opts.unwrap_bng_prefix);
            out.push_back('(');
            for (std::size_t i = 0; i < n.args.size(); ++i) {
                if (i > 0) out += ", ";
                unparse_impl(n.args[i], 0, opts, out);
            }
            out.push_back(')');
        } else if constexpr (std::is_same_v<T, IfExpr>) {
            unparse_impl(n.body, PREC_TEST + 1, opts, out);
            out += " if ";
            unparse_impl(n.test, PREC_TEST + 1, opts, out);
            out += " else ";
            unparse_impl(n.orelse, PREC_TEST, opts, out);
        }
    }, expr->node);

    if (need_parens) out.push_back(')');
}

} // namespace

MathExprPtr parse_math_expr(std::string_view input, std::string* error_out) {
    std::vector<Token> tokens;
    std::string err;
    if (!tokenize(input, tokens, err)) {
        if (error_out) *error_out = err;
        return nullptr;
    }
    Parser parser(tokens);
    auto res = parser.parse(err);
    if (!res && error_out) {
        *error_out = err;
    }
    return res;
}

std::string unparse_math_expr(const MathExprPtr& expr, const UnparseOptions& opts) {
    if (!expr) return {};
    std::string out;
    unparse_impl(expr, 0, opts, out);
    return out;
}

MathExprPtr clone_expr(const MathExprPtr& expr) {
    if (!expr) return nullptr;
    return std::visit([](const auto& n) -> MathExprPtr {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, NumberExpr> || std::is_same_v<T, SymbolExpr>) {
            return std::make_shared<MathExpr>(MathExpr{n});
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            return make_unary(n.op, clone_expr(n.operand));
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            return make_binop(n.op, clone_expr(n.left), clone_expr(n.right));
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            std::vector<MathExprPtr> ops;
            ops.reserve(n.operands.size());
            for (const auto& o : n.operands) ops.push_back(clone_expr(o));
            return make_compare(n.ops, std::move(ops));
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            std::vector<MathExprPtr> vals;
            vals.reserve(n.values.size());
            for (const auto& v : n.values) vals.push_back(clone_expr(v));
            return make_boolop(n.op, std::move(vals));
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            std::vector<MathExprPtr> args;
            args.reserve(n.args.size());
            for (const auto& a : n.args) args.push_back(clone_expr(a));
            return make_call(n.func, std::move(args));
        } else {
            return make_if_expr(clone_expr(n.test), clone_expr(n.body), clone_expr(n.orelse));
        }
    }, expr->node);
}

bool expr_equal(const MathExprPtr& a, const MathExprPtr& b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->node.index() != b->node.index()) return false;
    return std::visit([&](const auto& na) -> bool {
        using T = std::decay_t<decltype(na)>;
        const auto& nb = std::get<T>(b->node);
        if constexpr (std::is_same_v<T, NumberExpr>) {
            return na.raw == nb.raw && na.is_int == nb.is_int &&
                   ((std::isnan(na.value) && std::isnan(nb.value)) || na.value == nb.value);
        } else if constexpr (std::is_same_v<T, SymbolExpr>) {
            return na.name == nb.name;
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            return na.op == nb.op && expr_equal(na.operand, nb.operand);
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            return na.op == nb.op && expr_equal(na.left, nb.left) && expr_equal(na.right, nb.right);
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            if (na.ops != nb.ops || na.operands.size() != nb.operands.size()) return false;
            for (std::size_t i = 0; i < na.operands.size(); ++i) {
                if (!expr_equal(na.operands[i], nb.operands[i])) return false;
            }
            return true;
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            if (na.op != nb.op || na.values.size() != nb.values.size()) return false;
            for (std::size_t i = 0; i < na.values.size(); ++i) {
                if (!expr_equal(na.values[i], nb.values[i])) return false;
            }
            return true;
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            if (na.func != nb.func || na.args.size() != nb.args.size()) return false;
            for (std::size_t i = 0; i < na.args.size(); ++i) {
                if (!expr_equal(na.args[i], nb.args[i])) return false;
            }
            return true;
        } else {
            return expr_equal(na.test, nb.test) &&
                   expr_equal(na.body, nb.body) &&
                   expr_equal(na.orelse, nb.orelse);
        }
    }, a->node);
}

void collect_symbols(const MathExprPtr& expr, std::set<std::string>& out) {
    if (!expr) return;
    std::visit([&](const auto& n) {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, SymbolExpr>) {
            out.insert(n.name);
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            collect_symbols(n.operand, out);
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            collect_symbols(n.left, out);
            collect_symbols(n.right, out);
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            for (const auto& o : n.operands) collect_symbols(o, out);
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            for (const auto& v : n.values) collect_symbols(v, out);
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            for (const auto& a : n.args) collect_symbols(a, out);
        } else if constexpr (std::is_same_v<T, IfExpr>) {
            collect_symbols(n.test, out);
            collect_symbols(n.body, out);
            collect_symbols(n.orelse, out);
        }
    }, expr->node);
}

std::set<std::string> collect_symbols(const MathExprPtr& expr) {
    std::set<std::string> out;
    collect_symbols(expr, out);
    return out;
}

MathExprPtr substitute_symbols(const MathExprPtr& expr,
                               const std::unordered_map<std::string, MathExprPtr>& replacements) {
    if (!expr) return nullptr;
    return transform_expr(expr, [&](const MathExprPtr& node) -> MathExprPtr {
        if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
            auto it = replacements.find(sym->name);
            if (it != replacements.end()) {
                return clone_expr(it->second);
            }
        }
        return node;
    });
}

MathExprPtr transform_expr(
    const MathExprPtr& expr,
    const std::function<MathExprPtr(const MathExprPtr&)>& fn) {
    if (!expr) return nullptr;
    MathExprPtr mapped = std::visit([&](const auto& n) -> MathExprPtr {
        using T = std::decay_t<decltype(n)>;
        if constexpr (std::is_same_v<T, NumberExpr> || std::is_same_v<T, SymbolExpr>) {
            return expr;
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            auto child = transform_expr(n.operand, fn);
            if (child == n.operand) return expr;
            return make_unary(n.op, std::move(child));
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            auto l = transform_expr(n.left, fn);
            auto r = transform_expr(n.right, fn);
            if (l == n.left && r == n.right) return expr;
            return make_binop(n.op, std::move(l), std::move(r));
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            std::vector<MathExprPtr> ops;
            ops.reserve(n.operands.size());
            bool changed = false;
            for (const auto& o : n.operands) {
                auto no = transform_expr(o, fn);
                if (no != o) changed = true;
                ops.push_back(std::move(no));
            }
            return changed ? make_compare(n.ops, std::move(ops)) : expr;
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            std::vector<MathExprPtr> vals;
            vals.reserve(n.values.size());
            bool changed = false;
            for (const auto& v : n.values) {
                auto nv = transform_expr(v, fn);
                if (nv != v) changed = true;
                vals.push_back(std::move(nv));
            }
            return changed ? make_boolop(n.op, std::move(vals)) : expr;
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            std::vector<MathExprPtr> args;
            args.reserve(n.args.size());
            bool changed = false;
            for (const auto& a : n.args) {
                auto na = transform_expr(a, fn);
                if (na != a) changed = true;
                args.push_back(std::move(na));
            }
            return changed ? make_call(n.func, std::move(args)) : expr;
        } else {
            auto t = transform_expr(n.test, fn);
            auto b = transform_expr(n.body, fn);
            auto e = transform_expr(n.orelse, fn);
            if (t == n.test && b == n.body && e == n.orelse) return expr;
            return make_if_expr(std::move(t), std::move(b), std::move(e));
        }
    }, expr->node);
    return fn(mapped);
}

} // namespace bng::atomizer
