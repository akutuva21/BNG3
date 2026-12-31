#pragma STDC FP_CONTRACT OFF

#include "atomizer/events.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomizer/math_builtins.hpp"
#include "atomizer/math_expr.hpp"
#include "atomizer/mathml.hpp"
#include "atomizer/writer.hpp"
#include "atomizer/writer_math.hpp"

namespace bng::atomizer {

EventTranslationContext::EventTranslationContext()
    : resolve_species_pattern([](const std::string&) { return std::nullopt; }),
      resolve_param([](const std::string&) { return std::nullopt; }),
      is_param([](const std::string&) { return false; }),
      is_compile_time_constant([](const std::string&) { return true; }),
      resolve_constant([](const std::string&) { return std::nullopt; }),
      expand_functions([](const std::string& expr) { return expr; }),
      is_compartment([](const std::string&) { return false; }),
      resolve_static_compartment_volume([](const std::string&) { return std::nullopt; }),
      resolve_initial_value([](const std::string&) { return std::nullopt; }),
      resolve_rate_rule_expression_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_affine_rate([](const std::string&) { return std::nullopt; }),
      resolve_affine_rate_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_affine_priority_rate(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_exponential_rate([](const std::string&) { return std::nullopt; }),
      resolve_exponential_rate_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_square_linear_rate_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_species_volume_change_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_event_volume_assignment_targets(
          [](const std::string&, const SBMLEvent&) { return std::vector<std::string>{}; }),
      resolve_compartment_state_pattern([](const std::string&) { return std::nullopt; }),
      resolve_species_concentration_volume(
          [](const std::string&, const SBMLEvent&, double) -> std::optional<double> {
              return 1.0;
          }),
      resolve_quadratic_rate_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_quadratic_state_values_for_event(
          [](const std::string&, double, const SBMLEvent&) { return std::nullopt; }),
      resolve_quadratic_rate_from_state(
          [](const std::string&,
             const SBMLEvent&,
             const std::unordered_map<std::string, double>&) { return std::nullopt; }),
      resolve_quadratic_state_values_from_state(
          [](const std::string&,
             double,
             const SBMLEvent&,
             const std::unordered_map<std::string, double>&) { return std::nullopt; }),
      resolve_reaction_rate_for_event(
          [](const std::string&, const SBMLEvent&) { return std::nullopt; }),
      resolve_priority_reaction_rate_for_event(
          [](const std::string&,
             const SBMLEvent&,
             const std::unordered_map<std::string, double>*) { return std::nullopt; }),
      resolve_priority_assignment_value(
          [](const std::string&,
             double,
             const SBMLEvent&,
             const std::unordered_map<std::string, double>&) { return std::nullopt; }),
      resolve_assignment_rule_value_for_event(
          [](const std::string&,
             double,
             const SBMLEvent&,
             const std::unordered_map<std::string, double>&) { return std::nullopt; }),
      resolve_priority_initial_parameter_value([](const std::string&) { return std::nullopt; }),
      resolve_rate_reset([](const std::string&) { return std::nullopt; }),
      resolve_rate_rule_state_pattern([](const std::string&) { return std::nullopt; }),
      resolve_first_order_cycle_event_system([]() { return std::nullopt; }),
      resolve_first_order_transfer_event_system([]() { return std::nullopt; }),
      resolve_first_order_chain_event_system([]() { return std::nullopt; }),
      resolve_native_state([](const std::string&) { return std::nullopt; }),
      resolve_native_parameter([](const std::string&) { return std::nullopt; }),
      resolve_native_assignment_function([](const std::string&) { return std::nullopt; }),
      resolve_explicit_rate_rule_expression([](const std::string&) { return std::nullopt; }),
      resolve_compartment_volume_rescales(
          [](const std::string&,
             const SBMLEvent&,
             double,
             double,
             const std::set<std::string>&) {
              return std::vector<std::tuple<std::string, std::string, double>>{};
          }),
      resolve_assignment_rule_expression([](const std::string&) { return std::nullopt; }),
      is_algebraic_state([](const std::string&) { return false; }) {}

EventTranslationContext::~EventTranslationContext() = default;
EventTranslationContext::EventTranslationContext(const EventTranslationContext&) = default;
EventTranslationContext::EventTranslationContext(EventTranslationContext&&) noexcept = default;
EventTranslationContext& EventTranslationContext::operator=(
    const EventTranslationContext&) = default;
EventTranslationContext& EventTranslationContext::operator=(
    EventTranslationContext&&) noexcept = default;

namespace {

inline bool is_word_ch(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

inline bool is_id_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_id_cont(char c) noexcept {
    return is_word_ch(c) || c == '-';
}

std::string trim_str(std::string_view sv) {
    std::size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    std::size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

std::string to_lower_str(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_plain_ident(std::string_view sv) noexcept {
    if (sv.empty() || !is_id_start(sv.front())) return false;
    for (std::size_t i = 1; i < sv.size(); ++i) {
        if (!is_word_ch(sv[i])) return false;
    }
    return true;
}

bool is_simple_threshold_token(std::string_view s) noexcept {
    if (s.empty()) return false;
    if (is_plain_ident(s)) return true;
    std::size_t i = 0;
    const std::size_t n = s.size();
    if (s[i] == '+' || s[i] == '-') ++i;
    if (i >= n) return false;
    bool has_digits = false;
    while (i < n && s[i] >= '0' && s[i] <= '9') {
        has_digits = true;
        ++i;
    }
    if (i < n && s[i] == '.') {
        ++i;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            has_digits = true;
            ++i;
        }
    }
    if (!has_digits) return false;
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == n;
}

std::vector<std::string> expr_id_runs(std::string_view expr) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expr.size()) {
        if (is_id_start(expr[i]) && (i == 0 || !is_id_cont(expr[i - 1]))) {
            std::size_t st = i;
            ++i;
            while (i < expr.size() && is_id_cont(expr[i])) ++i;
            out.emplace_back(expr.substr(st, i - st));
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<std::string> expr_identifiers(std::string_view expr) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expr.size()) {
        if (is_id_start(expr[i]) && (i == 0 || !is_word_ch(expr[i - 1]))) {
            std::size_t st = i;
            ++i;
            while (i < expr.size() && is_word_ch(expr[i])) ++i;
            out.emplace_back(expr.substr(st, i - st));
        } else {
            ++i;
        }
    }
    return out;
}

bool has_word_bounds(std::string_view text, std::size_t st, std::size_t end) noexcept {
    if (st >= end || end > text.size()) return false;
    bool prev_w = (st > 0) && is_word_ch(text[st - 1]);
    bool next_w = (end < text.size()) && is_word_ch(text[end]);
    return !prev_w && !next_w;
}

bool is_followed_by_lparen(std::string_view text, std::size_t pos) noexcept {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    return pos < text.size() && text[pos] == '(';
}

std::string replace_word(std::string_view text,
                         std::string_view word,
                         std::string_view repl,
                         bool case_insensitive = false) {
    if (word.empty() || text.size() < word.size()) return std::string(text);
    auto eq = [case_insensitive](char a, char b) noexcept {
        if (!case_insensitive) return a == b;
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    std::size_t cursor = 0;
    while (pos + word.size() <= text.size()) {
        bool match = true;
        for (std::size_t k = 0; k < word.size(); ++k) {
            if (!eq(text[pos + k], word[k])) {
                match = false;
                break;
            }
        }
        if (match && has_word_bounds(text, pos, pos + word.size())) {
            out.append(text.substr(cursor, pos - cursor));
            out.append(repl);
            pos += word.size();
            cursor = pos;
            continue;
        }
        ++pos;
    }
    out.append(text.substr(cursor));
    return out;
}

std::string replace_call_name(std::string_view text,
                              std::string_view name,
                              std::string_view repl) {
    if (name.empty() || text.size() < name.size()) return std::string(text);
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    std::size_t cursor = 0;
    while (pos + name.size() <= text.size()) {
        if (text.compare(pos, name.size(), name) == 0 &&
            has_word_bounds(text, pos, pos + name.size()) &&
            is_followed_by_lparen(text, pos + name.size())) {
            out.append(text.substr(cursor, pos - cursor));
            out.append(repl);
            pos += name.size();
            cursor = pos;
            continue;
        }
        ++pos;
    }
    out.append(text.substr(cursor));
    return out;
}

std::string replace_literal_all(std::string_view text,
                                std::string_view from,
                                std::string_view to) {
    if (from.empty()) return std::string(text);
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (true) {
        std::size_t idx = text.find(from, pos);
        if (idx == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        out.append(text.substr(pos, idx - pos));
        out.append(to);
        pos = idx + from.size();
    }
    return out;
}

std::string replace_caret_with_pow(std::string_view s) {
    return replace_literal_all(s, "^", "**");
}

std::optional<std::string> match_single_call(std::string_view text, std::string_view name) {
    std::string t = trim_str(text);
    if (t.size() < name.size() + 2) return std::nullopt;
    if (t.compare(0, name.size(), name) != 0) return std::nullopt;
    std::size_t pos = name.size();
    while (pos < t.size() && std::isspace(static_cast<unsigned char>(t[pos]))) ++pos;
    if (pos >= t.size() || t[pos] != '(' || t.back() != ')') return std::nullopt;
    int depth = 0;
    for (std::size_t i = pos; i < t.size(); ++i) {
        if (t[i] == '(') ++depth;
        else if (t[i] == ')') {
            --depth;
            if (depth == 0 && i != t.size() - 1) return std::nullopt;
            if (depth < 0) return std::nullopt;
        }
    }
    if (depth != 0) return std::nullopt;
    return trim_str(std::string_view(t).substr(pos + 1, t.size() - pos - 2));
}

std::string unparse_py(const MathExprPtr& expr) {
    UnparseOptions opts;
    opts.caret_power = false;
    opts.unwrap_bng_prefix = false;
    opts.c_logical_ops = false;
    opts.normalize_numbers = true;
    return unparse_math_expr(expr, opts);
}

std::string format_python_float_str(double value) {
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
    if (epos == std::string_view::npos) return std::string(buf, r.ptr);
    std::string_view mant = sci.substr(0, epos);
    std::string_view exp_sv = sci.substr(epos + 1);
    if (!exp_sv.empty() && exp_sv.front() == '+') exp_sv.remove_prefix(1);
    int exp10 = 0;
    std::from_chars(exp_sv.data(), exp_sv.data() + exp_sv.size(), exp10);
    std::string digits;
    digits.reserve(mant.size());
    for (char c : mant) {
        if (c != '.') digits.push_back(c);
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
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

std::string repr_double_py(double v) {
    return format_python_float_str(v);
}

std::string format_number_py(double value) {
    if (!std::isfinite(value)) {
        return format_number(value);
    }
    if (value == 0.0) {
        return "0";
    }
    if (std::trunc(value) == value && std::abs(value) < 9e18) {
        return std::to_string(static_cast<long long>(value));
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.12g", value);
    double rounded = std::strtod(buf, nullptr);
    return repr_double_py(rounded);
}

std::string render_set_py(std::string_view kind, std::string_view target, double value) {
    if (kind == "volume") {
        return "setVolume({target=>\"" + std::string(target) + "\", value=>" +
               format_number_py(value) + "})";
    }
    std::string command;
    if (kind == "conc" || kind == "amount") {
        command = "setConcentration";
    } else if (kind == "param") {
        command = "setParameter";
    } else {
        throw std::runtime_error("Unsupported event action kind: " + std::string(kind));
    }
    return command + "(\"" + std::string(target) + "\", \"" + format_number_py(value) + "\")";
}

std::vector<std::string> render_sets_py(
    const std::vector<std::tuple<std::string, std::string, double>>& sets) {
    std::vector<std::string> lines;
    for (const auto& [kind, target, value] : sets) {
        lines.push_back(render_set_py(kind, target, value));
        if (kind == "volume") {
            lines.push_back(
                "setParameter(\"__compartment_" + target + "__\", \"" +
                format_number_py(value) + "\")");
        }
    }
    return lines;
}

const std::unordered_map<std::string, std::string>& comparison_complements() {
    static const std::unordered_map<std::string, std::string> kMap{
        {"gt", "leq"},
        {"geq", "lt"},
        {"lt", "geq"},
        {"leq", "gt"},
        {"eq", "neq"},
        {"neq", "eq"},
    };
    return kMap;
}

const std::unordered_map<std::string, std::string>& native_comparison_operators() {
    static const std::unordered_map<std::string, std::string> kMap{
        {"eq", "=="},
        {"gt", ">"},
        {"geq", ">="},
        {"lt", "<"},
        {"leq", "<="},
    };
    return kMap;
}

MathExprPtr lower_continuous_minmax_ast(const std::string& func_id,
                                      const std::vector<MathExprPtr>& args) {
    if (args.empty()) {
        throw std::runtime_error(func_id + " requires at least one argument");
    }
    MathExprPtr result = clone_expr(args[0]);
    for (std::size_t i = 1; i < args.size(); ++i) {
        MathExprPtr a = clone_expr(result);
        MathExprPtr b = clone_expr(args[i]);
        auto sum_ab = make_binop(BinOpKind::Add, clone_expr(a), clone_expr(b));
        std::vector<MathExprPtr> abs_args;
        abs_args.push_back(make_binop(BinOpKind::Sub, std::move(a), std::move(b)));
        auto diff_ab = make_call("abs", std::move(abs_args));
        auto combined = make_binop(
            func_id == "min" ? BinOpKind::Sub : BinOpKind::Add,
            std::move(sum_ab),
            std::move(diff_ab));
        result = make_binop(BinOpKind::Mul, make_number(0.5), std::move(combined));
    }
    return result;
}

MathExprPtr lower_piecewise_minmax_ast(const std::string& func_id,
                                     const std::vector<MathExprPtr>& args) {
    if (args.empty()) {
        throw std::runtime_error(func_id + " requires at least one argument");
    }
    std::string cmp_name = (func_id == "min") ? "leq" : "geq";
    MathExprPtr result = clone_expr(args[0]);
    for (std::size_t i = 1; i < args.size(); ++i) {
        MathExprPtr a = clone_expr(result);
        MathExprPtr b = clone_expr(args[i]);
        std::vector<MathExprPtr> cmp_args;
        cmp_args.push_back(clone_expr(a));
        cmp_args.push_back(clone_expr(b));
        auto cond = make_call(cmp_name, std::move(cmp_args));
        std::vector<MathExprPtr> if_args;
        if_args.push_back(std::move(cond));
        if_args.push_back(std::move(a));
        if_args.push_back(std::move(b));
        result = make_call("_bng_if_", std::move(if_args));
    }
    return result;
}

const std::set<std::string>& native_value_calls() {
    static const std::set<std::string> kSet{
        "abs", "floor", "min", "max", "piecewise_undefined",
        "quotient", "rem", "sqrt", "ln", "root", "delay",
        "gt", "lt", "geq", "leq", "eq", "neq",
        "_bng_if_", "_bng_and_", "_bng_or_", "_bng_not_"
    };
    return kSet;
}

bool native_state_is_monotone_impl(std::string_view identifier,
                                   const SBMLEvent& event,
                                   const EventTranslationContext& context,
                                   std::optional<double> threshold,
                                   std::set<std::string>& visited) {
    auto affine = context.resolve_affine_rate_for_event
        ? context.resolve_affine_rate_for_event(std::string(identifier), event)
        : std::nullopt;
    if (affine.has_value() && affine->second != 0.0) {
        return true;
    }
    auto exponential = context.resolve_exponential_rate_for_event
        ? context.resolve_exponential_rate_for_event(std::string(identifier), event)
        : std::nullopt;
    if (exponential.has_value() && exponential->first != 0.0 && exponential->second != 0.0) {
        return true;
    }
    auto explicit_rate = context.resolve_explicit_rate_rule_expression
        ? context.resolve_explicit_rate_rule_expression(std::string(identifier))
        : std::nullopt;
    if (explicit_rate.has_value()) {
        std::string expanded_rate = replace_caret_with_pow(
            context.expand_functions ? context.expand_functions(*explicit_rate) : *explicit_rate);
        auto rate_ast = parse_math_expr(expanded_rate);
        if (rate_ast) {
            std::string ident_std = standardize_name(identifier);
            auto rate_linear = [&](const MathExprPtr& n, auto& self)
                -> std::optional<std::pair<double, double>> {
                if (!n) return std::nullopt;
                if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                    return std::isfinite(num->value)
                        ? std::optional<std::pair<double, double>>({0.0, num->value})
                        : std::nullopt;
                }
                if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                    if (sym->name == identifier || standardize_name(sym->name) == ident_std) {
                        return std::make_pair(1.0, 0.0);
                    }
                    auto v = _native_fold_term_text(sym->name, context);
                    if (v.has_value() && std::isfinite(*v)) {
                        return std::make_pair(0.0, *v);
                    }
                    return std::nullopt;
                }
                if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                    auto inner = self(un->operand, self);
                    if (!inner.has_value()) return std::nullopt;
                    if (un->op == UnaryOpKind::Plus) return inner;
                    if (un->op == UnaryOpKind::Minus) {
                        return std::make_pair(-inner->first, -inner->second);
                    }
                    return std::nullopt;
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                    auto l = self(bin->left, self);
                    auto r = self(bin->right, self);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    auto [la, lb] = *l;
                    auto [ra, rb] = *r;
                    if (bin->op == BinOpKind::Add) return std::make_pair(la + ra, lb + rb);
                    if (bin->op == BinOpKind::Sub) return std::make_pair(la - ra, lb - rb);
                    if (bin->op == BinOpKind::Mul) {
                        if (la != 0.0 && ra != 0.0) return std::nullopt;
                        if (la == 0.0) return std::make_pair(lb * ra, lb * rb);
                        return std::make_pair(la * rb, lb * rb);
                    }
                    if (bin->op == BinOpKind::Div && ra == 0.0 && rb != 0.0) {
                        return std::make_pair(la / rb, lb / rb);
                    }
                }
                return std::nullopt;
            };
            auto parsed_rate = rate_linear(rate_ast, rate_linear);
            if (parsed_rate.has_value() && std::isfinite(parsed_rate->first) &&
                std::isfinite(parsed_rate->second)) {
                return true;
            }
        }
    }
    if (threshold.has_value() && std::isfinite(*threshold)) {
        if (_native_piecewise_time_rate_crosses_transversally(
                identifier, *threshold, event, context)) {
            return true;
        }
    }
    if (!context.unapplied_algebraic_rule && context.is_algebraic_state &&
        context.is_algebraic_state(std::string(identifier))) {
        return true;
    }
    auto assign_expr = context.resolve_assignment_rule_expression
        ? context.resolve_assignment_rule_expression(std::string(identifier))
        : std::nullopt;
    if (assign_expr.has_value()) {
        std::string id_str(identifier);
        if (visited.count(id_str) == 0) {
            visited.insert(id_str);
            std::string expanded_a = replace_caret_with_pow(
                context.expand_functions ? context.expand_functions(*assign_expr) : *assign_expr);
            auto tree = parse_math_expr(expanded_a);
            if (tree) {
                using LinRes = std::optional<std::pair<double, std::map<std::string, double>>>;
                auto extract_linear_terms = [&](const MathExprPtr& n, auto& self) -> LinRes {
                    if (!n) return std::nullopt;
                    if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                        return std::isfinite(num->value)
                            ? LinRes({num->value, {}})
                            : std::nullopt;
                    }
                    if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                        auto folded = _native_fold_term_text(sym->name, context);
                        bool has_state = context.resolve_native_state &&
                                         context.resolve_native_state(sym->name).has_value();
                        bool has_assign = context.resolve_assignment_rule_expression &&
                                          context.resolve_assignment_rule_expression(sym->name).has_value();
                        bool has_rate = context.resolve_explicit_rate_rule_expression &&
                                        context.resolve_explicit_rate_rule_expression(sym->name).has_value();
                        bool is_alg = context.is_algebraic_state &&
                                      context.is_algebraic_state(sym->name);
                        if (folded.has_value() && std::isfinite(*folded) &&
                            !has_state && !has_assign && !has_rate && !is_alg) {
                            return std::make_pair(*folded, std::map<std::string, double>{});
                        }
                        return std::make_pair(0.0, std::map<std::string, double>{{sym->name, 1.0}});
                    }
                    if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                        auto inner = self(un->operand, self);
                        if (!inner.has_value()) return std::nullopt;
                        if (un->op == UnaryOpKind::Plus) return inner;
                        if (un->op == UnaryOpKind::Minus) {
                            std::map<std::string, double> negated;
                            for (const auto& [k, v] : inner->second) negated[k] = -v;
                            return std::make_pair(-inner->first, std::move(negated));
                        }
                        return std::nullopt;
                    }
                    if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                        auto left = self(bin->left, self);
                        auto right = self(bin->right, self);
                        if (!left.has_value() || !right.has_value()) return std::nullopt;
                        double lc = left->first;
                        const auto& lt = left->second;
                        double rc = right->first;
                        const auto& rt = right->second;
                        if (bin->op == BinOpKind::Add) {
                            auto merged = lt;
                            for (const auto& [k, v] : rt) merged[k] += v;
                            for (auto it = merged.begin(); it != merged.end();) {
                                if (it->second == 0.0) it = merged.erase(it);
                                else ++it;
                            }
                            return std::make_pair(lc + rc, std::move(merged));
                        }
                        if (bin->op == BinOpKind::Sub) {
                            auto merged = lt;
                            for (const auto& [k, v] : rt) merged[k] -= v;
                            for (auto it = merged.begin(); it != merged.end();) {
                                if (it->second == 0.0) it = merged.erase(it);
                                else ++it;
                            }
                            return std::make_pair(lc - rc, std::move(merged));
                        }
                        if (bin->op == BinOpKind::Mul) {
                            if (lt.empty()) {
                                std::map<std::string, double> scaled;
                                for (const auto& [k, v] : rt) scaled[k] = lc * v;
                                return std::make_pair(lc * rc, std::move(scaled));
                            }
                            if (rt.empty()) {
                                std::map<std::string, double> scaled;
                                for (const auto& [k, v] : lt) scaled[k] = rc * v;
                                return std::make_pair(lc * rc, std::move(scaled));
                            }
                            return std::nullopt;
                        }
                        if (bin->op == BinOpKind::Div && rt.empty() && rc != 0.0) {
                            std::map<std::string, double> scaled;
                            for (const auto& [k, v] : lt) scaled[k] = v / rc;
                            return std::make_pair(lc / rc, std::move(scaled));
                        }
                    }
                    return std::nullopt;
                };
                auto linear = extract_linear_terms(tree, extract_linear_terms);
                if (linear.has_value() && !linear->second.empty()) {
                    int active_monotone = 0;
                    bool ok = true;
                    for (const auto& [dep_id, _coeff] : linear->second) {
                        if (_is_sbml_time_symbol(dep_id, &context)) {
                            ++active_monotone;
                            continue;
                        }
                        auto dep_aff = context.resolve_affine_rate_for_event
                            ? context.resolve_affine_rate_for_event(dep_id, event)
                            : std::nullopt;
                        if (dep_aff.has_value() && dep_aff->second == 0.0) {
                            continue;
                        }
                        if (visited.count(dep_id) == 0 &&
                            native_state_is_monotone_impl(dep_id, event, context, std::nullopt, visited)) {
                            ++active_monotone;
                            continue;
                        }
                        ok = false;
                        break;
                    }
                    if (ok && active_monotone == 1) return true;
                }
            }
        }
    }
    return false;
}

std::optional<std::vector<std::pair<int, MathExprPtr>>>
native_additive_terms(const MathExprPtr& node) {
    if (!node) return std::nullopt;
    if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
        if (bin->op == BinOpKind::Add) {
            auto l = native_additive_terms(bin->left);
            auto r = native_additive_terms(bin->right);
            if (!l.has_value() || !r.has_value()) return std::nullopt;
            l->insert(l->end(), r->begin(), r->end());
            return l;
        }
        if (bin->op == BinOpKind::Sub) {
            auto l = native_additive_terms(bin->left);
            auto r = native_additive_terms(bin->right);
            if (!l.has_value() || !r.has_value()) return std::nullopt;
            for (auto& [sgn, sub] : *r) {
                l->emplace_back(-sgn, std::move(sub));
            }
            return l;
        }
    }
    if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
        if (un->op == UnaryOpKind::Plus || un->op == UnaryOpKind::Minus) {
            auto inner = native_additive_terms(un->operand);
            if (!inner.has_value()) return std::nullopt;
            int flip = (un->op == UnaryOpKind::Minus) ? -1 : 1;
            for (auto& [sgn, _] : *inner) sgn *= flip;
            return inner;
        }
    }
    std::vector<std::pair<int, MathExprPtr>> out;
    out.emplace_back(1, clone_expr(node));
    return out;
}

std::optional<std::vector<MathExprPtr>>
native_multiplicative_factors(const MathExprPtr& node) {
    if (!node) return std::nullopt;
    if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
        if (bin->op == BinOpKind::Mul) {
            auto l = native_multiplicative_factors(bin->left);
            auto r = native_multiplicative_factors(bin->right);
            if (!l.has_value() || !r.has_value()) return std::nullopt;
            l->insert(l->end(), r->begin(), r->end());
            return l;
        }
        return std::nullopt;
    }
    std::vector<MathExprPtr> out;
    out.push_back(clone_expr(node));
    return out;
}

std::optional<double> native_factor_constant(const MathExprPtr& node) {
    if (!node) return std::nullopt;
    if (const auto* num = std::get_if<NumberExpr>(&node->node)) {
        return num->value;
    }
    if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
        if (un->op == UnaryOpKind::Plus || un->op == UnaryOpKind::Minus) {
            auto inner = native_factor_constant(un->operand);
            if (!inner.has_value()) return std::nullopt;
            return (un->op == UnaryOpKind::Plus) ? *inner : -(*inner);
        }
    }
    return std::nullopt;
}

MathExprPtr lower_distribution_roots(const MathExprPtr& node) {
    return transform_expr(node, [](const MathExprPtr& cur) -> MathExprPtr {
        if (!cur) return cur;
        if (const auto* call = std::get_if<CallExpr>(&cur->node)) {
            if (call->func == "root" && call->args.size() == 2) {
                if (const auto* n0 = std::get_if<NumberExpr>(&call->args[0]->node)) {
                    if (n0->value == 2.0) {
                        std::vector<MathExprPtr> a;
                        a.push_back(clone_expr(call->args[1]));
                        return make_call("sqrt", std::move(a));
                    }
                }
            }
            if (call->func == "exp" && call->args.size() == 1) {
                if (const auto* n0 = std::get_if<NumberExpr>(&call->args[0]->node)) {
                    if (n0->value >= 1000.0) {
                        return make_binop(BinOpKind::Mul,
                                          make_number(1e308),
                                          make_number(1e308));
                    }
                }
            }
        }
        return cur;
    });
}

std::optional<std::string> native_term_expression(
    int sign,
    const MathExprPtr& node,
    const NativeStateTarget& target,
    const EventTranslationContext& context) {
    auto folded = _native_fold_term(node, context);
    if (folded.has_value()) {
        double value = (*folded) * sign;
        if (value == 0.0) return std::string("0");
        if (target.volume_observable.has_value() && !target.volume_observable->empty()) {
            return "(" + _format_number(value) + ") * " + *target.volume_observable;
        }
        if (target.amount_factor == 1.0) {
            return _format_number(value);
        }
        return "(" + _format_number(value) + " * (" +
               _format_number(target.amount_factor) + "))";
    }
    if (const auto* call = std::get_if<CallExpr>(&node->node)) {
        if (call->func.rfind("distrib_", 0) == 0) {
            std::string expr = unparse_py(lower_distribution_roots(node));
            if (sign < 0) expr = "-(" + expr + ")";
            if (target.volume_observable.has_value() && !target.volume_observable->empty()) {
                expr = "(" + expr + ") * " + *target.volume_observable;
            } else if (target.amount_factor != 1.0) {
                expr = "(" + expr + ") * (" + _format_number(target.amount_factor) + ")";
            }
            return expr;
        }
    }
    auto factors = native_multiplicative_factors(node);
    if (!factors.has_value()) return std::nullopt;
    double coefficient = static_cast<double>(sign);
    std::vector<std::string> names;
    std::optional<NativeStateTarget> state;
    bool has_time = false;
    for (const auto& factor : *factors) {
        auto val = native_factor_constant(factor);
        if (val.has_value()) {
            coefficient *= *val;
            continue;
        }
        if (const auto* sym = std::get_if<SymbolExpr>(&factor->node)) {
            if (_is_sbml_time_symbol(sym->name, &context)) {
                if (has_time) return std::nullopt;
                has_time = true;
                continue;
            }
            auto resolved = context.resolve_native_state
                ? context.resolve_native_state(sym->name)
                : std::nullopt;
            if (resolved.has_value()) {
                if (state.has_value()) return std::nullopt;
                state = resolved;
                continue;
            }
            if (!context.is_compile_time_constant ||
                !context.is_compile_time_constant(sym->name)) {
                return std::nullopt;
            }
            names.push_back(standardize_name(sym->name));
            continue;
        }
        return std::nullopt;
    }
    auto join_parts = [](const std::vector<std::string>& parts) {
        std::string out;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) out += " * ";
            out += parts[i];
        }
        return out;
    };
    if (state.has_value()) {
        if (has_time) return std::nullopt;
        if (state->amount_factor != target.amount_factor ||
            state->volume_observable != target.volume_observable) {
            return std::nullopt;
        }
        std::vector<std::string> parts;
        if (coefficient != 1.0) parts.push_back(_format_number(coefficient));
        parts.insert(parts.end(), names.begin(), names.end());
        parts.push_back(state->observable);
        return join_parts(parts);
    }
    if (has_time) {
        std::vector<std::string> parts;
        if (coefficient != 1.0) parts.push_back(_format_number(coefficient));
        parts.push_back("time");
        parts.insert(parts.end(), names.begin(), names.end());
        if (target.volume_observable.has_value() && !target.volume_observable->empty()) {
            parts.push_back(*target.volume_observable);
        } else if (target.amount_factor != 1.0) {
            parts.push_back("(" + _format_number(target.amount_factor) + ")");
        }
        return join_parts(parts);
    }
    if (names.empty() && coefficient == 0.0) return std::string("0");
    std::vector<std::string> parts;
    if (coefficient != 1.0) parts.push_back(_format_number(coefficient));
    parts.insert(parts.end(), names.begin(), names.end());
    if (target.volume_observable.has_value() && !target.volume_observable->empty()) {
        parts.push_back(*target.volume_observable);
    } else if (target.amount_factor != 1.0) {
        parts.push_back("(" + _format_number(target.amount_factor) + ")");
    }
    if (parts.empty()) parts.push_back("1");
    return join_parts(parts);
}

const std::string& equal_priority_conflict_refusal() {
    static const std::string kMsg =
        "simultaneous equal-priority events assign conflicting values to a "
        "shared target; the specification requires a random execution order";
    return kMsg;
}

} // namespace

// ---------------------------------------------------------------------------
// M4B Public/Internal Declarations from events.hpp
// ---------------------------------------------------------------------------

std::optional<NativeStateTarget> _native_state_target(
    std::string_view identifier,
    const EventTranslationContext& context) {
    std::string text = trim_str(identifier);
    if (!is_plain_ident(text) || !context.resolve_native_state) {
        return std::nullopt;
    }
    return context.resolve_native_state(text);
}

std::optional<std::string> _native_static_text(
    std::string_view expression,
    const EventTranslationContext& context) {
    std::string trimmed = trim_str(expression);
    std::string expanded = context.expand_functions
        ? context.expand_functions(trimmed)
        : trimmed;
    if (expanded.empty()) return std::nullopt;
    auto runs = expr_id_runs(expanded);
    for (const auto& run : runs) {
        if ((context.resolve_native_state && context.resolve_native_state(run).has_value()) ||
            _is_sbml_time_symbol(run, &context)) {
            return std::nullopt;
        }
    }
    std::vector<std::pair<std::string, std::string>> replacements;
    for (const auto& run : runs) {
        if (context.is_compile_time_constant && context.is_compile_time_constant(run)) {
            continue;
        }
        auto constant_value = context.resolve_constant
            ? context.resolve_constant(run)
            : std::nullopt;
        if (constant_value.has_value() && std::isfinite(*constant_value)) {
            replacements.emplace_back(run, _format_number(*constant_value));
            continue;
        }
        auto folded = _native_fold_term_text(expanded, context);
        if (folded.has_value() && std::isfinite(*folded)) {
            return _format_number(*folded);
        }
        return std::nullopt;
    }
    if (!replacements.empty()) {
        std::sort(replacements.begin(), replacements.end(),
                  [](const auto& a, const auto& b) {
                      return a.first.size() > b.first.size();
                  });
        for (const auto& [run, literal] : replacements) {
            expanded = replace_word(expanded, run, literal);
        }
    }
    return expanded;
}

bool _is_sbml_time_symbol(
    std::string_view identifier,
    const EventTranslationContext* context) {
    if (identifier == "__sbml_time_csymbol__") return true;
    if (identifier != "time") return false;
    if (context != nullptr) {
        std::string id(identifier);
        if ((context->resolve_native_state && context->resolve_native_state(id).has_value()) ||
            (context->is_param && context->is_param(id)) ||
            (context->resolve_static_compartment_volume &&
             context->resolve_static_compartment_volume(id).has_value()) ||
            (context->resolve_constant && context->resolve_constant(id).has_value()) ||
            (context->resolve_native_assignment_function &&
             context->resolve_native_assignment_function(id).has_value()) ||
            (context->resolve_assignment_rule_expression &&
             context->resolve_assignment_rule_expression(id).has_value()) ||
            (context->resolve_explicit_rate_rule_expression &&
             context->resolve_explicit_rate_rule_expression(id).has_value())) {
            return false;
        }
    }
    return true;
}

std::optional<std::tuple<std::string, bool, bool>> _native_continuous_expression(
    std::string_view expression,
    const EventTranslationContext& context,
    bool allow_delay,
    bool allow_nonroot_calls,
    const std::set<std::string>* visited) {
    std::string trimmed = trim_str(expression);
    std::string expanded = context.expand_functions
        ? context.expand_functions(trimmed)
        : trimmed;
    expanded = replace_caret_with_pow(expanded);
    if (expanded.empty()) return std::nullopt;
    auto tree = parse_math_expr(expanded);
    if (!tree) return std::nullopt;

    bool has_state = false;
    bool has_time = false;
    bool failed = false;

    std::function<MathExprPtr(const MathExprPtr&)> visit =
        [&](const MathExprPtr& cur) -> MathExprPtr {
        if (!cur || failed) return cur;
        if (std::holds_alternative<NumberExpr>(cur->node)) {
            return clone_expr(cur);
        }
        if (const auto* sym = std::get_if<SymbolExpr>(&cur->node)) {
            if (_is_sbml_time_symbol(sym->name, &context)) {
                has_time = true;
                return make_symbol("time");
            }
            if (context.resolve_native_state) {
                if (auto target = context.resolve_native_state(sym->name); target.has_value()) {
                    has_state = true;
                    std::string rendered = target->observable;
                    if (target->volume_observable.has_value() && !target->volume_observable->empty()) {
                        rendered = "(" + rendered + " / " + *target->volume_observable + ")";
                    } else if (target->amount_factor != 1.0) {
                        rendered = "(" + rendered + " / " + _format_number(target->amount_factor) + ")";
                    }
                    auto sub = parse_math_expr(rendered);
                    if (!sub) { failed = true; return cur; }
                    return sub;
                }
            }
            if (context.resolve_static_compartment_volume) {
                if (auto vol = context.resolve_static_compartment_volume(sym->name);
                    vol.has_value()) {
                    return make_number(*vol);
                }
            }
            if (context.is_compile_time_constant && context.is_compile_time_constant(sym->name)) {
                return make_symbol(standardize_name(sym->name));
            }
            if (context.resolve_constant) {
                if (auto cv = context.resolve_constant(sym->name);
                    cv.has_value() && std::isfinite(*cv)) {
                    return make_number(*cv);
                }
            }
            if (context.resolve_native_assignment_function) {
                if (auto afn = context.resolve_native_assignment_function(sym->name);
                    afn.has_value()) {
                    if (afn->size() >= 2 && afn->compare(afn->size() - 2, 2, "()") == 0) {
                        if (context.resolve_assignment_rule_expression) {
                            if (auto aexpr = context.resolve_assignment_rule_expression(sym->name);
                                aexpr.has_value()) {
                                std::set<std::string> next_vis = visited ? *visited : std::set<std::string>{};
                                if (next_vis.count(sym->name) > 0) {
                                    failed = true;
                                    return cur;
                                }
                                next_vis.insert(sym->name);
                                auto inlined = _native_continuous_expression(
                                    *aexpr, context, allow_delay, allow_nonroot_calls, &next_vis);
                                if (!inlined.has_value()) {
                                    failed = true;
                                    return cur;
                                }
                                if (std::get<1>(*inlined)) has_state = true;
                                if (std::get<2>(*inlined)) has_time = true;
                                auto sub = parse_math_expr(*afn);
                                if (!sub) { failed = true; return cur; }
                                return sub;
                            }
                        }
                    }
                    has_state = true;
                    auto sub = parse_math_expr(*afn);
                    if (!sub) { failed = true; return cur; }
                    return sub;
                }
            }
            failed = true;
            return cur;
        }
        if (const auto* un = std::get_if<UnaryOpExpr>(&cur->node)) {
            return make_unary(un->op, visit(un->operand));
        }
        if (const auto* bin = std::get_if<BinOpExpr>(&cur->node)) {
            auto l = visit(bin->left);
            auto r = visit(bin->right);
            if (!allow_nonroot_calls && bin->op == BinOpKind::Pow && r) {
                bool is_neg_one = false;
                if (const auto* ru = std::get_if<UnaryOpExpr>(&r->node)) {
                    if (ru->op == UnaryOpKind::Minus) {
                        if (const auto* rn = std::get_if<NumberExpr>(&ru->operand->node)) {
                            is_neg_one = (rn->value == 1.0);
                        }
                    }
                } else if (const auto* rn = std::get_if<NumberExpr>(&r->node)) {
                    is_neg_one = (rn->value == -1.0);
                }
                if (!is_neg_one) {
                    failed = true;
                    return cur;
                }
            }
            return make_binop(bin->op, std::move(l), std::move(r));
        }
        if (const auto* call = std::get_if<CallExpr>(&cur->node)) {
            std::string func_id = to_lower_str(call->func);
            if (func_id == "delay") {
                if (!allow_delay || call->args.size() != 2) {
                    failed = true;
                    return cur;
                }
                has_state = true;
                std::vector<MathExprPtr> args;
                for (const auto& a : call->args) args.push_back(visit(a));
                return make_call(call->func, std::move(args));
            }
            bool allow_set = (allow_nonroot_calls || visited == nullptr);
            if (!allow_set ||
                (func_id != "abs" && func_id != "floor" &&
                 func_id != "min" && func_id != "max")) {
                failed = true;
                return cur;
            }
            std::vector<MathExprPtr> args;
            for (const auto& a : call->args) args.push_back(visit(a));
            if (failed) return cur;
            if (func_id == "min" || func_id == "max") {
                try {
                    return lower_continuous_minmax_ast(func_id, args);
                } catch (const std::exception&) {
                    failed = true;
                    return cur;
                }
            }
            return make_call(call->func, std::move(args));
        }
        failed = true;
        return cur;
    };

    MathExprPtr rewritten = visit(tree);
    if (failed || !rewritten) return std::nullopt;
    std::string rendered = unparse_py(rewritten);
    if (visited == nullptr && !has_state && !has_time) return std::nullopt;
    return std::make_tuple(std::move(rendered), has_state, has_time);
}

std::optional<std::tuple<std::string, bool, bool>> _native_piecewise_value_expression(
    std::string_view expression,
    const EventTranslationContext& context) {
    std::string trimmed = trim_str(expression);
    std::string expanded = context.expand_functions
        ? context.expand_functions(trimmed)
        : trimmed;
    if (expanded.empty()) return std::nullopt;
    static const std::pair<const char*, const char*> kKwMap[] = {
        {"if", "_bng_if_"},
        {"and", "_bng_and_"},
        {"or", "_bng_or_"},
        {"not", "_bng_not_"},
    };
    for (const auto& [kw, ph] : kKwMap) {
        expanded = replace_call_name(expanded, kw, ph);
    }
    expanded = replace_caret_with_pow(expanded);
    auto tree = parse_math_expr(expanded);
    if (!tree) return std::nullopt;

    bool has_state = false;
    bool has_time = false;
    bool failed = false;

    std::function<MathExprPtr(const MathExprPtr&)> visit =
        [&](const MathExprPtr& cur) -> MathExprPtr {
        if (!cur || failed) return cur;
        if (std::holds_alternative<NumberExpr>(cur->node)) {
            return clone_expr(cur);
        }
        if (const auto* sym = std::get_if<SymbolExpr>(&cur->node)) {
            if (_is_sbml_time_symbol(sym->name, &context)) {
                has_time = true;
                return make_symbol("time");
            }
            if (context.resolve_native_state) {
                if (auto target = context.resolve_native_state(sym->name); target.has_value()) {
                    has_state = true;
                    std::string rendered = target->observable;
                    if (target->volume_observable.has_value() && !target->volume_observable->empty()) {
                        rendered = "(" + rendered + " / " + *target->volume_observable + ")";
                    } else if (target->amount_factor != 1.0) {
                        rendered = "(" + rendered + " / " + _format_number(target->amount_factor) + ")";
                    }
                    auto sub = parse_math_expr(rendered);
                    if (!sub) { failed = true; return cur; }
                    return sub;
                }
            }
            if (context.resolve_static_compartment_volume) {
                if (auto vol = context.resolve_static_compartment_volume(sym->name);
                    vol.has_value()) {
                    return make_number(*vol);
                }
            }
            if (context.is_compile_time_constant && context.is_compile_time_constant(sym->name)) {
                return make_symbol(standardize_name(sym->name));
            }
            if (context.resolve_constant) {
                if (auto cv = context.resolve_constant(sym->name);
                    cv.has_value() && std::isfinite(*cv)) {
                    return make_number(*cv);
                }
            }
            if (context.resolve_native_assignment_function) {
                if (auto afn = context.resolve_native_assignment_function(sym->name);
                    afn.has_value()) {
                    has_state = true;
                    auto sub = parse_math_expr(*afn);
                    if (!sub) { failed = true; return cur; }
                    return sub;
                }
            }
            failed = true;
            return cur;
        }
        if (const auto* un = std::get_if<UnaryOpExpr>(&cur->node)) {
            return make_unary(un->op, visit(un->operand));
        }
        if (const auto* bin = std::get_if<BinOpExpr>(&cur->node)) {
            return make_binop(bin->op, visit(bin->left), visit(bin->right));
        }
        if (const auto* cmp = std::get_if<CompareExpr>(&cur->node)) {
            std::vector<MathExprPtr> ops;
            for (const auto& o : cmp->operands) ops.push_back(visit(o));
            return make_compare(cmp->ops, std::move(ops));
        }
        if (const auto* bo = std::get_if<BoolOpExpr>(&cur->node)) {
            std::vector<MathExprPtr> vals;
            for (const auto& v : bo->values) vals.push_back(visit(v));
            return make_boolop(bo->op, std::move(vals));
        }
        if (const auto* ife = std::get_if<IfExpr>(&cur->node)) {
            return make_if_expr(visit(ife->test), visit(ife->body), visit(ife->orelse));
        }
        if (const auto* call = std::get_if<CallExpr>(&cur->node)) {
            if (native_value_calls().count(call->func) == 0) {
                failed = true;
                return cur;
            }
            std::vector<MathExprPtr> args;
            for (const auto& a : call->args) args.push_back(visit(a));
            if (failed) return cur;
            if (call->func == "root" && args.size() == 2) {
                if (const auto* n0 = std::get_if<NumberExpr>(&args[0]->node)) {
                    if (n0->value == 2.0) {
                        std::vector<MathExprPtr> sa;
                        sa.push_back(std::move(args[1]));
                        return make_call("sqrt", std::move(sa));
                    }
                }
            }
            if (call->func == "root") {
                failed = true;
                return cur;
            }
            if (call->func == "min" || call->func == "max") {
                try {
                    return lower_piecewise_minmax_ast(call->func, args);
                } catch (const std::exception&) {
                    failed = true;
                    return cur;
                }
            }
            return make_call(call->func, std::move(args));
        }
        failed = true;
        return cur;
    };

    MathExprPtr rewritten = visit(tree);
    if (failed || !rewritten || (!has_state && !has_time)) return std::nullopt;
    std::string rendered = unparse_py(rewritten);
    for (const auto& [kw, ph] : kKwMap) {
        rendered = replace_literal_all(rendered, std::string(ph) + "(", std::string(kw) + "(");
    }
    rendered = replace_literal_all(rendered, "**", "^");
    return std::make_tuple(convert_math_expression(rendered), has_state, has_time);
}

namespace {
std::string _events_complement_negated_comparison(std::string_view trigger) {
    std::string text = _strip_outer_parens(trim_str(trigger));
    auto inner_opt = match_single_call(text, "not");
    if (!inner_opt.has_value()) return text;
    std::string inner = _strip_outer_parens(*inner_opt);
    auto comparison = _match_comparison_call(inner);
    if (!comparison.has_value()) comparison = _match_equality_call(inner);
    if (!comparison.has_value()) return text;
    auto cit = comparison_complements().find(comparison->first);
    if (cit == comparison_complements().end()) return text;
    return cit->second + "(" + comparison->second + ")";
}
} // namespace

std::optional<std::pair<double, double>> _extract_affine_time(
    std::string_view expression,
    const EventTranslationContext& context) {
    std::string expanded = context.expand_functions
        ? context.expand_functions(trim_str(expression))
        : trim_str(expression);
    expanded = replace_caret_with_pow(expanded);
    if (expanded.empty()) return std::nullopt;
    auto tree = parse_math_expr(expanded);
    if (!tree) return std::nullopt;

    std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> visit =
        [&](const MathExprPtr& node) -> std::optional<std::pair<double, double>> {
        if (!node) return std::nullopt;
        if (const auto* num = std::get_if<NumberExpr>(&node->node)) {
            return std::isfinite(num->value)
                ? std::optional<std::pair<double, double>>({0.0, num->value})
                : std::nullopt;
        }
        if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
            if (_is_sbml_time_symbol(sym->name, &context)) {
                return std::make_pair(1.0, 0.0);
            }
            auto val = _native_fold_term_text(sym->name, context);
            if (val.has_value() && std::isfinite(*val)) {
                return std::make_pair(0.0, *val);
            }
            return std::nullopt;
        }
        if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
            if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
            auto inner = visit(un->operand);
            if (!inner.has_value()) return std::nullopt;
            double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
            return std::make_pair(s * inner->first, s * inner->second);
        }
        if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
            auto l = visit(bin->left);
            auto r = visit(bin->right);
            if (!l.has_value() || !r.has_value()) return std::nullopt;
            auto [la, lb] = *l;
            auto [ra, rb] = *r;
            if (bin->op == BinOpKind::Add) return std::make_pair(la + ra, lb + rb);
            if (bin->op == BinOpKind::Sub) return std::make_pair(la - ra, lb - rb);
            if (bin->op == BinOpKind::Mul) {
                if (la != 0.0 && ra != 0.0) return std::nullopt;
                if (la != 0.0) return std::make_pair(la * rb, lb * rb);
                if (ra != 0.0) return std::make_pair(ra * lb, rb * lb);
                return std::make_pair(0.0, lb * rb);
            }
            if (bin->op == BinOpKind::Div) {
                if (ra != 0.0 || rb == 0.0) return std::nullopt;
                return std::make_pair(la / rb, lb / rb);
            }
        }
        return std::nullopt;
    };

    auto res = visit(tree);
    if (!res.has_value() || res->first == 0.0 ||
        !std::isfinite(res->first) || !std::isfinite(res->second)) {
        return std::nullopt;
    }
    return res;
}

bool _native_time_against_static(
    std::string_view left_text,
    std::string_view right_text,
    const EventTranslationContext& context) {
    if (context.scheduled_events_present) {
        return false;
    }
    auto is_time_affine = [&](std::string_view text) {
        std::string stripped = trim_str(_strip_outer_parens(text));
        if (_is_sbml_time_symbol(stripped, &context)) {
            return true;
        }
        return _extract_affine_time(stripped, context).has_value();
    };
    if (is_time_affine(left_text)) {
        return _native_static_text(right_text, context).has_value() ||
               _native_fold_term_text(right_text, context).has_value();
    }
    if (is_time_affine(right_text)) {
        return _native_static_text(left_text, context).has_value() ||
               _native_fold_term_text(left_text, context).has_value();
    }
    return false;
}

std::optional<std::string> _native_time_minus_state_comparison(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view symbol,
    const EventTranslationContext& context) {
    std::string lhs_exp = context.expand_functions
        ? context.expand_functions(trim_str(left_text))
        : trim_str(left_text);
    auto tree = parse_math_expr(lhs_exp);
    if (!tree) return std::nullopt;
    const auto* bin = std::get_if<BinOpExpr>(&tree->node);
    if (!bin || bin->op != BinOpKind::Sub) return std::nullopt;
    const auto* lsym = std::get_if<SymbolExpr>(&bin->left->node);
    const auto* rsym = std::get_if<SymbolExpr>(&bin->right->node);
    if (!lsym || !rsym || !_is_sbml_time_symbol(lsym->name, &context)) {
        return std::nullopt;
    }
    auto state = _native_state_target(rsym->name, context);
    auto static_rhs = _native_static_text(right_text, context);
    if (!state.has_value() || !static_rhs.has_value()) return std::nullopt;
    std::string state_expr = state->observable;
    if (state->volume_observable.has_value() && !state->volume_observable->empty()) {
        state_expr = "(" + state_expr + " / " + *state->volume_observable + ")";
    } else if (state->amount_factor != 1.0) {
        state_expr = "(" + state_expr + " / " + _format_number(state->amount_factor) + ")";
    }
    std::string threshold_text = is_simple_threshold_token(*static_rhs)
        ? *static_rhs
        : ("(" + *static_rhs + ")");
    return "time " + std::string(symbol) + " " + state_expr + " + " + threshold_text;
}

std::optional<std::string> _native_state_minus_time_comparison(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view op_symbol,
    const EventTranslationContext& context) {
    std::string_view flipped;
    if (op_symbol == ">") flipped = "<";
    else if (op_symbol == ">=") flipped = "<=";
    else if (op_symbol == "<") flipped = ">";
    else if (op_symbol == "<=") flipped = ">=";
    else return std::nullopt;

    std::string lhs_exp = context.expand_functions
        ? context.expand_functions(trim_str(left_text))
        : trim_str(left_text);
    auto tree = parse_math_expr(lhs_exp);
    if (!tree) return std::nullopt;
    const auto* bin = std::get_if<BinOpExpr>(&tree->node);
    if (!bin || bin->op != BinOpKind::Sub) return std::nullopt;
    const auto* lsym = std::get_if<SymbolExpr>(&bin->left->node);
    const auto* rsym = std::get_if<SymbolExpr>(&bin->right->node);
    if (!lsym || !rsym || !_is_sbml_time_symbol(rsym->name, &context)) {
        return std::nullopt;
    }
    auto state = _native_state_target(lsym->name, context);
    auto static_rhs = _native_static_text(right_text, context);
    if (!state.has_value() || !static_rhs.has_value()) return std::nullopt;
    std::string state_expr = state->observable;
    if (state->volume_observable.has_value() && !state->volume_observable->empty()) {
        state_expr = "(" + state_expr + " / " + *state->volume_observable + ")";
    } else if (state->amount_factor != 1.0) {
        state_expr = "(" + state_expr + " / " + _format_number(state->amount_factor) + ")";
    }
    return "time " + std::string(flipped) + " " + state_expr + " - (" + *static_rhs + ")";
}

std::optional<std::string> _native_scaled_static(
    std::string_view expression,
    double factor,
    const EventTranslationContext& context) {
    auto static_txt = _native_static_text(expression, context);
    if (!static_txt.has_value()) return std::nullopt;
    if (factor == 1.0) return static_txt;
    return "(" + _format_number(factor) + " * (" + *static_txt + "))";
}

bool _native_piecewise_time_rate_crosses_transversally(
    std::string_view identifier,
    double threshold,
    const SBMLEvent& event,
    const EventTranslationContext& context) {
    if (!std::isfinite(threshold) || !context.resolve_initial_value) return false;
    auto initial = context.resolve_initial_value(std::string(identifier));
    if (!initial.has_value() || !std::isfinite(*initial)) return false;

    std::string explicit_rate;
    if (context.resolve_explicit_rate_rule_expression) {
        auto r = context.resolve_explicit_rate_rule_expression(std::string(identifier));
        if (r.has_value()) explicit_rate = *r;
    }
    if (explicit_rate.empty() && context.resolve_rate_rule_expression_for_event) {
        auto r = context.resolve_rate_rule_expression_for_event(std::string(identifier), event);
        if (r.has_value()) explicit_rate = *r;
    }
    if (explicit_rate.empty()) return false;
    std::string expanded = context.expand_functions
        ? context.expand_functions(explicit_rate)
        : explicit_rate;
    expanded = replace_caret_with_pow(expanded);
    auto rate_ast = parse_math_expr(expanded);
    if (!rate_ast) return false;

    struct TimeInterval {
        std::optional<double> lo;
        std::optional<double> hi;
        double slope = 0.0;
    };
    auto intersect_interval = [](std::optional<double> lo1, std::optional<double> hi1,
                                 std::optional<double> lo2, std::optional<double> hi2)
        -> std::pair<std::optional<double>, std::optional<double>> {
        std::optional<double> lo = lo1;
        if (lo2.has_value() && (!lo.has_value() || *lo2 > *lo)) lo = lo2;
        std::optional<double> hi = hi1;
        if (hi2.has_value() && (!hi.has_value() || *hi2 < *hi)) hi = hi2;
        return {lo, hi};
    };
    auto parse_time_cond = [&](const MathExprPtr& cond_node,
                               std::optional<double>& true_lo, std::optional<double>& true_hi,
                               std::optional<double>& false_lo, std::optional<double>& false_hi,
                               double& bp_out) -> bool {
        if (!cond_node) return false;
        std::string op_name;
        std::string lhs_s;
        std::string rhs_s;
        if (const auto* cmp = std::get_if<CompareExpr>(&cond_node->node)) {
            if (cmp->ops.size() != 1 || cmp->operands.size() != 2) return false;
            lhs_s = unparse_py(cmp->operands[0]);
            rhs_s = unparse_py(cmp->operands[1]);
            switch (cmp->ops[0]) {
                case CmpOpKind::Lt: op_name = "lt"; break;
                case CmpOpKind::Le: op_name = "leq"; break;
                case CmpOpKind::Gt: op_name = "gt"; break;
                case CmpOpKind::Ge: op_name = "geq"; break;
                default: return false;
            }
        } else if (const auto* cc = std::get_if<CallExpr>(&cond_node->node)) {
            if (cc->args.size() != 2) return false;
            op_name = to_lower_str(cc->func);
            if (op_name != "lt" && op_name != "leq" && op_name != "gt" && op_name != "geq") {
                return false;
            }
            lhs_s = unparse_py(cc->args[0]);
            rhs_s = unparse_py(cc->args[1]);
        } else {
            return false;
        }
        auto la = _extract_affine_time(lhs_s, context);
        auto ra = _extract_affine_time(rhs_s, context);
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        if (la.has_value() && !ra.has_value()) {
            auto rv = _native_fold_term_text(rhs_s, context);
            if (!rv.has_value() || !std::isfinite(*rv)) return false;
            a = la->first;
            b = la->second;
            c = *rv;
        } else if (ra.has_value() && !la.has_value()) {
            auto lv = _native_fold_term_text(lhs_s, context);
            if (!lv.has_value() || !std::isfinite(*lv)) return false;
            a = ra->first;
            b = ra->second;
            c = *lv;
            if (op_name == "lt") op_name = "gt";
            else if (op_name == "leq") op_name = "geq";
            else if (op_name == "gt") op_name = "lt";
            else if (op_name == "geq") op_name = "leq";
        } else {
            return false;
        }
        if (a == 0.0) return false;
        double bp = (c - b) / a;
        if (!std::isfinite(bp)) return false;
        bool is_upper = (op_name == "lt" || op_name == "leq");
        if (a < 0.0) is_upper = !is_upper;
        bp_out = bp;
        if (is_upper) {
            true_lo = std::nullopt;
            true_hi = bp;
            false_lo = bp;
            false_hi = std::nullopt;
        } else {
            true_lo = bp;
            true_hi = std::nullopt;
            false_lo = std::nullopt;
            false_hi = bp;
        }
        return true;
    };

    std::vector<TimeInterval> intervals;
    std::vector<double> breakpoints;
    std::function<bool(const MathExprPtr&, std::optional<double>, std::optional<double>)> collect =
        [&](const MathExprPtr& node, std::optional<double> lo, std::optional<double> hi) -> bool {
        if (!node) return false;
        if (const auto* call = std::get_if<CallExpr>(&node->node)) {
            std::string fn = to_lower_str(call->func);
            if ((fn == "if" || fn == "_event_if") && call->args.size() == 3) {
                std::optional<double> tlo, thi, flo, fhi;
                double bp = 0.0;
                if (!parse_time_cond(call->args[0], tlo, thi, flo, fhi, bp)) return false;
                breakpoints.push_back(bp);
                auto [n_tlo, n_thi] = intersect_interval(lo, hi, tlo, thi);
                auto [n_flo, n_fhi] = intersect_interval(lo, hi, flo, fhi);
                return collect(call->args[1], n_tlo, n_thi) &&
                       collect(call->args[2], n_flo, n_fhi);
            }
            if (fn == "piecewise" && call->args.size() >= 3 && (call->args.size() % 2 == 1)) {
                std::optional<double> rem_lo = lo;
                std::optional<double> rem_hi = hi;
                for (std::size_t i = 0; i + 1 < call->args.size(); i += 2) {
                    std::optional<double> tlo, thi, flo, fhi;
                    double bp = 0.0;
                    if (!parse_time_cond(call->args[i + 1], tlo, thi, flo, fhi, bp)) return false;
                    breakpoints.push_back(bp);
                    auto [n_tlo, n_thi] = intersect_interval(rem_lo, rem_hi, tlo, thi);
                    if (!collect(call->args[i], n_tlo, n_thi)) return false;
                    auto [n_flo, n_fhi] = intersect_interval(rem_lo, rem_hi, flo, fhi);
                    rem_lo = n_flo;
                    rem_hi = n_fhi;
                }
                return collect(call->args.back(), rem_lo, rem_hi);
            }
        }
        if (const auto* ife = std::get_if<IfExpr>(&node->node)) {
            std::optional<double> tlo, thi, flo, fhi;
            double bp = 0.0;
            if (!parse_time_cond(ife->test, tlo, thi, flo, fhi, bp)) return false;
            breakpoints.push_back(bp);
            auto [n_tlo, n_thi] = intersect_interval(lo, hi, tlo, thi);
            auto [n_flo, n_fhi] = intersect_interval(lo, hi, flo, fhi);
            return collect(ife->body, n_tlo, n_thi) &&
                   collect(ife->orelse, n_flo, n_fhi);
        }
        auto val = _native_fold_term_text(unparse_py(node), context);
        if (!val.has_value() || !std::isfinite(*val)) return false;
        intervals.push_back(TimeInterval{lo, hi, *val});
        return true;
    };

    if (!collect(rate_ast, std::nullopt, std::nullopt) || intervals.size() < 2) {
        return false;
    }
    for (const auto& iv : intervals) {
        if (iv.lo.has_value() && iv.hi.has_value() && *iv.lo >= *iv.hi) continue;
        if (std::abs(iv.slope) <= 1e-15) return false;
    }
    std::vector<double> sorted_bps;
    for (double bp : breakpoints) {
        if (bp > 0.0) sorted_bps.push_back(bp);
    }
    std::sort(sorted_bps.begin(), sorted_bps.end());
    sorted_bps.erase(std::unique(sorted_bps.begin(), sorted_bps.end()), sorted_bps.end());
    double cur_t = 0.0;
    double cur_val = *initial;
    for (double bp : sorted_bps) {
        double mid = 0.5 * (cur_t + bp);
        bool found = false;
        double slope = 0.0;
        for (const auto& iv : intervals) {
            if ((!iv.lo.has_value() || mid >= *iv.lo) &&
                (!iv.hi.has_value() || mid <= *iv.hi)) {
                slope = iv.slope;
                found = true;
                break;
            }
        }
        if (!found) return false;
        cur_val += slope * (bp - cur_t);
        cur_t = bp;
        if (std::abs(cur_val - threshold) <= 1e-12) return false;
    }
    return true;
}

bool _native_state_is_monotone(
    std::string_view identifier,
    const SBMLEvent& event,
    const EventTranslationContext& context,
    std::optional<double> threshold) {
    std::set<std::string> visited;
    return native_state_is_monotone_impl(identifier, event, context, threshold, visited);
}

std::string _normalize_native_trigger_boolean(
    std::string_view trigger,
    const EventTranslationContext& context) {
    std::string text = _strip_outer_parens(trim_str(trigger));
    if (text.empty()) return text;
    if (auto inner_opt = match_single_call(text, "not"); inner_opt.has_value()) {
        std::string inner = *inner_opt;
        if (auto inner_not = match_single_call(inner, "not"); inner_not.has_value()) {
            return _normalize_native_trigger_boolean(*inner_not, context);
        }
        if (auto or_inner = match_single_call(inner, "or"); or_inner.has_value()) {
            auto or_terms = _split_arguments(*or_inner);
            if (or_terms.has_value() && or_terms->size() >= 2) {
                std::string out = "and(";
                for (std::size_t i = 0; i < or_terms->size(); ++i) {
                    if (i > 0) out += ", ";
                    out += _normalize_native_trigger_boolean("not(" + (*or_terms)[i] + ")", context);
                }
                out += ")";
                return _normalize_native_trigger_boolean(out, context);
            }
        }
        std::string complemented = _events_complement_negated_comparison(text);
        if (complemented != text) return complemented;
    }
    if (auto or_inner = match_single_call(text, "or"); or_inner.has_value()) {
        auto or_terms = _split_arguments(*or_inner);
        if (or_terms.has_value() && or_terms->size() >= 2) {
            std::vector<std::string> remaining;
            bool short_circuit_true = false;
            for (const auto& term : *or_terms) {
                std::string norm_t = _normalize_native_trigger_boolean(term, context);
                auto cmp = _match_comparison_call(norm_t);
                if (!cmp.has_value()) cmp = _match_equality_call(norm_t);
                if (cmp.has_value()) {
                    auto args = _split_arguments(cmp->second);
                    if (args.has_value() && args->size() == 2) {
                        auto lv = _native_fold_term_text((*args)[0], context);
                        auto rv = _native_fold_term_text((*args)[1], context);
                        if (lv.has_value() && rv.has_value() &&
                            std::isfinite(*lv) && std::isfinite(*rv)) {
                            std::optional<bool> holds;
                            const std::string& op = cmp->first;
                            if (op == "gt") holds = (*lv > *rv);
                            else if (op == "geq") holds = (*lv >= *rv);
                            else if (op == "lt") holds = (*lv < *rv);
                            else if (op == "leq") holds = (*lv <= *rv);
                            else if (op == "eq") holds = (*lv == *rv);
                            else if (op == "neq") holds = (*lv != *rv);
                            if (holds == false) continue;
                            if (holds == true) {
                                short_circuit_true = true;
                                break;
                            }
                        }
                    }
                }
                remaining.push_back(std::move(norm_t));
            }
            if (short_circuit_true) return text;
            if (remaining.size() == 1) return remaining[0];
        }
    }
    auto and_terms = _split_call_arguments(text);
    if (and_terms.has_value() && and_terms->size() >= 2) {
        std::vector<std::string> flattened;
        for (const auto& term : *and_terms) {
            std::string norm_t = _normalize_native_trigger_boolean(term, context);
            auto sub_terms = _split_call_arguments(norm_t);
            if (sub_terms.has_value() && sub_terms->size() >= 2) {
                flattened.insert(flattened.end(), sub_terms->begin(), sub_terms->end());
            } else {
                flattened.push_back(std::move(norm_t));
            }
        }
        std::string out = "and(";
        for (std::size_t i = 0; i < flattened.size(); ++i) {
            if (i > 0) out += ", ";
            out += flattened[i];
        }
        out += ")";
        return out;
    }
    return text;
}

std::optional<std::string> _native_comparison_expression(
    std::string_view left_text,
    std::string_view right_text,
    std::string_view op,
    const SBMLEvent& /*event*/,
    const EventTranslationContext& context) {
    auto oit = native_comparison_operators().find(std::string(op));
    if (oit == native_comparison_operators().end()) return std::nullopt;
    const std::string& symbol = oit->second;
    auto left_state = _native_state_target(left_text, context);
    auto right_state = _native_state_target(right_text, context);
    if (left_state.has_value() && right_state.has_value()) {
        if (left_state->volume_observable == right_state->volume_observable &&
            left_state->amount_factor == right_state->amount_factor) {
            return left_state->observable + " " + symbol + " " + right_state->observable;
        }
        if ((!left_state->volume_observable.has_value() || left_state->volume_observable->empty()) &&
            (!right_state->volume_observable.has_value() || right_state->volume_observable->empty()) &&
            left_state->amount_factor > 0.0 &&
            right_state->amount_factor > 0.0) {
            return "(" + _format_number(right_state->amount_factor) + " * " +
                   left_state->observable + ") " + symbol + " (" +
                   _format_number(left_state->amount_factor) + " * " +
                   right_state->observable + ")";
        }
        return std::nullopt;
    }
    if (left_state.has_value()) {
        if (left_state->volume_observable.has_value() && !left_state->volume_observable->empty()) {
            auto static_rhs = _native_static_text(right_text, context);
            if (static_rhs.has_value()) {
                return left_state->observable + " " + symbol + " ((" + *static_rhs + ") * " +
                       *left_state->volume_observable + ")";
            }
        } else {
            auto scaled = _native_scaled_static(right_text, left_state->amount_factor, context);
            if (scaled.has_value()) {
                return left_state->observable + " " + symbol + " " + *scaled;
            }
        }
    } else if (right_state.has_value()) {
        if (right_state->volume_observable.has_value() && !right_state->volume_observable->empty()) {
            auto static_lhs = _native_static_text(left_text, context);
            if (static_lhs.has_value()) {
                return "((" + *static_lhs + ") * " + *right_state->volume_observable + ") " +
                       symbol + " " + right_state->observable;
            }
        } else {
            auto scaled = _native_scaled_static(left_text, right_state->amount_factor, context);
            if (scaled.has_value()) {
                return *scaled + " " + symbol + " " + right_state->observable;
            }
        }
    }
    auto time_rewrite = _native_time_minus_state_comparison(left_text, right_text, symbol, context);
    if (!time_rewrite.has_value()) {
        time_rewrite = _native_state_minus_time_comparison(left_text, right_text, symbol, context);
    }
    if (time_rewrite.has_value()) return time_rewrite;

    auto left_dyn = _native_continuous_expression(left_text, context, false, false, nullptr);
    auto right_dyn = _native_continuous_expression(right_text, context, false, false, nullptr);
    if (!left_dyn.has_value()) {
        auto s = _native_static_text(left_text, context);
        if (s.has_value()) left_dyn = std::make_tuple(*s, false, false);
    }
    if (!right_dyn.has_value()) {
        auto s = _native_static_text(right_text, context);
        if (s.has_value()) right_dyn = std::make_tuple(*s, false, false);
    }
    if (left_dyn.has_value() && right_dyn.has_value() &&
        (std::get<1>(*left_dyn) || std::get<2>(*left_dyn) ||
         std::get<1>(*right_dyn) || std::get<2>(*right_dyn))) {
        return std::get<0>(*left_dyn) + " " + symbol + " " + std::get<0>(*right_dyn);
    }
    return std::nullopt;
}

bool _native_is_clock_window(
    std::string_view trigger,
    const EventTranslationContext& context) {
    auto terms = _split_call_arguments(trim_str(trigger));
    if (!terms.has_value() || terms->size() < 2) return false;
    for (const auto& term : *terms) {
        auto cmp = _match_comparison_call(term);
        if (!cmp.has_value()) return false;
        auto args = _split_arguments(cmp->second);
        if (!args.has_value() || args->size() != 2) return false;
        std::string lt = _strip_outer_parens((*args)[0]);
        std::string rt = _strip_outer_parens((*args)[1]);
        if (!_native_time_against_static(lt, rt, context)) return false;
    }
    return true;
}

std::optional<std::string> _native_conjunction_expression(
    std::string_view trigger,
    const SBMLEvent& event,
    const EventTranslationContext& context) {
    auto terms = _split_call_arguments(trim_str(trigger));
    if (!terms.has_value() || terms->size() < 2) return std::nullopt;
    bool has_dynamic_delay = event.delay.has_value() && !event.delay->empty() &&
                             !_native_fold_term_text(*event.delay, context).has_value();
    bool keep_native_window =
        (event.trigger_persistent == std::optional<bool>(false) && has_dynamic_delay) ||
        !context.horizon_specified;
    std::string meth_l = to_lower_str(context.method.empty() ? "ode" : context.method);
    if (meth_l != "ssa" && meth_l != "stochastic" && !keep_native_window &&
        _native_is_clock_window(trigger, context)) {
        return std::nullopt;
    }
    std::vector<std::string> rendered;
    for (const auto& term : *terms) {
        auto cmp = _match_comparison_call(term);
        if (!cmp.has_value()) cmp = _match_equality_call(term);
        if (!cmp.has_value()) return std::nullopt;
        const std::string& op = cmp->first;
        if (native_comparison_operators().count(op) == 0) return std::nullopt;
        auto args = _split_arguments(cmp->second);
        if (!args.has_value() || args->size() != 2) return std::nullopt;
        std::string lt = _strip_outer_parens((*args)[0]);
        std::string rt = _strip_outer_parens((*args)[1]);
        auto expr = _native_comparison_expression(lt, rt, op, event, context);
        if (!expr.has_value()) {
            auto lv = _native_fold_term_text(lt, context);
            auto rv = _native_fold_term_text(rt, context);
            if (lv.has_value() && rv.has_value() &&
                std::isfinite(*lv) && std::isfinite(*rv)) {
                std::optional<bool> holds;
                if (op == "gt") holds = (*lv > *rv);
                else if (op == "geq") holds = (*lv >= *rv);
                else if (op == "lt") holds = (*lv < *rv);
                else if (op == "leq") holds = (*lv <= *rv);
                else if (op == "eq") holds = (*lv == *rv);
                else if (op == "neq") holds = (*lv != *rv);
                if (holds == true) continue;
            }
            return std::nullopt;
        }
        rendered.push_back("(" + *expr + ")");
    }
    if (rendered.empty()) return std::nullopt;
    if (rendered.size() == 1) {
        return rendered[0].substr(1, rendered[0].size() - 2);
    }
    std::string out;
    for (std::size_t i = 0; i < rendered.size(); ++i) {
        if (i > 0) out += " && ";
        out += rendered[i];
    }
    return out;
}

std::optional<std::string> _native_trigger_expression(
    const SBMLEvent& event,
    const EventTranslationContext& context,
    bool instantaneous) {
    std::string normalized = _normalize_native_trigger_boolean(event.trigger, context);
    if (auto conj = _native_conjunction_expression(normalized, event, context); conj.has_value()) {
        return conj;
    }
    auto cmp = _match_comparison_call(normalized);
    if (!cmp.has_value()) cmp = _match_equality_call(normalized);
    if (!cmp.has_value()) return std::nullopt;
    const std::string& op = cmp->first;
    auto args = _split_arguments(cmp->second);
    if (!args.has_value() || args->size() != 2) return std::nullopt;
    std::string lt = _strip_outer_parens((*args)[0]);
    std::string rt = _strip_outer_parens((*args)[1]);
    std::string meth_l = to_lower_str(context.method.empty() ? "ode" : context.method);
    bool stochastic = (meth_l == "ssa" || meth_l == "stochastic");
    if (op == "eq") {
        if (_native_time_against_static(lt, rt, context)) {
            auto la = _extract_affine_time(lt, context);
            auto ra = _extract_affine_time(rt, context);
            std::optional<double> instant;
            if (la.has_value() && !ra.has_value()) {
                auto rv = _native_fold_term_text(rt, context);
                if (rv.has_value() && std::isfinite(*rv)) {
                    instant = (*rv - la->second) / la->first;
                }
            } else if (ra.has_value() && !la.has_value()) {
                auto lv = _native_fold_term_text(lt, context);
                if (lv.has_value() && std::isfinite(*lv)) {
                    instant = (*lv - ra->second) / ra->first;
                }
            }
            if (instant.has_value() && std::isfinite(*instant)) {
                if (!instantaneous) return std::nullopt;
                if (*instant > 0.0) return "time >= " + _format_number(*instant);
                if (*instant == 0.0) return std::string("time <= 0");
            }
            return std::nullopt;
        }
        if (stochastic) {
            auto ge = _native_comparison_expression(lt, rt, "geq", event, context);
            auto le = _native_comparison_expression(lt, rt, "leq", event, context);
            if (ge.has_value() && le.has_value()) {
                return "(" + *ge + ") && (" + *le + ")";
            }
        }
        return std::nullopt;
    }
    if (native_comparison_operators().count(op) == 0) return std::nullopt;
    if (op == "geq") {
        std::string exp_lt = context.expand_functions ? context.expand_functions(lt) : lt;
        auto lnode = parse_math_expr(exp_lt);
        if (lnode) {
            if (const auto* call = std::get_if<CallExpr>(&lnode->node)) {
                if (to_lower_str(call->func) == "floor" && call->args.size() == 1) {
                    auto thresh = _native_fold_term_text(rt, context);
                    auto inner = _native_continuous_expression(unparse_py(call->args[0]), context);
                    if (thresh.has_value() && std::isfinite(*thresh) &&
                        std::trunc(*thresh) == *thresh && inner.has_value() &&
                        (std::get<1>(*inner) || std::get<2>(*inner))) {
                        auto static_t = _native_static_text(rt, context);
                        if (static_t.has_value()) {
                            return std::get<0>(*inner) + " >= " + *static_t;
                        }
                    }
                }
            }
        }
    }
    const std::string& sym_op = native_comparison_operators().at(op);
    if (!stochastic && (op == "leq" || op == "geq") &&
        !_native_time_against_static(lt, rt, context) &&
        !_native_time_minus_state_comparison(lt, rt, sym_op, context).has_value() &&
        !_native_state_minus_time_comparison(lt, rt, sym_op, context).has_value()) {
        auto left_state = parse_math_expr(lt);
        auto right_state = parse_math_expr(rt);
        auto left_threshold = _native_fold_term_text(rt, context);
        auto right_threshold = _native_fold_term_text(lt, context);
        bool transversal_oscillator = false;
        if (left_state) {
            if (const auto* s = std::get_if<SymbolExpr>(&left_state->node)) {
                if (s->name.rfind("__trig_osc_", 0) == 0 && left_threshold.has_value() &&
                    1.0 < *left_threshold && *left_threshold < 3.0) {
                    transversal_oscillator = true;
                }
            }
        }
        if (!transversal_oscillator && right_state) {
            if (const auto* s = std::get_if<SymbolExpr>(&right_state->node)) {
                if (s->name.rfind("__trig_osc_", 0) == 0 && right_threshold.has_value() &&
                    1.0 < *right_threshold && *right_threshold < 3.0) {
                    transversal_oscillator = true;
                }
            }
        }
        auto affine_single_state = [&](const MathExprPtr& n, auto& self)
            -> std::optional<std::tuple<std::string, double, double>> {
            if (!n) return std::nullopt;
            if (const auto* s = std::get_if<SymbolExpr>(&n->node)) {
                return std::make_tuple(s->name, 1.0, 0.0);
            }
            if (const auto* u = std::get_if<UnaryOpExpr>(&n->node)) {
                if (u->op != UnaryOpKind::Plus && u->op != UnaryOpKind::Minus) return std::nullopt;
                auto inner = self(u->operand, self);
                if (!inner.has_value()) return std::nullopt;
                double sg = (u->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                return std::make_tuple(std::get<0>(*inner), sg * std::get<1>(*inner),
                                       sg * std::get<2>(*inner));
            }
            if (const auto* b = std::get_if<BinOpExpr>(&n->node)) {
                auto lf = _native_fold_term(b->left, context);
                auto rf = _native_fold_term(b->right, context);
                if (b->op == BinOpKind::Add || b->op == BinOpKind::Sub) {
                    double sg = (b->op == BinOpKind::Add) ? 1.0 : -1.0;
                    if (lf.has_value() && std::isfinite(*lf)) {
                        auto inner = self(b->right, self);
                        if (inner.has_value()) {
                            return std::make_tuple(std::get<0>(*inner), sg * std::get<1>(*inner),
                                                   *lf + sg * std::get<2>(*inner));
                        }
                    }
                    if (rf.has_value() && std::isfinite(*rf)) {
                        auto inner = self(b->left, self);
                        if (inner.has_value()) {
                            return std::make_tuple(std::get<0>(*inner), std::get<1>(*inner),
                                                   std::get<2>(*inner) + sg * (*rf));
                        }
                    }
                } else if (b->op == BinOpKind::Mul) {
                    if (lf.has_value() && std::isfinite(*lf) && *lf != 0.0) {
                        auto inner = self(b->right, self);
                        if (inner.has_value()) {
                            return std::make_tuple(std::get<0>(*inner), (*lf) * std::get<1>(*inner),
                                                   (*lf) * std::get<2>(*inner));
                        }
                    }
                    if (rf.has_value() && std::isfinite(*rf) && *rf != 0.0) {
                        auto inner = self(b->left, self);
                        if (inner.has_value()) {
                            return std::make_tuple(std::get<0>(*inner), (*rf) * std::get<1>(*inner),
                                                   (*rf) * std::get<2>(*inner));
                        }
                    }
                } else if (b->op == BinOpKind::Div) {
                    if (rf.has_value() && std::isfinite(*rf) && *rf != 0.0) {
                        auto inner = self(b->left, self);
                        if (inner.has_value()) {
                            return std::make_tuple(std::get<0>(*inner), std::get<1>(*inner) / (*rf),
                                                   std::get<2>(*inner) / (*rf));
                        }
                    }
                }
            }
            return std::nullopt;
        };
        auto left_aff = affine_single_state(left_state, affine_single_state);
        auto right_aff = affine_single_state(right_state, affine_single_state);
        bool monotone_crossing = transversal_oscillator;
        if (!monotone_crossing && left_aff.has_value() && std::get<1>(*left_aff) != 0.0 &&
            _native_static_text(rt, context).has_value()) {
            std::optional<double> thr;
            if (left_threshold.has_value()) {
                thr = (*left_threshold - std::get<2>(*left_aff)) / std::get<1>(*left_aff);
            }
            if (_native_state_is_monotone(std::get<0>(*left_aff), event, context, thr)) {
                monotone_crossing = true;
            }
        }
        if (!monotone_crossing && right_aff.has_value() && std::get<1>(*right_aff) != 0.0 &&
            _native_static_text(lt, context).has_value()) {
            std::optional<double> thr;
            if (right_threshold.has_value()) {
                thr = (*right_threshold - std::get<2>(*right_aff)) / std::get<1>(*right_aff);
            }
            if (_native_state_is_monotone(std::get<0>(*right_aff), event, context, thr)) {
                monotone_crossing = true;
            }
        }
        if (!monotone_crossing) {
            std::optional<std::string> ev_only_param;
            if (left_state) {
                if (const auto* s = std::get_if<SymbolExpr>(&left_state->node)) {
                    if (context.is_param && context.is_param(s->name)) ev_only_param = s->name;
                }
            }
            if (!ev_only_param.has_value() && right_state) {
                if (const auto* s = std::get_if<SymbolExpr>(&right_state->node)) {
                    if (context.is_param && context.is_param(s->name)) ev_only_param = s->name;
                }
            }
            std::optional<std::string> rate;
            if (ev_only_param.has_value() && context.resolve_rate_rule_expression_for_event) {
                rate = context.resolve_rate_rule_expression_for_event(*ev_only_param, event);
            }
            if (!rate.has_value() ||
                _native_fold_term_text(*rate, context) != std::optional<double>(0.0)) {
                return std::nullopt;
            }
        }
    }
    return _native_comparison_expression(lt, rt, op, event, context);
}

std::optional<double> _native_fold_term(
    const MathExprPtr& node,
    const EventTranslationContext& context) {
    if (!node) return std::nullopt;
    std::string text = unparse_py(node);
    return _native_fold_term_text(text, context);
}

std::optional<double> _native_fold_term_text(
    std::string_view text,
    const EventTranslationContext& context) {
    std::string trimmed = trim_str(text);
    if (trimmed.empty()) return std::nullopt;
    std::string expanded = context.expand_functions
        ? context.expand_functions(trimmed)
        : trimmed;
    for (const auto& run : expr_id_runs(expanded)) {
        if ((context.resolve_native_state && context.resolve_native_state(run).has_value()) ||
            _is_sbml_time_symbol(run, &context)) {
            return std::nullopt;
        }
    }
    auto resolve = [&](std::string_view identifier) -> std::optional<double> {
        std::string id(identifier);
        if ((context.resolve_native_state && context.resolve_native_state(id).has_value()) ||
            _is_sbml_time_symbol(id, &context)) {
            return std::nullopt;
        }
        if (context.resolve_static_compartment_volume) {
            if (auto vol = context.resolve_static_compartment_volume(id); vol.has_value()) {
                return vol;
            }
        }
        if (context.is_compile_time_constant && context.is_compile_time_constant(id) &&
            context.resolve_param) {
            return context.resolve_param(id);
        }
        if (context.resolve_constant) {
            return context.resolve_constant(id);
        }
        return std::nullopt;
    };
    return fold_numeric(expanded, resolve);
}

std::optional<std::string> _native_value_expression(
    std::string_view expression,
    const NativeStateTarget& target,
    const EventTranslationContext& context) {
    std::string text = trim_str(expression);
    if (text.empty()) return std::nullopt;
    auto continuous = _native_continuous_expression(text, context, true, true, nullptr);
    if (!continuous.has_value()) {
        continuous = _native_piecewise_value_expression(text, context);
    }
    if (continuous.has_value()) {
        const std::string& rendered = std::get<0>(*continuous);
        if (target.volume_observable.has_value() && !target.volume_observable->empty()) {
            return "(" + rendered + ") * " + *target.volume_observable;
        }
        if (target.amount_factor != 1.0) {
            return "(" + rendered + ") * " + _format_number(target.amount_factor);
        }
        return rendered;
    }
    if (target.volume_observable.has_value() && !target.volume_observable->empty() &&
        text.find("distrib_") == std::string::npos) {
        auto folded = _native_fold_term_text(text, context);
        if (folded.has_value() && std::isfinite(*folded)) {
            return "(" + _format_number(*folded) + ") * " + *target.volume_observable;
        }
        auto static_txt = _native_static_text(text, context);
        if (static_txt.has_value()) {
            return "(" + *static_txt + ") * " + *target.volume_observable;
        }
        return std::nullopt;
    }
    std::string expanded = context.expand_functions ? context.expand_functions(text) : text;
    auto tree = parse_math_expr(replace_caret_with_pow(expanded));
    if (!tree) return std::nullopt;
    auto terms = native_additive_terms(tree);
    if (!terms.has_value()) return std::nullopt;
    std::vector<std::string> rendered;
    for (const auto& [sgn, node] : *terms) {
        auto term = native_term_expression(1, node, target, context);
        if (!term.has_value()) return std::nullopt;
        std::string safe_term = (!term->empty() && term->front() == '-')
            ? ("(" + *term + ")")
            : *term;
        if (rendered.empty()) {
            rendered.push_back(sgn > 0 ? *term : ("-(" + *term + ")"));
        } else {
            rendered.push_back(std::string(sgn > 0 ? " + " : " - ") + safe_term);
        }
    }
    if (rendered.empty()) return std::nullopt;
    std::string joined;
    for (const auto& p : rendered) joined += p;
    return joined;
}

std::optional<double> _native_fixed_trigger_instant(
    std::string_view trigger,
    const EventTranslationContext& context) {
    auto cmp = _match_comparison_call(trim_str(trigger));
    if (!cmp.has_value()) return std::nullopt;
    const std::string& op = cmp->first;
    if (native_comparison_operators().count(op) == 0) return std::nullopt;
    auto args = _split_arguments(cmp->second);
    if (!args.has_value() || args->size() != 2) return std::nullopt;
    std::string lt = _strip_outer_parens((*args)[0]);
    std::string rt = _strip_outer_parens((*args)[1]);
    auto la = _extract_affine_time(lt, context);
    auto ra = _extract_affine_time(rt, context);
    if (la.has_value() == ra.has_value()) return std::nullopt;
    double slope = 0.0;
    double value = 0.0;
    if (la.has_value()) {
        auto other_val = _native_fold_term_text(rt, context);
        if (!other_val.has_value() || !std::isfinite(*other_val)) return std::nullopt;
        slope = la->first;
        value = (*other_val - la->second) / slope;
    } else {
        auto other_val = _native_fold_term_text(lt, context);
        if (!other_val.has_value() || !std::isfinite(*other_val)) return std::nullopt;
        slope = ra->first;
        value = (*other_val - ra->second) / slope;
    }
    if (!std::isfinite(value)) return std::nullopt;
    if (op == "gt" || op == "lt") {
        bool eff_lt = (slope > 0.0) ? (op == "lt") : (op == "gt");
        value += eff_lt ? -1e-9 : 1e-9;
    }
    return value;
}

bool _is_ssa_affine_trigger_expression(
    std::string_view trigger,
    const std::set<std::string>& continuous_observables) {
    if (continuous_observables.empty()) return true;
    auto parsed = parse_math_expr(replace_caret_with_pow(trim_str(trigger)));
    if (!parsed) return false;
    auto contains_cont = [&](const MathExprPtr& node, auto& self) -> bool {
        if (!node) return false;
        if (const auto* s = std::get_if<SymbolExpr>(&node->node)) {
            return continuous_observables.count(s->name) > 0;
        }
        if (const auto* u = std::get_if<UnaryOpExpr>(&node->node)) return self(u->operand, self);
        if (const auto* b = std::get_if<BinOpExpr>(&node->node)) {
            return self(b->left, self) || self(b->right, self);
        }
        if (const auto* c = std::get_if<CompareExpr>(&node->node)) {
            for (const auto& o : c->operands) if (self(o, self)) return true;
            return false;
        }
        if (const auto* bo = std::get_if<BoolOpExpr>(&node->node)) {
            for (const auto& v : bo->values) if (self(v, self)) return true;
            return false;
        }
        if (const auto* call = std::get_if<CallExpr>(&node->node)) {
            for (const auto& a : call->args) if (self(a, self)) return true;
            return false;
        }
        if (const auto* ife = std::get_if<IfExpr>(&node->node)) {
            return self(ife->test, self) || self(ife->body, self) || self(ife->orelse, self);
        }
        return false;
    };
    auto is_affine_cont = [&](const MathExprPtr& node, auto& self) -> bool {
        if (!node) return false;
        if (!contains_cont(node, contains_cont)) return true;
        if (std::holds_alternative<SymbolExpr>(node->node)) return true;
        if (const auto* u = std::get_if<UnaryOpExpr>(&node->node)) {
            return (u->op == UnaryOpKind::Plus || u->op == UnaryOpKind::Minus) &&
                   self(u->operand, self);
        }
        if (const auto* b = std::get_if<BinOpExpr>(&node->node)) {
            if (b->op == BinOpKind::Add || b->op == BinOpKind::Sub) {
                return self(b->left, self) && self(b->right, self);
            }
            if (b->op == BinOpKind::Mul) {
                bool lc = contains_cont(b->left, contains_cont);
                bool rc = contains_cont(b->right, contains_cont);
                if (lc && rc) return false;
                return self(b->left, self) && self(b->right, self);
            }
            if (b->op == BinOpKind::Div) {
                if (contains_cont(b->right, contains_cont)) return false;
                return self(b->left, self);
            }
        }
        return false;
    };
    auto check_node = [&](const MathExprPtr& node, auto& self) -> bool {
        if (!node) return false;
        if (const auto* bo = std::get_if<BoolOpExpr>(&node->node)) {
            if (bo->op != BoolOpKind::And) return false;
            for (const auto& v : bo->values) if (!self(v, self)) return false;
            return true;
        }
        if (const auto* cmp = std::get_if<CompareExpr>(&node->node)) {
            if (cmp->ops.size() != 1 || cmp->operands.size() != 2) return false;
            return is_affine_cont(cmp->operands[0], is_affine_cont) &&
                   is_affine_cont(cmp->operands[1], is_affine_cont);
        }
        return false;
    };
    return check_node(parsed, check_node);
}

std::optional<std::vector<NativeEventEntry>> _lower_native_event(
    const SBMLEvent& event,
    const EventTranslationContext& context) {
    std::string meth_l = to_lower_str(context.method.empty() ? "ode" : context.method);
    bool is_ssa = (meth_l == "ssa" || meth_l == "stochastic");
    std::set<std::string> ssa_continuous_observables;
    if (is_ssa) {
        if (context.has_reaction_reading_rate_rule) return std::nullopt;
        for (const auto& ident : expr_identifiers(event.trigger)) {
            if (!context.resolve_explicit_rate_rule_expression) continue;
            auto explicit_rate = context.resolve_explicit_rate_rule_expression(ident);
            if (!explicit_rate.has_value()) continue;
            auto folded_rate = _native_fold_term_text(*explicit_rate, context);
            if (!folded_rate.has_value() || !std::isfinite(*folded_rate)) {
                if (context.has_reactions) return std::nullopt;
                continue;
            }
            if (*folded_rate != 0.0 && context.resolve_native_state) {
                auto resolved = context.resolve_native_state(ident);
                if (resolved.has_value()) ssa_continuous_observables.insert(resolved->observable);
            }
        }
    }

    std::optional<std::string> priority;
    if (event.priority.has_value() && !event.priority->empty()) {
        auto static_p = _native_fold_term_text(*event.priority, context);
        if (static_p.has_value() && std::isfinite(*static_p)) {
            priority = _format_number(*static_p);
        } else {
            auto dyn_p = _native_continuous_expression(*event.priority, context);
            if (!dyn_p.has_value()) return std::nullopt;
            priority = std::get<0>(*dyn_p);
        }
    }

    std::optional<std::string> delay;
    double delay_seconds = 0.0;
    bool delay_is_dynamic = false;
    if (event.delay.has_value() && !event.delay->empty()) {
        auto static_d = _native_fold_term_text(*event.delay, context);
        if (static_d.has_value()) {
            if (!std::isfinite(*static_d) || *static_d < 0.0) return std::nullopt;
            delay_seconds = *static_d;
            if (*static_d > 0.0) delay = _format_number(*static_d);
        } else {
            auto dyn_d = _native_continuous_expression(*event.delay, context);
            if (!dyn_d.has_value()) return std::nullopt;
            delay = std::get<0>(*dyn_d);
            delay_is_dynamic = true;
        }
    }

    EventTranslationContext trigger_context = context;
    if (context.scheduled_events_present) {
        auto instant = _native_fixed_trigger_instant(event.trigger, context);
        if (instant.has_value()) {
            double exec_instant = *instant + delay_seconds;
            bool distinct = true;
            for (double sched : context.scheduled_execution_times) {
                if (std::abs(exec_instant - sched) <= 1e-9) {
                    distinct = false;
                    break;
                }
            }
            if (distinct) trigger_context.scheduled_events_present = false;
        }
    }

    auto trigger = _native_trigger_expression(event, trigger_context, !delay.has_value());
    std::optional<std::vector<std::pair<std::string, bool>>> pure_time_triggers;
    std::vector<NativeEventEntry> aux_entries;
    std::vector<std::string> or_all_triggers;

    if (!trigger.has_value()) {
        auto disj_parsed = parse_disjunctive_trigger_ast(event.trigger, &trigger_context);
        if (!disj_parsed.has_value()) {
            if (!trigger_context.scheduled_events_present) {
                pure_time_triggers = _pure_time_trigger_crossings(
                    event, trigger_context, delay_seconds, delay_is_dynamic);
            }
            if (!pure_time_triggers.has_value() || pure_time_triggers->empty()) {
                return std::nullopt;
            }
            trigger = (*pure_time_triggers)[0].first;
        } else {
            const auto& [leaves, bool_ast] = *disj_parsed;
            auto ev_key = std::make_pair(event.id, event.trigger);
            auto or_it = context.or_trigger_vars.find(ev_key);
            if (or_it == context.or_trigger_vars.end()) return std::nullopt;
            const auto& [gate_var, leaf_vars] = or_it->second;
            if (leaf_vars.size() != leaves.size()) return std::nullopt;
            auto gate_target = context.resolve_native_state
                ? context.resolve_native_state(gate_var)
                : std::nullopt;
            if (!gate_target.has_value()) return std::nullopt;
            std::vector<NativeStateTarget> leaf_targets;
            std::vector<std::pair<std::string, std::string>> leaf_conditions;
            for (std::size_t idx = 0; idx < leaves.size(); ++idx) {
                const auto& [op_l, lhs_l, rhs_l] = leaves[idx];
                const auto& p_var = leaf_vars[idx];
                auto p_target = context.resolve_native_state
                    ? context.resolve_native_state(p_var)
                    : std::nullopt;
                if (!p_target.has_value()) return std::nullopt;
                auto rise_cond = _native_comparison_expression(
                    lhs_l, rhs_l, op_l, event, trigger_context);
                auto comp_it = comparison_complements().find(op_l);
                if (comp_it == comparison_complements().end()) return std::nullopt;
                auto fall_cond = _native_comparison_expression(
                    lhs_l, rhs_l, comp_it->second, event, trigger_context);
                if (!rise_cond.has_value() || !fall_cond.has_value()) return std::nullopt;
                std::string shifted_fall = _shift_fall_comparison(*fall_cond, rhs_l, trigger_context);
                leaf_targets.push_back(*p_target);
                leaf_conditions.emplace_back(*rise_cond, shifted_fall);
            }
            int gate_num = 0;
            {
                std::size_t pos = gate_var.size();
                while (pos > 0 && std::isdigit(static_cast<unsigned char>(gate_var[pos - 1]))) {
                    --pos;
                }
                if (pos < gate_var.size()) gate_num = std::atoi(gate_var.c_str() + pos);
            }
            int base_idx = gate_num * 64;
            std::string base_id = event.id.empty() ? "event" : event.id;
            for (std::size_t m = 0; m < leaf_targets.size(); ++m) {
                const std::string& p_obs = leaf_targets[m].observable;
                const auto& [rise_cond, fall_cond] = leaf_conditions[m];
                std::string rise_trig = "(" + rise_cond + ") && (" + p_obs + " < 0.5)";
                std::string fall_trig = "(" + fall_cond + ") && (" + p_obs + " > 0.5)";
                or_all_triggers.push_back(rise_trig);
                or_all_triggers.push_back(fall_trig);
                NativeEventEntry r_ent;
                r_ent.identifier = base_id + "__or_rise_" + std::to_string(m);
                r_ent.trigger = rise_trig;
                r_ent.initial_value = false;
                r_ent.persistent = true;
                r_ent.use_values_from_trigger_time = true;
                r_ent.priority = _format_number(1e13 + base_idx + 2 * static_cast<int>(m));
                r_ent.assignments = {{p_obs, "1"}};
                aux_entries.push_back(std::move(r_ent));

                NativeEventEntry f_ent;
                f_ent.identifier = base_id + "__or_fall_" + std::to_string(m);
                f_ent.trigger = fall_trig;
                f_ent.initial_value = false;
                f_ent.persistent = true;
                f_ent.use_values_from_trigger_time = true;
                f_ent.priority = _format_number(1e13 + base_idx + 2 * static_cast<int>(m) + 1);
                f_ent.assignments = {{p_obs, "0"}};
                aux_entries.push_back(std::move(f_ent));
            }
            std::vector<std::string> leaf_obs_names;
            for (const auto& lt : leaf_targets) leaf_obs_names.push_back(lt.observable);
            std::string d_expr = _render_disjunctive_formula(bool_ast, leaf_obs_names);
            const std::string& gate_obs = gate_target->observable;
            std::string gate_trig;
            bool gate_pers;
            std::string gate_id;
            if (event.trigger_initial_value == std::optional<bool>(false)) {
                gate_trig = "(time >= 0) && (" + gate_obs + " < 0.5)";
                gate_pers = true;
                gate_id = base_id + "__or_gate";
            } else {
                gate_trig = "((" + d_expr + ") < 0.5) && (" + gate_obs + " < 0.5)";
                gate_pers = false;
                gate_id = base_id + "__or_arm";
            }
            NativeEventEntry g_ent;
            g_ent.identifier = gate_id;
            g_ent.trigger = gate_trig;
            g_ent.initial_value = false;
            g_ent.persistent = gate_pers;
            g_ent.use_values_from_trigger_time = true;
            g_ent.priority = _format_number(1e12 + base_idx);
            g_ent.assignments = {{gate_obs, "1"}};
            aux_entries.push_back(std::move(g_ent));

            trigger = "(" + gate_obs + " >= 0.5) && ((" + d_expr + ") >= 0.5)";
            or_all_triggers.push_back(gate_trig);
            or_all_triggers.push_back(*trigger);
        }
    }
    if (!trigger.has_value()) return std::nullopt;

    if (is_ssa && context.has_reactions && !ssa_continuous_observables.empty()) {
        std::vector<std::string> check_trigs =
            or_all_triggers.empty() ? std::vector<std::string>{*trigger} : or_all_triggers;
        for (const auto& tr : check_trigs) {
            if (!_is_ssa_affine_trigger_expression(tr, ssa_continuous_observables)) {
                return std::nullopt;
            }
        }
    }

    struct ResolvedAssign {
        std::string variable;
        std::string expression;
        std::optional<NativeStateTarget> target;
        std::optional<std::string> parameter;
    };
    std::vector<ResolvedAssign> resolved_assignments;
    for (const auto& assignment : event.assignments) {
        auto [var, expr] = _event_assignment(assignment);
        auto target = context.resolve_native_state
            ? context.resolve_native_state(var)
            : std::nullopt;
        if (!target.has_value()) {
            auto param = context.resolve_native_parameter
                ? context.resolve_native_parameter(var)
                : std::nullopt;
            if (!param.has_value()) return std::nullopt;
            resolved_assignments.push_back({var, expr, std::nullopt, param});
        } else {
            resolved_assignments.push_back({var, expr, target, std::nullopt});
        }
    }
    if (resolved_assignments.empty()) return std::nullopt;

    bool use_trigger_values = (event.use_values_from_trigger_time != std::optional<bool>(false));
    bool needs_exec_volume_scale = delay.has_value() && use_trigger_values;
    if (needs_exec_volume_scale) {
        bool any_vol = false;
        for (const auto& ra : resolved_assignments) {
            if (ra.target.has_value() && ra.target->volume_observable.has_value() &&
                !ra.target->volume_observable->empty()) {
                any_vol = true;
                break;
            }
        }
        needs_exec_volume_scale = any_vol;
    }
    if (needs_exec_volume_scale) {
        auto ev_key = std::make_tuple(
            event.id, event.trigger, event.delay.value_or(""));
        auto snap_it = context.delayed_volume_snapshots.find(ev_key);
        if (snap_it == context.delayed_volume_snapshots.end()) return std::nullopt;
        const auto& [arm_var, snap_vars] = snap_it->second;
        auto arm_target = context.resolve_native_state
            ? context.resolve_native_state(arm_var)
            : std::nullopt;
        if (!arm_target.has_value() || snap_vars.size() != resolved_assignments.size()) {
            return std::nullopt;
        }
        std::vector<std::pair<std::string, std::string>> trigger_assignments;
        std::vector<std::pair<std::string, std::string>> apply_assignments;
        std::vector<std::optional<NativeStateTarget>> snap_targets;
        for (std::size_t i = 0; i < resolved_assignments.size(); ++i) {
            if (!resolved_assignments[i].target.has_value()) {
                snap_targets.push_back(std::nullopt);
                continue;
            }
            auto st = context.resolve_native_state(snap_vars[i]);
            if (!st.has_value()) return std::nullopt;
            snap_targets.push_back(st);
        }
        for (std::size_t i = 0; i < resolved_assignments.size(); ++i) {
            const auto& ra = resolved_assignments[i];
            if (!ra.target.has_value()) {
                auto fp = _native_fold_term_text(ra.expression, context);
                if (!fp.has_value() || !std::isfinite(*fp)) return std::nullopt;
                apply_assignments.emplace_back(*ra.parameter, _format_number(*fp));
                continue;
            }
            const auto& snap_target = *snap_targets[i];
            if (ra.target->volume_observable.has_value() && !ra.target->volume_observable->empty()) {
                NativeStateTarget unscaled = *ra.target;
                unscaled.volume_observable.reset();
                unscaled.amount_factor = 1.0;
                auto snap_expr = _native_value_expression(ra.expression, unscaled, context);
                if (!snap_expr.has_value()) return std::nullopt;
                trigger_assignments.emplace_back(snap_target.observable, *snap_expr);
                apply_assignments.emplace_back(
                    ra.target->observable,
                    "(" + snap_target.observable + ") * " + *ra.target->volume_observable);
            } else {
                auto snap_expr = _native_value_expression(ra.expression, *ra.target, context);
                if (!snap_expr.has_value()) return std::nullopt;
                trigger_assignments.emplace_back(snap_target.observable, *snap_expr);
                apply_assignments.emplace_back(ra.target->observable, snap_target.observable);
            }
        }
        trigger_assignments.emplace_back(arm_target->observable, "1");
        apply_assignments.emplace_back(arm_target->observable, "0");

        std::vector<NativeEventEntry> out = std::move(aux_entries);
        NativeEventEntry main_ent;
        main_ent.identifier = event.id.empty() ? "event" : event.id;
        main_ent.trigger = *trigger;
        main_ent.initial_value = (event.trigger_initial_value != std::optional<bool>(false));
        main_ent.persistent = (event.trigger_persistent != std::optional<bool>(false));
        main_ent.use_values_from_trigger_time = true;
        main_ent.delay = delay;
        main_ent.priority = priority;
        main_ent.assignments = std::move(trigger_assignments);
        out.push_back(std::move(main_ent));

        NativeEventEntry scale_ent;
        scale_ent.identifier = (event.id.empty() ? "event" : event.id) + "__exec_scale";
        scale_ent.trigger = arm_target->observable + " >= 0.5";
        scale_ent.initial_value = true;
        scale_ent.persistent = true;
        scale_ent.use_values_from_trigger_time = false;
        scale_ent.priority = "1e100";
        scale_ent.assignments = std::move(apply_assignments);
        out.push_back(std::move(scale_ent));
        return out;
    }

    std::vector<std::pair<std::string, std::string>> assignments;
    for (const auto& ra : resolved_assignments) {
        if (!ra.target.has_value()) {
            auto val = _native_fold_term_text(ra.expression, context);
            if (val.has_value() && std::isfinite(*val)) {
                assignments.emplace_back(*ra.parameter, _format_number(*val));
            } else if (event.id.rfind("__distrib_ia_", 0) == 0) {
                NativeStateTarget unit_target;
                unit_target.observable = *ra.parameter;
                unit_target.amount_factor = 1.0;
                auto rendered_p = _native_value_expression(ra.expression, unit_target, context);
                if (!rendered_p.has_value()) return std::nullopt;
                assignments.emplace_back(*ra.parameter, *rendered_p);
            } else {
                return std::nullopt;
            }
        } else {
            auto val = _native_value_expression(ra.expression, *ra.target, context);
            if (!val.has_value()) return std::nullopt;
            assignments.emplace_back(ra.target->observable, *val);
        }
    }

    if (pure_time_triggers.has_value()) {
        std::vector<NativeEventEntry> out;
        std::string base_id = event.id.empty() ? "event" : event.id;
        for (std::size_t idx = 0; idx < pure_time_triggers->size(); ++idx) {
            NativeEventEntry ent;
            ent.identifier = (idx == 0) ? base_id : (base_id + "__t_" + std::to_string(idx));
            ent.trigger = (*pure_time_triggers)[idx].first;
            ent.initial_value = (*pure_time_triggers)[idx].second;
            ent.persistent = (event.trigger_persistent != std::optional<bool>(false));
            ent.use_values_from_trigger_time = use_trigger_values;
            ent.delay = delay;
            ent.priority = priority;
            ent.assignments = assignments;
            out.push_back(std::move(ent));
        }
        return out;
    }

    std::vector<NativeEventEntry> out = std::move(aux_entries);
    NativeEventEntry ent;
    ent.identifier = event.id.empty() ? "event" : event.id;
    ent.trigger = *trigger;
    ent.initial_value = (event.trigger_initial_value != std::optional<bool>(false));
    ent.persistent = (event.trigger_persistent != std::optional<bool>(false));
    ent.use_values_from_trigger_time = use_trigger_values;
    ent.delay = delay;
    ent.priority = priority;
    ent.assignments = std::move(assignments);
    out.push_back(std::move(ent));
    return out;
}

std::optional<std::string> _native_simultaneous_order_refusal(
    const std::vector<NativeEventEntry>& /*entries*/) {
    return std::nullopt;
}

NativeEventLowering lower_native_events(
    const std::vector<SBMLEvent>& events,
    const EventTranslationContext& context) {
    if (events.empty()) return {};
    if (context.unapplied_algebraic_rule) return {};
    std::string meth_l = to_lower_str(context.method.empty() ? "ode" : context.method);
    if (meth_l != "ode" && meth_l != "cvode" && meth_l != "ssa" && meth_l != "stochastic") {
        return {};
    }
    std::vector<NativeEventEntry> entries;
    for (const auto& ev : events) {
        auto ev_entries = _lower_native_event(ev, context);
        if (!ev_entries.has_value() || ev_entries->empty()) return {};
        entries.insert(entries.end(), ev_entries->begin(), ev_entries->end());
    }
    auto refusal = _native_simultaneous_order_refusal(entries);
    if (refusal.has_value()) {
        NativeEventLowering out;
        out.reason = refusal;
        return out;
    }
    std::string out = "begin bng3_events version 1";
    for (const auto& entry : entries) {
        out += "\n  event \"" + entry.identifier + "\"";
        out += "\n    trigger: " + entry.trigger;
        out += std::string("\n    initial_value: ") + (entry.initial_value ? "true" : "false");
        out += std::string("\n    persistent: ") + (entry.persistent ? "true" : "false");
        out += std::string("\n    use_values_from_trigger_time: ") +
               (entry.use_values_from_trigger_time ? "true" : "false");
        if (entry.delay.has_value() && !entry.delay->empty()) {
            out += "\n    delay: " + *entry.delay;
        }
        if (entry.priority.has_value()) {
            out += "\n    priority: " + *entry.priority;
        }
        for (const auto& [obs, val] : entry.assignments) {
            out += "\n    assignment: " + obs + " = " + val;
        }
        out += "\n  end event";
    }
    out += "\nend bng3_events";
    NativeEventLowering res;
    res.block = std::move(out);
    return res;
}

std::optional<std::string> synthesize_native_event_block(
    const std::vector<SBMLEvent>& events,
    const EventTranslationContext& context) {
    return lower_native_events(events, context).block;
}

bool _group_trigger_is_independent_of_assignments(
    const std::vector<SBMLEvent>& events,
    const SBMLEvent& event) {
    std::set<std::string> trigger_symbols;
    for (const auto& id : expr_identifiers(event.trigger)) {
        trigger_symbols.insert(standardize_name(id));
    }
    std::string target_trig = trim_str(event.trigger);
    for (const auto& group_event : events) {
        if (trim_str(group_event.trigger) != target_trig) continue;
        for (const auto& assign : group_event.assignments) {
            auto [var, _] = _event_assignment(assign);
            if (trigger_symbols.count(standardize_name(var)) > 0) {
                return false;
            }
        }
    }
    return true;
}

std::vector<std::pair<std::string, std::string>> _equal_priority_conflicts(
    const std::vector<std::pair<double, std::vector<std::tuple<std::string, std::string, double>>>>&
        members) {
    std::map<double, std::vector<const std::vector<std::tuple<std::string, std::string, double>>*>>
        tiers;
    for (const auto& [prio, sets] : members) {
        tiers[prio].push_back(&sets);
    }
    std::vector<std::pair<std::string, std::string>> conflicts;
    for (const auto& [prio, tier] : tiers) {
        (void)prio;
        if (tier.size() < 2) continue;
        for (std::size_t idx = 0; idx < tier.size(); ++idx) {
            std::map<std::pair<std::string, std::string>, double> left;
            for (const auto& [kind, target, val] : *tier[idx]) {
                left[{kind, target}] = val;
            }
            for (std::size_t other = idx + 1; other < tier.size(); ++other) {
                std::map<std::pair<std::string, std::string>, double> right;
                for (const auto& [kind, target, val] : *tier[other]) {
                    right[{kind, target}] = val;
                }
                for (const auto& [k, lv] : left) {
                    auto rit = right.find(k);
                    if (rit != right.end() && lv != rit->second) {
                        conflicts.emplace_back(
                            k.second, repr_double_py(lv) + " != " + repr_double_py(rit->second));
                    }
                }
            }
        }
    }
    return conflicts;
}

EventTranslationResult synthesize_event_actions(
    const std::vector<SBMLEvent>& events_in,
    const EventTranslationContext& context) {
    // Store copies? Keep events_in pointers stable! events_in is a const ref
    // valid for the entire call.
    std::vector<const SBMLEvent*> events;
    events.reserve(events_in.size());
    for (const auto& ev : events_in) events.push_back(&ev);

    struct SchedItem {
        double time = 0.0;
        std::vector<std::tuple<std::string, std::string, double>> sets;
        double priority = 0.0;
        const SBMLEvent* event = nullptr;
        bool dynamic_priority = false;
        std::vector<std::pair<std::string, double>> values;
    };

    std::vector<std::pair<SBMLEvent, std::string>> untranslated;
    std::vector<SchedItem> scheduled;
    std::vector<std::tuple<double, std::string, double>> scheduled_values;
    std::vector<double> scheduled_times;
    int horizon_limited = 0;

    auto contains_distrib_call = [](std::string_view expr) -> bool {
        for (std::size_t i = 0; i < expr.size();) {
            if (is_id_start(expr[i]) && (i == 0 || !is_word_ch(expr[i - 1]))) {
                std::size_t st = i;
                while (i < expr.size() && is_word_ch(expr[i])) ++i;
                std::string_view tok = expr.substr(st, i - st);
                if (tok.rfind("distrib_", 0) == 0 && tok.size() > 8 &&
                    is_followed_by_lparen(expr, i)) {
                    return true;
                }
            } else {
                ++i;
            }
        }
        return false;
    };

    std::vector<const SBMLEvent*> distribution_events;
    std::vector<const SBMLEvent*> remaining_events;
    for (const SBMLEvent* ev : events) {
        bool has_dist = false;
        for (const auto& item : ev->assignments) {
            if (contains_distrib_call(_event_assignment(item).second)) {
                has_dist = true;
                break;
            }
        }
        if (has_dist || ev->id.rfind("__distrib_ia_", 0) == 0) {
            distribution_events.push_back(ev);
        } else {
            remaining_events.push_back(ev);
        }
    }
    for (const SBMLEvent* ev : distribution_events) {
        untranslated.emplace_back(*ev, "SBML distrib draws require native event execution");
    }
    events = std::move(remaining_events);

    if (to_lower_str(context.method) == "ssa" && !context.static_event_state) {
        std::vector<const SBMLEvent*> stoch_events;
        for (const SBMLEvent* ev : events) {
            if (!parse_time_threshold(ev->trigger).has_value()) {
                untranslated.emplace_back(
                    *ev, "state-triggered SBML events require stochastic jump scheduling");
            } else {
                stoch_events.push_back(ev);
            }
        }
        events = std::move(stoch_events);
    }

    if (context.unapplied_algebraic_rule) {
        std::vector<const SBMLEvent*> rem;
        for (const SBMLEvent* ev : events) {
            std::string trig = trim_str(ev->trigger);
            if (!trig.empty() && !parse_time_threshold(trig).has_value()) {
                untranslated.emplace_back(
                    *ev,
                    "the model's algebraic rule is not applied, so the event's trigger cannot be evaluated");
            } else {
                rem.push_back(ev);
            }
        }
        events = std::move(rem);
    }

    auto fold = [&](std::string_view expr_in,
                    std::optional<double> time_val = std::nullopt,
                    const std::unordered_map<std::string, double>* dyn_vals = nullptr,
                    const SBMLEvent* event_ctx = nullptr) -> std::optional<double> {
        std::string expr(expr_in);
        if (time_val.has_value()) {
            expr = replace_word(expr, "time", _format_number(*time_val), true);
        }
        if (context.expand_functions) expr = context.expand_functions(expr);
        auto resolve = [&](std::string_view id_sv) -> std::optional<double> {
            std::string id(id_sv);
            if (dyn_vals != nullptr) {
                if (auto it = dyn_vals->find(id); it != dyn_vals->end()) {
                    return it->second;
                }
            }
            if (event_ctx != nullptr && context.resolve_reaction_rate_for_event) {
                if (auto rr = context.resolve_reaction_rate_for_event(id, *event_ctx);
                    rr.has_value()) {
                    return rr;
                }
            }
            if (context.is_compile_time_constant && context.is_compile_time_constant(id) &&
                context.resolve_param) {
                if (auto v = context.resolve_param(id); v.has_value()) return v;
            }
            return context.resolve_constant ? context.resolve_constant(id) : std::nullopt;
        };
        return fold_numeric(expr, resolve);
    };

    auto fold_initial = [&](std::string_view expr_in) -> std::optional<double> {
        std::string expr = context.expand_functions
            ? context.expand_functions(std::string(expr_in))
            : std::string(expr_in);
        expr = replace_word(expr, "time", "0", true);
        return fold_numeric(expr, [&](std::string_view id_sv) -> std::optional<double> {
            return context.resolve_initial_value
                ? context.resolve_initial_value(std::string(id_sv))
                : std::nullopt;
        });
    };

    bool static_initial_gates_are_safe = context.static_event_state && !events.empty();
    if (static_initial_gates_are_safe) {
        std::string first_trig = trim_str(events[0]->trigger);
        for (const SBMLEvent* ev : events) {
            if ((ev->delay.has_value() && !trim_str(*ev->delay).empty()) ||
                trim_str(ev->trigger) != first_trig ||
                (ev->priority.has_value() && !ev->priority->empty() &&
                 !fold(*ev->priority, std::nullopt, nullptr, ev).has_value())) {
                static_initial_gates_are_safe = false;
                break;
            }
        }
    }

    auto fold_static_event_gate = [&](std::string_view expr, const SBMLEvent* ev_ctx)
        -> std::optional<double> {
        auto val = fold(expr, std::nullopt, nullptr, ev_ctx);
        if (val.has_value() || !static_initial_gates_are_safe) return val;
        return fold_initial(expr);
    };

    auto fold_at_state = [&](std::string_view expr_in,
                             double time_value,
                             const std::unordered_map<std::string, double>* state_vals = nullptr,
                             const SBMLEvent* event_ctx = nullptr,
                             bool priority_evaluation = false) -> std::optional<double> {
        std::unordered_map<std::string, double> values;
        if (state_vals != nullptr) values = *state_vals;
        std::string expanded = context.expand_functions
            ? context.expand_functions(std::string(expr_in))
            : std::string(expr_in);

        auto delayed_state_value = [&](const std::string& id, double qtime) -> std::optional<double> {
            if (qtime <= 0.0) {
                return context.resolve_initial_value
                    ? context.resolve_initial_value(id)
                    : std::nullopt;
            }
            std::optional<std::pair<double, double>> traj;
            if (event_ctx != nullptr && context.resolve_affine_rate_for_event) {
                traj = context.resolve_affine_rate_for_event(id, *event_ctx);
            }
            if (!traj.has_value() && context.resolve_affine_rate) {
                traj = context.resolve_affine_rate(id);
            }
            if (traj.has_value()) {
                double v = traj->first + traj->second * qtime;
                return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
            }
            std::optional<std::pair<double, double>> expo;
            if (event_ctx != nullptr && context.resolve_exponential_rate_for_event) {
                expo = context.resolve_exponential_rate_for_event(id, *event_ctx);
            }
            if (!expo.has_value() && context.resolve_exponential_rate) {
                expo = context.resolve_exponential_rate(id);
            }
            if (!expo.has_value()) {
                std::optional<std::pair<double, double>> sql;
                if (event_ctx != nullptr && context.resolve_square_linear_rate_for_event) {
                    sql = context.resolve_square_linear_rate_for_event(id, *event_ctx);
                }
                if (!sql.has_value()) return std::nullopt;
                double rad = sql->first * sql->first + sql->second * qtime;
                return rad >= 0.0 ? std::optional<double>(std::sqrt(rad)) : std::nullopt;
            }
            double v = expo->first * std::exp(expo->second * qtime);
            return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
        };

        auto rate_of_state_value = [&](const std::string& id, double qtime) -> std::optional<double> {
            std::optional<std::pair<double, double>> affine;
            if (priority_evaluation && event_ctx != nullptr &&
                context.resolve_affine_priority_rate) {
                affine = context.resolve_affine_priority_rate(id, *event_ctx);
            } else {
                if (event_ctx != nullptr && context.resolve_affine_rate_for_event) {
                    affine = context.resolve_affine_rate_for_event(id, *event_ctx);
                }
                if (!affine.has_value() && context.resolve_affine_rate) {
                    affine = context.resolve_affine_rate(id);
                }
            }
            if (affine.has_value()) {
                return std::isfinite(affine->second)
                    ? std::optional<double>(affine->second)
                    : std::nullopt;
            }
            std::optional<std::pair<double, double>> expo;
            if (event_ctx != nullptr && context.resolve_exponential_rate_for_event) {
                expo = context.resolve_exponential_rate_for_event(id, *event_ctx);
            }
            if (!expo.has_value() && context.resolve_exponential_rate) {
                expo = context.resolve_exponential_rate(id);
            }
            if (expo.has_value()) {
                double r = expo->second * expo->first * std::exp(expo->second * qtime);
                return std::isfinite(r) ? std::optional<double>(r) : std::nullopt;
            }
            std::optional<std::pair<double, double>> sql;
            if (event_ctx != nullptr && context.resolve_square_linear_rate_for_event) {
                sql = context.resolve_square_linear_rate_for_event(id, *event_ctx);
            }
            if (!sql.has_value()) return std::nullopt;
            double rad = sql->first * sql->first + sql->second * qtime;
            if (rad <= 0.0) return std::nullopt;
            double r = sql->second / (2.0 * std::sqrt(rad));
            return std::isfinite(r) ? std::optional<double>(r) : std::nullopt;
        };

        std::string source = expanded;
        if (auto tree = parse_math_expr(replace_caret_with_pow(expanded))) {
            std::function<MathExprPtr(const MathExprPtr&)> rewrite_delay =
                [&](const MathExprPtr& node) -> MathExprPtr {
                if (!node) return node;
                if (const auto* call = std::get_if<CallExpr>(&node->node)) {
                    std::string fn_l = to_lower_str(call->func);
                    if (fn_l == "rateof" && call->args.size() == 1) {
                        if (const auto* sym = std::get_if<SymbolExpr>(&call->args[0]->node)) {
                            if (auto v = rate_of_state_value(sym->name, time_value);
                                v.has_value()) {
                                return make_number(*v);
                            }
                        }
                    }
                    if (fn_l == "delay" && call->args.size() == 2) {
                        if (const auto* sym = std::get_if<SymbolExpr>(&call->args[0]->node)) {
                            auto dur = fold(unparse_py(call->args[1]), std::nullopt,
                                            nullptr, event_ctx);
                            if (dur.has_value() && std::isfinite(*dur) && *dur >= 0.0) {
                                if (auto v = delayed_state_value(sym->name, time_value - *dur);
                                    v.has_value()) {
                                    return make_number(*v);
                                }
                            }
                        }
                    }
                }
                return node;
            };
            MathExprPtr rw_tree = transform_expr(tree, rewrite_delay);
            std::string rewritten = unparse_py(rw_tree);
            if (!_preserves_hyphenated_ids(source, rewritten)) return std::nullopt;
            expanded = rewritten;
        }

        std::set<std::string> ident_set;
        for (const auto& id : expr_identifiers(expanded)) ident_set.insert(id);
        for (const auto& identifier : ident_set) {
            if (values.count(identifier) > 0) continue;
            if (event_ctx != nullptr && context.static_event_state) {
                std::string std_id = standardize_name(identifier);
                std::optional<double> prior;
                for (const auto& [et, sym, val] : scheduled_values) {
                    if (sym == std_id && et < time_value) prior = val;
                }
                if (prior.has_value()) {
                    values[identifier] = *prior;
                    continue;
                }
                if (context.resolve_initial_value) {
                    if (auto init_v = context.resolve_initial_value(identifier);
                        init_v.has_value() && std::isfinite(*init_v)) {
                        values[identifier] = *init_v;
                        continue;
                    }
                }
            }
            std::optional<std::pair<double, double>> traj;
            if (priority_evaluation && event_ctx != nullptr &&
                context.resolve_affine_priority_rate) {
                traj = context.resolve_affine_priority_rate(identifier, *event_ctx);
            } else {
                if (event_ctx != nullptr && context.resolve_affine_rate_for_event) {
                    traj = context.resolve_affine_rate_for_event(identifier, *event_ctx);
                }
                if (!traj.has_value() && context.resolve_affine_rate) {
                    traj = context.resolve_affine_rate(identifier);
                }
            }
            double value = std::numeric_limits<double>::quiet_NaN();
            if (traj.has_value()) {
                value = traj->first + traj->second * time_value;
            } else {
                std::optional<std::pair<double, double>> expo;
                if (event_ctx != nullptr && context.resolve_exponential_rate_for_event) {
                    expo = context.resolve_exponential_rate_for_event(identifier, *event_ctx);
                }
                if (!expo.has_value() && context.resolve_exponential_rate) {
                    expo = context.resolve_exponential_rate(identifier);
                }
                if (expo.has_value()) {
                    value = expo->first * std::exp(expo->second * time_value);
                } else {
                    std::optional<std::pair<double, double>> sql;
                    if (event_ctx != nullptr && context.resolve_square_linear_rate_for_event) {
                        sql = context.resolve_square_linear_rate_for_event(identifier, *event_ctx);
                    }
                    if (sql.has_value()) {
                        double rad = sql->first * sql->first + sql->second * time_value;
                        if (rad < 0.0) continue;
                        value = std::sqrt(rad);
                    } else if (event_ctx != nullptr) {
                        std::optional<double> assign_v;
                        if (priority_evaluation && context.resolve_priority_assignment_value) {
                            assign_v = context.resolve_priority_assignment_value(
                                identifier, time_value, *event_ctx, values);
                        } else if (!priority_evaluation &&
                                   context.resolve_assignment_rule_value_for_event) {
                            assign_v = context.resolve_assignment_rule_value_for_event(
                                identifier, time_value, *event_ctx, values);
                        }
                        if (assign_v.has_value()) {
                            value = *assign_v;
                        } else {
                            std::optional<double> init_p;
                            if (priority_evaluation &&
                                context.resolve_priority_initial_parameter_value) {
                                init_p = context.resolve_priority_initial_parameter_value(identifier);
                            }
                            bool earlier_write = false;
                            std::string std_id = standardize_name(identifier);
                            for (const auto& [et, sym, _v] : scheduled_values) {
                                if (standardize_name(sym) == std_id && et < time_value) {
                                    earlier_write = true;
                                    break;
                                }
                            }
                            if (init_p.has_value() && std::isfinite(*init_p) && !earlier_write) {
                                values[identifier] = *init_p;
                                continue;
                            }
                            std::optional<double> rr;
                            if (priority_evaluation &&
                                context.resolve_priority_reaction_rate_for_event) {
                                rr = context.resolve_priority_reaction_rate_for_event(
                                    identifier, *event_ctx, &values);
                            } else if (!priority_evaluation &&
                                       context.resolve_reaction_rate_for_event) {
                                rr = context.resolve_reaction_rate_for_event(
                                    identifier, *event_ctx);
                            }
                            if (!rr.has_value()) continue;
                            value = *rr;
                        }
                    } else {
                        continue;
                    }
                }
            }
            if (std::isfinite(value)) values[identifier] = value;
        }

        std::function<std::optional<double>(const MathExprPtr&)> numeric_ast =
            [&](const MathExprPtr& n) -> std::optional<double> {
            if (!n) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&n->node)) return num->value;
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                auto v = numeric_ast(un->operand);
                if (!v.has_value()) return std::nullopt;
                if (un->op == UnaryOpKind::Not) return (*v == 0.0) ? 1.0 : 0.0;
                if (un->op == UnaryOpKind::Plus) return *v;
                return -(*v);
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = numeric_ast(bin->left);
                auto r = numeric_ast(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                switch (bin->op) {
                    case BinOpKind::Add: return *l + *r;
                    case BinOpKind::Sub: return *l - *r;
                    case BinOpKind::Mul: return (*l) * (*r);
                    case BinOpKind::Div: return (*r != 0.0) ? std::optional<double>(*l / *r) : std::nullopt;
                    case BinOpKind::Pow: {
                        double p = std::pow(*l, *r);
                        return std::isfinite(p) ? std::optional<double>(p) : std::nullopt;
                    }
                    case BinOpKind::Mod: return std::nullopt;
                }
            }
            if (const auto* cmp = std::get_if<CompareExpr>(&n->node)) {
                if (cmp->ops.size() != 1 || cmp->operands.size() != 2) return std::nullopt;
                auto l = numeric_ast(cmp->operands[0]);
                auto r = numeric_ast(cmp->operands[1]);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                switch (cmp->ops[0]) {
                    case CmpOpKind::Lt: return (*l < *r) ? 1.0 : 0.0;
                    case CmpOpKind::Le: return (*l <= *r) ? 1.0 : 0.0;
                    case CmpOpKind::Gt: return (*l > *r) ? 1.0 : 0.0;
                    case CmpOpKind::Ge: return (*l >= *r) ? 1.0 : 0.0;
                    case CmpOpKind::Eq: return (*l == *r) ? 1.0 : 0.0;
                    case CmpOpKind::Ne: return (*l != *r) ? 1.0 : 0.0;
                }
            }
            return std::nullopt;
        };

        std::string timed_expr = replace_word(expanded, "time", _format_number(time_value), true);
        timed_expr = replace_word(timed_expr, "if", "_event_if", true);
        // Note: only `if(` calls should be rewritten to `_event_if(`
        timed_expr = replace_word(expanded, "time", _format_number(time_value), true);
        {
            std::string out_te;
            out_te.reserve(timed_expr.size());
            for (std::size_t i = 0; i < timed_expr.size();) {
                if (i + 2 <= timed_expr.size() &&
                    (timed_expr[i] == 'i' || timed_expr[i] == 'I') &&
                    (timed_expr[i + 1] == 'f' || timed_expr[i + 1] == 'F') &&
                    has_word_bounds(timed_expr, i, i + 2) &&
                    is_followed_by_lparen(timed_expr, i + 2)) {
                    out_te += "_event_if";
                    i += 2;
                } else {
                    out_te.push_back(timed_expr[i++]);
                }
            }
            timed_expr = std::move(out_te);
        }
        std::string reduced_expression;
        if (auto timed_tree = parse_math_expr(replace_caret_with_pow(timed_expr))) {
            std::function<MathExprPtr(const MathExprPtr&)> rw_if =
                [&](const MathExprPtr& cur) -> MathExprPtr {
                if (!cur) return cur;
                if (const auto* call = std::get_if<CallExpr>(&cur->node)) {
                    if (call->func == "_event_if" && call->args.size() == 3) {
                        auto cond = numeric_ast(call->args[0]);
                        if (cond.has_value()) {
                            return (*cond != 0.0) ? call->args[1] : call->args[2];
                        }
                    }
                }
                return cur;
            };
            reduced_expression = unparse_py(transform_expr(timed_tree, rw_if));
            reduced_expression = replace_literal_all(reduced_expression, "_event_if(", "if(");
        } else {
            reduced_expression = replace_literal_all(timed_expr, "_event_if(", "if(");
        }
        if (!_preserves_hyphenated_ids(timed_expr, reduced_expression)) return std::nullopt;
        return fold(reduced_expression, std::nullopt, &values, nullptr);
    };

    auto simultaneous_priority_group_eligible = [&](const SBMLEvent* ev,
                                                   double trigger_time,
                                                   double execution_time,
                                                   double delay) -> bool {
        if (trigger_time <= 0.0 || events.size() < 2) return false;
        auto thresh = parse_time_threshold(ev->trigger);
        bool state_trigger = !thresh.has_value();
        if (state_trigger) {
            std::vector<SBMLEvent> ev_copies;
            ev_copies.reserve(events.size());
            for (const SBMLEvent* e : events) ev_copies.push_back(*e);
            if (!_group_trigger_is_independent_of_assignments(ev_copies, *ev)) return false;
        }
        std::string ev_trig = trim_str(ev->trigger);
        for (const SBMLEvent* other : events) {
            if (trim_str(other->trigger) != ev_trig) return false;
            if (other->trigger_initial_value != ev->trigger_initial_value ||
                !other->use_values_from_trigger_time) {
                return false;
            }
            double other_delay = 0.0;
            if (other->delay.has_value() && !other->delay->empty()) {
                auto od = fold_at_state(*other->delay, trigger_time, nullptr, other);
                if (!od.has_value()) return false;
                other_delay = *od;
            }
            if (!std::isfinite(other_delay) || other_delay < 0.0 ||
                std::abs(other_delay - delay) > 1e-12) {
                return false;
            }
            if (state_trigger) {
                if (std::abs(trigger_time + delay - execution_time) > 1e-12) return false;
                continue;
            }
            auto o_thresh = parse_time_threshold(other->trigger);
            if (!o_thresh.has_value()) return false;
            auto ott = fold(*o_thresh, std::nullopt, nullptr, other);
            if (!ott.has_value() || std::abs(*ott - trigger_time) > 1e-12) return false;
            if (std::abs(*ott + other_delay - execution_time) > 1e-12) return false;
        }
        return true;
    };

    // 1. Periodic reset groups
    struct PeriodicKey {
        std::string id;
        std::string op;
        double interval = 0.0;
        bool operator<(const PeriodicKey& o) const {
            return std::tie(id, op, interval) < std::tie(o.id, o.op, o.interval);
        }
    };
    std::map<PeriodicKey, std::vector<const SBMLEvent*>> periodic_groups;
    std::vector<PeriodicKey> periodic_group_order;
    std::set<const SBMLEvent*> periodic_handled;
    int periodic_converted = 0;
    std::set<std::string> periodic_target_ids;
    std::set<std::string> periodic_rate_state_ids;
    std::vector<std::pair<double, std::unordered_map<std::string, double>>> periodic_changes;
    std::unordered_map<std::string, double> periodic_initial_values;
    std::set<const SBMLEvent*> event_proven_inactive;

    for (const SBMLEvent* ev : events) {
        auto parsed = _parse_periodic_reset_trigger(ev->trigger);
        if (!parsed.has_value()) continue;
        auto& [reset_id, op, interval_expr] = *parsed;
        auto interval = fold(interval_expr);
        if (!interval.has_value() || *interval <= 0.0) continue;
        PeriodicKey key{reset_id, op, *interval};
        if (periodic_groups.find(key) == periodic_groups.end()) {
            periodic_group_order.push_back(key);
        }
        periodic_groups[key].push_back(ev);
    }

    for (const auto& key : periodic_group_order) {
        const auto& group = periodic_groups.at(key);
        const std::string& reset_id = key.id;
        const std::string& op = key.op;
        double interval = key.interval;
        std::set<const SBMLEvent*> group_ids(group.begin(), group.end());
        periodic_handled.insert(group.begin(), group.end());
        std::vector<std::optional<double>> delays;
        for (const SBMLEvent* ev : group) {
            if (!ev->delay.has_value() || ev->delay->empty()) delays.push_back(0.0);
            else delays.push_back(fold(*ev->delay));
        }
        std::optional<double> delay = (!delays.empty()) ? delays[0] : std::nullopt;
        std::vector<std::vector<std::pair<std::string, std::string>>> assignments_by_ev;
        std::set<std::string> group_targets;
        for (const SBMLEvent* ev : group) {
            std::vector<std::pair<std::string, std::string>> cur;
            for (const auto& a : ev->assignments) {
                auto kv = _event_assignment(a);
                group_targets.insert(kv.first);
                cur.push_back(std::move(kv));
            }
            assignments_by_ev.push_back(std::move(cur));
        }
        bool overlap_targets = false;
        for (const auto& t : group_targets) {
            if (periodic_target_ids.count(t) > 0) { overlap_targets = true; break; }
        }
        bool valid = !overlap_targets && context.is_param && context.is_param(reset_id);
        if (valid) {
            for (std::size_t gi = 0; gi < group.size(); ++gi) {
                const SBMLEvent* ev = group[gi];
                const auto& assigns = assignments_by_ev[gi];
                const auto& ev_delay = delays[gi];
                bool has_reset_assign = false;
                bool all_param = true;
                for (const auto& [var, expr] : assigns) {
                    std::string stripped;
                    for (char c : expr) {
                        if (c != '(' && c != ')' && !std::isspace(static_cast<unsigned char>(c))) {
                            stripped.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
                        }
                    }
                    if (var == reset_id && stripped == "time") has_reset_assign = true;
                    if (!context.is_param(var)) all_param = false;
                }
                if (!delay.has_value() || *delay < 0.0 || !std::isfinite(*delay) ||
                    (*delay != 0.0 && ev->use_values_from_trigger_time) ||
                    ev_delay != delay ||
                    (ev->priority.has_value() && !ev->priority->empty() && !fold(*ev->priority).has_value()) ||
                    !has_reset_assign || !all_param) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            for (const auto& var : group_targets) {
                if (var == reset_id) continue;
                int cnt = 0;
                for (const auto& assigns : assignments_by_ev) {
                    for (const auto& [t, _] : assigns) if (t == var) ++cnt;
                }
                if (cnt != 1) { valid = false; break; }
            }
        }
        if (valid) {
            for (const SBMLEvent* other : events) {
                if (group_ids.count(other) > 0) continue;
                for (const auto& a : other->assignments) {
                    if (group_targets.count(_event_assignment(a).first) > 0) {
                        valid = false;
                        break;
                    }
                }
                if (!valid) break;
            }
        }
        auto initial_reset = context.resolve_initial_value
            ? context.resolve_initial_value(reset_id)
            : std::nullopt;
        std::unordered_map<std::string, double> current_values;
        for (const auto& var : group_targets) {
            auto v = context.resolve_initial_value ? context.resolve_initial_value(var) : std::nullopt;
            if (!v.has_value()) { valid = false; break; }
            current_values[var] = *v;
        }
        if (!valid || !initial_reset.has_value()) {
            for (const SBMLEvent* ev : group) {
                untranslated.emplace_back(*ev, "periodic reset event has dynamic or conflicting assignments");
            }
            continue;
        }
        double initial_elapsed = -(*initial_reset);
        bool initially_true = (op == "gt")
            ? (initial_elapsed > interval)
            : (initial_elapsed >= interval);
        std::optional<bool> trig_init = group[0]->trigger_initial_value;
        bool disagree = false;
        for (const SBMLEvent* ev : group) {
            if (ev->trigger_initial_value != trig_init) { disagree = true; break; }
        }
        if (disagree) {
            for (const SBMLEvent* ev : group) {
                untranslated.emplace_back(*ev, "simultaneous periodic reset events disagree on trigger initialization");
            }
            continue;
        }
        double next_time = 0.0;
        if (initially_true) {
            if (!trig_init.value_or(true)) {
                next_time = *delay;
            } else {
                periodic_converted += static_cast<int>(group.size());
                continue;
            }
        } else {
            next_time = *initial_reset + interval + *delay;
        }
        double first_time = next_time;
        auto initial_group_values = current_values;
        int event_count = 0;
        std::vector<SchedItem> group_schedule;
        std::vector<std::pair<double, std::unordered_map<std::string, double>>> group_changes;
        while (next_time <= context.base_t_end + 1e-12) {
            ++event_count;
            if (event_count > 10000) { valid = false; break; }
            std::unordered_map<std::string, double> updates;
            std::vector<std::tuple<std::string, std::string, double>> sets;
            std::set<std::string> assign_var_set;
            for (const auto& assigns : assignments_by_ev) {
                for (const auto& [var, expr] : assigns) {
                    assign_var_set.insert(var);
                    auto val = fold(expr, next_time, &current_values);
                    if (!val.has_value() || current_values.find(var) == current_values.end()) {
                        valid = false;
                        break;
                    }
                    updates[var] = *val;
                    sets.emplace_back("param", standardize_name(var), *val);
                }
                if (!valid) break;
            }
            if (!valid || updates.size() != assign_var_set.size()) {
                valid = false;
                break;
            }
            SchedItem si;
            si.time = next_time;
            si.sets = std::move(sets);
            group_schedule.push_back(std::move(si));
            for (const auto& [k, v] : updates) current_values[k] = v;
            group_changes.emplace_back(next_time, current_values);
            next_time = first_time + event_count * interval;
        }
        if (valid) {
            for (auto& si : group_schedule) scheduled.push_back(std::move(si));
            periodic_target_ids.insert(group_targets.begin(), group_targets.end());
            for (const auto& [k, v] : initial_group_values) periodic_initial_values[k] = v;
            for (auto& ch : group_changes) periodic_changes.push_back(std::move(ch));
            periodic_converted += static_cast<int>(group.size());
        } else {
            for (const SBMLEvent* ev : group) {
                untranslated.emplace_back(*ev, "periodic reset assignments do not fold to finite parameter values");
            }
        }
    }

    // 2. Constant-slope rateRule reset groups
    struct RateKey {
        std::string id;
        std::string op;
        double threshold;
        double slope;
        double reset_value;
        bool operator<(const RateKey& o) const {
            return std::tie(id, op, threshold, slope, reset_value) <
                   std::tie(o.id, o.op, o.threshold, o.slope, o.reset_value);
        }
    };
    std::map<RateKey, std::vector<const SBMLEvent*>> rate_groups;
    std::vector<RateKey> rate_group_order;
    for (const SBMLEvent* ev : events) {
        auto parsed = _parse_affine_state_threshold(ev->trigger);
        if (!parsed.has_value()) continue;
        const auto& [reset_id, op, thresh_expr] = *parsed;
        auto traj = context.resolve_rate_reset ? context.resolve_rate_reset(reset_id) : std::nullopt;
        auto thresh = fold(thresh_expr);
        if (!traj.has_value() || !thresh.has_value()) continue;
        auto [init_v, slope] = *traj;
        if (!std::isfinite(init_v) || !std::isfinite(slope) || slope == 0.0) continue;
        bool rising = ((op == "gt" || op == "geq") && slope > 0.0) ||
                      ((op == "lt" || op == "leq") && slope < 0.0);
        if (!rising) continue;
        std::vector<double> rvals;
        for (const auto& item : ev->assignments) {
            auto [var, expr] = _event_assignment(item);
            if (var == reset_id) {
                auto fv = fold(expr);
                if (!fv.has_value()) { rvals.clear(); break; }
                rvals.push_back(*fv);
            }
        }
        if (rvals.size() != 1) continue;
        double reset_val = rvals[0];
        double period = (*thresh - reset_val) / slope;
        double first_t = (*thresh - init_v) / slope;
        if (!std::isfinite(period) || !std::isfinite(first_t) || period <= 0.0 || first_t < 0.0) {
            continue;
        }
        RateKey rk{reset_id, op, *thresh, slope, reset_val};
        if (rate_groups.find(rk) == rate_groups.end()) rate_group_order.push_back(rk);
        rate_groups[rk].push_back(ev);
    }

    for (const auto& rk : rate_group_order) {
        const auto& group = rate_groups.at(rk);
        const std::string& reset_id = rk.id;
        const std::string& op = rk.op;
        double threshold = rk.threshold;
        double slope = rk.slope;
        double reset_value = rk.reset_value;
        std::set<const SBMLEvent*> group_ids(group.begin(), group.end());
        periodic_handled.insert(group.begin(), group.end());
        std::vector<std::vector<std::pair<std::string, std::string>>> assignments_by_ev;
        std::set<std::string> group_targets;
        for (const SBMLEvent* ev : group) {
            std::vector<std::pair<std::string, std::string>> cur;
            for (const auto& a : ev->assignments) {
                auto kv = _event_assignment(a);
                group_targets.insert(kv.first);
                cur.push_back(std::move(kv));
            }
            assignments_by_ev.push_back(std::move(cur));
        }
        auto initial_rate = context.resolve_rate_reset ? context.resolve_rate_reset(reset_id) : std::nullopt;
        std::optional<double> initial_reset = initial_rate.has_value()
            ? std::optional<double>(initial_rate->first) : std::nullopt;
        bool overlap = false;
        for (const auto& t : group_targets) {
            if (periodic_target_ids.count(t) > 0) { overlap = true; break; }
        }
        bool valid = !overlap && context.is_param && context.is_param(reset_id) && initial_reset.has_value();
        if (valid) {
            for (std::size_t gi = 0; gi < group.size(); ++gi) {
                const SBMLEvent* ev = group[gi];
                if ((ev->delay.has_value() && !ev->delay->empty()) ||
                    (ev->priority.has_value() && !ev->priority->empty() && !fold(*ev->priority).has_value())) {
                    valid = false;
                    break;
                }
                int rc = 0;
                std::string rexpr;
                for (const auto& [var, expr] : assignments_by_ev[gi]) {
                    if (var != reset_id && !context.is_param(var)) { valid = false; break; }
                    if (var == reset_id) { ++rc; rexpr = expr; }
                }
                if (!valid || rc != 1 || fold(rexpr) != std::optional<double>(reset_value)) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            for (const auto& var : group_targets) {
                if (var == reset_id) continue;
                int cnt = 0;
                for (const auto& assigns : assignments_by_ev) {
                    for (const auto& [t, _] : assigns) if (t == var) ++cnt;
                }
                if (cnt != 1) { valid = false; break; }
            }
        }
        if (valid) {
            for (const SBMLEvent* other : events) {
                if (group_ids.count(other) > 0) continue;
                for (const auto& a : other->assignments) {
                    if (group_targets.count(_event_assignment(a).first) > 0) {
                        valid = false; break;
                    }
                }
                if (!valid) break;
            }
        }
        std::unordered_map<std::string, double> current_values;
        if (valid) {
            for (const auto& var : group_targets) {
                if (var == reset_id) current_values[var] = *initial_reset;
                else {
                    auto iv = context.resolve_initial_value ? context.resolve_initial_value(var) : std::nullopt;
                    if (!iv.has_value()) { valid = false; break; }
                    current_values[var] = *iv;
                }
            }
        }
        std::optional<bool> trig_init = group[0]->trigger_initial_value;
        for (const SBMLEvent* ev : group) {
            if (ev->trigger_initial_value != trig_init) valid = false;
        }
        if (!valid) {
            for (const SBMLEvent* ev : group) {
                untranslated.emplace_back(*ev, "rate-" "rule reset event has dynamic or conflicting assignments");
            }
            continue;
        }
        bool initially_true = (op == "gt") ? (*initial_reset > threshold)
                            : ((op == "geq") ? (*initial_reset >= threshold)
                            : ((op == "lt") ? (*initial_reset < threshold)
                                            : (*initial_reset <= threshold)));
        if (initially_true && trig_init.value_or(true)) {
            periodic_converted += static_cast<int>(group.size());
            continue;
        }
        double period = (threshold - reset_value) / slope;
        double first_time = initially_true ? 0.0 : ((threshold - *initial_reset) / slope);
        auto initial_group_values = current_values;

        auto fold_rate_assignment = [&](std::string_view expr_in, double time_value)
            -> std::optional<double> {
            std::string expanded(expr_in);
            while (true) {
                // Match \bdelay\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([^()]*)\)
                std::size_t found_st = std::string::npos;
                std::size_t found_end = std::string::npos;
                std::string arg_id, arg_dur;
                for (std::size_t p = 0; p + 5 <= expanded.size(); ++p) {
                    if ((expanded[p] == 'd' || expanded[p] == 'D') &&
                        (expanded[p + 1] == 'e' || expanded[p + 1] == 'E') &&
                        (expanded[p + 2] == 'l' || expanded[p + 2] == 'L') &&
                        (expanded[p + 3] == 'a' || expanded[p + 3] == 'A') &&
                        (expanded[p + 4] == 'y' || expanded[p + 4] == 'Y') &&
                        has_word_bounds(expanded, p, p + 5) &&
                        is_followed_by_lparen(expanded, p + 5)) {
                        std::size_t lp = p + 5;
                        while (lp < expanded.size() && std::isspace(static_cast<unsigned char>(expanded[lp]))) ++lp;
                        std::size_t q = lp + 1;
                        while (q < expanded.size() && std::isspace(static_cast<unsigned char>(expanded[q]))) ++q;
                        if (q < expanded.size() && is_id_start(expanded[q])) {
                            std::size_t id_st = q;
                            while (q < expanded.size() && is_word_ch(expanded[q])) ++q;
                            std::string id_cand = expanded.substr(id_st, q - id_st);
                            while (q < expanded.size() && std::isspace(static_cast<unsigned char>(expanded[q]))) ++q;
                            if (q < expanded.size() && expanded[q] == ',') {
                                ++q;
                                std::size_t d_st = q;
                                while (q < expanded.size() && expanded[q] != '(' && expanded[q] != ')') ++q;
                                if (q < expanded.size() && expanded[q] == ')') {
                                    found_st = p;
                                    found_end = q + 1;
                                    arg_id = std::move(id_cand);
                                    arg_dur = expanded.substr(d_st, q - d_st);
                                    break;
                                }
                            }
                        }
                    }
                }
                if (found_st == std::string::npos) break;
                if (standardize_name(arg_id) != standardize_name(reset_id)) return std::nullopt;
                auto dur = fold(arg_dur);
                if (!dur.has_value() || *dur < 0.0 || !std::isfinite(*dur)) return std::nullopt;
                double hist_time = time_value - *dur;
                double hist_val = 0.0;
                if (*dur == 0.0 && initially_true && first_time == 0.0) {
                    hist_val = *initial_reset;
                } else if (*dur == 0.0) {
                    hist_val = threshold;
                } else if (hist_time <= 0.0) {
                    hist_val = *initial_reset;
                } else if (hist_time < first_time) {
                    hist_val = *initial_reset + slope * hist_time;
                } else {
                    double rec = std::floor((hist_time - first_time) / period + 1e-12);
                    double last_rt = first_time + rec * period;
                    hist_val = reset_value + slope * (hist_time - last_rt);
                }
                expanded.replace(found_st, found_end - found_st, _format_number(hist_val));
            }
            for (std::size_t p = 0; p + 5 <= expanded.size(); ++p) {
                if ((expanded[p] == 'd' || expanded[p] == 'D') &&
                    (expanded[p + 1] == 'e' || expanded[p + 1] == 'E') &&
                    (expanded[p + 2] == 'l' || expanded[p + 2] == 'L') &&
                    (expanded[p + 3] == 'a' || expanded[p + 3] == 'A') &&
                    (expanded[p + 4] == 'y' || expanded[p + 4] == 'Y') &&
                    has_word_bounds(expanded, p, p + 5) &&
                    is_followed_by_lparen(expanded, p + 5)) {
                    return std::nullopt;
                }
            }
            return fold(expanded, time_value, &current_values);
        };

        int event_count = 0;
        std::vector<SchedItem> group_schedule;
        std::vector<std::pair<double, std::unordered_map<std::string, double>>> group_changes;
        double next_time = first_time;
        while (next_time <= context.base_t_end + 1e-12) {
            ++event_count;
            if (event_count > 10000) { valid = false; break; }
            std::unordered_map<std::string, double> updates;
            std::vector<std::tuple<std::string, std::string, double>> sets;
            for (const auto& assigns : assignments_by_ev) {
                for (const auto& [var, expr] : assigns) {
                    auto val = fold_rate_assignment(expr, next_time);
                    if (!val.has_value()) { valid = false; break; }
                    updates[var] = *val;
                    sets.emplace_back("param", standardize_name(var), *val);
                }
                if (!valid) break;
            }
            if (!valid) break;
            SchedItem si;
            si.time = next_time;
            si.sets = std::move(sets);
            group_schedule.push_back(std::move(si));
            for (const auto& [k, v] : updates) current_values[k] = v;
            group_changes.emplace_back(next_time, current_values);
            next_time = first_time + event_count * period;
        }
        if (valid) {
            for (auto& si : group_schedule) scheduled.push_back(std::move(si));
            periodic_target_ids.insert(group_targets.begin(), group_targets.end());
            periodic_rate_state_ids.insert(reset_id);
            for (const auto& [k, v] : initial_group_values) periodic_initial_values[k] = v;
            for (auto& ch : group_changes) periodic_changes.push_back(std::move(ch));
            periodic_converted += static_cast<int>(group.size());
        } else {
            for (const SBMLEvent* ev : group) {
                untranslated.emplace_back(*ev, "rate-" "rule reset assignments do not fold to finite parameter values");
            }
        }
    }

    // 3. Single exponential rateRule reset
    for (const SBMLEvent* ev : events) {
        if (periodic_handled.count(ev) > 0 || events.size() != 1) continue;
        auto parsed = _parse_affine_state_threshold(ev->trigger);
        if (!parsed.has_value()) continue;
        const auto& identifier = std::get<0>(*parsed);
        const auto& op = std::get<1>(*parsed);
        const auto& thresh_expr = std::get<2>(*parsed);
        auto thresh_opt = fold(thresh_expr);
        auto traj = context.resolve_exponential_rate_for_event
            ? context.resolve_exponential_rate_for_event(identifier, *ev)
            : std::nullopt;
        if (!traj.has_value() && context.resolve_exponential_rate) {
            traj = context.resolve_exponential_rate(identifier);
        }
        std::vector<std::pair<std::string, std::string>> assigns;
        for (const auto& a : ev->assignments) assigns.push_back(_event_assignment(a));
        std::optional<double> delay_opt = (!ev->delay.has_value() || ev->delay->empty())
            ? std::optional<double>(0.0) : fold(*ev->delay);
        if (!thresh_opt.has_value() || !traj.has_value() || !delay_opt.has_value() ||
            !std::isfinite(*delay_opt) || *delay_opt < 0.0 || assigns.empty()) {
            continue;
        }
        int id_cnt = 0;
        std::set<std::string> var_set;
        bool bad_target = false;
        for (const auto& [var, _] : assigns) {
            if (var == identifier) ++id_cnt;
            var_set.insert(var);
            bool is_p = context.is_param && context.is_param(var);
            bool is_sp = context.resolve_species_pattern && context.resolve_species_pattern(var).has_value();
            if (!is_p && !is_sp) { bad_target = true; break; }
        }
        if (id_cnt != 1 || var_set.size() != assigns.size() || bad_target ||
            (ev->priority.has_value() && !ev->priority->empty() && !fold(*ev->priority).has_value())) {
            continue;
        }
        std::unordered_map<std::string, double> assign_vals;
        bool bad_val = false;
        for (const auto& [var, expr] : assigns) {
            auto fv = fold(expr);
            if (!fv.has_value() || !std::isfinite(*fv)) { bad_val = true; break; }
            assign_vals[var] = *fv;
        }
        if (bad_val) continue;
        double reset_val = assign_vals.at(identifier);
        auto [initial, exponent] = *traj;
        double threshold = *thresh_opt;
        if (!std::isfinite(initial) || !std::isfinite(exponent) || exponent == 0.0 ||
            !std::isfinite(threshold) || threshold <= 0.0 ||
            !std::isfinite(reset_val) || reset_val <= 0.0) {
            continue;
        }
        bool rising = ((op == "lt" || op == "leq") && exponent < 0.0) ||
                      ((op == "gt" || op == "geq") && exponent > 0.0);
        if (!rising) continue;
        bool reset_is_false = (op == "lt") ? (reset_val >= threshold)
                            : ((op == "leq") ? (reset_val > threshold)
                            : ((op == "gt") ? (reset_val <= threshold)
                                            : (reset_val < threshold)));
        if (!reset_is_false) continue;
        bool initially_true = (op == "gt") ? (initial > threshold)
                            : ((op == "geq") ? (initial >= threshold)
                            : ((op == "lt") ? (initial < threshold)
                                            : (initial <= threshold)));
        double first_trigger = 0.0;
        if (initially_true) {
            if (ev->trigger_initial_value.value_or(true)) {
                periodic_handled.insert(ev);
                ++periodic_converted;
                continue;
            }
            first_trigger = 0.0;
        } else {
            double ratio = (initial != 0.0) ? (threshold / initial) : std::numeric_limits<double>::quiet_NaN();
            if (!(ratio > 0.0) || !std::isfinite(ratio)) continue;
            first_trigger = std::log(ratio) / exponent;
            if (!std::isfinite(first_trigger) || first_trigger < 0.0) continue;
            if (first_trigger > context.base_t_end + 1e-12) {
                periodic_handled.insert(ev);
                ++horizon_limited;
                continue;
            }
        }
        double reset_ratio = threshold / reset_val;
        if (!(reset_ratio > 0.0) || !std::isfinite(reset_ratio)) continue;
        double period = std::log(reset_ratio) / exponent;
        if (!std::isfinite(period) || period <= 0.0) continue;
        std::vector<SchedItem> recurrence;
        double trig_t = first_trigger;
        int count = 0;
        while (trig_t <= context.base_t_end + 1e-12) {
            double exec_t = trig_t + *delay_opt;
            if (!std::isfinite(exec_t)) { recurrence.clear(); break; }
            std::vector<std::tuple<std::string, std::string, double>> step_actions;
            for (const auto& [var, _expr] : assigns) {
                double val = assign_vals.at(var);
                auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
                auto act = _assignment_action(context, var, *ev, exec_t, val, pat);
                if (!act.has_value()) { step_actions.clear(); break; }
                step_actions.push_back(*act);
            }
            if (step_actions.empty()) { recurrence.clear(); break; }
            SchedItem si;
            si.time = exec_t;
            si.sets = std::move(step_actions);
            recurrence.push_back(std::move(si));
            ++count;
            if (count > 10000) { recurrence.clear(); break; }
            trig_t = exec_t + period;
        }
        if (!recurrence.empty()) {
            for (auto& si : recurrence) scheduled.push_back(std::move(si));
            periodic_handled.insert(ev);
            ++periodic_converted;
        }
    }

    // 4. Constant-slope affine self-reset
    for (const SBMLEvent* ev : events) {
        if (periodic_handled.count(ev) > 0 || events.size() != 1) continue;
        auto parsed = _parse_affine_state_threshold(ev->trigger);
        if (!parsed.has_value()) continue;
        const auto& identifier = std::get<0>(*parsed);
        const auto& op = std::get<1>(*parsed);
        const auto& thresh_expr = std::get<2>(*parsed);
        auto thresh_opt = fold(thresh_expr);
        auto traj = context.resolve_affine_rate_for_event
            ? context.resolve_affine_rate_for_event(identifier, *ev) : std::nullopt;
        if (!traj.has_value() && context.resolve_affine_rate) {
            traj = context.resolve_affine_rate(identifier);
        }
        std::vector<std::pair<std::string, std::string>> assigns;
        for (const auto& a : ev->assignments) assigns.push_back(_event_assignment(a));
        std::optional<double> delay_opt = (!ev->delay.has_value() || ev->delay->empty())
            ? std::optional<double>(0.0) : fold(*ev->delay);
        bool is_parameter = context.is_param && context.is_param(identifier);
        auto species_target = is_parameter
            ? std::nullopt
            : (context.resolve_species_pattern ? context.resolve_species_pattern(identifier) : std::nullopt);
        std::map<std::string, std::string> assign_map;
        for (const auto& [var, expr] : assigns) assign_map[var] = expr;
        std::map<std::string, double> companion_vals;
        bool bad_comp = false;
        for (const auto& [var, expr] : assigns) {
            if (var != identifier) {
                auto fv = fold(expr);
                if (!fv.has_value() || !std::isfinite(*fv)) { bad_comp = true; break; }
                companion_vals[var] = *fv;
            }
        }
        bool bad_vars = false;
        for (const auto& [var, _] : assign_map) {
            bool ip = context.is_param && context.is_param(var);
            bool isp = context.resolve_species_pattern && context.resolve_species_pattern(var).has_value();
            if (!ip && !isp) { bad_vars = true; break; }
        }
        if (!thresh_opt.has_value() || !traj.has_value() || !delay_opt.has_value() ||
            !std::isfinite(*delay_opt) || *delay_opt < 0.0 ||
            assign_map.size() != assigns.size() || assign_map.count(identifier) == 0 ||
            (!is_parameter && !species_target.has_value()) ||
            bad_vars || bad_comp ||
            (ev->priority.has_value() && !ev->priority->empty() && !fold(*ev->priority).has_value())) {
            continue;
        }
        auto [initial, slope] = *traj;
        double threshold = *thresh_opt;
        if (!std::isfinite(initial) || !std::isfinite(slope) || slope == 0.0 || !std::isfinite(threshold)) {
            continue;
        }
        bool rising = ((op == "lt" || op == "leq") && slope < 0.0) ||
                      ((op == "gt" || op == "geq") && slope > 0.0);
        if (!rising) continue;
        bool initially_true = (op == "gt") ? (initial > threshold)
                            : ((op == "geq") ? (initial >= threshold)
                            : ((op == "lt") ? (initial < threshold)
                                            : (initial <= threshold)));
        double first_trigger = 0.0;
        if (initially_true) {
            if (ev->trigger_initial_value.value_or(true)) {
                periodic_handled.insert(ev);
                ++periodic_converted;
                continue;
            }
            first_trigger = 0.0;
        } else {
            first_trigger = (threshold - initial) / slope;
            if (!std::isfinite(first_trigger) || first_trigger < 0.0) continue;
        }
        const std::string& assignment = assign_map.at(identifier);
        double trigger_state = (first_trigger == 0.0 && initially_true) ? initial : threshold;
        double execution_state = trigger_state + slope * (*delay_opt);
        double value_time = ev->use_values_from_trigger_time
            ? first_trigger : (first_trigger + *delay_opt);
        double assign_state = ev->use_values_from_trigger_time
            ? trigger_state : execution_state;
        std::unordered_map<std::string, double> sv{{identifier, assign_state}};
        auto reset_val = fold_at_state(assignment, value_time, &sv, ev);
        if (!reset_val.has_value() || !std::isfinite(*reset_val)) continue;

        auto assignment_actions = [&](double self_val, double exec_t)
            -> std::optional<std::vector<std::tuple<std::string, std::string, double>>> {
            auto vals = companion_vals;
            vals[identifier] = self_val;
            std::vector<std::tuple<std::string, std::string, double>> actions;
            for (const auto& [var, _expr] : assigns) {
                auto tsp = (context.is_param && context.is_param(var))
                    ? std::nullopt
                    : (context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt);
                auto act = _assignment_action(context, var, *ev, exec_t, vals.at(var), tsp);
                if (!act.has_value()) return std::nullopt;
                actions.push_back(*act);
            }
            return actions;
        };

        bool reset_is_false = (op == "lt") ? (*reset_val >= threshold)
                            : ((op == "leq") ? (*reset_val > threshold)
                            : ((op == "gt") ? (*reset_val <= threshold)
                                            : (*reset_val < threshold)));
        if (!reset_is_false) {
            auto sa = assignment_actions(*reset_val, first_trigger + *delay_opt);
            if (!sa.has_value()) continue;
            SchedItem si;
            si.time = first_trigger + *delay_opt;
            si.sets = std::move(*sa);
            scheduled.push_back(std::move(si));
            periodic_handled.insert(ev);
            ++periodic_converted;
            continue;
        }
        reset_val = fold(assignment, value_time, &sv);
        if (!reset_val.has_value() || !std::isfinite(*reset_val)) continue;
        double period = (threshold - *reset_val) / slope;
        if (!std::isfinite(period) || period <= 0.0) continue;
        std::vector<SchedItem> recurrence;
        double trig_t = first_trigger;
        int count = 0;
        while (trig_t <= context.base_t_end + 1e-12) {
            double exec_t = trig_t + *delay_opt;
            if (!std::isfinite(exec_t)) { recurrence.clear(); break; }
            double ts = (trig_t == 0.0 && initially_true) ? initial : threshold;
            double es = ts + slope * (*delay_opt);
            double as = ev->use_values_from_trigger_time ? ts : es;
            double vt = ev->use_values_from_trigger_time ? trig_t : exec_t;
            std::unordered_map<std::string, double> dsv{{identifier, as}};
            auto val = fold(assignment, vt, &dsv);
            if (!val.has_value() || !std::isfinite(*val)) { recurrence.clear(); break; }
            auto sa = assignment_actions(*val, exec_t);
            if (!sa.has_value()) { recurrence.clear(); break; }
            SchedItem si;
            si.time = exec_t;
            si.sets = std::move(*sa);
            recurrence.push_back(std::move(si));
            ++count;
            if (count > 10000) { recurrence.clear(); break; }
            trig_t = exec_t + period;
        }
        if (!recurrence.empty()) {
            for (auto& si : recurrence) scheduled.push_back(std::move(si));
            periodic_handled.insert(ev);
            ++periodic_converted;
        }
    }

    // 5. Affine interval schedules & static initial gates
    struct AffineIntervalSpec {
        std::string identifier;
        std::string kind;
        double initial;
        double slope;
        double entry;
        double lower;
        double upper;
        double exit_time;
        std::string lower_op;
        std::string upper_op;
        double entry_state;
    };
    std::unordered_map<const SBMLEvent*, AffineIntervalSpec> affine_interval_schedules;
    std::set<const SBMLEvent*> affine_interval_no_action;
    std::set<const SBMLEvent*> static_event_no_action;
    std::unordered_map<const SBMLEvent*, std::unordered_map<std::string, double>> static_event_initial_fires;

    if (context.static_event_state && events.size() == 1) {
        const SBMLEvent* ev = events[0];
        if (auto st = _parse_affine_state_threshold(ev->trigger); st.has_value()) {
            const auto& [identifier, op, expr] = *st;
            auto init = context.resolve_initial_value ? context.resolve_initial_value(identifier) : std::nullopt;
            auto thresh = fold_initial(expr);
            if (init.has_value() && thresh.has_value() &&
                std::isfinite(*init) && std::isfinite(*thresh)) {
                bool init_true = (op == "gt") ? (*init > *thresh)
                               : ((op == "geq") ? (*init >= *thresh)
                               : ((op == "lt") ? (*init < *thresh) : (*init <= *thresh)));
                if (!init_true || ev->trigger_initial_value.value_or(true)) {
                    static_event_no_action.insert(ev);
                } else {
                    static_event_initial_fires[ev] = {{identifier, *init}};
                }
            }
        }
    }

    for (const SBMLEvent* ev : events) {
        if (ev->trigger_initial_value != std::optional<bool>(false)) continue;
        std::string expr = context.expand_functions
            ? context.expand_functions(ev->trigger) : ev->trigger;
        std::set<std::string> fn_names;
        for (std::size_t i = 0; i < expr.size();) {
            if (is_id_start(expr[i]) && (i == 0 || !is_word_ch(expr[i - 1]))) {
                std::size_t st = i;
                while (i < expr.size() && is_word_ch(expr[i])) ++i;
                if (is_followed_by_lparen(expr, i)) {
                    fn_names.insert(to_lower_str(std::string_view(expr).substr(st, i - st)));
                }
            } else {
                ++i;
            }
        }
        std::set<std::string> idents;
        bool has_time = false;
        for (const auto& id : expr_identifiers(expr)) {
            std::string l = to_lower_str(id);
            if (l == "time") has_time = true;
            if (fn_names.count(l) == 0) idents.insert(id);
        }
        if (idents.empty() || has_time) continue;
        std::unordered_map<std::string, double> init_vals;
        bool stat_res = true;
        std::set<std::string> std_idents;
        for (const auto& id : idents) {
            std_idents.insert(standardize_name(id));
            if (!context.is_param || !context.is_param(id)) { stat_res = false; break; }
            auto v = context.resolve_initial_value ? context.resolve_initial_value(id) : std::nullopt;
            if (!v.has_value() || !std::isfinite(*v)) { stat_res = false; break; }
            init_vals[id] = *v;
        }
        if (stat_res) {
            for (const SBMLEvent* other : events) {
                if (other == ev) continue;
                for (const auto& a : other->assignments) {
                    if (std_idents.count(standardize_name(_event_assignment(a).first)) > 0) {
                        stat_res = false; break;
                    }
                }
                if (!stat_res) break;
            }
        }
        if (!stat_res) continue;
        auto init_truth = fold(expr, std::nullopt, &init_vals, ev);
        if (init_truth == std::optional<double>(1.0)) {
            static_event_initial_fires[ev] = std::move(init_vals);
        }
    }

    for (const SBMLEvent* ev : events) {
        auto parsed_del = _parse_delayed_affine_state_interval(ev->trigger);
        auto parsed_int = _parse_affine_state_interval(ev->trigger);
        double interval_shift = 0.0;
        if (parsed_del.has_value()) {
            auto& [id_d, delay_expr, cmps] = *parsed_del;
            auto sv = fold(delay_expr);
            if (!sv.has_value() || !std::isfinite(*sv) || *sv < 0.0) continue;
            parsed_int = std::make_pair(id_d, cmps);
            interval_shift = *sv;
        }
        if (!parsed_int.has_value() || events.size() != 1) continue;
        const auto& [identifier, comparisons] = *parsed_int;
        std::vector<std::pair<std::string, std::optional<double>>> lower_bounds, upper_bounds;
        for (const auto& [op_c, expr_c] : comparisons) {
            if (op_c == "gt" || op_c == "geq") lower_bounds.emplace_back(op_c, fold(expr_c));
            if (op_c == "lt" || op_c == "leq") upper_bounds.emplace_back(op_c, fold(expr_c));
        }
        if (lower_bounds.size() != 1 || upper_bounds.size() != 1 ||
            !lower_bounds[0].second.has_value() || !upper_bounds[0].second.has_value()) {
            continue;
        }
        const std::string& lower_op = lower_bounds[0].first;
        double lower = *lower_bounds[0].second;
        const std::string& upper_op = upper_bounds[0].first;
        double upper = *upper_bounds[0].second;
        if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper) continue;
        auto traj = context.resolve_affine_rate_for_event
            ? context.resolve_affine_rate_for_event(identifier, *ev) : std::nullopt;
        std::string kind = "affine";
        if (!traj.has_value()) {
            auto expo = context.resolve_exponential_rate_for_event
                ? context.resolve_exponential_rate_for_event(identifier, *ev) : std::nullopt;
            if (expo.has_value()) { traj = expo; kind = "exponential"; }
        }
        if (!traj.has_value()) continue;
        auto [initial, slope] = *traj;
        if (!std::isfinite(initial) || !std::isfinite(slope) || slope == 0.0) continue;
        if (kind == "exponential") {
            bool assigns_id = false;
            for (const auto& a : ev->assignments) {
                if (standardize_name(_event_assignment(a).first) == standardize_name(identifier)) {
                    assigns_id = true; break;
                }
            }
            if (assigns_id) continue;
        }
        auto inside = [&](double v) {
            bool lok = (lower_op == "gt") ? (v > lower) : (v >= lower);
            bool uok = (upper_op == "lt") ? (v < upper) : (v <= upper);
            return lok && uok;
        };
        bool init_inside = inside(initial);
        if (init_inside && ev->trigger_initial_value.value_or(true)) {
            affine_interval_no_action.insert(ev);
            continue;
        }
        double entry = 0.0, exit_time = 0.0, entry_state = 0.0;
        if (kind == "affine") {
            if (slope > 0.0) {
                entry = init_inside ? 0.0 : (interval_shift + (lower - initial) / slope);
                exit_time = interval_shift + (upper - initial) / slope;
            } else {
                entry = init_inside ? 0.0 : (interval_shift + (upper - initial) / slope);
                exit_time = interval_shift + (lower - initial) / slope;
            }
            entry_state = initial + slope * entry;
        } else {
            if (initial <= 0.0 || lower <= 0.0 || upper <= 0.0) continue;
            if (slope > 0.0) {
                entry = init_inside ? 0.0 : (interval_shift + std::log(lower / initial) / slope);
                exit_time = interval_shift + std::log(upper / initial) / slope;
                entry_state = init_inside ? initial : lower;
            } else {
                entry = init_inside ? 0.0 : (interval_shift + std::log(upper / initial) / slope);
                exit_time = interval_shift + std::log(lower / initial) / slope;
                entry_state = init_inside ? initial : upper;
            }
            if (parsed_del.has_value()) {
                entry_state = initial * std::exp(slope * entry);
            }
        }
        if (!std::isfinite(entry) || !std::isfinite(exit_time) || entry < 0.0 || exit_time <= entry) {
            affine_interval_no_action.insert(ev);
            continue;
        }
        affine_interval_schedules[ev] = AffineIntervalSpec{
            identifier, kind, initial, slope, entry, lower, upper, exit_time,
            lower_op, upper_op, entry_state};
    }

    std::function<bool(std::string_view, const std::unordered_map<std::string, double>&)>
        provably_false_in_horizon =
            [&](std::string_view expr_in, const std::unordered_map<std::string, double>& dyn_vals) -> bool {
        std::string norm = trim_str(expr_in);
        if (auto inner = match_single_call(norm, "and"); inner.has_value()) {
            auto args = _split_arguments(*inner);
            if (!args.has_value() || args->empty()) return false;
            for (const auto& a : *args) {
                if (provably_false_in_horizon(a, dyn_vals)) return true;
            }
            return false;
        }
        if (auto inner = match_single_call(norm, "or"); inner.has_value()) {
            auto args = _split_arguments(*inner);
            if (!args.has_value() || args->empty()) return false;
            for (const auto& a : *args) {
                if (!provably_false_in_horizon(a, dyn_vals)) return false;
            }
            return true;
        }
        if (auto cmp = _match_comparison_call(norm); cmp.has_value()) {
            const auto& [op_c, args_txt] = *cmp;
            auto args = _split_arguments(args_txt);
            if (args.has_value() && args->size() == 2) {
                std::string lt = _strip_outer_parens((*args)[0]);
                std::string rt = _strip_outer_parens((*args)[1]);
                if (to_lower_str(lt) == "time") {
                    if (op_c != "gt" && op_c != "geq") return false;
                    auto b = fold(rt, std::nullopt, &dyn_vals);
                    if (b.has_value()) {
                        bool val = (op_c == "gt") ? (context.base_t_end > *b) : (context.base_t_end >= *b);
                        return !val;
                    }
                }
                if (to_lower_str(rt) == "time") {
                    if (op_c != "lt" && op_c != "leq") return false;
                    auto b = fold(lt, std::nullopt, &dyn_vals);
                    if (b.has_value()) {
                        bool val = (op_c == "lt") ? (*b < context.base_t_end) : (*b <= context.base_t_end);
                        return !val;
                    }
                }
            }
        }
        auto val = fold(norm, std::nullopt, &dyn_vals);
        return val == std::optional<double>(0.0);
    };

    std::stable_sort(periodic_changes.begin(), periodic_changes.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::unordered_map<std::string, double> initial_state;
    for (const auto& id : periodic_target_ids) {
        if (auto it = periodic_initial_values.find(id); it != periodic_initial_values.end()) {
            initial_state[id] = it->second;
        } else if (context.resolve_initial_value) {
            if (auto iv = context.resolve_initial_value(id); iv.has_value()) initial_state[id] = *iv;
        }
    }

    for (const SBMLEvent* ev : events) {
        if (periodic_handled.count(ev) > 0) continue;
        std::set<std::string> symbol_ids;
        for (const auto& id : expr_identifiers(ev->trigger)) {
            if (context.is_param && context.is_param(id)) symbol_ids.insert(id);
        }
        std::set<std::string> self_targets;
        for (const auto& a : ev->assignments) {
            auto v = _event_assignment(a).first;
            if (context.is_param && context.is_param(v)) self_targets.insert(v);
        }
        bool ok = !symbol_ids.empty();
        for (const auto& s : symbol_ids) {
            if (periodic_rate_state_ids.count(s) > 0 ||
                (context.resolve_rate_rule_expression_for_event &&
                 context.resolve_rate_rule_expression_for_event(s, *ev).has_value())) {
                ok = false; break;
            }
            if (periodic_target_ids.count(s) == 0 && self_targets.count(s) == 0 &&
                !(context.is_compile_time_constant && context.is_compile_time_constant(s))) {
                ok = false; break;
            }
        }
        if (ok) {
            for (const SBMLEvent* other : events) {
                if (periodic_handled.count(other) > 0 || other == ev) continue;
                for (const auto& a : other->assignments) {
                    if (symbol_ids.count(_event_assignment(a).first) > 0) { ok = false; break; }
                }
                if (!ok) break;
            }
        }
        if (!ok) continue;
        auto dyn_state = initial_state;
        std::unordered_map<std::string, double> self_init;
        for (const auto& id : self_targets) {
            auto iv = context.resolve_initial_value ? context.resolve_initial_value(id) : std::nullopt;
            if (!iv.has_value()) { ok = false; break; }
            self_init[id] = *iv;
            dyn_state[id] = *iv;
        }
        if (!ok) continue;
        auto init_truth = fold(ev->trigger, std::nullopt, &dyn_state);
        if (init_truth != std::optional<double>(0.0) &&
            !provably_false_in_horizon(ev->trigger, dyn_state)) {
            continue;
        }
        bool always_false = true;
        for (const auto& [_t, changes] : periodic_changes) {
            for (const auto& [k, v] : changes) dyn_state[k] = v;
            auto tv = fold(ev->trigger, std::nullopt, &dyn_state);
            if (tv != std::optional<double>(0.0) &&
                !provably_false_in_horizon(ev->trigger, dyn_state)) {
                always_false = false;
                break;
            }
        }
        if (always_false) {
            event_proven_inactive.insert(ev);
            if (!periodic_target_ids.empty()) {
                periodic_handled.insert(ev);
                periodic_target_ids.insert(self_targets.begin(), self_targets.end());
                for (const auto& [k, v] : self_init) {
                    periodic_initial_values[k] = v;
                    initial_state[k] = v;
                }
                ++periodic_converted;
            }
        }
    }

    // 6. Rate-rule abs(state) < threshold proven inactive across periodic_changes
    for (const SBMLEvent* ev : events) {
        if (periodic_handled.count(ev) > 0 || periodic_changes.empty()) continue;
        auto abs_t = _match_comparison_call(ev->trigger);
        if (!abs_t.has_value() || (abs_t->first != "gt" && abs_t->first != "geq")) continue;
        auto args = _split_arguments(abs_t->second);
        if (!args.has_value() || args->size() != 2) continue;
        std::string a0_l = to_lower_str(trim_str((*args)[0]));
        std::optional<std::string> abs_inner;
        if (a0_l.rfind("abs", 0) == 0) abs_inner = match_single_call((*args)[0], (*args)[0].substr(0, 3));
        if (!abs_inner.has_value() || !is_plain_ident(*abs_inner)) continue;
        const std::string& identifier = *abs_inner;
        auto thresh = fold((*args)[1], std::nullopt, nullptr, ev);
        auto init_val = context.resolve_initial_value ? context.resolve_initial_value(identifier) : std::nullopt;
        auto rate_expr = context.resolve_rate_rule_expression_for_event
            ? context.resolve_rate_rule_expression_for_event(identifier, *ev) : std::nullopt;
        if (!thresh.has_value() || !std::isfinite(*thresh) || *thresh <= 0.0 ||
            !init_val.has_value() || !std::isfinite(*init_val) || !rate_expr.has_value()) {
            continue;
        }
        bool assigned_by_any = false;
        std::string std_id = standardize_name(identifier);
        for (const SBMLEvent* cand : events) {
            for (const auto& a : cand->assignments) {
                if (standardize_name(_event_assignment(a).first) == std_id) {
                    assigned_by_any = true; break;
                }
            }
            if (assigned_by_any) break;
        }
        if (assigned_by_any) continue;
        std::set<std::string> rate_syms;
        std::string exp_rate = context.expand_functions ? context.expand_functions(*rate_expr) : *rate_expr;
        for (const auto& s : expr_identifiers(exp_rate)) {
            std::string sl = to_lower_str(s);
            if (sl != "pi" && sl != "exponentiale") rate_syms.insert(s);
        }
        bool rs_ok = !rate_syms.empty();
        for (const auto& s : rate_syms) {
            if (periodic_rate_state_ids.count(s) > 0 ||
                (context.resolve_rate_rule_expression_for_event &&
                 context.resolve_rate_rule_expression_for_event(s, *ev).has_value())) {
                rs_ok = false; break;
            }
            if (periodic_target_ids.count(s) == 0 &&
                !(context.is_compile_time_constant && context.is_compile_time_constant(s))) {
                rs_ok = false; break;
            }
        }
        if (rs_ok) {
            for (const SBMLEvent* other : events) {
                if (periodic_handled.count(other) > 0 || other == ev) continue;
                for (const auto& a : other->assignments) {
                    std::string av = standardize_name(_event_assignment(a).first);
                    for (const auto& s : rate_syms) {
                        if (av == standardize_name(s)) { rs_ok = false; break; }
                    }
                    if (!rs_ok) break;
                }
                if (!rs_ok) break;
            }
        }
        if (!rs_ok) continue;
        auto dyn_vals = initial_state;
        double state_val = *init_val;
        double cur_t = 0.0;
        auto safely_below = [&](double v) {
            double tol = 1e-12 * std::max({1.0, *thresh, std::abs(v)});
            return std::abs(v) < *thresh - tol;
        };
        bool stays_below = safely_below(state_val);
        for (const auto& [ch_t, changes] : periodic_changes) {
            if (ch_t < cur_t || ch_t > context.base_t_end) continue;
            auto slope = fold(*rate_expr, cur_t, &dyn_vals, ev);
            if (!slope.has_value() || !std::isfinite(*slope)) { stays_below = false; break; }
            state_val += (*slope) * (ch_t - cur_t);
            stays_below = stays_below && safely_below(state_val);
            for (const auto& [k, v] : changes) dyn_vals[k] = v;
            cur_t = ch_t;
        }
        if (stays_below) {
            auto slope = fold(*rate_expr, cur_t, &dyn_vals, ev);
            if (!slope.has_value() || !std::isfinite(*slope)) stays_below = false;
            else {
                state_val += (*slope) * (context.base_t_end - cur_t);
                stays_below = safely_below(state_val);
            }
        }
        if (stays_below) {
            event_proven_inactive.insert(ev);
            periodic_handled.insert(ev);
            std::set<std::string> self_t;
            for (const auto& a : ev->assignments) {
                auto v = _event_assignment(a).first;
                if (context.is_param && context.is_param(v)) self_t.insert(v);
            }
            std::unordered_map<std::string, double> self_iv;
            bool iv_ok = true;
            for (const auto& t : self_t) {
                auto iv = context.resolve_initial_value ? context.resolve_initial_value(t) : std::nullopt;
                if (!iv.has_value()) { iv_ok = false; break; }
                self_iv[t] = *iv;
            }
            if (!iv_ok) {
                periodic_handled.erase(ev);
                event_proven_inactive.erase(ev);
                continue;
            }
            periodic_target_ids.insert(self_t.begin(), self_t.end());
            for (const auto& [k, v] : self_iv) {
                periodic_initial_values[k] = v;
                initial_state[k] = v;
            }
            ++periodic_converted;
        }
    }

    // 7. Gated time triggers proven against periodic_changes
    for (const SBMLEvent* ev : events) {
        if (periodic_handled.count(ev) > 0 ||
            (ev->delay.has_value() && !ev->delay->empty()) ||
            (ev->priority.has_value() && !ev->priority->empty())) {
            continue;
        }
        auto terms = _split_call_arguments(ev->trigger);
        if (!terms.has_value()) continue;
        std::vector<std::string> time_terms, gate_terms;
        for (const auto& t : *terms) {
            std::string tl = to_lower_str(trim_str(t));
            bool is_geq_time = false;
            if (tl.rfind("geq", 0) == 0) {
                if (auto inner = match_single_call(tl, "geq"); inner.has_value()) {
                    auto args = _split_arguments(*inner);
                    if (args.has_value() && args->size() == 2 && trim_str((*args)[0]) == "time") is_geq_time = true;
                }
            }
            if (is_geq_time) time_terms.push_back(t);
            else gate_terms.push_back(t);
        }
        if (time_terms.size() != 1 || gate_terms.empty()) continue;
        auto thresh_expr = parse_time_threshold(time_terms[0]);
        auto trig_t = thresh_expr.has_value() ? fold(*thresh_expr, std::nullopt, nullptr, ev) : std::nullopt;
        if (!trig_t.has_value() || !std::isfinite(*trig_t) || *trig_t <= 0.0 ||
            *trig_t > context.base_t_end) {
            continue;
        }
        std::set<std::string> gate_syms;
        for (const auto& gt : gate_terms) {
            for (const auto& sym : expr_identifiers(gt)) {
                if (!is_reserved_trigger_symbol(sym)) {
                    gate_syms.insert(sym);
                }
            }
        }
        bool g_ok = true;
        for (const auto& s : gate_syms) {
            if (periodic_target_ids.count(s) == 0 &&
                !(context.is_compile_time_constant && context.is_compile_time_constant(s))) {
                g_ok = false; break;
            }
            if (context.resolve_rate_rule_expression_for_event &&
                context.resolve_rate_rule_expression_for_event(s, *ev).has_value()) {
                g_ok = false; break;
            }
        }
        if (g_ok) {
            for (const SBMLEvent* other : events) {
                if (periodic_handled.count(other) > 0 || other == ev) continue;
                for (const auto& a : other->assignments) {
                    std::string av = standardize_name(_event_assignment(a).first);
                    for (const auto& s : gate_syms) {
                        if (av == standardize_name(s)) { g_ok = false; break; }
                    }
                    if (!g_ok) break;
                }
                if (!g_ok) break;
            }
        }
        if (!g_ok) continue;
        auto gate_is_true = [&](const std::unordered_map<std::string, double>& vals) {
            for (const auto& gt : gate_terms) {
                auto v = fold(gt, *trig_t, &vals, ev);
                if (!v.has_value() || *v == 0.0) return false;
            }
            return true;
        };
        auto values_before = initial_state;
        auto values_after = initial_state;
        for (const auto& [ch_t, changes] : periodic_changes) {
            double ttol = 1e-12 * std::max(1.0, std::abs(*trig_t));
            bool same_t = std::abs(ch_t - *trig_t) <= ttol;
            if (ch_t < *trig_t && !same_t) {
                for (const auto& [k, v] : changes) { values_before[k] = v; values_after[k] = v; }
            } else if (same_t) {
                for (const auto& [k, v] : changes) values_after[k] = v;
            }
        }
        if (!gate_is_true(values_before) || !gate_is_true(values_after)) continue;
        bool stays_true = true;
        for (const auto& [ch_t, changes] : periodic_changes) {
            if (ch_t <= *trig_t) continue;
            for (const auto& [k, v] : changes) values_after[k] = v;
            if (!gate_is_true(values_after)) { stays_true = false; break; }
        }
        if (!stays_true) continue;

        std::vector<std::tuple<std::string, std::string, double>> assigns;
        std::set<std::string> ev_targets;
        std::set<std::string> gate_syms_std, periodic_t_std;
        for (const auto& s : gate_syms) gate_syms_std.insert(standardize_name(s));
        for (const auto& s : periodic_target_ids) periodic_t_std.insert(standardize_name(s));
        for (const auto& a : ev->assignments) {
            auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
            std::string svar = standardize_name(var);
            bool other_assigns = false;
            for (const SBMLEvent* other : events) {
                if (other == ev) continue;
                for (const auto& oa : other->assignments) {
                    if (standardize_name(_event_assignment(oa).first) == svar) {
                        other_assigns = true; break;
                    }
                }
                if (other_assigns) break;
            }
            if (!context.is_param || !context.is_param(var) || ev_targets.count(svar) > 0 ||
                gate_syms_std.count(svar) > 0 || periodic_t_std.count(svar) > 0 || other_assigns) {
                assigns.clear(); break;
            }
            auto val = fold(expr, *trig_t, nullptr, ev);
            if (!val.has_value() || !std::isfinite(*val)) { assigns.clear(); break; }
            ev_targets.insert(svar);
            assigns.emplace_back("param", svar, *val);
        }
        if (assigns.empty()) continue;
        for (const auto& [_k, target, val] : assigns) {
            scheduled_values.emplace_back(*trig_t, target, val);
        }
        SchedItem si;
        si.time = *trig_t;
        si.sets = std::move(assigns);
        si.event = ev;
        scheduled.push_back(std::move(si));
        periodic_handled.insert(ev);
        periodic_target_ids.insert(ev_targets.begin(), ev_targets.end());
        for (const auto& v : ev_targets) {
            if (context.resolve_initial_value) {
                if (auto iv = context.resolve_initial_value(v); iv.has_value()) {
                    periodic_initial_values[v] = *iv;
                }
            }
        }
        ++periodic_converted;
    }

    auto fixed_execution_time = [&](const SBMLEvent* ev) -> double {
        auto thresh = parse_time_threshold(ev->trigger);
        if (!thresh.has_value()) return std::numeric_limits<double>::infinity();
        auto tt = fold(*thresh, std::nullopt, nullptr, ev);
        if (!tt.has_value() || !std::isfinite(*tt)) return std::numeric_limits<double>::infinity();
        double d = 0.0;
        if (ev->delay.has_value() && !ev->delay->empty()) {
            auto fd = fold(*ev->delay, *tt, nullptr, ev);
            if (!fd.has_value()) return std::numeric_limits<double>::infinity();
            d = *fd;
        }
        if (!std::isfinite(d) || d < 0.0) return std::numeric_limits<double>::infinity();
        return *tt + d;
    };

    std::vector<std::pair<std::size_t, const SBMLEvent*>> ordered_events;
    ordered_events.reserve(events.size());
    for (std::size_t i = 0; i < events.size(); ++i) ordered_events.emplace_back(i, events[i]);
    if (context.static_event_state) {
        std::sort(ordered_events.begin(), ordered_events.end(),
                  [&](const auto& a, const auto& b) {
                      double ta = fixed_execution_time(a.second);
                      double tb = fixed_execution_time(b.second);
                      if (ta != tb) return ta < tb;
                      return a.first < b.first;
                  });
    }

    int normal_converted = 0;
    std::set<const SBMLEvent*> recurrent_handled;
    std::string meth_l = to_lower_str(context.method);

    // 8. First-order 3-species cycle
    if (events.size() == 1 && meth_l != "ssa") {
        const SBMLEvent* ev = events[0];
        auto cycle_sys = context.resolve_first_order_cycle_event_system
            ? context.resolve_first_order_cycle_event_system() : std::nullopt;
        auto parsed_ct = _parse_affine_state_threshold(ev->trigger);
        if (cycle_sys.has_value() && parsed_ct.has_value()) {
            auto [cycle_ids_arr, cycle_rates_arr] = *cycle_sys;
            const auto& [identifier, op, thresh_expr] = *parsed_ct;
            std::vector<std::string> cycle_ids(cycle_ids_arr.begin(), cycle_ids_arr.end());
            std::vector<double> cycle_rates(cycle_rates_arr.begin(), cycle_rates_arr.end());
            std::vector<std::string> norm_cycle_ids;
            std::optional<std::size_t> trig_idx;
            std::string std_id = standardize_name(identifier);
            for (std::size_t i = 0; i < cycle_ids.size(); ++i) {
                std::string nid = standardize_name(cycle_ids[i]);
                norm_cycle_ids.push_back(nid);
                if (!trig_idx.has_value() && nid == std_id) trig_idx = i;
            }
            if (trig_idx.has_value()) {
                std::rotate(cycle_ids.begin(), cycle_ids.begin() + *trig_idx, cycle_ids.end());
                std::rotate(cycle_rates.begin(), cycle_rates.begin() + *trig_idx, cycle_rates.end());
                std::rotate(norm_cycle_ids.begin(), norm_cycle_ids.begin() + *trig_idx, norm_cycle_ids.end());
            }
            auto thresh_syms = expr_id_runs(thresh_expr);
            auto delay_syms = expr_id_runs(ev->delay.value_or(""));
            auto threshold = fold(thresh_expr, std::nullopt, nullptr, ev);
            std::optional<double> delay_v = (!ev->delay.has_value() || ev->delay->empty())
                ? std::optional<double>(0.0) : fold(*ev->delay, std::nullopt, nullptr, ev);
            std::unordered_map<std::string, double> state_vals;
            bool sv_ok = true;
            for (const auto& sid : cycle_ids) {
                auto iv = context.resolve_initial_value ? context.resolve_initial_value(sid) : std::nullopt;
                if (!iv.has_value() || !std::isfinite(*iv) || *iv < 0.0) { sv_ok = false; break; }
                state_vals[sid] = *iv;
            }
            bool syms_ok = true;
            for (const auto& s : thresh_syms) {
                if (!context.is_compile_time_constant || !context.is_compile_time_constant(s)) {
                    syms_ok = false; break;
                }
            }
            for (const auto& s : delay_syms) {
                if (!context.is_compile_time_constant || !context.is_compile_time_constant(s)) {
                    syms_ok = false; break;
                }
            }
            bool supported = trig_idx.has_value() &&
                (op == "lt" || op == "leq" || op == "gt" || op == "geq") &&
                (!ev->priority.has_value() || ev->priority->empty()) &&
                ev->trigger_persistent.value_or(true) &&
                ev->use_values_from_trigger_time &&
                fold_initial(ev->trigger) == std::optional<double>(0.0) &&
                threshold.has_value() && std::isfinite(*threshold) &&
                delay_v.has_value() && std::isfinite(*delay_v) && *delay_v >= 0.0 &&
                syms_ok && sv_ok &&
                std::abs(state_vals.at(cycle_ids[0]) - *threshold) >
                    1e-13 * std::max({1e-300, std::abs(*threshold), std::abs(state_vals.at(cycle_ids[0]))});
            std::vector<std::tuple<std::string, std::string, std::string>> assign_targets;
            std::set<std::string> seen_targets;
            if (supported) {
                for (const auto& a : ev->assignments) {
                    auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
                    std::string nvar = standardize_name(var);
                    auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
                    bool in_cycle = std::find(norm_cycle_ids.begin(), norm_cycle_ids.end(), nvar) != norm_cycle_ids.end();
                    if (!in_cycle || !pat.has_value() || seen_targets.count(nvar) > 0 || trim_str(expr).empty()) {
                        supported = false; break;
                    }
                    seen_targets.insert(nvar);
                    assign_targets.emplace_back(var, *pat, expr);
                }
                if (assign_targets.empty()) supported = false;
            }
            if (supported) {
                std::vector<double> cur_vals;
                for (const auto& sid : cycle_ids) cur_vals.push_back(state_vals.at(sid));
                double cur_time = 0.0;
                std::vector<SchedItem> cycle_sched;
                struct PendingCycle {
                    double time;
                    std::vector<std::tuple<std::string, std::string, double>> sets;
                    std::vector<std::pair<std::string, double>> vals;
                };
                std::vector<PendingCycle> pending;
                bool trig_active = false;
                bool ev_armed = true;
                bool loop_ok = false;
                for (int iter = 0; iter < 10000; ++iter) {
                    double remaining = context.base_t_end - cur_time;
                    if (remaining <= 1e-12) { loop_ok = true; break; }
                    auto crossing = _first_order_cycle_next_trigger_crossing(
                        cur_vals, cycle_rates, *threshold, op, remaining);
                    if (!crossing.has_value()) { supported = false; break; }
                    auto [cross_delta, enters_true] = *crossing;
                    double cross_time = std::isfinite(cross_delta)
                        ? (cur_time + cross_delta)
                        : std::numeric_limits<double>::infinity();
                    double due_time = std::numeric_limits<double>::infinity();
                    for (const auto& p : pending) due_time = std::min(due_time, p.time);
                    if (!std::isfinite(cross_time) && !std::isfinite(due_time)) { loop_ok = true; break; }
                    if (std::isfinite(cross_time) && std::isfinite(due_time) &&
                        std::abs(cross_time - due_time) <= 1e-12) {
                        supported = false; break;
                    }
                    if (cross_time < due_time) {
                        auto traj = _first_order_cycle_trajectory(cur_vals, cycle_rates);
                        auto cvals = traj.has_value() ? traj->state_at(cross_delta) : std::nullopt;
                        if (!cvals.has_value() || enters_true == trig_active) {
                            supported = false; break;
                        }
                        cur_vals.assign(cvals->begin(), cvals->end());
                        cur_time = cross_time;
                        trig_active = enters_true;
                        if (!enters_true) {
                            ev_armed = true;
                        } else if (ev_armed) {
                            std::unordered_map<std::string, double> trig_snap;
                            for (std::size_t i = 0; i < cycle_ids.size(); ++i) trig_snap[cycle_ids[i]] = cur_vals[i];
                            auto next_vals = trig_snap;
                            std::vector<std::tuple<std::string, std::string, double>> s_sets;
                            std::vector<std::pair<std::string, double>> e_vals;
                            for (const auto& [var, pat, expr] : assign_targets) {
                                auto val = fold_at_state(expr, cross_time, &trig_snap, ev);
                                if (!val.has_value() || !std::isfinite(*val) || *val < 0.0) {
                                    supported = false; break;
                                }
                                auto act = _assignment_action(context, var, *ev, cross_time, *val, pat);
                                if (!act.has_value()) { supported = false; break; }
                                s_sets.push_back(*act);
                                std::string nvar = standardize_name(var);
                                e_vals.emplace_back(nvar, *val);
                                for (std::size_t i = 0; i < norm_cycle_ids.size(); ++i) {
                                    if (norm_cycle_ids[i] == nvar) { next_vals[cycle_ids[i]] = *val; break; }
                                }
                            }
                            if (!supported) break;
                            ev_armed = false;
                            if (*delay_v > 0.0) {
                                double exec_t = cross_time + *delay_v;
                                if (exec_t <= context.base_t_end + 1e-12) {
                                    pending.push_back({std::min(exec_t, context.base_t_end),
                                                       std::move(s_sets), std::move(e_vals)});
                                }
                            } else {
                                double ttarg = next_vals.at(cycle_ids[0]);
                                double tscale = std::max({1e-300, std::abs(*threshold), std::abs(ttarg)});
                                if (std::abs(ttarg - *threshold) <= 1e-13 * tscale) {
                                    supported = false; break;
                                }
                                SchedItem si;
                                si.time = cross_time;
                                si.sets = std::move(s_sets);
                                si.event = ev;
                                si.values = std::move(e_vals);
                                cycle_sched.push_back(std::move(si));
                                auto post_trig = fold_at_state(ev->trigger, cross_time, &next_vals, ev);
                                if (!post_trig.has_value() || !std::isfinite(*post_trig)) {
                                    supported = false; break;
                                }
                                trig_active = (*post_trig != 0.0);
                                if (!trig_active) ev_armed = true;
                                for (std::size_t i = 0; i < cycle_ids.size(); ++i) {
                                    cur_vals[i] = next_vals.at(cycle_ids[i]);
                                }
                            }
                        }
                    } else {
                        auto traj = _first_order_cycle_trajectory(cur_vals, cycle_rates);
                        auto dvals = traj.has_value() ? traj->state_at(due_time - cur_time) : std::nullopt;
                        if (!dvals.has_value()) { supported = false; break; }
                        cur_vals.assign(dvals->begin(), dvals->end());
                        cur_time = due_time;
                        std::vector<std::size_t> due_indices;
                        for (std::size_t i = 0; i < pending.size(); ++i) {
                            if (std::abs(pending[i].time - due_time) <= 1e-12) due_indices.push_back(i);
                        }
                        if (due_indices.size() != 1) { supported = false; break; }
                        PendingCycle due_item = std::move(pending[due_indices[0]]);
                        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(due_indices[0]));
                        std::unordered_map<std::string, double> next_vals;
                        for (std::size_t i = 0; i < cycle_ids.size(); ++i) next_vals[cycle_ids[i]] = cur_vals[i];
                        for (const auto& [nvar, val] : due_item.vals) {
                            for (std::size_t i = 0; i < norm_cycle_ids.size(); ++i) {
                                if (norm_cycle_ids[i] == nvar) { next_vals[cycle_ids[i]] = val; break; }
                            }
                        }
                        auto post_trig = fold_at_state(ev->trigger, cur_time, &next_vals, ev);
                        if (!post_trig.has_value() || !std::isfinite(*post_trig)) {
                            supported = false; break;
                        }
                        double ttarg = next_vals.at(cycle_ids[0]);
                        double tscale = std::max({1e-300, std::abs(*threshold), std::abs(ttarg)});
                        if (std::abs(ttarg - *threshold) <= 1e-13 * tscale) {
                            supported = false; break;
                        }
                        bool trig_after = (*post_trig != 0.0);
                        if (!trig_active && trig_after) { supported = false; break; }
                        if (trig_active && !trig_after) ev_armed = true;
                        trig_active = trig_after;
                        for (std::size_t i = 0; i < cycle_ids.size(); ++i) {
                            cur_vals[i] = next_vals.at(cycle_ids[i]);
                        }
                        SchedItem si;
                        si.time = cur_time;
                        si.sets = std::move(due_item.sets);
                        si.event = ev;
                        si.values = std::move(due_item.vals);
                        cycle_sched.push_back(std::move(si));
                    }
                }
                if (!loop_ok) supported = false;
                if (supported) {
                    for (auto& si : cycle_sched) scheduled.push_back(std::move(si));
                    recurrent_handled.insert(ev);
                    ++normal_converted;
                    if (cycle_sched.empty()) {
                        event_proven_inactive.insert(ev);
                        ++horizon_limited;
                    }
                }
            }
        }
    }

    // 9. First-order 2-species transfer
    if (events.size() == 2 && meth_l != "ssa") {
        auto transfer_sys = context.resolve_first_order_transfer_event_system
            ? context.resolve_first_order_transfer_event_system() : std::nullopt;
        if (transfer_sys.has_value()) {
            auto [source_id, sink_id, transfer_rate] = *transfer_sys;
            std::string source_key = standardize_name(source_id);
            std::string sink_key = standardize_name(sink_id);
            auto src_init = context.resolve_initial_value ? context.resolve_initial_value(source_id) : std::nullopt;
            auto snk_init = context.resolve_initial_value ? context.resolve_initial_value(sink_id) : std::nullopt;
            bool xfer_ok = (source_key != sink_key) && src_init.has_value() && snk_init.has_value() &&
                           std::isfinite(*src_init) && std::isfinite(*snk_init) &&
                           *src_init >= 0.0 && *snk_init >= 0.0 &&
                           std::isfinite(transfer_rate) && transfer_rate > 0.0 &&
                           std::isfinite(context.base_t_end) && context.base_t_end > 0.0;
            struct XferPlan {
                const SBMLEvent* ev;
                std::string identifier;
                std::string op;
                double threshold;
                double delay;
                std::vector<std::tuple<std::string, std::string, std::string>> assigns;
            };
            std::vector<XferPlan> plans;
            std::set<std::string> roles;
            if (xfer_ok) {
                for (const SBMLEvent* ev : events) {
                    auto parsed = _parse_affine_state_threshold(ev->trigger);
                    if (!parsed.has_value()) { xfer_ok = false; break; }
                    const auto& [id_t, op_t, tex_t] = *parsed;
                    std::string nid = standardize_name(id_t);
                    std::string role;
                    if (nid == source_key && op_t == "lt") role = "source";
                    else if (nid == sink_key && op_t == "gt") role = "sink";
                    else { xfer_ok = false; break; }
                    std::string exp_t = context.expand_functions ? context.expand_functions(tex_t) : tex_t;
                    std::string exp_d = context.expand_functions
                        ? context.expand_functions(ev->delay.value_or("")) : ev->delay.value_or("");
                    bool bad_sym = false;
                    for (const auto& sym : expr_identifiers(exp_t)) {
                        std::string ns = standardize_name(sym);
                        if (ns == source_key || ns == sink_key || ns == "time") { bad_sym = true; break; }
                    }
                    for (const auto& sym : expr_identifiers(exp_d)) {
                        std::string ns = standardize_name(sym);
                        if (ns == source_key || ns == sink_key || ns == "time") { bad_sym = true; break; }
                    }
                    auto dv = (!ev->delay.has_value() || ev->delay->empty())
                        ? std::optional<double>(0.0) : fold(*ev->delay, std::nullopt, nullptr, ev);
                    auto tv = fold(tex_t, std::nullopt, nullptr, ev);
                    if (bad_sym || !tv.has_value() || !std::isfinite(*tv) || *tv <= 0.0 ||
                        !dv.has_value() || !std::isfinite(*dv) || *dv < 0.0 ||
                        (ev->priority.has_value() && !ev->priority->empty()) ||
                        ev->trigger_initial_value != std::optional<bool>(true) ||
                        ev->trigger_persistent != std::optional<bool>(true) ||
                        ev->use_values_from_trigger_time != std::optional<bool>(true) ||
                        roles.count(role) > 0) {
                        xfer_ok = false; break;
                    }
                    roles.insert(role);
                    std::vector<std::tuple<std::string, std::string, std::string>> atargs;
                    std::set<std::string> seen;
                    for (const auto& a : ev->assignments) {
                        auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
                        std::string tk = standardize_name(var);
                        auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
                        if ((tk != source_key && tk != sink_key) || !pat.has_value() ||
                            seen.count(tk) > 0 || trim_str(expr).empty()) {
                            xfer_ok = false; break;
                        }
                        seen.insert(tk);
                        atargs.emplace_back(var, *pat, expr);
                    }
                    if (!xfer_ok || atargs.empty()) { xfer_ok = false; break; }
                    plans.push_back({ev, id_t, op_t, *tv, *dv, std::move(atargs)});
                }
            }
            if (xfer_ok && roles == std::set<std::string>{"source", "sink"}) {
                std::unordered_map<std::string, double> tstate{{source_id, *src_init}, {sink_id, *snk_init}};
                std::vector<bool> tactive;
                for (const auto& pl : plans) {
                    auto it = tstate.find(pl.identifier);
                    if (it == tstate.end()) { xfer_ok = false; break; }
                    tactive.push_back(pl.op == "lt" ? (it->second < pl.threshold) : (it->second > pl.threshold));
                }
                std::vector<SchedItem> tsched;
                double cur_time = 0.0;
                std::unordered_map<std::size_t, double> last_fired;
                std::vector<std::size_t> pending;
                using UpdateMap = std::map<std::string, std::tuple<std::string, std::string, double>>;
                std::vector<std::pair<double, UpdateMap>> pending_actions;
                bool loop_ok = false;
                for (int iter = 0; iter < 10000; ++iter) {
                    if (!xfer_ok) break;
                    if (pending.empty()) {
                        std::vector<std::pair<double, std::size_t>> cands;
                        double src_v = tstate.at(source_id);
                        double snk_v = tstate.at(sink_id);
                        for (std::size_t idx = 0; idx < plans.size(); ++idx) {
                            if (tactive[idx]) continue;
                            const auto& pl = plans[idx];
                            double delta = 0.0;
                            if (standardize_name(pl.identifier) == source_key && pl.op == "lt") {
                                if (src_v < pl.threshold) { xfer_ok = false; break; }
                                delta = std::log(src_v / pl.threshold) / transfer_rate;
                            } else {
                                double frac = (src_v > 0.0) ? ((pl.threshold - snk_v) / src_v)
                                                            : std::numeric_limits<double>::infinity();
                                if (frac < 0.0) { xfer_ok = false; break; }
                                if (frac >= 1.0 || !std::isfinite(frac)) continue;
                                delta = -std::log1p(-frac) / transfer_rate;
                            }
                            if (!std::isfinite(delta) || delta < -1e-12) { xfer_ok = false; break; }
                            cands.emplace_back(std::max(0.0, delta), idx);
                        }
                        if (!xfer_ok) break;
                        double next_delta = std::numeric_limits<double>::infinity();
                        for (const auto& [d, _] : cands) next_delta = std::min(next_delta, d);
                        double cross_t = cur_time + next_delta;
                        double due_t = std::numeric_limits<double>::infinity();
                        for (const auto& pa : pending_actions) due_t = std::min(due_t, pa.first);
                        double sim_tol = 1e-11 * std::max({
                            1.0,
                            std::isfinite(next_delta) ? std::abs(next_delta) : 0.0,
                            std::isfinite(due_t) ? std::abs(due_t - cur_time) : 0.0});
                        if (std::isfinite(cross_t) && due_t <= context.base_t_end + 1e-12 &&
                            std::abs(cross_t - due_t) <= sim_tol) {
                            xfer_ok = false; break;
                        }
                        if (due_t <= context.base_t_end + 1e-12 && due_t < cross_t) {
                            double due_delta = due_t - cur_time;
                            if (due_delta < -1e-12) { xfer_ok = false; break; }
                            auto due_state = _first_order_transfer_state_at(
                                tstate.at(source_id), tstate.at(sink_id), transfer_rate, std::max(0.0, due_delta));
                            if (!due_state.has_value()) { xfer_ok = false; break; }
                            tstate[source_id] = due_state->first;
                            tstate[sink_id] = due_state->second;
                            cur_time = due_t;
                            std::vector<UpdateMap> due_records;
                            std::vector<std::pair<double, UpdateMap>> rem_actions;
                            for (auto& pa : pending_actions) {
                                if (pa.first == due_t) due_records.push_back(std::move(pa.second));
                                else {
                                    if (std::abs(pa.first - due_t) <= sim_tol) { xfer_ok = false; break; }
                                    rem_actions.push_back(std::move(pa));
                                }
                            }
                            if (!xfer_ok) break;
                            pending_actions = std::move(rem_actions);
                            UpdateMap due_updates;
                            for (const auto& rec : due_records) {
                                for (const auto& [tk, up] : rec) {
                                    auto it = due_updates.find(tk);
                                    if (it != due_updates.end() && std::get<2>(it->second) != std::get<2>(up)) {
                                        xfer_ok = false; break;
                                    }
                                    due_updates[tk] = up;
                                }
                                if (!xfer_ok) break;
                            }
                            if (!xfer_ok) break;
                            auto prev_active = tactive;
                            for (const auto& [tk, up] : due_updates) {
                                tstate[tk == source_key ? source_id : sink_id] = std::get<2>(up);
                            }
                            std::vector<std::tuple<std::string, std::string, double>> ev_sets;
                            std::vector<std::pair<std::string, double>> ev_vals;
                            for (const auto& [_tk, up] : due_updates) {
                                const auto& [var, pat, val] = up;
                                auto act = _assignment_action(context, var, *plans[0].ev, cur_time, val, pat);
                                if (!act.has_value()) { xfer_ok = false; break; }
                                ev_sets.push_back(*act);
                                ev_vals.emplace_back(var, val);
                            }
                            if (!xfer_ok) break;
                            SchedItem si;
                            si.time = cur_time;
                            si.sets = std::move(ev_sets);
                            si.values = std::move(ev_vals);
                            tsched.push_back(std::move(si));
                            pending.clear();
                            for (std::size_t idx = 0; idx < plans.size(); ++idx) {
                                double v = tstate.at(plans[idx].identifier);
                                bool is_act = (plans[idx].op == "lt") ? (v < plans[idx].threshold) : (v > plans[idx].threshold);
                                if (!prev_active[idx] && is_act) pending.push_back(idx);
                                tactive[idx] = is_act;
                            }
                            continue;
                        }
                        if (cands.empty()) { loop_ok = true; break; }
                        double next_t = cross_t;
                        if (next_t > context.base_t_end + 1e-12) { loop_ok = true; break; }
                        double n_tol = 1e-11 * std::max(1.0, std::abs(next_delta));
                        for (const auto& [d, _] : cands) {
                            if (std::abs(d - next_delta) <= n_tol && d != next_delta) {
                                xfer_ok = false; break;
                            }
                        }
                        if (!xfer_ok) break;
                        auto nstate = _first_order_transfer_state_at(
                            tstate.at(source_id), tstate.at(sink_id), transfer_rate, next_delta);
                        if (!nstate.has_value()) { xfer_ok = false; break; }
                        tstate[source_id] = nstate->first;
                        tstate[sink_id] = nstate->second;
                        cur_time = std::min(next_t, context.base_t_end);
                        for (std::size_t idx = 0; idx < plans.size(); ++idx) {
                            double v = tstate.at(plans[idx].identifier);
                            tactive[idx] = (plans[idx].op == "lt") ? (v < plans[idx].threshold) : (v > plans[idx].threshold);
                        }
                        for (const auto& [d, idx] : cands) {
                            if (d == next_delta) {
                                pending.push_back(idx);
                                tactive[idx] = true;
                            }
                        }
                    }
                    if (pending.empty()) continue;
                    for (std::size_t idx : pending) {
                        if (auto it = last_fired.find(idx);
                            it != last_fired.end() && std::abs(it->second - cur_time) <= 1e-12) {
                            xfer_ok = false; break;
                        }
                    }
                    if (!xfer_ok) break;
                    auto trig_state = tstate;
                    UpdateMap updates;
                    std::unordered_map<std::string, double> update_vals;
                    const SBMLEvent* last_ev = nullptr;
                    for (std::size_t idx : pending) {
                        const auto& pl = plans[idx];
                        last_ev = pl.ev;
                        for (const auto& [var, pat, expr] : pl.assigns) {
                            auto val = fold_at_state(expr, cur_time, &trig_state, pl.ev);
                            if (!val.has_value() || !std::isfinite(*val) || *val < 0.0) {
                                xfer_ok = false; break;
                            }
                            std::string tk = standardize_name(var);
                            if (auto it = update_vals.find(tk);
                                it != update_vals.end() && it->second != *val) {
                                xfer_ok = false; break;
                            }
                            if (update_vals.find(tk) == update_vals.end()) {
                                updates[tk] = std::make_tuple(var, pat, *val);
                                update_vals[tk] = *val;
                            }
                        }
                        if (!xfer_ok) break;
                    }
                    if (!xfer_ok) break;
                    std::vector<std::tuple<std::string, std::string, double>> ev_sets;
                    std::vector<std::pair<std::string, double>> ev_vals;
                    for (const auto& [_tk, up] : updates) {
                        const auto& [var, pat, val] = up;
                        auto act = _assignment_action(context, var, *last_ev, cur_time, val, pat);
                        if (!act.has_value()) { xfer_ok = false; break; }
                        ev_sets.push_back(*act);
                        ev_vals.emplace_back(var, val);
                    }
                    if (!xfer_ok) break;
                    std::set<double> edelays;
                    for (std::size_t idx : pending) edelays.insert(plans[idx].delay);
                    if (edelays.size() != 1) { xfer_ok = false; break; }
                    double delay = *edelays.begin();
                    for (std::size_t idx : pending) last_fired[idx] = cur_time;
                    if (delay > 0.0) {
                        double exec_t = cur_time + delay;
                        if (!std::isfinite(exec_t)) { xfer_ok = false; break; }
                        if (exec_t <= context.base_t_end + 1e-12) {
                            pending_actions.emplace_back(std::min(exec_t, context.base_t_end), std::move(updates));
                        }
                        pending.clear();
                        continue;
                    }
                    for (const auto& [tk, up] : updates) {
                        tstate[tk == source_key ? source_id : sink_id] = std::get<2>(up);
                    }
                    SchedItem si;
                    si.time = cur_time;
                    si.sets = std::move(ev_sets);
                    si.values = std::move(ev_vals);
                    tsched.push_back(std::move(si));
                    pending.clear();
                    for (std::size_t idx = 0; idx < plans.size(); ++idx) {
                        bool was_act = tactive[idx];
                        double v = tstate.at(plans[idx].identifier);
                        bool is_act = (plans[idx].op == "lt") ? (v < plans[idx].threshold) : (v > plans[idx].threshold);
                        if (!was_act && is_act) pending.push_back(idx);
                        tactive[idx] = is_act;
                    }
                }
                if (!loop_ok) xfer_ok = false;
                if (xfer_ok) {
                    for (auto& si : tsched) scheduled.push_back(std::move(si));
                    for (const SBMLEvent* ev : events) recurrent_handled.insert(ev);
                    normal_converted += static_cast<int>(events.size());
                    if (tsched.empty()) horizon_limited += static_cast<int>(events.size());
                }
            }
        }
    }

    // 10. First-order 3-species chain
    if (events.size() == 1 && meth_l != "ssa" && recurrent_handled.count(events[0]) == 0) {
        const SBMLEvent* ev = events[0];
        auto chain = context.resolve_first_order_chain_event_system
            ? context.resolve_first_order_chain_event_system() : std::nullopt;
        auto parsed = _parse_affine_state_threshold(ev->trigger);
        if (chain.has_value() && parsed.has_value()) {
            const auto& src_id = std::get<0>(*chain);
            const auto& int_id = std::get<1>(*chain);
            const auto& prod_id = std::get<2>(*chain);
            const auto& r1 = std::get<3>(*chain);
            const auto& r2 = std::get<4>(*chain);
            const auto& identifier = std::get<0>(*parsed);
            const auto& op = std::get<1>(*parsed);
            const auto& thresh_expr = std::get<2>(*parsed);
            auto threshold = fold(thresh_expr, std::nullopt, nullptr, ev);
            std::optional<double> delay = (!ev->delay.has_value() || ev->delay->empty())
                ? std::optional<double>(0.0) : fold(*ev->delay, std::nullopt, nullptr, ev);
            auto iv_s = context.resolve_initial_value ? context.resolve_initial_value(src_id) : std::nullopt;
            auto iv_i = context.resolve_initial_value ? context.resolve_initial_value(int_id) : std::nullopt;
            auto iv_p = context.resolve_initial_value ? context.resolve_initial_value(prod_id) : std::nullopt;
            bool ok = standardize_name(identifier) == standardize_name(prod_id) &&
                      (op == "gt" || op == "geq") &&
                      threshold.has_value() && std::isfinite(*threshold) &&
                      delay.has_value() && std::isfinite(*delay) && *delay >= 0.0 &&
                      (*delay == 0.0 || ev->trigger_persistent != std::optional<bool>(false)) &&
                      std::isfinite(r1) && std::isfinite(r2) && r1 > 0.0 && r2 > 0.0 &&
                      iv_s.has_value() && std::isfinite(*iv_s) && *iv_s >= 0.0 &&
                      iv_i.has_value() && std::isfinite(*iv_i) && *iv_i >= 0.0 &&
                      iv_p.has_value() && std::isfinite(*iv_p) && *iv_p >= 0.0 &&
                      (!ev->priority.has_value() || ev->priority->empty()) &&
                      ev->assignments.size() == 1;
            std::string assign_var, assign_expr;
            std::optional<double> assign_val;
            if (ok) {
                std::tie(assign_var, assign_expr) = _event_assignment(ev->assignments[0]);
                assign_val = fold(assign_expr, std::nullopt, nullptr, ev);
                ok = standardize_name(assign_var) == standardize_name(prod_id) &&
                     assign_val.has_value() && std::isfinite(*assign_val) &&
                     (op != "gt" || *assign_val != *threshold);
            }
            if (ok) {
                double source = *iv_s, intermediate = *iv_i, product = *iv_p;
                double thresh_v = *threshold, assign_num = *assign_val;
                double horizon = context.base_t_end, delay_v = *delay, cur_t = 0.0;
                bool init_act = (op == "gt") ? (product > thresh_v) : (product >= thresh_v);
                bool pend_init = init_act && !ev->trigger_initial_value.value_or(true);
                bool active = init_act;
                std::vector<SchedItem> csched;
                std::optional<double> pending_due;
                auto terminal_after = [&](double elapsed) -> std::optional<std::tuple<double, double, double>> {
                    auto st = _first_order_chain_state_at(source, intermediate, r1, r2, elapsed);
                    if (!st.has_value()) return std::nullopt;
                    double np = product + source + intermediate - st->first - st->second;
                    if (!std::isfinite(np) || np < -1e-12) return std::nullopt;
                    return std::make_tuple(std::max(0.0, np), st->first, st->second);
                };
                bool chain_valid = true;
                bool loop_ok = false;
                for (int iter = 0; iter < 10000; ++iter) {
                    if (pending_due.has_value()) {
                        if (*pending_due > horizon) { chain_valid = false; break; }
                        auto dst = terminal_after(*pending_due - cur_t);
                        if (!dst.has_value()) { chain_valid = false; break; }
                        cur_t = *pending_due;
                        std::tie(product, source, intermediate) = *dst;
                        pending_due.reset();
                        auto pat = context.resolve_species_pattern
                            ? context.resolve_species_pattern(assign_var) : std::nullopt;
                        auto act = pat.has_value()
                            ? _assignment_action(context, assign_var, *ev, cur_t, assign_num, *pat)
                            : std::nullopt;
                        if (!act.has_value()) { chain_valid = false; break; }
                        SchedItem si;
                        si.time = cur_t;
                        si.sets = {*act};
                        si.event = ev;
                        si.values = {{standardize_name(assign_var), assign_num}};
                        csched.push_back(std::move(si));
                        product = assign_num;
                        active = (op == "gt") ? (product > thresh_v) : (product >= thresh_v);
                        if (cur_t >= horizon || active) { loop_ok = true; break; }
                        continue;
                    }
                    std::optional<double> cdelta = pend_init ? std::optional<double>(0.0) : std::nullopt;
                    pend_init = false;
                    if (!cdelta.has_value()) {
                        if (active || cur_t >= horizon) { loop_ok = true; break; }
                        double rem = horizon - cur_t;
                        auto ep = terminal_after(rem);
                        if (!ep.has_value()) { chain_valid = false; break; }
                        bool ep_true = (op == "gt") ? (std::get<0>(*ep) > thresh_v)
                                                    : (std::get<0>(*ep) >= thresh_v);
                        if (!ep_true) { loop_ok = true; break; }
                        double lo = 0.0, hi = rem;
                        for (int b = 0; b < 80; ++b) {
                            double mid = 0.5 * (lo + hi);
                            auto cand = terminal_after(mid);
                            if (!cand.has_value()) { chain_valid = false; break; }
                            bool ct = (op == "gt") ? (std::get<0>(*cand) > thresh_v)
                                                   : (std::get<0>(*cand) >= thresh_v);
                            if (ct) hi = mid; else lo = mid;
                        }
                        if (!chain_valid) break;
                        cdelta = hi;
                    }
                    auto cst = terminal_after(*cdelta);
                    if (!cst.has_value()) { chain_valid = false; break; }
                    cur_t += *cdelta;
                    std::tie(product, source, intermediate) = *cst;
                    if (delay_v > 0.0) {
                        pending_due = cur_t + delay_v;
                        if (*pending_due > horizon) { chain_valid = false; break; }
                        continue;
                    }
                    auto pat = context.resolve_species_pattern
                        ? context.resolve_species_pattern(assign_var) : std::nullopt;
                    auto act = pat.has_value()
                        ? _assignment_action(context, assign_var, *ev, cur_t, assign_num, *pat)
                        : std::nullopt;
                    if (!act.has_value()) { chain_valid = false; break; }
                    SchedItem si;
                    si.time = cur_t;
                    si.sets = {*act};
                    si.event = ev;
                    si.values = {{standardize_name(assign_var), assign_num}};
                    csched.push_back(std::move(si));
                    product = assign_num;
                    active = (op == "gt") ? (product > thresh_v) : (product >= thresh_v);
                    if (cur_t >= horizon || active) { loop_ok = true; break; }
                }
                if (!loop_ok) chain_valid = false;
                if (chain_valid) {
                    for (auto& si : csched) scheduled.push_back(std::move(si));
                    recurrent_handled.insert(ev);
                    ++normal_converted;
                    if (csched.empty()) ++horizon_limited;
                }
            }
        }
    }

    // 11. Multi-event quadratic trajectory solver
    if (events.size() > 1 && meth_l != "ssa") {
        bool none_handled = true;
        for (const SBMLEvent* ev : events) {
            if (recurrent_handled.count(ev) > 0 || event_proven_inactive.count(ev) > 0) {
                none_handled = false; break;
            }
        }
        if (none_handled) {
            struct QuadPlan {
                const SBMLEvent* event;
                std::string identifier;
                std::string op;
                double threshold;
                std::optional<std::array<std::string, 2>> diff_comps;
                std::vector<std::tuple<std::string, std::string, std::string>> assignments;
                std::optional<double> delay;
                std::string delay_expr;
            };
            std::vector<QuadPlan> qplans;
            std::vector<const SBMLEvent*> stat_inactive;
            std::set<std::string> req_state_syms, target_seed_syms;
            bool q_ok = true;
            for (const SBMLEvent* ev : events) {
                auto pthresh = _parse_affine_state_threshold(ev->trigger);
                auto pdiff = _parse_state_difference_threshold(ev->trigger);
                auto diff_c = pdiff.has_value()
                    ? _state_difference_components(std::get<0>(*pdiff)) : std::nullopt;
                bool use_diff = false;
                if ((!pthresh.has_value() ||
                     !fold(std::get<2>(*pthresh), std::nullopt, nullptr, ev).has_value()) &&
                    diff_c.has_value() && context.resolve_species_pattern &&
                    context.resolve_species_pattern(diff_c->first).has_value() &&
                    context.resolve_species_pattern(diff_c->second).has_value()) {
                    pthresh = pdiff;
                    use_diff = true;
                }
                std::string exp_d = context.expand_functions
                    ? context.expand_functions(ev->delay.value_or("")) : ev->delay.value_or("");
                auto delay_syms = expr_id_runs(exp_d);
                std::optional<double> dv = (!ev->delay.has_value() || ev->delay->empty())
                    ? std::optional<double>(0.0) : fold(*ev->delay, std::nullopt, nullptr, ev);
                bool d_uses_time = false, bad_dsym = false;
                for (const auto& s : delay_syms) {
                    if (to_lower_str(s) == "time") d_uses_time = true;
                    else if (!context.is_compile_time_constant || !context.is_compile_time_constant(s)) {
                        bad_dsym = true; break;
                    }
                }
                if (!pthresh.has_value() ||
                    (ev->priority.has_value() && !ev->priority->empty()) ||
                    (!dv.has_value() && !d_uses_time) ||
                    (dv.has_value() && (!std::isfinite(*dv) || *dv < 0.0)) ||
                    bad_dsym || !ev->trigger_persistent.value_or(true) ||
                    ((!dv.has_value() || *dv > 0.0) && !ev->use_values_from_trigger_time) ||
                    fold_initial(ev->trigger) != std::optional<double>(0.0)) {
                    q_ok = false; break;
                }
                const auto& [trig_expr, op, thresh_expr] = *pthresh;
                std::string identifier = (use_diff && diff_c.has_value()) ? diff_c->first : trig_expr;
                auto threshold = fold(thresh_expr, std::nullopt, nullptr, ev);
                if ((op != "lt" && op != "gt") || !threshold.has_value() || !std::isfinite(*threshold)) {
                    q_ok = false; break;
                }
                std::set<std::string> trig_names;
                if (use_diff && diff_c.has_value()) {
                    trig_names.insert(standardize_name(diff_c->first));
                    trig_names.insert(standardize_name(diff_c->second));
                } else {
                    trig_names.insert(standardize_name(identifier));
                }
                bool trig_assigned = false;
                for (const SBMLEvent* cand : events) {
                    for (const auto& a : cand->assignments) {
                        if (trig_names.count(standardize_name(_event_assignment(a).first)) > 0) {
                            trig_assigned = true; break;
                        }
                    }
                    if (trig_assigned) break;
                }
                auto const_traj = context.resolve_affine_rate_for_event
                    ? context.resolve_affine_rate_for_event(identifier, *ev) : std::nullopt;
                auto init_ts = context.resolve_initial_value
                    ? context.resolve_initial_value(identifier) : std::nullopt;
                if (!diff_c.has_value() && !trig_assigned && const_traj.has_value() &&
                    const_traj->second == 0.0 && init_ts.has_value() && std::isfinite(*init_ts) &&
                    !(op == "lt" ? (*init_ts < *threshold) : (*init_ts > *threshold))) {
                    stat_inactive.push_back(ev);
                    continue;
                }
                std::vector<std::tuple<std::string, std::string, std::string>> assigns;
                std::set<std::string> seen_t;
                for (const auto& a : ev->assignments) {
                    auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
                    auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
                    std::string nvar = standardize_name(var);
                    if (!pat.has_value() || seen_t.count(nvar) > 0 || trim_str(expr).empty()) {
                        q_ok = false; break;
                    }
                    seen_t.insert(nvar);
                    assigns.emplace_back(var, *pat, expr);
                    target_seed_syms.insert(var);
                    for (const auto& sym : expr_identifiers(expr)) {
                        if (standardize_name(sym) == "time") continue;
                        if (context.is_compile_time_constant && context.is_compile_time_constant(sym)) continue;
                        if ((context.resolve_species_pattern && context.resolve_species_pattern(sym).has_value()) ||
                            (context.is_param && context.is_param(sym)) ||
                            (context.is_compartment && context.is_compartment(sym))) {
                            req_state_syms.insert(sym);
                        }
                    }
                }
                if (!q_ok || assigns.empty()) { q_ok = false; break; }
                req_state_syms.insert(identifier);
                if (use_diff && diff_c.has_value()) {
                    req_state_syms.insert(diff_c->first);
                    req_state_syms.insert(diff_c->second);
                }
                std::optional<std::array<std::string, 2>> qdiff;
                if (use_diff && diff_c.has_value()) {
                    qdiff = std::array<std::string, 2>{diff_c->first, diff_c->second};
                }
                qplans.push_back({ev, identifier, op, *threshold,
                                  std::move(qdiff),
                                  std::move(assigns), dv, ev->delay.value_or("")});
            }
            std::unordered_map<std::string, double> init_state_q;
            if (q_ok) {
                auto all_syms = req_state_syms;
                all_syms.insert(target_seed_syms.begin(), target_seed_syms.end());
                for (const auto& sym : all_syms) {
                    auto v = context.resolve_initial_value ? context.resolve_initial_value(sym) : std::nullopt;
                    if (!v.has_value() || !std::isfinite(*v)) { q_ok = false; break; }
                    init_state_q[sym] = *v;
                }
            }
            std::set<std::string> req_state_names;
            for (const auto& s : req_state_syms) req_state_names.insert(standardize_name(s));
            if (q_ok && context.resolve_quadratic_rate_from_state &&
                context.resolve_quadratic_state_values_from_state) {
                for (const auto& pl : qplans) {
                    auto traj = context.resolve_quadratic_rate_from_state(
                        pl.identifier, *pl.event, init_state_q);
                    if (!traj.has_value()) { q_ok = false; break; }
                    auto snap = context.resolve_quadratic_state_values_from_state(
                        pl.identifier, (*traj)[0], *pl.event, init_state_q);
                    if (!snap.has_value()) { q_ok = false; break; }
                    std::set<std::string> snap_names;
                    for (const auto& [k, _] : *snap) snap_names.insert(standardize_name(k));
                    for (const auto& rn : req_state_names) {
                        if (snap_names.count(rn) == 0) { q_ok = false; break; }
                    }
                    if (!q_ok) break;
                }
            } else {
                q_ok = false;
            }

            auto q_trigger_active = [&](const QuadPlan& pl,
                                        const std::unordered_map<std::string, double>& svals)
                -> std::optional<bool> {
                std::optional<double> state_v;
                if (pl.diff_comps.has_value()) {
                    std::string k0 = standardize_name((*pl.diff_comps)[0]);
                    std::string k1 = standardize_name((*pl.diff_comps)[1]);
                    std::unordered_map<std::string, double> nv;
                    for (const auto& [s, v] : svals) nv[standardize_name(s)] = v;
                    if (nv.count(k0) == 0 || nv.count(k1) == 0) return std::nullopt;
                    state_v = nv.at(k0) - nv.at(k1);
                } else {
                    std::string nid = standardize_name(pl.identifier);
                    for (const auto& [s, v] : svals) {
                        if (standardize_name(s) == nid) { state_v = v; break; }
                    }
                }
                if (!state_v.has_value() || !std::isfinite(*state_v)) return std::nullopt;
                if (*state_v != pl.threshold) {
                    return (pl.op == "lt") ? (*state_v < pl.threshold) : (*state_v > pl.threshold);
                }
                double deriv = 0.0;
                if (pl.diff_comps.has_value()) {
                    double d0 = 0.0, d1 = 0.0;
                    for (int ci = 0; ci < 2; ++ci) {
                        auto tr = context.resolve_quadratic_rate_from_state(
                            (*pl.diff_comps)[ci], *pl.event, svals);
                        if (!tr.has_value()) return std::nullopt;
                        auto [init_c, q, l, c] = *tr;
                        double dv_c = q * init_c * init_c + l * init_c + c;
                        if (ci == 0) d0 = dv_c; else d1 = dv_c;
                    }
                    deriv = d0 - d1;
                } else {
                    auto tr = context.resolve_quadratic_rate_from_state(pl.identifier, *pl.event, svals);
                    if (!tr.has_value()) return std::nullopt;
                    auto [init_c, q, l, c] = *tr;
                    deriv = q * init_c * init_c + l * init_c + c;
                }
                return (pl.op == "lt") ? (deriv < 0.0) : (deriv > 0.0);
            };

            struct QCross {
                std::optional<double> delta;
                double coord_thresh;
                double deriv;
                std::array<double, 4> traj;
            };
            auto q_plan_crossing = [&](const QuadPlan& pl,
                                       const std::unordered_map<std::string, double>& svals)
                -> std::optional<QCross> {
                auto tr = context.resolve_quadratic_rate_from_state(pl.identifier, *pl.event, svals);
                if (!tr.has_value()) return std::nullopt;
                auto [init_c, q, l, c] = *tr;
                if (!pl.diff_comps.has_value()) {
                    double deriv = q * pl.threshold * pl.threshold + l * pl.threshold + c;
                    return QCross{_quadratic_crossing_time(init_c, pl.threshold, q, l, c),
                                  pl.threshold, deriv, *tr};
                }
                std::unordered_map<std::string, double> nv;
                for (const auto& [s, v] : svals) nv[standardize_name(s)] = v;
                std::string lk = standardize_name((*pl.diff_comps)[0]);
                std::string rk = standardize_name((*pl.diff_comps)[1]);
                if (nv.count(lk) == 0 || nv.count(rk) == 0) return std::nullopt;
                double cur_diff = nv.at(lk) - nv.at(rk);
                double step = std::max(1.0, std::abs(init_c));
                double proj[2] = {0.0, 0.0};
                for (int pi = 0; pi < 2; ++pi) {
                    double coord = init_c + (pi + 1) * step;
                    auto snap = context.resolve_quadratic_state_values_from_state(
                        pl.identifier, coord, *pl.event, svals);
                    if (!snap.has_value()) return std::nullopt;
                    std::unordered_map<std::string, double> vv;
                    for (const auto& [s, v] : *snap) vv[standardize_name(s)] = v;
                    if (vv.count(lk) == 0 || vv.count(rk) == 0) return std::nullopt;
                    proj[pi] = vv.at(lk) - vv.at(rk);
                }
                double slp = (proj[0] - cur_diff) / step;
                double pred2 = cur_diff + 2.0 * slp * step;
                if (!std::isfinite(slp) ||
                    std::abs(proj[1] - pred2) >
                        1e-12 * std::max({1.0, std::abs(cur_diff), std::abs(proj[0]), std::abs(proj[1])})) {
                    return std::nullopt;
                }
                if (std::abs(slp) <= 1e-14) return QCross{std::nullopt, init_c, 0.0, *tr};
                double ccoord = init_c - cur_diff / slp;
                if (!std::isfinite(ccoord)) return std::nullopt;
                double deriv = slp * (q * ccoord * ccoord + l * ccoord + c);
                return QCross{_quadratic_crossing_time(init_c, ccoord, q, l, c), ccoord, deriv, *tr};
            };

            std::vector<SchedItem> group_sched;
            struct PendingQ {
                double time;
                const QuadPlan* plan;
                std::vector<std::tuple<std::string, std::string, double>> sets;
                std::vector<std::pair<std::string, double>> vals;
            };
            std::vector<PendingQ> pending_q;
            auto group_state = init_state_q;
            double group_time = 0.0;
            bool init_trig_pending = true;
            if (q_ok) {
                bool loop_ok = false;
                for (int iter = 0; iter < 10000; ++iter) {
                    std::unordered_map<const SBMLEvent*, bool> active_by_ev;
                    for (const auto& pl : qplans) {
                        auto act = init_trig_pending
                            ? std::optional<bool>(fold_initial(pl.event->trigger).value_or(0.0) != 0.0)
                            : q_trigger_active(pl, group_state);
                        if (!act.has_value()) { q_ok = false; break; }
                        active_by_ev[pl.event] = *act;
                    }
                    if (!q_ok) break;
                    struct Trans { double time; const QuadPlan* plan; bool is_entry; double coord_t; };
                    std::vector<Trans> transitions;
                    double remaining = std::max(0.0, context.base_t_end - group_time);
                    for (const auto& pl : qplans) {
                        auto crossing = q_plan_crossing(pl, group_state);
                        if (!crossing.has_value()) { q_ok = false; break; }
                        const auto& cdelta = crossing->delta;
                        const auto& coord_t = crossing->coord_thresh;
                        const auto& deriv = crossing->deriv;
                        const auto& tr = crossing->traj;
                        const auto& init_c = tr[0];
                        const auto& q = tr[1];
                        const auto& l = tr[2];
                        const auto& c = tr[3];
                        bool cur_act = active_by_ev.at(pl.event);
                        auto endpoint_is_active = [&]() -> std::optional<bool> {
                            auto ep = _quadratic_state_at_time(init_c, q, l, c, remaining);
                            if (!ep.has_value()) return std::nullopt;
                            if (pl.diff_comps.has_value()) {
                                auto eps = context.resolve_quadratic_state_values_from_state(
                                    pl.identifier, *ep, *pl.event, group_state);
                                return eps.has_value() ? q_trigger_active(pl, *eps) : std::nullopt;
                            }
                            return (pl.op == "lt") ? (*ep < pl.threshold) : (*ep > pl.threshold);
                        };
                        if (!cdelta.has_value()) {
                            auto eact = endpoint_is_active();
                            if (!eact.has_value() || *eact != cur_act) { q_ok = false; break; }
                            continue;
                        }
                        if (*cdelta <= 1e-12) {
                            if (init_trig_pending && !cur_act) {
                                bool ent = (pl.op == "lt") ? (deriv < 0.0) : (deriv > 0.0);
                                if (ent) transitions.push_back({group_time, &pl, true, coord_t});
                            }
                            continue;
                        }
                        double ev_time = group_time + *cdelta;
                        auto eact = endpoint_is_active();
                        if (!eact.has_value()) { q_ok = false; break; }
                        if (ev_time > context.base_t_end + 1e-12) {
                            if (*eact != cur_act) { q_ok = false; break; }
                            continue;
                        }
                        bool enters = (pl.op == "lt") ? (deriv < 0.0) : (deriv > 0.0);
                        bool is_entry = !cur_act && enters;
                        bool is_exit = cur_act && !enters;
                        if (!is_entry && !is_exit) {
                            if (*eact != cur_act) { q_ok = false; break; }
                            continue;
                        }
                        transitions.push_back({ev_time, &pl, is_entry, coord_t});
                    }
                    if (!q_ok) break;
                    if (transitions.empty() && pending_q.empty()) { loop_ok = true; break; }
                    std::sort(transitions.begin(), transitions.end(),
                              [](const Trans& a, const Trans& b) { return a.time < b.time; });
                    if (transitions.size() > 1 &&
                        std::abs(transitions[1].time - transitions[0].time) < 1e-12) {
                        q_ok = false; break;
                    }
                    double ev_time = transitions.empty()
                        ? std::numeric_limits<double>::infinity() : transitions[0].time;
                    double next_pend_t = std::numeric_limits<double>::infinity();
                    for (const auto& pq : pending_q) next_pend_t = std::min(next_pend_t, pq.time);
                    if (next_pend_t <= ev_time + 1e-12) {
                        if (std::abs(next_pend_t - ev_time) < 1e-12) { q_ok = false; break; }
                        std::vector<std::size_t> pidx;
                        for (std::size_t i = 0; i < pending_q.size(); ++i) {
                            if (std::abs(pending_q[i].time - next_pend_t) < 1e-12) pidx.push_back(i);
                        }
                        if (pidx.size() != 1) { q_ok = false; break; }
                        PendingQ act_q = std::move(pending_q[pidx[0]]);
                        pending_q.erase(pending_q.begin() + static_cast<std::ptrdiff_t>(pidx[0]));
                        const QuadPlan* ppl = act_q.plan;
                        auto ptraj = context.resolve_quadratic_rate_from_state(
                            ppl->identifier, *ppl->event, group_state);
                        if (!ptraj.has_value()) { q_ok = false; break; }
                        auto pval = _quadratic_state_at_time(
                            (*ptraj)[0], (*ptraj)[1], (*ptraj)[2], (*ptraj)[3],
                            next_pend_t - group_time);
                        if (!pval.has_value()) { q_ok = false; break; }
                        auto pstate = context.resolve_quadratic_state_values_from_state(
                            ppl->identifier, *pval, *ppl->event, group_state);
                        if (!pstate.has_value()) { q_ok = false; break; }
                        std::set<std::string> pnames;
                        for (const auto& [k, _] : *pstate) pnames.insert(standardize_name(k));
                        for (const auto& rn : req_state_names) {
                            if (pnames.count(rn) == 0) { q_ok = false; break; }
                        }
                        if (!q_ok) break;
                        std::unordered_map<const SBMLEvent*, bool> act_before;
                        for (const auto& opl : qplans) {
                            auto a = q_trigger_active(opl, *pstate);
                            if (!a.has_value()) { q_ok = false; break; }
                            act_before[opl.event] = *a;
                        }
                        if (!q_ok) break;
                        auto next_state = group_state;
                        for (const auto& [k, v] : *pstate) next_state[k] = v;
                        std::unordered_map<std::string, std::string> a_vars;
                        for (const auto& [v, _p, _e] : ppl->assignments) a_vars[standardize_name(v)] = v;
                        for (const auto& [ntarg, numv] : act_q.vals) {
                            auto it = a_vars.find(ntarg);
                            if (it == a_vars.end()) { q_ok = false; break; }
                            next_state[it->second] = numv;
                        }
                        if (!q_ok) break;
                        for (const auto& opl : qplans) {
                            auto pa = q_trigger_active(opl, next_state);
                            if (!pa.has_value() || (opl.event != ppl->event &&
                                !act_before.at(opl.event) && *pa)) {
                                q_ok = false; break;
                            }
                        }
                        if (!q_ok) break;
                        SchedItem si;
                        si.time = next_pend_t;
                        si.sets = std::move(act_q.sets);
                        si.event = ppl->event;
                        si.values = std::move(act_q.vals);
                        group_sched.push_back(std::move(si));
                        group_state = std::move(next_state);
                        group_time = next_pend_t;
                        init_trig_pending = false;
                        continue;
                    }
                    if (transitions.empty()) { loop_ok = true; break; }
                    init_trig_pending = false;
                    const QuadPlan* pl = transitions[0].plan;
                    bool is_entry = transitions[0].is_entry;
                    double coord_t = transitions[0].coord_t;
                    auto cstate = context.resolve_quadratic_state_values_from_state(
                        pl->identifier, coord_t, *pl->event, group_state);
                    if (!cstate.has_value()) { q_ok = false; break; }
                    std::set<std::string> cnames;
                    for (const auto& [k, _] : *cstate) cnames.insert(standardize_name(k));
                    for (const auto& rn : req_state_names) {
                        if (cnames.count(rn) == 0) { q_ok = false; break; }
                    }
                    if (!q_ok) break;
                    for (const auto& [k, v] : *cstate) group_state[k] = v;
                    if (!is_entry) { group_time = ev_time; continue; }
                    std::vector<std::tuple<std::string, std::string, double>> s_sets;
                    std::vector<std::pair<std::string, double>> e_vals;
                    auto next_state = group_state;
                    auto ev_val_state = group_state;
                    ev_val_state["time"] = ev_time;
                    for (const auto& [var, pat, expr] : pl->assignments) {
                        auto val = fold_at_state(expr, ev_time, &ev_val_state, pl->event);
                        if (!val.has_value() || !std::isfinite(*val)) { q_ok = false; break; }
                        auto act = _assignment_action(context, var, *pl->event, ev_time, *val, pat);
                        if (!act.has_value()) { q_ok = false; break; }
                        s_sets.push_back(*act);
                        e_vals.emplace_back(standardize_name(var), *val);
                        next_state[var] = *val;
                    }
                    if (!q_ok) break;
                    std::optional<double> dv = pl->delay.has_value()
                        ? pl->delay : fold(pl->delay_expr, ev_time, nullptr, pl->event);
                    if (!dv.has_value() || !std::isfinite(*dv) || *dv < 0.0) { q_ok = false; break; }
                    if (*dv == 0.0) {
                        for (const auto& opl : qplans) {
                            auto pa = q_trigger_active(opl, next_state);
                            if (!pa.has_value() || (opl.event != pl->event &&
                                !active_by_ev.at(opl.event) && *pa)) {
                                q_ok = false; break;
                            }
                        }
                        if (!q_ok) break;
                    }
                    double exec_t = ev_time + *dv;
                    if (*dv > 0.0 && exec_t <= context.base_t_end + 1e-12) {
                        pending_q.push_back({exec_t, pl, std::move(s_sets), std::move(e_vals)});
                    } else if (*dv == 0.0) {
                        SchedItem si;
                        si.time = ev_time;
                        si.sets = std::move(s_sets);
                        si.event = pl->event;
                        si.values = std::move(e_vals);
                        group_sched.push_back(std::move(si));
                        group_state = std::move(next_state);
                    }
                    group_time = ev_time;
                }
                if (!loop_ok) q_ok = false;
            }
            if (q_ok) {
                std::set<const SBMLEvent*> inact(stat_inactive.begin(), stat_inactive.end());
                for (const SBMLEvent* ev : events) {
                    if (inact.count(ev) == 0) recurrent_handled.insert(ev);
                }
                event_proven_inactive.insert(inact.begin(), inact.end());
                if (!group_sched.empty()) {
                    for (auto& si : group_sched) scheduled.push_back(std::move(si));
                    normal_converted += static_cast<int>(qplans.size());
                    horizon_limited += static_cast<int>(stat_inactive.size());
                } else {
                    event_proven_inactive.insert(events.begin(), events.end());
                    horizon_limited += static_cast<int>(events.size());
                }
            }
        }
    }

    // 12. Single-event scalar quadratic ODE solver
    if (events.size() == 1 && recurrent_handled.count(events[0]) == 0) {
        const SBMLEvent* ev = events[0];
        auto pdiff = _parse_state_difference_threshold(ev->trigger);
        auto diff_c = pdiff.has_value()
            ? _state_difference_components(std::get<0>(*pdiff)) : std::nullopt;
        std::optional<std::tuple<std::string, std::string, std::string>> pthresh;
        if (diff_c.has_value() && context.resolve_species_pattern &&
            context.resolve_species_pattern(diff_c->first).has_value() &&
            context.resolve_species_pattern(diff_c->second).has_value()) {
            pthresh = pdiff;
        } else {
            pthresh = _parse_affine_state_threshold(ev->trigger);
        }
        std::optional<double> delay_v = (!ev->delay.has_value() || ev->delay->empty())
            ? std::optional<double>(0.0) : fold(*ev->delay, std::nullopt, nullptr, ev);
        bool q_del_ok = delay_v.has_value() && std::isfinite(*delay_v) && *delay_v >= 0.0 &&
                        (*delay_v == 0.0 || (ev->trigger_persistent.value_or(true) &&
                                             ev->use_values_from_trigger_time));
        if (q_del_ok) {
            for (const auto& s : expr_id_runs(ev->delay.value_or(""))) {
                if (!context.is_compile_time_constant || !context.is_compile_time_constant(s)) {
                    q_del_ok = false; break;
                }
            }
        }
        if (pthresh.has_value() && q_del_ok &&
            (!ev->priority.has_value() || ev->priority->empty()) &&
            context.base_t_end > 0.0 && std::isfinite(context.base_t_end) &&
            context.resolve_quadratic_rate_from_state &&
            context.resolve_quadratic_state_values_from_state) {
            const auto& identifier = std::get<0>(*pthresh);
            const auto& op = std::get<1>(*pthresh);
            const auto& thresh_expr = std::get<2>(*pthresh);
            auto threshold = fold(thresh_expr, std::nullopt, nullptr, ev);
            auto init_truth = fold_initial(ev->trigger);
            std::vector<std::tuple<std::string, std::string, std::string>> atargs;
            bool assign_species = true;
            std::set<std::string> seen;
            for (const auto& a : ev->assignments) {
                auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
                auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
                std::string nvar = standardize_name(var);
                if (!pat.has_value() || seen.count(nvar) > 0 || trim_str(expr).empty()) {
                    assign_species = false; break;
                }
                seen.insert(nvar);
                atargs.emplace_back(var, *pat, expr);
            }
            if (threshold.has_value() && std::isfinite(*threshold) &&
                init_truth == std::optional<double>(0.0) &&
                assign_species && !atargs.empty()) {
                auto cmp_true = [&](double v) {
                    if (op == "gt") return v > *threshold;
                    if (op == "geq") return v >= *threshold;
                    if (op == "lt") return v < *threshold;
                    return v <= *threshold;
                };
                std::unordered_map<std::string, double> svals;
                double time_v = 0.0;
                std::vector<SchedItem> recurrence;
                bool rec_ok = true;
                bool no_firing = false;
                struct PendQ1 {
                    double due;
                    std::vector<std::tuple<std::string, std::string, double>> sets;
                    std::vector<std::pair<std::string, double>> vals;
                };
                std::optional<PendQ1> pend_act;
                bool loop_ok = false;
                for (int iter = 0; iter < 10000; ++iter) {
                    if (pend_act.has_value()) {
                        auto [due_t, s_sets, e_vals] = std::move(*pend_act);
                        pend_act.reset();
                        if (due_t > context.base_t_end + 1e-12) {
                            no_firing = recurrence.empty();
                            loop_ok = true; break;
                        }
                        auto traj = context.resolve_quadratic_rate_from_state(identifier, *ev, svals);
                        if (!traj.has_value()) { rec_ok = false; break; }
                        double due_delta = due_t - time_v;
                        if (due_delta < -1e-12) { rec_ok = false; break; }
                        auto due_coord = _quadratic_state_at_time(
                            (*traj)[0], (*traj)[1], (*traj)[2], (*traj)[3], std::max(0.0, due_delta));
                        if (!due_coord.has_value() || !cmp_true(*due_coord)) { rec_ok = false; break; }
                        auto due_state = context.resolve_quadratic_state_values_from_state(
                            identifier, *due_coord, *ev, svals);
                        if (!due_state.has_value()) { rec_ok = false; break; }
                        auto next_state = *due_state;
                        for (const auto& [nv, val] : e_vals) {
                            std::string targ;
                            for (const auto& [var, _p, _e] : atargs) {
                                if (standardize_name(var) == nv) { targ = var; break; }
                            }
                            if (targ.empty()) { rec_ok = false; break; }
                            next_state[targ] = val;
                        }
                        if (!rec_ok) break;
                        auto post_trig = fold_at_state(ev->trigger, due_t, &next_state, ev);
                        if (!post_trig.has_value() || !std::isfinite(*post_trig)) {
                            rec_ok = false; break;
                        }
                        SchedItem si;
                        si.time = due_t;
                        si.sets = std::move(s_sets);
                        si.event = ev;
                        si.values = std::move(e_vals);
                        recurrence.push_back(std::move(si));
                        if (*post_trig != 0.0) { loop_ok = true; break; }
                        svals = std::move(next_state);
                        time_v = due_t;
                        continue;
                    }
                    auto traj = context.resolve_quadratic_rate_from_state(identifier, *ev, svals);
                    if (!traj.has_value()) { rec_ok = false; break; }
                    auto [init_c, q, l, c] = *traj;
                    auto cdelta = _quadratic_crossing_time(init_c, *threshold, q, l, c);
                    if (!cdelta.has_value()) {
                        auto ep = _quadratic_state_at_time(init_c, q, l, c, context.base_t_end - time_v);
                        if (ep.has_value() && !cmp_true(*ep)) {
                            if (recurrence.empty()) no_firing = true;
                            loop_ok = true; break;
                        }
                        rec_ok = false; break;
                    }
                    double deriv = q * (*threshold) * (*threshold) + l * (*threshold) + c;
                    bool rising = ((op == "gt" || op == "geq") && deriv > 0.0) ||
                                  ((op == "lt" || op == "leq") && deriv < 0.0);
                    double cross_t = time_v + *cdelta;
                    if (!rising || *cdelta <= 1e-12 || !std::isfinite(cross_t)) {
                        auto ep = _quadratic_state_at_time(init_c, q, l, c, context.base_t_end - time_v);
                        if (ep.has_value() && !cmp_true(*ep)) {
                            if (recurrence.empty()) no_firing = true;
                            loop_ok = true; break;
                        }
                        rec_ok = false; break;
                    }
                    if (cross_t > context.base_t_end + 1e-12) {
                        no_firing = recurrence.empty();
                        loop_ok = true; break;
                    }
                    auto cstate = context.resolve_quadratic_state_values_from_state(
                        identifier, *threshold, *ev, svals);
                    if (!cstate.has_value()) { rec_ok = false; break; }
                    auto next_state = *cstate;
                    std::vector<std::tuple<std::string, std::string, double>> s_sets;
                    std::vector<std::pair<std::string, double>> e_vals;
                    for (const auto& [var, pat, expr] : atargs) {
                        auto val = fold_at_state(expr, cross_t, &(*cstate), ev);
                        if (!val.has_value() || !std::isfinite(*val)) { rec_ok = false; break; }
                        auto act = _assignment_action(context, var, *ev, cross_t, *val, pat);
                        if (!act.has_value()) { rec_ok = false; break; }
                        s_sets.push_back(*act);
                        e_vals.emplace_back(standardize_name(var), *val);
                        next_state[var] = *val;
                    }
                    if (!rec_ok) break;
                    if (*delay_v > 0.0) {
                        double exec_t = cross_t + *delay_v;
                        if (exec_t > context.base_t_end + 1e-12) {
                            no_firing = recurrence.empty();
                            loop_ok = true; break;
                        }
                        pend_act = PendQ1{std::min(exec_t, context.base_t_end),
                                          std::move(s_sets), std::move(e_vals)};
                        svals = std::move(*cstate);
                        time_v = cross_t;
                        continue;
                    }
                    auto post_trig = fold_at_state(ev->trigger, cross_t, &next_state, ev);
                    if (!post_trig.has_value()) { rec_ok = false; break; }
                    SchedItem si;
                    si.time = cross_t;
                    si.sets = std::move(s_sets);
                    si.event = ev;
                    si.values = std::move(e_vals);
                    recurrence.push_back(std::move(si));
                    if (*post_trig != 0.0) { loop_ok = true; break; }
                    svals = std::move(next_state);
                    time_v = cross_t;
                }
                if (!loop_ok) rec_ok = false;
                if (!recurrence.empty() && rec_ok) {
                    for (auto& si : recurrence) scheduled.push_back(std::move(si));
                    recurrent_handled.insert(ev);
                    ++normal_converted;
                } else if (no_firing && rec_ok) {
                    event_proven_inactive.insert(ev);
                    ++horizon_limited;
                }
            }
        }
    }

    auto conjunction_stays_false_through_horizon = [&](const SBMLEvent* ev) -> bool {
        auto terms = _split_call_arguments(ev->trigger);
        if (!terms.has_value()) return false;
        double horizon = context.base_t_end;
        if (!std::isfinite(horizon) || horizon < 0.0) return false;
        for (const auto& term : *terms) {
            auto parsed = _parse_affine_state_threshold(term);
            if (!parsed.has_value()) continue;
            const auto& identifier = std::get<0>(*parsed);
            const auto& op = std::get<1>(*parsed);
            const auto& thresh_expr = std::get<2>(*parsed);
            auto threshold = fold(thresh_expr, std::nullopt, nullptr, ev);
            auto initial = context.resolve_initial_value
                ? context.resolve_initial_value(identifier) : std::nullopt;
            if (!threshold.has_value() || !initial.has_value() ||
                !std::isfinite(*threshold) || !std::isfinite(*initial)) {
                continue;
            }
            auto traj = context.resolve_affine_rate_for_event
                ? context.resolve_affine_rate_for_event(identifier, *ev) : std::nullopt;
            std::optional<std::pair<double, double>> expo;
            if (!traj.has_value() && context.resolve_exponential_rate_for_event) {
                expo = context.resolve_exponential_rate_for_event(identifier, *ev);
            }
            double val_end = std::numeric_limits<double>::quiet_NaN();
            if (traj.has_value()) val_end = traj->first + traj->second * horizon;
            else if (expo.has_value()) val_end = expo->first * std::exp(expo->second * horizon);
            else continue;
            if (!std::isfinite(val_end)) continue;
            auto satisfies = [&](double v) {
                if (op == "gt") return v > *threshold;
                if (op == "geq") return v >= *threshold;
                if (op == "lt") return v < *threshold;
                return v <= *threshold;
            };
            if (!satisfies(*initial) && !satisfies(val_end)) return true;
        }
        return false;
    };

    // 13. Ordered single-firing event loop
    for (const auto& ev_entry : ordered_events) {
        const auto& ev = ev_entry.second;
        if (periodic_handled.count(ev) > 0 || event_proven_inactive.count(ev) > 0 ||
            recurrent_handled.count(ev) > 0) {
            continue;
        }
        if (static_event_no_action.count(ev) > 0 || affine_interval_no_action.count(ev) > 0) {
            ++normal_converted;
            continue;
        }
        if (conjunction_stays_false_through_horizon(ev)) {
            ++normal_converted;
            ++horizon_limited;
            continue;
        }
        std::string event_trigger = ev->trigger;
        std::optional<std::pair<double, double>> gated_time_bounds;
        if (auto gated = _parse_gated_affine_state_threshold(
                ev->trigger,
                [&](std::string_view expr) { return fold(expr, std::nullopt, nullptr, ev); });
            gated.has_value()) {
            const auto& [state_expr, lower_exprs, upper_exprs, gate_is_true] = *gated;
            if (!gate_is_true) { ++normal_converted; continue; }
            std::vector<double> lvals, uvals;
            bool ok_bounds = true;
            for (const auto& le : lower_exprs) {
                auto v = fold(le, std::nullopt, nullptr, ev);
                if (!v.has_value() || !std::isfinite(*v)) { ok_bounds = false; break; }
                lvals.push_back(*v);
            }
            for (const auto& ue : upper_exprs) {
                auto v = fold(ue, std::nullopt, nullptr, ev);
                if (!v.has_value() || !std::isfinite(*v)) { ok_bounds = false; break; }
                uvals.push_back(*v);
            }
            auto init_state_t = fold_initial(state_expr);
            if (static_initial_gates_are_safe && init_state_t == std::optional<double>(0.0)) {
                ++normal_converted;
                continue;
            }
            if (ok_bounds && init_state_t == std::optional<double>(0.0)) {
                double lb = *std::max_element(lvals.begin(), lvals.end());
                double ub = uvals.empty() ? std::numeric_limits<double>::infinity()
                                          : *std::min_element(uvals.begin(), uvals.end());
                if (lb <= ub) {
                    event_trigger = state_expr;
                    gated_time_bounds = std::make_pair(lb, ub);
                }
            }
        }

        std::optional<std::unordered_map<std::string, double>> trig_state_vals;
        std::optional<std::tuple<std::string, std::string, double, double>> trig_state_traj;
        std::optional<double> trig_thresh_val;
        bool ev_changes_trig_state = false;
        const AffineIntervalSpec* affine_interval = nullptr;
        std::optional<std::string> threshold;
        std::optional<double> window_end;

        if (auto sit = static_event_initial_fires.find(ev); sit != static_event_initial_fires.end()) {
            threshold = "0";
            trig_state_vals = sit->second;
        } else if (auto ait = affine_interval_schedules.find(ev); ait != affine_interval_schedules.end()) {
            affine_interval = &ait->second;
            threshold = _format_number(affine_interval->entry);
            window_end = affine_interval->exit_time;
            trig_state_vals = std::unordered_map<std::string, double>{
                {affine_interval->identifier, affine_interval->entry_state}};
            trig_state_traj = std::make_tuple(
                affine_interval->identifier, affine_interval->kind,
                affine_interval->initial, affine_interval->slope);
        } else {
            threshold = parse_time_threshold(event_trigger);
        }

        std::string scale_identifier;
        std::string op_saved;
        if (!threshold.has_value()) {
            auto state_thresh = _parse_affine_state_threshold(event_trigger);
            bool rate_of_thresh = false;
            std::string state_thresh_scale = "1";
            auto diff_thresh = _parse_state_difference_threshold(event_trigger);
            if (diff_thresh.has_value()) {
                bool qok = context.resolve_quadratic_rate_for_event &&
                           context.resolve_quadratic_rate_for_event(std::get<0>(*diff_thresh), *ev).has_value();
                bool aok = false;
                if (!qok) {
                    if (auto comps = _state_difference_components(std::get<0>(*diff_thresh)); comps.has_value()) {
                        aok = context.resolve_affine_rate_for_event &&
                              context.resolve_affine_rate_for_event(comps->first, *ev).has_value() &&
                              context.resolve_affine_rate_for_event(comps->second, *ev).has_value();
                    }
                }
                if (qok || aok) state_thresh = diff_thresh;
            }
            if (!state_thresh.has_value()) {
                state_thresh = _parse_rate_of_state_threshold(event_trigger);
                rate_of_thresh = state_thresh.has_value();
            }
            if (!state_thresh.has_value()) {
                auto scaled_t = _parse_scaled_state_threshold(
                    event_trigger,
                    [&](std::string_view expr) { return fold(expr, std::nullopt, nullptr, ev); });
                if (scaled_t.has_value()) {
                    auto [sc_id, sc_op, sc_expr, sc_scale_expr] = *scaled_t;
                    auto sc_val = fold(sc_scale_expr);
                    if (sc_val.has_value() && std::isfinite(*sc_val)) {
                        if (*sc_val < 0.0) {
                            static const std::unordered_map<std::string, std::string> kRevOp{
                                {"gt", "lt"}, {"geq", "leq"}, {"lt", "gt"}, {"leq", "geq"}};
                            sc_op = kRevOp.at(sc_op);
                            sc_val = -(*sc_val);
                        }
                        if (*sc_val > 0.0) {
                            state_thresh = std::make_tuple(sc_id, sc_op, sc_expr);
                            state_thresh_scale = _format_number(*sc_val);
                        }
                    }
                }
            }
            if (state_thresh.has_value()) {
                const auto& [identifier, op, thresh_expr] = *state_thresh;
                op_saved = op;
                auto diff_c = _state_difference_components(identifier);
                std::set<std::string> trig_state_std;
                if (diff_c.has_value()) {
                    trig_state_std.insert(standardize_name(diff_c->first));
                    trig_state_std.insert(standardize_name(diff_c->second));
                } else {
                    trig_state_std.insert(standardize_name(identifier));
                }
                for (const auto& a : ev->assignments) {
                    auto [v, ae] = _event_assignment(a);
                    if (trig_state_std.count(standardize_name(v)) > 0 &&
                        standardize_name(_strip_outer_parens(ae)) != standardize_name(v)) {
                        ev_changes_trig_state = true;
                        break;
                    }
                }
                std::optional<std::pair<double, double>> dtraj0, dtraj1;
                bool use_diff_traj = diff_c.has_value() && !ev_changes_trig_state &&
                    (ev->use_values_from_trigger_time ||
                     !ev->delay.has_value() || ev->delay->empty() ||
                     fold(*ev->delay, std::nullopt, nullptr, ev) == std::optional<double>(0.0));
                if (use_diff_traj && context.resolve_affine_rate_for_event) {
                    dtraj0 = context.resolve_affine_rate_for_event(diff_c->first, *ev);
                    dtraj1 = context.resolve_affine_rate_for_event(diff_c->second, *ev);
                }
                std::optional<std::pair<double, double>> traj;
                if (!rate_of_thresh) {
                    if (dtraj0.has_value() && dtraj1.has_value()) {
                        traj = std::make_pair(dtraj0->first - dtraj1->first,
                                              dtraj0->second - dtraj1->second);
                    } else if (!diff_c.has_value()) {
                        if (context.resolve_affine_rate_for_event) {
                            traj = context.resolve_affine_rate_for_event(identifier, *ev);
                        }
                        if (!traj.has_value() && context.resolve_affine_priority_rate) {
                            traj = context.resolve_affine_priority_rate(identifier, *ev);
                        }
                    }
                }
                if (!traj.has_value() && !rate_of_thresh && !ev_changes_trig_state &&
                    !diff_c.has_value() && context.resolve_affine_rate) {
                    traj = context.resolve_affine_rate(identifier);
                }
                auto crossing_val = fold(thresh_expr);
                if (crossing_val.has_value()) {
                    *crossing_val /= std::strtod(state_thresh_scale.c_str(), nullptr);
                    trig_thresh_val = crossing_val;
                }
                bool skipped_stat_diff = false;
                if (diff_c.has_value() && !rate_of_thresh && crossing_val.has_value() &&
                    state_thresh_scale == "1" && context.resolve_quadratic_rate_for_event) {
                    auto stat_d = context.resolve_quadratic_rate_for_event(identifier, *ev);
                    if (stat_d.has_value() && (*stat_d)[1] == 0.0 && (*stat_d)[2] == 0.0 &&
                        (*stat_d)[3] == 0.0) {
                        double idiff = (*stat_d)[0];
                        bool itrue = (op == "gt") ? (idiff > *crossing_val)
                                   : ((op == "geq") ? (idiff >= *crossing_val)
                                   : ((op == "lt") ? (idiff < *crossing_val)
                                                   : (idiff <= *crossing_val)));
                        if (!itrue) {
                            ++normal_converted;
                            skipped_stat_diff = true;
                        }
                    }
                }
                if (skipped_stat_diff) continue;

                if (traj.has_value() && crossing_val.has_value()) {
                    auto [init_v, slope] = *traj;
                    trig_state_traj = std::make_tuple(identifier, "affine", init_v, slope);
                    bool init_true = (op == "gt") ? (init_v > *crossing_val)
                                   : ((op == "geq") ? (init_v >= *crossing_val)
                                   : ((op == "lt") ? (init_v < *crossing_val)
                                                   : (init_v <= *crossing_val)));
                    if (slope == 0.0 || init_true) {
                        if (init_true && !ev->trigger_initial_value.value_or(true)) {
                            threshold = "0";
                            if (diff_c.has_value() && dtraj0.has_value() && dtraj1.has_value()) {
                                trig_state_vals = std::unordered_map<std::string, double>{
                                    {diff_c->first, dtraj0->first}, {diff_c->second, dtraj1->first}};
                            } else {
                                trig_state_vals = std::unordered_map<std::string, double>{{identifier, init_v}};
                            }
                        } else {
                            ++normal_converted;
                            continue;
                        }
                    } else {
                        bool rising = ((op == "gt" || op == "geq") && slope > 0.0) ||
                                      ((op == "lt" || op == "leq") && slope < 0.0);
                        if (!rising) { ++normal_converted; continue; }
                        double ct = (*crossing_val - init_v) / slope;
                        if (std::isfinite(ct) && ct >= 0.0) {
                            threshold = _format_number(ct);
                            if (diff_c.has_value() && dtraj0.has_value() && dtraj1.has_value()) {
                                trig_state_vals = std::unordered_map<std::string, double>{
                                    {diff_c->first, dtraj0->first + dtraj0->second * ct},
                                    {diff_c->second, dtraj1->first + dtraj1->second * ct}};
                            } else {
                                trig_state_vals = std::unordered_map<std::string, double>{{identifier, *crossing_val}};
                            }
                        }
                    }
                } else if (crossing_val.has_value()) {
                    std::optional<std::pair<double, double>> expo;
                    if (context.resolve_exponential_rate_for_event) {
                        expo = context.resolve_exponential_rate_for_event(identifier, *ev);
                    }
                    if (!expo.has_value() && context.resolve_exponential_rate) {
                        expo = context.resolve_exponential_rate(identifier);
                    }
                    if (expo.has_value()) {
                        auto [init_v, exp_r] = *expo;
                        trig_state_traj = std::make_tuple(identifier, "exponential", init_v, exp_r);
                        double init_tv = rate_of_thresh ? (init_v * exp_r) : init_v;
                        double cross_sv = (rate_of_thresh && exp_r != 0.0)
                            ? (*crossing_val / exp_r) : *crossing_val;
                        bool init_true = (op == "gt") ? (init_tv > *crossing_val)
                                       : ((op == "geq") ? (init_tv >= *crossing_val)
                                       : ((op == "lt") ? (init_tv < *crossing_val)
                                                       : (init_tv <= *crossing_val)));
                        if (exp_r == 0.0 || init_tv == 0.0 ||
                            (rate_of_thresh && !std::isfinite(cross_sv)) || init_true) {
                            if (init_true && !ev->trigger_initial_value.value_or(true)) {
                                threshold = "0";
                                trig_state_vals = std::unordered_map<std::string, double>{{identifier, init_v}};
                            } else {
                                ++normal_converted;
                                continue;
                            }
                        } else {
                            double dsign = init_tv * exp_r;
                            bool rising = ((op == "gt" || op == "geq") && dsign > 0.0) ||
                                          ((op == "lt" || op == "leq") && dsign < 0.0);
                            double ratio = *crossing_val / init_tv;
                            if (!rising || ratio <= 0.0) { ++normal_converted; continue; }
                            double ct = std::log(ratio) / exp_r;
                            if (std::isfinite(ct) && ct >= 0.0) {
                                threshold = _format_number(ct);
                                trig_state_vals = std::unordered_map<std::string, double>{{identifier, cross_sv}};
                            }
                        }
                    } else if (!ev_changes_trig_state && !rate_of_thresh) {
                        auto sql = context.resolve_square_linear_rate_for_event
                            ? context.resolve_square_linear_rate_for_event(identifier, *ev)
                            : std::nullopt;
                        if (sql.has_value()) {
                            auto [init_v, sq_slope] = *sql;
                            if (init_v <= 0.0 || *crossing_val <= 0.0) continue;
                            bool init_true = (op == "gt") ? (init_v > *crossing_val)
                                           : ((op == "geq") ? (init_v >= *crossing_val)
                                           : ((op == "lt") ? (init_v < *crossing_val)
                                                           : (init_v <= *crossing_val)));
                            if (init_true) {
                                if (!ev->trigger_initial_value.value_or(true)) {
                                    threshold = "0";
                                    trig_state_vals = std::unordered_map<std::string, double>{{identifier, init_v}};
                                } else {
                                    ++normal_converted;
                                    continue;
                                }
                            } else {
                                bool rising = ((op == "gt" || op == "geq") && sq_slope > 0.0) ||
                                              ((op == "lt" || op == "leq") && sq_slope < 0.0);
                                double ct = (sq_slope != 0.0)
                                    ? (((*crossing_val) * (*crossing_val) - init_v * init_v) / sq_slope)
                                    : std::numeric_limits<double>::infinity();
                                if (rising && std::isfinite(ct) && ct >= 0.0) {
                                    auto vchg = context.resolve_species_volume_change_for_event
                                        ? context.resolve_species_volume_change_for_event(identifier, *ev)
                                        : std::nullopt;
                                    if (vchg.has_value()) {
                                        double post_v = (*crossing_val) * vchg->first / vchg->second;
                                        bool post_true = (op == "gt") ? (post_v > *crossing_val)
                                                       : ((op == "geq") ? (post_v >= *crossing_val)
                                                       : ((op == "lt") ? (post_v < *crossing_val)
                                                                       : (post_v <= *crossing_val)));
                                        if (!post_true && sq_slope != 0.0) {
                                            double rdel = ((*crossing_val) * (*crossing_val) - post_v * post_v) / sq_slope;
                                            double rtime = ct + rdel;
                                            if (std::isfinite(rtime) && rdel >= 0.0 &&
                                                rtime <= context.base_t_end + 1e-12) {
                                                untranslated.emplace_back(
                                                    *ev,
                                                    "volume change can cause the state trigger to re-enter within the simulation horizon");
                                                continue;
                                            }
                                        }
                                    }
                                    threshold = _format_number(ct);
                                    trig_state_traj = std::make_tuple(identifier, "square_linear", init_v, sq_slope);
                                    trig_state_vals = std::unordered_map<std::string, double>{{identifier, *crossing_val}};
                                }
                            }
                        }
                    }
                    if (!threshold.has_value() && !ev_changes_trig_state && !rate_of_thresh &&
                        ((!ev->delay.has_value() || ev->delay->empty()) || ev->trigger_persistent.value_or(true)) &&
                        context.resolve_quadratic_rate_for_event) {
                        auto qtraj = context.resolve_quadratic_rate_for_event(identifier, *ev);
                        if (qtraj.has_value()) {
                            auto [init_v, q, l, c] = *qtraj;
                            bool init_true = (op == "gt") ? (init_v > *crossing_val)
                                           : ((op == "geq") ? (init_v >= *crossing_val)
                                           : ((op == "lt") ? (init_v < *crossing_val)
                                                           : (init_v <= *crossing_val)));
                            if (init_true) {
                                if (!ev->trigger_initial_value.value_or(true)) {
                                    threshold = "0";
                                    trig_state_vals = std::unordered_map<std::string, double>{{identifier, init_v}};
                                } else {
                                    ++normal_converted;
                                    continue;
                                }
                            } else {
                                auto ct = _quadratic_crossing_time(init_v, *crossing_val, q, l, c);
                                double deriv = q * (*crossing_val) * (*crossing_val) + l * (*crossing_val) + c;
                                if (!ct.has_value() && q == 0.0 && l == 0.0 && c == 0.0) {
                                    ++normal_converted;
                                    continue;
                                }
                                bool rising = ((op == "gt" || op == "geq") && deriv > 0.0) ||
                                              ((op == "lt" || op == "leq") && deriv < 0.0);
                                if (rising && ct.has_value()) {
                                    threshold = _format_number(*ct);
                                    trig_state_vals = std::unordered_map<std::string, double>{{identifier, *crossing_val}};
                                    if (ev->use_values_from_trigger_time &&
                                        context.resolve_quadratic_state_values_for_event) {
                                        if (auto snap = context.resolve_quadratic_state_values_for_event(
                                                identifier, *crossing_val, *ev);
                                            snap.has_value()) {
                                            for (const auto& [k, v] : *snap) (*trig_state_vals)[k] = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!threshold.has_value()) {
            if (auto win = _parse_gated_time_window(
                    event_trigger,
                    [&](std::string_view expr) { return fold_static_event_gate(expr, ev); });
                win.has_value()) {
                const auto& [low_exprs, up_exprs, gate_true] = *win;
                if (!gate_true) { ++normal_converted; continue; }
                std::vector<double> lvs, uvs;
                bool w_ok = true;
                for (const auto& e : low_exprs) {
                    auto v = fold(e);
                    if (!v.has_value()) { w_ok = false; break; }
                    lvs.push_back(*v);
                }
                for (const auto& e : up_exprs) {
                    auto v = fold(e);
                    if (!v.has_value()) { w_ok = false; break; }
                    uvs.push_back(*v);
                }
                if (w_ok && !lvs.empty()) {
                    double tt = *std::max_element(lvs.begin(), lvs.end());
                    std::optional<double> we;
                    if (!uvs.empty()) we = *std::min_element(uvs.begin(), uvs.end());
                    if (we.has_value() && tt >= *we) {
                        untranslated.emplace_back(*ev, "time-window bounds do not form a nonempty interval");
                        continue;
                    }
                    if (tt <= 0.0) {
                        untranslated.emplace_back(*ev, "time windows beginning at or before t=0 are not lowered");
                        continue;
                    }
                    threshold = _format_number(tt);
                    window_end = we;
                }
            }
        }

        if (!threshold.has_value()) {
            if (auto st = _parse_scaled_time_threshold(event_trigger); st.has_value()) {
                threshold = st->first;
                scale_identifier = st->second;
                std::optional<double> scale;
                if (context.is_compile_time_constant && context.is_compile_time_constant(scale_identifier) &&
                    context.resolve_param) {
                    scale = context.resolve_param(scale_identifier);
                }
                if (!scale.has_value() || !std::isfinite(*scale) || *scale <= 0.0) {
                    untranslated.emplace_back(
                        *ev, "time scale \"" + scale_identifier + "\" is not a positive constant");
                    continue;
                }
            }
        }

        if (!threshold.has_value()) {
            auto const_trig = fold(event_trigger, std::nullopt, nullptr, ev);
            if (const_trig.has_value() && (*const_trig == 0.0 || *const_trig == 1.0)) {
                if (*const_trig == 0.0 || ev->trigger_initial_value.value_or(true)) continue;
                threshold = "0";
            } else {
                auto init_trig = fold_initial(event_trigger);
                bool zero_delay = !ev->delay.has_value() || ev->delay->empty() ||
                                  fold(*ev->delay, 0.0, nullptr, ev) == std::optional<double>(0.0);
                if (init_trig == std::optional<double>(1.0) &&
                    !ev->trigger_initial_value.value_or(true) && zero_delay) {
                    threshold = "0";
                } else {
                    auto unsp = _unspellable_state_id(
                        event_trigger,
                        [&](std::string_view expr) { return fold(expr, std::nullopt, nullptr, ev); });
                    std::string reason = unsp.has_value()
                        ? ("trigger references id \"" + *unsp +
                           "\", which contains a character outside the SBML SId class and "
                           "cannot be matched; rename the id to a legal SBML SId")
                        : "trigger is not a simple time threshold (state-dependent triggers cannot be scheduled)";
                    untranslated.emplace_back(*ev, std::move(reason));
                    continue;
                }
            }
        }

        auto trig_time = fold(*threshold, std::nullopt, nullptr, ev);
        if (!trig_time.has_value()) {
            untranslated.emplace_back(*ev, "trigger time \"" + *threshold + "\" does not reduce to a constant");
            continue;
        }
        if (*trig_time <= 0.0 && ev->trigger_initial_value.value_or(true)) {
            if (fold_initial(event_trigger) == std::optional<double>(1.0)) {
                ++normal_converted;
                continue;
            }
        }
        if (gated_time_bounds.has_value()) {
            auto [lb, ub] = *gated_time_bounds;
            if (*trig_time < lb - 1e-12 || *trig_time > ub + 1e-12) {
                untranslated.emplace_back(*ev, "state threshold crosses outside its fixed time gate");
                continue;
            }
            window_end = window_end.has_value() ? std::min(*window_end, ub) : ub;
        }
        double exec_time = *trig_time;
        if (_is_strict_time_trigger(ev->trigger)) {
            exec_time = *trig_time + std::max(1e-9, std::abs(*trig_time) * 1e-9);
        }
        double delay = 0.0;
        if (ev->delay.has_value() && !ev->delay->empty()) {
            auto fd = fold_at_state(*ev->delay, *trig_time, nullptr, ev);
            if (!fd.has_value()) {
                untranslated.emplace_back(*ev, "delay \"" + *ev->delay + "\" is not constant");
                continue;
            }
            delay = *fd;
            exec_time += delay;
        }
        if (window_end.has_value() && !ev->trigger_persistent.value_or(true) &&
            exec_time >= *window_end) {
            ++normal_converted;
            continue;
        }

        std::vector<std::tuple<std::string, std::string, double>> sets;
        std::vector<std::pair<std::string, double>> event_values;
        std::set<std::string> assigned_species_ids;
        std::optional<std::string> failure;
        for (const auto& a : ev->assignments) {
            auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
            double eval_t = ev->use_values_from_trigger_time ? *trig_time : exec_time;
            auto assign_sv = trig_state_vals;
            if (!ev->use_values_from_trigger_time && trig_state_traj.has_value()) {
                const auto& [tid, tkind, tinit, trate] = *trig_state_traj;
                double sv = std::numeric_limits<double>::infinity();
                if (tkind == "affine") sv = tinit + trate * eval_t;
                else if (tkind == "square_linear") {
                    double rad = tinit * tinit + trate * eval_t;
                    sv = (rad >= 0.0) ? std::sqrt(rad) : std::numeric_limits<double>::infinity();
                } else {
                    sv = tinit * std::exp(trate * eval_t);
                }
                if (!std::isfinite(sv)) {
                    failure = "event state at execution time is not finite";
                    break;
                }
                assign_sv = std::unordered_map<std::string, double>{{tid, sv}};
            }
            auto val = fold_at_state(expr, eval_t, assign_sv ? &(*assign_sv) : nullptr, ev);
            if (!val.has_value() && exec_time == 0.0) val = fold_initial(expr);
            if (!val.has_value()) {
                failure = "assignment \"" + var + " := " + expr +
                          "\" is not constant (depends on species/time or a function)";
                break;
            }
            event_values.emplace_back(standardize_name(var), *val);
            if (affine_interval != nullptr &&
                standardize_name(var) == standardize_name(affine_interval->identifier)) {
                auto in_iv = [&](double s) {
                    bool lok = (affine_interval->lower_op == "gt")
                        ? (s > affine_interval->lower) : (s >= affine_interval->lower);
                    bool uok = (affine_interval->upper_op == "lt")
                        ? (s < affine_interval->upper) : (s <= affine_interval->upper);
                    return lok && uok;
                };
                double s_before = (affine_interval->kind == "affine")
                    ? (affine_interval->initial + affine_interval->slope * exec_time)
                    : (affine_interval->initial * std::exp(affine_interval->slope * exec_time));
                bool no_reentry = false;
                if (affine_interval->kind == "affine" && affine_interval->slope > 0.0 &&
                    *val < affine_interval->lower) {
                    double ne = exec_time + (affine_interval->lower - *val) / affine_interval->slope;
                    no_reentry = (ne > std::max(context.base_t_end, exec_time));
                } else if (affine_interval->kind == "affine" && affine_interval->slope < 0.0 &&
                           *val > affine_interval->upper) {
                    double ne = exec_time + (affine_interval->upper - *val) / affine_interval->slope;
                    no_reentry = (ne > std::max(context.base_t_end, exec_time));
                }
                if (!((in_iv(s_before) && in_iv(*val)) ||
                      (affine_interval->kind == "affine" && affine_interval->slope > 0.0 &&
                       *val >= affine_interval->upper) ||
                      (affine_interval->kind == "affine" && affine_interval->slope < 0.0 &&
                       *val <= affine_interval->lower) ||
                      no_reentry)) {
                    failure = "delayed interval assignment can create another rising trigger edge";
                    break;
                }
            }
            auto pat = context.resolve_species_pattern ? context.resolve_species_pattern(var) : std::nullopt;
            if (pat.has_value()) {
                auto act = _assignment_action(context, var, *ev, exec_time, *val, *pat);
                if (!act.has_value()) {
                    failure = "compartment volume for concentration species \"" + var +
                              "\" cannot be resolved statically";
                    break;
                }
                sets.push_back(*act);
                assigned_species_ids.insert(standardize_name(var));
            } else if (context.is_compartment && context.is_compartment(var)) {
                auto sp_pat = context.resolve_compartment_state_pattern
                    ? context.resolve_compartment_state_pattern(var) : std::nullopt;
                if (sp_pat.has_value() && !sp_pat->empty()) {
                    sets.emplace_back("amount", *sp_pat, *val);
                } else {
                    sets.emplace_back("volume", standardize_name(var), *val);
                    if (context.resolve_compartment_volume_rescales) {
                        for (auto& rs : context.resolve_compartment_volume_rescales(
                                 var, *ev, exec_time, *val, assigned_species_ids)) {
                            sets.push_back(std::move(rs));
                        }
                    }
                }
            } else if (context.is_param && context.is_param(var)) {
                sets.emplace_back("param", standardize_name(var), *val);
                if (context.resolve_event_volume_assignment_targets) {
                    for (const auto& comp : context.resolve_event_volume_assignment_targets(var, *ev)) {
                        sets.emplace_back("volume", standardize_name(comp), *val);
                        if (context.resolve_compartment_volume_rescales) {
                            for (auto& rs : context.resolve_compartment_volume_rescales(
                                     comp, *ev, exec_time, *val, assigned_species_ids)) {
                                sets.push_back(std::move(rs));
                            }
                        }
                    }
                }
            } else {
                failure = "assignment target \"" + var + "\" is neither a known species nor a parameter";
                break;
            }
        }
        if (failure.has_value()) {
            untranslated.emplace_back(*ev, *failure);
            continue;
        }
        if (ev_changes_trig_state && trig_state_traj.has_value() &&
            std::get<1>(*trig_state_traj) == "exponential") {
            if (events.size() != 1 || (ev->delay.has_value() && !ev->delay->empty())) {
                failure = "exponential self-reset requires one undelayed event to prove "
                          "that the trigger cannot re-enter";
            } else if (!trig_thresh_val.has_value()) {
                failure = "exponential self-reset has no proven trigger threshold";
            } else {
                const auto& [tid, _tk, _ti, exponent] = *trig_state_traj;
                std::optional<double> assigned_s;
                for (const auto& [sym, val] : event_values) {
                    if (standardize_name(sym) == standardize_name(tid)) { assigned_s = val; break; }
                }
                if (!assigned_s.has_value()) {
                    failure = "exponential self-reset does not assign its trigger state";
                } else {
                    double tv = *trig_thresh_val;
                    bool rtt = (op_saved == "gt") ? (*assigned_s > tv)
                             : ((op_saved == "geq") ? (*assigned_s >= tv)
                             : ((op_saved == "lt") ? (*assigned_s < tv) : (*assigned_s <= tv)));
                    if (!rtt && exponent != 0.0) {
                        bool rising = ((op_saved == "gt" || op_saved == "geq") && tv * exponent > 0.0) ||
                                      ((op_saved == "lt" || op_saved == "leq") && tv * exponent < 0.0);
                        double ratio = (*assigned_s != 0.0) ? (tv / *assigned_s) : -1.0;
                        if (rising && ratio > 0.0) {
                            double rt = exec_time + std::log(ratio) / exponent;
                            if (std::isfinite(rt) && rt <= context.base_t_end + 1e-12) {
                                failure = "exponential self-reset can make the state trigger "
                                          "re-enter within the simulation horizon";
                            }
                        }
                    }
                }
            }
            if (failure.has_value()) {
                untranslated.emplace_back(*ev, *failure);
                continue;
            }
        }

        double priority = 0.0;
        bool dynamic_priority = false;
        if (ev->priority.has_value() && !ev->priority->empty()) {
            auto fp = fold(*ev->priority, exec_time, nullptr, ev);
            if (!fp.has_value() && simultaneous_priority_group_eligible(
                    ev, *trig_time, *trig_time + delay, delay)) {
                std::unordered_map<std::string, double> stv{{"time", exec_time}};
                auto sp = fold_at_state(*ev->priority, exec_time, &stv, ev, true);
                if (sp.has_value()) { fp = sp; dynamic_priority = true; }
            }
            if (!fp.has_value()) {
                untranslated.emplace_back(
                    *ev, "priority \"" + *ev->priority + "\" is not compile-time constant");
                continue;
            }
            priority = *fp;
        }
        for (const auto& [sym, val] : event_values) scheduled_values.emplace_back(exec_time, sym, val);
        SchedItem si;
        si.time = exec_time;
        si.sets = std::move(sets);
        si.priority = priority;
        si.event = ev;
        si.dynamic_priority = dynamic_priority;
        si.values = std::move(event_values);
        scheduled.push_back(std::move(si));
        ++normal_converted;
    }

    if (scheduled.empty()) {
        return EventTranslationResult{
            std::nullopt, periodic_converted + normal_converted, std::move(untranslated),
            horizon_limited, {}};
    }

    std::stable_sort(scheduled.begin(), scheduled.end(),
                     [](const SchedItem& a, const SchedItem& b) { return a.time < b.time; });
    for (const auto& item : scheduled) scheduled_times.push_back(item.time);

    auto event_reads_any = [&](const SBMLEvent* ev, const std::set<std::string>& syms) -> bool {
        if (ev == nullptr || syms.empty()) return false;
        auto expr_uses_any = [&](std::string_view raw) {
            const std::string expr = context.expand_functions
                ? context.expand_functions(std::string(raw))
                : std::string(raw);
            for (const auto& tok : expr_identifiers(expr)) {
                if (syms.count(standardize_name(tok)) > 0) return true;
            }
            return false;
        };
        if (expr_uses_any(ev->trigger)) return true;
        if (ev->delay.has_value() && expr_uses_any(*ev->delay)) return true;
        if (ev->priority.has_value() && expr_uses_any(*ev->priority)) return true;
        for (const auto& a : ev->assignments) {
            if (expr_uses_any(_event_assignment(a).second)) return true;
        }
        return false;
    };

    auto has_simultaneous_eval_hazard =
        [&](const std::vector<SchedItem>& group, std::size_t next_idx) -> bool {
        if (group.size() < 2) return false;
        std::set<std::string> written_so_far;
        for (const auto& item : group) {
            if (item.event != nullptr && !item.event->use_values_from_trigger_time &&
                !written_so_far.empty()) {
                for (const auto& a : item.event->assignments) {
                    const std::string expr = context.expand_functions
                        ? context.expand_functions(_event_assignment(a).second)
                        : _event_assignment(a).second;
                    for (const auto& tok : expr_identifiers(expr)) {
                        if (written_so_far.count(standardize_name(tok)) > 0) {
                            return true;
                        }
                    }
                }
            }
            for (const auto& [sym, _val] : item.values) {
                written_so_far.insert(standardize_name(sym));
            }
        }
        if (next_idx < scheduled.size()) {
            std::unordered_map<std::string, double> prio_last;
            std::unordered_map<std::string, int> write_counts;
            for (const auto& item : group) {
                for (const auto& [sym, val] : item.values) {
                    const std::string std_sym = standardize_name(sym);
                    prio_last[std_sym] = val;
                    ++write_counts[std_sym];
                }
            }
            std::set<std::string> stale_syms;
            const double group_time = group.front().time;
            for (const auto& [std_sym, count] : write_counts) {
                if (count < 2) continue;
                std::optional<double> decl_last;
                for (const auto& [et, sym, val] : scheduled_values) {
                    if (std::abs(et - group_time) < 1e-12 &&
                        standardize_name(sym) == std_sym) {
                        decl_last = val;
                    }
                }
                if (decl_last.has_value() &&
                    std::abs(*decl_last - prio_last[std_sym]) > 1e-12) {
                    stale_syms.insert(std_sym);
                }
            }
            if (!stale_syms.empty()) {
                for (std::size_t k = next_idx; k < scheduled.size(); ++k) {
                    if (event_reads_any(scheduled[k].event, stale_syms)) {
                        return true;
                    }
                }
            }
        }
        return false;
    };

    std::vector<SchedItem> ordered_scheduled;
    std::set<std::string> invalidated_syms;
    std::size_t idx = 0;
    while (idx < scheduled.size()) {
        std::size_t end = idx + 1;
        while (end < scheduled.size() && std::abs(scheduled[end].time - scheduled[idx].time) < 1e-12) {
            ++end;
        }
        if (!invalidated_syms.empty()) {
            bool reads_invalidated = false;
            for (std::size_t k = idx; k < end; ++k) {
                if (event_reads_any(scheduled[k].event, invalidated_syms)) {
                    reads_invalidated = true;
                    break;
                }
            }
            if (reads_invalidated) {
                for (std::size_t k = idx; k < end; ++k) {
                    if (scheduled[k].event != nullptr) {
                        --normal_converted;
                        for (const auto& [sym, _val] : scheduled[k].values) {
                            invalidated_syms.insert(standardize_name(sym));
                        }
                        untranslated.emplace_back(
                            *scheduled[k].event,
                            "event depends on state modified by an earlier deferred simultaneous event");
                    }
                }
                idx = end;
                continue;
            }
        }
        std::vector<std::pair<double, std::vector<std::tuple<std::string, std::string, double>>>>
            prio_members;
        for (std::size_t k = idx; k < end; ++k) {
            const SBMLEvent* ev = scheduled[k].event;
            if (ev != nullptr && ev->priority.has_value() && !trim_str(*ev->priority).empty()) {
                prio_members.emplace_back(scheduled[k].priority, scheduled[k].sets);
            }
        }
        auto conflicts = _equal_priority_conflicts(prio_members);
        if (conflicts.empty()) {
            std::map<double, std::vector<const SBMLEvent*>> by_tier;
            for (std::size_t k = idx; k < end; ++k) {
                const SBMLEvent* ev = scheduled[k].event;
                if (ev != nullptr && ev->priority.has_value() && !trim_str(*ev->priority).empty()) {
                    by_tier[scheduled[k].priority].push_back(ev);
                }
            }
            for (const auto& [_p, tier_evs] : by_tier) {
                if (tier_evs.size() < 2) continue;
                bool any_np = false;
                for (const SBMLEvent* e : tier_evs) {
                    if (e->trigger_persistent == std::optional<bool>(false)) { any_np = true; break; }
                }
                if (!any_np) continue;
                std::vector<std::set<std::string>> targs(tier_evs.size()), treads(tier_evs.size());
                for (std::size_t ti = 0; ti < tier_evs.size(); ++ti) {
                    for (const auto& a : tier_evs[ti]->assignments) {
                        targs[ti].insert(standardize_name(_event_assignment(a).first));
                    }
                    for (const auto& tok : expr_identifiers(tier_evs[ti]->trigger)) {
                        treads[ti].insert(standardize_name(tok));
                    }
                }
                for (std::size_t i = 0; i < tier_evs.size(); ++i) {
                    if (targs[i].empty()) continue;
                    for (std::size_t j = 0; j < tier_evs.size(); ++j) {
                        if (i == j || tier_evs[j]->trigger_persistent != std::optional<bool>(false)) {
                            continue;
                        }
                        for (const auto& t : targs[i]) {
                            if (treads[j].count(t) > 0) {
                                conflicts.emplace_back(
                                    tier_evs[j]->id.empty() ? "event" : tier_evs[j]->id,
                                    "non-persistent trigger");
                                break;
                            }
                        }
                        if (!conflicts.empty()) break;
                    }
                    if (!conflicts.empty()) break;
                }
                if (!conflicts.empty()) break;
            }
        }
        if (!conflicts.empty()) {
            for (std::size_t k = idx; k < end; ++k) {
                if (scheduled[k].event != nullptr) {
                    --normal_converted;
                    untranslated.emplace_back(*scheduled[k].event, equal_priority_conflict_refusal());
                }
            }
            idx = end;
            continue;
        }
        bool any_dyn_p = false;
        for (std::size_t k = idx; k < end; ++k) {
            if (scheduled[k].dynamic_priority) { any_dyn_p = true; break; }
        }
        std::set<const SBMLEvent*> grp_evs, all_evs(events.begin(), events.end());
        bool all_nonnull = true;
        for (std::size_t k = idx; k < end; ++k) {
            if (scheduled[k].event == nullptr) { all_nonnull = false; break; }
            grp_evs.insert(scheduled[k].event);
        }
        bool grp_complete = ((end - idx) == events.size()) && all_nonnull && (grp_evs == all_evs);

        if (!any_dyn_p) {
            std::vector<SchedItem> prio_order(scheduled.begin() + static_cast<std::ptrdiff_t>(idx),
                                              scheduled.begin() + static_cast<std::ptrdiff_t>(end));
            std::stable_sort(prio_order.begin(), prio_order.end(),
                             [](const SchedItem& a, const SchedItem& b) { return a.priority > b.priority; });
            if (has_simultaneous_eval_hazard(prio_order, end)) {
                for (std::size_t k = idx; k < end; ++k) {
                    if (scheduled[k].event != nullptr) {
                        --normal_converted;
                        for (const auto& [sym, _val] : scheduled[k].values) {
                            invalidated_syms.insert(standardize_name(sym));
                        }
                        untranslated.emplace_back(
                            *scheduled[k].event,
                            "simultaneous events require execution-time evaluation in priority order");
                    } else {
                        --periodic_converted;
                    }
                }
                idx = end;
                continue;
            }
            bool any_np = false;
            for (const auto& item : prio_order) {
                if (item.event != nullptr &&
                    item.event->trigger_persistent == std::optional<bool>(false)) {
                    any_np = true; break;
                }
            }
            if (static_initial_gates_are_safe && grp_complete && any_np) {
                std::unordered_map<std::string, double> ev_state{{"time", scheduled[idx].time}};
                for (std::size_t k = idx; k < end; ++k) {
                    for (const auto& sym : expr_identifiers(scheduled[k].event->trigger)) {
                        if (standardize_name(sym) == "time") continue;
                        if (context.resolve_initial_value) {
                            auto iv = context.resolve_initial_value(sym);
                            if (iv.has_value() && std::isfinite(*iv)) {
                                ev_state[sym] = *iv;
                                ev_state[standardize_name(sym)] = *iv;
                            }
                        }
                    }
                }
                auto rem = std::move(prio_order);
                std::vector<SchedItem> ord_grp;
                bool ok_np = true;
                while (!rem.empty()) {
                    SchedItem sel = std::move(rem.front());
                    rem.erase(rem.begin());
                    if (sel.event != nullptr &&
                        sel.event->trigger_persistent == std::optional<bool>(false)) {
                        auto tv = fold(sel.event->trigger, sel.time, &ev_state, sel.event);
                        if (!tv.has_value() || !std::isfinite(*tv)) { ok_np = false; break; }
                        if (*tv == 0.0) continue;
                    }
                    for (const auto& [sym, val] : sel.values) {
                        ev_state[sym] = val;
                        ev_state[standardize_name(sym)] = val;
                    }
                    ord_grp.push_back(std::move(sel));
                    std::vector<SchedItem> pend;
                    for (auto& item : rem) {
                        if (item.event != nullptr &&
                            item.event->trigger_persistent == std::optional<bool>(false)) {
                            auto tv = fold(item.event->trigger, item.time, &ev_state, item.event);
                            if (!tv.has_value() || !std::isfinite(*tv)) { ok_np = false; break; }
                            if (*tv == 0.0) continue;
                        }
                        pend.push_back(std::move(item));
                    }
                    if (!ok_np) break;
                    rem = std::move(pend);
                }
                if (ok_np) {
                    for (auto& si : ord_grp) ordered_scheduled.push_back(std::move(si));
                } else {
                    for (std::size_t k = idx; k < end; ++k) {
                        if (scheduled[k].event != nullptr) {
                            --normal_converted;
                            untranslated.emplace_back(
                                *scheduled[k].event,
                                "simultaneous nonpersistent event cancellation could not be resolved");
                        }
                    }
                }
            } else {
                for (auto& si : prio_order) ordered_scheduled.push_back(std::move(si));
            }
            idx = end;
            continue;
        }

        if (grp_complete) {
            double exec_t = scheduled[idx].time;
            for (std::size_t k = idx; k < end; ++k) {
                const SBMLEvent* ev = scheduled[k].event;
                auto thresh = parse_time_threshold(ev->trigger);
                std::optional<double> tt, d;
                if (thresh.has_value()) {
                    tt = fold(*thresh, std::nullopt, nullptr, ev);
                    if (!ev->delay.has_value() || ev->delay->empty()) d = 0.0;
                    else if (tt.has_value()) d = fold_at_state(*ev->delay, *tt, nullptr, ev);
                } else {
                    if (!ev->delay.has_value() || ev->delay->empty()) d = 0.0;
                    else d = fold_at_state(*ev->delay, exec_t, nullptr, ev);
                    if (d.has_value() && std::isfinite(*d)) tt = exec_t - *d;
                }
                if (!tt.has_value() || !d.has_value() || !std::isfinite(*tt) || !std::isfinite(*d) ||
                    !simultaneous_priority_group_eligible(ev, *tt, *tt + *d, *d)) {
                    grp_complete = false;
                    break;
                }
            }
        }
        std::vector<SchedItem> ord_grp;
        if (grp_complete) {
            std::vector<SchedItem> rem(scheduled.begin() + static_cast<std::ptrdiff_t>(idx),
                                       scheduled.begin() + static_cast<std::ptrdiff_t>(end));
            std::unordered_map<std::string, double> ev_state{{"time", scheduled[idx].time}};
            while (!rem.empty()) {
                if (rem.size() == 1) {
                    ord_grp.push_back(std::move(rem[0]));
                    break;
                }
                std::vector<double> prios;
                for (const auto& item : rem) {
                    std::optional<double> p = (item.event->priority.has_value() && !item.event->priority->empty())
                        ? fold_at_state(*item.event->priority, item.time, &ev_state, item.event, true)
                        : std::optional<double>(0.0);
                    if (!p.has_value() || !std::isfinite(*p)) { grp_complete = false; break; }
                    prios.push_back(*p);
                }
                if (!grp_complete) break;
                std::size_t best_i = 0;
                for (std::size_t c = 1; c < prios.size(); ++c) {
                    if (prios[c] > prios[best_i]) best_i = c;
                }
                SchedItem sel = std::move(rem[best_i]);
                rem.erase(rem.begin() + static_cast<std::ptrdiff_t>(best_i));
                for (const auto& [sym, val] : sel.values) {
                    ev_state[sym] = val;
                    ev_state[standardize_name(sym)] = val;
                }
                ord_grp.push_back(std::move(sel));
            }
        }
        if (grp_complete && !has_simultaneous_eval_hazard(ord_grp, end)) {
            for (auto& si : ord_grp) ordered_scheduled.push_back(std::move(si));
        } else {
            for (std::size_t k = idx; k < end; ++k) {
                if (scheduled[k].event != nullptr) {
                    --normal_converted;
                    for (const auto& [sym, _val] : scheduled[k].values) {
                        invalidated_syms.insert(standardize_name(sym));
                    }
                    untranslated.emplace_back(
                        *scheduled[k].event,
                        "simultaneous dynamic-priority event group could not be ordered soundly");
                } else {
                    --periodic_converted;
                }
            }
        }
        idx = end;
    }

    std::vector<std::pair<double, std::vector<std::tuple<std::string, std::string, double>>>> merged;
    for (auto& item : ordered_scheduled) {
        double t = item.time;
        if (item.event != nullptr && _is_strict_time_trigger(item.event->trigger) && t == 0.0) {
            t = 1e-9;
        }
        if (!merged.empty() && std::abs(merged.back().first - t) < 1e-12) {
            merged.back().second.insert(merged.back().second.end(),
                                        item.sets.begin(), item.sets.end());
        } else {
            merged.emplace_back(t, std::move(item.sets));
        }
    }

    if (merged.empty()) {
        return EventTranslationResult{
            std::nullopt, periodic_converted + normal_converted, std::move(untranslated),
            horizon_limited, std::move(scheduled_times)};
    }

    double last_fire = merged.back().first;
    double t_final = (!periodic_changes.empty() || context.base_t_end > last_fire)
        ? context.base_t_end : (last_fire * 1.5 + 1.0);
    std::string method = context.method.empty() ? "ode" : context.method;
    std::vector<double> raw_boundaries{0.0};
    for (const auto& [t, _] : merged) {
        if (t > 0.0) raw_boundaries.push_back(t);
    }
    raw_boundaries.push_back(t_final);
    std::vector<double> boundaries;
    for (std::size_t i = 0; i < raw_boundaries.size(); ++i) {
        if (i == 0 || raw_boundaries[i] > boundaries.back()) boundaries.push_back(raw_boundaries[i]);
    }

    auto steps_for = [&](double start, double end) -> int {
        double scale = (end - start) / (t_final - boundaries[0]);
        return std::max(1, static_cast<int>(std::floor(context.base_steps * scale + 0.5)));
    };

    std::string meth_lower = to_lower_str(method);
    bool deterministic_method = (meth_lower == "ode" || meth_lower == "cvode");
    std::vector<double> output_grid;
    if (deterministic_method) {
        double req_dur = context.base_t_end;
        int n = std::max(1, context.base_steps);
        for (int i = 0; i <= n; ++i) output_grid.push_back(req_dur * i / n);
        if (t_final > req_dur) output_grid.push_back(t_final);
    }

    auto sample_grid_for = [&](double start, double end, bool include_start) {
        std::vector<double> samples;
        if (include_start) samples.push_back(start);
        for (double v : output_grid) {
            if (v > start && v < end) samples.push_back(v);
        }
        samples.push_back(end);
        return samples;
    };

    std::string seed_argument =
        (context.seed.has_value() && !context.seed->empty() && meth_lower == "ssa")
            ? (", seed=>" + *context.seed)
            : "";

    auto render_sim = [&](double start, double end, bool cont, const std::string& sample_arg) {
        return "simulate({" + std::string(cont ? "continue=>1, " : "") + "method=>\"" + method +
               "\", t_start=>" + format_number_py(start) + ", t_end=>" + format_number_py(end) +
               ", " + sample_arg + seed_argument + "})";
    };

    auto phase_sims = [&](double start, double end, bool include_start, bool cont) {
        std::vector<std::string> out;
        if (deterministic_method) {
            auto samples = sample_grid_for(start, end, include_start);
            if (samples.size() < 3) {
                std::vector<double> pts = include_start ? samples : [&]() {
                    std::vector<double> v{start};
                    v.insert(v.end(), samples.begin(), samples.end());
                    return v;
                }();
                for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
                    out.push_back(render_sim(pts[i], pts[i + 1], cont || (i > 0), "n_steps=>1"));
                }
                return out;
            }
            std::string st = "[";
            for (std::size_t i = 0; i < samples.size(); ++i) {
                if (i > 0) st.push_back(',');
                st += format_number_py(samples[i]);
            }
            st.push_back(']');
            out.push_back(render_sim(start, end, cont, "sample_times=>" + st));
            return out;
        }
        out.push_back(render_sim(start, end, cont, "n_steps=>" + std::to_string(steps_for(start, end))));
        return out;
    };

    std::vector<std::string> lines{
        "# " + std::to_string(merged.size()) + " time-triggered SBML event(s) translated to scheduled actions.",
        "generate_network({overwrite=>1})"
    };
    for (const auto& [t, sets] : merged) {
        if (t <= 0.0) {
            auto rs = render_sets_py(sets);
            lines.insert(lines.end(), rs.begin(), rs.end());
        }
    }
    double phase_start = 0.0;
    bool first = true;
    for (std::size_t bi = 1; bi < boundaries.size(); ++bi) {
        double end = boundaries[bi];
        auto ps = phase_sims(phase_start, end, first, !first);
        lines.insert(lines.end(), ps.begin(), ps.end());
        first = false;
        for (const auto& [t, sets] : merged) {
            if (t > 0.0 && std::abs(t - end) < 1e-12) {
                auto rs = render_sets_py(sets);
                lines.insert(lines.end(), rs.begin(), rs.end());
                if (deterministic_method) {
                    lines.push_back(
                        "simulate({continue=>1, method=>\"" + method + "\", t_start=>" +
                        format_number_py(t) + ", t_end=>" + format_number_py(t) + ", n_steps=>1})");
                }
            }
        }
        phase_start = end;
    }
    if (std::abs(phase_start - t_final) > 1e-12) {
        auto ps = phase_sims(phase_start, t_final, false, true);
        lines.insert(lines.end(), ps.begin(), ps.end());
    }

    std::string block;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) block.push_back('\n');
        block += lines[i];
    }
    return EventTranslationResult{
        std::move(block),
        periodic_converted + normal_converted,
        std::move(untranslated),
        horizon_limited,
        std::move(scheduled_times)};
}

namespace {

bool same_sbml_event_content(const SBMLEvent& a, const SBMLEvent& b) {
    if (a.id != b.id || a.name != b.name || a.trigger != b.trigger ||
        a.delay != b.delay || a.priority != b.priority ||
        a.use_values_from_trigger_time != b.use_values_from_trigger_time ||
        a.trigger_initial_value != b.trigger_initial_value ||
        a.trigger_persistent != b.trigger_persistent ||
        a.assignments.size() != b.assignments.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.assignments.size(); ++i) {
        if (a.assignments[i].variable != b.assignments[i].variable ||
            a.assignments[i].math != b.assignments[i].math) {
            return false;
        }
    }
    return true;
}

std::optional<double> parse_numeric_lit(std::string_view text) {
    std::string s = trim_str(text);
    if (s.empty()) return std::nullopt;
    char* endp = nullptr;
    double v = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str() || *endp != '\0' || !std::isfinite(v)) return std::nullopt;
    return v;
}

std::optional<std::string> requested_simulation_seed(std::string_view actions) {
    if (actions.empty()) return std::nullopt;
    std::size_t start = std::string_view::npos;
    for (std::size_t pos = 0; pos + 4 <= actions.size(); ++pos) {
        if (actions.compare(pos, 4, "seed") == 0 &&
            has_word_bounds(actions, pos, pos + 4)) {
            std::size_t q = pos + 4;
            while (q < actions.size() && std::isspace(static_cast<unsigned char>(actions[q]))) ++q;
            if (q + 1 < actions.size() && actions[q] == '=' && actions[q + 1] == '>') {
                start = q + 2;
                break;
            }
        }
    }
    if (start == std::string_view::npos) return std::nullopt;
    while (start < actions.size() && std::isspace(static_cast<unsigned char>(actions[start]))) {
        ++start;
    }
    std::vector<char> closers;
    char quote = '\0';
    bool escaped = false;
    std::size_t end = actions.size();
    for (std::size_t i = start; i < actions.size(); ++i) {
        char c = actions[i];
        if (quote != '\0') {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == quote) quote = '\0';
            continue;
        }
        if (c == '\'' || c == '"') quote = c;
        else if (c == '(') closers.push_back(')');
        else if (c == '[') closers.push_back(']');
        else if (c == ')' || c == ']') {
            if (closers.empty()) { end = i; break; }
            if (c == closers.back()) closers.pop_back();
        } else if (c == '}') {
            if (closers.empty()) { end = i; break; }
        } else if (c == ',' && closers.empty()) {
            end = i;
            break;
        }
    }
    std::string res = trim_str(actions.substr(start, end - start));
    return res.empty() ? std::optional<std::string>(std::nullopt) : std::optional<std::string>(res);
}

bool contains_ssa_action_ci(std::string_view actions) {
    if (actions.empty()) return false;
    for (std::size_t i = 0; i < actions.size(); ++i) {
        if (i + 12 <= actions.size() &&
            to_lower_str(actions.substr(i, 12)) == "simulate_ssa") {
            return true;
        }
        if (i + 6 <= actions.size() &&
            to_lower_str(actions.substr(i, 6)) == "method" &&
            has_word_bounds(actions, i, i + 6)) {
            std::size_t q = i + 6;
            while (q < actions.size() && std::isspace(static_cast<unsigned char>(actions[q]))) ++q;
            if (q + 1 < actions.size() && actions[q] == '=' && actions[q + 1] == '>') {
                q += 2;
                while (q < actions.size() && std::isspace(static_cast<unsigned char>(actions[q]))) ++q;
                if (q < actions.size() && (actions[q] == '"' || actions[q] == '\'')) ++q;
                if (q + 3 <= actions.size() && to_lower_str(actions.substr(q, 3)) == "ssa") {
                    return true;
                }
            }
        }
    }
    return false;
}

bool has_package_warning(const SBMLModel& model, std::string_view prefix) {
    for (const auto& w : model.import_warnings) {
        if (w.category.rfind(prefix, 0) == 0) return true;
    }
    return false;
}

std::set<std::string> observable_rule_vars_from_text(std::string_view model_text) {
    std::set<std::string> out;
    std::size_t pos = model_text.find("begin observables");
    if (pos == std::string_view::npos) return out;
    std::size_t end = model_text.find("end observables", pos);
    if (end == std::string_view::npos) end = model_text.size();
    std::string_view sec = model_text.substr(pos, end - pos);
    std::size_t cur = 0;
    while (cur < sec.size()) {
        std::size_t nl = sec.find('\n', cur);
        std::string_view line = (nl == std::string_view::npos)
            ? sec.substr(cur) : sec.substr(cur, nl - cur);
        std::string t = trim_str(line);
        if (t.rfind("Molecules ", 0) == 0) {
            std::istringstream iss(t);
            std::string kw, name;
            if (iss >> kw >> name) out.insert(name);
        }
        if (nl == std::string_view::npos) break;
        cur = nl + 1;
    }
    return out;
}

std::set<std::string> native_event_ids_for_promotion(
    const std::vector<SBMLEvent>& events,
    const std::vector<SBMLEvent>& untranslated,
    const EventTranslationContext& context) {
    auto execution_instant = [&](const SBMLEvent& ev) -> std::optional<double> {
        auto tt = _native_fixed_trigger_instant(ev.trigger, context);
        if (!tt.has_value()) return std::nullopt;
        std::string dt = trim_str(ev.delay.value_or(""));
        double d = 0.0;
        if (!dt.empty()) {
            auto dv = parse_numeric_lit(dt);
            if (!dv.has_value()) return std::nullopt;
            d = *dv;
        }
        if (d < 0.0) return std::nullopt;
        return std::round((*tt + d) * 1e9) / 1e9;
    };

    std::set<std::string> native_ids;
    std::set<double> coincident;
    for (const auto& ev : untranslated) {
        native_ids.insert(ev.id);
        if (auto inst = execution_instant(ev); inst.has_value()) coincident.insert(*inst);
    }
    for (const auto& ev : events) {
        if (native_ids.count(ev.id) > 0) continue;
        if (auto inst = execution_instant(ev); inst.has_value() && coincident.count(*inst) > 0) {
            native_ids.insert(ev.id);
        }
    }
    std::map<double, std::vector<std::optional<double>>> by_instant;
    for (const auto& ev : events) {
        if (native_ids.count(ev.id) == 0) continue;
        auto inst = execution_instant(ev);
        if (!inst.has_value()) continue;
        std::string pt = trim_str(ev.priority.value_or(""));
        by_instant[*inst].push_back(pt.empty() ? std::optional<double>(std::nullopt) : parse_numeric_lit(pt));
    }
    for (const auto& [_inst, prios] : by_instant) {
        if (prios.size() <= 1) continue;
        std::set<double> uniq;
        for (const auto& p : prios) {
            if (!p.has_value() || uniq.count(*p) > 0) return {};
            uniq.insert(*p);
        }
    }
    return native_ids;
}

EventLoweringResult lower_events_impl(
    SBMLModel& model,
    const CoreSCT& sct,
    const std::vector<Molecule>& molecule_types,
    const std::vector<CoreSeedSpeciesEntry>& seed_species,
    bool atomize,
    const std::string& actions,
    double t_end,
    std::size_t n_steps,
    bool replace_loc_params,
    bool native_dae_runtime,
    const std::string& model_text,
    const OrderedMap<std::string, std::string>& species_to_pattern,
    const std::set<std::string>& synthetic_state_variables,
    const std::set<std::string>& rate_ruled_compartment_ids,
    const std::set<std::string>& emitted_species_observables,
    const OrderedMap<std::string, std::string>& observable_map,
    const std::optional<std::set<std::string>>& promoted_event_parameters_opt,
    bool allow_event_parameter_promotion,
    bool force_all_native_events,
    const std::optional<std::set<std::string>>& native_event_ids,
    const std::map<std::tuple<std::string, std::string, std::string>,
                   std::pair<std::string, std::vector<std::string>>>&
        delayed_volume_snapshots,
    const std::map<std::pair<std::string, std::string>,
                   std::pair<std::string, std::vector<std::string>>>&
        or_trigger_vars,
    const std::vector<SBMLImportWarning>& import_warnings_before_generation) {
    EventLoweringResult out;
    out.handled = true;

    bool horizon_specified = std::isfinite(t_end);
    double effective_t_end = horizon_specified ? t_end : 10.0;
    std::set<std::string> promoted_event_parameters =
        promoted_event_parameters_opt.value_or(std::set<std::string>{});

    // Reconstruct synthetic_rate_rule_variables, reserved_model_names, observable_rule_variables
    std::set<std::string> reserved_model_names = _reserved_model_names(model);
    std::set<std::string> observable_rule_variables = observable_rule_vars_from_text(model_text);
    std::set<std::string> synthetic_rate_rule_variables;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() &&
            synthetic_state_variables.count(*r.variable) > 0) {
            synthetic_rate_rule_variables.insert(*r.variable);
        }
    }
    for (const auto& v : synthetic_state_variables) {
        if (promoted_event_parameters.count(v) > 0) synthetic_rate_rule_variables.insert(v);
    }
    std::string default_compartment =
        model.compartments.empty() ? std::string{} : model.compartments.begin()->first;

    std::set<std::string> mutable_event_ids;
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && !r.variable->empty()) mutable_event_ids.insert(*r.variable);
    }
    for (const auto& ev : model.events) {
        for (const auto& a : ev.assignments) {
            auto v = _event_assignment(a).first;
            if (!v.empty()) mutable_event_ids.insert(v);
        }
    }

    std::set<std::string> changing_species_ids;
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && !r.variable->empty() &&
            (r.type == "assignment" || r.type == "rate")) {
            changing_species_ids.insert(*r.variable);
        }
    }
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) changing_species_ids.insert(ia.symbol);
    }
    for (const auto& ev : model.events) {
        for (const auto& a : ev.assignments) {
            auto v = _event_assignment(a).first;
            if (!v.empty()) changing_species_ids.insert(v);
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        auto scan = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (!ref.species.empty() && ref.stoichiometry != 0.0) {
                    changing_species_ids.insert(ref.species);
                }
            }
        };
        scan(rxn.reactants);
        scan(rxn.products);
    }

    std::set<std::string> changing_compartments;
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && !r.variable->empty() &&
            (r.type == "assignment" || r.type == "rate")) {
            changing_compartments.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) changing_compartments.insert(standardize_name(ia.symbol));
    }
    for (const auto& ev : model.events) {
        for (const auto& a : ev.assignments) {
            auto v = _event_assignment(a).first;
            if (!v.empty()) changing_compartments.insert(standardize_name(v));
        }
    }

    std::unordered_map<std::string, std::string> initial_assignment_values;
    std::unordered_map<std::string, int> ia_counts;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) {
            initial_assignment_values[ia.symbol] = ia.math;
            ia_counts[ia.symbol] += 1;
        }
    }
    std::set<std::string> duplicate_initial_assignments;
    for (const auto& [sym, cnt] : ia_counts) {
        if (cnt > 1) duplicate_initial_assignments.insert(sym);
    }

    std::unordered_map<std::string, std::optional<double>> ia_cache;
    std::set<std::string> ia_stack;
    std::unordered_map<std::string, std::optional<double>> ar_cache;
    std::set<std::string> ar_stack;

    std::function<std::optional<double>(std::string_view)> resolve_event_parameter;
    resolve_event_parameter = [&](std::string_view id_sv) -> std::optional<double> {
        std::string id(id_sv);
        if (id == "__Avogadro__") return SBML_AVOGADRO_VALUE;
        if (id == "exponentiale") return 2.71828182845904523536;
        if (id == "pi") return 3.14159265358979323846;
        if (duplicate_initial_assignments.count(id) > 0) return std::nullopt;
        if (auto it = initial_assignment_values.find(id); it != initial_assignment_values.end()) {
            if (auto cit = ia_cache.find(id); cit != ia_cache.end()) return cit->second;
            if (ia_stack.count(id) > 0) return std::nullopt;
            ia_stack.insert(id);
            std::string expr = extend_function(it->second, model.function_definitions);
            auto val = fold_numeric(expr, resolve_event_parameter);
            ia_stack.erase(id);
            ia_cache[id] = val;
            return val;
        }
        std::vector<const SBMLRule*> arules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == id && r.type == "assignment") {
                arules.push_back(&r);
            }
        }
        if (!arules.empty()) {
            if (arules.size() != 1) return std::nullopt;
            for (const auto& ev : model.events) {
                for (const auto& a : ev.assignments) {
                    if (a.variable == id) return std::nullopt;
                }
            }
            if (auto cit = ar_cache.find(id); cit != ar_cache.end()) return cit->second;
            if (ar_stack.count(id) > 0) return std::nullopt;
            ar_stack.insert(id);
            std::string expr = extend_function(arules[0]->math, model.function_definitions);
            auto val = fold_numeric(expr, resolve_event_parameter);
            ar_stack.erase(id);
            ar_cache[id] = val;
            return val;
        }
        if (auto pit = model.parameters.find(id); pit != model.parameters.end()) {
            return pit->second.value;
        }
        std::vector<double> ref_vals;
        for (const auto& [_, rxn] : model.reactions) {
            for (const auto& ref : rxn.reactants) {
                if (ref.id == id && ref.stoichiometry_math.empty()) ref_vals.push_back(ref.stoichiometry);
            }
            for (const auto& ref : rxn.products) {
                if (ref.id == id && ref.stoichiometry_math.empty()) ref_vals.push_back(ref.stoichiometry);
            }
        }
        if (ref_vals.size() == 1 && std::isfinite(ref_vals[0])) return ref_vals[0];
        if (auto cit = model.compartments.find(id); cit != model.compartments.end()) {
            return cit->second.size;
        }
        return std::nullopt;
    };

    std::set<std::string> constant_check_stack;
    std::function<bool(std::string_view)> is_compile_time_constant;
    auto resolve_constant_symbol = [&](std::string_view id_sv) -> std::optional<double> {
        std::string id(id_sv);
        auto val = resolve_event_parameter(id);
        if (!val.has_value()) return std::nullopt;
        if ((model.parameters.contains(id) || model.compartments.contains(id)) &&
            !is_compile_time_constant(id)) {
            return std::nullopt;
        }
        return val;
    };

    is_compile_time_constant = [&](std::string_view id_sv) -> bool {
        std::string id(id_sv);
        if (id == "__Avogadro__" || id == "exponentiale" || id == "pi") return true;
        std::string param_id = id;
        std::string std_id = standardize_name(id);
        for (const auto& [cand, _] : model.parameters) {
            if (standardize_name(cand) == std_id) { param_id = cand; break; }
        }
        if (model.parameters.contains(param_id)) {
            std::vector<const SBMLRule*> rules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                    rules.push_back(&r);
                }
            }
            if (!rules.empty()) {
                if (rules.size() != 1 || rules[0]->type != "assignment" ||
                    !resolve_event_parameter(id).has_value()) {
                    return false;
                }
                if (constant_check_stack.count(id) > 0) return false;
                constant_check_stack.insert(id);
                std::string expr = extend_function(rules[0]->math, model.function_definitions);
                bool ok = fold_numeric(expr, resolve_constant_symbol).has_value();
                constant_check_stack.erase(id);
                return ok;
            }
            return mutable_event_ids.count(id) == 0;
        }
        return model.compartments.contains(id) && mutable_event_ids.count(id) == 0;
    };

    auto resolve_static_compartment_volume = [&](std::string_view id_sv) -> std::optional<double> {
        std::string id(id_sv);
        auto cit = model.compartments.find(id);
        if (cit == model.compartments.end() || !cit->second.constant) return std::nullopt;
        if (changing_compartments.count(standardize_name(id)) > 0 ||
            rate_ruled_compartment_ids.count(id) > 0) {
            return std::nullopt;
        }
        double sz = cit->second.size;
        if (!std::isfinite(sz) || sz <= 0.0) return std::nullopt;
        return sz;
    };

    auto resolve_constant = [&](std::string_view id_sv) -> std::optional<double> {
        std::string std_id = standardize_name(id_sv);
        const SBMLSpecies* sp = nullptr;
        for (const auto& [sid, val] : model.species) {
            if (standardize_name(sid) == std_id) { sp = &val; break; }
        }
        if (sp == nullptr) return std::nullopt;
        for (const auto& sid : changing_species_ids) {
            if (standardize_name(sid) == std_id) return std::nullopt;
        }
        auto cit = model.compartments.find(sp->compartment);
        if (!sp->compartment.empty() &&
            (cit == model.compartments.end() ||
             changing_compartments.count(standardize_name(sp->compartment)) > 0)) {
            return std::nullopt;
        }
        double vol = (cit != model.compartments.end()) ? cit->second.size : 1.0;
        if (sp->has_only_substance_units) {
            return sp->initial_amount_set.value_or(false)
                ? sp->initial_amount
                : (sp->initial_concentration * vol);
        }
        if (sp->initial_concentration_set.value_or(false)) return sp->initial_concentration;
        return vol != 0.0 ? std::optional<double>(sp->initial_amount / vol) : std::nullopt;
    };

    std::set<std::string> init_ev_rule_stack, init_ev_ia_stack;
    std::function<std::optional<double>(std::string_view)> resolve_initial_event_value;
    resolve_initial_event_value = [&](std::string_view id_sv) -> std::optional<double> {
        std::string id(id_sv);
        if (id == "__Avogadro__") return SBML_AVOGADRO_VALUE;
        std::string std_id = standardize_name(id);
        std::vector<const SBMLSpeciesReference*> srefs;
        for (const auto& [_, rxn] : model.reactions) {
            for (const auto& ref : rxn.reactants) {
                if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == std_id) srefs.push_back(&ref);
            }
            for (const auto& ref : rxn.products) {
                if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == std_id) srefs.push_back(&ref);
            }
        }
        if (!srefs.empty()) {
            bool has_r = false;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                    has_r = true; break;
                }
            }
            if (srefs.size() != 1 || has_r || !srefs[0]->stoichiometry_math.empty()) {
                return std::nullopt;
            }
            for (const auto& ia : model.initial_assignments) {
                if (!ia.symbol.empty() && standardize_name(ia.symbol) == std_id) {
                    return resolve_event_parameter(id);
                }
            }
            return std::isfinite(srefs[0]->stoichiometry)
                ? std::optional<double>(srefs[0]->stoichiometry) : std::nullopt;
        }
        if (auto pit = model.parameters.find(id); pit != model.parameters.end()) {
            for (const auto& ia : model.initial_assignments) {
                if (standardize_name(ia.symbol) == std_id) return resolve_event_parameter(id);
            }
            std::vector<const SBMLRule*> rules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                    rules.push_back(&r);
                }
            }
            if (rules.size() > 1) return std::nullopt;
            if (!rules.empty() && rules[0]->type == "assignment") {
                if (init_ev_rule_stack.count(std_id) > 0) return std::nullopt;
                init_ev_rule_stack.insert(std_id);
                std::string expr = extend_function(rules[0]->math, model.function_definitions);
                auto val = fold_numeric(expr, resolve_initial_event_value);
                init_ev_rule_stack.erase(std_id);
                return val;
            }
            return pit->second.value;
        }
        if (auto cit = model.compartments.find(id); cit != model.compartments.end()) {
            for (const auto& ia : model.initial_assignments) {
                if (standardize_name(ia.symbol) == std_id) return resolve_event_parameter(id);
            }
            std::vector<const SBMLRule*> rules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                    rules.push_back(&r);
                }
            }
            if (rules.size() > 1) return std::nullopt;
            if (!rules.empty() && rules[0]->type == "assignment") {
                if (init_ev_rule_stack.count(std_id) > 0) return std::nullopt;
                init_ev_rule_stack.insert(std_id);
                std::string expr = extend_function(rules[0]->math, model.function_definitions);
                auto val = fold_numeric(expr, resolve_initial_event_value);
                init_ev_rule_stack.erase(std_id);
                return val;
            }
            return cit->second.size;
        }
        std::string sp_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { sp_id = sid; break; }
        }
        if (sp_id.empty()) return std::nullopt;
        std::vector<const SBMLRule*> sp_rules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                sp_rules.push_back(&r);
            }
        }
        if (sp_rules.size() > 1 || (!sp_rules.empty() && sp_rules[0]->type != "rate")) {
            return std::nullopt;
        }
        if (auto it = initial_assignment_values.find(sp_id); it != initial_assignment_values.end()) {
            if (duplicate_initial_assignments.count(sp_id) > 0 ||
                init_ev_ia_stack.count(sp_id) > 0) {
                return std::nullopt;
            }
            init_ev_ia_stack.insert(sp_id);
            std::string expr = extend_function(it->second, model.function_definitions);
            auto val = fold_numeric(expr, resolve_initial_event_value);
            init_ev_ia_stack.erase(sp_id);
            return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
        }
        const auto& sp = model.species.at(sp_id);
        std::optional<double> vol = 1.0;
        if (model.compartments.contains(sp.compartment)) {
            vol = resolve_initial_event_value(sp.compartment);
        }
        if (!vol.has_value() || !std::isfinite(*vol)) return std::nullopt;
        if (sp.has_only_substance_units) {
            return sp.initial_amount_set.value_or(false)
                ? sp.initial_amount : (sp.initial_concentration * (*vol));
        }
        if (sp.initial_concentration_set.value_or(false)) return sp.initial_concentration;
        return (*vol != 0.0) ? std::optional<double>(sp.initial_amount / (*vol)) : std::nullopt;
    };

    std::set<std::string> ar_native_stack;
    std::function<std::optional<NativeStateTarget>(std::string_view)> resolve_native_state;
    resolve_native_state = [&](std::string_view id_sv) -> std::optional<NativeStateTarget> {
        std::string id(id_sv);
        if (auto sit = model.species.find(id); sit != model.species.end()) {
            const auto& sp = sit->second;
            if (sp.constant) return std::nullopt;
            if (sp.boundary_condition) {
                bool is_rr_sp = false;
                std::string std_id = standardize_name(id);
                for (const auto& r : model.rules) {
                    if (r.type == "rate" && r.variable.has_value() &&
                        standardize_name(*r.variable) == std_id) {
                        is_rr_sp = true; break;
                    }
                }
                if (!is_rr_sp) return std::nullopt;
            }
            auto obs_it = observable_map.find(id);
            if (obs_it == observable_map.end()) return std::nullopt;
            const std::string& base = obs_it->second;
            std::string comp_id = sp.compartment;
            double factor = 1.0;
            std::string volume_obs;
            if (!sp.has_only_substance_units) {
                auto cit = model.compartments.find(comp_id);
                if (cit == model.compartments.end()) return std::nullopt;
                const auto& comp = cit->second;
                std::vector<const SBMLRule*> comp_arules;
                std::string std_cid = standardize_name(comp_id);
                for (const auto& r : model.rules) {
                    if (r.type == "assignment" && r.variable.has_value() &&
                        standardize_name(*r.variable) == std_cid) {
                        comp_arules.push_back(&r);
                    }
                }
                bool comp_ev_assigned = false;
                for (const auto& ev : model.events) {
                    for (const auto& a : ev.assignments) {
                        if (!a.variable.empty() && standardize_name(a.variable) == std_cid) {
                            comp_ev_assigned = true; break;
                        }
                    }
                    if (comp_ev_assigned) break;
                }
                bool comp_reads_ev_target = false;
                if (comp_arules.size() == 1) {
                    std::set<std::string> ev_t_std;
                    for (const auto& ev : model.events) {
                        for (const auto& a : ev.assignments) {
                            ev_t_std.insert(standardize_name(_event_assignment(a).first));
                        }
                    }
                    std::string exp_m = extend_function(comp_arules[0]->math, model.function_definitions);
                    for (const auto& tok : expr_identifiers(exp_m)) {
                        if (ev_t_std.count(standardize_name(tok)) > 0) {
                            comp_reads_ev_target = true; break;
                        }
                    }
                }
                if (comp.spatial_dimensions == 0) {
                    factor = 1.0;
                } else if (rate_ruled_compartment_ids.count(comp_id) > 0) {
                    volume_obs = _synthetic_amount_observable_name(comp_id, reserved_model_names);
                } else if (comp_arules.size() == 1 && !comp_ev_assigned && !comp_reads_ev_target) {
                    volume_obs = standardize_name(comp_id) + "()";
                } else if (comp.constant) {
                    if (!std::isfinite(comp.size) || comp.size <= 0.0) return std::nullopt;
                    factor = comp.size;
                } else {
                    return std::nullopt;
                }
            }
            std::string amt_cand = base + "_amt";
            std::string sp_obs = (reserved_model_names.count(amt_cand) == 0 &&
                                  emitted_species_observables.count(amt_cand) > 0)
                ? amt_cand : base;
            return NativeStateTarget{sp_obs, factor, comp_id, volume_obs};
        }
        if (synthetic_state_variables.count(id) == 0) {
            std::vector<std::string> aliases;
            std::string std_id = standardize_name(id);
            for (const auto& v : synthetic_state_variables) {
                if (standardize_name(v) == std_id) aliases.push_back(v);
            }
            if (aliases.size() == 1) return resolve_native_state(aliases[0]);
        }
        if (synthetic_state_variables.count(id) > 0) {
            bool param_state = synthetic_rate_rule_variables.count(id) > 0 &&
                               rate_ruled_compartment_ids.count(id) == 0 &&
                               model.parameters.contains(id);
            bool comp_state = rate_ruled_compartment_ids.count(id) > 0;
            if (!default_compartment.empty() &&
                promoted_event_parameters.count(id) == 0 &&
                !param_state && !comp_state) {
                auto cit = model.compartments.find(default_compartment);
                if (cit == model.compartments.end() || !cit->second.constant ||
                    !std::isfinite(cit->second.size) ||
                    std::abs(cit->second.size - 1.0) > 1e-12) {
                    return std::nullopt;
                }
            }
            return NativeStateTarget{
                _synthetic_amount_observable_name(id, reserved_model_names), 1.0, "", ""};
        }
        std::vector<const SBMLRule*> arules;
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.type == "assignment" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id) {
                arules.push_back(&r);
            }
        }
        bool ev_assigned = false;
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) {
                if (standardize_name(a.variable) == std_id) { ev_assigned = true; break; }
            }
            if (ev_assigned) break;
        }
        if (arules.size() == 1 && ar_native_stack.count(id) == 0 && !ev_assigned) {
            ar_native_stack.insert(id);
            std::string expr = trim_str(extend_function(arules[0]->math, model.function_definitions));
            std::optional<NativeStateTarget> res;
            if (is_plain_ident(expr)) res = resolve_native_state(expr);
            ar_native_stack.erase(id);
            if (res.has_value()) return res;
        }
        return std::nullopt;
    };

    std::set<std::string> event_targets_all;
    for (const auto& ev : model.events) {
        for (const auto& a : ev.assignments) {
            event_targets_all.insert(standardize_name(_event_assignment(a).first));
        }
    }
    std::set<std::string> event_species_ref_targets;
    for (const auto& [_, rxn] : model.reactions) {
        auto scan = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (ref.id.has_value() && !ref.id->empty() &&
                    event_targets_all.count(standardize_name(*ref.id)) > 0 &&
                    ref.stoichiometry_math.empty()) {
                    event_species_ref_targets.insert(*ref.id);
                }
            }
        };
        scan(rxn.reactants);
        scan(rxn.products);
    }

    auto resolve_native_parameter = [&](std::string_view id_sv) -> std::optional<std::string> {
        std::string id(id_sv);
        auto pit = model.parameters.find(id);
        if (pit == model.parameters.end() || pit->second.constant) return std::nullopt;
        if (event_species_ref_targets.count(id) > 0) return std::nullopt;
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                return std::nullopt;
            }
        }
        return std_id;
    };

    // Rate/Trajectory resolvers matching writer.py:13797-16775
    auto resolve_affine_event_rate = [&](std::string_view id_sv,
                                         const SBMLEvent* event_ctx,
                                         bool ignore_simultaneous = false)
        -> std::optional<std::pair<double, double>> {
        auto controls_before = [&](const SBMLEvent& cand) -> bool {
            if (event_ctx != nullptr && &cand == event_ctx) return false;
            if (event_ctx != nullptr && same_sbml_event_content(cand, *event_ctx)) {
                return false;
            }
            if (ignore_simultaneous && event_ctx != nullptr &&
                trim_str(cand.trigger) == trim_str(event_ctx->trigger) &&
                trim_str(cand.delay.value_or("")) == trim_str(event_ctx->delay.value_or(""))) {
                return false;
            }
            return true;
        };
        std::function<bool(std::string_view, std::set<std::string>&)> has_prior_dep =
            [&](std::string_view sym, std::set<std::string>& stack) -> bool {
            std::string norm = standardize_name(sym);
            for (const auto& cand : model.events) {
                if (!controls_before(cand)) continue;
                for (const auto& a : cand.assignments) {
                    if (standardize_name(a.variable) == norm) return true;
                }
            }
            if (stack.count(norm) > 0) return true;
            std::vector<const SBMLRule*> rules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == norm) {
                    rules.push_back(&r);
                }
            }
            if (rules.empty()) return false;
            if (rules.size() != 1 || rules[0]->type != "assignment") return true;
            std::string expr = extend_function(rules[0]->math, model.function_definitions);
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return true;
            stack.insert(norm);
            bool ctrl = false;
            for (const auto& dep : collect_symbols(parsed)) {
                if (has_prior_dep(dep, stack)) { ctrl = true; break; }
            }
            stack.erase(norm);
            return ctrl;
        };

        std::string identifier(id_sv);
        std::string std_id = standardize_name(identifier);
        std::string param_id = identifier;
        for (const auto& [cand, _] : model.parameters) {
            if (standardize_name(cand) == std_id) { param_id = cand; break; }
        }
        auto pit = model.parameters.find(param_id);
        if (pit != model.parameters.end()) identifier = param_id;
        else {
            std::string comp_id;
            for (const auto& [cid, _] : model.compartments) {
                if (standardize_name(cid) == std_id) { comp_id = cid; break; }
            }
            if (!comp_id.empty()) {
                for (const auto& ia : model.initial_assignments) {
                    if (ia.symbol == comp_id) return std::nullopt;
                }
                for (const auto& ev : model.events) {
                    if (!controls_before(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (a.variable == comp_id) return std::nullopt;
                    }
                }
                std::vector<const SBMLRule*> rrules;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                        rrules.push_back(&r);
                    }
                }
                if (rrules.size() != 1 || rrules[0]->type != "rate") return std::nullopt;
                std::string deriv = extend_function(rrules[0]->math, model.function_definitions);
                double init_sz = model.compartments.at(comp_id).size;
                auto slope = fold_numeric(deriv, [&](std::string_view sym) -> std::optional<double> {
                    return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
                });
                if (!slope.has_value() || !std::isfinite(init_sz) || !std::isfinite(*slope)) {
                    return std::nullopt;
                }
                return std::make_pair(init_sz, *slope);
            }
            std::vector<const SBMLSpeciesReference*> srefs;
            for (const auto& [_, rxn] : model.reactions) {
                for (const auto& ref : rxn.reactants) {
                    if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == std_id &&
                        ref.variable_stoichiometry) {
                        srefs.push_back(&ref);
                    }
                }
                for (const auto& ref : rxn.products) {
                    if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == std_id &&
                        ref.variable_stoichiometry) {
                        srefs.push_back(&ref);
                    }
                }
            }
            if (srefs.size() == 1) {
                for (const auto& ia : model.initial_assignments) {
                    if (ia.symbol == identifier) return std::nullopt;
                }
                for (const auto& ev : model.events) {
                    if (!controls_before(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (a.variable == identifier) return std::nullopt;
                    }
                }
                std::vector<const SBMLRule*> rules;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && standardize_name(*r.variable) == std_id) {
                        rules.push_back(&r);
                    }
                }
                if (rules.size() != 1 || rules[0]->type != "rate") return std::nullopt;
                std::string deriv = extend_function(rules[0]->math, model.function_definitions);
                auto slope = fold_numeric(deriv, [&](std::string_view sym) -> std::optional<double> {
                    return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
                });
                double init_s = srefs[0]->stoichiometry;
                if (!slope.has_value() || !std::isfinite(init_s) || !std::isfinite(*slope)) {
                    return std::nullopt;
                }
                return std::make_pair(init_s, *slope);
            }
            std::string sp_id;
            for (const auto& [sid, _] : model.species) {
                if (standardize_name(sid) == std_id) { sp_id = sid; break; }
            }
            if (sp_id.empty()) return std::nullopt;
            const auto& sp = model.species.at(sp_id);
            if (ignore_simultaneous) {
                if (auto it = model.event_affine_source_trajectory.find(sp_id);
                    it != model.event_affine_source_trajectory.end()) {
                    return it->second;
                }
            }
            std::vector<const SBMLRule*> rrules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && *r.variable == sp_id && r.type == "rate") {
                    rrules.push_back(&r);
                }
            }
            if (rrules.size() == 1) {
                for (const auto& ia : model.initial_assignments) {
                    if (ia.symbol == sp_id) return std::nullopt;
                }
                for (const auto& ev : model.events) {
                    if (!controls_before(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (a.variable == sp_id) return std::nullopt;
                    }
                }
                auto cit = model.compartments.find(sp.compartment);
                double vol = (cit != model.compartments.end()) ? cit->second.size : 1.0;
                std::optional<double> init_v;
                if (sp.has_only_substance_units) {
                    init_v = sp.initial_amount_set.value_or(false)
                        ? sp.initial_amount : (sp.initial_concentration * vol);
                } else if (sp.initial_concentration_set.value_or(false)) {
                    init_v = sp.initial_concentration;
                } else if (vol != 0.0) {
                    init_v = sp.initial_amount / vol;
                }
                std::string deriv = extend_function(rrules[0]->math, model.function_definitions);
                auto slope = fold_numeric(deriv, [&](std::string_view sym) -> std::optional<double> {
                    return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
                });
                if (!init_v.has_value() || !slope.has_value() || !std::isfinite(*slope)) {
                    return std::nullopt;
                }
                return std::make_pair(*init_v, *slope);
            }
            if (sp.constant || sp.boundary_condition) {
                for (const auto& ev : model.events) {
                    if (!controls_before(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (a.variable == sp_id) return std::nullopt;
                    }
                }
                auto cit = model.compartments.find(sp.compartment);
                if (!sp.compartment.empty()) {
                    if (cit == model.compartments.end() || !cit->second.constant) return std::nullopt;
                    for (const auto& r : model.rules) {
                        if (r.variable.has_value() && *r.variable == sp.compartment) return std::nullopt;
                    }
                    for (const auto& ev : model.events) {
                        if (!controls_before(ev)) continue;
                        for (const auto& a : ev.assignments) {
                            if (a.variable == sp.compartment) return std::nullopt;
                        }
                    }
                }
                auto iv = resolve_initial_event_value(sp_id);
                if (iv.has_value()) return std::make_pair(*iv, 0.0);
                auto cv = resolve_constant(sp_id);
                return cv.has_value() ? std::optional<std::pair<double, double>>({*cv, 0.0}) : std::nullopt;
            }
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && *r.variable == sp_id) return std::nullopt;
            }
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol == sp_id) return std::nullopt;
            }
            for (const auto& ev : model.events) {
                if (!controls_before(ev)) continue;
                for (const auto& a : ev.assignments) {
                    if (a.variable == sp_id) return std::nullopt;
                }
            }
            auto init_v = resolve_initial_event_value(sp_id);
            if (!init_v.has_value() || !std::isfinite(*init_v)) return std::nullopt;
            std::string cf_id = (sp.conversion_factor.has_value() && !sp.conversion_factor->empty())
                ? *sp.conversion_factor : model.conversion_factor.value_or("");
            double cf = 1.0;
            if (!cf_id.empty()) {
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && *r.variable == cf_id) return std::nullopt;
                }
                auto rf = resolve_event_parameter(cf_id);
                if (!rf.has_value() || !std::isfinite(*rf)) return std::nullopt;
                cf = *rf;
            }
            double net_amount_rate = 0.0;
            bool affecting_rxn = false;
            for (const auto& [_, rxn] : model.reactions) {
                bool has_sp = false;
                for (const auto& ref : rxn.reactants) if (ref.species == sp_id) has_sp = true;
                for (const auto& ref : rxn.products) if (ref.species == sp_id) has_sp = true;
                if (!has_sp) continue;
                affecting_rxn = true;
                if (rxn.fast) {
                    std::string law = rxn.kinetic_law.has_value() ? rxn.kinetic_law->math : "";
                    std::string trim_law = trim_str(law);
                    if (!trim_law.empty()) {
                        auto p = parse_math_expr(replace_caret_with_pow(trim_law));
                        if (!p) return std::nullopt;
                        for (const auto& sym : collect_symbols(p)) {
                            std::set<std::string> st;
                            if (has_prior_dep(sym, st)) return std::nullopt;
                        }
                    }
                    auto flux = fold_numeric(trim_law.empty() ? "0" : law,
                        [&](std::string_view sym) -> std::optional<double> {
                            if (standardize_name(sym) == std_id) return resolve_initial_event_value(sp_id);
                            return resolve_event_parameter(sym);
                        });
                    if (!flux.has_value() || *flux != 0.0) return std::nullopt;
                    continue;
                }
                if (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) return std::nullopt;
                double net_coeff = 0.0;
                auto accum_refs = [&](double sgn, const std::vector<SBMLSpeciesReference>& refs) -> bool {
                    for (const auto& ref : refs) {
                        if (ref.species != sp_id) continue;
                        double coeff = ref.stoichiometry;
                        if (ref.variable_stoichiometry) {
                            std::string cexpr = trim_str(ref.stoichiometry_math);
                            if (cexpr.empty() && ref.id.has_value() && !ref.id->empty()) {
                                bool in_rt = false;
                                std::string rstd = standardize_name(*ref.id);
                                for (const auto& r : model.rules) {
                                    if (r.variable.has_value() && standardize_name(*r.variable) == rstd &&
                                        (r.type == "assignment" || r.type == "rate")) {
                                        in_rt = true; break;
                                    }
                                }
                                if (in_rt || mutable_event_ids.count(*ref.id) > 0) cexpr = *ref.id;
                            }
                            if (!ref.id.has_value() || ref.id->empty() || cexpr.empty()) return false;
                            cexpr = extend_function(cexpr, model.function_definitions);
                            auto fc = fold_numeric(cexpr, [&](std::string_view sym) -> std::optional<double> {
                                std::set<std::string> st;
                                if (has_prior_dep(sym, st)) return std::nullopt;
                                return resolve_event_parameter(sym);
                            });
                            if (!fc.has_value() || !std::isfinite(*fc)) return false;
                            coeff = *fc;
                        }
                        net_coeff += sgn * coeff;
                    }
                    return true;
                };
                if (!accum_refs(-1.0, rxn.reactants) || !accum_refs(1.0, rxn.products)) {
                    return std::nullopt;
                }
                if (net_coeff == 0.0) continue;
                std::string rate_expr = rxn.kinetic_law.has_value()
                    ? trim_str(rxn.kinetic_law->math) : std::string{};
                if (rate_expr.empty()) return std::nullopt;
                rate_expr = extend_function(rate_expr, model.function_definitions);
                std::unordered_map<std::string, double> loc_vals;
                if (rxn.kinetic_law.has_value()) {
                    for (const auto& lp : rxn.kinetic_law->local_parameters) {
                        if (!lp.id.empty()) loc_vals[lp.id] = lp.value;
                    }
                }
                auto flux = fold_numeric(rate_expr, [&](std::string_view id_s) -> std::optional<double> {
                    std::string s(id_s);
                    if (auto lit = loc_vals.find(s); lit != loc_vals.end()) return lit->second;
                    if (is_compile_time_constant(s)) {
                        if (auto pv = resolve_event_parameter(s); pv.has_value()) return pv;
                    }
                    return resolve_constant(s);
                });
                if (!flux.has_value() || !std::isfinite(*flux)) return std::nullopt;
                net_amount_rate += net_coeff * cf * (*flux);
            }
            if (!affecting_rxn) return std::nullopt;
            if (!sp.has_only_substance_units) {
                auto cit = model.compartments.find(sp.compartment);
                if (cit == model.compartments.end() || !cit->second.constant || cit->second.size == 0.0) {
                    return std::nullopt;
                }
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && *r.variable == sp.compartment) return std::nullopt;
                }
                for (const auto& ia : model.initial_assignments) {
                    if (ia.symbol == sp.compartment) return std::nullopt;
                }
                for (const auto& ev : model.events) {
                    if (!controls_before(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (a.variable == sp.compartment) return std::nullopt;
                    }
                }
                net_amount_rate /= cit->second.size;
            }
            if (!std::isfinite(net_amount_rate)) return std::nullopt;
            return std::make_pair(*init_v, net_amount_rate);
        }
        for (const auto& ia : model.initial_assignments) {
            if (standardize_name(ia.symbol) == std_id) return std::nullopt;
        }
        for (const auto& ev : model.events) {
            if (!controls_before(ev)) continue;
            for (const auto& a : ev.assignments) {
                if (standardize_name(a.variable) == std_id) return std::nullopt;
            }
        }
        std::vector<const SBMLRule*> rules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && standardize_name(*r.variable) == std_id) rules.push_back(&r);
        }
        if (rules.size() != 1 || rules[0]->type != "rate") return std::nullopt;
        std::string deriv = extend_function(rules[0]->math, model.function_definitions);
        auto slope = fold_numeric(deriv, [&](std::string_view sym) -> std::optional<double> {
            return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
        });
        double init_p = pit->second.value;
        if (!slope.has_value() || !std::isfinite(init_p)) return std::nullopt;
        return std::make_pair(init_p, *slope);
    };

    auto resolve_exponential_event_rate = [&](std::string_view id_sv,
                                              const SBMLEvent* event_ctx)
        -> std::optional<std::pair<double, double>> {
        std::string identifier(id_sv);
        std::string std_id = standardize_name(identifier);
        std::string param_id = identifier;
        for (const auto& [cand, _] : model.parameters) {
            if (standardize_name(cand) == std_id) { param_id = cand; break; }
        }
        if (auto pit = model.parameters.find(param_id); pit != model.parameters.end()) {
            identifier = param_id;
            std::vector<const SBMLRule*> rules;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && *r.variable == identifier) rules.push_back(&r);
            }
            if (rules.size() != 1 || rules[0]->type != "rate") return std::nullopt;
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol == identifier) return std::nullopt;
            }
            for (const auto& ev : model.events) {
                if (event_ctx != nullptr && same_sbml_event_content(ev, *event_ctx)) continue;
                for (const auto& a : ev.assignments) {
                    if (a.variable == identifier) return std::nullopt;
                }
            }
            double init_v = pit->second.value;
            if (!std::isfinite(init_v)) return std::nullopt;
            std::string deriv = extend_function(rules[0]->math, model.function_definitions);
            auto resolve_imm = [&](std::string_view sym) -> std::optional<double> {
                std::string s(sym);
                std::vector<const SBMLRule*> sr;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && *r.variable == s) sr.push_back(&r);
                }
                if (!is_compile_time_constant(s) ||
                    (!sr.empty() && !(sr.size() == 1 && sr[0]->type == "assignment" &&
                                      resolve_event_parameter(s).has_value()))) {
                    return std::nullopt;
                }
                return resolve_event_parameter(s);
            };
            std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> ppoly =
                [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
                if (!n) return std::nullopt;
                if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                    return std::make_pair(num->value, 0.0);
                }
                if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                    if (standardize_name(sym->name) == std_id) return std::make_pair(0.0, 1.0);
                    auto v = resolve_imm(sym->name);
                    return v.has_value() ? std::optional<std::pair<double, double>>({*v, 0.0}) : std::nullopt;
                }
                if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                    if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                    auto v = ppoly(un->operand);
                    if (!v.has_value()) return std::nullopt;
                    double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                    return std::make_pair(s * v->first, s * v->second);
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                    auto l = ppoly(bin->left);
                    auto r = ppoly(bin->right);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    if (bin->op == BinOpKind::Add) return std::make_pair(l->first + r->first, l->second + r->second);
                    if (bin->op == BinOpKind::Sub) return std::make_pair(l->first - r->first, l->second - r->second);
                    if (bin->op == BinOpKind::Mul) {
                        if (l->second != 0.0 && r->second != 0.0) return std::nullopt;
                        return std::make_pair(l->first * r->first,
                                              l->first * r->second + l->second * r->first);
                    }
                    if (bin->op == BinOpKind::Div && r->second == 0.0) {
                        if (r->first == 0.0) return std::nullopt;
                        return std::make_pair(l->first / r->first, l->second / r->first);
                    }
                    if (bin->op == BinOpKind::Pow && r->second == 0.0) {
                        if (r->first == 0.0) return std::make_pair(1.0, 0.0);
                        if (r->first == 1.0) return l;
                    }
                    return std::nullopt;
                }
                if (const auto* call = std::get_if<CallExpr>(&n->node)) {
                    for (const auto& a : call->args) {
                        auto av = ppoly(a);
                        if (!av.has_value() || av->second != 0.0) return std::nullopt;
                    }
                }
                auto folded = fold_numeric(unparse_py(n), resolve_imm);
                if (!folded.has_value() || !std::isfinite(*folded)) return std::nullopt;
                return std::make_pair(*folded, 0.0);
            };
            auto parsed = parse_math_expr(replace_caret_with_pow(deriv));
            if (!parsed) return std::nullopt;
            auto coeffs = ppoly(parsed);
            if (!coeffs.has_value() || coeffs->first != 0.0 || !std::isfinite(coeffs->second)) {
                return std::nullopt;
            }
            return std::make_pair(init_v, coeffs->second);
        }

        std::string sp_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { sp_id = sid; break; }
        }
        if (sp_id.empty()) return std::nullopt;
        const auto& sp = model.species.at(sp_id);
        if (sp.constant || sp.boundary_condition) return std::nullopt;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == sp_id) return std::nullopt;
        }
        for (const auto& ia : model.initial_assignments) {
            if (ia.symbol == sp_id) return std::nullopt;
        }
        for (const auto& ev : model.events) {
            if (event_ctx != nullptr && same_sbml_event_content(ev, *event_ctx)) continue;
            for (const auto& a : ev.assignments) {
                if (a.variable == sp_id) return std::nullopt;
            }
        }
        auto init_v = resolve_initial_event_value(sp_id);
        if (!init_v.has_value() || !std::isfinite(*init_v)) return std::nullopt;
        auto resolve_imm = [&](std::string_view sym) -> std::optional<double> {
            std::string s(sym);
            if (is_compile_time_constant(s)) {
                std::vector<const SBMLRule*> sr;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && *r.variable == s) sr.push_back(&r);
                }
                if (!sr.empty() && !(sr.size() == 1 && sr[0]->type == "assignment" &&
                                     resolve_event_parameter(s).has_value())) {
                    return std::nullopt;
                }
                if (auto v = resolve_event_parameter(s); v.has_value()) return v;
            }
            return resolve_constant(s);
        };
        std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> poly =
            [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
            if (!n) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&n->node)) return std::make_pair(num->value, 0.0);
            if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                if (standardize_name(sym->name) == std_id) return std::make_pair(0.0, 1.0);
                auto v = resolve_imm(sym->name);
                return v.has_value() ? std::optional<std::pair<double, double>>({*v, 0.0}) : std::nullopt;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = poly(un->operand);
                if (!v.has_value()) return std::nullopt;
                double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                return std::make_pair(s * v->first, s * v->second);
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = poly(bin->left);
                auto r = poly(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add) return std::make_pair(l->first + r->first, l->second + r->second);
                if (bin->op == BinOpKind::Sub) return std::make_pair(l->first - r->first, l->second - r->second);
                if (bin->op == BinOpKind::Mul) {
                    if (l->second != 0.0 && r->second != 0.0) return std::nullopt;
                    return std::make_pair(l->first * r->first,
                                          l->first * r->second + l->second * r->first);
                }
                if (bin->op == BinOpKind::Div && r->second == 0.0) {
                    if (r->first == 0.0) return std::nullopt;
                    return std::make_pair(l->first / r->first, l->second / r->first);
                }
                if (bin->op == BinOpKind::Pow && r->second == 0.0) {
                    if (r->first == 0.0) return std::make_pair(1.0, 0.0);
                    if (r->first == 1.0) return l;
                }
                return std::nullopt;
            }
            if (const auto* call = std::get_if<CallExpr>(&n->node)) {
                for (const auto& a : call->args) {
                    auto av = poly(a);
                    if (!av.has_value() || av->second != 0.0) return std::nullopt;
                }
            }
            auto folded = fold_numeric(unparse_py(n), resolve_imm);
            if (!folded.has_value() || !std::isfinite(*folded)) return std::nullopt;
            return std::make_pair(*folded, 0.0);
        };

        double exponent = 0.0;
        bool found = false;
        std::set<std::string> overridden_locals;
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) overridden_locals.insert(a.variable);
        }
        for (const auto& [_, rxn] : model.reactions) {
            bool has_sp = false;
            for (const auto& ref : rxn.reactants) if (ref.species == sp_id) has_sp = true;
            for (const auto& ref : rxn.products) if (ref.species == sp_id) has_sp = true;
            if (!has_sp) continue;
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) ||
                (model.conversion_factor.has_value() && !model.conversion_factor->empty()) ||
                (sp.conversion_factor.has_value() && !sp.conversion_factor->empty())) {
                return std::nullopt;
            }
            double net_coeff = 0.0;
            for (const auto& ref : rxn.reactants) {
                if (ref.species == sp_id) {
                    if (ref.variable_stoichiometry) return std::nullopt;
                    net_coeff -= ref.stoichiometry;
                }
            }
            for (const auto& ref : rxn.products) {
                if (ref.species == sp_id) {
                    if (ref.variable_stoichiometry) return std::nullopt;
                    net_coeff += ref.stoichiometry;
                }
            }
            if (net_coeff == 0.0) continue;
            std::string expr = rxn.kinetic_law.has_value() ? trim_str(rxn.kinetic_law->math) : "";
            if (expr.empty()) return std::nullopt;
            expr = extend_function(expr, model.function_definitions);
            if (rxn.kinetic_law.has_value()) {
                for (const auto& lp : rxn.kinetic_law->local_parameters) {
                    if (lp.id.empty() || !std::isfinite(lp.value)) return std::nullopt;
                    if (overridden_locals.count(lp.id) > 0) continue;
                    expr = replace_word(expr, lp.id, repr_double_py(lp.value));
                }
            }
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return std::nullopt;
            auto coeffs = poly(parsed);
            if (!coeffs.has_value() || coeffs->first != 0.0) return std::nullopt;
            exponent += net_coeff * coeffs->second;
            found = true;
        }
        if (!found) return std::nullopt;
        if (!sp.has_only_substance_units) {
            auto cit = model.compartments.find(sp.compartment);
            if (cit == model.compartments.end() || !cit->second.constant || cit->second.size == 0.0) {
                return std::nullopt;
            }
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && *r.variable == sp.compartment) return std::nullopt;
            }
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol == sp.compartment) return std::nullopt;
            }
            for (const auto& ev : model.events) {
                for (const auto& a : ev.assignments) {
                    if (a.variable == sp.compartment) return std::nullopt;
                }
            }
            exponent /= cit->second.size;
        }
        if (!std::isfinite(exponent)) return std::nullopt;
        return std::make_pair(*init_v, exponent);
    };

    auto resolve_first_order_cycle_event_system =
        [&]() -> std::optional<std::pair<std::array<std::string, 3>, std::array<double, 3>>> {
        if (model.species.size() != 3 || model.reactions.size() != 3 ||
            model.events.size() != 1 || !model.rules.empty() ||
            !model.initial_assignments.empty() ||
            (model.conversion_factor.has_value() && !model.conversion_factor->empty()) ||
            model.compartments.size() != 1) {
            return std::nullopt;
        }
        std::string comp_id = model.compartments.begin()->first;
        const auto& comp = model.compartments.begin()->second;
        if (!comp.constant || !std::isfinite(comp.size) || comp.size <= 0.0) return std::nullopt;
        std::set<std::string> dynamic_ids;
        std::unordered_map<std::string, std::string> sp_by_name;
        for (const auto& [sid, sp] : model.species) {
            if (sp.constant || sp.boundary_condition || sp.has_only_substance_units ||
                (sp.conversion_factor.has_value() && !sp.conversion_factor->empty()) ||
                sp.compartment != comp_id) {
                return std::nullopt;
            }
            dynamic_ids.insert(sid);
            sp_by_name[standardize_name(sid)] = sid;
        }
        std::unordered_map<std::string, std::string> outgoing;
        std::unordered_map<std::string, double> rates_by_src;
        for (const auto& [_, rxn] : model.reactions) {
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) ||
                rxn.reversible ||
                !rxn.modifiers.empty() || rxn.reactants.size() != 1 || rxn.products.size() != 1) {
                return std::nullopt;
            }
            const auto& r0 = rxn.reactants[0];
            const auto& p0 = rxn.products[0];
            if (r0.variable_stoichiometry || p0.variable_stoichiometry ||
                r0.stoichiometry != 1.0 || p0.stoichiometry != 1.0 ||
                dynamic_ids.count(r0.species) == 0 || dynamic_ids.count(p0.species) == 0 ||
                r0.species == p0.species || outgoing.count(r0.species) > 0) {
                return std::nullopt;
            }
            std::string expr = rxn.kinetic_law.has_value() ? trim_str(rxn.kinetic_law->math) : "";
            if (expr.empty()) return std::nullopt;
            expr = extend_function(expr, model.function_definitions);
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return std::nullopt;
            std::unordered_map<std::string, double> loc_vals;
            if (rxn.kinetic_law.has_value()) {
                for (const auto& lp : rxn.kinetic_law->local_parameters) {
                    if (lp.id.empty() || !std::isfinite(lp.value)) return std::nullopt;
                    loc_vals[standardize_name(lp.id)] = lp.value;
                }
            }
            std::string r_std = standardize_name(r0.species);
            std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> af =
                [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
                if (!n) return std::nullopt;
                if (const auto* num = std::get_if<NumberExpr>(&n->node)) return std::make_pair(0.0, num->value);
                if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                    std::string nm = standardize_name(sym->name);
                    if (nm == r_std) return std::make_pair(1.0, 0.0);
                    if (sp_by_name.count(nm) > 0) return std::nullopt;
                    if (auto lit = loc_vals.find(nm); lit != loc_vals.end()) return std::make_pair(0.0, lit->second);
                    if (!is_compile_time_constant(sym->name)) return std::nullopt;
                    auto v = resolve_event_parameter(sym->name);
                    return v.has_value() ? std::optional<std::pair<double, double>>({0.0, *v}) : std::nullopt;
                }
                if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                    if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                    auto v = af(un->operand);
                    if (!v.has_value()) return std::nullopt;
                    double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                    return std::make_pair(s * v->first, s * v->second);
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                    auto l = af(bin->left), r = af(bin->right);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    if (bin->op == BinOpKind::Add) return std::make_pair(l->first + r->first, l->second + r->second);
                    if (bin->op == BinOpKind::Sub) return std::make_pair(l->first - r->first, l->second - r->second);
                    if (bin->op == BinOpKind::Mul) {
                        if (l->first != 0.0 && r->first != 0.0) return std::nullopt;
                        return std::make_pair(l->first * r->second + l->second * r->first,
                                              l->second * r->second);
                    }
                    if (bin->op == BinOpKind::Div && r->first == 0.0) {
                        if (r->second == 0.0) return std::nullopt;
                        return std::make_pair(l->first / r->second, l->second / r->second);
                    }
                    if (bin->op == BinOpKind::Pow && r->first == 0.0) {
                        if (r->second == 0.0) return std::make_pair(0.0, 1.0);
                        if (r->second == 1.0) return l;
                    }
                }
                return std::nullopt;
            };
            auto coeffs = af(parsed);
            if (!coeffs.has_value() || std::abs(coeffs->second) > 1e-14 ||
                !std::isfinite(coeffs->first) || coeffs->first <= 0.0) {
                return std::nullopt;
            }
            outgoing[r0.species] = p0.species;
            rates_by_src[r0.species] = coeffs->first / comp.size;
        }
        if (outgoing.size() != dynamic_ids.size()) return std::nullopt;
        std::set<std::string> targets;
        for (const auto& [_, dst] : outgoing) targets.insert(dst);
        if (targets != dynamic_ids) return std::nullopt;
        std::string start = *std::min_element(dynamic_ids.begin(), dynamic_ids.end(),
                                              [](const std::string& a, const std::string& b) {
                                                  return standardize_name(a) < standardize_name(b);
                                              });
        std::string second = outgoing.at(start);
        std::string third = outgoing.at(second);
        if (outgoing.at(third) != start) return std::nullopt;
        std::array<std::string, 3> oids{start, second, third};
        std::array<double, 3> orates{
            rates_by_src.at(start), rates_by_src.at(second), rates_by_src.at(third)};
        for (double r : orates) if (!std::isfinite(r) || r <= 0.0) return std::nullopt;
        return std::make_pair(oids, orates);
    };

    auto resolve_first_order_transfer_event_system =
        [&]() -> std::optional<std::tuple<std::string, std::string, double>> {
        if (model.species.size() != 2 || model.reactions.size() != 1 ||
            model.events.size() != 2 || !model.rules.empty() ||
            !model.initial_assignments.empty() ||
            (model.conversion_factor.has_value() && !model.conversion_factor->empty()) ||
            model.compartments.size() != 1) {
            return std::nullopt;
        }
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) {
                if (!model.species.contains(a.variable)) return std::nullopt;
            }
        }
        std::string comp_id = model.compartments.begin()->first;
        const auto& comp = model.compartments.begin()->second;
        if (!comp.constant || !std::isfinite(comp.size) || comp.size <= 0.0) return std::nullopt;
        for (const auto& [_, sp] : model.species) {
            if (sp.constant || sp.boundary_condition || sp.has_only_substance_units ||
                (sp.conversion_factor.has_value() && !sp.conversion_factor->empty()) ||
                sp.compartment != comp_id) {
                return std::nullopt;
            }
        }
        const auto& rxn = model.reactions.begin()->second;
        if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) ||
            rxn.reversible ||
            !rxn.modifiers.empty() || rxn.reactants.size() != 1 || rxn.products.size() != 1) {
            return std::nullopt;
        }
        const auto& r0 = rxn.reactants[0];
        const auto& p0 = rxn.products[0];
        if (r0.variable_stoichiometry || p0.variable_stoichiometry ||
            r0.stoichiometry != 1.0 || p0.stoichiometry != 1.0 ||
            r0.species == p0.species ||
            !model.species.contains(r0.species) || !model.species.contains(p0.species)) {
            return std::nullopt;
        }
        std::string expr = rxn.kinetic_law.has_value() ? trim_str(rxn.kinetic_law->math) : "";
        if (expr.empty()) return std::nullopt;
        expr = extend_function(expr, model.function_definitions);
        auto parsed = parse_math_expr(replace_caret_with_pow(expr));
        if (!parsed) return std::nullopt;
        std::unordered_map<std::string, double> loc_vals;
        if (rxn.kinetic_law.has_value()) {
            for (const auto& lp : rxn.kinetic_law->local_parameters) {
                if (lp.id.empty() || !std::isfinite(lp.value)) return std::nullopt;
                loc_vals[standardize_name(lp.id)] = lp.value;
            }
        }
        std::string r_std = standardize_name(r0.species);
        std::string p_std = standardize_name(p0.species);
        std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> af =
            [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
            if (!n) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&n->node)) return std::make_pair(0.0, num->value);
            if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                std::string nm = standardize_name(sym->name);
                if (nm == r_std) return std::make_pair(1.0, 0.0);
                if (nm == p_std) return std::nullopt;
                if (auto lit = loc_vals.find(nm); lit != loc_vals.end()) return std::make_pair(0.0, lit->second);
                if (!is_compile_time_constant(sym->name)) return std::nullopt;
                auto v = resolve_event_parameter(sym->name);
                return v.has_value() ? std::optional<std::pair<double, double>>({0.0, *v}) : std::nullopt;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = af(un->operand);
                if (!v.has_value()) return std::nullopt;
                double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                return std::make_pair(s * v->first, s * v->second);
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = af(bin->left), r = af(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add) return std::make_pair(l->first + r->first, l->second + r->second);
                if (bin->op == BinOpKind::Sub) return std::make_pair(l->first - r->first, l->second - r->second);
                if (bin->op == BinOpKind::Mul) {
                    if (l->first != 0.0 && r->first != 0.0) return std::nullopt;
                    return std::make_pair(l->first * r->second + l->second * r->first,
                                          l->second * r->second);
                }
                if (bin->op == BinOpKind::Div && r->first == 0.0) {
                    if (r->second == 0.0) return std::nullopt;
                    return std::make_pair(l->first / r->second, l->second / r->second);
                }
                if (bin->op == BinOpKind::Pow && r->first == 0.0) {
                    if (r->second == 0.0) return std::make_pair(0.0, 1.0);
                    if (r->second == 1.0) return l;
                }
            }
            return std::nullopt;
        };
        auto coeffs = af(parsed);
        if (!coeffs.has_value() || coeffs->second != 0.0 ||
            !std::isfinite(coeffs->first) || coeffs->first <= 0.0) {
            return std::nullopt;
        }
        double rate = coeffs->first / comp.size;
        return (std::isfinite(rate) && rate > 0.0)
            ? std::optional<std::tuple<std::string, std::string, double>>(
                  std::make_tuple(r0.species, p0.species, rate))
            : std::nullopt;
    };

    auto resolve_first_order_chain_event_system =
        [&]() -> std::optional<std::tuple<std::string, std::string, std::string, double, double>> {
        if (model.reactions.size() != 2 || model.events.size() != 1 ||
            (model.conversion_factor.has_value() && !model.conversion_factor->empty()) ||
            model.compartments.size() != 1) {
            return std::nullopt;
        }
        for (const auto& [_, sp] : model.species) {
            if (sp.constant || sp.boundary_condition || sp.has_only_substance_units ||
                (sp.conversion_factor.has_value() && !sp.conversion_factor->empty())) {
                return std::nullopt;
            }
        }
        std::string comp_id = model.compartments.begin()->first;
        const auto& comp = model.compartments.begin()->second;
        if (!comp.constant || !std::isfinite(comp.size) || comp.size <= 0.0) return std::nullopt;
        for (const auto& [_, sp] : model.species) {
            if (sp.compartment != comp_id) return std::nullopt;
        }
        std::optional<std::string> arule_var;
        if (model.rules.size() == 1 && model.rules[0].type == "assignment") {
            arule_var = model.rules[0].variable;
        }
        struct Edge { std::string s; std::string t; const SBMLReaction* rxn; };
        std::vector<Edge> edges;
        for (const auto& [_, rxn] : model.reactions) {
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) ||
                rxn.reversible ||
                rxn.reactants.size() != 1 || rxn.products.size() != 1) {
                return std::nullopt;
            }
            for (const auto& mod : rxn.modifiers) {
                if (!arule_var.has_value() || mod != *arule_var) return std::nullopt;
            }
            const auto& r0 = rxn.reactants[0];
            const auto& p0 = rxn.products[0];
            if (r0.variable_stoichiometry || p0.variable_stoichiometry ||
                r0.stoichiometry != 1.0 || p0.stoichiometry != 1.0 ||
                r0.species == p0.species ||
                !model.species.contains(r0.species) || !model.species.contains(p0.species)) {
                return std::nullopt;
            }
            edges.push_back({r0.species, p0.species, &rxn});
        }
        std::set<std::string> srcs, dsts;
        for (const auto& e : edges) { srcs.insert(e.s); dsts.insert(e.t); }
        std::vector<std::string> src_cands, prod_cands;
        for (const auto& s : srcs) if (dsts.count(s) == 0) src_cands.push_back(s);
        for (const auto& d : dsts) if (srcs.count(d) == 0) prod_cands.push_back(d);
        if (src_cands.size() != 1 || prod_cands.size() != 1) return std::nullopt;
        std::string source_id = src_cands[0], product_id = prod_cands[0];
        std::vector<Edge> first_edges;
        for (const auto& e : edges) if (e.s == source_id) first_edges.push_back(e);
        if (first_edges.size() != 1) return std::nullopt;
        std::string inter_id = first_edges[0].t;
        if (inter_id == product_id) return std::nullopt;
        int cs1 = 0, cs2 = 0, ct1 = 0, ct2 = 0;
        for (const auto& e : edges) {
            if ((e.s != source_id && e.s != inter_id) ||
                (e.t != inter_id && e.t != product_id)) {
                return std::nullopt;
            }
            if (e.s == source_id) ++cs1;
            if (e.s == inter_id) ++cs2;
            if (e.t == inter_id) ++ct1;
            if (e.t == product_id) ++ct2;
        }
        if (cs1 != 1 || cs2 != 1 || ct1 != 1 || ct2 != 1) return std::nullopt;
        std::set<std::string> dyn_ids{source_id, inter_id, product_id};
        for (const auto& ia : model.initial_assignments) {
            if (dyn_ids.count(ia.symbol) == 0) return std::nullopt;
        }
        std::optional<std::pair<std::string, double>> assign_alias;
        if (!model.rules.empty()) {
            if (model.rules.size() != 1 || model.rules[0].type != "assignment") return std::nullopt;
            std::string rexpr = extend_function(model.rules[0].math, model.function_definitions);
            auto rnode = parse_math_expr(replace_caret_with_pow(rexpr));
            if (!rnode) return std::nullopt;
            std::function<std::optional<std::pair<std::map<std::string, double>, double>>(const MathExprPtr&)>
                lterms = [&](const MathExprPtr& n)
                -> std::optional<std::pair<std::map<std::string, double>, double>> {
                if (!n) return std::nullopt;
                if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                    return std::make_pair(std::map<std::string, double>{{standardize_name(sym->name), 1.0}}, 0.0);
                }
                if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                    return std::make_pair(std::map<std::string, double>{}, num->value);
                }
                if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                    if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                    auto v = lterms(un->operand);
                    if (!v.has_value()) return std::nullopt;
                    double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                    for (auto& [k, c] : v->first) c *= s;
                    v->second *= s;
                    return v;
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                    auto l = lterms(bin->left), r = lterms(bin->right);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                        double s = (bin->op == BinOpKind::Sub) ? -1.0 : 1.0;
                        auto m = l->first;
                        for (const auto& [k, c] : r->first) m[k] += s * c;
                        return std::make_pair(std::move(m), l->second + s * r->second);
                    }
                    if (bin->op == BinOpKind::Mul) {
                        if (!l->first.empty() && !r->first.empty()) return std::nullopt;
                        if (!l->first.empty()) {
                            for (auto& [k, c] : l->first) c *= r->second;
                            return std::make_pair(std::move(l->first), l->second * r->second);
                        }
                        if (!r->first.empty()) {
                            for (auto& [k, c] : r->first) c *= l->second;
                            return std::make_pair(std::move(r->first), r->second * l->second);
                        }
                        return std::make_pair(std::map<std::string, double>{}, l->second * r->second);
                    }
                    if (bin->op == BinOpKind::Div && r->first.empty() && r->second != 0.0) {
                        for (auto& [k, c] : l->first) c /= r->second;
                        return std::make_pair(std::move(l->first), l->second / r->second);
                    }
                }
                return std::nullopt;
            };
            auto terms = lterms(rnode);
            if (!terms.has_value() || std::abs(terms->second) > 1e-14) return std::nullopt;
            std::set<std::string> norm_dyn;
            for (const auto& v : dyn_ids) norm_dyn.insert(standardize_name(v));
            arule_var = model.rules[0].variable;
            if (!arule_var.has_value() || !model.species.contains(*arule_var) ||
                norm_dyn.count(standardize_name(*arule_var)) > 0 ||
                model.species.size() != dyn_ids.size() + 1) {
                return std::nullopt;
            }
            bool all_unit = (terms->first.size() == norm_dyn.size());
            if (all_unit) {
                for (const auto& v : norm_dyn) {
                    if (terms->first.count(v) == 0 || terms->first.at(v) != 1.0) {
                        all_unit = false; break;
                    }
                }
            }
            if (!all_unit) {
                if (terms->first.size() == 1 &&
                    norm_dyn.count(terms->first.begin()->first) > 0 &&
                    std::isfinite(terms->first.begin()->second) &&
                    terms->first.begin()->second > 0.0) {
                    assign_alias = *terms->first.begin();
                } else {
                    return std::nullopt;
                }
            }
        } else if (model.species.size() != dyn_ids.size()) {
            return std::nullopt;
        }
        for (const auto& a : model.events[0].assignments) {
            if (a.variable != product_id) return std::nullopt;
        }
        OrderedMap<std::string, std::string> sp_comps;
        for (const auto& [sid, sp] : model.species) sp_comps.insert_or_assign(sid, sp.compartment);
        OrderedMap<std::string, double> pvals;
        for (const auto& [pid, p] : model.parameters) pvals.insert_or_assign(pid, p.value);
        std::map<std::pair<std::string, std::string>, double> rates;
        for (const auto& e : edges) {
            std::string expr = e.rxn->kinetic_law.has_value() ? trim_str(e.rxn->kinetic_law->math) : "";
            if (expr.empty()) return std::nullopt;
            expr = extend_function(expr, model.function_definitions);
            if (assign_alias.has_value() && arule_var.has_value()) {
                expr = replace_word(
                    expr, standardize_name(*arule_var),
                    "(" + repr_double_py(assign_alias->second) + " * " + assign_alias->first + ")",
                    true);
            }
            auto r = check_mass_action(
                expr, standardize_name(e.s),
                "__compartment_" + standardize_name(comp_id) + "__",
                pvals, model.compartments, sp_comps, {}, 1);
            if (!r.has_value() || !std::isfinite(*r) || *r <= 0.0) return std::nullopt;
            rates[{e.s, e.t}] = *r;
        }
        auto it1 = rates.find({source_id, inter_id});
        auto it2 = rates.find({inter_id, product_id});
        if (it1 == rates.end() || it2 == rates.end()) return std::nullopt;
        return std::make_tuple(source_id, inter_id, product_id, it1->second, it2->second);
    };

    auto resolve_event_volume_assignment_targets = [&](std::string_view id_sv,
                                                       const SBMLEvent& ev_ctx) -> std::vector<std::string> {
        std::string id(id_sv);
        if (!model.parameters.contains(id)) return {};
        std::vector<std::string> targets;
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.type != "assignment" || !r.variable.has_value() ||
                !model.compartments.contains(*r.variable)) {
                continue;
            }
            std::string expr = extend_function(r.math, model.function_definitions);
            auto node = parse_math_expr(replace_caret_with_pow(expr));
            if (node) {
                if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
                    if (standardize_name(sym->name) == std_id) targets.push_back(*r.variable);
                }
            }
        }
        bool assigned = false;
        for (const auto& a : ev_ctx.assignments) {
            if (standardize_name(a.variable) == std_id) { assigned = true; break; }
        }
        return assigned ? targets : std::vector<std::string>{};
    };

    auto resolve_species_volume_change_for_event = [&](std::string_view id_sv,
                                                       const SBMLEvent& ev_ctx)
        -> std::optional<std::pair<double, double>> {
        std::string std_id = standardize_name(id_sv);
        std::string sp_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { sp_id = sid; break; }
        }
        if (sp_id.empty()) return std::nullopt;
        const auto& sp = model.species.at(sp_id);
        if (sp.has_only_substance_units || sp.compartment.empty() ||
            model.events.size() != 1 || (ev_ctx.delay.has_value() && !ev_ctx.delay->empty())) {
            return std::nullopt;
        }
        const std::string& comp_id = sp.compartment;
        if (!model.compartments.contains(comp_id)) return std::nullopt;
        auto init_sz = resolve_initial_event_value(comp_id);
        if (!init_sz.has_value() || !std::isfinite(*init_sz) || *init_sz <= 0.0 ||
            ev_ctx.assignments.size() != 1) {
            return std::nullopt;
        }
        const auto& a = ev_ctx.assignments[0];
        bool direct = standardize_name(a.variable) == standardize_name(comp_id);
        bool aliased = false;
        for (const auto& t : resolve_event_volume_assignment_targets(a.variable, ev_ctx)) {
            if (t == comp_id) { aliased = true; break; }
        }
        if (!direct && !aliased) return std::nullopt;
        for (const auto& ia : model.initial_assignments) {
            if (ia.symbol == comp_id) return std::nullopt;
        }
        auto assigned_sz = fold_numeric(a.math, [&](std::string_view sym) -> std::optional<double> {
            return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
        });
        if (!assigned_sz.has_value() || !std::isfinite(*assigned_sz) || *assigned_sz <= 0.0) {
            return std::nullopt;
        }
        return std::make_pair(*init_sz, *assigned_sz);
    };

    auto resolve_square_linear_event_rate = [&](std::string_view id_sv,
                                                const SBMLEvent& ev_ctx)
        -> std::optional<std::pair<double, double>> {
        std::string std_id = standardize_name(id_sv);
        std::string sp_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { sp_id = sid; break; }
        }
        if (sp_id.empty()) return std::nullopt;
        const auto& sp = model.species.at(sp_id);
        if (sp.constant || sp.boundary_condition) return std::nullopt;
        for (const auto& r : model.rules) if (r.variable.has_value() && *r.variable == sp_id) return std::nullopt;
        for (const auto& ia : model.initial_assignments) if (ia.symbol == sp_id) return std::nullopt;
        for (const auto& ev : model.events) {
            if (same_sbml_event_content(ev, ev_ctx)) continue;
            for (const auto& a : ev.assignments) if (a.variable == sp_id) return std::nullopt;
        }
        auto init_v = resolve_initial_event_value(sp_id);
        if (!init_v.has_value() || !std::isfinite(*init_v) || *init_v <= 0.0) return std::nullopt;
        auto cit = model.compartments.find(sp.compartment);
        auto vol_chg = resolve_species_volume_change_for_event(sp_id, ev_ctx);
        if (!sp.has_only_substance_units) {
            if (cit == model.compartments.end() || cit->second.size <= 0.0 ||
                (!cit->second.constant && !vol_chg.has_value())) {
                return std::nullopt;
            }
            if (cit->second.constant) {
                for (const auto& r : model.rules) if (r.variable.has_value() && *r.variable == sp.compartment) return std::nullopt;
                for (const auto& ia : model.initial_assignments) if (ia.symbol == sp.compartment) return std::nullopt;
                for (const auto& ev : model.events) {
                    for (const auto& a : ev.assignments) if (a.variable == sp.compartment) return std::nullopt;
                }
            }
        }
        std::set<std::string> assigned_by_trig;
        for (const auto& a : ev_ctx.assignments) assigned_by_trig.insert(standardize_name(a.variable));
        auto resolve_fc = [&](std::string_view sym_sv) -> std::optional<double> {
            std::string sym(sym_sv);
            if (is_compile_time_constant(sym)) return resolve_event_parameter(sym);
            std::string std_s = standardize_name(sym);
            if (assigned_by_trig.count(std_s) == 0) return std::nullopt;
            for (const auto& r : model.rules) if (r.variable.has_value() && *r.variable == sym) return std::nullopt;
            for (const auto& ia : model.initial_assignments) if (ia.symbol == sym) return std::nullopt;
            for (const auto& ev : model.events) {
                if (same_sbml_event_content(ev, ev_ctx)) continue;
                for (const auto& a : ev.assignments) if (a.variable == sym) return std::nullopt;
            }
            for (const auto& [k, v] : model.parameters) {
                if (standardize_name(k) == std_s) return v.value;
            }
            for (const auto& [k, v] : model.compartments) {
                if (standardize_name(k) == std_s) return v.size;
            }
            return std::nullopt;
        };
        std::string comp_std = standardize_name(sp.compartment);
        std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> comp_poly =
            [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
            if (!n) return std::nullopt;
            if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                if (standardize_name(sym->name) == comp_std) return std::make_pair(0.0, 1.0);
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = comp_poly(un->operand);
                if (!v.has_value()) return std::nullopt;
                double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                return std::make_pair(s * v->first, s * v->second);
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = comp_poly(bin->left), r = comp_poly(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add) return std::make_pair(l->first + r->first, l->second + r->second);
                if (bin->op == BinOpKind::Sub) return std::make_pair(l->first - r->first, l->second - r->second);
                if (bin->op == BinOpKind::Mul) {
                    if (l->second != 0.0 && r->second != 0.0) return std::nullopt;
                    return std::make_pair(l->first * r->first, l->first * r->second + l->second * r->first);
                }
                if (bin->op == BinOpKind::Div && r->second == 0.0 && r->first != 0.0) {
                    return std::make_pair(l->first / r->first, l->second / r->first);
                }
                if (bin->op == BinOpKind::Pow && r->second == 0.0) {
                    if (r->first == 0.0) return std::make_pair(1.0, 0.0);
                    if (r->first == 1.0) return l;
                }
                return std::nullopt;
            }
            for (const auto& s : collect_symbols(n)) {
                if (standardize_name(s) == comp_std) return std::nullopt;
            }
            auto f = fold_numeric(unparse_py(n), resolve_fc);
            return f.has_value() ? std::optional<std::pair<double, double>>({*f, 0.0}) : std::nullopt;
        };
        double amt_rate_coeff = 0.0;
        bool found = false;
        for (const auto& [_, rxn] : model.reactions) {
            bool has_sp = false;
            for (const auto& ref : rxn.reactants) if (ref.species == sp_id) has_sp = true;
            for (const auto& ref : rxn.products) if (ref.species == sp_id) has_sp = true;
            if (!has_sp) continue;
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty()) ||
                (model.conversion_factor.has_value() && !model.conversion_factor->empty()) ||
                (sp.conversion_factor.has_value() && !sp.conversion_factor->empty())) {
                return std::nullopt;
            }
            double net_coeff = 0.0;
            for (const auto& ref : rxn.reactants) {
                if (ref.species == sp_id) {
                    if (ref.variable_stoichiometry) return std::nullopt;
                    net_coeff -= ref.stoichiometry;
                }
            }
            for (const auto& ref : rxn.products) {
                if (ref.species == sp_id) {
                    if (ref.variable_stoichiometry) return std::nullopt;
                    net_coeff += ref.stoichiometry;
                }
            }
            if (net_coeff == 0.0) continue;
            std::string expr = rxn.kinetic_law.has_value() ? trim_str(rxn.kinetic_law->math) : "";
            if (expr.empty()) return std::nullopt;
            expr = extend_function(expr, model.function_definitions);
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return std::nullopt;
            const auto* div = std::get_if<BinOpExpr>(&parsed->node);
            if (!div || div->op != BinOpKind::Div) return std::nullopt;
            const auto* rsym = std::get_if<SymbolExpr>(&div->right->node);
            if (!rsym || standardize_name(rsym->name) != std_id) return std::nullopt;
            double numerator = 0.0;
            if (vol_chg.has_value()) {
                auto vc = comp_poly(div->left);
                if (!vc.has_value() || vc->first != 0.0) return std::nullopt;
                numerator = vc->second;
            } else {
                auto nv = fold_numeric(unparse_py(div->left), resolve_fc);
                if (!nv.has_value()) return std::nullopt;
                numerator = *nv;
            }
            if (!std::isfinite(numerator)) return std::nullopt;
            amt_rate_coeff += net_coeff * numerator;
            found = true;
        }
        if (!found) return std::nullopt;
        if (!sp.has_only_substance_units && !vol_chg.has_value()) amt_rate_coeff /= cit->second.size;
        double sq_slope = 2.0 * amt_rate_coeff;
        return std::isfinite(sq_slope) ? std::optional<std::pair<double, double>>({*init_v, sq_slope}) : std::nullopt;
    };

    // Quadratic caches and resolvers
    using QuadKey = std::tuple<std::string, std::string, std::string, std::vector<std::pair<std::string, double>>>;
    std::map<QuadKey, std::tuple<std::unordered_map<std::string, std::pair<double, double>>, double, double>>
        quadratic_state_snapshots;
    std::map<QuadKey, std::unordered_map<std::string, std::tuple<std::string, double, double>>>
        quadratic_rate_rule_snapshots;

    auto quadratic_state_key = [&](const SBMLEvent& ev_ctx,
                                   const std::string& extra_id,
                                   const std::unordered_map<std::string, double>* state_vals) -> QuadKey {
        std::vector<std::pair<std::string, double>> nv;
        if (state_vals != nullptr) {
            for (const auto& [k, v] : *state_vals) nv.emplace_back(standardize_name(k), v);
            std::sort(nv.begin(), nv.end());
        }
        return std::make_tuple(ev_ctx.id + "|" + ev_ctx.trigger + "|" + ev_ctx.delay.value_or(""),
                               extra_id, "", std::move(nv));
    };

    auto quad_species_ias_ok = [&]() -> bool {
        std::set<std::string> seen;
        for (const auto& ia : model.initial_assignments) {
            if (!model.species.contains(ia.symbol) || seen.count(ia.symbol) > 0 ||
                duplicate_initial_assignments.count(ia.symbol) > 0) {
                return false;
            }
            auto v = resolve_initial_event_value(ia.symbol);
            if (!v.has_value() || !std::isfinite(*v)) return false;
            seen.insert(ia.symbol);
        }
        return true;
    };

    auto resolve_quadratic_rate_rule_event_rate =
        [&](std::string_view id_sv,
            const SBMLEvent& ev_ctx,
            const std::unordered_map<std::string, double>* state_vals)
        -> std::optional<std::array<double, 4>> {
        if (!model.species.empty() || !model.reactions.empty() || !model.initial_assignments.empty()) {
            return std::nullopt;
        }
        for (const auto& ev : model.events) {
            if (ev.priority.has_value() && !trim_str(*ev.priority).empty()) return std::nullopt;
        }
        std::unordered_map<std::string, const SBMLRule*> rules;
        std::unordered_map<std::string, std::string> names;
        for (const auto& r : model.rules) {
            std::string v = r.variable.value_or("");
            std::string norm = standardize_name(v);
            auto pit = model.parameters.find(v);
            if (r.type != "rate" || pit == model.parameters.end() || pit->second.constant ||
                v.empty() || rules.count(norm) > 0) {
                return std::nullopt;
            }
            rules[norm] = &r;
            names[norm] = v;
        }
        if (rules.empty()) return std::nullopt;
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) {
                if (rules.count(standardize_name(a.variable)) == 0) return std::nullopt;
            }
        }
        std::string target = standardize_name(id_sv);
        if (rules.count(target) == 0) return std::nullopt;
        using Poly = std::map<std::vector<std::string>, double>;
        auto clean = [](Poly& p) {
            for (auto it = p.begin(); it != p.end();) {
                if (std::abs(it->second) <= 1e-14) it = p.erase(it);
                else ++it;
            }
        };
        auto add_p = [&](Poly l, const Poly& r, double s = 1.0) {
            for (const auto& [k, v] : r) l[k] += s * v;
            clean(l);
            return l;
        };
        auto mul_p = [&](const Poly& l, const Poly& r) -> std::optional<Poly> {
            Poly res;
            for (const auto& [lk, lv] : l) {
                for (const auto& [rk, rv] : r) {
                    std::vector<std::string> k = lk;
                    k.insert(k.end(), rk.begin(), rk.end());
                    if (k.size() > 2) return std::nullopt;
                    std::sort(k.begin(), k.end());
                    res[k] += lv * rv;
                }
            }
            clean(res);
            return res;
        };
        std::function<std::optional<Poly>(const MathExprPtr&)> parse_p =
            [&](const MathExprPtr& n) -> std::optional<Poly> {
            if (!n) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                Poly p; if (std::abs(num->value) > 1e-14) p[{}] = num->value; return p;
            }
            if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                std::string nm = standardize_name(sym->name);
                if (rules.count(nm) > 0) return Poly{{{nm}, 1.0}};
                if (nm == "time" || !is_compile_time_constant(sym->name)) return std::nullopt;
                auto v = resolve_event_parameter(sym->name);
                if (!v.has_value()) return std::nullopt;
                Poly p; if (std::abs(*v) > 1e-14) p[{}] = *v; return p;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = parse_p(un->operand);
                if (!v.has_value()) return std::nullopt;
                if (un->op == UnaryOpKind::Minus) for (auto& [_, c] : *v) c = -c;
                return v;
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = parse_p(bin->left), r = parse_p(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add) return add_p(*l, *r, 1.0);
                if (bin->op == BinOpKind::Sub) return add_p(*l, *r, -1.0);
                if (bin->op == BinOpKind::Mul) return mul_p(*l, *r);
                if (bin->op == BinOpKind::Div) {
                    if (r->size() != 1 || !r->begin()->first.empty() || r->begin()->second == 0.0) {
                        return std::nullopt;
                    }
                    double d = r->begin()->second;
                    for (auto& [_, c] : *l) c /= d;
                    return l;
                }
                if (bin->op == BinOpKind::Pow) {
                    for (const auto& [k, _] : *r) if (!k.empty()) return std::nullopt;
                    double pw = r->empty() ? 0.0 : r->begin()->second;
                    if (pw == 0.0) return Poly{{{}, 1.0}};
                    if (pw == 1.0) return l;
                    if (pw == 2.0) return mul_p(*l, *l);
                }
            }
            return std::nullopt;
        };
        std::unordered_map<std::string, Poly> vf;
        bool has_deg2 = false;
        for (const auto& [var, r] : rules) {
            std::string expr = extend_function(r->math, model.function_definitions);
            auto p = parse_math_expr(replace_caret_with_pow(expr));
            if (!p) return std::nullopt;
            auto poly = parse_p(p);
            if (!poly.has_value()) return std::nullopt;
            for (const auto& [m, val] : *poly) {
                if (m.size() == 2 && std::abs(val) > 1e-14) has_deg2 = true;
            }
            vf[var] = std::move(*poly);
        }
        if (!has_deg2) return std::nullopt;
        const Poly& tf = vf.at(target);
        if (tf.empty() || std::abs(tf.begin()->second) <= 1e-14) return std::nullopt;
        const auto& pivot = tf.begin()->first;
        double pivot_v = tf.begin()->second;
        std::unordered_map<std::string, double> ratios;
        for (const auto& [var, poly] : vf) {
            auto it = poly.find(pivot);
            double ratio = (it != poly.end() ? it->second : 0.0) / pivot_v;
            std::set<std::vector<std::string>> keys;
            for (const auto& [k, _] : poly) keys.insert(k);
            for (const auto& [k, _] : tf) keys.insert(k);
            for (const auto& k : keys) {
                double pv = poly.count(k) ? poly.at(k) : 0.0;
                double tv = tf.count(k) ? tf.at(k) : 0.0;
                if (std::abs(pv - ratio * tv) > 1e-12 * std::max({1.0, std::abs(pv), std::abs(ratio * tv)})) {
                    return std::nullopt;
                }
            }
            ratios[var] = ratio;
        }
        std::unordered_map<std::string, double> init_m;
        for (const auto& [var, orig] : names) {
            std::optional<double> v;
            if (state_vals != nullptr) {
                for (const auto& [sk, sv] : *state_vals) {
                    if (standardize_name(sk) == var) { v = sv; break; }
                }
            }
            if (!v.has_value()) v = resolve_initial_event_value(orig);
            if (!v.has_value() || !std::isfinite(*v)) return std::nullopt;
            init_m[var] = *v;
        }
        double q0 = init_m.at(target);
        std::unordered_map<std::string, std::pair<double, double>> affine;
        for (const auto& [var, sl] : ratios) {
            affine[var] = std::make_pair(init_m.at(var) - sl * q0, sl);
        }
        auto umul = [](const std::array<double, 3>& l, const std::array<double, 3>& r)
            -> std::optional<std::array<double, 3>> {
            if (std::abs(l[2] * r[1] + l[1] * r[2]) > 1e-14 ||
                std::abs(l[2] * r[2]) > 1e-14) {
                return std::nullopt;
            }
            return std::array<double, 3>{
                l[0] * r[0], l[0] * r[1] + l[1] * r[0], l[1] * r[1]};
        };
        double quadratic = 0.0, linear = 0.0, constant = 0.0;
        for (const auto& [mon, coeff] : tf) {
            std::array<double, 3> term{1.0, 0.0, 0.0};
            for (const auto& var : mon) {
                auto nxt = umul(term, {affine.at(var).first, affine.at(var).second, 0.0});
                if (!nxt.has_value()) return std::nullopt;
                term = *nxt;
            }
            constant += coeff * term[0];
            linear += coeff * term[1];
            quadratic += coeff * term[2];
        }
        auto kp = quadratic_state_key(ev_ctx, "", state_vals);
        std::unordered_map<std::string, std::tuple<std::string, double, double>> rr_snap;
        for (const auto& [var, ab] : affine) {
            rr_snap[names.at(var)] = std::make_tuple(names.at(var), ab.first, ab.second);
        }
        quadratic_rate_rule_snapshots[kp] = std::move(rr_snap);
        if (!std::isfinite(q0) || !std::isfinite(quadratic) ||
            !std::isfinite(linear) || !std::isfinite(constant)) {
            return std::nullopt;
        }
        return std::array<double, 4>{q0, quadratic, linear, constant};
    };

    auto resolve_quadratic_event_rate =
        [&](std::string_view id_sv,
            const SBMLEvent& ev_ctx,
            const std::unordered_map<std::string, double>* state_vals)
        -> std::optional<std::array<double, 4>> {
        if (!quad_species_ias_ok()) return std::nullopt;
        for (const auto& r : model.rules) if (r.type == "algebraic") return std::nullopt;
        std::set<std::string> comp_names;
        for (const auto& [cid, _] : model.compartments) comp_names.insert(standardize_name(cid));
        if (model.conversion_factor.has_value() && !model.conversion_factor->empty()) return std::nullopt;
        for (const auto& [_, sp] : model.species) {
            if (sp.conversion_factor.has_value() && !sp.conversion_factor->empty()) return std::nullopt;
        }
        for (const auto& a : ev_ctx.assignments) {
            if (comp_names.count(standardize_name(a.variable)) > 0) return std::nullopt;
        }
        std::vector<std::pair<std::string, double>> state_expr;
        std::string target_id;
        std::string std_id = standardize_name(id_sv);
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { target_id = sid; break; }
        }
        if (target_id.empty()) {
            if (auto pr = resolve_quadratic_rate_rule_event_rate(id_sv, ev_ctx, state_vals);
                pr.has_value()) {
                return pr;
            }
            if (auto dc = _state_difference_components(id_sv); dc.has_value()) {
                std::unordered_map<std::string, std::string> sp_ids;
                for (const auto& [sid, _] : model.species) sp_ids[standardize_name(sid)] = sid;
                auto lit = sp_ids.find(standardize_name(dc->first));
                auto rit = sp_ids.find(standardize_name(dc->second));
                if (lit == sp_ids.end() || rit == sp_ids.end()) return std::nullopt;
                state_expr = {{lit->second, 1.0}, {rit->second, -1.0}};
                for (const auto& cand_id : {lit->second, rit->second}) {
                    const auto& sp = model.species.at(cand_id);
                    if (!sp.constant && !sp.boundary_condition) { target_id = cand_id; break; }
                }
                if (target_id.empty()) return std::nullopt;
            } else {
                return std::nullopt;
            }
        }
        const auto& target = model.species.at(target_id);
        if (target.constant || target.boundary_condition) return std::nullopt;
        auto tcomp = model.compartments.find(target.compartment);
        if (!target.has_only_substance_units &&
            (tcomp == model.compartments.end() || !tcomp->second.constant || tcomp->second.size <= 0.0)) {
            return std::nullopt;
        }
        double target_units = target.has_only_substance_units ? 1.0 : (1.0 / tcomp->second.size);
        auto init_val = [&](std::string_view sym) -> std::optional<double> {
            if (state_vals != nullptr) {
                std::string ns = standardize_name(sym);
                for (const auto& [sk, sv] : *state_vals) {
                    if (standardize_name(sk) == ns) return sv;
                }
            }
            return resolve_initial_event_value(sym);
        };
        auto coord_init = init_val(target_id);
        if (!coord_init.has_value() || !std::isfinite(*coord_init)) return std::nullopt;

        std::set<std::string> dyn_species;
        for (const auto& [sid, sp] : model.species) {
            if (!sp.constant && !sp.boundary_condition) dyn_species.insert(sid);
        }
        struct RxnVec {
            const SBMLReaction* rxn;
            std::unordered_map<std::string, double> vec;
            std::set<std::string> var_stoich_sp;
        };
        std::vector<RxnVec> rxn_vecs;
        for (const auto& [_, rxn] : model.reactions) {
            std::unordered_map<std::string, double> vec;
            for (const auto& sid : dyn_species) vec[sid] = 0.0;
            std::set<std::string> vssp;
            auto accum = [&](double sgn, const std::vector<SBMLSpeciesReference>& refs) {
                for (const auto& ref : refs) {
                    if (dyn_species.count(ref.species) == 0) continue;
                    if (ref.variable_stoichiometry) vssp.insert(ref.species);
                    else vec[ref.species] += sgn * ref.stoichiometry;
                }
            };
            accum(-1.0, rxn.reactants);
            accum(1.0, rxn.products);
            bool any_nz = !vssp.empty();
            for (const auto& [_k, v] : vec) if (std::abs(v) > 1e-14) { any_nz = true; break; }
            if (any_nz) rxn_vecs.push_back({&rxn, std::move(vec), std::move(vssp)});
        }
        std::set<std::string> active_dyn{target_id};
        for (const auto& [sid, _m] : state_expr) {
            if (dyn_species.count(sid) > 0) active_dyn.insert(sid);
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto& rv : rxn_vecs) {
                std::set<std::string> chg = rv.var_stoich_sp;
                for (const auto& [sid, v] : rv.vec) if (std::abs(v) > 1e-14) chg.insert(sid);
                bool intersects = false;
                for (const auto& s : chg) if (active_dyn.count(s) > 0) { intersects = true; break; }
                if (intersects) {
                    for (const auto& s : chg) {
                        if (active_dyn.insert(s).second) changed = true;
                    }
                }
            }
        }
        std::vector<RxnVec> filtered_rvs;
        for (auto& rv : rxn_vecs) {
            bool inter = false;
            for (const auto& s : rv.var_stoich_sp) if (active_dyn.count(s) > 0) { inter = true; break; }
            if (!inter) {
                for (const auto& [s, v] : rv.vec) {
                    if (std::abs(v) > 1e-14 && active_dyn.count(s) > 0) { inter = true; break; }
                }
            }
            if (inter) filtered_rvs.push_back(std::move(rv));
        }
        rxn_vecs = std::move(filtered_rvs);
        std::set<std::string> rule_targets;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && !r.variable->empty()) rule_targets.insert(standardize_name(*r.variable));
        }
        auto ref_syms = [&](std::string_view expr_in) {
            std::string exp_e = extend_function(expr_in, model.function_definitions);
            std::set<std::string> out_s;
            for (const auto& sym : expr_identifiers(exp_e)) out_s.insert(standardize_name(sym));
            return out_s;
        };
        std::vector<const RxnVec*> target_rvs;
        std::set<const SBMLReaction*> target_rxn_ptrs;
        for (const auto& rv : rxn_vecs) {
            auto it = rv.vec.find(target_id);
            if (it != rv.vec.end() && std::abs(it->second) > 1e-14) {
                target_rvs.push_back(&rv);
                target_rxn_ptrs.insert(rv.rxn);
            }
        }
        if (target_rvs.empty()) return std::nullopt;
        std::set<std::string> target_rate_syms = ref_syms(ev_ctx.trigger);
        for (const RxnVec* rv : target_rvs) {
            if (rv->rxn->kinetic_law.has_value()) {
                for (const auto& s : ref_syms(rv->rxn->kinetic_law->math)) target_rate_syms.insert(s);
            }
        }
        std::unordered_map<std::string, std::string> dyn_names;
        for (const auto& sid : dyn_species) dyn_names[standardize_name(sid)] = sid;
        std::set<std::string> target_rate_sp;
        for (const auto& n : target_rate_syms) {
            if (auto it = dyn_names.find(n); it != dyn_names.end()) target_rate_sp.insert(it->second);
        }
        std::set<std::string> indep_sp;
        for (const auto& rv : rxn_vecs) {
            if (target_rxn_ptrs.count(rv.rxn) > 0) continue;
            for (const auto& s : rv.var_stoich_sp) indep_sp.insert(s);
            for (const auto& [s, v] : rv.vec) if (std::abs(v) > 1e-14) indep_sp.insert(s);
        }
        for (const auto& s : target_rate_sp) if (indep_sp.count(s) > 0) return std::nullopt;
        std::set<std::string> proven_dyn;
        for (const auto& s : active_dyn) if (indep_sp.count(s) == 0) proven_dyn.insert(s);
        std::set<std::string> active_sp_names, snap_sp_names, active_comp_names;
        for (const auto& sid : proven_dyn) {
            active_sp_names.insert(standardize_name(sid));
            const auto& sp = model.species.at(sid);
            if (!sp.compartment.empty()) active_comp_names.insert(standardize_name(sp.compartment));
        }
        for (const auto& [sid, sp] : model.species) {
            if (proven_dyn.count(sid) > 0 || sp.constant || sp.boundary_condition) {
                snap_sp_names.insert(standardize_name(sid));
            }
        }
        for (const auto& s : active_sp_names) if (rule_targets.count(s) > 0) return std::nullopt;
        for (const auto& c : active_comp_names) if (rule_targets.count(c) > 0) return std::nullopt;
        std::set<std::string> active_expr_syms = target_rate_syms;
        for (const auto& s : active_expr_syms) if (rule_targets.count(s) > 0) return std::nullopt;
        for (const RxnVec* rv : target_rvs) {
            auto rsyms = ref_syms(rv->rxn->kinetic_law.has_value() ? rv->rxn->kinetic_law->math : "");
            for (const auto& s : rsyms) {
                if (rule_targets.count(s) > 0) return std::nullopt;
                active_expr_syms.insert(s);
            }
        }
        active_expr_syms.insert(active_sp_names.begin(), active_sp_names.end());
        active_expr_syms.insert(active_comp_names.begin(), active_comp_names.end());
        std::set<std::string> other_ev_t;
        for (const auto& oev : model.events) {
            if (same_sbml_event_content(oev, ev_ctx)) continue;
            for (const auto& a : oev.assignments) other_ev_t.insert(standardize_name(a.variable));
        }
        std::set<std::string> rel_other;
        for (const auto& s : active_expr_syms) if (other_ev_t.count(s) > 0) rel_other.insert(s);
        if (!rel_other.empty()) {
            if (state_vals == nullptr) return std::nullopt;
            std::set<std::string> sup;
            for (const auto& [k, _] : *state_vals) sup.insert(standardize_name(k));
            for (const auto& s : rel_other) {
                if (snap_sp_names.count(s) == 0 || sup.count(s) == 0) return std::nullopt;
            }
        }
        for (const RxnVec* rv : target_rvs) {
            if (rv->rxn->fast ||
                (rv->rxn->conversion_factor.has_value() && !rv->rxn->conversion_factor->empty()) ||
                !rv->var_stoich_sp.empty()) {
                return std::nullopt;
            }
        }
        const auto& base_vec = target_rvs[0]->vec;
        double target_stoich = base_vec.at(target_id);
        for (const RxnVec* rv : target_rvs) {
            double ratio = rv->vec.at(target_id) / target_stoich;
            for (const auto& sid : active_dyn) {
                double v1 = rv->vec.count(sid) ? rv->vec.at(sid) : 0.0;
                double v2 = base_vec.count(sid) ? base_vec.at(sid) : 0.0;
                if (std::abs(v1 - ratio * v2) > 1e-12 * std::max({1.0, std::abs(v1), std::abs(ratio * v2)})) {
                    return std::nullopt;
                }
            }
        }
        std::unordered_map<std::string, std::pair<double, double>> sp_polys;
        for (const auto& [sid, sp] : model.species) {
            if (dyn_species.count(sid) > 0 && proven_dyn.count(sid) == 0) continue;
            auto si = init_val(sid);
            if (!si.has_value() || !std::isfinite(*si)) return std::nullopt;
            double slope = 0.0;
            if (dyn_species.count(sid) > 0) {
                auto cit = model.compartments.find(sp.compartment);
                if (!sp.has_only_substance_units &&
                    (cit == model.compartments.end() || !cit->second.constant || cit->second.size <= 0.0)) {
                    return std::nullopt;
                }
                double units = sp.has_only_substance_units ? 1.0 : (1.0 / cit->second.size);
                double bv = base_vec.count(sid) ? base_vec.at(sid) : 0.0;
                slope = bv * units / (target_stoich * target_units);
            }
            sp_polys[standardize_name(sid)] = std::make_pair(*si - slope * (*coord_init), slope);
        }
        std::set<std::string> assigned_here;
        for (const auto& a : ev_ctx.assignments) assigned_here.insert(standardize_name(a.variable));
        std::function<std::optional<std::array<double, 3>>(const MathExprPtr&, const std::unordered_map<std::string, double>&)>
            rate_poly = [&](const MathExprPtr& n, const std::unordered_map<std::string, double>& lv)
            -> std::optional<std::array<double, 3>> {
            if (!n) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&n->node)) {
                return std::array<double, 3>{0.0, 0.0, num->value};
            }
            if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                std::string s = standardize_name(sym->name);
                if (auto it = sp_polys.find(s); it != sp_polys.end()) {
                    return std::array<double, 3>{0.0, it->second.second, it->second.first};
                }
                if (auto it = lv.find(s); it != lv.end()) {
                    return std::array<double, 3>{0.0, 0.0, it->second};
                }
                std::optional<double> v;
                if (is_compile_time_constant(sym->name)) {
                    v = resolve_event_parameter(sym->name);
                } else if (assigned_here.count(s) > 0) {
                    for (const auto& ev : model.events) {
                        if (same_sbml_event_content(ev, ev_ctx)) continue;
                        for (const auto& a : ev.assignments) {
                            if (a.variable == sym->name) return std::nullopt;
                        }
                    }
                    v = resolve_event_parameter(sym->name);
                }
                return v.has_value() ? std::optional<std::array<double, 3>>({0.0, 0.0, *v}) : std::nullopt;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = rate_poly(un->operand, lv);
                if (!v.has_value()) return std::nullopt;
                double s = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                return std::array<double, 3>{s * (*v)[0], s * (*v)[1], s * (*v)[2]};
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                auto l = rate_poly(bin->left, lv), r = rate_poly(bin->right, lv);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                    double s = (bin->op == BinOpKind::Sub) ? -1.0 : 1.0;
                    return std::array<double, 3>{(*l)[0] + s * (*r)[0], (*l)[1] + s * (*r)[1], (*l)[2] + s * (*r)[2]};
                }
                if (bin->op == BinOpKind::Mul) {
                    double d3 = (*l)[0] * (*r)[1] + (*l)[1] * (*r)[0];
                    double d4 = (*l)[0] * (*r)[0];
                    if (std::abs(d3) > 1e-12 || std::abs(d4) > 1e-12) return std::nullopt;
                    return std::array<double, 3>{
                        (*l)[0] * (*r)[2] + (*l)[1] * (*r)[1] + (*l)[2] * (*r)[0],
                        (*l)[1] * (*r)[2] + (*l)[2] * (*r)[1],
                        (*l)[2] * (*r)[2]};
                }
                if (bin->op == BinOpKind::Div) {
                    if (std::abs((*r)[0]) > 1e-14 || std::abs((*r)[1]) > 1e-14 || (*r)[2] == 0.0) {
                        return std::nullopt;
                    }
                    double d = (*r)[2];
                    return std::array<double, 3>{(*l)[0] / d, (*l)[1] / d, (*l)[2] / d};
                }
                if (bin->op == BinOpKind::Pow) {
                    if (std::abs((*r)[0]) > 1e-14 || std::abs((*r)[1]) > 1e-14) return std::nullopt;
                    double pw = (*r)[2];
                    if (pw == 0.0) return std::array<double, 3>{0.0, 0.0, 1.0};
                    if (pw == 1.0) return l;
                    if (pw == 2.0) return rate_poly(make_binop(BinOpKind::Mul, clone_expr(bin->left), clone_expr(bin->left)), lv);
                }
            }
            return std::nullopt;
        };
        std::array<double, 3> flux_c{0.0, 0.0, 0.0};
        for (const RxnVec* rv : target_rvs) {
            double net_t = rv->vec.at(target_id);
            if (std::abs(net_t) <= 1e-14) continue;
            std::string expr = rv->rxn->kinetic_law.has_value() ? trim_str(rv->rxn->kinetic_law->math) : "";
            if (expr.empty()) return std::nullopt;
            expr = extend_function(expr, model.function_definitions);
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return std::nullopt;
            std::unordered_map<std::string, double> lv;
            if (rv->rxn->kinetic_law.has_value()) {
                for (const auto& lp : rv->rxn->kinetic_law->local_parameters) {
                    lv[standardize_name(lp.id)] = lp.value;
                }
            }
            auto rp = rate_poly(parsed, lv);
            if (!rp.has_value()) return std::nullopt;
            double factor = net_t * target_units;
            flux_c[0] += factor * (*rp)[0];
            flux_c[1] += factor * (*rp)[1];
            flux_c[2] += factor * (*rp)[2];
        }
        auto [quadratic, linear, constant] = flux_c;
        double initial = *coord_init, offset = 0.0, state_slope = 1.0;
        if (!state_expr.empty()) {
            state_slope = 0.0;
            for (const auto& [sid, mult] : state_expr) {
                auto [so, ss] = sp_polys.at(standardize_name(sid));
                offset += mult * so;
                state_slope += mult * ss;
            }
            initial = offset + state_slope * (*coord_init);
            if (std::abs(state_slope) <= 1e-14) return std::array<double, 4>{initial, 0.0, 0.0, 0.0};
            double nq = quadratic / state_slope;
            double nl = linear - 2.0 * quadratic * offset / state_slope;
            double nc = quadratic * offset * offset / state_slope - linear * offset + state_slope * constant;
            quadratic = nq; linear = nl; constant = nc;
        }
        auto key = quadratic_state_key(ev_ctx, std_id, state_vals);
        quadratic_state_snapshots[key] = std::make_tuple(std::move(sp_polys), offset, state_slope);
        if (!std::isfinite(initial) || !std::isfinite(quadratic) ||
            !std::isfinite(linear) || !std::isfinite(constant)) {
            return std::nullopt;
        }
        return std::array<double, 4>{initial, quadratic, linear, constant};
    };

    auto resolve_quadratic_event_state_values =
        [&](std::string_view id_sv,
            double value,
            const SBMLEvent& ev_ctx,
            const std::unordered_map<std::string, double>* state_vals)
        -> std::optional<std::unordered_map<std::string, double>> {
        auto kp = quadratic_state_key(ev_ctx, "", state_vals);
        if (auto it = quadratic_rate_rule_snapshots.find(kp);
            it != quadratic_rate_rule_snapshots.end()) {
            std::string norm = standardize_name(id_sv);
            const std::tuple<std::string, double, double>* targ = nullptr;
            for (const auto& [_, tup] : it->second) {
                if (standardize_name(std::get<0>(tup)) == norm) { targ = &tup; break; }
            }
            if (!targ || std::abs(std::get<2>(*targ)) <= 1e-14 || !std::isfinite(value)) {
                return std::nullopt;
            }
            double coord = (value - std::get<1>(*targ)) / std::get<2>(*targ);
            std::unordered_map<std::string, double> res;
            for (const auto& [_, tup] : it->second) {
                double rv = std::get<1>(tup) + std::get<2>(tup) * coord;
                if (!std::isfinite(rv)) return std::nullopt;
                res[std::get<0>(tup)] = rv;
            }
            return res;
        }
        auto key = quadratic_state_key(ev_ctx, standardize_name(id_sv), state_vals);
        auto sit = quadratic_state_snapshots.find(key);
        if (sit == quadratic_state_snapshots.end()) {
            if (!resolve_quadratic_event_rate(id_sv, ev_ctx, state_vals).has_value()) {
                return std::nullopt;
            }
            sit = quadratic_state_snapshots.find(key);
        }
        if (sit == quadratic_state_snapshots.end()) return std::nullopt;
        const auto& [sp_polys, offset, state_slope] = sit->second;
        if (std::abs(state_slope) <= 1e-14 || !std::isfinite(value)) return std::nullopt;
        double coord = (value - offset) / state_slope;
        std::unordered_map<std::string, double> vals;
        for (const auto& [sid, _] : model.species) {
            auto pit = sp_polys.find(standardize_name(sid));
            if (pit == sp_polys.end()) continue;
            double sv = pit->second.first + pit->second.second * coord;
            if (!std::isfinite(sv)) return std::nullopt;
            vals[sid] = sv;
        }
        return vals;
    };

    auto resolve_rate_event_reset = [&](std::string_view id_sv) -> std::optional<std::pair<double, double>> {
        std::string id(id_sv);
        auto pit = model.parameters.find(id);
        if (pit == model.parameters.end()) return std::nullopt;
        for (const auto& ia : model.initial_assignments) if (ia.symbol == id) return std::nullopt;
        std::vector<const SBMLRule*> rules;
        for (const auto& r : model.rules) if (r.variable.has_value() && *r.variable == id) rules.push_back(&r);
        if (rules.size() != 1 || rules[0]->type != "rate") return std::nullopt;
        std::string deriv = extend_function(rules[0]->math, model.function_definitions);
        auto slope = fold_numeric(deriv, [&](std::string_view sym) -> std::optional<double> {
            return is_compile_time_constant(sym) ? resolve_event_parameter(sym) : std::nullopt;
        });
        double init_v = pit->second.value;
        if (!slope.has_value() || !std::isfinite(init_v)) return std::nullopt;
        return std::make_pair(init_v, *slope);
    };

    std::function<std::optional<double>(std::string_view, double, const SBMLEvent&,
                                        const std::unordered_map<std::string, double>&,
                                        std::set<std::string>&, bool)>
        resolve_priority_assignment_value;
    resolve_priority_assignment_value = [&](std::string_view id_sv, double time_v,
                                            const SBMLEvent& ev_ctx,
                                            const std::unordered_map<std::string, double>& svals,
                                            std::set<std::string>& active,
                                            bool allow_simul) -> std::optional<double> {
        std::string norm = standardize_name(id_sv);
        std::vector<const SBMLRule*> rules;
        for (const auto& r : model.rules) {
            if (r.type == "assignment" && r.variable.has_value() && standardize_name(*r.variable) == norm) {
                rules.push_back(&r);
            }
        }
        if (rules.size() != 1 || active.count(norm) > 0) return std::nullopt;
        active.insert(norm);
        std::string expr = extend_function(rules[0]->math, model.function_definitions);
        auto val = fold_numeric(expr, [&](std::string_view sym_sv) -> std::optional<double> {
            std::string sym(sym_sv);
            std::string nsym = standardize_name(sym);
            for (const auto& [sn, sv] : svals) if (standardize_name(sn) == nsym) return sv;
            for (const auto& r : model.rules) {
                if (r.type == "assignment" && r.variable.has_value() && standardize_name(*r.variable) == nsym) {
                    return resolve_priority_assignment_value(sym, time_v, ev_ctx, svals, active, allow_simul);
                }
            }
            if (auto aff = resolve_affine_event_rate(sym, &ev_ctx, allow_simul); aff.has_value()) {
                return aff->first + aff->second * time_v;
            }
            if (auto exp_r = resolve_exponential_event_rate(sym, &ev_ctx); exp_r.has_value()) {
                double ev_v = exp_r->first * std::exp(exp_r->second * time_v);
                return std::isfinite(ev_v) ? std::optional<double>(ev_v) : std::nullopt;
            }
            if (is_compile_time_constant(sym)) return resolve_event_parameter(sym);
            return resolve_constant(sym);
        });
        active.erase(norm);
        return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
    };

    auto resolve_priority_initial_parameter_value = [&](std::string_view id_sv) -> std::optional<double> {
        std::string id(id_sv);
        if (!model.parameters.contains(id)) return std::nullopt;
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && standardize_name(*r.variable) == std_id) return std::nullopt;
        }
        return resolve_event_parameter(id);
    };

    auto resolve_event_reaction_rate = [&](std::string_view id_sv,
                                           const SBMLEvent& ev_ctx,
                                           bool priority_state,
                                           const std::unordered_map<std::string, double>* state_vals)
        -> std::optional<double> {
        std::string std_id = standardize_name(id_sv);
        const SBMLReaction* rxn = nullptr;
        for (const auto& [k, v] : model.reactions) {
            if (standardize_name(k) == std_id || standardize_name(v.id) == std_id) {
                rxn = &v; break;
            }
        }
        if (!rxn || !rxn->kinetic_law.has_value()) return std::nullopt;
        std::string expr = trim_str(rxn->kinetic_law->math);
        if (expr.empty()) return std::nullopt;
        expr = extend_function(expr, model.function_definitions);
        std::unordered_map<std::string, double> loc_vals;
        for (const auto& lp : rxn->kinetic_law->local_parameters) {
            loc_vals[standardize_name(lp.id)] = lp.value;
        }
        std::set<std::string> assigned_here;
        for (const auto& a : ev_ctx.assignments) assigned_here.insert(standardize_name(a.variable));
        auto val = fold_numeric(expr, [&](std::string_view sym_sv) -> std::optional<double> {
            std::string sym(sym_sv);
            std::string norm = standardize_name(sym);
            bool simul_prio_group = priority_state;
            if (simul_prio_group) {
                for (const auto& oev : model.events) {
                    if (same_sbml_event_content(oev, ev_ctx)) continue;
                    bool assigns_norm = false;
                    for (const auto& a : oev.assignments) {
                        if (standardize_name(a.variable) == norm) { assigns_norm = true; break; }
                    }
                    if (assigns_norm &&
                        (trim_str(oev.trigger) != trim_str(ev_ctx.trigger) ||
                         trim_str(oev.delay.value_or("")) != trim_str(ev_ctx.delay.value_or("")))) {
                        simul_prio_group = false;
                        break;
                    }
                }
            }
            if (auto it = loc_vals.find(norm); it != loc_vals.end()) return it->second;
            if (state_vals != nullptr) {
                for (const auto& [sn, sv] : *state_vals) {
                    if (standardize_name(sn) == norm) return sv;
                }
            }
            if (is_compile_time_constant(sym)) return resolve_event_parameter(sym);
            bool has_p = false;
            for (const auto& [k, _] : model.parameters) {
                if (standardize_name(k) == norm) { has_p = true; break; }
            }
            if (!has_p || (assigned_here.count(norm) == 0 && !simul_prio_group)) return std::nullopt;
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == norm) return std::nullopt;
            }
            for (const auto& ia : model.initial_assignments) {
                if (standardize_name(ia.symbol) == norm) return std::nullopt;
            }
            for (const auto& oev : model.events) {
                if (same_sbml_event_content(oev, ev_ctx) || simul_prio_group) continue;
                for (const auto& a : oev.assignments) {
                    if (standardize_name(a.variable) == norm) return std::nullopt;
                }
            }
            return resolve_event_parameter(sym);
        });
        return (val.has_value() && std::isfinite(*val)) ? val : std::nullopt;
    };

    auto resolve_sinusoidal_const = [&](const std::string& id) -> std::optional<double> {
        return is_compile_time_constant(id) ? resolve_event_parameter(id) : std::nullopt;
    };
    auto expand_fn_cb = [&](const std::string& expr) {
        return extend_function(expr, model.function_definitions);
    };

    auto resolve_affine_param_rate_rules = [&]() -> std::optional<std::unordered_map<std::string, double>> {
        if (model.rules.empty()) return std::unordered_map<std::string, double>{};
        if (!model.species.empty() || !model.reactions.empty() || !model.initial_assignments.empty()) {
            return std::nullopt;
        }
        std::unordered_map<std::string, const SBMLRule*> rrules;
        for (const auto& r : model.rules) {
            std::string v = r.variable.value_or("");
            std::string norm = standardize_name(v);
            auto pit = model.parameters.find(v);
            if (r.type != "rate" || pit == model.parameters.end() || v.empty() ||
                pit->second.constant || rrules.count(norm) > 0) {
                return std::nullopt;
            }
            rrules[norm] = &r;
        }
        std::set<std::string> ev_targets;
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) ev_targets.insert(standardize_name(a.variable));
        }
        for (const auto& [rt, _] : rrules) if (ev_targets.count(rt) > 0) return std::nullopt;
        std::unordered_map<std::string, double> slopes;
        for (const auto& [norm, r] : rrules) {
            std::string expr = extend_function(r->math, model.function_definitions);
            auto parsed = parse_math_expr(replace_caret_with_pow(expr));
            if (!parsed) return std::nullopt;
            for (const auto& sym : collect_symbols(parsed)) {
                std::string s = standardize_name(sym);
                if (rrules.count(s) > 0 || ev_targets.count(s) > 0 || s == "time") {
                    return std::nullopt;
                }
            }
            auto sl = fold_numeric(expr, resolve_event_parameter);
            if (!sl.has_value() || !std::isfinite(*sl)) return std::nullopt;
            for (const auto& [pid, _] : model.parameters) {
                if (standardize_name(pid) == norm) { slopes[pid] = *sl; break; }
            }
        }
        return slopes;
    };

    std::vector<SBMLEvent> event_translation_events;
    for (const auto& ev : model.events) {
        if (!trim_str(ev.trigger).empty()) event_translation_events.push_back(ev);
    }
    event_translation_events = expand_cosh_assignment_rule_events(
        event_translation_events, model.rules, resolve_sinusoidal_const, expand_fn_cb);
    event_translation_events = expand_sinusoidal_assignment_rule_events(
        event_translation_events, model.rules, effective_t_end, resolve_sinusoidal_const, expand_fn_cb);
    auto affine_param_rates = resolve_affine_param_rate_rules();
    if (model.species.empty() && model.reactions.empty() && affine_param_rates.has_value()) {
        std::vector<std::string> pids;
        for (const auto& [pid, _] : model.parameters) pids.push_back(pid);
        if (auto lowered_static = expand_static_parameter_event_system(
                event_translation_events, effective_t_end, pids,
                resolve_event_parameter, *affine_param_rates, expand_fn_cb);
            lowered_static.has_value()) {
            event_translation_events = std::move(*lowered_static);
        }
    }

    auto fixed_target_value = [&](std::string_view var, const SBMLEvent* ev_ctx) -> std::optional<double> {
        std::string std_v = standardize_name(var);
        for (const auto& r : model.rules) {
            if ((r.variable.has_value() && standardize_name(*r.variable) == std_v) ||
                r.type == "algebraic") {
                return std::nullopt;
            }
        }
        for (const auto& oev : model.events) {
            if (ev_ctx != nullptr && same_sbml_event_content(oev, *ev_ctx)) continue;
            for (const auto& a : oev.assignments) {
                if (standardize_name(_event_assignment(a).first) == std_v) return std::nullopt;
            }
        }
        for (const auto& [sid, sp] : model.species) {
            if (standardize_name(sid) != std_v) continue;
            if (!sp.constant && !sp.boundary_condition) return std::nullopt;
            if (!sp.has_only_substance_units && !sp.compartment.empty()) {
                auto cit = model.compartments.find(sp.compartment);
                std::string comp_std = standardize_name(sp.compartment);
                if (cit == model.compartments.end() || !cit->second.constant) return std::nullopt;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && standardize_name(*r.variable) == comp_std) return std::nullopt;
                }
                for (const auto& ia : model.initial_assignments) {
                    if (standardize_name(ia.symbol) == comp_std) return std::nullopt;
                }
                for (const auto& oev : model.events) {
                    for (const auto& a : oev.assignments) {
                        if (standardize_name(_event_assignment(a).first) == comp_std) return std::nullopt;
                    }
                }
            }
            return resolve_initial_event_value(sp.id);
        }
        for (const auto& [pid, p] : model.parameters) {
            if (standardize_name(pid) != std_v) continue;
            if (!p.constant) return std::nullopt;
            return resolve_initial_event_value(pid);
        }
        return std::nullopt;
    };

    auto event_is_proven_noop = [&](const SBMLEvent& ev) -> bool {
        if (ev.assignments.empty()) return false;
        for (const auto& a : ev.assignments) {
            auto ea_pair = _event_assignment(a);
            const auto& var = ea_pair.first;
            const auto& expr = ea_pair.second;
            auto fixed = fixed_target_value(var, &ev);
            if (!fixed.has_value()) return false;
            auto val = fold_numeric(trim_str(expr), [&](std::string_view id_s) -> std::optional<double> {
                std::string id(id_s);
                auto pit = model.parameters.find(id);
                if (pit != model.parameters.end() && pit->second.constant) return pit->second.value;
                return std::nullopt;
            });
            if (!val.has_value() || std::abs(*val - *fixed) > 1e-12) return false;
        }
        return true;
    };

    {
        std::vector<SBMLEvent> active_evs;
        for (auto& ev : event_translation_events) {
            if (!event_is_proven_noop(ev)) active_evs.push_back(std::move(ev));
        }
        event_translation_events = std::move(active_evs);
    }

    std::vector<SBMLEvent> native_selected_events, scheduled_event_candidates, native_event_candidates;
    if (native_event_ids.has_value() && !native_event_ids->empty()) {
        for (const auto& ev : event_translation_events) {
            if (native_event_ids->count(ev.id) > 0) native_selected_events.push_back(ev);
            else scheduled_event_candidates.push_back(ev);
        }
    } else {
        scheduled_event_candidates = event_translation_events;
    }
    native_event_candidates = native_event_ids.has_value()
        ? native_selected_events : event_translation_events;

    std::set<std::string> ev_targets_cur, rule_targets_cur;
    for (const auto& ev : event_translation_events) {
        for (const auto& a : ev.assignments) {
            ev_targets_cur.insert(standardize_name(_event_assignment(a).first));
        }
    }
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && !r.variable->empty()) rule_targets_cur.insert(standardize_name(*r.variable));
    }
    bool has_rate_rule_any = false, has_alg_rule_any = false;
    for (const auto& r : model.rules) {
        if (r.type == "rate") has_rate_rule_any = true;
        if (r.type == "algebraic") has_alg_rule_any = true;
    }
    bool ev_rule_overlap = false;
    for (const auto& et : ev_targets_cur) if (rule_targets_cur.count(et) > 0) { ev_rule_overlap = true; break; }
    bool all_time_thresh = true;
    for (const auto& ev : event_translation_events) {
        if (!parse_time_threshold(ev.trigger).has_value()) { all_time_thresh = false; break; }
    }
    bool static_event_state = model.reactions.empty() && model.initial_assignments.empty() &&
                              !has_rate_rule_any && !ev_rule_overlap &&
                              (model.rules.empty() || all_time_thresh);

    auto resolve_periodic_rate_rule_expr = [&](std::string_view id_sv) -> std::optional<std::string> {
        std::string std_id = standardize_name(id_sv);
        std::vector<const SBMLRule*> mrules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && !r.variable->empty() && standardize_name(*r.variable) == std_id) {
                mrules.push_back(&r);
            }
        }
        if (mrules.size() == 1 && mrules[0]->type == "rate") {
            return extend_function(mrules[0]->math, model.function_definitions);
        }
        if (!mrules.empty()) return std::nullopt;
        std::string sp_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { sp_id = sid; break; }
        }
        if (sp_id.empty()) return std::nullopt;
        const auto& sp = model.species.at(sp_id);
        if (sp.constant || sp.boundary_condition || has_alg_rule_any ||
            has_package_warning(model, "fbc")) {
            return std::nullopt;
        }
        for (const auto& ia : model.initial_assignments) {
            if (standardize_name(ia.symbol) == std_id) return std::nullopt;
        }
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) {
                if (standardize_name(a.variable) == std_id) return std::nullopt;
            }
        }
        std::vector<std::string> rate_terms;
        bool affects = false;
        for (const auto& [_, rxn] : model.reactions) {
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty())) {
                for (const auto& ref : rxn.reactants) if (ref.species == sp_id) return std::nullopt;
                for (const auto& ref : rxn.products) if (ref.species == sp_id) return std::nullopt;
            }
            std::vector<std::string> net_terms;
            auto scan = [&](double sgn, const std::vector<SBMLSpeciesReference>& refs) -> bool {
                for (const auto& ref : refs) {
                    if (ref.species != sp_id) continue;
                    affects = true;
                    std::string coeff;
                    if (ref.variable_stoichiometry) {
                        coeff = trim_str(ref.stoichiometry_math);
                        if (coeff.empty()) coeff = trim_str(ref.id.value_or(""));
                        if (coeff.empty()) return false;
                    } else {
                        if (!std::isfinite(ref.stoichiometry)) return false;
                        coeff = repr_double_py(ref.stoichiometry);
                    }
                    net_terms.push_back("(" + repr_double_py(sgn) + " * (" + coeff + "))");
                }
                return true;
            };
            if (!scan(-1.0, rxn.reactants) || !scan(1.0, rxn.products)) return std::nullopt;
            if (net_terms.empty()) continue;
            std::string kexpr = rxn.kinetic_law.has_value() ? trim_str(rxn.kinetic_law->math) : "";
            if (kexpr.empty()) return std::nullopt;
            kexpr = extend_function(kexpr, model.function_definitions);
            if (rxn.kinetic_law.has_value()) {
                for (const auto& lp : rxn.kinetic_law->local_parameters) {
                    if (!lp.id.empty() && std::isfinite(lp.value)) {
                        kexpr = replace_word(kexpr, lp.id, repr_double_py(lp.value));
                    }
                }
            }
            std::string nc;
            for (std::size_t i = 0; i < net_terms.size(); ++i) {
                if (i > 0) nc += " + ";
                nc += net_terms[i];
            }
            rate_terms.push_back("((" + nc + ") * (" + kexpr + "))");
        }
        if (!affects) return std::nullopt;
        std::string expr = "0";
        if (!rate_terms.empty()) {
            expr.clear();
            for (std::size_t i = 0; i < rate_terms.size(); ++i) {
                if (i > 0) expr += " + ";
                expr += rate_terms[i];
            }
        }
        if ((sp.conversion_factor.has_value() && !sp.conversion_factor->empty()) ||
            (model.conversion_factor.has_value() && !model.conversion_factor->empty())) return std::nullopt;
        if (!sp.has_only_substance_units) {
            auto cit = model.compartments.find(sp.compartment);
            if (cit == model.compartments.end() || !cit->second.constant ||
                !std::isfinite(cit->second.size) || cit->second.size == 0.0) {
                return std::nullopt;
            }
            std::string cstd = standardize_name(sp.compartment);
            for (const auto& r : model.rules) {
                if (r.variable.has_value() && standardize_name(*r.variable) == cstd) return std::nullopt;
            }
            for (const auto& ev : model.events) {
                for (const auto& a : ev.assignments) {
                    if (standardize_name(a.variable) == cstd) return std::nullopt;
                }
            }
            expr = "(" + expr + ") / (" + repr_double_py(cit->second.size) + ")";
        }
        return expr;
    };

    auto resolve_species_conc_volume = [&](std::string_view sp_id_sv,
                                           const SBMLEvent& ev_ctx,
                                           double time_v) -> std::optional<double> {
        std::string std_id = standardize_name(sp_id_sv);
        std::string res_id;
        for (const auto& [sid, _] : model.species) {
            if (standardize_name(sid) == std_id) { res_id = sid; break; }
        }
        if (res_id.empty()) return 1.0;
        const auto& sp = model.species.at(res_id);
        if (sp.has_only_substance_units || sp.compartment.empty()) return 1.0;
        const std::string& comp_id = sp.compartment;
        auto cit = model.compartments.find(comp_id);
        if (cit == model.compartments.end() || cit->second.spatial_dimensions == 0) return 1.0;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == comp_id && r.type == "assignment") {
                return std::nullopt;
            }
        }
        for (const auto& oev : model.events) {
            if (same_sbml_event_content(oev, ev_ctx)) continue;
            for (const auto& a : oev.assignments) if (a.variable == comp_id) return std::nullopt;
        }
        std::vector<const SBMLRule*> rrules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == comp_id && r.type == "rate") {
                rrules.push_back(&r);
            }
        }
        double vol = 1.0;
        if (!rrules.empty()) {
            if (rrules.size() != 1) return std::nullopt;
            auto traj = resolve_affine_event_rate(comp_id, &ev_ctx, false);
            if (!traj.has_value()) return std::nullopt;
            vol = traj->first + traj->second * time_v;
        } else {
            bool has_ia = false;
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol == comp_id) { has_ia = true; break; }
            }
            if (has_ia) {
                auto iv = resolve_initial_event_value(comp_id);
                if (!iv.has_value()) return std::nullopt;
                vol = *iv;
            } else {
                vol = cit->second.size;
            }
        }
        if (!std::isfinite(vol) || vol == 0.0) return std::nullopt;
        return vol;
    };

    auto lowerable_sp_ar = _lowerable_species_assignment_rules(model);
    std::set<std::string> lowerable_sp_ar_std;
    for (const auto& [k, _] : lowerable_sp_ar) lowerable_sp_ar_std.insert(standardize_name(k));
    std::set<std::string> model_sp_std;
    for (const auto& [sid, _] : model.species) model_sp_std.insert(standardize_name(sid));
    std::set<std::string> explicit_rr_ids;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !r.variable->empty()) {
            std::string t = trim_str(r.math);
            if (!t.empty() && t != "0" && t != "0.0" && t != "-0" && t != "-0.0") {
                explicit_rr_ids.insert(standardize_name(*r.variable));
            }
        }
    }
    bool has_rxn_reading_rr = false;
    if (!model.reactions.empty() && !explicit_rr_ids.empty()) {
        for (const auto& [_, rxn] : model.reactions) {
            auto chk = [&](std::string_view s) {
                if (explicit_rr_ids.count(standardize_name(s)) > 0) has_rxn_reading_rr = true;
            };
            for (const auto& r : rxn.reactants) if (!r.species.empty()) chk(r.species);
            for (const auto& p : rxn.products) if (!p.species.empty()) chk(p.species);
            for (const auto& m : rxn.modifiers) if (!m.empty()) chk(m);
            if (rxn.kinetic_law.has_value()) {
                std::string exp_m = extend_function(rxn.kinetic_law->math, model.function_definitions);
                for (const auto& tok : expr_identifiers(exp_m)) chk(tok);
            }
            if (has_rxn_reading_rr) break;
        }
    }

    EventTranslationContext ctx;
    ctx.resolve_species_pattern = [&](const std::string& id) -> std::optional<std::string> {
        if (auto it = species_to_pattern.find(id); it != species_to_pattern.end()) return it->second;
        return std::nullopt;
    };
    ctx.resolve_param = resolve_event_parameter;
    ctx.seed = requested_simulation_seed(actions);
    ctx.is_param = [&](const std::string& id) {
        return model.parameters.contains(id) || event_species_ref_targets.count(id) > 0;
    };
    ctx.resolve_constant = resolve_constant;
    ctx.expand_functions = expand_fn_cb;
    ctx.is_compartment = [&](const std::string& id) { return model.compartments.contains(id); };
    ctx.resolve_static_compartment_volume = resolve_static_compartment_volume;
    ctx.resolve_initial_value = resolve_initial_event_value;
    ctx.resolve_rate_rule_expression_for_event =
        [&](const std::string& id, const SBMLEvent&) { return resolve_periodic_rate_rule_expr(id); };
    ctx.resolve_affine_rate = [&](const std::string& id) {
        return resolve_affine_event_rate(id, nullptr, false);
    };
    ctx.resolve_affine_rate_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_affine_event_rate(id, &ev, false);
    };
    ctx.resolve_affine_priority_rate = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_affine_event_rate(id, &ev, true);
    };
    ctx.resolve_exponential_rate = [&](const std::string& id) {
        return resolve_exponential_event_rate(id, nullptr);
    };
    ctx.resolve_exponential_rate_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_exponential_event_rate(id, &ev);
    };
    ctx.resolve_square_linear_rate_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_square_linear_event_rate(id, ev);
    };
    ctx.resolve_species_volume_change_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_species_volume_change_for_event(id, ev);
    };
    ctx.resolve_event_volume_assignment_targets = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_event_volume_assignment_targets(id, ev);
    };
    ctx.resolve_compartment_state_pattern = [&](const std::string& cid) -> std::optional<std::string> {
        if (rate_ruled_compartment_ids.count(cid) == 0) return std::nullopt;
        if (auto it = species_to_pattern.find(cid); it != species_to_pattern.end()) return it->second;
        return std::nullopt;
    };
    ctx.resolve_species_concentration_volume = [&](const std::string& sid, const SBMLEvent& ev, double t) {
        return resolve_species_conc_volume(sid, ev, t);
    };
    ctx.resolve_quadratic_rate_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_quadratic_event_rate(id, ev, nullptr);
    };
    ctx.resolve_quadratic_state_values_for_event =
        [&](const std::string& id, double val, const SBMLEvent& ev) {
        return resolve_quadratic_event_state_values(id, val, ev, nullptr);
    };
    ctx.resolve_quadratic_rate_from_state =
        [&](const std::string& id, const SBMLEvent& ev, const std::unordered_map<std::string, double>& sv) {
        return resolve_quadratic_event_rate(id, ev, &sv);
    };
    ctx.resolve_quadratic_state_values_from_state =
        [&](const std::string& id, double val, const SBMLEvent& ev,
            const std::unordered_map<std::string, double>& sv) {
        return resolve_quadratic_event_state_values(id, val, ev, &sv);
    };
    ctx.resolve_reaction_rate_for_event = [&](const std::string& id, const SBMLEvent& ev) {
        return resolve_event_reaction_rate(id, ev, false, nullptr);
    };
    ctx.resolve_priority_reaction_rate_for_event =
        [&](const std::string& id, const SBMLEvent& ev, const std::unordered_map<std::string, double>* sv) {
        return resolve_event_reaction_rate(id, ev, true, sv);
    };
    ctx.resolve_priority_assignment_value =
        [&](const std::string& id, double t, const SBMLEvent& ev,
            const std::unordered_map<std::string, double>& sv) {
        std::set<std::string> act;
        return resolve_priority_assignment_value(id, t, ev, sv, act, true);
    };
    ctx.resolve_assignment_rule_value_for_event =
        [&](const std::string& id, double t, const SBMLEvent& ev,
            const std::unordered_map<std::string, double>& sv) {
        std::set<std::string> act;
        return resolve_priority_assignment_value(id, t, ev, sv, act, false);
    };
    ctx.resolve_priority_initial_parameter_value = resolve_priority_initial_parameter_value;
    ctx.resolve_rate_reset = resolve_rate_event_reset;
    ctx.resolve_rate_rule_state_pattern = [&](const std::string& id) -> std::optional<std::string> {
        if (synthetic_rate_rule_variables.count(id) == 0) return std::nullopt;
        if (auto it = species_to_pattern.find(id); it != species_to_pattern.end()) return it->second;
        return std::nullopt;
    };
    ctx.static_event_state = static_event_state;
    ctx.resolve_first_order_cycle_event_system = resolve_first_order_cycle_event_system;
    ctx.resolve_first_order_transfer_event_system = resolve_first_order_transfer_event_system;
    ctx.resolve_first_order_chain_event_system = resolve_first_order_chain_event_system;
    ctx.resolve_native_state = resolve_native_state;
    ctx.resolve_native_parameter = resolve_native_parameter;
    ctx.resolve_native_assignment_function = [&](const std::string& id) -> std::optional<std::string> {
        // A reaction id denotes its instantaneous flux (SBML L3 Core 4.11).
        // Use the writer's actual function name, including any collision suffix.
        auto rate = model.reaction_rate_functions.find(id);
        if (rate != model.reaction_rate_functions.end()) {
            return rate->second + "()";
        }
        std::string std_id = standardize_name(id);
        if (lowerable_sp_ar_std.count(std_id) > 0) {
            return (observable_rule_variables.count(id) > 0 || observable_rule_variables.count(std_id) > 0)
                ? std_id : (std_id + "()");
        }
        for (const auto& r : model.rules) {
            if (r.type == "assignment" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id &&
                synthetic_rate_rule_variables.count(std_id) == 0 &&
                model_sp_std.count(std_id) == 0) {
                return (observable_rule_variables.count(id) > 0 || observable_rule_variables.count(std_id) > 0)
                    ? std_id : (std_id + "()");
            }
        }
        return std::nullopt;
    };
    ctx.resolve_explicit_rate_rule_expression = [&](const std::string& id) -> std::optional<std::string> {
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.type == "rate" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id) {
                return extend_function(r.math, model.function_definitions);
            }
        }
        return std::nullopt;
    };
    ctx.has_reactions = !model.reactions.empty();
    ctx.has_reaction_reading_rate_rule = has_rxn_reading_rr;
    ctx.resolve_compartment_volume_rescales =
        [&](const std::string&, const SBMLEvent&, double, double, const std::set<std::string>&) {
        return std::vector<std::tuple<std::string, std::string, double>>{};
    };
    ctx.delayed_volume_snapshots = delayed_volume_snapshots;
    ctx.or_trigger_vars = or_trigger_vars;
    ctx.resolve_assignment_rule_expression = [&](const std::string& id) -> std::optional<std::string> {
        // Check the kinetic law for state/time dependencies and root safety
        // just as we check the body of an assignment function.
        if (model.reaction_rate_functions.contains(id)) {
            return _prepared_kinetic_math(model.reactions.at(id), std::as_const(model), true, id);
        }
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.type == "assignment" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id) {
                return extend_function(r.math, model.function_definitions);
            }
        }
        for (const auto& r : _assignment_rules_for_writer(model)) {
            if (r.type == "assignment" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id) {
                return extend_function(r.math, model.function_definitions);
            }
        }
        for (const auto& [_, r] : lowerable_sp_ar) {
            if (r.type == "assignment" && r.variable.has_value() &&
                standardize_name(*r.variable) == std_id) {
                return extend_function(r.math, model.function_definitions);
            }
        }
        return std::nullopt;
    };
    ctx.is_algebraic_state = [&](const std::string& id) -> bool {
        std::string std_id = standardize_name(id);
        for (const auto& r : model.rules) {
            if (r.type == "algebraic") {
                for (const auto& tok : expr_identifiers(r.math)) {
                    if (standardize_name(tok) == std_id) return true;
                }
            }
        }
        return false;
    };
    ctx.is_compile_time_constant = is_compile_time_constant;
    ctx.unapplied_algebraic_rule = has_alg_rule_any && !native_dae_runtime;
    ctx.method = contains_ssa_action_ci(actions) ? "ssa" : "ode";
    ctx.base_t_end = effective_t_end;
    ctx.base_steps = std::max(1, static_cast<int>(n_steps));
    ctx.horizon_specified = horizon_specified;

    EventTranslationResult event_result;
    if (force_all_native_events) {
        if (native_dae_runtime) {
            for (const auto& ev : event_translation_events) {
                event_result.untranslated.emplace_back(ev, "native event runtime");
            }
        } else {
            std::optional<EventTranslationResult> sched_res;
            if (!scheduled_event_candidates.empty()) {
                sched_res = synthesize_event_actions(scheduled_event_candidates, ctx);
            }
            std::vector<SBMLEvent> native_cands = native_event_candidates;
            std::vector<std::size_t> known_indices;
            auto is_known = [&](const SBMLEvent& ev) {
                for (const auto& nc : native_cands) {
                    if (same_sbml_event_content(nc, ev)) return true;
                }
                return false;
            };
            if (sched_res.has_value()) {
                for (const auto& [ev, _r] : sched_res->untranslated) {
                    if (!is_known(ev)) native_cands.push_back(ev);
                }
                event_result.actions_block = sched_res->actions_block;
                event_result.scheduled_times = sched_res->scheduled_times;
            }
            for (const auto& ev : native_cands) {
                event_result.untranslated.emplace_back(ev, "native event runtime");
            }
        }
    } else if (native_dae_runtime) {
        for (const auto& ev : event_translation_events) {
            event_result.untranslated.emplace_back(ev, "event routed to native BNG3 event runtime");
        }
    } else {
        event_result = synthesize_event_actions(scheduled_event_candidates, ctx);
    }

    std::string native_event_block;
    std::string native_event_refusal;
    int native_event_count = 0;

    if (!event_result.untranslated.empty()) {
        std::vector<SBMLEvent> native_events;
        native_events.reserve(event_result.untranslated.size());
        for (const auto& [ev, _] : event_result.untranslated) native_events.push_back(ev);
        const bool has_scheduled_actions =
            event_result.actions_block.has_value() && !event_result.actions_block->empty();
        EventTranslationContext native_ctx = ctx;
        if (has_scheduled_actions) {
            native_ctx.scheduled_events_present = true;
            native_ctx.scheduled_execution_times = event_result.scheduled_times;
        }
        auto native_lowering = lower_native_events(native_events, native_ctx);
        if (native_lowering.block.has_value()) native_event_block = *native_lowering.block;
        if (native_lowering.reason.has_value()) native_event_refusal = *native_lowering.reason;
        if (!native_event_block.empty()) {
            // Unify scheduled and native events into one native bng3_events block
            // whenever splitting across imperative actions and bng3_events would
            // break SBML semantics:
            //   1. A scheduled event fires at t=0 (imperative actions before
            //      simulate() would mutate initial state before native t=0
            //      cascades evaluate).
            //   2. A scheduled event specifies an explicit <priority> (imperative
            //      actions always precede native events at shared timestamps,
            //      inverting SBML priority order).
            bool unified_native = false;
            if (has_scheduled_actions && !event_translation_events.empty()) {
                bool has_t0_scheduled = false;
                for (double st : event_result.scheduled_times) {
                    if (std::abs(st) <= 1e-15) {
                        has_t0_scheduled = true;
                        break;
                    }
                }
                bool has_scheduled_priority = false;
                for (const auto& ev : event_translation_events) {
                    if (ev.priority.has_value() && !ev.priority->empty()) {
                        bool is_native = false;
                        for (const auto& nev : native_events) {
                            if (same_sbml_event_content(nev, ev)) {
                                is_native = true;
                                break;
                            }
                        }
                        if (!is_native) {
                            has_scheduled_priority = true;
                            break;
                        }
                    }
                }
                if (has_t0_scheduled || has_scheduled_priority) {
                    auto all_native = lower_native_events(event_translation_events, ctx);
                    if (all_native.block.has_value() && !all_native.block->empty()) {
                        native_event_block = *all_native.block;
                        native_event_refusal.clear();
                        native_event_count = static_cast<int>(event_translation_events.size());
                        event_result.actions_block.reset();
                        event_result.scheduled_times.clear();
                        event_result.converted = 0;
                        event_result.untranslated.clear();
                        unified_native = true;
                    }
                }
            }
            if (!unified_native) {
                native_event_count = static_cast<int>(native_events.size());
            }
        } else {
            auto all_native = lower_native_events(native_event_candidates, ctx);
            if (all_native.block.has_value() && !all_native.block->empty()) {
                native_event_block = *all_native.block;
                native_event_refusal.clear();
                native_event_count = static_cast<int>(native_event_candidates.size());
                event_result.actions_block.reset();
                event_result.scheduled_times.clear();
                event_result.converted = 0;
                event_result.untranslated.clear();
            }
        }

        std::string meth_ctx = to_lower_str(ctx.method.empty() ? "ode" : ctx.method);
        bool is_ode_method = (meth_ctx != "ssa" && meth_ctx != "stochastic");
        struct TrigOscSpec {
            std::string var;
            std::string fn;
            double omega;
            double phase;
            std::string eff_op;
            double thresh;
        };
        std::map<std::pair<std::string, std::string>, TrigOscSpec> trig_osc_specs;
        std::vector<std::string> trig_osc_vars;
        if (is_ode_method && allow_event_parameter_promotion) {
            for (std::size_t ev_idx = 0; ev_idx < event_translation_events.size(); ++ev_idx) {
                const auto& ev = event_translation_events[ev_idx];
                auto pt = extract_periodic_trig_trigger(ev.trigger, ctx);
                if (!pt.has_value()) continue;
                auto ev_key = std::make_pair(ev.id, ev.trigger);
                if (trig_osc_specs.count(ev_key) > 0) continue;
                std::string osc_v = "__trig_osc_" + std::to_string(ev_idx);
                trig_osc_specs[ev_key] = {osc_v, pt->trig_fn, pt->omega, pt->phase, pt->op, pt->threshold};
                trig_osc_vars.push_back(osc_v);
            }
        }

        if ((native_event_block.empty() || !trig_osc_specs.empty()) &&
            allow_event_parameter_promotion) {
            auto is_promotable = [&](std::string_view id_sv) -> bool {
                std::string std_id = standardize_name(id_sv);
                auto has_assign_or_rate = [&]() {
                    for (const auto& r : model.rules) {
                        if (r.variable.has_value() && standardize_name(*r.variable) == std_id &&
                            (r.type == "assignment" || r.type == "rate")) {
                            return true;
                        }
                    }
                    return false;
                };
                for (const auto& [_pid, p] : model.parameters) {
                    if (standardize_name(_pid) == std_id) {
                        return !p.constant && !has_assign_or_rate();
                    }
                }
                for (const auto& [_cid, c] : model.compartments) {
                    if (standardize_name(_cid) == std_id) {
                        return !c.constant && c.spatial_dimensions != 0 && !has_assign_or_rate();
                    }
                }
                for (const auto& [_sid, sp] : model.species) {
                    if (standardize_name(_sid) == std_id) {
                        return sp.boundary_condition && !sp.constant && !has_assign_or_rate();
                    }
                }
                for (const auto& [_, rxn] : model.reactions) {
                    auto chk = [&](const std::vector<SBMLSpeciesReference>& refs) {
                        for (const auto& ref : refs) {
                            if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == std_id &&
                                !ref.constant && ref.stoichiometry_math.empty() &&
                                std::isfinite(ref.stoichiometry)) {
                                return true;
                            }
                        }
                        return false;
                    };
                    if (chk(rxn.reactants) || chk(rxn.products)) return !has_assign_or_rate();
                }
                return false;
            };

            std::set<std::string> assigned_params;
            for (const auto& ev : native_events) {
                for (const auto& a : ev.assignments) {
                    if (!a.variable.empty() && is_promotable(a.variable)) {
                        assigned_params.insert(a.variable);
                    }
                }
            }
            auto ev_ref_std = [](const SBMLEvent& ev) {
                std::set<std::string> refs;
                auto scan = [&](std::string_view expr) {
                    for (const auto& tok : expr_identifiers(expr)) refs.insert(standardize_name(tok));
                };
                scan(ev.trigger);
                if (ev.delay.has_value()) scan(*ev.delay);
                if (ev.priority.has_value()) scan(*ev.priority);
                for (const auto& a : ev.assignments) scan(_event_assignment(a).second);
                return refs;
            };
            std::set<std::string> native_ref_std;
            for (const auto& ev : native_events) {
                bool has_time_tok = false;
                for (const auto& tok : expr_identifiers(ev.trigger)) {
                    if (to_lower_str(tok) == "time") { has_time_tok = true; break; }
                }
                if (!has_time_tok) {
                    for (const auto& s : ev_ref_std(ev)) native_ref_std.insert(s);
                }
            }
            std::set<std::string> already_prom_std;
            for (const auto& v : assigned_params) already_prom_std.insert(standardize_name(v));
            std::vector<SBMLEvent> cascading_siblings;
            std::vector<const SBMLEvent*> casc_seen;
            for (const auto& nev : native_events) casc_seen.push_back(&nev);
            auto in_casc_seen = [&](const SBMLEvent& ev) {
                for (const SBMLEvent* seen : casc_seen) if (same_sbml_event_content(*seen, ev)) return true;
                for (const auto& cs : cascading_siblings) if (same_sbml_event_content(cs, ev)) return true;
                return false;
            };
            bool changed = true;
            while (changed) {
                changed = false;
                for (const auto& ev : event_translation_events) {
                    if (in_casc_seen(ev)) continue;
                    std::vector<std::string> matched_vars;
                    for (const auto& a : ev.assignments) {
                        if (!a.variable.empty()) {
                            std::string sv = standardize_name(a.variable);
                            if (native_ref_std.count(sv) > 0 && already_prom_std.count(sv) == 0 &&
                                is_promotable(a.variable)) {
                                matched_vars.push_back(a.variable);
                            }
                        }
                    }
                    if (!matched_vars.empty()) {
                        for (const auto& v : matched_vars) {
                            assigned_params.insert(v);
                            already_prom_std.insert(standardize_name(v));
                        }
                        cascading_siblings.push_back(ev);
                        for (const auto& s : ev_ref_std(ev)) native_ref_std.insert(s);
                        changed = true;
                    }
                }
            }
            std::set<std::string> native_conc_comps;
            for (const auto& ev : native_events) {
                for (const auto& a : ev.assignments) {
                    if (a.variable.empty()) continue;
                    std::string sv = standardize_name(a.variable);
                    for (const auto& [sid, sp] : model.species) {
                        if (standardize_name(sid) == sv) {
                            if (!sp.has_only_substance_units && !sp.compartment.empty()) {
                                native_conc_comps.insert(standardize_name(sp.compartment));
                            }
                            break;
                        }
                    }
                }
            }
            if (!native_conc_comps.empty()) {
                for (const auto& ev : event_translation_events) {
                    for (const auto& a : ev.assignments) {
                        if (!a.variable.empty() &&
                            native_conc_comps.count(standardize_name(a.variable)) > 0 &&
                            is_promotable(a.variable)) {
                            assigned_params.insert(a.variable);
                        }
                    }
                }
            }
            std::set<std::string> already_prom;
            for (const auto& v : promoted_event_parameters) already_prom.insert(standardize_name(v));
            std::set<std::string> filtered_assigned;
            for (const auto& v : assigned_params) {
                if (already_prom.count(standardize_name(v)) == 0) filtered_assigned.insert(v);
            }
            assigned_params = std::move(filtered_assigned);

            std::set<std::string> assign_ruled_comp_std;
            for (const auto& r : model.rules) {
                if (r.type == "assignment" && r.variable.has_value() && !r.variable->empty() &&
                    !r.math_from_empty_boolean) {
                    std::string rstd = standardize_name(*r.variable);
                    for (const auto& [cid, _] : model.compartments) {
                        if (standardize_name(cid) == rstd) { assign_ruled_comp_std.insert(rstd); break; }
                    }
                }
            }
            std::set<std::string> dyn_comp_std = assign_ruled_comp_std;
            for (const auto& cid : rate_ruled_compartment_ids) dyn_comp_std.insert(standardize_name(cid));
            for (const auto& v : assigned_params) dyn_comp_std.insert(standardize_name(v));

            std::map<std::tuple<std::string, std::string, std::string>,
                     std::pair<std::string, std::vector<std::string>>> delayed_snap_map;
            std::vector<std::string> delayed_snap_vars;
            for (std::size_t ev_idx = 0; ev_idx < event_translation_events.size(); ++ev_idx) {
                const auto& ev = event_translation_events[ev_idx];
                std::string dtxt = trim_str(ev.delay.value_or(""));
                if (dtxt.empty()) continue;
                if (auto dv = parse_numeric_lit(dtxt); dv.has_value() && *dv == 0.0) continue;
                if (ev.use_values_from_trigger_time == std::optional<bool>(false)) continue;
                bool assigns_dyn_conc = false;
                for (const auto& a : ev.assignments) {
                    std::string vstd = standardize_name(a.variable);
                    for (const auto& [sid, sp] : model.species) {
                        if (standardize_name(sid) == vstd) {
                            if (!sp.has_only_substance_units && !sp.compartment.empty() &&
                                dyn_comp_std.count(standardize_name(sp.compartment)) > 0) {
                                auto cit = model.compartments.find(sp.compartment);
                                if (cit == model.compartments.end() || cit->second.spatial_dimensions != 0) {
                                    assigns_dyn_conc = true;
                                }
                            }
                            break;
                        }
                    }
                    if (assigns_dyn_conc) break;
                }
                if (!assigns_dyn_conc) continue;
                auto ev_key = std::make_tuple(ev.id, ev.trigger, ev.delay.value_or(""));
                if (delayed_snap_map.count(ev_key) > 0) continue;
                std::string arm_v = "__ev_arm_" + std::to_string(ev_idx);
                std::vector<std::string> snap_vs;
                for (std::size_t a_idx = 0; a_idx < ev.assignments.size(); ++a_idx) {
                    snap_vs.push_back("__ev_snap_" + std::to_string(ev_idx) + "_" + std::to_string(a_idx));
                }
                delayed_snap_map[ev_key] = std::make_pair(arm_v, snap_vs);
                delayed_snap_vars.push_back(arm_v);
                delayed_snap_vars.insert(delayed_snap_vars.end(), snap_vs.begin(), snap_vs.end());
            }

            std::map<std::pair<std::string, std::string>,
                     std::pair<std::string, std::vector<std::string>>> or_trig_map;
            std::vector<std::string> or_trig_vars;
            for (std::size_t ev_idx = 0; ev_idx < event_translation_events.size(); ++ev_idx) {
                const auto& ev = event_translation_events[ev_idx];
                auto disj = parse_disjunctive_trigger_ast(ev.trigger, &ctx);
                if (!disj.has_value()) continue;
                auto ev_key = std::make_pair(ev.id, ev.trigger);
                if (or_trig_map.count(ev_key) > 0) continue;
                std::string gate_v = "__or_gate_" + std::to_string(ev_idx);
                std::vector<std::string> leaf_vs;
                for (std::size_t m = 0; m < disj->leaves.size(); ++m) {
                    leaf_vs.push_back("__or_p_" + std::to_string(ev_idx) + "_" + std::to_string(m));
                }
                or_trig_map[ev_key] = std::make_pair(gate_v, leaf_vs);
                or_trig_vars.push_back(gate_v);
                or_trig_vars.insert(or_trig_vars.end(), leaf_vs.begin(), leaf_vs.end());
            }

            if (!assigned_params.empty() || !delayed_snap_vars.empty() ||
                !or_trig_vars.empty() || !trig_osc_vars.empty()) {
                SBMLModel promoted_model = model;
                promoted_model.import_warnings = import_warnings_before_generation;
                for (const auto& [ev_key, spec] : trig_osc_specs) {
                    double init_val = (spec.fn == "sin")
                        ? (std::sin(spec.phase) + 2.0) : (std::cos(spec.phase) + 2.0);
                    std::string rate_math = (spec.fn == "sin")
                        ? ("(" + repr_double_py(spec.omega) + ") * cos((" +
                           repr_double_py(spec.omega) + ") * time + (" + repr_double_py(spec.phase) + "))")
                        : ("(" + repr_double_py(-spec.omega) + ") * sin((" +
                           repr_double_py(spec.omega) + ") * time + (" + repr_double_py(spec.phase) + "))");
                    if (!promoted_model.parameters.contains(spec.var)) {
                        SBMLParameter p;
                        p.id = spec.var;
                        p.value = init_val;
                        p.constant = false;
                        p.value_set = true;
                        promoted_model.parameters.insert_or_assign(spec.var, std::move(p));
                    }
                    {
                        SBMLRule r;
                        r.type = "rate";
                        r.variable = spec.var;
                        r.math = rate_math;
                        promoted_model.rules.push_back(std::move(r));
                    }
                    for (auto& pev : promoted_model.events) {
                        if (std::make_pair(pev.id, pev.trigger) == ev_key) {
                            pev.trigger = spec.eff_op + "(" + spec.var + ", " +
                                          repr_double_py(spec.thresh + 2.0) + ")";
                        }
                    }
                }
                for (const auto& variable : assigned_params) {
                    std::string var_std = standardize_name(variable);
                    if (!promoted_model.parameters.contains(variable) &&
                        !promoted_model.species.contains(variable) &&
                        !promoted_model.compartments.contains(variable)) {
                        const SBMLSpeciesReference* sr_ref = nullptr;
                        for (const auto& [_, rxn] : promoted_model.reactions) {
                            for (const auto& ref : rxn.reactants) {
                                if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == var_std) {
                                    sr_ref = &ref; break;
                                }
                            }
                            if (!sr_ref) {
                                for (const auto& ref : rxn.products) {
                                    if (ref.id.has_value() && !ref.id->empty() && standardize_name(*ref.id) == var_std) {
                                        sr_ref = &ref; break;
                                    }
                                }
                            }
                            if (sr_ref) break;
                        }
                        if (sr_ref != nullptr) {
                            SBMLParameter p;
                            p.id = variable;
                            p.value = std::isfinite(sr_ref->stoichiometry) ? sr_ref->stoichiometry : 1.0;
                            p.constant = false;
                            p.value_set = true;
                            promoted_model.parameters.insert_or_assign(variable, std::move(p));
                        }
                    }
                    std::string canon_var = variable;
                    for (const auto& [sid, _] : promoted_model.species) {
                        if (standardize_name(sid) == var_std) { canon_var = sid; break; }
                    }
                    {
                        SBMLRule r;
                        r.type = "rate";
                        r.variable = canon_var;
                        r.math = "0";
                        promoted_model.rules.push_back(std::move(r));
                    }
                }
                auto add_zero_rate_param = [&](const std::string& sv) {
                    if (!promoted_model.parameters.contains(sv)) {
                        SBMLParameter p;
                        p.id = sv;
                        p.value = 0.0;
                        p.constant = false;
                        p.value_set = true;
                        promoted_model.parameters.insert_or_assign(sv, std::move(p));
                    }
                    {
                        SBMLRule r;
                        r.type = "rate";
                        r.variable = sv;
                        r.math = "0";
                        promoted_model.rules.push_back(std::move(r));
                    }
                };
                for (const auto& sv : delayed_snap_vars) add_zero_rate_param(sv);
                for (const auto& sv : or_trig_vars) add_zero_rate_param(sv);

                std::set<std::string> prom_comp_std;
                for (const auto& v : assigned_params) {
                    std::string sv = standardize_name(v);
                    if (native_conc_comps.count(sv) > 0) prom_comp_std.insert(sv);
                }
                std::vector<SBMLEvent> prom_native_evs = native_events;
                auto in_pne = [&](const SBMLEvent& ev) {
                    for (const auto& p : prom_native_evs) {
                        if (same_sbml_event_content(p, ev)) return true;
                    }
                    return false;
                };
                for (const auto& ev : cascading_siblings) if (!in_pne(ev)) prom_native_evs.push_back(ev);
                for (const auto& ev : event_translation_events) {
                    if (in_pne(ev)) continue;
                    for (const auto& a : ev.assignments) {
                        if (prom_comp_std.count(standardize_name(a.variable)) > 0) {
                            prom_native_evs.push_back(ev);
                            break;
                        }
                    }
                }

                GenerateBnglOptions p_opts;
                p_opts.atomize = atomize;
                p_opts.actions = actions;
                p_opts.t_end = t_end;
                p_opts.n_steps = n_steps;
                p_opts.replace_loc_params = replace_loc_params;
                p_opts.native_dae_runtime = native_dae_runtime;
                p_opts.allow_event_parameter_promotion = false;
                p_opts.force_all_native_events = true;
                std::set<std::string> prom_set = assigned_params;
                prom_set.insert(delayed_snap_vars.begin(), delayed_snap_vars.end());
                prom_set.insert(or_trig_vars.begin(), or_trig_vars.end());
                prom_set.insert(trig_osc_vars.begin(), trig_osc_vars.end());
                p_opts.promoted_event_parameters = std::move(prom_set);
                if (native_dae_runtime) {
                    std::set<std::string> ids;
                    for (const auto& ev : event_translation_events) ids.insert(ev.id);
                    p_opts.native_event_ids = std::move(ids);
                } else {
                    p_opts.native_event_ids = native_event_ids_for_promotion(
                        event_translation_events, prom_native_evs, ctx);
                }
                p_opts.delayed_volume_snapshots = std::move(delayed_snap_map);
                p_opts.or_trigger_vars = std::move(or_trig_map);

                auto promoted = generate_bngl(
                    promoted_model, sct, molecule_types, seed_species, p_opts);
                if (promoted.bngl.find("begin bng3_events version 1") != std::string::npos) {
                    model.import_warnings = std::move(promoted_model.import_warnings);
                    model.reaction_rate_functions = std::move(promoted_model.reaction_rate_functions);
                    out.override_result = std::move(promoted);
                    return out;
                }
            }
        }
    }

    update_event_translation_warning(
        model,
        event_result.converted,
        event_result.untranslated,
        event_result.horizon_limited,
        native_event_block,
        native_event_count);

    out.native_event_block = std::move(native_event_block);
    out.actions_block = event_result.actions_block.value_or("");
    out.converted = event_result.converted;
    out.untranslated = std::move(event_result.untranslated);
    out.horizon_limited = event_result.horizon_limited;
    out.native_event_refusal = std::move(native_event_refusal);
    return out;
}

} // namespace

WriterHooks make_events_writer_hooks() {
    WriterHooks hooks;
    hooks.lower_bounded_delays = [](SBMLModel& model, double t_end) -> int {
        return lower_bounded_event_state_delays(model, t_end);
    };
    hooks.lower_events = lower_events_impl;
    return hooks;
}

} // namespace bng::atomizer


