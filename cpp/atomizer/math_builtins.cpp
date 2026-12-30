#include "atomizer/math_builtins.hpp"

#include <cctype>
#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace bng::atomizer {

namespace {

std::string join_args(const std::vector<std::string>& args) {
    std::string out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) out += ", ";
        out += args[i];
    }
    return out;
}

std::string trim_copy(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

std::string strip_outer_parens(std::string_view text) {
    std::string stripped = trim_copy(text);
    while (stripped.size() >= 2 && stripped.front() == '(' && stripped.back() == ')') {
        int depth = 0;
        bool balanced = true;
        for (std::size_t i = 0; i < stripped.size(); ++i) {
            if (stripped[i] == '(') {
                ++depth;
            } else if (stripped[i] == ')') {
                --depth;
            }
            if (depth == 0 && i + 1 < stripped.size()) {
                balanced = false;
                break;
            }
        }
        if (!balanced || depth != 0) break;
        stripped = trim_copy(std::string_view(stripped).substr(1, stripped.size() - 2));
    }
    return stripped;
}

std::optional<double> parse_numeric_literal(std::string_view text) {
    std::string candidate = strip_outer_parens(text);
    if (candidate.empty()) return std::nullopt;
    char* endptr = nullptr;
    double value = std::strtod(candidate.c_str(), &endptr);
    if (endptr == candidate.c_str() || *endptr != '\0') return std::nullopt;
    return std::isfinite(value) ? std::optional<double>(value) : std::nullopt;
}

std::function<std::string(const std::vector<std::string>&)> make_call_renderer(std::string name) {
    return [name = std::move(name)](const std::vector<std::string>& args) {
        return name + "(" + join_args(args) + ")";
    };
}

std::function<std::string(const std::vector<std::string>&)> make_unary_lower(
    std::string fallback_name, std::string prefix, std::string suffix) {
    return [fallback_name = std::move(fallback_name),
            prefix = std::move(prefix),
            suffix = std::move(suffix)](const std::vector<std::string>& args) {
        if (args.size() != 1) {
            return fallback_name + "(" + join_args(args) + ")";
        }
        return prefix + args[0] + suffix;
    };
}

std::function<std::string(const std::vector<std::string>&)> make_binary_lower(
    std::string name,
    std::string prefix,
    std::string mid,
    std::string suffix,
    std::string single_prefix = {},
    std::string single_suffix = {},
    bool has_single = false) {
    return [name = std::move(name),
            prefix = std::move(prefix),
            mid = std::move(mid),
            suffix = std::move(suffix),
            single_prefix = std::move(single_prefix),
            single_suffix = std::move(single_suffix),
            has_single](const std::vector<std::string>& args) {
        if (args.size() >= 2) {
            return prefix + args[0] + mid + args[1] + suffix;
        }
        if (args.size() == 1 && has_single) {
            return single_prefix + args[0] + single_suffix;
        }
        return name + "(" + join_args(args) + ")";
    };
}

std::function<std::optional<double>(const std::vector<double>&)> make_unary_eval(double (*fn)(double)) {
    return [fn](const std::vector<double>& vals) -> std::optional<double> {
        if (vals.size() != 1) return std::nullopt;
        double out = fn(vals[0]);
        return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
    };
}

std::optional<double> eval_abs(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double v = vals[0];
    double out = (v >= 0.0) ? v : -v;
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_exp(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double out = std::pow(TRUNCATED_E, vals[0]);
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_log(const std::vector<double>& vals) {
    if (vals.size() == 1) {
        if (vals[0] <= 0.0) return std::nullopt;
        double out = std::log(vals[0]);
        return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
    }
    if (vals.size() != 2) return std::nullopt;
    if (vals[0] <= 0.0 || vals[1] <= 0.0) return std::nullopt;
    double denom = std::log(vals[0]);
    if (denom == 0.0) return std::nullopt;
    double out = std::log(vals[1]) / denom;
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_log10(const std::vector<double>& vals) {
    if (vals.size() != 1 || vals[0] <= 0.0) return std::nullopt;
    double out = std::log(vals[0]) / TRUNCATED_LN10;
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_root(const std::vector<double>& vals) {
    double out = std::numeric_limits<double>::quiet_NaN();
    if (vals.size() == 1) {
        out = evaluate_real_root(2.0, vals[0]);
    } else if (vals.size() == 2) {
        out = evaluate_real_root(vals[0], vals[1]);
    } else {
        return std::nullopt;
    }
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_power(const std::vector<double>& vals) {
    if (vals.size() != 2) return std::nullopt;
    double a = vals[0];
    double b = vals[1];
    if (a < 0.0 && std::floor(b) != b) return std::nullopt;
    if (a == 0.0 && b < 0.0) return std::nullopt;
    double out = std::pow(a, b);
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_factorial(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double value = vals[0];
    if (!std::isfinite(value) || value < 0.0 || std::floor(value) != value) {
        return std::nullopt;
    }
    if (value > 170.0) return std::nullopt;
    double result = 1.0;
    for (double cur = 2.0; cur <= value; cur += 1.0) {
        result *= cur;
    }
    return std::isfinite(result) ? std::optional<double>(result) : std::nullopt;
}

std::function<std::optional<double>(const std::vector<double>&)> make_reciprocal_eval(double (*fn)(double)) {
    return [fn](const std::vector<double>& vals) -> std::optional<double> {
        if (vals.size() != 1) return std::nullopt;
        double denom = fn(vals[0]);
        if (denom == 0.0) return std::nullopt;
        double out = 1.0 / denom;
        return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
    };
}

std::function<std::optional<double>(const std::vector<double>&)> make_inverse_reciprocal_eval(double (*fn)(double)) {
    return [fn](const std::vector<double>& vals) -> std::optional<double> {
        if (vals.size() != 1 || vals[0] == 0.0) return std::nullopt;
        double out = fn(1.0 / vals[0]);
        return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
    };
}

std::optional<double> eval_cot(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double s = std::sin(vals[0]);
    if (s == 0.0) return std::nullopt;
    double out = std::cos(vals[0]) / s;
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_coth(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double x = vals[0];
    double out = 0.0;
    if (std::abs(x) > 700.0) {
        double th = std::tanh(x);
        if (th == 0.0) return std::nullopt;
        out = 1.0 / th;
    } else {
        double sh = std::sinh(x);
        if (sh == 0.0) return std::nullopt;
        out = std::cosh(x) / sh;
    }
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_arccot(const std::vector<double>& vals) {
    if (vals.size() != 1) return std::nullopt;
    double x = vals[0];
    double out = (x == 0.0) ? (3.141592653589793 / 2.0) : std::atan(1.0 / x);
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_quotient(const std::vector<double>& vals) {
    if (vals.size() != 2) return std::nullopt;
    double a = vals[0];
    double b = vals[1];
    if (!std::isfinite(a) || std::isnan(b) || b == 0.0) return std::nullopt;
    if (std::isinf(b) || a == 0.0) return 0.0;

    bool neg = (a < 0.0) != (b < 0.0);
    double sa = std::abs(a);
    double sb = std::abs(b);
    if (sa < sb) return 0.0;

    // Scale down if near DBL_MAX so fma(-q, sb, sa) never overflows.
    if (sa > 1e300) {
        sa *= 0.25;
        sb *= 0.25;
    }
    double q = std::trunc(sa / sb);
    if (!std::isfinite(q)) return std::nullopt;
    if (q < 9007199254740992.0) {
        double rem = std::fma(-q, sb, sa);
        if (rem < 0.0) {
            q -= 1.0;
        } else if (rem >= sb) {
            q += 1.0;
        }
    }
    double out = neg ? -q : q;
    if (out == 0.0) out = 0.0;
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::optional<double> eval_remainder(const std::vector<double>& vals) {
    if (vals.size() != 2) return std::nullopt;
    double a = vals[0];
    double b = vals[1];
    if (!std::isfinite(a) || !std::isfinite(b) || b == 0.0) return std::nullopt;
    double out = std::fmod(a, b);
    return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
}

std::string lower_abs_fn(const std::vector<std::string>& args) {
    if (args.size() != 1) return "abs(" + join_args(args) + ")";
    const std::string& arg = args[0];
    if (arg.find("distrib_") != std::string::npos) {
        return "abs(" + arg + ")";
    }
    return "if(" + arg + ">=0," + arg + ",-(" + arg + "))";
}

std::string lower_log_fn(const std::vector<std::string>& args) {
    if (args.size() >= 2) {
        return "(ln(" + args[1] + ")/ln(" + args[0] + "))";
    }
    if (args.size() == 1) {
        return "ln(" + args[0] + ")";
    }
    return "log(" + join_args(args) + ")";
}

std::string lower_root_fn(const std::vector<std::string>& args) {
    if (args.size() == 1) {
        return "((" + args[0] + ")^(1/2))";
    }
    if (args.size() != 2) {
        return "root(" + join_args(args) + ")";
    }
    const std::string& degree = args[0];
    const std::string& radicand = args[1];
    auto literal_degree = parse_numeric_literal(degree);
    if (literal_degree.has_value()) {
        double d = *literal_degree;
        if (d == 0.0) return "(0/0)";
        if (d == std::floor(d) && std::abs(d) < 9007199254740992.0 &&
            std::fmod(std::abs(d), 2.0) == 1.0) {
            return "if((" + radicand + ")<0,-((abs(" + radicand + "))^(1/(" + degree +
                   "))),((abs(" + radicand + "))^(1/(" + degree + "))))";
        }
        return "((" + radicand + ")^(1/(" + degree + ")))";
    }
    return "if((" + degree + ")==0,(0/(" + degree + ")),"
           "if((" + radicand + ")<0,"
           "if((floor(" + degree + ")==(" + degree + "))&&"
           "((abs(" + degree + ")-2*floor(abs(" + degree + ")/2))==1),"
           "-((abs(" + radicand + "))^(1/(" + degree + "))),"
           "((" + radicand + ")^(1/(" + degree + ")))),"
           "((" + radicand + ")^(1/(" + degree + ")))))";
}

MathBuiltin make_native(std::string name,
                        double (*fn)(double),
                        std::vector<std::string> mathml = {}) {
    if (mathml.empty()) mathml.push_back(name);
    return MathBuiltin{
        name,
        std::move(mathml),
        make_call_renderer(name),
        {},
        make_unary_eval(fn),
    };
}

bool is_ident_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

std::vector<std::string> split_call_arguments(std::string_view value) {
    std::vector<std::string> args;
    std::size_t start = 0;
    int depth = 0;
    for (std::size_t i = 0; i < value.size(); ++i) {
        char c = value[i];
        if (c == '(') ++depth;
        else if (c == ')') --depth;
        else if (c == ',' && depth == 0) {
            args.push_back(trim_copy(value.substr(start, i - start)));
            start = i + 1;
        }
    }
    args.push_back(trim_copy(value.substr(start)));
    return args;
}

template <typename Render>
std::string replace_calls(std::string expression, std::string_view name, Render render) {
    if (name.empty()) return expression;
    std::size_t cursor = 0;
    while (cursor < expression.size()) {
        std::size_t pos = expression.find(name, cursor);
        if (pos == std::string::npos) break;
        if (pos > 0 && is_ident_char(expression[pos - 1])) {
            cursor = pos + 1;
            continue;
        }
        std::size_t after = pos + name.size();
        if (after < expression.size() && is_ident_char(expression[after])) {
            cursor = after;
            continue;
        }
        std::size_t open = after;
        while (open < expression.size() && std::isspace(static_cast<unsigned char>(expression[open]))) {
            ++open;
        }
        if (open >= expression.size() || expression[open] != '(') {
            cursor = after;
            continue;
        }
        int depth = 0;
        std::size_t close = std::string::npos;
        for (std::size_t i = open; i < expression.size(); ++i) {
            if (expression[i] == '(') ++depth;
            else if (expression[i] == ')') {
                --depth;
                if (depth == 0) {
                    close = i;
                    break;
                }
            }
        }
        if (close == std::string::npos) break;
        std::vector<std::string> args = split_call_arguments(
            std::string_view(expression).substr(open + 1, close - open - 1));
        std::string replacement = render(args);
        if (replacement.empty()) {
            replacement = expression.substr(pos, close - pos + 1);
        }
        expression.replace(pos, close - pos + 1, replacement);
        cursor = pos + replacement.size();
    }
    return expression;
}

std::string replace_word(std::string s,
                         std::string_view word,
                         std::string_view replacement,
                         bool case_insensitive,
                         bool forbid_caret_after = false) {
    auto eq_char = [case_insensitive](char a, char b) {
        if (!case_insensitive) return a == b;
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    std::size_t pos = 0;
    while (pos + word.size() <= s.size()) {
        bool match = true;
        for (std::size_t k = 0; k < word.size(); ++k) {
            if (!eq_char(s[pos + k], word[k])) {
                match = false;
                break;
            }
        }
        if (!match) {
            ++pos;
            continue;
        }
        bool left_ok = (pos == 0) || !is_ident_char(s[pos - 1]);
        std::size_t after = pos + word.size();
        bool right_ok = (after == s.size()) || !is_ident_char(s[after]);
        if (left_ok && right_ok && forbid_caret_after) {
            std::size_t j = after;
            while (j < s.size() && std::isspace(static_cast<unsigned char>(s[j]))) ++j;
            if (j < s.size() && s[j] == '^') right_ok = false;
        }
        if (left_ok && right_ok) {
            s.replace(pos, word.size(), replacement);
            pos += replacement.size();
        } else {
            pos += word.size();
        }
    }
    return s;
}

} // namespace

std::vector<std::string> MathBuiltin::lowering_names() const {
    std::vector<std::string> out;
    out.push_back(name);
    for (const auto& s : mathml_names) {
        if (s != name) out.push_back(s);
    }
    return out;
}

std::string format_number_int(long long value) {
    return std::to_string(value);
}

std::string format_number(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value > 0.0 ? "inf" : "-inf";
    if (std::trunc(value) == value && std::abs(value) < 1e15) {
        if (value == 0.0) return "0";
        char buf[32];
        auto r = std::to_chars(buf, buf + sizeof(buf), static_cast<long long>(value));
        return std::string(buf, r.ptr);
    }

    char buf[64];
    auto r = bng::atomizer::double_to_chars_scientific(buf, buf + sizeof(buf), value);
    std::string_view sci(buf, static_cast<std::size_t>(r.ptr - buf));

    bool negative = false;
    if (!sci.empty() && sci.front() == '-') {
        negative = true;
        sci.remove_prefix(1);
    }
    std::size_t epos = sci.find('e');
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

double evaluate_real_root(double degree, double radicand) {
    if (!std::isfinite(degree) || !std::isfinite(radicand) || degree == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (radicand < 0.0) {
        if (degree == std::floor(degree) &&
            std::abs(degree) < 9007199254740992.0 &&
            std::fmod(std::abs(degree), 2.0) == 1.0) {
            if (degree == 3.0) {
                return std::cbrt(radicand);
            }
            return -std::pow(-radicand, 1.0 / degree);
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (radicand == 0.0) {
        return degree > 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
    }
    if (degree == 3.0) {
        return std::cbrt(radicand);
    }
    return std::pow(radicand, 1.0 / degree);
}

const std::vector<MathBuiltin>& math_builtins() {
    static const std::vector<MathBuiltin> kBuiltins = []() {
        std::vector<MathBuiltin> list;
        list.reserve(42);
        const std::string trunc_e_str = format_number(TRUNCATED_E);
        const std::string trunc_ln10_str = format_number(TRUNCATED_LN10);

        auto add_unary = [&](const char* name, const char* mathml,
                             const char* prefix, const char* suffix,
                             std::function<std::optional<double>(const std::vector<double>&)> eval) {
            list.push_back({name, {mathml}, make_call_renderer(name),
                            make_unary_lower(name, prefix, suffix), std::move(eval)});
        };

        list.push_back({"pow", {"pow"}, make_call_renderer("pow"),
                        make_binary_lower("pow", "((", ")^(", "))"), eval_power});
        list.push_back({"power", {"power"}, make_call_renderer("power"),
                        make_binary_lower("power", "((", ")^(", "))"), eval_power});
        add_unary("sqrt", "sqrt", "((", ")^(1/2))",
                  make_unary_eval([](double v) { return std::pow(v, 0.5); }));
        add_unary("sqr", "sqr", "((", ")^2)",
                  make_unary_eval([](double v) { return v * v; }));
        list.push_back({"exp", {"exp"}, make_call_renderer("exp"),
                        make_unary_lower("exp", "(" + trunc_e_str + "^(", "))"),
                        eval_exp});
        list.push_back({"abs", {"abs"}, make_call_renderer("abs"), lower_abs_fn, eval_abs});

        struct UnaryTableRow {
            const char* name;
            const char* mathml;
            const char* prefix;
            const char* suffix;
            double (*fn)(double);
            uint8_t evalKind;  // 0=direct, 1=reciprocal, 2=inverse_reciprocal
        };
        static constexpr UnaryTableRow kUnaryRows[] = {
            {"sec", "sec", "(1/cos(", "))", std::cos, 1},
            {"csc", "csc", "(1/sin(", "))", std::sin, 1},
            {"arcsec", "arcsec", "acos(1/(", "))", std::acos, 2},
            {"arccsc", "arccsc", "asin(1/(", "))", std::asin, 2},
            {"asinh", "arcsinh", "asinh(", ")", std::asinh, 0},
            {"acosh", "arccosh", "acosh(", ")", std::acosh, 0},
            {"atanh", "arctanh", "atanh(", ")", std::atanh, 0},
            {"arcsech", "arcsech", "acosh(1/(", "))", std::acosh, 2},
            {"arccsch", "arccsch", "asinh(1/(", "))", std::asinh, 2},
            {"sech", "sech", "(1/cosh(", "))", std::cosh, 1},
            {"csch", "csch", "(1/sinh(", "))", std::sinh, 1},
        };
        for (const auto& row : kUnaryRows) {
            std::function<std::optional<double>(const std::vector<double>&)> eval;
            if (row.evalKind == 0) eval = make_unary_eval(row.fn);
            else if (row.evalKind == 1) eval = make_reciprocal_eval(row.fn);
            else eval = make_inverse_reciprocal_eval(row.fn);
            add_unary(row.name, row.mathml, row.prefix, row.suffix, std::move(eval));
        }

        list.push_back({"cot", {"cot"}, make_call_renderer("cot"),
                        [](const std::vector<std::string>& args) {
                            if (args.size() != 1) return "cot(" + join_args(args) + ")";
                            return "(cos(" + args[0] + ")/sin(" + args[0] + "))";
                        },
                        eval_cot});
        add_unary("arccot", "arccot", "atan(1/(", "))", eval_arccot);
        list.push_back({"arccoth", {"arccoth"},
                        [](const std::vector<std::string>& args) -> std::string {
                            if (args.size() == 1) return "atanh(1/(" + args[0] + "))";
                            return {};
                        },
                        {},
                        make_inverse_reciprocal_eval(std::atanh)});
        list.push_back({"coth", {"coth"}, make_call_renderer("coth"),
                        [](const std::vector<std::string>& args) {
                            if (args.size() != 1) return "coth(" + join_args(args) + ")";
                            return "(cosh(" + args[0] + ")/sinh(" + args[0] + "))";
                        },
                        eval_coth});
        list.push_back({"log", {"log"}, make_call_renderer("log"),
                        lower_log_fn,
                        eval_log});
        list.push_back({"log10", {"log10"}, make_call_renderer("log10"),
                        make_unary_lower("log10", "(ln(", ")/" + trunc_ln10_str + ")"),
                        eval_log10});
        list.push_back({"root", {"root"}, make_call_renderer("root"), lower_root_fn, eval_root});
        add_unary("floor", "floor", "floor(", ")", make_unary_eval(std::floor));
        add_unary("ceil", "ceiling", "ceil(", ")", make_unary_eval(std::ceil));
        list.push_back({"quotient", {"quotient"}, make_call_renderer("quotient"), {}, eval_quotient});
        list.push_back({"rem", {"rem", "remainder"}, make_call_renderer("rem"),
                        make_call_renderer("rem"), eval_remainder});
        list.push_back({"implies", {"implies"},
                        [](const std::vector<std::string>& args) -> std::string {
                            if (args.size() == 2) return "if(" + args[0] + ", " + args[1] + ", 1)";
                            return {};
                        },
                        {}, {}});
        struct NativeRow {
            const char* name;
            const char* mathml;
            double (*fn)(double);
        };
        static constexpr NativeRow kNativeRows[] = {
            {"ln", "ln", std::log},
            {"sin", "sin", std::sin},
            {"cos", "cos", std::cos},
            {"tan", "tan", std::tan},
            {"asin", "arcsin", std::asin},
            {"acos", "arccos", std::acos},
            {"atan", "arctan", std::atan},
            {"sinh", "sinh", std::sinh},
            {"cosh", "cosh", std::cosh},
            {"tanh", "tanh", std::tanh},
        };
        for (const auto& row : kNativeRows) {
            list.push_back(make_native(row.name, row.fn, {row.mathml}));
        }
        list.push_back({"factorial", {"factorial"}, make_call_renderer("factorial"), {}, eval_factorial});
        return list;
    }();
    return kBuiltins;
}

const MathBuiltin* find_builtin_by_name(std::string_view name) {
    static const std::unordered_map<std::string_view, const MathBuiltin*> kByName = []() {
        std::unordered_map<std::string_view, const MathBuiltin*> m;
        const auto& builtins = math_builtins();
        m.reserve(builtins.size());
        for (const auto& b : builtins) {
            m.emplace(b.name, &b);
        }
        return m;
    }();
    auto it = kByName.find(name);
    return it != kByName.end() ? it->second : nullptr;
}

const MathBuiltin* find_builtin_by_mathml(std::string_view mathml_name) {
    static const std::unordered_map<std::string_view, const MathBuiltin*> kByMathml = []() {
        std::unordered_map<std::string_view, const MathBuiltin*> m;
        const auto& builtins = math_builtins();
        m.reserve(builtins.size() + 8);
        for (const auto& b : builtins) {
            for (const auto& s : b.mathml_names) {
                m.emplace(s, &b);
            }
        }
        return m;
    }();
    auto it = kByMathml.find(mathml_name);
    return it != kByMathml.end() ? it->second : nullptr;
}

std::string math_builtin_formula(std::string_view mathml_name,
                                 const std::vector<std::string>& arguments) {
    const MathBuiltin* b = find_builtin_by_mathml(mathml_name);
    if (b == nullptr || !b->formula) {
        return std::string(mathml_name) + "(" + join_args(arguments) + ")";
    }
    return b->formula(arguments);
}

std::string lower_math_builtin(std::string_view name,
                               const std::vector<std::string>& arguments) {
    const MathBuiltin* b = find_builtin_by_name(name);
    if (b == nullptr || !b->lower) {
        return std::string(name) + "(" + join_args(arguments) + ")";
    }
    return b->lower(arguments);
}

std::optional<double> evaluate_math_builtin(std::string_view name,
                                            const std::vector<double>& values) {
    const MathBuiltin* b = find_builtin_by_name(name);
    if (b == nullptr || !b->evaluate) return std::nullopt;
    auto res = b->evaluate(values);
    if (!res.has_value() || !std::isfinite(*res)) return std::nullopt;
    return res;
}

bool is_intrinsic_function(std::string_view name) {
    static const std::unordered_set<std::string_view> kIntrinsics = []() {
        static constexpr std::string_view kExtra[] = {
            "and",
            "gcd",
            "if",
            "lcm",
            "max",
            "min",
            "not",
            "or",
            "distrib_normal",
            "distrib_uniform",
            "distrib_bernoulli",
            "distrib_binomial",
            "distrib_cauchy",
            "distrib_chisquare",
            "distrib_exponential",
            "distrib_gamma",
            "distrib_laplace",
            "distrib_lognormal",
            "distrib_poisson",
            "distrib_rayleigh",
        };
        std::unordered_set<std::string_view> s;
        s.reserve(80);
        for (std::string_view sv : kExtra) {
            s.insert(sv);
        }
        for (const auto& b : math_builtins()) {
            s.insert(b.name);
            for (const auto& m : b.mathml_names) {
                s.insert(m);
            }
        }
        return s;
    }();
    return kIntrinsics.find(name) != kIntrinsics.end();
}

std::string convert_math_function(std::string_view math_string) {
    std::string result(math_string);
    if (result.find('(') != std::string::npos) {
        using LowerFn = std::function<std::string(const std::vector<std::string>&)>;
        static const std::vector<std::pair<std::string_view, const LowerFn*>> kLoweringRules = []() {
            std::vector<std::pair<std::string_view, const LowerFn*>> rules;
            for (const auto& builtin : math_builtins()) {
                if (!builtin.lower) continue;
                rules.emplace_back(builtin.name, &builtin.lower);
                for (const auto& alias : builtin.mathml_names) {
                    if (alias != builtin.name) {
                        rules.emplace_back(alias, &builtin.lower);
                    }
                }
            }
            return rules;
        }();
        for (const auto& [name, lowerFn] : kLoweringRules) {
            result = replace_calls(std::move(result), name, *lowerFn);
        }

        struct RelOp {
            const char* name;
            const char* op;
        };
        static constexpr RelOp kRelOps[] = {
            {"gt", ">"},
            {"lt", "<"},
            {"geq", ">="},
            {"leq", "<="},
            {"eq", "=="},
            {"neq", "!="},
            {"and", "&&"},
            {"or", "||"},
        };
        for (const auto& r : kRelOps) {
            result = replace_calls(std::move(result), r.name, [&](const std::vector<std::string>& args) {
                if (args.size() >= 2) {
                    return "(" + args[0] + " " + r.op + " " + args[1] + ")";
                }
                return std::string(r.name) + "(" + join_args(args) + ")";
            });
        }
        result = replace_calls(std::move(result), "not", [](const std::vector<std::string>& args) {
            if (args.size() == 1) return "(!" + args[0] + ")";
            return "not(" + join_args(args) + ")";
        });
    }

    bool hasAlpha = false;
    for (unsigned char c : result) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            hasAlpha = true;
            break;
        }
    }
    if (hasAlpha) {
        result = replace_word(std::move(result), "inf", "exp(1000)", true);
        result = replace_word(std::move(result), "nan", "sqrt(-1)", true);
        result = replace_word(std::move(result), "pi", "3.14159265358979", false);
        result = replace_word(std::move(result), "e", "2.71828182845905", false, true);
        result = replace_word(std::move(result), "true", "1", true);
        result = replace_word(std::move(result), "false", "0", true);
    }
    return result;
}

} // namespace bng::atomizer
