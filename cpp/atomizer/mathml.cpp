#include "atomizer/mathml.hpp"
#include "atomizer/xml_dom.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "atomizer/math_builtins.hpp"
#include <functional>

namespace bng::atomizer {

namespace {

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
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

std::string strip_all_spaces(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (!std::isspace(c)) out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string join_args(const std::vector<std::string>& args) {
    std::string out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) out += ", ";
        out += args[i];
    }
    return out;
}

std::string avogadro_literal() {
    // Matches format(6.02214179e23, ".15g") in Python
    return "6.02214179e+23";
}

bool is_decimal_log_base(std::string_view base) {
    return base == "10" || base == "10.0" || base == "1e1" || base == "10.00";
}

std::string leading_text_before_elements(const TiXmlElement* elem) {
    if (elem == nullptr) return {};
    std::string out;
    for (const TiXmlNode* child = elem->FirstChild(); child != nullptr; child = child->NextSibling()) {
        if (child->ToElement() != nullptr) break;
        if (const TiXmlText* txt = child->ToText()) {
            out += txt->ValueStr();
        }
    }
    return trim_copy(out);
}

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_ident_cont(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

bool is_ascii_identifier(std::string_view s) noexcept {
    if (s.empty() || !is_ident_start(s[0])) return false;
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (!is_ident_cont(s[i])) return false;
    }
    return true;
}

std::string format_substituted(double val) {
    std::string rendered = format_number(val);
    if (!rendered.empty() && rendered.front() == '-') {
        return "(" + rendered + ")";
    }
    return rendered;
}

std::string substitute_static_symbols(
    std::string_view expr,
    const std::unordered_map<std::string, double>& symbols) {
    std::string result(expr);
    if (symbols.empty()) return result;

    bool all_simple = true;
    for (const auto& [k, v] : symbols) {
        (void)v;
        if (!is_ascii_identifier(k)) {
            all_simple = false;
            break;
        }
    }

    if (all_simple) {
        std::string out;
        out.reserve(result.size());
        std::size_t i = 0;
        while (i < result.size()) {
            if (is_ident_start(result[i]) && (i == 0 || !is_ident_cont(result[i - 1]))) {
                std::size_t start = i;
                ++i;
                while (i < result.size() && is_ident_cont(result[i])) ++i;
                std::string ident = result.substr(start, i - start);
                std::size_t j = i;
                while (j < result.size() && std::isspace(static_cast<unsigned char>(result[j]))) ++j;
                bool followed_by_paren = (j < result.size() && result[j] == '(');
                auto it = !followed_by_paren ? symbols.find(ident) : symbols.end();
                if (it != symbols.end()) {
                    out += format_substituted(it->second);
                } else {
                    out += ident;
                }
            } else {
                out.push_back(result[i]);
                ++i;
            }
        }
        return out;
    }

    std::vector<std::string> present;
    for (const auto& [k, v] : symbols) {
        (void)v;
        if (!k.empty() && result.find(k) != std::string::npos) {
            present.push_back(k);
        }
    }
    if (present.empty()) return result;
    std::sort(present.begin(), present.end(), [](const std::string& a, const std::string& b) {
        return a.size() > b.size();
    });

    std::size_t pos = 0;
    while (pos < result.size()) {
        bool matched = false;
        for (const auto& key : present) {
            if (pos + key.size() <= result.size() &&
                result.compare(pos, key.size(), key) == 0) {
                bool left_ok = (pos == 0) || !is_ident_cont(result[pos - 1]);
                std::size_t after = pos + key.size();
                bool right_ok = (after == result.size()) || !is_ident_cont(result[after]);
                if (left_ok && right_ok) {
                    std::size_t j = after;
                    while (j < result.size() && std::isspace(static_cast<unsigned char>(result[j]))) ++j;
                    if (j >= result.size() || result[j] != '(') {
                        std::string sub = format_substituted(symbols.at(key));
                        result.replace(pos, key.size(), sub);
                        pos += sub.size();
                        matched = true;
                        break;
                    }
                }
            }
        }
        if (!matched) ++pos;
    }
    return result;
}

const SBMLFunctionDefinition* find_function_def(
    std::string_view name,
    const OrderedMap<std::string, SBMLFunctionDefinition>* functions,
    std::string& matched_key) {
    if (functions == nullptr) return nullptr;
    auto it = functions->find(std::string(name));
    if (it != functions->end()) {
        matched_key = it->first;
        return &it->second;
    }
    std::string norm = standardize_name(name);
    for (const auto& [fid, fn] : *functions) {
        if (standardize_name(fid) == norm) {
            matched_key = fid;
            return &fn;
        }
    }
    return nullptr;
}

bool split_arguments(std::string_view value, std::vector<std::string>& out) {
    out.clear();
    if (trim_copy(value).empty()) return true;
    std::size_t start = 0;
    int depth = 0;
    for (std::size_t i = 0; i < value.size(); ++i) {
        char c = value[i];
        if (c == '(') ++depth;
        else if (c == ')') {
            --depth;
            if (depth < 0) return false;
        } else if (c == ',' && depth == 0) {
            std::string arg = trim_copy(value.substr(start, i - start));
            if (arg.empty()) return false;
            out.push_back(std::move(arg));
            start = i + 1;
        }
    }
    if (depth != 0) return false;
    std::string last = trim_copy(value.substr(start));
    if (last.empty()) return false;
    out.push_back(std::move(last));
    return true;
}

std::optional<double> evaluate_math_builtin_call(
    std::string_view name,
    const std::vector<std::string>& arguments,
    const std::unordered_map<std::string, double>& symbols,
    const OrderedMap<std::string, SBMLFunctionDefinition>* functions,
    const std::vector<std::string>& function_stack) {
    std::string lowered = ascii_lower(name);
    if (lowered == "if" && arguments.size() == 3) {
        auto cond = evaluate_static_arithmetic(arguments[0], symbols, functions, function_stack);
        if (!cond.has_value()) return std::nullopt;
        const std::string& branch = (*cond != 0.0) ? arguments[1] : arguments[2];
        return evaluate_static_arithmetic(branch, symbols, functions, function_stack);
    }

    static const std::unordered_set<std::string> kRelationalAndVariadic = {
        "gt", "lt", "geq", "leq", "eq", "neq", "and", "or", "xor", "not", "min", "max"
    };
    if (kRelationalAndVariadic.count(lowered) > 0) {
        std::vector<double> vals;
        vals.reserve(arguments.size());
        for (const auto& arg : arguments) {
            auto v = evaluate_static_arithmetic(arg, symbols, functions, function_stack);
            if (!v.has_value()) return std::nullopt;
            vals.push_back(*v);
        }
        if (lowered == "not") {
            if (vals.size() != 1) return std::nullopt;
            return vals[0] == 0.0 ? 1.0 : 0.0;
        }
        if (lowered == "and") {
            for (double v : vals) {
                if (v == 0.0) return 0.0;
            }
            return 1.0;
        }
        if (lowered == "or") {
            for (double v : vals) {
                if (v != 0.0) return 1.0;
            }
            return 0.0;
        }
        if (lowered == "xor") {
            std::size_t count = 0;
            for (double v : vals) {
                if (v != 0.0) ++count;
            }
            return (count % 2 == 1) ? 1.0 : 0.0;
        }
        if (lowered == "min") {
            if (vals.empty()) return std::nullopt;
            return *std::min_element(vals.begin(), vals.end());
        }
        if (lowered == "max") {
            if (vals.empty()) return std::nullopt;
            return *std::max_element(vals.begin(), vals.end());
        }
        if (vals.size() < 2) return std::nullopt;
        if (lowered == "neq") {
            if (vals.size() != 2) return std::nullopt;
            return vals[0] != vals[1] ? 1.0 : 0.0;
        }
        for (std::size_t i = 0; i + 1 < vals.size(); ++i) {
            double a = vals[i];
            double b = vals[i + 1];
            bool ok = false;
            if (lowered == "gt") ok = (a > b);
            else if (lowered == "lt") ok = (a < b);
            else if (lowered == "geq") ok = (a >= b);
            else if (lowered == "leq") ok = (a <= b);
            else if (lowered == "eq") ok = (a == b);
            if (!ok) return 0.0;
        }
        return 1.0;
    }

    const MathBuiltin* b = find_builtin_by_name(name);
    if (b == nullptr || !b->evaluate) return std::nullopt;
    std::vector<double> vals;
    vals.reserve(arguments.size());
    for (const auto& arg : arguments) {
        auto v = evaluate_static_arithmetic(arg, symbols, functions, function_stack);
        if (!v.has_value()) return std::nullopt;
        vals.push_back(*v);
    }
    return evaluate_math_builtin(name, vals);
}

struct ArithTok {
    bool is_num = false;
    std::string text;
};

bool tokenize_arithmetic(std::string_view input, std::vector<ArithTok>& out) {
    out.clear();
    std::size_t i = 0;
    const std::size_t n = input.size();
    while (i < n) {
        char c = input[i];
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
            continue;
        }
        if ((c >= '0' && c <= '9') || (c == '.' && i + 1 < n && input[i + 1] >= '0' && input[i + 1] <= '9')) {
            std::size_t start = i;
            while (i < n && input[i] >= '0' && input[i] <= '9') ++i;
            if (i < n && input[i] == '.') {
                ++i;
                while (i < n && input[i] >= '0' && input[i] <= '9') ++i;
            }
            if (i < n && (input[i] == 'e' || input[i] == 'E')) {
                std::size_t exp_pos = i + 1;
                if (exp_pos < n && (input[exp_pos] == '+' || input[exp_pos] == '-')) ++exp_pos;
                if (exp_pos < n && input[exp_pos] >= '0' && input[exp_pos] <= '9') {
                    i = exp_pos;
                    while (i < n && input[i] >= '0' && input[i] <= '9') ++i;
                }
            }
            out.push_back({true, std::string(input.substr(start, i - start))});
            continue;
        }
        if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^' || c == '(' || c == ')') {
            out.push_back({false, std::string(1, c)});
            ++i;
            continue;
        }
        return false;
    }
    return !out.empty();
}

// Exact small Rational for constant constraint evaluation
struct ConstraintVal {
    bool is_bool = false;
    bool bool_val = false;
    double num_val = 0.0;
};

std::optional<double> parse_decimal_string(std::string_view s) {
    std::string t = trim_copy(s);
    if (t.empty()) return std::nullopt;
    char* endptr = nullptr;
    double v = std::strtod(t.c_str(), &endptr);
    if (endptr == t.c_str() || *endptr != '\0') return std::nullopt;
    return std::isfinite(v) ? std::optional<double>(v) : std::nullopt;
}

std::optional<long long> parse_int_strict(std::string_view s) {
    std::string t = trim_copy(s);
    if (t.empty()) return std::nullopt;
    char* endptr = nullptr;
    long long v = std::strtoll(t.c_str(), &endptr, 10);
    if (endptr == t.c_str() || *endptr != '\0') return std::nullopt;
    return v;
}

std::optional<ConstraintVal> eval_constraint_node(const TiXmlElement* node) {
    if (node == nullptr) return std::nullopt;
    std::string name = ascii_lower(local_name(node));
    if (name == "true") return ConstraintVal{true, true, 0.0};
    if (name == "false") return ConstraintVal{true, false, 0.0};
    if (name == "cn") {
        std::string ntype = ascii_lower(attribute(node, "type", {}, "real"));
        if (ntype == "rational") {
            auto elems = children(node);
            if (elems.size() != 1 || local_name(elems[0]) != "sep") return std::nullopt;
            std::string left_str, right_str;
            bool seen_sep = false;
            for (const TiXmlNode* ch = node->FirstChild(); ch != nullptr; ch = ch->NextSibling()) {
                if (ch->ToElement() == elems[0]) {
                    seen_sep = true;
                } else if (const TiXmlText* txt = ch->ToText()) {
                    if (!seen_sep) left_str += txt->ValueStr();
                    else right_str += txt->ValueStr();
                }
            }
            auto num = parse_int_strict(left_str);
            auto den = parse_int_strict(right_str);
            if (!num.has_value() || !den.has_value() || *den == 0) return std::nullopt;
            return ConstraintVal{false, false, static_cast<double>(*num) / static_cast<double>(*den)};
        }
        if (ntype == "e-notation") {
            auto elems = children(node);
            if (elems.size() != 1 || local_name(elems[0]) != "sep") return std::nullopt;
            std::string left_str, right_str;
            bool seen_sep = false;
            for (const TiXmlNode* ch = node->FirstChild(); ch != nullptr; ch = ch->NextSibling()) {
                if (ch->ToElement() == elems[0]) {
                    seen_sep = true;
                } else if (const TiXmlText* txt = ch->ToText()) {
                    if (!seen_sep) left_str += txt->ValueStr();
                    else right_str += txt->ValueStr();
                }
            }
            auto mant = parse_decimal_string(left_str);
            auto exp_val = parse_int_strict(right_str);
            if (!mant.has_value() || !exp_val.has_value() || std::abs(*exp_val) > 308) {
                return std::nullopt;
            }
            double val = (*mant) * std::pow(10.0, static_cast<double>(*exp_val));
            if (!std::isfinite(val)) return std::nullopt;
            return ConstraintVal{false, false, val};
        }
        if ((ntype != "integer" && ntype != "real") || !children(node).empty()) {
            return std::nullopt;
        }
        auto val = parse_decimal_string(direct_text(node));
        if (!val.has_value()) return std::nullopt;
        return ConstraintVal{false, false, *val};
    }
    if (name != "apply") return std::nullopt;
    auto elems = children(node);
    if (elems.size() < 2) return std::nullopt;
    std::string op = ascii_lower(local_name(elems[0]));
    std::vector<ConstraintVal> vals;
    vals.reserve(elems.size() - 1);
    for (std::size_t i = 1; i < elems.size(); ++i) {
        auto v = eval_constraint_node(elems[i]);
        if (!v.has_value()) return std::nullopt;
        vals.push_back(*v);
    }
    if (op == "not" && vals.size() == 1 && vals[0].is_bool) {
        return ConstraintVal{true, !vals[0].bool_val, 0.0};
    }
    if (op == "and" || op == "or" || op == "xor") {
        for (const auto& v : vals) {
            if (!v.is_bool) return std::nullopt;
        }
        if (op == "and") {
            bool all_true = true;
            for (const auto& v : vals) if (!v.bool_val) all_true = false;
            return ConstraintVal{true, all_true, 0.0};
        }
        if (op == "or") {
            bool any_true = false;
            for (const auto& v : vals) if (v.bool_val) any_true = true;
            return ConstraintVal{true, any_true, 0.0};
        }
        int cnt = 0;
        for (const auto& v : vals) if (v.bool_val) ++cnt;
        return ConstraintVal{true, (cnt % 2) == 1, 0.0};
    }
    if (vals.size() == 2) {
        const auto& l = vals[0];
        const auto& r = vals[1];
        if (op == "lt" || op == "leq" || op == "gt" || op == "geq") {
            if (l.is_bool || r.is_bool) return std::nullopt;
            if (op == "lt") return ConstraintVal{true, l.num_val < r.num_val, 0.0};
            if (op == "leq") return ConstraintVal{true, l.num_val <= r.num_val, 0.0};
            if (op == "gt") return ConstraintVal{true, l.num_val > r.num_val, 0.0};
            return ConstraintVal{true, l.num_val >= r.num_val, 0.0};
        }
        if (op == "eq" || op == "neq") {
            if (l.is_bool != r.is_bool) return std::nullopt;
            bool eq = l.is_bool ? (l.bool_val == r.bool_val) : (l.num_val == r.num_val);
            return ConstraintVal{true, op == "eq" ? eq : !eq, 0.0};
        }
    }
    return std::nullopt;
}

void collect_elements_preorder(const TiXmlElement* root, std::vector<const TiXmlElement*>& out) {
    if (root == nullptr) return;
    out.push_back(root);
    for (const TiXmlElement* ch = root->FirstChildElement(); ch != nullptr; ch = ch->NextSiblingElement()) {
        collect_elements_preorder(ch, out);
    }
}

} // namespace

std::string csymbol_kind(const TiXmlElement* element) {
    if (element == nullptr) return {};
    std::string url = ascii_lower(attribute(element, "definitionURL"));
    struct UrlMap {
        const char* needle;
        const char* kind;
    };
    static constexpr UrlMap kUrls[] = {
        {"symbols/time", "time"},
        {"symbols/avogadro", "avogadro"},
        {"symbols/delay", "delay"},
        {"symbols/rateof", "rateOf"},
        {"symbols/distrib/normal", "distrib_normal"},
        {"symbols/distrib/uniform", "distrib_uniform"},
        {"symbols/distrib/bernoulli", "distrib_bernoulli"},
        {"symbols/distrib/binomial", "distrib_binomial"},
        {"symbols/distrib/cauchy", "distrib_cauchy"},
        {"symbols/distrib/chisquare", "distrib_chisquare"},
        {"symbols/distrib/exponential", "distrib_exponential"},
        {"symbols/distrib/gamma", "distrib_gamma"},
        {"symbols/distrib/laplace", "distrib_laplace"},
        {"symbols/distrib/lognormal", "distrib_lognormal"},
        {"symbols/distrib/poisson", "distrib_poisson"},
        {"symbols/distrib/rayleigh", "distrib_rayleigh"},
    };
    for (const auto& entry : kUrls) {
        if (url.find(entry.needle) != std::string::npos) {
            return entry.kind;
        }
    }
    return {};
}

std::string mathml_to_formula(const TiXmlElement* element, bool parenthesize) {
    if (element == nullptr) return {};
    std::string tag(local_name(element));
    auto child_elems = children(element);

    if (tag == "math" || tag == "semantics" || tag == "annotation-xml" || tag == "condition") {
        for (const TiXmlElement* child : child_elems) {
            std::string expr = trim_copy(mathml_to_formula(child, parenthesize));
            if (!expr.empty()) return expr;
        }
        return {};
    }

    if (tag == "ci" || tag == "csymbol") {
        std::string definition_url = ascii_lower(attribute(element, "definitionURL"));
        if (tag == "csymbol") {
            std::string kind = csymbol_kind(element);
            if (kind == "time") return std::string(TIME_CSYMBOL_TOKEN);
            if (kind == "avogadro") return avogadro_literal();
            if (kind == "delay") return "delay";
            if (kind == "rateOf") return "rateOf";
            if (kind.compare(0, 8, "distrib_") == 0) return kind;
        }
        if (definition_url.find("symbols/time") != std::string::npos) {
            return std::string(TIME_CSYMBOL_TOKEN);
        }
        if (definition_url.find("symbols/avogadro") != std::string::npos) {
            return avogadro_literal();
        }
        if (definition_url.find("symbols/delay") != std::string::npos) {
            return "delay";
        }
        if (definition_url.find("symbols/rateof") != std::string::npos) {
            return "rateOf";
        }
        std::string content = trim_copy(text_content(element));
        std::string representation = attribute(element, "representationType");
        std::string species_ref = attribute(element, "speciesReference");
        if (representation == "sum") {
            if (!species_ref.empty()) {
                return "__SBML_MULTI_SUMREF__" + species_ref + "__" + content + "__";
            }
            return "__SBML_MULTI_SUM__" + content + "__";
        }
        if (representation == "numericValue") {
            if (!species_ref.empty()) {
                return "__SBML_MULTI_NUMREF__" + species_ref + "__" + content + "__";
            }
            return "__SBML_MULTI_NUMERIC__" + content + "__";
        }
        if (!species_ref.empty()) {
            return "__SBML_MULTI_SREF__" + species_ref + "__" + content + "__";
        }
        return content;
    }

    if (tag == "cn") {
        std::vector<std::string> chunks;
        std::string cur;
        bool has_sep = false;
        for (const TiXmlNode* ch = element->FirstChild(); ch != nullptr; ch = ch->NextSibling()) {
            if (const TiXmlText* txt = ch->ToText()) {
                cur += txt->ValueStr();
            } else if (const TiXmlElement* el = ch->ToElement()) {
                std::string t = trim_copy(cur);
                if (!t.empty()) chunks.push_back(std::move(t));
                cur.clear();
                if (local_name(el) == "sep") has_sep = true;
            }
        }
        std::string tail = trim_copy(cur);
        if (!tail.empty()) chunks.push_back(std::move(tail));

        if (chunks.size() >= 2 && has_sep) {
            std::string number_type = ascii_lower(attribute(element, "type"));
            if (number_type == "e-notation" || number_type == "enotation") {
                return "(" + chunks[0] + " * 10^(" + chunks[1] + "))";
            }
            return "(" + chunks[0] + " / " + chunks[1] + ")";
        }
        return trim_copy(text_content(element));
    }

    if (tag == "true") return "1";
    if (tag == "false") return "0";
    if (tag == "pi") return "3.141592653589793";
    if (tag == "exponentiale") return "2.718281828459045";
    if (tag == "infinity") return "exp(1000)";
    if (tag == "notanumber") return "sqrt(-1)";

    if (tag == "lambda") {
        std::string last_expr;
        for (const TiXmlElement* child : child_elems) {
            if (local_name(child) == "bvar") continue;
            std::string expr = trim_copy(mathml_to_formula(child, parenthesize));
            if (!expr.empty()) last_expr = std::move(expr);
        }
        return last_expr;
    }

    if (tag == "bvar" || tag == "piece" || tag == "otherwise") {
        for (const TiXmlElement* child : child_elems) {
            std::string expr = trim_copy(mathml_to_formula(child, parenthesize));
            if (!expr.empty()) return expr;
        }
        return tag == "bvar" ? trim_copy(text_content(element)) : std::string{};
    }

    if (tag == "piecewise") {
        std::vector<std::pair<std::string, std::string>> branches;
        std::string fallback = "piecewise_undefined()";
        for (const TiXmlElement* part : child_elems) {
            std::string part_tag(local_name(part));
            auto part_children = children(part);
            if (part_tag == "piece" && part_children.size() >= 2) {
                const TiXmlElement* wrapped_cond = nullptr;
                for (const TiXmlElement* ch : part_children) {
                    if (local_name(ch) == "condition") {
                        wrapped_cond = ch;
                        break;
                    }
                }
                const TiXmlElement* value_node = nullptr;
                const TiXmlElement* condition_node = nullptr;
                if (wrapped_cond != nullptr) {
                    condition_node = wrapped_cond;
                    for (const TiXmlElement* ch : part_children) {
                        if (ch != wrapped_cond) {
                            value_node = ch;
                            break;
                        }
                    }
                } else {
                    value_node = part_children[0];
                    condition_node = part_children[1];
                }
                branches.emplace_back(mathml_to_formula(value_node),
                                      mathml_to_formula(condition_node));
            } else if (part_tag == "otherwise" && !part_children.empty()) {
                fallback = mathml_to_formula(part_children[0]);
            }
        }
        std::string result = std::move(fallback);
        for (auto it = branches.rbegin(); it != branches.rend(); ++it) {
            result = "if(" + it->second + ", " + it->first + ", " + result + ")";
        }
        return result;
    }

    if (tag == "apply") {
        if (child_elems.empty()) return {};
        const TiXmlElement* operator_node = child_elems[0];
        std::string op(local_name(operator_node));
        if (op == "ci" || op == "csymbol") {
            std::string function_name = mathml_to_formula(operator_node);
            std::vector<std::string> args;
            args.reserve(child_elems.size() - 1);
            for (std::size_t i = 1; i < child_elems.size(); ++i) {
                args.push_back(mathml_to_formula(child_elems[i], true));
            }
            if (op == "csymbol") {
                std::string kind = csymbol_kind(operator_node);
                if (kind == "avogadro") {
                    return avogadro_literal();
                }
                if (!kind.empty()) {
                    function_name = kind;
                }
                if (kind == "delay" || kind == "rateOf") {
                    std::string operand_text = trim_copy(text_content(operator_node));
                    std::string operand_lower = ascii_lower(operand_text);
                    std::string fn_lower = ascii_lower(function_name);
                    bool operand_is_name = !operand_text.empty() &&
                                           operand_lower != fn_lower &&
                                           operand_lower != "delay" &&
                                           operand_lower != "rateof";
                    std::vector<std::string> csymbol_child_args;
                    for (const TiXmlElement* ch : children(operator_node)) {
                        std::string expr = trim_copy(mathml_to_formula(ch, true));
                        if (!expr.empty()) csymbol_child_args.push_back(std::move(expr));
                    }
                    if (args.empty() && !csymbol_child_args.empty()) {
                        std::string leading_text = leading_text_before_elements(operator_node);
                        std::string leading_lower = ascii_lower(leading_text);
                        if (kind == "delay" && !leading_text.empty() &&
                            leading_lower != "delay" && leading_lower != "rateof") {
                            std::vector<std::string> combined;
                            combined.push_back(leading_text);
                            combined.insert(combined.end(),
                                            csymbol_child_args.begin(),
                                            csymbol_child_args.end());
                            std::string joined;
                            for (const auto& part : combined) joined += part;
                            if (strip_all_spaces(joined) == strip_all_spaces(operand_text) ||
                                combined.size() >= 2) {
                                args = std::move(combined);
                            } else {
                                args = std::move(csymbol_child_args);
                            }
                        } else if (kind == "delay" && operand_is_name &&
                                   csymbol_child_args.size() == 1 &&
                                   operand_text == csymbol_child_args[0] + csymbol_child_args[0]) {
                            args = {csymbol_child_args[0], csymbol_child_args[0]};
                        } else {
                            args = std::move(csymbol_child_args);
                        }
                    } else if (args.empty() && operand_is_name) {
                        args = {operand_text};
                    } else if (kind == "delay" && args.size() == 1 && operand_is_name) {
                        if (operand_text != trim_copy(args[0])) {
                            args.insert(args.begin(), operand_text);
                        }
                    } else if (kind == "rateOf" && args.empty() && operand_is_name) {
                        args = {operand_text};
                    }
                }
            }
            if (!function_name.empty()) {
                return function_name + "(" + join_args(args) + ")";
            }
            return join_args(args);
        }

        const TiXmlElement* degree = nullptr;
        const TiXmlElement* logbase = nullptr;
        std::vector<std::string> args;
        for (std::size_t i = 1; i < child_elems.size(); ++i) {
            std::string_view cname = local_name(child_elems[i]);
            if (cname == "degree") {
                if (degree == nullptr) degree = child_elems[i];
            } else if (cname == "logbase") {
                if (logbase == nullptr) logbase = child_elems[i];
            } else {
                args.push_back(mathml_to_formula(child_elems[i], true));
            }
        }

        if (op == "and" && args.empty()) return "1";
        if ((op == "or" || op == "xor") && args.empty()) return "0";
        if (op == "not" && args.empty()) return "1";

        if (op == "plus" || op == "times" || op == "minus" || op == "divide" || op == "power") {
            if (args.empty()) {
                if (op == "plus" || op == "minus") return "0";
                return "1";
            }
            if (op == "minus" && args.size() == 1) {
                return "-(" + args[0] + ")";
            }
            if (op == "power" && args.size() >= 2) {
                return "(" + args[0] + ") ^ (" + args[1] + ")";
            }
            std::string_view sym = "+";
            if (op == "times") sym = "*";
            else if (op == "minus") sym = "-";
            else if (op == "divide") sym = "/";
            else if (op == "power") sym = "^";

            std::string expression;
            for (std::size_t i = 0; i < args.size(); ++i) {
                if (i > 0) {
                    expression.push_back(' ');
                    expression.append(sym);
                    expression.push_back(' ');
                }
                expression += args[i];
            }
            return parenthesize ? ("(" + expression + ")") : expression;
        }

        if (op == "root") {
            std::string arg0 = args.empty() ? std::string{} : args[0];
            if (degree != nullptr) {
                return "root(" + mathml_to_formula(degree, true) + ", " + arg0 + ")";
            }
            return "sqrt(" + arg0 + ")";
        }

        if (op == "log") {
            std::string arg0 = args.empty() ? std::string{} : args[0];
            if (logbase != nullptr) {
                std::string base = mathml_to_formula(logbase, true);
                if (is_decimal_log_base(base)) {
                    return "log10(" + arg0 + ")";
                }
                return "log(" + base + ", " + arg0 + ")";
            }
            return "log10(" + arg0 + ")";
        }

        return math_builtin_formula(op, args);
    }

    if (!child_elems.empty()) {
        return mathml_to_formula(child_elems[0], parenthesize);
    }
    return trim_copy(text_content(element));
}

std::string extract_xml_math(const TiXmlElement* parent) {
    if (parent == nullptr) return {};
    const TiXmlElement* math_elem = (local_name(parent) == "math")
        ? parent
        : first_child(parent, "math");
    if (math_elem == nullptr) {
        return trim_copy(attribute(parent, "formula"));
    }
    std::string formula = mathml_to_formula(math_elem);
    if (!formula.empty()) return formula;
    return trim_copy(attribute(math_elem, "formula"));
}

std::vector<std::string> extract_lambda_arguments(const TiXmlElement* math_or_lambda) {
    std::vector<std::string> args;
    if (math_or_lambda == nullptr) return args;
    const TiXmlElement* lambda_elem = (local_name(math_or_lambda) == "lambda")
        ? math_or_lambda
        : first_child(math_or_lambda, "lambda");
    if (lambda_elem == nullptr) return args;
    for (const TiXmlElement* bvar : children(lambda_elem, "bvar")) {
        std::string arg = trim_copy(mathml_to_formula(bvar));
        if (!arg.empty()) args.push_back(std::move(arg));
    }
    return args;
}

std::optional<double> evaluate_static_arithmetic(
    std::string_view expression,
    const std::unordered_map<std::string, double>& symbols,
    const OrderedMap<std::string, SBMLFunctionDefinition>* functions,
    const std::vector<std::string>& function_stack) {
    std::string result = substitute_static_symbols(trim_copy(expression), symbols);
    if (result.empty()) return std::nullopt;

    while (true) {
        // Find next `<identifier>(` call
        std::size_t call_start = std::string::npos;
        std::size_t open_paren = std::string::npos;
        std::string function_name;

        for (std::size_t i = 0; i < result.size(); ++i) {
            if (is_ident_start(result[i]) && (i == 0 || !is_ident_cont(result[i - 1]))) {
                std::size_t start = i;
                ++i;
                while (i < result.size() && is_ident_cont(result[i])) ++i;
                std::size_t j = i;
                while (j < result.size() && std::isspace(static_cast<unsigned char>(result[j]))) ++j;
                if (j < result.size() && result[j] == '(') {
                    call_start = start;
                    open_paren = j;
                    function_name = result.substr(start, i - start);
                    break;
                }
            }
        }

        if (call_start == std::string::npos) break;

        int depth = 0;
        std::size_t close_paren = std::string::npos;
        for (std::size_t i = open_paren; i < result.size(); ++i) {
            if (result[i] == '(') ++depth;
            else if (result[i] == ')') {
                --depth;
                if (depth == 0) {
                    close_paren = i;
                    break;
                }
            }
        }
        if (close_paren == std::string::npos) return std::nullopt;

        std::vector<std::string> arguments;
        if (!split_arguments(std::string_view(result).substr(open_paren + 1, close_paren - open_paren - 1),
                             arguments)) {
            return std::nullopt;
        }

        std::string function_key = function_name;
        const SBMLFunctionDefinition* fn = find_function_def(function_name, functions, function_key);

        if (fn == nullptr) {
            auto val = evaluate_math_builtin_call(function_name, arguments, symbols, functions, function_stack);
            if (!val.has_value()) return std::nullopt;
            std::string rep = format_substituted(*val);
            result.replace(call_start, close_paren - call_start + 1, rep);
            continue;
        }

        if (std::find(function_stack.begin(), function_stack.end(), function_key) != function_stack.end()) {
            return std::nullopt;
        }
        if (arguments.size() != fn->arguments.size()) {
            return std::nullopt;
        }

        std::vector<double> arg_values;
        arg_values.reserve(arguments.size());
        for (const auto& arg : arguments) {
            auto v = evaluate_static_arithmetic(arg, symbols, functions, function_stack);
            if (!v.has_value()) return std::nullopt;
            arg_values.push_back(*v);
        }

        std::unordered_map<std::string, double> local_symbols = symbols;
        for (std::size_t idx = 0; idx < fn->arguments.size(); ++idx) {
            local_symbols[fn->arguments[idx]] = arg_values[idx];
            local_symbols[standardize_name(fn->arguments[idx])] = arg_values[idx];
        }
        std::vector<std::string> next_stack = function_stack;
        next_stack.push_back(function_key);

        auto val = evaluate_static_arithmetic(fn->math, local_symbols, functions, next_stack);
        if (!val.has_value()) return std::nullopt;
        std::string rep = format_substituted(*val);
        result.replace(call_start, close_paren - call_start + 1, rep);
    }

    std::vector<ArithTok> tokens;
    if (!tokenize_arithmetic(result, tokens)) return std::nullopt;

    std::size_t pos = 0;
    auto peek = [&]() -> const ArithTok* {
        return pos < tokens.size() ? &tokens[pos] : nullptr;
    };
    auto prec = [](std::string_view op) -> int {
        if (op == "+" || op == "-") return 1;
        if (op == "*" || op == "/") return 2;
        if (op == "^") return 3;
        return 0;
    };

    std::function<double(int)> parse_expr = [&](int min_prec) -> double {
        const ArithTok* tok = peek();
        if (tok == nullptr) throw std::runtime_error("missing operand");
        double val = 0.0;
        if (!tok->is_num && tok->text == "(") {
            ++pos;
            val = parse_expr(0);
            const ArithTok* close = peek();
            if (close == nullptr || close->is_num || close->text != ")") {
                throw std::runtime_error("unbalanced parentheses");
            }
            ++pos;
        } else if (!tok->is_num && (tok->text == "+" || tok->text == "-")) {
            bool is_neg = (tok->text == "-");
            ++pos;
            double operand = parse_expr(3);
            val = is_neg ? -operand : operand;
        } else if (tok->is_num) {
            char* endptr = nullptr;
            val = std::strtod(tok->text.c_str(), &endptr);
            if (endptr == tok->text.c_str() || *endptr != '\0') {
                throw std::runtime_error("invalid number");
            }
            ++pos;
        } else {
            throw std::runtime_error("unexpected token");
        }

        while (pos < tokens.size()) {
            const ArithTok* op_tok = peek();
            if (op_tok == nullptr || (!op_tok->is_num && op_tok->text == ")")) break;
            int cur_prec = op_tok->is_num ? 0 : prec(op_tok->text);
            if (cur_prec == 0 || cur_prec < min_prec) break;
            std::string op = op_tok->text;
            ++pos;
            double right = parse_expr(op == "^" ? cur_prec : cur_prec + 1);
            if (op == "+") val += right;
            else if (op == "-") val -= right;
            else if (op == "*") val *= right;
            else if (op == "/") {
                if (right == 0.0) throw std::runtime_error("division by zero");
                val /= right;
            } else {
                if (val < 0.0 && std::floor(right) != right) {
                    throw std::runtime_error("negative base with non-integer exponent");
                }
                if (val == 0.0 && right < 0.0) {
                    throw std::runtime_error("zero raised to negative exponent");
                }
                val = std::pow(val, right);
            }
        }
        return val;
    };

    try {
        double value = parse_expr(0);
        if (pos != tokens.size() || !std::isfinite(value)) return std::nullopt;
        return value;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<bool> evaluate_constant_constraint(const TiXmlElement* constraint) {
    if (constraint == nullptr) return std::nullopt;
    const TiXmlElement* math_elem = first_child(constraint, "math");
    if (math_elem == nullptr) return std::nullopt;
    auto elems = children(math_elem);
    if (elems.size() != 1) return std::nullopt;
    auto res = eval_constraint_node(elems[0]);
    if (!res.has_value() || !res->is_bool) return std::nullopt;
    return res->bool_val;
}

std::vector<SBMLImportWarning> collect_mathml_import_warnings(const TiXmlElement* root) {
    std::vector<SBMLImportWarning> warnings;
    if (root == nullptr) return warnings;

    std::vector<const TiXmlElement*> all_elements;
    collect_elements_preorder(root, all_elements);

    std::unordered_set<std::string> declared_functions;
    for (const TiXmlElement* elem : all_elements) {
        if (ascii_lower(local_name(elem)) == "functiondefinition") {
            std::string fid = attribute(elem, "id");
            if (!fid.empty()) declared_functions.insert(std::move(fid));
        }
    }

    static const std::unordered_set<std::string> kFactorLaws = {"sat", "mm", "hill"};
    OrderedMap<std::string, std::pair<int, std::string>> messages;

    auto add_msg = [&](const std::string& msg, const std::string& cat) {
        auto it = messages.find(msg);
        if (it == messages.end()) {
            messages.insert_or_assign(msg, std::pair<int, std::string>{1, cat});
        } else {
            it->second.first += 1;
        }
    };

    for (const TiXmlElement* math_elem : all_elements) {
        if (ascii_lower(local_name(math_elem)) != "math") continue;
        std::vector<const TiXmlElement*> math_nodes;
        collect_elements_preorder(math_elem, math_nodes);
        for (const TiXmlElement* elem : math_nodes) {
            std::string tag = ascii_lower(local_name(elem));
            if (tag == "apply") {
                auto ch = children(elem);
                if (ch.empty()) continue;
                const TiXmlElement* op_node = ch[0];
                if (ascii_lower(local_name(op_node)) != "ci") continue;
                std::string name = trim_copy(text_content(op_node));
                if (!name.empty() &&
                    declared_functions.count(name) == 0 &&
                    kFactorLaws.count(ascii_lower(name)) == 0) {
                    add_msg("<apply> uses the undefined operator '" + name +
                                "'; the model names no such function, so the rate expression "
                                "cannot be represented.",
                            "mathml");
                }
            } else if (tag == "gcd" || tag == "lcm") {
                add_msg("<" + tag + "> used in math; the engine does not provide it. Emitted as " +
                            tag + "(...).",
                        "mathml");
            } else if (tag == "cn") {
                bool has_sep = false;
                for (const TiXmlElement* ch : children(elem)) {
                    if (ascii_lower(local_name(ch)) == "sep") {
                        has_sep = true;
                        break;
                    }
                }
                if (has_sep) {
                    std::string ntype = ascii_lower(attribute(elem, "type"));
                    if (ntype != "rational" && ntype != "e-notation" && ntype != "enotation") {
                        add_msg("<cn> with <sep/> and a type outside the "
                                "SBML-permitted set (e-notation, real, integer, "
                                "rational) is not valid SBML; it is read as a "
                                "rational number.",
                                "invalidSource");
                    }
                }
            }
        }
    }

    for (const auto& [msg, info] : messages) {
        warnings.push_back(SBMLImportWarning{info.second, msg, info.first, "approximated"});
    }
    return warnings;
}

} // namespace bng::atomizer
