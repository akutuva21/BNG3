#pragma STDC FP_CONTRACT OFF

#include "atomizer/writer.hpp"

#include <algorithm>
#include <cctype>
#include <cfenv>
#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "atomizer/events.hpp"
#include "atomizer/math_builtins.hpp"
#include "atomizer/math_expr.hpp"
#include "atomizer/metadata.hpp"
#include "atomizer/writer_multi.hpp"
#include <cstdint>

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Basic string & character helpers
// ---------------------------------------------------------------------------

bool is_word_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_id_run_cont(char c) noexcept {
    return is_word_char(c) || c == '-';
}

bool is_sbml_id_run_fullmatch(std::string_view s) noexcept {
    if (s.empty() || !is_ident_start(s.front())) {
        return false;
    }
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (!is_id_run_cont(s[i])) {
            return false;
        }
    }
    return true;
}

bool is_plain_ascii_ident(std::string_view s) noexcept {
    if (s.empty() || !is_ident_start(s.front())) {
        return false;
    }
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (!is_word_char(s[i])) {
            return false;
        }
    }
    return true;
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

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string join_strings(const std::vector<std::string>& items, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) {
            out.append(sep);
        }
        out.append(items[i]);
    }
    return out;
}

std::string replace_all_literal(std::string_view text,
                                std::string_view from,
                                std::string_view to) {
    if (from.empty()) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    while (true) {
        std::size_t found = text.find(from, pos);
        if (found == std::string_view::npos) {
            out.append(text.substr(pos));
            break;
        }
        out.append(text.substr(pos, found - pos));
        out.append(to);
        pos = found + from.size();
    }
    return out;
}

long long py_round_half_even(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0;
    }
    const double r = std::nearbyint(v);
    constexpr double kMaxSafe = 9223372036854775808.0; // 2^63 (first double > LLONG_MAX)
    constexpr double kMinSafe = -9223372036854775808.0; // -2^63 == LLONG_MIN
    if (r >= kMaxSafe) {
        return std::numeric_limits<long long>::max();
    }
    if (r <= kMinSafe) {
        return std::numeric_limits<long long>::min();
    }
    return static_cast<long long>(r);
}

std::string format_g(double v) {
    if (v == 0.0) {
        // Avoid "-0"
        return "0";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return std::string(buf);
}

std::string py_repr(std::string_view s) {
    bool has_single = s.find('\'') != std::string_view::npos;
    bool has_double = s.find('"') != std::string_view::npos;
    char quote = (has_single && !has_double) ? '"' : '\'';
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back(quote);
    for (unsigned char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c == static_cast<unsigned char>(quote)) {
            out.push_back('\\');
            out.push_back(quote);
        } else if (c < 0x20 || c == 0x7F) {
            char hex[5];
            std::snprintf(hex, sizeof(hex), "\\x%02x", static_cast<unsigned int>(c));
            out += hex;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back(quote);
    return out;
}

std::string url_encode_strict(std::string_view s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 3 / 2);
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

bool has_word_boundaries(std::string_view text, std::size_t start, std::size_t end) noexcept {
    if (start >= end || end > text.size()) {
        return false;
    }
    bool first_word = is_word_char(text[start]);
    bool prev_word = (start > 0) && is_word_char(text[start - 1]);
    if (first_word == prev_word) {
        return false;
    }
    bool last_word = is_word_char(text[end - 1]);
    bool next_word = (end < text.size()) && is_word_char(text[end]);
    return last_word != next_word;
}

bool is_followed_by_lparen(std::string_view text, std::size_t pos) noexcept {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos < text.size() && text[pos] == '(';
}

bool contains_word_literal(std::string_view text,
                           std::string_view word,
                           bool case_insensitive = false,
                           bool forbid_call = false) noexcept {
    if (word.empty() || text.size() < word.size()) {
        return false;
    }
    auto eq = [case_insensitive](char a, char b) noexcept {
        if (!case_insensitive) return a == b;
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    for (std::size_t pos = 0; pos + word.size() <= text.size(); ++pos) {
        bool match = true;
        for (std::size_t k = 0; k < word.size(); ++k) {
            if (!eq(text[pos + k], word[k])) {
                match = false;
                break;
            }
        }
        if (match && has_word_boundaries(text, pos, pos + word.size())) {
            if (!forbid_call || !is_followed_by_lparen(text, pos + word.size())) {
                return true;
            }
        }
    }
    return false;
}

inline unsigned char ascii_fold_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c | 0x20) : c;
}

bool contains_call_literal(std::string_view text,
                           std::string_view fn_name,
                           bool case_insensitive = false) noexcept {
    if (fn_name.empty() || text.size() <= fn_name.size()) {
        return false;
    }
    std::size_t lparen = text.find('(');
    while (lparen != std::string_view::npos) {
        std::size_t end = lparen;
        while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
            --end;
        }
        if (end >= fn_name.size()) {
            const std::size_t start = end - fn_name.size();
            if ((start == 0 || !is_word_char(text[start - 1])) &&
                (end == text.size() || !is_word_char(text[end]))) {
                bool match = true;
                if (!case_insensitive) {
                    match = (text.compare(start, fn_name.size(), fn_name) == 0);
                } else {
                    for (std::size_t k = 0; k < fn_name.size(); ++k) {
                        if (ascii_fold_lower(static_cast<unsigned char>(text[start + k])) !=
                            ascii_fold_lower(static_cast<unsigned char>(fn_name[k]))) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) {
                    return true;
                }
            }
        }
        lparen = text.find('(', lparen + 1);
    }
    return false;
}

std::string replace_word_literal(std::string_view text,
                                 std::string_view word,
                                 std::string_view replacement,
                                 bool case_insensitive = false,
                                 bool forbid_call = false) {
    if (word.empty() || text.size() < word.size()) {
        return std::string(text);
    }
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
        if (match) {
            std::size_t end = pos + word.size();
            if (has_word_boundaries(text, pos, end) &&
                (!forbid_call || !is_followed_by_lparen(text, end))) {
                out.append(text.substr(cursor, pos - cursor));
                out.append(replacement);
                pos = end;
                cursor = end;
                continue;
            }
        }
        ++pos;
    }
    out.append(text.substr(cursor));
    return out;
}

std::string replace_call_callee(std::string_view text,
                                std::string_view fn_name,
                                std::string_view replacement) {
    if (fn_name.empty() || text.size() < fn_name.size()) {
        return std::string(text);
    }
    std::string out;
    out.reserve(text.size());
    std::size_t pos = 0;
    std::size_t cursor = 0;
    while (pos + fn_name.size() <= text.size()) {
        if (text.compare(pos, fn_name.size(), fn_name) == 0) {
            std::size_t end = pos + fn_name.size();
            if (has_word_boundaries(text, pos, end) &&
                is_followed_by_lparen(text, end)) {
                out.append(text.substr(cursor, pos - cursor));
                out.append(replacement);
                pos = end;
                cursor = end;
                continue;
            }
        }
        ++pos;
    }
    out.append(text.substr(cursor));
    return out;
}

std::vector<std::string> find_plain_identifiers(std::string_view expression) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expression.size()) {
        if (is_ident_start(expression[i])) {
            std::size_t start = i;
            ++i;
            while (i < expression.size() && is_word_char(expression[i])) {
                ++i;
            }
            out.emplace_back(expression.substr(start, i - start));
        } else {
            ++i;
        }
    }
    return out;
}

std::vector<std::string> split_arguments(std::string_view inner) {
    std::vector<std::string> arguments;
    std::string current;
    int depth = 0;
    for (char ch : inner) {
        if (ch == '(') {
            ++depth;
        } else if (ch == ')') {
            --depth;
        }
        if (ch == ',' && depth == 0) {
            arguments.push_back(trim_copy(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    arguments.push_back(trim_copy(current));
    return arguments;
}

std::optional<std::pair<std::string, std::string>> split_top_level_comma(std::string_view text) {
    int depth = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '(') {
            ++depth;
        } else if (text[i] == ')') {
            --depth;
        } else if (text[i] == ',' && depth == 0) {
            return std::make_pair(trim_copy(text.substr(0, i)),
                                  trim_copy(text.substr(i + 1)));
        }
    }
    return std::nullopt;
}

std::optional<double> parse_finite_number(std::string_view text) {
    std::string s = trim_copy(text);
    if (s.empty()) {
        return std::nullopt;
    }
    char* end = nullptr;
    double val = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(val)) {
        return std::nullopt;
    }
    return val;
}

const std::string& missing_kinetic_rate_fallback() {
    static const std::string val = [] {
        const char* env = std::getenv("BNGL_MISSING_KINETIC_RATE");
        if (env && *env) {
            std::string trimmed = trim_copy(env);
            if (!trimmed.empty()) {
                return trimmed;
            }
        }
        return std::string("0");
    }();
    return val;
}

const std::set<std::string>& bngl_builtin_functions() {
    static const std::set<std::string> kBuiltins{
        "Abs", "Arrhenius", "Hill", "If", "MM", "MM2", "Sat",
        "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "avg",
        "cos", "cosh", "eulerian", "exp", "hill", "if", "ln", "log",
        "log10", "log2", "max", "min", "mm", "mratio", "piecewise",
        "piecewise_undefined", "pow", "power", "quotient", "rem", "rint",
        "sat", "sin", "sinh", "sqrt", "sum", "tan", "tanh", "t_end",
        "t_start", "tfun", "time",
    };
    return kBuiltins;
}

// ---------------------------------------------------------------------------
// Identifier collision & unspellable identifier diagnostics
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, std::vector<std::string>>> colliding_identifier_groups(
    const std::vector<std::string>& candidates) {
    OrderedMap<std::string, std::vector<std::string>> by_generated;
    for (const auto& sbml_id : candidates) {
        by_generated[standardize_name(sbml_id)].push_back(sbml_id);
    }
    std::vector<std::pair<std::string, std::vector<std::string>>> out;
    for (const auto& [generated, ids] : by_generated) {
        if (ids.size() > 1) {
            out.emplace_back(generated, ids);
        }
    }
    return out;
}

std::vector<std::string> declared_function_ids(const SBMLModel& model) {
    std::vector<std::string> out;
    for (const auto& [fid, fn] : model.function_definitions) {
        if (fn.arguments.empty()) {
            out.push_back(fid);
        }
    }
    return out;
}

std::vector<std::string> declared_assignment_rule_ids(const SBMLModel& model) {
    auto lowered_species = _lowerable_species_assignment_rules(model);
    std::set<std::string> species_rule_vars;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty() &&
            model.species.contains(*rule.variable)) {
            species_rule_vars.insert(*rule.variable);
        }
    }
    std::vector<std::string> declared;
    std::set<std::string> declared_set;
    for (const auto& rule : _assignment_rules_for_writer(model)) {
        std::string var = rule.variable.value_or("");
        if (var.empty() || declared_set.count(var) > 0 ||
            (species_rule_vars.count(var) > 0 && !lowered_species.contains(var))) {
            continue;
        }
        declared_set.insert(var);
        declared.push_back(std::move(var));
    }
    return declared;
}

void record_identifier_collision(SBMLModel& model,
                                 std::string_view label,
                                 std::string_view generated,
                                 const std::vector<std::string>& sbml_ids,
                                 std::string_view consequence) {
    std::string id_list;
    for (std::size_t i = 0; i < sbml_ids.size(); ++i) {
        if (i > 0) id_list += ", ";
        id_list += py_repr(sbml_ids[i]);
    }
    std::string message = "SBML " + std::string(label) + " ids " + id_list +
                          " normalize to the single BNGL identifier \"" +
                          std::string(generated) + "\"; " + std::string(consequence) + ".";
    _record_import_warning(model, message, "identifier", "dropped");
}

// ---------------------------------------------------------------------------
// MathML / unsupported function helpers
// ---------------------------------------------------------------------------

std::string unrepresentable_math_function_reason(std::string_view function_name,
                                                 bool dynamic_delay = false) {
    if (function_name == "delay") {
        if (dynamic_delay) {
            return "BNG3 CVODE evaluates variable delay durations against recorded "
                   "simulation history; "
                   "libRoadRunner cannot load an SBML model containing delay";
        }
        return "BNG3 CVODE evaluates delay calls with static durations from its "
               "recorded simulation history; libRoadRunner cannot load an SBML "
               "model containing delay";
    }
    if (function_name == "rateOf") {
        return "the C++ SBML writer serializes the call, but neither the BNG3 "
               "engine nor libRoadRunner can evaluate SBML rateOf semantics";
    }
    return "BNGL has no built-in function with those semantics";
}

std::string unrepresentable_math_function_message(std::string_view function_name,
                                                  bool dynamic_delay = false) {
    if (function_name == "delay") {
        return "SBML delay calls with static or variable durations are executable "
               "in BNG3 CVODE using recorded simulation history; "
               "libRoadRunner cannot load a written model that still uses delay, "
               "so the independent comparison is unavailable.";
    }
    return "SBML math function \"" + std::string(function_name) +
           "\" is not losslessly representable in the BNG3 engine/libRoadRunner path: " +
           unrepresentable_math_function_reason(function_name, dynamic_delay) + ".";
}

// Each entry is either valid 2-arg list or nullopt (malformed)
std::vector<std::optional<std::vector<std::string>>> delay_arguments(std::string_view expression) {
    std::vector<std::optional<std::vector<std::string>>> calls;
    std::size_t pos = 0;
    while (pos + 5 <= expression.size()) {
        bool match = true;
        static constexpr std::string_view kDelay = "delay";
        for (std::size_t k = 0; k < 5; ++k) {
            if (std::tolower(static_cast<unsigned char>(expression[pos + k])) !=
                static_cast<unsigned char>(kDelay[k])) {
                match = false;
                break;
            }
        }
        if (match && has_word_boundaries(expression, pos, pos + 5)) {
            std::size_t lp = pos + 5;
            while (lp < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[lp]))) {
                ++lp;
            }
            if (lp < expression.size() && expression[lp] == '(') {
                int depth = 1;
                std::size_t closing = lp + 1;
                while (closing < expression.size() && depth > 0) {
                    if (expression[closing] == '(') ++depth;
                    else if (expression[closing] == ')') --depth;
                    ++closing;
                }
                if (depth > 0) {
                    calls.push_back(std::nullopt);
                } else {
                    auto args = split_arguments(expression.substr(lp + 1, closing - lp - 2));
                    if (args.size() == 2) {
                        calls.push_back(std::move(args));
                    } else {
                        calls.push_back(std::nullopt);
                    }
                }
                pos = lp + 1;
                continue;
            }
        }
        ++pos;
    }
    return calls;
}

bool delay_duration_is_static(std::string_view expression, const SBMLModel& model) {
    std::set<std::string> ia_targets;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_targets.insert(ia.symbol);
    }
    std::set<std::string> changing;
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty()) {
            changing.insert(*rule.variable);
        }
    }
    for (const auto& ev : model.events) {
        for (const auto& assign : ev.assignments) {
            if (!assign.variable.empty()) changing.insert(assign.variable);
        }
    }
    std::string expanded = inline_sbml_functions(expression, model.function_definitions);
    std::unordered_map<std::string, double> vars;
    for (const auto& ident : find_plain_identifiers(expanded)) {
        std::string low = ascii_lower(ident);
        if (low == "pi") {
            vars[ident] = 3.141592653589793;
            continue;
        }
        if (low == "exponentiale") {
            vars[ident] = 2.718281828459045;
            continue;
        }
        if (changing.count(ident) > 0 || ia_targets.count(ident) > 0) {
            continue;
        }
        if (auto pit = model.parameters.find(ident); pit != model.parameters.end()) {
            if (pit->second.constant || changing.count(ident) == 0) {
                if (std::isfinite(pit->second.value)) {
                    vars[ident] = pit->second.value;
                }
            }
            continue;
        }
        if (auto cit = model.compartments.find(ident); cit != model.compartments.end()) {
            if (cit->second.constant || changing.count(ident) == 0) {
                if (std::isfinite(cit->second.size)) {
                    vars[ident] = cit->second.size;
                }
            }
            continue;
        }
        if (auto sit = model.species.find(ident); sit != model.species.end() && sit->second.constant) {
            const auto& sp = sit->second;
            auto cit = model.compartments.find(sp.compartment);
            double vol = (cit != model.compartments.end()) ? cit->second.size : 1.0;
            if (sp.has_only_substance_units) {
                bool amt_set = sp.initial_amount_set.value_or(false);
                double v = amt_set ? sp.initial_amount : (sp.initial_concentration * vol);
                if (std::isfinite(v)) vars[ident] = v;
            } else {
                bool conc_set = sp.initial_concentration_set.value_or(false);
                double v = conc_set ? sp.initial_concentration : (vol != 0.0 ? sp.initial_amount / vol : std::numeric_limits<double>::quiet_NaN());
                if (std::isfinite(v)) vars[ident] = v;
            }
        }
    }
    return _safe_numeric_expression(expanded, vars).has_value();
}

bool model_has_dynamic_delay(const SBMLModel& model, const std::vector<std::string>& expressions) {
    for (const auto& expr : expressions) {
        for (const auto& args : delay_arguments(expr)) {
            if (!args.has_value() || !delay_duration_is_static((*args)[1], model)) {
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Seed / reaction-rate helpers
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, double>> local_parameter_entries(const SBMLModel& model) {
    OrderedMap<std::string, double> entries;
    for (const auto& [rxn_id, rxn] : model.reactions) {
        if (!rxn.kinetic_law.has_value()) continue;
        for (const auto& lp : rxn.kinetic_law->local_parameters) {
            if (lp.id.empty()) continue;
            std::string name = standardize_name(rxn_id + "_" + lp.id);
            if (!entries.contains(name)) {
                entries.insert_or_assign(name, lp.value);
            }
        }
    }
    std::vector<std::pair<std::string, double>> out;
    out.reserve(entries.size());
    for (const auto& [k, v] : entries) {
        out.emplace_back(k, v);
    }
    return out;
}

std::string reaction_flux_math(const SBMLReaction& reaction,
                               const SBMLModel& model,
                               std::string_view reaction_id,
                               bool replace_loc_params) {
    std::string math_expression = get_kinetic_math(reaction.kinetic_law);
    if (reaction.kinetic_law.has_value()) {
        for (const auto& lp : reaction.kinetic_law->local_parameters) {
            if (lp.id.empty()) continue;
            std::string replacement = replace_loc_params
                ? curated_parameter_value(model, lp.id, lp.value)
                : standardize_name(std::string(reaction_id) + "_" + lp.id);
            math_expression = replace_word_literal(math_expression, lp.id, replacement);
        }
    }
    return extend_function(math_expression, model.function_definitions);
}

std::optional<std::string> reaction_rate_expression(
    std::string_view reaction_id,
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& observable_converted_rules,
    const std::set<std::string>& species_with_conc_functions,
    const OrderedMap<std::string, std::string>& sbml_to_bngl_id,
    const std::set<std::string>& rate_rule_variables = {},
    bool replace_loc_params = true,
    const std::optional<std::string>& prepared_math_opt = std::nullopt,
    const std::vector<std::string>* prebuilt_compartments = nullptr,
    const std::vector<std::string>* prebuilt_param_amt_names = nullptr,
    const std::set<std::string>* prebuilt_reserved_amt = nullptr,
    const std::set<std::string>* prebuilt_protected_names = nullptr,
    const std::set<std::string>* prebuilt_amt_collisions = nullptr,
    bool sbml_keys_all_standardized = false) {
    std::string prepared_math;
    if (prepared_math_opt.has_value()) {
        prepared_math = *prepared_math_opt;
    } else {
        prepared_math = reaction_flux_math(reaction, model, reaction_id, replace_loc_params);
        if (trim_copy(prepared_math).empty()) {
            return missing_kinetic_rate_fallback();
        }
    }
    std::vector<std::string> local_compartments;
    const std::vector<std::string>* comp_ptr = prebuilt_compartments;
    if (comp_ptr == nullptr) {
        local_compartments.reserve(model.compartments.size());
        for (const auto& [cid, _] : model.compartments) {
            local_compartments.push_back(cid);
        }
        comp_ptr = &local_compartments;
    }
    std::vector<std::string> local_param_names;
    const std::vector<std::string>* param_names_ptr = prebuilt_param_amt_names;
    if (param_names_ptr == nullptr) {
        std::set<std::string> local_param_amt;
        const auto& param_amt = cached_parameter_amt_names(model, local_param_amt);
        local_param_names.assign(param_amt.begin(), param_amt.end());
        param_names_ptr = &local_param_names;
    }
    std::set<std::string> local_reserved_amt;
    const std::set<std::string>* reserved_amt_ptr = prebuilt_reserved_amt;
    if (reserved_amt_ptr == nullptr) {
        reserved_amt_ptr = &cached_reserved_model_amt_names(model, local_reserved_amt);
    }
    std::set<std::string> local_protected_names;
    const std::set<std::string>* protected_names_ptr = prebuilt_protected_names;
    if (protected_names_ptr == nullptr) {
        local_protected_names = _protected_math_names(model);
        protected_names_ptr = &local_protected_names;
    }

    BnglFunctionContext ctx;
    ctx.function_title = std::string(reaction_id);
    ctx.compartments_ref = comp_ptr;
    ctx.parameter_names_ref = param_names_ptr;
    ctx.assignment_rule_variables_ref = &assignment_rule_variables;
    ctx.observable_converted_rules_ref = &observable_converted_rules;
    ctx.species_with_conc_functions_ref = &species_with_conc_functions;
    ctx.sbml_to_bngl_id_ref = &sbml_to_bngl_id;
    ctx.rate_rule_variables_ref = &rate_rule_variables;
    ctx.reserved_amt_names_ref = reserved_amt_ptr;
    ctx.protected_names_ref = protected_names_ptr;
    ctx.prebuilt_amt_collision_names = prebuilt_amt_collisions;
    ctx.sbml_keys_all_standardized = sbml_keys_all_standardized;
    return bngl_function(prepared_math, ctx);
}

std::optional<std::string> dynamic_species_reference_expression(
    const SBMLSpeciesReference& reference,
    const SBMLModel& model,
    std::string_view reaction_id) {
    std::string expression = trim_copy(reference.stoichiometry_math);
    std::string reference_id = reference.id.has_value() ? trim_copy(*reference.id) : "";
    if (expression.empty() && !reference_id.empty()) {
        std::set<std::string> targets;
        for (const auto& rule : model.rules) {
            if (rule.variable.has_value() && !rule.variable->empty() &&
                (rule.type == "assignment" || rule.type == "rate")) {
                targets.insert(standardize_name(*rule.variable));
            }
        }
        for (const auto& ev : model.events) {
            for (const auto& assign : ev.assignments) {
                if (!assign.variable.empty()) {
                    targets.insert(standardize_name(assign.variable));
                }
            }
        }
        if (targets.count(standardize_name(reference_id)) > 0) {
            expression = reference_id;
        }
    }
    if (expression.empty()) {
        return std::nullopt;
    }
    SBMLReaction synthetic;
    synthetic.id = std::string(reaction_id) + "_stoichiometry";
    synthetic.kinetic_law = SBMLKineticLaw{expression, "", {}};
    std::string prepared = _prepared_kinetic_math(synthetic, model, false);
    return _rate_for_reaction(synthetic, model, std::nullopt, {}, nullptr,
                              nullptr, prepared, false, false, {});
}

std::optional<std::string> conversion_factor_for_species(std::string_view species_id,
                                                         const SBMLModel& model) {
    std::optional<std::string> factor_id;
    if (auto sit = model.species.find(std::string(species_id)); sit != model.species.end()) {
        if (sit->second.conversion_factor.has_value() && !sit->second.conversion_factor->empty()) {
            factor_id = sit->second.conversion_factor;
        }
    }
    if (!factor_id.has_value() && model.conversion_factor.has_value() &&
        !model.conversion_factor->empty()) {
        factor_id = model.conversion_factor;
    }
    if (!factor_id.has_value()) {
        return std::nullopt;
    }
    std::string factor_std = standardize_name(*factor_id);
    const SBMLParameter* parameter = nullptr;
    if (auto pit = model.parameters.find(*factor_id); pit != model.parameters.end()) {
        parameter = &pit->second;
    }
    bool is_constant = parameter ? parameter->constant : true;
    std::set<std::string> rule_types;
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty() &&
            standardize_name(*rule.variable) == factor_std) {
            rule_types.insert(rule.type);
        }
    }
    if (rule_types.count("rate") > 0) {
        return _synthetic_amount_observable_name(factor_std, _reserved_model_names(model));
    }
    if (rule_types.count("assignment") > 0) {
        return factor_std + "()";
    }
    bool modified_by_event = false;
    for (const auto& ev : model.events) {
        for (const auto& assign : ev.assignments) {
            if (!assign.variable.empty() && standardize_name(assign.variable) == factor_std) {
                modified_by_event = true;
                break;
            }
        }
        if (modified_by_event) break;
    }
    bool referenced_by_algebraic = false;
    for (const auto& rule : model.rules) {
        if (rule.type != "algebraic") continue;
        for (const auto& tok : find_plain_identifiers(rule.math)) {
            if (standardize_name(tok) == factor_std) {
                referenced_by_algebraic = true;
                break;
            }
        }
        if (referenced_by_algebraic) break;
    }
    if (referenced_by_algebraic && !is_constant && !modified_by_event) {
        std::set<std::string> alg_targets;
        try {
            for (const auto& t : native_algebraic_targets(model)) {
                alg_targets.insert(standardize_name(t));
            }
        } catch (const std::exception&) {
        }
        if (alg_targets.count(factor_std) > 0) {
            return factor_std + "_amt";
        }
    }
    if (!is_constant || modified_by_event || referenced_by_algebraic) {
        return factor_std;
    }
    if (parameter && std::isfinite(parameter->value)) {
        return format_number(parameter->value);
    }
    return factor_std;
}

std::optional<OrderedMap<std::string, std::optional<std::string>>>
mixed_conversion_factor_expressions(const SBMLReaction& reaction, const SBMLModel& model) {
    OrderedMap<std::string, std::optional<std::string>> expressions;
    auto collect = [&](const std::vector<SBMLSpeciesReference>& refs) {
        for (const auto& ref : refs) {
            if (is_ghost_empty_set(ref.species, &model)) continue;
            expressions.insert_or_assign(ref.species,
                                         conversion_factor_for_species(ref.species, model));
        }
    };
    collect(reaction.reactants);
    collect(reaction.products);
    std::set<std::optional<std::string>> unique_vals;
    for (const auto& [_, val] : expressions) {
        unique_vals.insert(val);
    }
    if (unique_vals.size() <= 1) {
        return std::nullopt;
    }
    return expressions;
}

std::optional<std::string> conversion_factor_for_reaction(const SBMLReaction& reaction,
                                                          SBMLModel& model) {
    if (mixed_conversion_factor_expressions(reaction, model).has_value()) {
        _record_import_warning(
            model,
            "Reaction \"" + reaction.id + "\" has species with differing "
            "conversionFactors; a single BNGL rule cannot apply different "
            "scalars per species, so the factor was not applied.",
            "conversionFactor",
            "dropped");
        return std::nullopt;
    }
    for (const auto& ref : reaction.reactants) {
        if (is_ghost_empty_set(ref.species, &model)) continue;
        auto f = conversion_factor_for_species(ref.species, model);
        if (f.has_value()) return f;
    }
    for (const auto& ref : reaction.products) {
        if (is_ghost_empty_set(ref.species, &model)) continue;
        auto f = conversion_factor_for_species(ref.species, model);
        if (f.has_value()) return f;
    }
    return std::nullopt;
}

bool has_package_warning(const SBMLModel& model, std::string_view package) {
    std::string category = "package:" + std::string(package);
    for (const auto& w : model.import_warnings) {
        if (w.category == category) return true;
    }
    return false;
}

bool expr_provably_nonnegative(std::string_view expr_text,
                               const SBMLModel& model,
                               int depth = 0) {
    if (depth > 2 || trim_copy(expr_text).empty()) {
        return false;
    }
    MathExprPtr tree = parse_math_expr(expr_text);
    if (!tree) {
        return false;
    }

    std::set<std::string> assign_targets;
    std::unordered_map<std::string, std::string> rate_rules;
    for (const auto& rule : model.rules) {
        if (!rule.variable.has_value() || rule.variable->empty()) continue;
        std::string std_var = standardize_name(*rule.variable);
        if (rule.type == "assignment") {
            assign_targets.insert(std_var);
        } else if (rule.type == "rate") {
            rate_rules[std_var] = rule.math;
        }
    }
    std::unordered_map<std::string, std::vector<std::string>> event_assigns;
    for (const auto& ev : model.events) {
        for (const auto& assign : ev.assignments) {
            if (!assign.variable.empty()) {
                event_assigns[standardize_name(assign.variable)].push_back(assign.math);
            }
        }
    }

    auto name_nonnegative = [&](std::string_view name) -> bool {
        std::string_view base = name;
        if (base.size() > 4 && base.substr(base.size() - 4) == "_amt") {
            base.remove_suffix(4);
        }
        std::string std_base = standardize_name(base);
        if (assign_targets.count(std_base) > 0) {
            return false;
        }
        if (auto eait = event_assigns.find(std_base); eait != event_assigns.end()) {
            for (const auto& m : eait->second) {
                auto val = parse_finite_number(m);
                if (!val.has_value() || *val < 0.0) {
                    return false;
                }
            }
        }
        if (auto rrit = rate_rules.find(std_base); rrit != rate_rules.end()) {
            if (!expr_provably_nonnegative(rrit->second, model, depth + 1)) {
                return false;
            }
        }
        for (const auto& [pid, param] : model.parameters) {
            if (standardize_name(pid) == std_base) {
                return std::isfinite(param.value) && param.value >= 0.0;
            }
        }
        for (const auto& [sid, sp] : model.species) {
            if (standardize_name(sid) == std_base) {
                if (rate_rules.count(std_base) > 0) {
                    double v = sp.initial_amount_set.value_or(false)
                        ? sp.initial_amount
                        : sp.initial_concentration;
                    return std::isfinite(v) && v >= 0.0;
                }
                return true;
            }
        }
        for (const auto& [_, rxn] : model.reactions) {
            auto check_refs = [&](const std::vector<SBMLSpeciesReference>& refs) -> std::optional<bool> {
                for (const auto& ref : refs) {
                    if (ref.id.has_value() && standardize_name(*ref.id) == std_base) {
                        return std::isfinite(ref.stoichiometry) && ref.stoichiometry >= 0.0;
                    }
                }
                return std::nullopt;
            };
            if (auto r = check_refs(rxn.reactants); r.has_value()) return *r;
            if (auto r = check_refs(rxn.products); r.has_value()) return *r;
        }
        return false;
    };

    std::function<bool(const MathExprPtr&)> node_nonnegative = [&](const MathExprPtr& node) -> bool {
        if (!node) return false;
        return std::visit([&](const auto& n) -> bool {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return std::isfinite(n.value) && n.value >= 0.0;
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                return n.op == UnaryOpKind::Plus && node_nonnegative(n.operand);
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                if (n.op == BinOpKind::Add || n.op == BinOpKind::Mul ||
                    n.op == BinOpKind::Div || n.op == BinOpKind::Pow) {
                    return node_nonnegative(n.left) && node_nonnegative(n.right);
                }
                return false;
            } else if constexpr (std::is_same_v<T, CallExpr>) {
                std::string fn = ascii_lower(n.func);
                if ((fn == "exp" || fn == "abs") && n.args.size() == 1) {
                    return true;
                }
                if (fn.size() > 3 && fn.compare(0, 3, "_c_") == 0 && n.args.empty()) {
                    return name_nonnegative(std::string_view(n.func).substr(3));
                }
                return false;
            } else if constexpr (std::is_same_v<T, SymbolExpr>) {
                return name_nonnegative(n.name);
            } else {
                return false;
            }
        }, node->node);
    };

    return node_nonnegative(tree);
}

bool variable_stoich_term_nonnegative(std::string_view coeff_expr,
                                      std::string_view source_flux,
                                      const std::optional<std::string>& factor_expr,
                                      const SBMLModel& model) {
    if (!expr_provably_nonnegative(coeff_expr, model)) return false;
    if (!expr_provably_nonnegative(source_flux, model)) return false;
    if (factor_expr.has_value() && !expr_provably_nonnegative(*factor_expr, model)) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Seed expression folding helpers
// ---------------------------------------------------------------------------

bool add_seed_symbol(std::unordered_map<std::string, double>& symbols,
                     std::string_view name,
                     double value) {
    if (!std::isfinite(value) || name.empty()) {
        return false;
    }
    std::string text(name);
    std::string std_name = standardize_name(text);
    const bool same = (std_name == text);
    symbols[std::move(text)] = value;
    if (!same) {
        symbols[std::move(std_name)] = value;
    }
    return true;
}

bool set_seed_symbol_if_changed(std::unordered_map<std::string, double>& symbols,
                                std::string_view name,
                                double value) {
    if (!std::isfinite(value) || name.empty()) {
        return false;
    }
    std::string text(name);
    std::string std_name = standardize_name(text);
    const bool same = (std_name == text);
    auto it1 = symbols.find(text);
    bool changed = (it1 == symbols.end() || it1->second != value);
    if (!same) {
        auto it2 = symbols.find(std_name);
        changed = changed || (it2 == symbols.end() || it2->second != value);
        symbols[std::move(std_name)] = value;
    }
    symbols[std::move(text)] = value;
    return changed;
}

bool is_plain_numeric_literal(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    if (s.empty()) return false;
    std::size_t i = 0;
    if (s[i] == '+' || s[i] == '-') ++i;
    bool has_digit = false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        has_digit = true;
        ++i;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            has_digit = true;
            ++i;
        }
    }
    if (!has_digit) return false;
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        bool has_exp_digit = false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            has_exp_digit = true;
            ++i;
        }
        if (!has_exp_digit) return false;
    }
    return i == s.size();
}

std::optional<double> parse_plain_numeric_literal(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    if (s.empty() || s.size() >= 64) return std::nullopt;
    char buf[64];
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    char* end = nullptr;
    const double val = std::strtod(buf, &end);
    if (end == buf + s.size() && std::isfinite(val)) {
        return val;
    }
    return std::nullopt;
}

// Resolve a single residual a*q + b at t=0. Its coefficients may change
// during integration, so the original residual must still be enforced by IDA.
struct AffineSeed {
    double slope;
    double offset;
};

std::optional<AffineSeed> affine_seed(
    const MathExprPtr& expr, const std::string& target,
    const std::unordered_map<std::string, double>& values) {
    if (!expr) return std::nullopt;
    if (const auto* n = std::get_if<NumberExpr>(&expr->node)) {
        return AffineSeed{0, n->value};
    }
    if (const auto* s = std::get_if<SymbolExpr>(&expr->node)) {
        if (s->name == target) return AffineSeed{1, 0};
        auto it = values.find(s->name);
        if (it == values.end()) return std::nullopt;
        return AffineSeed{0, it->second};
    }
    if (const auto* u = std::get_if<UnaryOpExpr>(&expr->node)) {
        auto a = affine_seed(u->operand, target, values);
        if (!a || u->op == UnaryOpKind::Not) return std::nullopt;
        if (u->op == UnaryOpKind::Plus) return a;
        return AffineSeed{-a->slope, -a->offset};
    }
    const auto* op = std::get_if<BinOpExpr>(&expr->node);
    if (!op) return std::nullopt;
    auto a = affine_seed(op->left, target, values);
    auto b = affine_seed(op->right, target, values);
    if (!a || !b) return std::nullopt;
    switch (op->op) {
        case BinOpKind::Add:
            return AffineSeed{a->slope + b->slope, a->offset + b->offset};
        case BinOpKind::Sub:
            return AffineSeed{a->slope - b->slope, a->offset - b->offset};
        case BinOpKind::Mul:
            if (a->slope != 0 && b->slope != 0) return std::nullopt;
            return AffineSeed{a->slope * b->offset + a->offset * b->slope,
                              a->offset * b->offset};
        case BinOpKind::Div:
            if (b->slope != 0 || b->offset == 0) return std::nullopt;
            return AffineSeed{a->slope / b->offset, a->offset / b->offset};
        default:
            return std::nullopt;
    }
}

struct SeedPrepCache {
    std::set<std::string> defined;
    std::vector<std::tuple<std::string, std::string, const SBMLReaction*>> reactions;
};

SeedPrepCache build_seed_prep_cache(const SBMLModel& model) {
    SeedPrepCache c;
    if (model.reactions.empty()) {
        return c;
    }
    for (const auto& [k, _] : model.parameters) {
        c.defined.insert(k);
        std::string s = standardize_name(k);
        if (s != k) c.defined.insert(std::move(s));
    }
    for (const auto& [k, _] : model.species) {
        c.defined.insert(k);
        std::string s = standardize_name(k);
        if (s != k) c.defined.insert(std::move(s));
    }
    for (const auto& [k, _] : model.compartments) {
        c.defined.insert(k);
        std::string s = standardize_name(k);
        if (s != k) c.defined.insert(std::move(s));
    }
    for (const auto& [k, _] : model.function_definitions) {
        c.defined.insert(k);
        std::string s = standardize_name(k);
        if (s != k) c.defined.insert(std::move(s));
    }
    c.reactions.reserve(model.reactions.size());
    for (const auto& [rxn_id, rxn] : model.reactions) {
        std::string std_id = standardize_name(rxn_id);
        if (c.defined.count(rxn_id) > 0 || c.defined.count(std_id) > 0) {
            continue;
        }
        c.reactions.emplace_back(rxn_id, std::move(std_id), &rxn);
    }
    return c;
}

std::string prepare_seed_expression(std::string_view expression,
                                    const SBMLModel& model,
                                    const SeedPrepCache* prep_cache = nullptr) {
    if (is_plain_numeric_literal(expression)) {
        return std::string(expression);
    }
    std::string result(expression);
    if (trim_copy(result).empty()) {
        return result;
    }
    if (!model.function_definitions.empty()) {
        result = extend_function(result, model.function_definitions);
    }
    if (model.reactions.empty()) {
        return result;
    }
    std::optional<SeedPrepCache> local_cache;
    if (prep_cache == nullptr) {
        local_cache.emplace(build_seed_prep_cache(model));
        prep_cache = &(*local_cache);
    }
    if (prep_cache->reactions.empty()) {
        return result;
    }
    std::set<std::string> handled;
    for (std::size_t iter = 0; iter <= model.reactions.size(); ++iter) {
        std::set<std::string> present = id_runs(result);
        for (const auto& tok : find_plain_identifiers(result)) {
            present.insert(tok);
        }
        bool changed = false;
        for (const auto& [rxn_id, std_id, rxn_ptr] : prep_cache->reactions) {
            if (handled.count(rxn_id) > 0) {
                continue;
            }
            if (present.count(rxn_id) == 0 && present.count(std_id) == 0) {
                continue;
            }
            handled.insert(rxn_id);
            std::string flux = reaction_flux_math(*rxn_ptr, model, rxn_id, true);
            if (trim_copy(flux).empty()) {
                continue;
            }
            std::set<std::string> aliases{rxn_id, std_id};
            std::string rewritten = rewrite_declared_id_runs(
                result, aliases, [&](std::string_view) { return "(" + flux + ")"; });
            if (rewritten != result) {
                result = std::move(rewritten);
                changed = true;
                break;
            }
        }
        if (!changed) break;
    }
    if (!model.function_definitions.empty()) {
        result = extend_function(result, model.function_definitions);
    }
    return result;
}

std::optional<double> substitute_seed_symbols(
    std::string_view expression,
    const std::unordered_map<std::string, double>& symbols,
    const std::set<std::string>& protected_names,
    bool already_converted = false) {
    if (is_plain_numeric_literal(expression)) {
        if (auto direct = parse_plain_numeric_literal(expression); direct.has_value()) {
            return direct;
        }
    }
    std::string result = already_converted
        ? std::string(expression)
        : convert_math_expression(expression, protected_names);
    if (is_plain_numeric_literal(result)) {
        if (auto direct = parse_plain_numeric_literal(result); direct.has_value()) {
            return direct;
        }
    }
    if (!symbols.empty() && !result.empty()) {
        auto is_word_char = [](unsigned char c) noexcept {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                   (c >= '0' && c <= '9') || c == '_';
        };
        bool all_word_keys = true;
        for (const auto& [sym, _] : symbols) {
            if (sym.empty()) {
                all_word_keys = false;
                break;
            }
            for (unsigned char c : sym) {
                if (!is_word_char(c)) {
                    all_word_keys = false;
                    break;
                }
            }
            if (!all_word_keys) break;
        }

        if (all_word_keys) {
            std::string tok;
            for (int pass = 0; pass < 8; ++pass) {
                std::string next_out;
                std::size_t i = 0;
                std::size_t last_emit = 0;
                int count = 0;
                const std::size_t n = result.size();
                while (i < n) {
                    if (!is_word_char(static_cast<unsigned char>(result[i]))) {
                        ++i;
                        continue;
                    }
                    const std::size_t start = i;
                    while (i < n && is_word_char(static_cast<unsigned char>(result[i]))) {
                        ++i;
                    }
                    const std::size_t end = i;
                    tok.assign(result.data() + start, end - start);
                    auto sit = symbols.find(tok);
                    if (sit == symbols.end()) continue;
                    std::size_t p = end;
                    while (p < n && std::isspace(static_cast<unsigned char>(result[p]))) {
                        ++p;
                    }
                    std::size_t replace_end = end;
                    bool ok = false;
                    if (p < n && result[p] == '(') {
                        std::size_t q = p + 1;
                        while (q < n && std::isspace(static_cast<unsigned char>(result[q]))) {
                            ++q;
                        }
                        if (q < n && result[q] == ')') {
                            replace_end = q + 1;
                            ok = true;
                        }
                    } else {
                        ok = true;
                    }
                    if (ok) {
                        if (next_out.empty()) next_out.reserve(n + 16);
                        if (start > last_emit) {
                            next_out.append(result.data() + last_emit, start - last_emit);
                        }
                        next_out.append(format_number(sit->second));
                        last_emit = replace_end;
                        i = replace_end;
                        ++count;
                    }
                }
                if (count == 0) break;
                if (last_emit < n) {
                    next_out.append(result.data() + last_emit, n - last_emit);
                }
                result = std::move(next_out);
            }
        } else {
            std::unordered_map<std::string, std::string> formatted;
            for (int pass = 0; pass < 8; ++pass) {
                std::vector<const std::string*> present;
                for (const auto& [sym, val] : symbols) {
                    if (!sym.empty() && result.find(sym) != std::string::npos) {
                        present.push_back(&sym);
                        if (formatted.find(sym) == formatted.end()) {
                            formatted.emplace(sym, format_number(val));
                        }
                    }
                }
                if (present.empty()) break;
                std::sort(present.begin(), present.end(),
                          [](const std::string* a, const std::string* b) {
                              if (a->size() != b->size()) return a->size() > b->size();
                              return *a < *b;
                          });
                std::unordered_map<char, std::vector<const std::string*>> by_first;
                for (const std::string* sym_ptr : present) {
                    by_first[(*sym_ptr)[0]].push_back(sym_ptr);
                }
                std::string next_out;
                next_out.reserve(result.size());
                std::size_t i = 0;
                int count = 0;
                while (i < result.size()) {
                    auto fit = by_first.find(result[i]);
                    bool matched = false;
                    if (fit != by_first.end()) {
                        for (const std::string* sym_ptr : fit->second) {
                            const std::string& sym = *sym_ptr;
                            if (i + sym.size() > result.size()) continue;
                            if (result.compare(i, sym.size(), sym) != 0) continue;
                            std::size_t end = i + sym.size();
                            if (!has_word_boundaries(result, i, end)) continue;
                            std::size_t p = end;
                            while (p < result.size() &&
                                   std::isspace(static_cast<unsigned char>(result[p]))) {
                                ++p;
                            }
                            std::size_t replace_end = end;
                            bool ok = false;
                            if (p < result.size() && result[p] == '(') {
                                std::size_t q = p + 1;
                                while (q < result.size() &&
                                       std::isspace(static_cast<unsigned char>(result[q]))) {
                                    ++q;
                                }
                                if (q < result.size() && result[q] == ')') {
                                    replace_end = q + 1;
                                    ok = true;
                                }
                            } else {
                                ok = true;
                            }
                            if (ok) {
                                next_out.append(formatted.at(sym));
                                i = replace_end;
                                ++count;
                                matched = true;
                                break;
                            }
                        }
                    }
                    if (!matched) {
                        next_out.push_back(result[i]);
                        ++i;
                    }
                }
                result = std::move(next_out);
                if (count == 0) break;
            }
        }
    }
    if (auto v = _evaluate_arithmetic(result); v.has_value()) {
        return v;
    }
    return _safe_numeric_expression(result, {});
}

OrderedMap<std::string, std::optional<double>> species_reference_stoichiometry_symbols(
    const SBMLModel& model) {
    OrderedMap<std::string, std::optional<double>> values;
    auto scan = [&](const std::vector<SBMLSpeciesReference>& refs) {
        for (const auto& ref : refs) {
            std::string ref_id = ref.id.has_value() ? trim_copy(*ref.id) : "";
            if (ref_id.empty() || values.contains(ref_id)) continue;
            if (!ref.stoichiometry_set || !std::isfinite(ref.stoichiometry)) {
                values.insert_or_assign(ref_id, std::nullopt);
            } else {
                values.insert_or_assign(ref_id, ref.stoichiometry);
            }
        }
    };
    for (const auto& [_, rxn] : model.reactions) {
        scan(rxn.reactants);
        scan(rxn.products);
    }
    return values;
}

std::string species_reference_stoichiometry_undefined_reason(const SBMLModel& model,
                                                             std::string_view symbol_id) {
    std::string preamble =
        "SBML Level 3 Version 2 Core Sec. 4.11.3 takes it from the species "
        "reference's stoichiometry attribute or from an initial assignment, ";
    for (const auto& ia : model.initial_assignments) {
        if (ia.symbol == symbol_id) {
            return preamble +
                   "and the source model's initial assignment for it could not be "
                   "resolved to a number at t=0.";
        }
    }
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() &&
            *rule.variable == symbol_id) {
            return preamble +
                   "and the source model's assignment rule for it could not be "
                   "resolved to a number at t=0.";
        }
    }
    return preamble + "and the source model supplies neither.";
}

void freeze_initial_only_parameters(
    SBMLModel& model,
    const std::unordered_map<std::string, double>& initial_values,
    const std::set<std::string>* only_symbols = nullptr) {
    std::set<std::string> controlled;
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty()) {
            controlled.insert(standardize_name(*rule.variable));
        }
    }
    for (const auto& ev : model.events) {
        for (const auto& assign : ev.assignments) {
            if (!assign.variable.empty()) {
                controlled.insert(standardize_name(assign.variable));
            }
        }
    }
    std::vector<SBMLInitialAssignment> retained;
    for (const auto& ia : model.initial_assignments) {
        std::string target = standardize_name(ia.symbol);
        if (only_symbols != nullptr && only_symbols->count(target) == 0) {
            retained.push_back(ia);
            continue;
        }
        SBMLParameter* param = nullptr;
        if (auto pit = model.parameters.find(ia.symbol); pit != model.parameters.end()) {
            param = &pit->second;
        } else if (auto pit2 = model.parameters.find(target); pit2 != model.parameters.end()) {
            param = &pit2->second;
        }
        SBMLCompartment* comp = nullptr;
        if (auto cit = model.compartments.find(ia.symbol); cit != model.compartments.end()) {
            comp = &cit->second;
        } else if (auto cit2 = model.compartments.find(target); cit2 != model.compartments.end()) {
            comp = &cit2->second;
        }
        std::optional<double> val;
        if (auto it = initial_values.find(ia.symbol); it != initial_values.end()) {
            val = it->second;
        } else if (auto it2 = initial_values.find(target); it2 != initial_values.end()) {
            val = it2->second;
        }
        if (!val.has_value() || !std::isfinite(*val) || controlled.count(target) > 0) {
            retained.push_back(ia);
            continue;
        }
        if (param != nullptr) {
            param->value = *val;
            param->value_set = true;
        } else if (comp != nullptr) {
            comp->size = *val;
            comp->size_set = true;
        } else {
            retained.push_back(ia);
        }
    }
    model.initial_assignments = std::move(retained);
}

std::string map_seed_identifiers(std::string_view expression, const SBMLModel& model) {
    std::string result(expression);
    for (const auto& [cid, _] : model.compartments) {
        result = replace_word_literal(
            result, cid, "__compartment_" + standardize_name(cid) + "__");
    }
    for (const auto& [pid, _] : model.parameters) {
        result = replace_word_literal(result, pid, standardize_name(pid));
    }
    for (const auto& [fid, fn] : model.function_definitions) {
        std::string emitted = standardize_name(!fn.name.empty() ? fn.name : fid);
        result = replace_word_literal(result, fid, emitted);
    }
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty()) {
            result = replace_word_literal(result, *rule.variable, standardize_name(*rule.variable));
        }
    }
    return result;
}

std::string format_seed_pattern(std::string_view pattern, bool fixed) {
    if (!fixed) {
        return std::string(pattern);
    }
    std::size_t colon = pattern.find(':');
    if (colon != std::string_view::npos && !pattern.empty() && pattern.front() == '@') {
        return std::string(pattern.substr(0, colon)) + ":$" +
               std::string(pattern.substr(colon + 1));
    }
    return "$" + std::string(pattern);
}

std::string strip_compartment_suffix(std::string_view pattern, std::string_view std_comp) {
    if (std_comp.empty()) {
        return std::string(pattern);
    }
    std::string needle = "@" + std::string(std_comp);
    std::string out;
    out.reserve(pattern.size());
    std::size_t pos = 0;
    std::size_t cursor = 0;
    while ((pos = pattern.find(needle, pos)) != std::string_view::npos) {
        std::size_t end = pos + needle.size();
        if (end >= pattern.size() || !is_word_char(pattern[end])) {
            out.append(pattern.substr(cursor, pos - cursor));
            pos = end;
            cursor = end;
        } else {
            pos = end;
        }
    }
    out.append(pattern.substr(cursor));
    return out;
}

std::string species_compartment_prefix_fn(std::string_view pattern, std::string_view compartment) {
    if (compartment.empty()) {
        return std::string(pattern);
    }
    std::string normalized = standardize_name(compartment);
    std::string stripped = strip_compartment_suffix(pattern, normalized);
    std::string prefix = "@" + normalized + ":";
    if (stripped.size() >= prefix.size() && stripped.compare(0, prefix.size(), prefix) == 0) {
        return stripped;
    }
    return prefix + stripped;
}

std::string reaction_pattern(std::string_view species_id,
                             const CoreSCT& sct,
                             const SBMLModel& model,
                             std::optional<std::string_view> compartment_override = std::nullopt,
                             bool species_compartment_prefix = false) {
    auto render = [&](const std::string& pat) -> std::string {
        if (species_compartment_prefix) {
            return species_compartment_prefix_fn(
                pat, compartment_override.value_or(std::string_view{}));
        }
        return pat;
    };

    if (model.multi_executable) {
        if (auto mit = model.multi_species_patterns.find(std::string(species_id));
            mit != model.multi_species_patterns.end() && !mit->second.empty()) {
            try {
                Species structure = read_from_string(mit->second);
                if (compartment_override.has_value() && !compartment_override->empty()) {
                    std::string default_comp;
                    if (auto sit = model.species.find(std::string(species_id));
                        sit != model.species.end()) {
                        default_comp = sit->second.compartment;
                    }
                    override_structure_compartment(structure, *compartment_override, default_comp);
                }
                return render(_pattern(structure));
            } catch (const std::exception&) {
            }
        }
    }

    auto eit = sct.entries.find(std::string(species_id));
    auto sit = model.species.find(std::string(species_id));
    if (eit != sct.entries.end()) {
        std::string_view comp = compartment_override.has_value()
            ? *compartment_override
            : (sit != model.species.end() ? std::string_view(sit->second.compartment)
                                          : std::string_view{});
        return render(_pattern(eit->second.structure, comp));
    }
    std::string name = standardize_name(
        (sit != model.species.end() && !sit->second.name.empty()) ? sit->second.name
                                                                  : species_id);
    return render("M_" + name + "()");
}

// ---------------------------------------------------------------------------
// Function block helpers
// ---------------------------------------------------------------------------

std::string rewrite_zero_argument_calls(std::string_view expression,
                                        const std::set<std::string>& names) {
    return rewrite_declared_id_runs(
        expression, names, [](std::string_view name) { return std::string(name) + "()"; });
}

std::vector<std::string> inline_constant_function_calls(
    const std::vector<std::string>& function_lines,
    const OrderedMap<std::string, SBMLParameter>& parameters) {
    auto canonical_name = [](std::string_view name) -> std::string {
        static constexpr std::string_view kPrefixes[] = {
            RATE_RULE_POS_PREFIX,
            RATE_RULE_NEG_PREFIX,
            RATE_RULE_PREFIX,
            ASSIGN_RULE_PREFIX,
        };
        for (auto p : kPrefixes) {
            if (name.size() >= p.size() && name.compare(0, p.size(), p) == 0) {
                return std::string(name.substr(p.size()));
            }
        }
        return std::string(name);
    };

    struct ParsedLine {
        std::string indent;
        std::string name;
        std::string body;
        bool matched = false;
        std::string raw;
    };

    auto parse_def = [](const std::string& line) -> ParsedLine {
        ParsedLine pl;
        pl.raw = line;
        std::size_t i = 0;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
            ++i;
        }
        pl.indent = line.substr(0, i);
        if (i >= line.size() || !is_ident_start(line[i])) return pl;
        std::size_t name_start = i;
        while (i < line.size() && is_word_char(line[i])) ++i;
        pl.name = line.substr(name_start, i - name_start);
        if (i + 1 >= line.size() || line[i] != '(' || line[i + 1] != ')') return pl;
        i += 2;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i >= line.size() || line[i] != '=') return pl;
        ++i;
        pl.body = trim_copy(std::string_view(line).substr(i));
        if (pl.body.empty()) return pl;
        pl.matched = true;
        return pl;
    };

    std::vector<ParsedLine> parsed_lines;
    parsed_lines.reserve(function_lines.size());
    OrderedMap<std::string, std::string> definitions;
    for (const auto& line : function_lines) {
        ParsedLine pl = parse_def(line);
        if (pl.matched && pl.name.compare(0, RATE_RULE_PREFIX.size(), RATE_RULE_PREFIX) != 0) {
            std::string cname = canonical_name(pl.name);
            if (!definitions.contains(cname)) {
                definitions.insert_or_assign(cname, pl.body);
            }
        }
        parsed_lines.push_back(std::move(pl));
    }
    if (definitions.empty()) {
        return function_lines;
    }

    static const std::set<std::string> kMathNames{
        "exp", "ln", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan",
        "sinh", "cosh", "tanh", "sqrt", "abs", "if", "pow", "power", "floor",
        "ceil", "min", "max", "rint", "piecewise", "piecewise_undefined",
        "quotient", "rem", "and", "or", "not", "time",
    };
    std::set<std::string> param_names;
    for (const auto& [pid, _] : parameters) {
        param_names.insert(pid);
    }

    OrderedMap<std::string, std::string> constant_values;

    auto inline_known = [&](std::string_view body) -> std::string {
        std::string res(body);
        for (int pass = 0; pass < 8; ++pass) {
            bool changed = false;
            for (const auto& [name, val] : constant_values) {
                std::string needle = name + "()";
                if (res.find(needle) == std::string::npos) continue;
                std::string next_res;
                next_res.reserve(res.size());
                std::size_t pos = 0;
                std::size_t cursor = 0;
                bool local_changed = false;
                while ((pos = res.find(needle, pos)) != std::string::npos) {
                    bool prev_ok = (pos == 0) || !is_word_char(res[pos - 1]);
                    if (prev_ok) {
                        next_res.append(res, cursor, pos - cursor);
                        next_res.push_back('(');
                        next_res.append(val);
                        next_res.push_back(')');
                        pos += needle.size();
                        cursor = pos;
                        local_changed = true;
                    } else {
                        ++pos;
                    }
                }
                if (local_changed) {
                    next_res.append(res, cursor, res.size() - cursor);
                    res = std::move(next_res);
                    changed = true;
                }
            }
            if (!changed) break;
        }
        return res;
    };

    auto constant_body = [&](std::string_view body) -> std::optional<std::string> {
        if (body.find("_c_") != std::string_view::npos ||
            body.find("_amt") != std::string_view::npos ||
            contains_call_literal(body, "time")) {
            return std::nullopt;
        }
        std::string res = inline_known(body);
        std::size_t i = 0;
        while (i < res.size()) {
            if (is_ident_start(res[i]) && (i == 0 || !is_word_char(res[i - 1]))) {
                std::size_t start = i;
                ++i;
                while (i < res.size() && is_word_char(res[i])) ++i;
                std::string name = res.substr(start, i - start);
                std::size_t lp = i;
                while (lp < res.size() && std::isspace(static_cast<unsigned char>(res[lp]))) ++lp;
                if (lp < res.size() && res[lp] == '(') {
                    std::size_t rp = lp + 1;
                    while (rp < res.size() && std::isspace(static_cast<unsigned char>(res[rp]))) ++rp;
                    if (rp < res.size() && res[rp] == ')') {
                        if (kMathNames.count(name) == 0) {
                            return std::nullopt;
                        }
                    }
                } else {
                    if (kMathNames.count(name) == 0 && param_names.count(name) == 0) {
                        return std::nullopt;
                    }
                }
            } else {
                ++i;
            }
        }
        return res;
    };

    for (int pass = 0; pass < 8; ++pass) {
        bool changed = false;
        for (const auto& [name, body] : definitions) {
            if (constant_values.contains(name)) continue;
            auto val = constant_body(body);
            if (val.has_value()) {
                constant_values.insert_or_assign(name, std::move(*val));
                changed = true;
            }
        }
        if (!changed) break;
    }

    if (constant_values.empty()) {
        return function_lines;
    }

    std::vector<std::string> rewritten;
    rewritten.reserve(parsed_lines.size());
    for (const auto& pl : parsed_lines) {
        if (!pl.matched) {
            rewritten.push_back(pl.raw);
            continue;
        }
        std::string cname = canonical_name(pl.name);
        std::string body;
        if (auto it = constant_values.find(cname); it != constant_values.end()) {
            body = it->second;
        } else {
            body = inline_known(pl.body);
        }
        rewritten.push_back(pl.indent + pl.name + "() = " + body);
    }
    return rewritten;
}

// ---------------------------------------------------------------------------
// Distrib closure & colliding compartment-parameter disambiguation
// ---------------------------------------------------------------------------

bool has_distrib_call(std::string_view text) noexcept {
    static constexpr std::string_view kPrefix = "distrib_";
    std::size_t pos = 0;
    while ((pos = text.find(kPrefix, pos)) != std::string_view::npos) {
        bool left_ok = (pos == 0) || !is_word_char(text[pos - 1]);
        std::size_t i = pos + kPrefix.size();
        if (left_ok && i < text.size() && is_word_char(text[i])) {
            while (i < text.size() && is_word_char(text[i])) ++i;
            while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
            if (i < text.size() && text[i] == '(') return true;
        }
        pos += kPrefix.size();
    }
    return false;
}

std::pair<std::set<std::string>, std::set<std::string>> distrib_initial_assignment_closure(
    const SBMLModel& model) {
    std::set<std::string> distrib_ia_symbols;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty() && has_distrib_call(ia.math)) {
            distrib_ia_symbols.insert(ia.symbol);
        }
    }
    std::set<std::string> distrib_dep_symbols = distrib_ia_symbols;
    std::vector<const SBMLRule*> assign_rules;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty() &&
            !rule.math_from_empty_boolean) {
            assign_rules.push_back(&rule);
        }
    }
    auto is_conc_in_dep_comp = [&](const std::string& sym) -> bool {
        auto sp_it = model.species.find(sym);
        if (sp_it == model.species.end() || sp_it->second.has_only_substance_units ||
            sp_it->second.compartment.empty()) {
            return false;
        }
        if (distrib_dep_symbols.count(sp_it->second.compartment) == 0) {
            return false;
        }
        auto comp_it = model.compartments.find(sp_it->second.compartment);
        return comp_it == model.compartments.end() || comp_it->second.spatial_dimensions != 0.0;
    };

    while (!distrib_dep_symbols.empty()) {
        bool added = false;
        for (const auto& ia : model.initial_assignments) {
            if (!ia.symbol.empty() && distrib_ia_symbols.count(ia.symbol) == 0) {
                bool match = is_conc_in_dep_comp(ia.symbol);
                if (!match) {
                    for (const auto& s : distrib_dep_symbols) {
                        if (contains_word_literal(ia.math, s)) {
                            match = true;
                            break;
                        }
                    }
                }
                if (match) {
                    distrib_ia_symbols.insert(ia.symbol);
                    distrib_dep_symbols.insert(ia.symbol);
                    added = true;
                }
            }
        }
        for (const SBMLRule* rule : assign_rules) {
            const std::string& var = *rule->variable;
            if (distrib_dep_symbols.count(var) == 0) {
                bool match = is_conc_in_dep_comp(var);
                if (!match) {
                    for (const auto& s : distrib_dep_symbols) {
                        if (contains_word_literal(rule->math, s)) {
                            match = true;
                            break;
                        }
                    }
                }
                if (match) {
                    distrib_dep_symbols.insert(var);
                    added = true;
                }
            }
        }
        if (!added) break;
    }
    return {std::move(distrib_ia_symbols), std::move(distrib_dep_symbols)};
}

struct DisambiguatedCompParams {
    std::optional<SBMLModel> modified_model;
    OrderedMap<std::string, std::pair<std::string, std::string>> swaps;
};

DisambiguatedCompParams disambiguate_colliding_compartment_parameters(const SBMLModel& model) {
    std::unordered_map<std::string, std::string> comp_param_names;
    for (const auto& [cid, _] : model.compartments) {
        std::string scid = standardize_name(cid);
        comp_param_names["__compartment_" + scid + "__"] = scid;
    }
    std::unordered_map<std::string, std::string> conc_helper_names;
    for (const auto& [sid, _] : model.species) {
        std::string ssid = standardize_name(sid);
        conc_helper_names["_c_" + ssid] = ssid;
    }

    std::vector<std::string> colliding_comp;
    std::set<std::string> colliding_comp_set;
    std::vector<std::string> colliding_conc;
    for (const auto& [pid, _] : model.parameters) {
        std::string std_pid = standardize_name(pid);
        if (comp_param_names.count(std_pid) > 0) {
            colliding_comp.push_back(pid);
            colliding_comp_set.insert(pid);
        }
    }
    for (const auto& [pid, _] : model.parameters) {
        if (colliding_comp_set.count(pid) > 0) continue;
        std::string std_pid = standardize_name(pid);
        if (conc_helper_names.count(std_pid) > 0) {
            colliding_conc.push_back(pid);
        }
    }
    DisambiguatedCompParams res;
    if (colliding_comp.empty() && colliding_conc.empty()) {
        return res;
    }

    res.modified_model = model;
    SBMLModel& working = *res.modified_model;
    std::set<std::string> used_names;
    for (const auto& [k, _] : working.parameters) used_names.insert(standardize_name(k));
    for (const auto& [k, _] : working.species) used_names.insert(standardize_name(k));
    for (const auto& [k, _] : working.compartments) used_names.insert(standardize_name(k));
    for (const auto& [k, _] : working.function_definitions) used_names.insert(standardize_name(k));

    std::unordered_map<std::string, std::string> rename_map;
    for (const auto& pid : colliding_comp) {
        std::string std_pid = standardize_name(pid);
        const std::string& std_cid = comp_param_names.at(std_pid);
        std::string temp_user = "__bng3_user_param_" + std_cid + "__";
        int suffix = 1;
        while (used_names.count(temp_user) > 0) {
            temp_user = "__bng3_user_param_" + std_cid + "_" + std::to_string(suffix) + "__";
            ++suffix;
        }
        used_names.insert(temp_user);
        std::string comp_alias = "__bng3_compartment_" + std_cid + "__";
        suffix = 1;
        while (used_names.count(comp_alias) > 0) {
            comp_alias = "__bng3_compartment_" + std_cid + "_" + std::to_string(suffix) + "__";
            ++suffix;
        }
        used_names.insert(comp_alias);
        res.swaps.insert_or_assign(std_pid, std::make_pair(temp_user, comp_alias));
        rename_map[pid] = temp_user;
        rename_map[std_pid] = temp_user;
        SBMLParameter p = working.parameters.at(pid);
        working.parameters.erase(pid);
        p.id = temp_user;
        working.parameters.insert_or_assign(temp_user, std::move(p));
    }
    for (const auto& pid : colliding_conc) {
        std::string std_pid = standardize_name(pid);
        const std::string& std_sid = conc_helper_names.at(std_pid);
        std::string temp_user = "__bng3_user_conc_" + std_sid + "__";
        int suffix = 1;
        while (used_names.count(temp_user) > 0) {
            temp_user = "__bng3_user_conc_" + std_sid + "_" + std::to_string(suffix) + "__";
            ++suffix;
        }
        used_names.insert(temp_user);
        std::string conc_alias = "__bng3_c_" + std_sid;
        suffix = 1;
        while (used_names.count(conc_alias) > 0) {
            conc_alias = "__bng3_c_" + std_sid + "_" + std::to_string(suffix);
            ++suffix;
        }
        used_names.insert(conc_alias);
        res.swaps.insert_or_assign(std_pid, std::make_pair(temp_user, conc_alias));
        rename_map[pid] = temp_user;
        rename_map[std_pid] = temp_user;
        SBMLParameter p = working.parameters.at(pid);
        working.parameters.erase(pid);
        p.id = temp_user;
        working.parameters.insert_or_assign(temp_user, std::move(p));
    }

    std::vector<std::string> keys;
    keys.reserve(rename_map.size());
    for (const auto& [k, _] : rename_map) keys.push_back(k);
    std::sort(keys.begin(), keys.end(), [](const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return a < b;
    });

    auto sub_expr = [&](std::string& expr) {
        if (expr.empty()) return;
        for (const auto& k : keys) {
            expr = replace_word_literal(expr, k, rename_map.at(k));
        }
    };

    if (working.conversion_factor.has_value()) {
        if (auto it = rename_map.find(*working.conversion_factor); it != rename_map.end()) {
            working.conversion_factor = it->second;
        }
    }
    for (auto& [_, sp] : working.species) {
        if (sp.conversion_factor.has_value()) {
            if (auto it = rename_map.find(*sp.conversion_factor); it != rename_map.end()) {
                sp.conversion_factor = it->second;
            }
        }
    }
    for (auto& [_, rxn] : working.reactions) {
        if (rxn.kinetic_law.has_value()) {
            sub_expr(rxn.kinetic_law->math);
        }
    }
    for (auto& rule : working.rules) {
        if (rule.variable.has_value()) {
            if (auto it = rename_map.find(*rule.variable); it != rename_map.end()) {
                rule.variable = it->second;
            }
        }
        sub_expr(rule.math);
    }
    for (auto& ia : working.initial_assignments) {
        if (auto it = rename_map.find(ia.symbol); it != rename_map.end()) {
            ia.symbol = it->second;
        }
        sub_expr(ia.math);
    }
    for (auto& ev : working.events) {
        sub_expr(ev.trigger);
        if (ev.delay.has_value()) sub_expr(*ev.delay);
        if (ev.priority.has_value()) sub_expr(*ev.priority);
        for (auto& assign : ev.assignments) {
            if (auto it = rename_map.find(assign.variable); it != rename_map.end()) {
                assign.variable = it->second;
            }
            sub_expr(assign.math);
        }
    }
    for (auto& [_, fn] : working.function_definitions) {
        sub_expr(fn.math);
    }
    return res;
}

// ---------------------------------------------------------------------------
// Piecewise time & state breakpoint extraction
// ---------------------------------------------------------------------------

bool model_has_piecewise_call(const SBMLModel& model) {
    auto has_pw = [](std::string_view s) {
        return s.find("piecewise(") != std::string_view::npos ||
               s.find("if(") != std::string_view::npos;
    };
    for (const auto& rule : model.rules) {
        if (has_pw(rule.math)) return true;
    }
    for (const auto& [_, rxn] : model.reactions) {
        if (has_pw(get_kinetic_math(rxn.kinetic_law))) return true;
    }
    for (const auto& [_, fn] : model.function_definitions) {
        if (has_pw(fn.math)) return true;
    }
    return false;
}

std::vector<double> extract_piecewise_time_breakpoints(const SBMLModel& model,
                                                       std::string_view model_text) {
    if (!model_has_piecewise_call(model)) {
        return {};
    }
    std::unordered_map<std::string, double> param_vals;
    for (const auto& [pid, param] : model.parameters) {
        if (std::isfinite(param.value)) {
            param_vals[standardize_name(pid)] = param.value;
            param_vals[pid] = param.value;
        }
    }

    auto parse_term_at = [&](std::size_t pos, std::size_t& end_out) -> std::optional<std::string> {
        if (pos >= model_text.size()) return std::nullopt;
        std::size_t i = pos;
        if (is_ident_start(model_text[i])) {
            ++i;
            while (i < model_text.size() && is_word_char(model_text[i])) ++i;
            end_out = i;
            return std::string(model_text.substr(pos, i - pos));
        }
        if (model_text[i] == '+' || model_text[i] == '-') {
            ++i;
        }
        std::size_t digits_start = i;
        while (i < model_text.size() && std::isdigit(static_cast<unsigned char>(model_text[i]))) ++i;
        bool has_dot = false;
        if (i < model_text.size() && model_text[i] == '.') {
            has_dot = true;
            ++i;
            while (i < model_text.size() && std::isdigit(static_cast<unsigned char>(model_text[i]))) ++i;
        }
        if (i == digits_start || (has_dot && i == digits_start + 1)) {
            return std::nullopt;
        }
        if (i < model_text.size() && (model_text[i] == 'e' || model_text[i] == 'E')) {
            std::size_t exp_pos = i + 1;
            if (exp_pos < model_text.size() && (model_text[exp_pos] == '+' || model_text[exp_pos] == '-')) {
                ++exp_pos;
            }
            if (exp_pos < model_text.size() && std::isdigit(static_cast<unsigned char>(model_text[exp_pos]))) {
                i = exp_pos;
                while (i < model_text.size() && std::isdigit(static_cast<unsigned char>(model_text[i]))) ++i;
            }
        }
        end_out = i;
        return std::string(model_text.substr(pos, i - pos));
    };

    auto is_cmp_op = [&](std::size_t pos, std::size_t& end_out) -> bool {
        if (pos + 1 < model_text.size()) {
            std::string_view two = model_text.substr(pos, 2);
            if (two == ">=" || two == "<=" || two == "==" || two == "!=") {
                end_out = pos + 2;
                return true;
            }
        }
        if (pos < model_text.size() && (model_text[pos] == '>' || model_text[pos] == '<')) {
            end_out = pos + 1;
            return true;
        }
        return false;
    };

    auto skip_ws = [&](std::size_t pos) {
        while (pos < model_text.size() && std::isspace(static_cast<unsigned char>(model_text[pos]))) {
            ++pos;
        }
        return pos;
    };

    auto match_time_call = [&](std::size_t pos, std::size_t& end_out) -> bool {
        if (pos + 4 > model_text.size()) return false;
        if (model_text.compare(pos, 4, "time") != 0) return false;
        if (!has_word_boundaries(model_text, pos, pos + 4)) return false;
        std::size_t p = skip_ws(pos + 4);
        if (p >= model_text.size() || model_text[p] != '(') return false;
        p = skip_ws(p + 1);
        if (p >= model_text.size() || model_text[p] != ')') return false;
        end_out = p + 1;
        return true;
    };

    std::vector<double> breakpoints;
    auto record_term = [&](const std::string& raw_val) {
        double t_val = 0.0;
        if (auto it = param_vals.find(raw_val); it != param_vals.end()) {
            t_val = it->second;
        } else if (auto v = parse_finite_number(raw_val); v.has_value()) {
            t_val = *v;
        } else {
            return;
        }
        if (std::isfinite(t_val) && t_val > 0.0) {
            bool dup = false;
            for (double existing : breakpoints) {
                if (std::abs(t_val - existing) <= 1e-12) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                breakpoints.push_back(t_val);
            }
        }
    };

    for (std::size_t i = 0; i < model_text.size() && breakpoints.size() < 500; ++i) {
        // Pattern 1: time() <cmp> <term>
        std::size_t time_end = 0;
        if (match_time_call(i, time_end)) {
            std::size_t op_pos = skip_ws(time_end);
            std::size_t op_end = 0;
            if (is_cmp_op(op_pos, op_end)) {
                std::size_t term_pos = skip_ws(op_end);
                std::size_t term_end = 0;
                if (auto term = parse_term_at(term_pos, term_end); term.has_value()) {
                    // For identifier term ensure word-delimiter at end
                    if (!is_word_char(term->back()) || term_end >= model_text.size() ||
                        !is_word_char(model_text[term_end])) {
                        record_term(*term);
                    }
                }
            }
            continue;
        }
        // Pattern 2: <term> <cmp> time()
        bool prev_word = (i > 0) && is_word_char(model_text[i - 1]);
        if (!prev_word) {
            std::size_t term_end = 0;
            if (auto term = parse_term_at(i, term_end); term.has_value()) {
                std::size_t op_pos = skip_ws(term_end);
                std::size_t op_end = 0;
                if (is_cmp_op(op_pos, op_end)) {
                    std::size_t t_pos = skip_ws(op_end);
                    std::size_t t_end = 0;
                    if (match_time_call(t_pos, t_end)) {
                        record_term(*term);
                    }
                }
            }
        }
    }
    std::sort(breakpoints.begin(), breakpoints.end());
    return breakpoints;
}

std::vector<std::string> extract_bngl_section_lines(std::string_view model_text,
                                                    std::string_view section_name) {
    std::vector<std::string> out;
    std::string begin_marker = "begin " + ascii_lower(section_name);
    std::string end_marker = "end " + ascii_lower(section_name);
    bool in_section = false;
    std::size_t pos = 0;
    while (pos <= model_text.size()) {
        std::size_t nl = model_text.find('\n', pos);
        std::string_view raw_line = (nl == std::string_view::npos)
            ? model_text.substr(pos)
            : model_text.substr(pos, nl - pos);
        if (!raw_line.empty() && raw_line.back() == '\r') raw_line.remove_suffix(1);
        std::string trimmed = trim_copy(raw_line);
        std::string lowered = ascii_lower(trimmed);
        if (!in_section) {
            if (lowered == begin_marker) {
                in_section = true;
            }
        } else {
            if (lowered == end_marker) {
                break;
            }
            std::size_t hash = raw_line.find('#');
            std::string_view code = (hash == std::string_view::npos)
                ? raw_line
                : raw_line.substr(0, hash);
            std::string clean = trim_copy(code);
            if (!clean.empty()) {
                out.push_back(std::move(clean));
            }
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> extract_piecewise_state_breakpoints(
    const SBMLModel& model,
    std::string_view model_text) {
    if (!model_has_piecewise_call(model)) {
        return {};
    }
    std::set<std::string> obs_names;
    for (const auto& line : extract_bngl_section_lines(model_text, "observables")) {
        std::istringstream iss(line);
        std::string kind, name;
        if (iss >> kind >> name) {
            obs_names.insert(name);
        }
    }
    if (obs_names.empty()) {
        return {};
    }
    std::set<std::string> param_names;
    for (const auto& line : extract_bngl_section_lines(model_text, "parameters")) {
        std::istringstream iss(line);
        std::string name;
        if (iss >> name) {
            param_names.insert(name);
        }
    }
    std::unordered_map<std::string, std::string> zero_arg_fns;
    for (const auto& line : extract_bngl_section_lines(model_text, "functions")) {
        std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string lhs = trim_copy(std::string_view(line).substr(0, eq));
        if (lhs.size() >= 3 && lhs.substr(lhs.size() - 2) == "()") {
            std::string fn_name = trim_copy(std::string_view(lhs).substr(0, lhs.size() - 2));
            if (is_plain_ascii_ident(fn_name)) {
                zero_arg_fns[fn_name] = trim_copy(std::string_view(line).substr(eq + 1));
            }
        }
    }

    auto expand_helpers = [&](std::string_view expr) -> std::string {
        std::string cur(expr);
        for (int pass = 0; pass < 4; ++pass) {
            std::string nxt;
            nxt.reserve(cur.size());
            std::size_t i = 0;
            bool changed = false;
            while (i < cur.size()) {
                if (is_ident_start(cur[i]) && (i == 0 || !is_word_char(cur[i - 1]))) {
                    std::size_t start = i;
                    ++i;
                    while (i < cur.size() && is_word_char(cur[i])) ++i;
                    std::string fn = cur.substr(start, i - start);
                    std::size_t lp = i;
                    while (lp < cur.size() && std::isspace(static_cast<unsigned char>(cur[lp]))) ++lp;
                    if (lp < cur.size() && cur[lp] == '(') {
                        std::size_t rp = lp + 1;
                        while (rp < cur.size() && std::isspace(static_cast<unsigned char>(cur[rp]))) ++rp;
                        if (rp < cur.size() && cur[rp] == ')') {
                            if (fn == "time") {
                                nxt += "time";
                                i = rp + 1;
                                changed = true;
                                continue;
                            }
                            if (auto fit = zero_arg_fns.find(fn); fit != zero_arg_fns.end()) {
                                nxt.push_back('(');
                                nxt += fit->second;
                                nxt.push_back(')');
                                i = rp + 1;
                                changed = true;
                                continue;
                            }
                        }
                    }
                    nxt += fn;
                } else {
                    nxt.push_back(cur[i]);
                    ++i;
                }
            }
            if (!changed || nxt == cur) break;
            cur = std::move(nxt);
        }
        return cur;
    };

    std::function<std::pair<int, bool>(const MathExprPtr&)> classify_affine =
        [&](const MathExprPtr& node) -> std::pair<int, bool> {
        if (!node) return {-1, false};
        return std::visit([&](const auto& n) -> std::pair<int, bool> {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return {0, false};
            } else if constexpr (std::is_same_v<T, SymbolExpr>) {
                if (n.name == "time") return {1, false};
                if (obs_names.count(n.name) > 0) return {1, true};
                if (param_names.count(n.name) > 0) return {0, false};
                return {-1, false};
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                if (n.op == UnaryOpKind::Plus || n.op == UnaryOpKind::Minus) {
                    return classify_affine(n.operand);
                }
                return {-1, false};
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                auto [ldeg, lobs] = classify_affine(n.left);
                auto [rdeg, robs] = classify_affine(n.right);
                if (ldeg < 0 || rdeg < 0) return {-1, false};
                if (n.op == BinOpKind::Add || n.op == BinOpKind::Sub) {
                    return {std::max(ldeg, rdeg), lobs || robs};
                }
                if (n.op == BinOpKind::Mul) {
                    if (ldeg == 1 && rdeg == 1) return {-1, false};
                    return {std::max(ldeg, rdeg), lobs || robs};
                }
                if (n.op == BinOpKind::Div) {
                    if (rdeg == 0) return {ldeg, lobs};
                    return {-1, false};
                }
                return {-1, false};
            } else {
                return {-1, false};
            }
        }, node->node);
    };

    std::set<std::pair<std::string, std::string>> seen_pairs;
    std::vector<std::pair<std::string, std::string>> surfaces;

    auto try_add_compare = [&](std::string_view lhs_raw, std::string_view rhs_raw) {
        std::string lhs = expand_helpers(lhs_raw);
        std::string rhs = expand_helpers(rhs_raw);
        MathExprPtr ltree = parse_math_expr(lhs);
        MathExprPtr rtree = parse_math_expr(rhs);
        if (!ltree || !rtree) return;
        auto [ldeg, lobs] = classify_affine(ltree);
        auto [rdeg, robs] = classify_affine(rtree);
        if (ldeg < 0 || rdeg < 0 || !(lobs || robs)) return;
        UnparseOptions uopts;
        uopts.caret_power = false;
        std::string lhs_norm = unparse_math_expr(ltree, uopts);
        std::string rhs_norm = unparse_math_expr(rtree, uopts);
        std::pair<std::string, std::string> canonical =
            (lhs_norm <= rhs_norm) ? std::make_pair(lhs_norm, rhs_norm)
                                   : std::make_pair(rhs_norm, lhs_norm);
        if (seen_pairs.insert(canonical).second) {
            surfaces.emplace_back(std::move(lhs_norm), std::move(rhs_norm));
        }
    };

    std::function<void(const MathExprPtr&)> collect_compares = [&](const MathExprPtr& node) {
        if (!node) return;
        if (const auto* bo = std::get_if<BoolOpExpr>(&node->node)) {
            for (const auto& val : bo->values) collect_compares(val);
        } else if (const auto* uo = std::get_if<UnaryOpExpr>(&node->node)) {
            if (uo->op == UnaryOpKind::Not) collect_compares(uo->operand);
        } else if (const auto* cmp = std::get_if<CompareExpr>(&node->node)) {
            if (cmp->operands.size() == 2) {
                UnparseOptions uopts;
                uopts.caret_power = false;
                try_add_compare(unparse_math_expr(cmp->operands[0], uopts),
                                unparse_math_expr(cmp->operands[1], uopts));
            }
        }
    };

    std::vector<std::string> scan_lines = extract_bngl_section_lines(model_text, "functions");
    for (const auto& l : extract_bngl_section_lines(model_text, "reaction rules")) {
        scan_lines.push_back(l);
    }

    for (const auto& line : scan_lines) {
        std::size_t idx = 0;
        while (idx < line.size()) {
            // Find `\bif\s*\(`
            std::size_t found = line.find("if", idx);
            if (found == std::string::npos) break;
            if (!has_word_boundaries(line, found, found + 2)) {
                idx = found + 2;
                continue;
            }
            std::size_t lp = found + 2;
            while (lp < line.size() && std::isspace(static_cast<unsigned char>(line[lp]))) ++lp;
            if (lp >= line.size() || line[lp] != '(') {
                idx = found + 2;
                continue;
            }
            std::size_t start = lp + 1;
            int depth = 1;
            std::size_t pos = start;
            std::size_t comma_at = std::string::npos;
            while (pos < line.size() && depth > 0) {
                char ch = line[pos];
                if (ch == '(') ++depth;
                else if (ch == ')') --depth;
                else if (ch == ',' && depth == 1) {
                    comma_at = pos;
                    break;
                }
                ++pos;
            }
            if (comma_at != std::string::npos && comma_at > start) {
                std::string cond_raw = trim_copy(std::string_view(line).substr(start, comma_at - start));
                if (auto cond_ast = parse_math_expr(cond_raw)) {
                    collect_compares(cond_ast);
                }
            }
            idx = start;
            if (surfaces.size() >= 200) return surfaces;
        }
    }
    return surfaces;
}

std::vector<std::string> event_metadata_block(
    const SBMLModel& model,
    const OrderedMap<std::string, std::string>& species_to_pattern) {
    if (model.events.empty()) {
        return {};
    }
    std::vector<std::string> species_ids;
    species_ids.reserve(model.species.size());
    for (const auto& [sid, _] : model.species) {
        species_ids.push_back(sid);
    }
    std::sort(species_ids.begin(), species_ids.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });
    std::unordered_map<std::string, std::string> rep_map;
    for (const auto& sid : species_ids) {
        rep_map[sid] = standardize_name(sid) + "_amt";
    }
    auto bngl_expr = [&](std::string_view expr) -> std::string {
        if (expr.empty() || species_ids.empty()) return std::string(expr);
        std::string res(expr);
        for (const auto& sid : species_ids) {
            res = replace_word_literal(res, sid, rep_map.at(sid));
        }
        return res;
    };

    std::vector<std::string> lines{"# ==== SBML EVENT METADATA ===="};
    for (std::size_t idx = 0; idx < model.events.size(); ++idx) {
        const auto& ev = model.events[idx];
        std::string ev_id = !ev.id.empty() ? ev.id : ("event_" + std::to_string(idx));
        std::string ev_name = !ev.name.empty() ? ev.name : ev_id;
        std::string j = "{";
        j += "\"id\":" + json_escape(ev_id);
        j += ",\"name\":" + json_escape(ev_name);
        j += ",\"trigger\":" + json_escape(ev.trigger);
        j += ",\"bnglTrigger\":" + json_escape(bngl_expr(ev.trigger));
        j += ",\"delay\":";
        if (ev.delay.has_value()) j += json_escape(*ev.delay);
        else j += "null";
        j += ",\"bnglDelay\":";
        j += json_escape(ev.delay.has_value() ? bngl_expr(*ev.delay) : std::string{});
        j += ",\"priority\":";
        if (ev.priority.has_value()) j += json_escape(*ev.priority);
        else j += "null";
        j += ",\"bnglPriority\":";
        j += json_escape(ev.priority.has_value() ? bngl_expr(*ev.priority) : std::string{});
        j += ",\"useValuesFromTriggerTime\":" +
             std::string(ev.use_values_from_trigger_time ? "true" : "false");
        j += ",\"triggerInitialValue\":";
        if (ev.trigger_initial_value.has_value()) {
            j += (*ev.trigger_initial_value ? "true" : "false");
        } else {
            j += "null";
        }
        j += ",\"triggerPersistent\":";
        if (ev.trigger_persistent.has_value()) {
            j += (*ev.trigger_persistent ? "true" : "false");
        } else {
            j += "null";
        }
        j += ",\"assignments\":[";
        for (std::size_t a = 0; a < ev.assignments.size(); ++a) {
            if (a > 0) j.push_back(',');
            const auto& assign = ev.assignments[a];
            j += "{\"variable\":" + json_escape(assign.variable);
            j += ",\"math\":" + json_escape(assign.math);
            j += ",\"bnglVariable\":" + json_escape(standardize_name(assign.variable));
            j += ",\"bnglTarget\":";
            if (auto pit = species_to_pattern.find(assign.variable);
                pit != species_to_pattern.end()) {
                j += json_escape(pit->second);
            } else {
                j += "null";
            }
            j += ",\"bnglMath\":" + json_escape(bngl_expr(assign.math));
            j.push_back('}');
        }
        j += "]}";
        lines.push_back("# @sbml-event " + url_encode_strict(j));
    }
    lines.push_back("# ==============================");
    return lines;
}

std::string json_ensure_ascii(std::string_view json_utf8) {
    std::string out;
    out.reserve(json_utf8.size());
    const unsigned char* p = reinterpret_cast<const unsigned char*>(json_utf8.data());
    const std::size_t n = json_utf8.size();
    std::size_t i = 0;
    auto append_u16 = [&](uint16_t v) {
        static constexpr char kHex[] = "0123456789abcdef";
        out += "\\u";
        out.push_back(kHex[(v >> 12) & 0xF]);
        out.push_back(kHex[(v >> 8) & 0xF]);
        out.push_back(kHex[(v >> 4) & 0xF]);
        out.push_back(kHex[v & 0xF]);
    };
    while (i < n) {
        unsigned char c = p[i];
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        uint32_t cp = 0;
        std::size_t len = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | (p[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) |
                 ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
            len = 4;
        } else {
            cp = c;
            len = 1;
        }
        if (cp <= 0xFFFF) {
            append_u16(static_cast<uint16_t>(cp));
        } else {
            uint32_t u = cp - 0x10000;
            append_u16(static_cast<uint16_t>(0xD800 + (u >> 10)));
            append_u16(static_cast<uint16_t>(0xDC00 + (u & 0x3FF)));
        }
        i += len;
    }
    return out;
}

std::vector<std::string> source_metadata_block(const SBMLModel& model) {
    std::string payload = metadata_payload_json(model);
    if (payload.empty()) {
        return {};
    }
    bool empty_packages = payload.find("\"packages\":{}") != std::string::npos;
    bool zero_entities = payload.find("\"metadataEntities\":0") != std::string::npos;
    if (empty_packages && zero_entities) {
        return {};
    }
    std::string ascii_payload = json_ensure_ascii(payload);
    return {
        "# ==== SBML SOURCE METADATA ====",
        "# Source notes, CVTerms/MIRIAM annotations, SBO terms, and package declarations",
        "# are retained by the parser but are not executable BNGL state.",
        "# The ordin" "ary C++ SBML writer does not serialize this metadata channel.",
        "# @sbml-metadata " + url_encode_strict(ascii_payload),
        "# ================================",
    };
}

} // namespace

// ---------------------------------------------------------------------------
// Identifier collision & unspellable identifier diagnostics
// ---------------------------------------------------------------------------

void _report_identifier_collisions(SBMLModel& model) {
    {
        std::vector<std::string> cands;
        cands.reserve(model.compartments.size());
        for (const auto& [cid, _] : model.compartments) cands.push_back(cid);
        for (const auto& [generated, sbml_ids] : colliding_identifier_groups(cands)) {
            record_identifier_collision(
                model, "compartment", generated, sbml_ids,
                "the BNGL compartment block declares that name twice, once per "
                "compartment size");
        }
    }
    {
        std::vector<std::string> cands;
        cands.reserve(model.species.size());
        for (const auto& [sid, _] : model.species) cands.push_back(sid);
        for (const auto& [generated, sbml_ids] : colliding_identifier_groups(cands)) {
            record_identifier_collision(
                model, "species", generated, sbml_ids,
                "both species become one molecule type, so one seed amount is dropped "
                "and both share one reaction pattern");
        }
    }
    for (const auto& [generated, sbml_ids] :
         colliding_identifier_groups(declared_function_ids(model))) {
        record_identifier_collision(
            model, "function", generated, sbml_ids,
            "the function block declares that name twice with its two different bodies");
    }
    for (const auto& [generated, sbml_ids] :
         colliding_identifier_groups(declared_assignment_rule_ids(model))) {
        record_identifier_collision(
            model, "assignment rule target", generated, sbml_ids,
            "the function block declares that name twice, so only one of the two rule "
            "bodies is reachable");
    }
}

void _report_unspellable_identifiers(SBMLModel& model) {
    for (const auto& [sid, _] : model.species) {
        if (!is_sbml_id_run_fullmatch(sid)) {
            _record_import_warning(
                model,
                "SBML species id " + py_repr(sid) +
                    " contains a character this writer cannot match in expression text, so the "
                    "species reference keeps its source spelling; rename it to a legal SBML SId",
                "identifier",
                "dropped");
        }
    }
    for (const auto& [cid, _] : model.compartments) {
        if (!is_sbml_id_run_fullmatch(cid)) {
            _record_import_warning(
                model,
                "SBML compartment id " + py_repr(cid) +
                    " contains a character this writer cannot match in expression text, so the "
                    "compartment reference keeps its source spelling; rename it to a legal SBML SId",
                "identifier",
                "dropped");
        }
    }
    for (const auto& [rid, _] : model.reactions) {
        if (!is_sbml_id_run_fullmatch(rid)) {
            _record_import_warning(
                model,
                "SBML reaction id " + py_repr(rid) +
                    " contains a character this writer cannot match in expression text, so the "
                    "rate-law reference keeps its source spelling; rename it to a legal SBML SId",
                "identifier",
                "dropped");
        }
    }
}

// ---------------------------------------------------------------------------
// Core BNGL section writers
// ---------------------------------------------------------------------------

std::vector<std::string> write_parameters(const SBMLModel& model,
                                          const std::set<std::string>& assignment_variables,
                                          bool include_local_parameters) {
    std::vector<std::string> lines{"__Avogadro__ 1"};
    for (const auto& [compartment_id, compartment] : model.compartments) {
        std::string val = std::isfinite(compartment.size)
            ? format_number(compartment.size)
            : "1";
        lines.push_back("__compartment_" + standardize_name(compartment_id) + "__ " + val);
    }
    for (const auto& [parameter_id, parameter] : model.parameters) {
        std::string name = standardize_name(parameter_id);
        if (assignment_variables.count(name) > 0 || name == "__Avogadro__" ||
            name.compare(0, 14, "__compartment_") == 0) {
            continue;
        }
        lines.push_back(name + " " + curated_parameter_value(model, parameter_id, parameter.value));
    }
    std::set<std::string> event_targets;
    for (const auto& ev : model.events) {
        for (const auto& assign : ev.assignments) {
            if (!assign.variable.empty()) {
                event_targets.insert(standardize_name(assign.variable));
            }
        }
    }
    std::set<std::string> rule_targets;
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty()) {
            rule_targets.insert(standardize_name(*rule.variable));
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        auto scan_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                std::string ref_id = ref.id.has_value() ? trim_copy(*ref.id) : "";
                std::string normalized = standardize_name(ref_id);
                if (ref_id.empty() || event_targets.count(normalized) == 0 ||
                    rule_targets.count(normalized) > 0 || model.parameters.contains(ref_id) ||
                    !ref.stoichiometry_math.empty()) {
                    continue;
                }
                if (std::isfinite(ref.stoichiometry)) {
                    lines.push_back(normalized + " " + format_number(ref.stoichiometry));
                }
            }
        };
        scan_refs(rxn.reactants);
        scan_refs(rxn.products);
    }
    if (include_local_parameters) {
        for (const auto& [name, value] : local_parameter_entries(model)) {
            lines.push_back(name + " " + curated_parameter_value(model, name, value));
        }
    }
    return lines;
}

std::vector<std::string> write_compartments(const SBMLModel& model) {
    std::vector<std::string> lines;
    std::unordered_map<std::string, std::string> inferred_outside;
    if (model.multi_executable && !model.multi_compartment_references.empty()) {
        std::unordered_map<std::string, std::set<std::string>> parent_candidates;
        for (const auto& [parent_id, refs] : model.multi_compartment_references) {
            auto pit = model.compartments.find(parent_id);
            if (pit == model.compartments.end() || pit->second.is_type) continue;
            int parent_dim = std::max(1, static_cast<int>(
                pit->second.spatial_dimensions != 0.0 ? pit->second.spatial_dimensions : 3.0));
            for (const auto& [_, child_id] : refs) {
                auto cit = model.compartments.find(child_id);
                if (cit == model.compartments.end() || cit->second.is_type) continue;
                int child_dim = std::max(1, static_cast<int>(
                    cit->second.spatial_dimensions != 0.0 ? cit->second.spatial_dimensions : 3.0));
                int diff = std::abs(parent_dim - child_dim);
                if (parent_id != child_id && (diff == 0 || diff == 1)) {
                    parent_candidates[child_id].insert(parent_id);
                }
            }
        }
        for (const auto& [child_id, parents] : parent_candidates) {
            if (parents.size() == 1) {
                inferred_outside[child_id] = *parents.begin();
            }
        }
    }

    std::set<std::string> referenced_as_outside;
    for (const auto& [_, comp] : model.compartments) {
        if (comp.outside.has_value() && !comp.outside->empty()) {
            referenced_as_outside.insert(*comp.outside);
        }
    }
    for (const auto& [_, p] : inferred_outside) {
        referenced_as_outside.insert(p);
    }

    for (const auto& [compartment_id, compartment] : model.compartments) {
        if (model.multi_executable && compartment.is_type) continue;
        int dimension = std::max(1, static_cast<int>(
            compartment.spatial_dimensions != 0.0 ? compartment.spatial_dimensions : 3.0));
        std::string outside;
        if (compartment.outside.has_value() && !compartment.outside->empty()) {
            outside = *compartment.outside;
        } else if (auto it = inferred_outside.find(compartment_id); it != inferred_outside.end()) {
            outside = it->second;
        }
        if (dimension == 2 && !model.multi_executable && outside.empty() &&
            referenced_as_outside.count(compartment_id) == 0) {
            dimension = 3;
        }
        std::string size_str = std::isfinite(compartment.size)
            ? format_number(compartment.size)
            : "1";
        std::string line = standardize_name(compartment_id) + " " +
                           std::to_string(dimension) + " " + size_str;
        if (!outside.empty()) {
            auto pit = model.compartments.find(outside);
            if (pit != model.compartments.end()) {
                int parent_dim = static_cast<int>(
                    pit->second.spatial_dimensions != 0.0 ? pit->second.spatial_dimensions : 3.0);
                if (std::abs(parent_dim - dimension) == 1 ||
                    (model.multi_executable && parent_dim == dimension && outside != compartment_id)) {
                    line += " " + standardize_name(outside);
                }
            }
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

std::vector<std::string> write_molecule_types(const std::vector<Molecule>& molecule_types) {
    std::vector<std::string> lines;
    lines.reserve(molecule_types.size());
    for (const auto& molecule : molecule_types) {
        Molecule declaration = molecule.copy();
        for (auto& component : declaration.components) {
            component.bonds.clear();
        }
        std::string value = declaration.str2();
        for (char& c : value) {
            if (c == '-') c = '_';
        }
        std::size_t at_pos = value.find('@');
        if (at_pos != std::string::npos) {
            value.resize(at_pos);
        }
        if (value.find('(') == std::string::npos) {
            value += "()";
        }
        if (value.compare(0, 2, "M_") != 0) {
            value.insert(0, "M_");
        }
        lines.push_back(std::move(value));
    }
    std::set<std::string> seen;
    std::vector<std::string> unique_sorted;
    for (const auto& l : lines) {
        if (seen.insert(l).second) {
            unique_sorted.push_back(l);
        }
    }
    std::sort(unique_sorted.begin(), unique_sorted.end());
    return unique_sorted;
}

std::pair<std::unordered_map<std::string, double>, std::unordered_map<std::string, double>>
_seed_symbol_values(const SBMLModel& model,
                    const std::vector<CoreSeedSpeciesEntry>& seed_species,
                    const std::set<std::string>& algebraic_targets) {
    std::unordered_map<std::string, double> symbols;
    std::unordered_map<std::string, double> rule_values;
    std::unordered_map<std::string, double> ia_values;
    add_seed_symbol(symbols, "__Avogadro__", 1.0);
    add_seed_symbol(symbols, "time", 0.0);

    std::set<std::string> initial_assignment_symbols;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) initial_assignment_symbols.insert(ia.symbol);
    }
    std::set<std::string> assignment_rule_symbols;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            assignment_rule_symbols.insert(*rule.variable);
        }
    }
    std::set<std::string> overridden_t0_keys;
    for (const auto& s : initial_assignment_symbols) overridden_t0_keys.insert(standardize_name(s));
    for (const auto& s : assignment_rule_symbols) overridden_t0_keys.insert(standardize_name(s));

    std::string target;
    MathExprPtr residual;
    if (algebraic_targets.size() == 1) {
        const auto& id = *algebraic_targets.begin();
        auto param = model.parameters.find(id);
        if (param != model.parameters.end() && !param->second.value_set &&
            !initial_assignment_symbols.contains(id)) {
            target = id;
        }
    }
    std::set<std::string> alg_symbol_keys;
    for (const auto& rule : model.rules) {
        if (rule.type != "algebraic" || rule.math.empty()) continue;
        if (!target.empty()) {
            // All species in this scalar constraint are inputs, not DAE targets.
            residual = parse_math_expr(prepare_seed_expression(rule.math, model));
        } else {
            for (const auto& tok : find_plain_identifiers(rule.math)) {
                alg_symbol_keys.insert(standardize_name(tok));
            }
        }
    }

    for (const auto& [pid, param] : model.parameters) {
        std::string norm = standardize_name(pid);
        if (overridden_t0_keys.count(norm) > 0) continue;
        if (param.value_set || param.constant) {
            add_seed_symbol(symbols, pid, param.value);
        }
    }
    for (const auto& [cid, comp] : model.compartments) {
        std::string norm = standardize_name(cid);
        if (overridden_t0_keys.count(norm) > 0) continue;
        add_seed_symbol(symbols, cid, comp.size);
        add_seed_symbol(symbols, "__compartment_" + norm + "__", comp.size);
    }
    for (const auto& [ref_id, val_opt] : species_reference_stoichiometry_symbols(model)) {
        if (!val_opt.has_value() || initial_assignment_symbols.count(ref_id) > 0 ||
            overridden_t0_keys.count(standardize_name(ref_id)) > 0) {
            continue;
        }
        if (symbols.count(ref_id) > 0 || symbols.count(standardize_name(ref_id)) > 0) {
            continue;
        }
        add_seed_symbol(symbols, ref_id, *val_opt);
    }

    std::unordered_map<std::string, double> merged = symbols;
    auto add_base_symbol = [&](std::string_view name, double value) -> bool {
        if (!std::isfinite(value) || name.empty()) return false;
        std::string text(name);
        std::string std_name = standardize_name(text);
        const bool same = (std_name == text);
        if (rule_values.find(text) == rule_values.end() &&
            ia_values.find(text) == ia_values.end()) {
            merged[text] = value;
        }
        symbols[std::move(text)] = value;
        if (!same) {
            if (rule_values.find(std_name) == rule_values.end() &&
                ia_values.find(std_name) == ia_values.end()) {
                merged[std_name] = value;
            }
            symbols[std::move(std_name)] = value;
        }
        return true;
    };
    auto set_rule_symbol = [&](std::string_view name, double value) -> bool {
        if (!std::isfinite(value) || name.empty()) return false;
        std::string text(name);
        std::string std_name = standardize_name(text);
        const bool same = (std_name == text);
        auto it1 = rule_values.find(text);
        bool changed = (it1 == rule_values.end() || it1->second != value);
        if (ia_values.find(text) == ia_values.end()) {
            merged[text] = value;
        }
        rule_values[std::move(text)] = value;
        if (!same) {
            auto it2 = rule_values.find(std_name);
            changed = changed || (it2 == rule_values.end() || it2->second != value);
            if (ia_values.find(std_name) == ia_values.end()) {
                merged[std_name] = value;
            }
            rule_values[std::move(std_name)] = value;
        }
        return changed;
    };
    auto set_ia_symbol = [&](std::string_view name, double value) -> bool {
        if (!std::isfinite(value) || name.empty()) return false;
        std::string text(name);
        std::string std_name = standardize_name(text);
        const bool same = (std_name == text);
        auto it1 = ia_values.find(text);
        bool changed = (it1 == ia_values.end() || it1->second != value);
        merged[text] = value;
        ia_values[std::move(text)] = value;
        if (!same) {
            auto it2 = ia_values.find(std_name);
            changed = changed || (it2 == ia_values.end() || it2->second != value);
            merged[std_name] = value;
            ia_values[std::move(std_name)] = value;
        }
        return changed;
    };

    auto has_known_initial_quantity = [&](const SBMLSpecies& sp) -> bool {
        if (sp.initial_amount_set.value_or(false) ||
            sp.initial_concentration_set.value_or(false)) {
            return true;
        }
        return initial_assignment_symbols.count(sp.id) > 0;
    };

    std::unordered_map<std::string, std::string> compartment_names;
    for (const auto& [cid, _] : model.compartments) {
        compartment_names[cid] = standardize_name(cid);
    }
    auto set_rule_compartment_size = [&](const std::string& identifier, double value) -> bool {
        auto it = compartment_names.find(identifier);
        if (it == compartment_names.end()) return false;
        return set_rule_symbol("__compartment_" + it->second + "__", value);
    };
    auto set_ia_compartment_size = [&](const std::string& identifier, double value) -> bool {
        auto it = compartment_names.find(identifier);
        if (it == compartment_names.end()) return false;
        return set_ia_symbol("__compartment_" + it->second + "__", value);
    };

    std::set<std::string> protected_names = _protected_math_names(model);
    std::optional<SeedPrepCache> prep_cache;
    auto prep_expr = [&](std::string_view expr) -> std::string {
        if (is_plain_numeric_literal(expr)) {
            return std::string(expr);
        }
        if (!prep_cache.has_value() && !model.reactions.empty()) {
            prep_cache.emplace(build_seed_prep_cache(model));
        }
        return prepare_seed_expression(expr, model, prep_cache ? &(*prep_cache) : nullptr);
    };

    for (int iter = 0; iter < 12; ++iter) {
        bool changed = false;
        for (const auto& [fid, fn] : model.function_definitions) {
            if (!fn.arguments.empty()) continue;
            std::string cand2 = !fn.name.empty() ? fn.name : fid;
            if (symbols.count(fid) > 0 || symbols.count(standardize_name(fid)) > 0 ||
                symbols.count(cand2) > 0 || symbols.count(standardize_name(cand2)) > 0) {
                continue;
            }
            auto val = substitute_seed_symbols(prep_expr(fn.math), merged, protected_names);
            if (val.has_value()) {
                changed = add_base_symbol(fid, *val) || changed;
                changed = add_base_symbol(cand2, *val) || changed;
            }
        }
        for (const auto& rule : model.rules) {
            if (rule.type != "assignment" || !rule.variable.has_value() || rule.variable->empty()) {
                continue;
            }
            const std::string& variable = *rule.variable;
            auto val = substitute_seed_symbols(prep_expr(rule.math), merged, protected_names);
            if (!val.has_value()) continue;
            changed = set_rule_symbol(variable, *val) || changed;
            changed = set_rule_compartment_size(variable, *val) || changed;
        }
        for (const auto& ia : model.initial_assignments) {
            auto val = substitute_seed_symbols(prep_expr(ia.math), merged, protected_names);
            if (!val.has_value()) continue;
            changed = set_ia_symbol(ia.symbol, *val) || changed;
            changed = set_ia_compartment_size(ia.symbol, *val) || changed;
        }
        for (const auto& seed : seed_species) {
            const std::string& identifier = seed.sbml_id;
            auto sit = model.species.find(identifier);
            std::string norm_id = standardize_name(identifier);
            if (merged.count(identifier) > 0 || merged.count(norm_id) > 0 ||
                overridden_t0_keys.count(norm_id) > 0 ||
                (sit != model.species.end() && !sit->second.constant &&
                 alg_symbol_keys.count(norm_id) > 0)) {
                continue;
            }
            if (sit != model.species.end() && !has_known_initial_quantity(sit->second)) {
                continue;
            }
            auto val = substitute_seed_symbols(
                prep_expr(seed.concentration), merged, protected_names);
            if (!val.has_value()) continue;
            const SBMLSpecies* species = (sit != model.species.end()) ? &sit->second : nullptr;
            std::string comp_id = species ? species->compartment : "";
            const SBMLCompartment* comp = nullptr;
            if (!comp_id.empty()) {
                if (auto cit = model.compartments.find(comp_id); cit != model.compartments.end()) {
                    comp = &cit->second;
                }
            }
            double size = comp && std::isfinite(comp->size) ? comp->size : 0.0;
            bool has_size = comp && std::isfinite(comp->size);
            if (!comp_id.empty()) {
                auto cnIt = compartment_names.find(comp_id);
                const std::string comp_key = "__compartment_" +
                    ((cnIt != compartment_names.end()) ? cnIt->second : standardize_name(comp_id)) +
                    "__";
                auto rit = merged.find(comp_key);
                if (rit != merged.end() && rit->second != 0.0) {
                    size = rit->second;
                    has_size = true;
                }
            }
            double dims = comp ? comp->spatial_dimensions : 3.0;
            bool is_conc_species = species != nullptr && !species->has_only_substance_units &&
                                   dims != 0.0 && has_size && size != 0.0;
            double symbol_val = is_conc_species ? (*val / size) : *val;
            changed = add_base_symbol(identifier, symbol_val) || changed;
            if (has_size && size != 0.0) {
                add_base_symbol("_c_" + norm_id, *val / size);
            }
        }
        if (residual) {
            auto form = affine_seed(residual, target, merged);
            if (form && std::isfinite(form->slope) && form->slope != 0) {
                double seed = -form->offset / form->slope;
                if (std::isfinite(seed)) {
                    changed = set_rule_symbol(target, seed) || changed;
                }
            }
        }
        if (!changed) break;
    }
    return {std::move(merged), std::move(ia_values)};
}

WriteSeedSpeciesResult write_seed_species(
    const std::vector<CoreSeedSpeciesEntry>& seed_species,
    const CoreSCT& /*sct*/,
    const SBMLModel& model,
    const std::set<std::string>& algebraic_targets) {
    WriteSeedSpeciesResult out;
    OrderedMap<std::pair<bool, std::string>, std::pair<std::string, std::string>> grouped;
    auto [seed_symbols, _ia_vals] = _seed_symbol_values(model, seed_species, algebraic_targets);
    std::set<std::string> rate_rule_targets;
    for (const auto& rule : model.rules) {
        if (rule.type == "rate" && rule.variable.has_value()) {
            rate_rule_targets.insert(*rule.variable);
        }
    }
    auto species_assignment_targets = _lowerable_species_assignment_rules(model);
    std::set<std::string> protected_names = _protected_math_names(model);
    std::optional<SeedPrepCache> prep_cache;

    for (const auto& seed : seed_species) {
        if (species_assignment_targets.contains(seed.sbml_id)) {
            continue;
        }
        std::string pattern = _pattern(seed.species, seed.compartment);
        if (pattern.empty()) continue;
        if (!seed.compartment.empty()) {
            std::string std_comp = standardize_name(seed.compartment);
            pattern = "@" + std_comp + ":" + strip_compartment_suffix(pattern, std_comp);
        }
        const SBMLSpecies* source_species = nullptr;
        if (auto sit = model.species.find(seed.sbml_id); sit != model.species.end()) {
            source_species = &sit->second;
        }
        bool fixed = source_species != nullptr &&
                     rate_rule_targets.count(seed.sbml_id) == 0 &&
                     algebraic_targets.count(seed.sbml_id) == 0 &&
                     (source_species->constant || source_species->boundary_condition);

        std::string prepared_seed;
        if (is_plain_numeric_literal(seed.concentration)) {
            prepared_seed = seed.concentration;
        } else {
            if (!prep_cache.has_value() && !model.reactions.empty()) {
                prep_cache.emplace(build_seed_prep_cache(model));
            }
            prepared_seed = prepare_seed_expression(
                seed.concentration, model, prep_cache ? &(*prep_cache) : nullptr);
        }
        std::string converted = convert_math_expression(prepared_seed, protected_names);
        auto folded = substitute_seed_symbols(converted, seed_symbols, protected_names, true);
        std::string concentration = folded.has_value()
            ? format_number(*folded)
            : map_seed_identifiers(converted, model);

        auto key = std::make_pair(fixed, pattern);
        if (!grouped.contains(key)) {
            grouped.insert_or_assign(key, std::make_pair(pattern, concentration));
        }
        out.sbml_to_pattern.insert_or_assign(seed.sbml_id, pattern);
        if (!out.pattern_to_id.contains(pattern)) {
            out.pattern_to_id.insert_or_assign(pattern, seed.sbml_id);
        }
        if (fixed) {
            std::string dollar_pat = "$" + pattern;
            if (!out.pattern_to_id.contains(dollar_pat)) {
                out.pattern_to_id.insert_or_assign(dollar_pat, seed.sbml_id);
            }
            std::string fmt_pat = format_seed_pattern(pattern, true);
            if (!out.pattern_to_id.contains(fmt_pat)) {
                out.pattern_to_id.insert_or_assign(fmt_pat, seed.sbml_id);
            }
        }
    }
    for (const auto& [key, val] : grouped) {
        out.lines.push_back(format_seed_pattern(val.first, key.first) + " " + val.second);
    }
    return out;
}

WriteObservablesResult write_observables(
    const SBMLModel& model,
    const CoreSCT& sct,
    const OrderedMap<std::string, std::string>& species_to_pattern) {
    WriteObservablesResult out;
    std::set<std::string> used;
    auto species_assignment_targets = _lowerable_species_assignment_rules(model);
    std::set<std::string> reserved_names = _reserved_model_names(model);
    std::set<std::string> primary_species_names;
    for (const auto& [sp_id, _] : model.species) {
        if (!species_assignment_targets.contains(sp_id)) {
            primary_species_names.insert(standardize_name(sp_id));
        }
    }

    auto format_multi_variants = [&](const std::string& sp_id,
                                     std::string_view comp) -> std::string {
        if (!model.multi_executable) return {};
        auto vit = model.multi_species_pattern_variants.find(sp_id);
        if (vit == model.multi_species_pattern_variants.end() || vit->second.size() <= 1) {
            return {};
        }
        std::vector<std::string> formatted;
        for (const auto& vtext : vit->second) {
            try {
                Species vstruct = read_from_string(vtext);
                formatted.push_back(_pattern(vstruct, comp));
            } catch (const std::exception&) {
            }
        }
        return join_strings(formatted, ", ");
    };

    for (const auto& [species_id, species] : model.species) {
        if (species_assignment_targets.contains(species_id)) continue;
        std::string name = standardize_name(species_id);
        while (used.count(name) > 0) {
            name += "_id";
        }
        used.insert(name);
        std::string pattern = format_multi_variants(species_id, species.compartment);
        if (pattern.empty()) {
            if (auto pit = species_to_pattern.find(species_id); pit != species_to_pattern.end()) {
                pattern = pit->second;
            }
            if (pattern.empty()) {
                if (auto eit = sct.entries.find(species_id); eit != sct.entries.end()) {
                    pattern = _pattern(eit->second.structure, species.compartment);
                }
            }
            if (pattern.empty()) {
                pattern = "M_" + standardize_name(species_id) + "()";
                if (!species.compartment.empty()) {
                    pattern = "@" + standardize_name(species.compartment) + ":" + pattern;
                }
            }
        }
        std::string amt_name = name + "_amt";
        if (primary_species_names.count(amt_name) == 0 &&
            reserved_names.count(amt_name) == 0 &&
            used.count(amt_name) == 0) {
            used.insert(amt_name);
            out.lines.push_back("Species " + amt_name + " " + pattern + " # " +
                                sanitize_bngl_comment(species_id) + " amount");
        }
        out.lines.push_back("Species " + name + " " + pattern + " # " +
                            sanitize_bngl_comment(species_id));
        out.observable_map.insert_or_assign(species_id, name);
    }

    // Multi sum tokens (populated when Multi models are parsed in Stage 5)
    auto extract_multi_sum_ids = [&]() -> std::set<std::string> {
        std::set<std::string> ids;
        static constexpr std::string_view kSum = "__SBML_MULTI_SUM__";
        static constexpr std::string_view kSumRef = "__SBML_MULTI_SUMREF__";
        auto scan_word_run = [](std::string_view text, std::size_t p) -> std::size_t {
            if (p >= text.size() || !is_ident_start(text[p])) return std::string::npos;
            std::size_t end = p + 1;
            while (end < text.size() && is_word_char(text[end])) ++end;
            return end;
        };
        for (const auto& [_, rxn] : model.reactions) {
            std::string math = get_kinetic_math(rxn.kinetic_law);
            std::string_view sv(math);
            std::size_t pos = 0;
            while ((pos = sv.find(kSum, pos)) != std::string_view::npos) {
                std::size_t start = pos + kSum.size();
                std::size_t run_end = scan_word_run(sv, start);
                if (run_end != std::string_view::npos && run_end - start >= 3 &&
                    sv.compare(run_end - 2, 2, "__") == 0) {
                    ids.emplace(sv.substr(start, run_end - 2 - start));
                }
                pos = start;
            }
            pos = 0;
            while ((pos = sv.find(kSumRef, pos)) != std::string_view::npos) {
                std::size_t s1 = pos + kSumRef.size();
                std::size_t run_end = scan_word_run(sv, s1);
                if (run_end != std::string_view::npos && run_end - s1 >= 6 &&
                    sv.compare(run_end - 2, 2, "__") == 0) {
                    std::string_view body = sv.substr(s1, run_end - 2 - s1);
                    std::size_t sep = body.rfind("__");
                    while (sep != std::string_view::npos) {
                        if (sep >= 1 && sep + 2 < body.size() && is_ident_start(body[sep + 2])) {
                            ids.emplace(body.substr(sep + 2));
                            break;
                        }
                        if (sep == 0) break;
                        sep = body.rfind("__", sep - 1);
                    }
                }
                pos = s1;
            }
        }
        return ids;
    };
    for (const auto& species_id : extract_multi_sum_ids()) {
        auto sit = model.species.find(species_id);
        std::string pattern;
        if (sit != model.species.end()) {
            pattern = format_multi_variants(species_id, sit->second.compartment);
        }
        if (pattern.empty()) {
            if (auto pit = species_to_pattern.find(species_id); pit != species_to_pattern.end()) {
                pattern = pit->second;
            } else if (sit != model.species.end()) {
                if (auto eit = sct.entries.find(species_id); eit != sct.entries.end()) {
                    pattern = _pattern(eit->second.structure, sit->second.compartment);
                }
            }
        }
        if (!pattern.empty()) {
            out.lines.push_back("Molecules __multi_sum_" + standardize_name(species_id) + " " + pattern);
        }
    }

    if (!model.multi_species_ref_observables.empty()) {
        std::vector<std::pair<std::pair<std::string, std::string>, std::pair<std::string, std::string>>>
            sorted_srefs(model.multi_species_ref_observables.begin(),
                         model.multi_species_ref_observables.end());
        std::sort(sorted_srefs.begin(), sorted_srefs.end());
        for (const auto& [key_pair, val_pair] : sorted_srefs) {
            const auto& [rxn_id, sref_id] = key_pair;
            const auto& [ref_sp_id, ref_comp] = val_pair;
            std::string sref_pattern;
            if (model.multi_executable) {
                auto vit = model.multi_species_pattern_variants.find(ref_sp_id);
                if (vit != model.multi_species_pattern_variants.end() && !vit->second.empty()) {
                    std::vector<std::string> formatted;
                    std::string default_comp;
                    if (auto sit = model.species.find(ref_sp_id); sit != model.species.end()) {
                        default_comp = sit->second.compartment;
                    }
                    for (const auto& vtext : vit->second) {
                        try {
                            Species vstruct = read_from_string(vtext);
                            override_structure_compartment(vstruct, ref_comp, default_comp);
                            formatted.push_back(_pattern(vstruct));
                        } catch (const std::exception&) {
                        }
                    }
                    sref_pattern = join_strings(formatted, ", ");
                }
            }
            if (sref_pattern.empty()) {
                sref_pattern = reaction_pattern(ref_sp_id, sct, model, ref_comp);
            }
            if (!sref_pattern.empty()) {
                out.lines.push_back("Species __multi_sref_" + standardize_name(rxn_id) + "_" +
                                    standardize_name(sref_id) + " " + sref_pattern);
            }
        }
    }

    // Lower simple additive species assignment rules to Molecules/Species observables
    std::set<std::string> std_species_names;
    for (const auto& [sid, _] : model.species) {
        std_species_names.insert(standardize_name(sid));
    }
    for (const auto& rule : model.rules) {
        if (rule.type != "assignment" || !rule.variable.has_value() ||
            rule.variable->empty() || rule.math.empty()) {
            continue;
        }
        if (model.species.contains(*rule.variable)) continue;
        std::string variable = standardize_name(*rule.variable);
        std::string math_name = standardize_name(trim_copy(rule.math));
        if (std_species_names.count(math_name) > 0 &&
            (variable == math_name || variable == math_name + "_amt")) {
            continue;
        }
        if (rule.math.find_first_of("/^()") != std::string::npos) {
            continue;
        }
        constexpr int max_bngl_stoichiometry = 100;
        OrderedMap<std::string, int> pattern_counts;
        std::unordered_map<std::string, long long> pattern_automorphisms;
        bool concentration_operands = false;

        std::size_t pos = 0;
        while (pos <= rule.math.size()) {
            std::size_t plus = rule.math.find('+', pos);
            std::string term = trim_copy(
                plus == std::string::npos
                    ? std::string_view(rule.math).substr(pos)
                    : std::string_view(rule.math).substr(pos, plus - pos));
            pos = (plus == std::string::npos) ? (rule.math.size() + 1) : (plus + 1);
            if (term.empty()) continue;

            int coefficient = 1;
            std::string species_id = term;
            if (auto star = term.find('*'); star != std::string::npos &&
                term.find('*', star + 1) == std::string::npos) {
                std::string left = trim_copy(std::string_view(term).substr(0, star));
                std::string right = trim_copy(std::string_view(term).substr(star + 1));
                auto is_digits = [](std::string_view s) {
                    if (s.empty()) return false;
                    for (char c : s) {
                        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
                    }
                    return true;
                };
                auto no_ws = [](std::string_view s) {
                    for (char c : s) {
                        if (std::isspace(static_cast<unsigned char>(c))) return false;
                    }
                    return !s.empty();
                };
                auto parse_coeff = [&](std::string_view digits, int& out_coeff) -> bool {
                    int val = 0;
                    const char* first = digits.data();
                    const char* last = digits.data() + digits.size();
                    auto [ptr, ec] = std::from_chars(first, last, val);
                    if (ec != std::errc{} || ptr != last || val < 0 ||
                        val > max_bngl_stoichiometry) {
                        return false;
                    }
                    out_coeff = val;
                    return true;
                };
                if (is_digits(left) && no_ws(right)) {
                    if (!parse_coeff(left, coefficient)) {
                        pattern_counts.clear();
                        break;
                    }
                    species_id = right;
                } else if (no_ws(left) && is_digits(right)) {
                    if (!parse_coeff(right, coefficient)) {
                        pattern_counts.clear();
                        break;
                    }
                    species_id = left;
                }
            }

            // Check bare numeric literal `^\d+(?:\.\d+)?$`
            {
                bool is_num = !species_id.empty();
                bool seen_dot = false;
                for (std::size_t k = 0; k < species_id.size(); ++k) {
                    char c = species_id[k];
                    if (c == '.') {
                        if (seen_dot || k == 0 || k + 1 == species_id.size()) {
                            is_num = false;
                            break;
                        }
                        seen_dot = true;
                    } else if (!std::isdigit(static_cast<unsigned char>(c))) {
                        is_num = false;
                        break;
                    }
                }
                if (is_num) {
                    pattern_counts.clear();
                    break;
                }
            }

            if (species_assignment_targets.contains(species_id)) {
                pattern_counts.clear();
                break;
            }
            std::string pattern;
            if (auto pit = species_to_pattern.find(species_id); pit != species_to_pattern.end()) {
                pattern = pit->second;
            }
            const SBMLSpecies* species = nullptr;
            if (auto sit = model.species.find(species_id); sit != model.species.end()) {
                species = &sit->second;
            }
            const CoreSCTEntry* entry = nullptr;
            if (auto eit = sct.entries.find(species_id); eit != sct.entries.end()) {
                entry = &eit->second;
            }
            if (pattern.empty() && entry != nullptr && species != nullptr) {
                pattern = _pattern(entry->structure, species->compartment);
            }
            if (pattern.empty()) {
                pattern_counts.clear();
                break;
            }
            auto existing_count = pattern_counts.contains(pattern) ? pattern_counts[pattern] : 0;
            if (coefficient > max_bngl_stoichiometry - existing_count) {
                pattern_counts.clear();
                break;
            }
            pattern_counts[pattern] = existing_count + coefficient;
            if (pattern_automorphisms.find(pattern) == pattern_automorphisms.end()) {
                pattern_automorphisms[pattern] = entry != nullptr
                    ? _species_automorphism_count(
                          entry->structure, species ? std::string_view(species->compartment) : std::string_view{})
                    : 1;
            }
            if (species != nullptr && !species->has_only_substance_units &&
                !species->compartment.empty()) {
                concentration_operands = true;
            }
        }
        if (pattern_counts.empty() || concentration_operands) {
            continue;
        }
        std::string obs_kind = "Molecules";
        std::vector<std::string> expanded;
        bool can_lower = true;
        bool any_auto_gt1 = false;
        for (const auto& [pat, _] : pattern_counts) {
            if (pattern_automorphisms[pat] > 1) {
                any_auto_gt1 = true;
                break;
            }
        }
        if (any_auto_gt1) {
            bool all_divisible = true;
            bool all_one = true;
            for (const auto& [pat, coeff] : pattern_counts) {
                long long aut = pattern_automorphisms[pat];
                if (coeff % aut != 0) all_divisible = false;
                if (coeff != 1) all_one = false;
            }
            if (all_divisible) {
                for (const auto& [pat, coeff] : pattern_counts) {
                    long long copies = coeff / pattern_automorphisms[pat];
                    for (long long c = 0; c < copies; ++c) expanded.push_back(pat);
                }
            } else if (all_one) {
                obs_kind = "Species";
                for (const auto& [pat, _] : pattern_counts) expanded.push_back(pat);
            } else {
                can_lower = false;
            }
        } else {
            for (const auto& [pat, coeff] : pattern_counts) {
                for (int c = 0; c < coeff; ++c) expanded.push_back(pat);
            }
        }
        if (!can_lower) continue;

        std::string name = standardize_name(*rule.variable);
        std::set<std::string> names_to_replace{name};
        if (reserved_names.count(name + "_amt") == 0) {
            names_to_replace.insert(name + "_amt");
        }
        std::vector<std::string> filtered;
        filtered.reserve(out.lines.size());
        for (auto& line : out.lines) {
            bool replace = false;
            for (const auto& kind : {"Species ", "Molecules "}) {
                for (const auto& cand : names_to_replace) {
                    std::string prefix = std::string(kind) + cand + " ";
                    if (line.size() >= prefix.size() &&
                        line.compare(0, prefix.size(), prefix) == 0) {
                        replace = true;
                        break;
                    }
                }
                if (replace) break;
            }
            if (!replace) filtered.push_back(std::move(line));
        }
        out.lines = std::move(filtered);
        std::string pattern_string = join_strings(expanded, " ");
        out.lines.push_back(obs_kind + " " + name + " " + pattern_string);
        std::string amt = name + "_amt";
        if (!(name.size() >= 4 && name.compare(name.size() - 4, 4, "_amt") == 0) &&
            primary_species_names.count(amt) == 0 &&
            reserved_names.count(amt) == 0) {
            out.lines.push_back(obs_kind + " " + amt + " " + pattern_string);
        }
    }
    return out;
}

std::vector<std::string> write_functions(
    SBMLModel& model,
    const std::set<std::string>& synthetic_rate_rule_variables,
    const std::set<std::string>& skip_assignment_rules,
    bool keep_parameterized,
    bool replace_loc_params,
    bool algebraic_residuals) {
    WriterModelCacheScope writer_cache_scope(model);

    std::vector<std::string> lines;
    std::set<std::string> zero_argument_functions;
    std::set<std::string> emitted_names;

    auto all_assignment_rules = _assignment_rules_for_writer(model);
    auto lowerable_species_assignment_rules = _lowerable_species_assignment_rules(model);
    std::set<std::string> lowerable_species_assignment_vars;
    for (const auto& [var, _] : lowerable_species_assignment_rules) {
        lowerable_species_assignment_vars.insert(var);
        lowerable_species_assignment_vars.insert(standardize_name(var));
    }
    std::set<std::string> synthetic_names;
    for (const auto& v : synthetic_rate_rule_variables) {
        synthetic_names.insert(v);
        synthetic_names.insert(standardize_name(v));
    }
    std::vector<SBMLRule> assignment_rules;
    for (const auto& r : all_assignment_rules) {
        if (r.variable.has_value() && synthetic_names.count(standardize_name(*r.variable)) == 0) {
            assignment_rules.push_back(r);
        }
    }
    std::set<std::string> species_assignment_variables;
    std::set<std::string> assignment_rule_variables;
    for (const auto& r : assignment_rules) {
        if (!r.variable.has_value() || r.variable->empty()) continue;
        if (model.species.contains(*r.variable)) {
            species_assignment_variables.insert(*r.variable);
        } else {
            assignment_rule_variables.insert(*r.variable);
            assignment_rule_variables.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !r.variable->empty()) {
            assignment_rule_variables.insert(*r.variable);
            assignment_rule_variables.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& v : lowerable_species_assignment_vars) {
        assignment_rule_variables.insert(v);
    }

    std::set<std::string> rate_rule_variables;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !r.variable->empty()) {
            rate_rule_variables.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& v : synthetic_rate_rule_variables) {
        rate_rule_variables.insert(standardize_name(v));
    }

    std::set<std::string> rate_ruled_compartments;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() &&
            model.compartments.contains(*r.variable) &&
            synthetic_rate_rule_variables.count(*r.variable) > 0) {
            rate_ruled_compartments.insert(standardize_name(*r.variable));
        }
    }

    OrderedMap<std::string, std::string> function_name_map;
    for (const auto& [fid, _] : model.function_definitions) {
        function_name_map.insert_or_assign(fid, _sanitize_function_identifier(fid));
    }

    std::set<std::string> assignment_rule_names;
    std::set<std::string> assignment_rule_parameter_ids;
    for (const auto& r : assignment_rules) {
        if (r.variable.has_value() && !r.variable->empty() &&
            species_assignment_variables.count(*r.variable) == 0) {
            assignment_rule_names.insert(standardize_name(*r.variable));
            assignment_rule_parameter_ids.insert(*r.variable);
            assignment_rule_parameter_ids.insert(standardize_name(*r.variable));
        }
    }
    std::set<std::string> rate_rule_parameter_ids;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !r.variable->empty()) {
            rate_rule_parameter_ids.insert(*r.variable);
            rate_rule_parameter_ids.insert(standardize_name(*r.variable));
        }
    }
    std::set<std::string> assignment_rule_compartments;
    for (const auto& r : assignment_rules) {
        if (r.variable.has_value() && model.compartments.contains(*r.variable)) {
            assignment_rule_compartments.insert(standardize_name(*r.variable));
        }
    }
    std::set<std::string> source_assignment_rule_compartments;
    for (const auto& r : model.rules) {
        if (r.type == "assignment" && r.variable.has_value() &&
            model.compartments.contains(*r.variable)) {
            source_assignment_rule_compartments.insert(standardize_name(*r.variable));
        }
    }

    std::set<std::string> protected_names = _protected_math_names(model);
    OrderedMap<std::string, std::string> species_map;
    for (const auto& [sid, _] : model.species) {
        if (!lowerable_species_assignment_rules.contains(sid)) {
            species_map.insert_or_assign(sid, sid);
            species_map.insert_or_assign(standardize_name(sid), sid);
        }
    }
    for (const auto& v : synthetic_rate_rule_variables) {
        species_map.insert_or_assign(v, v);
        species_map.insert_or_assign(standardize_name(v), v);
    }
    std::set<std::string> lowerable_species_std;
    for (const auto& [v, _] : lowerable_species_assignment_rules) {
        lowerable_species_std.insert(standardize_name(v));
    }
    std::set<std::string> concentration_names;
    std::set<std::string> concentration_species;
    for (const auto& [sid, sp] : model.species) {
        std::string std_sid = standardize_name(sid);
        if (!sp.has_only_substance_units && lowerable_species_std.count(std_sid) == 0) {
            concentration_names.insert(std_sid);
            if (!sp.compartment.empty()) {
                concentration_species.insert(std_sid);
            }
        }
    }
    std::set<std::string> local_reserved_names;
    const auto& reserved_names = cached_reserved_model_names(model, local_reserved_names);
    std::set<std::string> local_reserved_amt;
    const auto& reserved_amt = cached_reserved_model_amt_names(model, local_reserved_amt);
    std::set<std::string> local_param_amt;
    const auto& param_amt = cached_parameter_amt_names(model, local_param_amt);
    std::vector<std::string> all_compartment_ids;
    for (const auto& [cid, _] : model.compartments) all_compartment_ids.push_back(cid);
    std::vector<std::string> all_parameter_amt_names(param_amt.begin(), param_amt.end());

    std::set<std::string> species_map_keys;
    for (const auto& [k, _] : species_map) species_map_keys.insert(k);

    for (const auto& [species_id, species] : model.species) {
        if (lowerable_species_assignment_rules.contains(species_id)) continue;
        std::string name = standardize_name(species_id);
        std::string fn_name = "_c_" + name;
        if (assignment_rule_names.count(fn_name) > 0 || emitted_names.count(fn_name) > 0) {
            continue;
        }
        emitted_names.insert(fn_name);
        std::string body;
        if (species.has_only_substance_units || species.compartment.empty()) {
            body = name;
        } else {
            std::string comp_name = standardize_name(species.compartment);
            std::string comp_vol;
            if (rate_ruled_compartments.count(comp_name) > 0) {
                comp_vol = _synthetic_amount_observable_name(comp_name, reserved_names);
            } else if (assignment_rule_compartments.count(comp_name) > 0) {
                comp_vol = comp_name + "()";
            } else {
                comp_vol = "__compartment_" + comp_name + "__";
            }
            body = name + " / " + comp_vol;
        }
        lines.push_back(fn_name + "() = " + body);
    }

    for (const auto& [fid, fn] : model.function_definitions) {
        std::string name = function_name_map.contains(fid)
            ? function_name_map.at(fid)
            : _sanitize_function_identifier(fid);
        if (trim_copy(fn.math).empty()) continue;
        if (!fn.arguments.empty() && !keep_parameterized) continue;

        std::vector<std::string> argument_names;
        std::string body = fn.math;
        for (const auto& [raw_fn, safe_fn] : function_name_map) {
            if (raw_fn == safe_fn) continue;
            body = replace_call_callee(body, raw_fn, safe_fn);
        }
        for (std::size_t idx = 0; idx < fn.arguments.size(); ++idx) {
            const std::string& arg = fn.arguments[idx];
            std::string base = _sanitize_function_identifier(
                !arg.empty() ? arg : ("arg" + std::to_string(idx + 1)));
            std::string safe = "_farg" + std::to_string(idx) + "_" + base;
            argument_names.push_back(safe);
            if (!arg.empty() && arg != safe) {
                body = replace_word_literal(body, arg, safe, false, true);
            }
        }
        std::string args = join_strings(argument_names, ", ");
        body = standardize_declared_id_runs(body, species_map_keys);
        body = _map_compartment_references(
            convert_math_expression(body, protected_names),
            model,
            rate_ruled_compartments,
            assignment_rule_compartments);
        lines.push_back(name + "(" + args + ") = " + body);
        if (fn.arguments.empty()) {
            zero_argument_functions.insert(name);
        }
        emitted_names.insert(name);
    }

    auto make_rule_fn_ctx = [&](std::string_view title,
                                const std::set<std::string>& obs_converted) {
        BnglFunctionContext ctx;
        ctx.function_title = std::string(title);
        ctx.compartments = all_compartment_ids;
        ctx.parameter_names = all_parameter_amt_names;
        ctx.assignment_rule_variables = assignment_rule_variables;
        ctx.observable_converted_rules = obs_converted;
        ctx.species_with_conc_functions = concentration_names;
        ctx.sbml_to_bngl_id = species_map;
        ctx.rate_rule_variables = rate_rule_variables;
        ctx.reserved_amt_names = reserved_amt;
        ctx.protected_names = protected_names;
        return ctx;
    };

    for (const auto& [variable, rule] : lowerable_species_assignment_rules) {
        std::string body = _inline_reaction_fluxes(
            rule.math, model, assignment_rule_variables, {}, concentration_names,
            species_map, replace_loc_params);
        body = extend_function(body, model.function_definitions);
        body = bngl_function(body, make_rule_fn_ctx(variable, {}));
        body = _map_compartment_references(
            convert_math_expression(body, protected_names),
            model,
            rate_ruled_compartments,
            assignment_rule_compartments);
        std::string name = standardize_name(variable);
        lines.push_back(name + "() = " + body);
        emitted_names.insert(name);
    }

    if (algebraic_residuals) {
        std::size_t alg_idx = 0;
        for (const auto& rule : model.rules) {
            if (rule.type != "algebraic") continue;
            std::string rname = algebraic_residual_name(alg_idx++);
            std::string body = _inline_reaction_fluxes(
                rule.math, model, assignment_rule_variables, {}, concentration_names,
                species_map, replace_loc_params);
            body = extend_function(body, model.function_definitions);
            body = bngl_function(body, make_rule_fn_ctx(rname, {}));
            body = _map_compartment_references(
                convert_math_expression(body, protected_names),
                model,
                rate_ruled_compartments,
                assignment_rule_compartments);
            lines.push_back(rname + "() = " + body);
            emitted_names.insert(rname);
        }
    }

    OrderedMap<std::string, double> const_params_for_assign;
    for (const auto& [pid, param] : model.parameters) {
        if (!param.constant) continue;
        std::string spid = standardize_name(pid);
        if (assignment_rule_parameter_ids.count(pid) == 0 &&
            assignment_rule_parameter_ids.count(spid) == 0 &&
            rate_rule_parameter_ids.count(pid) == 0 &&
            rate_rule_parameter_ids.count(spid) == 0) {
            const_params_for_assign.insert_or_assign(pid, param.value);
        }
    }

    std::set<std::string> emitted_assignment_rules;
    for (const auto& rule : _ordered_assignment_rules(assignment_rules)) {
        if (!rule.variable.has_value()) continue;
        const std::string& var = *rule.variable;
        std::string rule_name = standardize_name(var);
        if (species_assignment_variables.count(var) > 0 ||
            skip_assignment_rules.count(var) > 0 ||
            skip_assignment_rules.count(rule_name) > 0 ||
            emitted_assignment_rules.count(rule_name) > 0) {
            continue;
        }
        emitted_assignment_rules.insert(rule_name);
        std::string inlined = _inline_reaction_fluxes(
            rule.math, model, assignment_rule_variables, skip_assignment_rules,
            concentration_names, species_map, replace_loc_params);
        std::string body = extend_function(inlined, const_params_for_assign, model.function_definitions);
        body = standardize_declared_id_runs(body, species_map_keys);
        body = _map_compartment_references(
            convert_math_expression(body, protected_names),
            model,
            rate_ruled_compartments,
            assignment_rule_compartments);
        body = rewrite_declared_id_runs(
            body, concentration_species,
            [](std::string_view n) { return "_c_" + std::string(n) + "()"; });
        body = _rewrite_assignment_rule_references(
            body, assignment_rule_variables, rate_rule_variables, reserved_names);
        body = rewrite_zero_argument_calls(body, zero_argument_functions);
        lines.push_back(rule_name + "() = " + body);
        lines.push_back(std::string(ASSIGN_RULE_META_PREFIX) + rule_name + "() = " + body);
    }

    for (const auto& rule : model.rules) {
        if (rule.type != "rate" || !rule.variable.has_value() || rule.variable->empty()) {
            continue;
        }
        const std::string& var = *rule.variable;
        std::string inlined = _inline_reaction_fluxes(
            rule.math, model, assignment_rule_variables, skip_assignment_rules,
            concentration_names, species_map, replace_loc_params);
        std::string body = extend_function(inlined, model.function_definitions);
        body = bngl_function(body, make_rule_fn_ctx(var, skip_assignment_rules));
        std::string name = standardize_name(var);
        if (auto sit = model.species.find(var); sit != model.species.end() &&
            !sit->second.has_only_substance_units && !sit->second.compartment.empty()) {
            auto cit = model.compartments.find(sit->second.compartment);
            if (cit != model.compartments.end() && cit->second.spatial_dimensions != 0.0) {
                std::string comp_name = standardize_name(sit->second.compartment);
                if (source_assignment_rule_compartments.count(comp_name) > 0) {
                    throw std::runtime_error(
                        "species concentration rate rule requires an explicit compartment derivative; "
                        "an assignment-" "rule-driven compartment size is unsupported");
                }
                if (rate_ruled_compartments.count(comp_name) > 0) {
                    std::string comp_obs =
                        _synthetic_amount_observable_name(comp_name, reserved_names);
                    body = "(" + body + ") * " + comp_obs + " + _c_" + name + "() * " +
                           std::string(RATE_RULE_META_PREFIX) + comp_name + "()";
                } else if (assignment_rule_compartments.count(comp_name) > 0) {
                    body = "(" + body + ") * " + comp_name + "()";
                } else {
                    body = "(" + body + ") * __compartment_" + comp_name + "__";
                }
            }
        }
        lines.push_back(std::string(RATE_RULE_META_PREFIX) + name + "() = " + body);
        lines.push_back(std::string(RATE_RULE_POS_PREFIX) + name + "() = if(" +
                        std::string(RATE_RULE_META_PREFIX) + name + "() > 0, " +
                        std::string(RATE_RULE_META_PREFIX) + name + "(), 0)");
        lines.push_back(std::string(RATE_RULE_NEG_PREFIX) + name + "() = if(" +
                        std::string(RATE_RULE_META_PREFIX) + name + "() < 0, -(" +
                        std::string(RATE_RULE_META_PREFIX) + name + "()), 0)");
    }

    OrderedMap<std::string, std::string> reaction_rate_functions;
    if (!model.reactions.empty()) {
        std::set<std::string> observable_species;
        for (const auto& [sid, _] : model.species) {
            if (!lowerable_species_assignment_rules.contains(sid)) {
                observable_species.insert(standardize_name(sid));
            }
        }
        std::set<std::string> declared = emitted_names;
        for (const auto& [pid, _] : model.parameters) declared.insert(standardize_name(pid));
        for (const auto& [cid, _] : model.compartments) {
            declared.insert("__compartment_" + standardize_name(cid) + "__");
        }
        for (const auto& os : observable_species) {
            declared.insert(os);
            std::string amt = os + "_amt";
            if (reserved_names.count(amt) == 0) {
                declared.insert(amt);
            }
        }
        for (const auto& v : synthetic_rate_rule_variables) {
            declared.insert(_synthetic_amount_observable_name(v, reserved_names));
        }
        declared.insert("__Avogadro__");

        std::set<std::string> resolvable = declared;
        for (const auto& b : bngl_builtin_functions()) resolvable.insert(b);
        std::set<std::string> taken = declared;

        const auto rxn_amt_collisions = compute_amt_collision_names(
            &reserved_amt,
            &species_map,
            &all_parameter_amt_names,
            &all_compartment_ids,
            &assignment_rule_variables,
            &rate_rule_variables);
        bool rxn_species_map_all_std = true;
        for (const auto& [k, _] : species_map) {
            if (standardize_name(k) != k) {
                rxn_species_map_all_std = false;
                break;
            }
        }

        for (const auto& [rxn_id, rxn] : model.reactions) {
            if (trim_copy(get_kinetic_math(rxn.kinetic_law)).empty()) {
                continue;
            }
            std::string prepared_math;
            try {
                prepared_math = _prepared_kinetic_math(rxn, model, true, rxn_id);
            } catch (const std::exception&) {
                continue;
            }
            std::optional<std::string> flux;
            try {
                flux = reaction_rate_expression(
                    rxn_id, rxn, model, assignment_rule_variables, skip_assignment_rules,
                    concentration_names, species_map, rate_rule_variables, true, prepared_math,
                    &all_compartment_ids, &all_parameter_amt_names, &reserved_amt,
                    &protected_names, &rxn_amt_collisions, rxn_species_map_all_std);
            } catch (const std::exception&) {
                continue;
            }
            if (!flux.has_value()) continue;

            std::set<std::string> ids = expression_identifiers(*flux);
            bool all_resolvable = true;
            for (const auto& id : ids) {
                if (resolvable.count(id) == 0) {
                    all_resolvable = false;
                    break;
                }
            }
            if (!all_resolvable) continue;

            std::string fn_name = _reaction_rate_function_name(rxn_id, taken);
            lines.push_back(fn_name + "() = " + *flux);
            emitted_names.insert(fn_name);
            taken.insert(fn_name);
            reaction_rate_functions.insert_or_assign(rxn_id, fn_name);
        }
    }
    model.reaction_rate_functions = std::move(reaction_rate_functions);
    return inline_constant_function_calls(lines, model.parameters);
}

// ---------------------------------------------------------------------------
// Reaction rule writers
// ---------------------------------------------------------------------------

std::vector<std::string> write_reaction_rules(
    SBMLModel& model,
    const CoreSCT& sct,
    bool /*atomize*/,
    const WriteReactionRulesOptions& options) {
    WriterModelCacheScope writer_cache_scope(model);

    constexpr int max_bngl_stoichiometry = 100;
    std::vector<std::string> lines;
    std::set<std::string> used_labels;

    std::set<std::string> rate_rule_species;
    for (const auto& [species_id, _] : model.species) {
        std::string std_sp = standardize_name(species_id);
        for (const auto& rule : model.rules) {
            if (rule.type == "rate" && rule.variable.has_value() && !rule.variable->empty() &&
                (*rule.variable == species_id || standardize_name(*rule.variable) == std_sp)) {
                rate_rule_species.insert(species_id);
                break;
            }
        }
    }
    auto alg_assign_map = _lowerable_species_assignment_rules(model);
    std::set<std::string> non_reaction_state_species = rate_rule_species;
    for (const auto& [k, _] : alg_assign_map) non_reaction_state_species.insert(k);
    for (const auto& sid : options.algebraic_targets) {
        if (auto sit = model.species.find(sid);
            sit != model.species.end() && sit->second.boundary_condition) {
            non_reaction_state_species.insert(sid);
        }
    }

    OrderedMap<std::string, Species> structures;
    for (const auto& [sid, entry] : sct.entries) {
        structures.insert_or_assign(sid, entry.structure);
    }

    auto unique_label = [&](const std::string& base) {
        std::string candidate = base;
        int suffix = 2;
        while (used_labels.count(candidate) > 0) {
            candidate = base + "_" + std::to_string(suffix);
            ++suffix;
        }
        used_labels.insert(candidate);
        return candidate;
    };

    for (const auto& [reaction_id, reaction] : model.reactions) {
        bool source_is_noop = reaction.reactants.empty() && reaction.products.empty();
        std::string reactant_compartment;
        if (!reaction.reactants.empty()) {
            if (auto sit = model.species.find(reaction.reactants[0].species);
                sit != model.species.end()) {
                reactant_compartment = sit->second.compartment;
            }
            reactant_compartment =
                multi_reference_compartment(reaction.reactants[0], model, reactant_compartment);
        }

        std::vector<const SBMLSpeciesReference*> dynamic_references;
        bool negative_stoichiometry = false;
        bool fractional_stoichiometry = false;
        std::vector<const SBMLSpeciesReference*> oversized_stoichiometries;

        auto inspect_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (is_ghost_empty_set(ref.species, &model)) continue;
                if (ref.variable_stoichiometry) {
                    dynamic_references.push_back(&ref);
                } else if (std::isfinite(ref.stoichiometry)) {
                    if (ref.stoichiometry < 0.0) {
                        negative_stoichiometry = true;
                    }
                    if (ref.stoichiometry > static_cast<double>(max_bngl_stoichiometry) + 1.0) {
                        oversized_stoichiometries.push_back(&ref);
                        continue;
                    }
                    if (ref.stoichiometry >= 0.0) {
                        long long rounded = py_round_half_even(ref.stoichiometry);
                        if ((rounded == 0 && ref.stoichiometry != 0.0) ||
                            std::abs(ref.stoichiometry - static_cast<double>(rounded)) > 1e-9) {
                            fractional_stoichiometry = true;
                        }
                    }
                }
                if (std::isfinite(ref.stoichiometry) && ref.stoichiometry >= 0.0 &&
                    (ref.stoichiometry > static_cast<double>(max_bngl_stoichiometry) + 1.0 ||
                     py_round_half_even(ref.stoichiometry) > max_bngl_stoichiometry)) {
                    oversized_stoichiometries.push_back(&ref);
                }
            }
        };
        inspect_refs(reaction.reactants);
        inspect_refs(reaction.products);

        if (!dynamic_references.empty()) {
            std::vector<std::optional<std::string>> dyn_coeffs;
            dyn_coeffs.reserve(dynamic_references.size());
            const SBMLSpeciesReference* not_lowerable = nullptr;
            for (const SBMLSpeciesReference* ref : dynamic_references) {
                auto coeff = dynamic_species_reference_expression(*ref, model, reaction_id);
                if (!coeff.has_value() && not_lowerable == nullptr) {
                    not_lowerable = ref;
                }
                dyn_coeffs.push_back(std::move(coeff));
            }
            bool has_fbc = has_package_warning(model, "fbc");
            if (not_lowerable != nullptr || reaction.fast || model.multi_executable ||
                reaction.multi_intra_species || has_fbc) {
                std::string reason = (not_lowerable != nullptr)
                    ? ("Reaction \"" + reaction_id + "\" has variable stoichiometry for \"" +
                       not_lowerable->species + "\" without a lowerable expression.")
                    : ("Reaction \"" + reaction_id + "\" has variable stoichiometry, "
                       "but fast, executable Multi, or FBC semantics prevent "
                       "deterministic flux lowering.");
                _record_import_warning(model, reason, "stoichiometry", "dropped");
                continue;
            }

            std::string prepared_math = _prepared_kinetic_math(
                reaction, model, options.replace_loc_params, reaction_id);
            std::vector<std::string> empty_rids;
            std::string source_flux = _rate_for_reaction(
                reaction, model, std::nullopt, options.observable_converted_rules,
                nullptr, &empty_rids, prepared_math, options.replace_loc_params,
                false, options.synthetic_rate_rule_variables);

            // Map dynamic reference pointer -> coefficient
            std::unordered_map<const SBMLSpeciesReference*, std::string> dyn_map;
            for (std::size_t idx = 0; idx < dynamic_references.size(); ++idx) {
                if (dyn_coeffs[idx].has_value()) {
                    dyn_map[dynamic_references[idx]] = *dyn_coeffs[idx];
                }
            }

            OrderedMap<std::string, std::vector<std::string>> net_terms;
            auto add_net = [&](char sign, const std::vector<SBMLSpeciesReference>& refs) {
                for (const auto& ref : refs) {
                    if (is_ghost_empty_set(ref.species, &model)) continue;
                    std::string coeff;
                    if (auto dit = dyn_map.find(&ref); dit != dyn_map.end()) {
                        coeff = dit->second;
                    } else {
                        coeff = format_number(ref.stoichiometry);
                    }
                    net_terms[ref.species].push_back(std::string(1, sign) + "(" + coeff + ")");
                }
            };
            add_net('-', reaction.reactants);
            add_net('+', reaction.products);

            _record_import_warning(
                model,
                "Reaction \"" + reaction_id + "\" has a time-varying coefficient; its "
                "deterministic ODE flux was lowered to species-specific TotalRate "
                "rules. Stochastic shared-event trajectories are not claimed.",
                "stoichiometry",
                "info");

            for (const auto& [species_id, terms] : net_terms) {
                auto sit = model.species.find(species_id);
                if (non_reaction_state_species.count(species_id) > 0 ||
                    sit == model.species.end() || sit->second.boundary_condition ||
                    sit->second.constant) {
                    continue;
                }
                std::string coefficient = join_strings(terms, " + ");
                auto factor = conversion_factor_for_species(species_id, model);
                std::string derivative = "(" + coefficient + ") * (" + source_flux + ")";
                if (factor.has_value()) {
                    derivative = "(" + *factor + ") * (" + derivative + ")";
                }
                std::string pattern = reaction_pattern(
                    species_id, sct, model, sit->second.compartment, options.species_compartment_prefix);
                bool can_skip_sign_guard = !reaction.reversible && terms.size() == 1 &&
                    variable_stoich_term_nonnegative(
                        std::string_view(terms[0]).substr(1), source_flux, factor, model);

                for (const auto& side : {"produce", "consume"}) {
                    bool is_produce = (std::string_view(side) == "produce");
                    std::string rate_expr;
                    if (can_skip_sign_guard) {
                        bool produces = terms[0].front() == '+';
                        if (is_produce != produces) continue;
                        rate_expr = "(" + terms[0].substr(1) + ") * (" + source_flux + ")";
                        if (factor.has_value()) {
                            rate_expr = "(" + *factor + ") * (" + rate_expr + ")";
                        }
                    } else {
                        rate_expr = is_produce
                            ? ("if((" + derivative + ") > 0, (" + derivative + "), 0)")
                            : ("if((" + derivative + ") < 0, -(" + derivative + "), 0)");
                    }
                    std::string rule_label = unique_label(
                        standardize_name(reaction_id) + "_" + side + "_" +
                        standardize_name(species_id));
                    if (options.time_rate_functions != nullptr &&
                        contains_call_literal(rate_expr, "time") &&
                        rate_expr.find("_amt") == std::string::npos &&
                        rate_expr.find("_c_") == std::string::npos) {
                        std::string fn_name = "_trate_" + standardize_name(reaction_id) + "_" +
                                              side + "_" + standardize_name(species_id);
                        options.time_rate_functions->push_back(fn_name + "() = " + rate_expr);
                        rate_expr = fn_name + "()";
                    }
                    std::string left = is_produce ? "0" : pattern;
                    std::string right = is_produce ? pattern : "0";
                    lines.push_back(rule_label + ": " + left + " -> " + right + " " +
                                    rate_expr + " TotalRate");
                }
            }
            continue;
        }

        const SBMLSpeciesReference* oversized_dyn = nullptr;
        for (const auto* ref : oversized_stoichiometries) {
            if (ref->variable_stoichiometry) {
                oversized_dyn = ref;
                break;
            }
        }
        if (oversized_dyn != nullptr) {
            _record_import_warning(
                model,
                "Reaction \"" + reaction_id + "\" has dynamic stoichiometry for \"" +
                oversized_dyn->species + "\" above the BNGL expansion limit; "
                "deterministic flux lowering requires fixed stoichiometry.",
                "stoichiometry",
                "dropped");
            continue;
        }
        bool oversized_fixed = !oversized_stoichiometries.empty();

        const SBMLSpeciesReference* unsupported_ref = nullptr;
        auto check_finite = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (!is_ghost_empty_set(ref.species, &model) && !std::isfinite(ref.stoichiometry)) {
                    unsupported_ref = &ref;
                    return;
                }
            }
        };
        check_finite(reaction.reactants);
        if (!unsupported_ref) check_finite(reaction.products);
        if (unsupported_ref != nullptr) {
            _record_import_warning(
                model,
                "Reaction \"" + reaction_id + "\" has unsupported stoichiometry for \"" +
                unsupported_ref->species + "\"; the reaction was omitted because BNGL "
                "requires a fixed finite stoichiometry.",
                "stoichiometry",
                "dropped");
            continue;
        }

        bool non_pattern_stoichiometry = negative_stoichiometry || fractional_stoichiometry;
        if ((non_pattern_stoichiometry || oversized_fixed) &&
            (reaction.fast || model.multi_executable || reaction.multi_intra_species ||
             has_package_warning(model, "fbc"))) {
            _record_import_warning(
                model,
                "Reaction \"" + reaction_id + "\" has a fixed stoichiometry that a BNGL "
                "reaction pattern cannot spell, but fast, executable Multi, or "
                "FBC semantics prevent deterministic flux lowering; the reaction was omitted.",
                "stoichiometry",
                "dropped");
            continue;
        }

        bool deterministic_flux_lowering = non_pattern_stoichiometry || oversized_fixed;
        std::vector<std::string> reactants;
        std::vector<std::string> products;
        if (!deterministic_flux_lowering) {
            for (const auto& ref : reaction.reactants) {
                if (is_ghost_empty_set(ref.species, &model) ||
                    non_reaction_state_species.count(ref.species) > 0) {
                    continue;
                }
                std::string default_comp;
                if (auto sit = model.species.find(ref.species); sit != model.species.end()) {
                    default_comp = sit->second.compartment;
                }
                std::string comp = multi_reference_compartment(ref, model, default_comp);
                std::string pat = reaction_pattern(
                    ref.species, sct, model, comp, options.species_compartment_prefix);
                long long count = py_round_half_even(ref.stoichiometry);
                for (long long c = 0; c < count; ++c) {
                    reactants.push_back(pat);
                }
            }
            for (const auto& ref : reaction.products) {
                if (is_ghost_empty_set(ref.species, &model) ||
                    non_reaction_state_species.count(ref.species) > 0) {
                    continue;
                }
                std::string default_comp;
                if (auto sit = model.species.find(ref.species); sit != model.species.end()) {
                    default_comp = sit->second.compartment;
                }
                std::string prod_comp = multi_reference_compartment(ref, model, default_comp);
                std::string pat;
                auto mapped = model.multi_executable
                    ? multi_product_structure(model, ref.species, reaction, ref)
                    : std::nullopt;
                if (mapped.has_value()) {
                    override_structure_compartment(*mapped, prod_comp, default_comp);
                    pat = _pattern(*mapped, prod_comp);
                    if (options.species_compartment_prefix) {
                        pat = species_compartment_prefix_fn(pat, prod_comp);
                    }
                } else {
                    pat = reaction_pattern(
                        ref.species, sct, model, prod_comp, options.species_compartment_prefix);
                }
                long long count = py_round_half_even(ref.stoichiometry);
                for (long long c = 0; c < count; ++c) {
                    products.push_back(pat);
                }
            }
        }

        if (reactants.empty() && products.empty() && !source_is_noop &&
            !deterministic_flux_lowering) {
            continue;
        }

        std::string label_base = standardize_name(!reaction.name.empty() ? reaction.name : reaction_id);
        std::string candidate = unique_label(label_base);

        if (model.multi_executable && !deterministic_flux_lowering) {
            std::optional<std::vector<std::string>> expanded_multi;
            if (options.hooks && options.hooks->expand_multi_reaction) {
                expanded_multi = options.hooks->expand_multi_reaction(
                    reaction_id, reaction, candidate, model, sct, structures,
                    non_reaction_state_species, used_labels, options.observable_converted_rules,
                    options.time_rate_functions, options.replace_loc_params,
                    options.species_compartment_prefix, options.synthetic_rate_rule_variables);
            } else {
                expanded_multi = expand_multi_reaction_rules(
                    reaction_id, reaction, candidate, model, sct, structures,
                    non_reaction_state_species, used_labels, options.observable_converted_rules,
                    options.time_rate_functions, options.replace_loc_params,
                    options.species_compartment_prefix, options.synthetic_rate_rule_variables);
            }
            if (expanded_multi.has_value()) {
                for (auto& l : *expanded_multi) lines.push_back(std::move(l));
                continue;
            }
            align_multi_anchor_links(reactants, products);
        }

        auto needs_time_wrap = [](std::string_view value) -> bool {
            return contains_call_literal(value, "time") &&
                   value.find("_amt") == std::string_view::npos &&
                   value.find("_c_") == std::string_view::npos;
        };
        auto wrap_time_rate = [&](const std::string& value, std::string_view suffix = "") -> std::string {
            if (options.time_rate_functions == nullptr || !needs_time_wrap(value)) {
                return value;
            }
            std::string fn_name = "_trate_" + candidate + std::string(suffix);
            options.time_rate_functions->push_back(fn_name + "() = " + value);
            return fn_name + "()";
        };

        if (deterministic_flux_lowering) {
            std::string prepared_math = _prepared_kinetic_math(
                reaction, model, options.replace_loc_params, reaction_id);
            std::vector<std::string> empty_rids;
            std::string source_flux = _rate_for_reaction(
                reaction, model, std::nullopt, options.observable_converted_rules,
                &structures, &empty_rids, prepared_math, options.replace_loc_params,
                false, options.synthetic_rate_rule_variables);
            OrderedMap<std::string, double> net_stoich;
            for (const auto& ref : reaction.reactants) {
                if (!is_ghost_empty_set(ref.species, &model)) {
                    net_stoich[ref.species] -= ref.stoichiometry;
                }
            }
            for (const auto& ref : reaction.products) {
                if (!is_ghost_empty_set(ref.species, &model)) {
                    net_stoich[ref.species] += ref.stoichiometry;
                }
            }
            std::string message;
            if (negative_stoichiometry) {
                message = "Reaction \"" + reaction_id + "\" has a negative fixed stoichiometry; "
                          "its ODE flux was lowered to species-specific TotalRate rules "
                          "that carry the sign of the coefficient.";
            } else if (fractional_stoichiometry) {
                message = "Reaction \"" + reaction_id + "\" has fixed fractional stoichiometry; "
                          "its ODE flux was lowered to species-specific TotalRate rules.";
            } else {
                message = "Reaction \"" + reaction_id + "\" exceeds the BNGL expansion limit of " +
                          std::to_string(max_bngl_stoichiometry) +
                          "; its fixed-stoichiometry ODE flux was lowered to species-specific TotalRate rules.";
            }
            message += " Deterministic trajectories preserve SBML derivatives; stochastic "
                       "trajectories do not preserve shared reaction-event coupling.";
            _record_import_warning(model, message, "stoichiometry", "info");

            for (const auto& [species_id, coefficient] : net_stoich) {
                auto sit = model.species.find(species_id);
                if (non_reaction_state_species.count(species_id) > 0 ||
                    coefficient == 0.0 || sit == model.species.end() ||
                    sit->second.boundary_condition || sit->second.constant) {
                    continue;
                }
                auto factor = conversion_factor_for_species(species_id, model);
                std::string derivative = "(" + format_number(coefficient) + ") * (" + source_flux + ")";
                if (factor.has_value()) {
                    derivative = "(" + *factor + ") * (" + derivative + ")";
                }
                std::string pattern = reaction_pattern(
                    species_id, sct, model, sit->second.compartment, options.species_compartment_prefix);
                std::string positive = "if((" + derivative + ") > 0, (" + derivative + "), 0)";
                std::string negative = "if((" + derivative + ") < 0, -(" + derivative + "), 0)";
                for (int sidx = 0; sidx < 2; ++sidx) {
                    bool produces = (sidx == 0);
                    const char* side = produces ? "produce" : "consume";
                    std::string rate_expr = produces ? positive : negative;
                    std::string rule_label = unique_label(
                        candidate + "_" + side + "_" + standardize_name(species_id));
                    rate_expr = wrap_time_rate(rate_expr, std::string("_") + side + "_" + standardize_name(species_id));
                    std::string left = produces ? "0" : pattern;
                    std::string right = produces ? pattern : "0";
                    lines.push_back(rule_label + ": " + left + " -> " + right + " " +
                                    rate_expr + " TotalRate");
                }
            }
            continue;
        }

        auto species_cf_map = mixed_conversion_factor_expressions(reaction, model);
        std::optional<std::string> mixed_source_rate;
        if (species_cf_map.has_value() && !model.multi_executable) {
            std::string prepared_math = _prepared_kinetic_math(
                reaction, model, options.replace_loc_params, reaction_id);
            bool has_split = false;
            if (reaction.reversible) {
                has_split = _split_reversible_rate(
                    convert_math_expression(prepared_math, _protected_math_names(model))).has_value();
            }
            if (!has_split) {
                std::vector<std::string> empty_rids;
                mixed_source_rate = _rate_for_reaction(
                    reaction, model, std::nullopt, options.observable_converted_rules,
                    &structures, &empty_rids, prepared_math, options.replace_loc_params,
                    true, options.synthetic_rate_rule_variables);
            }
        }

        const SBMLReaction* rate_reaction_ptr = &reaction;
        SBMLReaction filtered_reaction;
        bool need_filter = false;
        for (const auto& ref : reaction.reactants) {
            if (non_reaction_state_species.count(ref.species) > 0) {
                need_filter = true;
                break;
            }
        }
        if (!need_filter) {
            for (const auto& ref : reaction.products) {
                if (non_reaction_state_species.count(ref.species) > 0) {
                    need_filter = true;
                    break;
                }
            }
        }
        if (need_filter) {
            filtered_reaction = reaction;
            filtered_reaction.reactants.clear();
            for (const auto& ref : reaction.reactants) {
                if (non_reaction_state_species.count(ref.species) == 0) {
                    filtered_reaction.reactants.push_back(ref);
                }
            }
            filtered_reaction.products.clear();
            for (const auto& ref : reaction.products) {
                if (non_reaction_state_species.count(ref.species) == 0) {
                    filtered_reaction.products.push_back(ref);
                }
            }
            rate_reaction_ptr = &filtered_reaction;
        }

        ProcessReactionRateOptions prr_opts;
        prr_opts.observable_converted_rules = options.observable_converted_rules;
        prr_opts.reactant_structures = &structures;
        prr_opts.conversion_factor = mixed_source_rate.has_value()
            ? std::nullopt
            : conversion_factor_for_reaction(reaction, model);
        prr_opts.replace_loc_params = options.replace_loc_params;
        prr_opts.synthetic_rate_rule_variables = options.synthetic_rate_rule_variables;

        ProcessedRate processed = process_reaction_rate(
            *rate_reaction_ptr, reaction_id, model, prr_opts);
        std::string rate = processed.rate_string;
        bool reversed_numeric_flux = false;
        if (rate.find(',') == std::string::npos) {
            auto numeric_rate = _evaluate_arithmetic(convert_math_expression(rate));
            if (numeric_rate.has_value() && *numeric_rate < 0.0) {
                reversed_numeric_flux = true;
                std::swap(reactants, products);
                rate = format_number(-(*numeric_rate));
                _record_import_warning(
                    model,
                    "Reaction \"" + reaction_id + "\" has a negative numeric rate (" +
                    format_g(*numeric_rate) +
                    "); reversed the reaction sides and emitted the positive flux magnitude.",
                    "rate",
                    "info");
            }
        }
        std::string arrow = (reaction.reversible && !processed.force_irreversible &&
                             !reversed_numeric_flux)
            ? "<->"
            : "->";

        if (mixed_source_rate.has_value() && species_cf_map.has_value()) {
            OrderedMap<std::string, double> net_stoich;
            for (const auto& ref : reaction.reactants) {
                if (!is_ghost_empty_set(ref.species, &model)) {
                    net_stoich[ref.species] -= ref.stoichiometry;
                }
            }
            for (const auto& ref : reaction.products) {
                if (!is_ghost_empty_set(ref.species, &model)) {
                    net_stoich[ref.species] += ref.stoichiometry;
                }
            }
            _record_import_warning(
                model,
                "Reaction \"" + reaction_id + "\" has differing conversionFactors; "
                "decomposed its deterministic flux into species-specific "
                "TotalRate rules. BNGL stochastic trajectories do not retain "
                "the original shared reaction-event coupling.",
                "conversionFactor",
                "info");
            for (const auto& [species_id, coefficient] : net_stoich) {
                auto sit = model.species.find(species_id);
                if (non_reaction_state_species.count(species_id) > 0 ||
                    std::abs(coefficient) <= 1e-12 || sit == model.species.end() ||
                    sit->second.boundary_condition || sit->second.constant) {
                    continue;
                }
                std::optional<std::string> factor;
                if (auto cfit = species_cf_map->find(species_id); cfit != species_cf_map->end()) {
                    factor = cfit->second;
                }
                std::string scaled_rate = factor.has_value()
                    ? (*factor + " * (" + *mixed_source_rate + ")")
                    : *mixed_source_rate;
                std::string pattern = reaction_pattern(
                    species_id, sct, model, sit->second.compartment, options.species_compartment_prefix);
                long long count = py_round_half_even(std::abs(coefficient));
                std::vector<std::string> repeated_vec(static_cast<std::size_t>(std::max(0LL, count)), pattern);
                std::string repeated = join_strings(repeated_vec, " + ");
                const char* side = (coefficient > 0.0) ? "produce" : "consume";
                std::string rule_label = unique_label(
                    candidate + "_" + side + "_" + standardize_name(species_id));
                scaled_rate = wrap_time_rate(
                    scaled_rate, std::string("_") + side + "_" + standardize_name(species_id));
                std::string left = (coefficient > 0.0) ? "0" : repeated;
                std::string right = (coefficient > 0.0) ? repeated : "0";
                lines.push_back(rule_label + ": " + left + " -> " + right + " " +
                                scaled_rate + " TotalRate");
            }
            continue;
        }

        std::string forward;
        std::string reverse;
        bool has_split = false;
        if (arrow == "<->") {
            if (auto sp = split_top_level_comma(rate); sp.has_value()) {
                forward = wrap_time_rate(sp->first, "_f");
                reverse = wrap_time_rate(sp->second, "_r");
                rate = forward + ", " + reverse;
                has_split = true;
            } else {
                rate = wrap_time_rate(rate);
            }
        } else {
            rate = wrap_time_rate(rate);
        }

        if (model.multi_executable) {
            const auto& abstract_ids = model.multi_abstract_species_ids;
            const std::string& fwd_rate_text = (arrow == "<->" && has_split) ? forward : rate;
            const std::string& rev_rate_text = (arrow == "<->" && has_split) ? reverse : rate;
            bool fwd_abstract_ref = false;
            for (const auto& ref : rate_reaction_ptr->reactants) {
                if (abstract_ids.count(ref.species) > 0 &&
                    multi_expression_mentions_species(fwd_rate_text, ref.species)) {
                    fwd_abstract_ref = true;
                    break;
                }
            }
            bool rev_abstract_ref = false;
            for (const auto& ref : rate_reaction_ptr->products) {
                if (abstract_ids.count(ref.species) > 0 &&
                    multi_expression_mentions_species(rev_rate_text, ref.species)) {
                    rev_abstract_ref = true;
                    break;
                }
            }
            bool fwd_unsafe = fwd_abstract_ref &&
                ((arrow == "<->") ? processed.forward_is_total_rate : processed.is_total_rate);
            bool rev_unsafe = (arrow == "<->") && rev_abstract_ref && processed.reverse_is_total_rate;
            if (fwd_unsafe || rev_unsafe) {
                _record_import_warning(
                    model,
                    "Reaction \"" + reaction_id + "\" requires an aggregate TotalRate law "
                    "on an abstract SBML-Multi pattern rule, which cannot be lowered "
                    "soundly per concrete species.",
                    "package:multi",
                    "dropped");
                continue;
            }
        }

        if (model.multi_executable) {
            std::vector<std::string> sorted_r = reactants;
            std::vector<std::string> sorted_p = products;
            std::sort(sorted_r.begin(), sorted_r.end());
            std::sort(sorted_p.begin(), sorted_p.end());
            bool has_cmaps = std::any_of(reaction.products.begin(), reaction.products.end(),
                                         [](const SBMLSpeciesReference& ref) {
                                             return !ref.multi_component_maps.empty();
                                         });
            if (sorted_r == sorted_p && has_cmaps) {
                auto cmap_outcome = handle_multi_component_map_permutation(
                    reaction_id, reaction, model, options.species_compartment_prefix);
                if (cmap_outcome.kind == MultiComponentMapOutcome::Kind::Dropped) {
                    _record_import_warning(
                        model, cmap_outcome.dropped_message, "package:multi", "dropped");
                    continue;
                }
                if (cmap_outcome.kind == MultiComponentMapOutcome::Kind::Expanded) {
                    std::string total_mod = processed.is_total_rate ? " TotalRate" : "";
                    for (std::size_t pidx = 0; pidx < cmap_outcome.expanded_pairs.size(); ++pidx) {
                        const auto& [r_pat, p_pat] = cmap_outcome.expanded_pairs[pidx];
                        std::string pair_label = unique_label(
                            candidate + "_cmap" + std::to_string(pidx + 1));
                        lines.push_back(pair_label + ": " + r_pat + " " + arrow + " " + p_pat +
                                        " " + rate + total_mod);
                    }
                    continue;
                }
            }
        }

        if (reaction.multi_intra_species) {
            std::vector<std::string> combined_pats = reactants;
            combined_pats.insert(combined_pats.end(), products.begin(), products.end());
            if (has_real_multi_bond(combined_pats)) {
                std::size_t orig_reactant_count = reactants.size();
                if (reactants.size() > 1) {
                    auto joined_r = join_intra_species_patterns(reactants);
                    if (!joined_r.has_value()) {
                        _record_import_warning(
                            model,
                            "Intra-species reaction \"" + reaction_id +
                                "\" combines molecules in incompatible compartments and cannot be lowered.",
                            "package:multi",
                            "dropped");
                        continue;
                    }
                    reactants = {*joined_r};
                    bool fwd_is_total = (arrow == "<->")
                        ? processed.forward_is_total_rate
                        : processed.is_total_rate;
                    if (!fwd_is_total && !reactant_compartment.empty()) {
                        auto cit = model.compartments.find(reactant_compartment);
                        int dim = (cit != model.compartments.end() && cit->second.spatial_dimensions != 0.0)
                            ? static_cast<int>(cit->second.spatial_dimensions)
                            : 3;
                        if (cit == model.compartments.end() || dim != 0) {
                            std::string vol_token = "__compartment_" + standardize_name(reactant_compartment) + "__";
                            std::string scale_div = (orig_reactant_count > 2)
                                ? ("(" + vol_token + ")**(" + std::to_string(orig_reactant_count - 1) + ")")
                                : vol_token;
                            if (auto sp = split_top_level_comma(rate); sp.has_value()) {
                                forward = "(" + sp->first + ") / (" + scale_div + ")";
                                reverse = sp->second;
                                rate = forward + ", " + reverse;
                                has_split = true;
                            } else {
                                rate = "(" + rate + ") / (" + scale_div + ")";
                            }
                        }
                    }
                }
                if (products.size() > 1 && arrow == "<->") {
                    std::size_t orig_product_count = products.size();
                    auto joined_p = join_intra_species_patterns(products);
                    if (!joined_p.has_value()) {
                        _record_import_warning(
                            model,
                            "Intra-species reaction \"" + reaction_id +
                                "\" produces molecules in incompatible compartments and cannot be lowered.",
                            "package:multi",
                            "dropped");
                        continue;
                    }
                    std::string fwd_part, rev_part;
                    if (auto sp = split_top_level_comma(rate); sp.has_value()) {
                        fwd_part = sp->first;
                        rev_part = sp->second;
                    } else {
                        fwd_part = rate;
                        rev_part = rate;
                    }
                    std::string prod_comp = !reactant_compartment.empty()
                        ? reactant_compartment
                        : _reaction_compartment_id(reaction, model);
                    if (!reaction.products.empty()) {
                        std::string first_default;
                        if (auto sit = model.species.find(reaction.products[0].species);
                            sit != model.species.end()) {
                            first_default = sit->second.compartment;
                        }
                        std::string first_prod_comp = multi_reference_compartment(
                            reaction.products[0], model, first_default);
                        if (!first_prod_comp.empty()) {
                            prod_comp = first_prod_comp;
                        }
                    }
                    if (!processed.reverse_is_total_rate && !prod_comp.empty()) {
                        auto cit = model.compartments.find(prod_comp);
                        int dim = (cit != model.compartments.end() && cit->second.spatial_dimensions != 0.0)
                            ? static_cast<int>(cit->second.spatial_dimensions)
                            : 3;
                        if (cit == model.compartments.end() || dim != 0) {
                            std::string vol_token = "__compartment_" + standardize_name(prod_comp) + "__";
                            std::string scale_div_p = (orig_product_count > 2)
                                ? ("(" + vol_token + ")**(" + std::to_string(orig_product_count - 1) + ")")
                                : vol_token;
                            rev_part = "(" + rev_part + ") / (" + scale_div_p + ")";
                        }
                    }
                    std::string fwd_mod = processed.forward_is_total_rate ? " TotalRate" : "";
                    std::string rev_mod = processed.reverse_is_total_rate ? " TotalRate" : "";
                    std::string fwd_lbl = candidate + "_forward";
                    std::string rev_lbl = candidate + "_reverse";
                    while (used_labels.count(fwd_lbl) > 0 || used_labels.count(rev_lbl) > 0) {
                        fwd_lbl += "_2";
                        rev_lbl += "_2";
                    }
                    used_labels.insert(fwd_lbl);
                    used_labels.insert(rev_lbl);
                    lines.push_back(fwd_lbl + ": " + join_strings(reactants, " + ") + " -> " +
                                    *joined_p + " " + trim_copy(fwd_part) + fwd_mod);
                    lines.push_back(rev_lbl + ": " + *joined_p + " -> " +
                                    join_strings(reactants, " + ") + " " + trim_copy(rev_part) + rev_mod);
                    continue;
                }
                if (products.size() > 1 && intra_products_can_stay_connected(products, model)) {
                    auto joined_p = join_intra_species_patterns(products);
                    if (!joined_p.has_value()) {
                        _record_import_warning(
                            model,
                            "Intra-species reaction \"" + reaction_id +
                                "\" produces molecules in incompatible compartments and cannot be lowered.",
                            "package:multi",
                            "dropped");
                        continue;
                    }
                    products = {*joined_p};
                }
            }
        }

        if (model.multi_executable) {
            std::vector<std::string> combined_pats = reactants;
            combined_pats.insert(combined_pats.end(), products.begin(), products.end());
            if (multi_has_incompatible_cross_compartment_bond(combined_pats, model)) {
                _record_import_warning(
                    model,
                    "Reaction \"" + reaction_id + "\" bonds Multi molecules across compartments "
                    "whose spatial dimensions are not adjacent (|dim1 - dim2| != 1).",
                    "package:multi",
                    "dropped");
                continue;
            }
        }

        if (arrow == "<->" &&
            processed.forward_is_total_rate != processed.reverse_is_total_rate &&
            has_split) {
            std::string fwd_mod = processed.forward_is_total_rate ? " TotalRate" : "";
            std::string rev_mod = processed.reverse_is_total_rate ? " TotalRate" : "";
            std::string fwd_lbl = candidate + "_forward";
            std::string rev_lbl = candidate + "_reverse";
            while (used_labels.count(fwd_lbl) > 0 || used_labels.count(rev_lbl) > 0) {
                fwd_lbl += "_2";
                rev_lbl += "_2";
            }
            used_labels.insert(fwd_lbl);
            used_labels.insert(rev_lbl);
            std::string reactant_text = reactants.empty() ? "0" : join_strings(reactants, " + ");
            std::string product_text = products.empty() ? "0" : join_strings(products, " + ");
            lines.push_back(fwd_lbl + ": " + reactant_text + " -> " + product_text + " " +
                            forward + fwd_mod);
            lines.push_back(rev_lbl + ": " + product_text + " -> " + reactant_text + " " +
                            reverse + rev_mod);
            continue;
        }

        std::string total_rate_modifier = processed.is_total_rate ? " TotalRate" : "";
        std::string reactant_text = reactants.empty() ? "0" : join_strings(reactants, " + ");
        std::string product_text = products.empty() ? "0" : join_strings(products, " + ");
        lines.push_back(candidate + ": " + reactant_text + " " + arrow + " " +
                        product_text + " " + rate + total_rate_modifier);
    }

    for (const auto& rule : model.rules) {
        if (rule.type != "rate" || !rule.variable.has_value() || rule.variable->empty()) {
            continue;
        }
        std::string target_id = *rule.variable;
        if (model.multi_executable && model.multi_abstract_species_ids.count(target_id) > 0) {
            _record_import_warning(
                model,
                "Rate rule \"" + target_id + "\" targets abstract SBML-Multi species \"" +
                target_id + "\", which cannot be lowered to a concrete seed species.",
                "package:multi",
                "dropped");
            continue;
        }
        if (!sct.entries.contains(target_id) && !model.species.contains(target_id)) {
            std::string standardized = standardize_name(target_id);
            if (sct.entries.contains(standardized)) {
                target_id = standardized;
            } else {
                _record_import_warning(
                    model,
                    "Rate rule \"" + *rule.variable + "\" has no materialized SBML species; "
                    "it was retained as metadata but no source/sink rule was emitted.");
                continue;
            }
        }
        std::string comp;
        if (auto sit = model.species.find(target_id); sit != model.species.end()) {
            comp = sit->second.compartment;
        }
        std::string pattern = reaction_pattern(
            target_id, sct, model, comp, options.species_compartment_prefix);
        std::string name = standardize_name(*rule.variable);
        lines.push_back("__rate_rule_" + name + ": 0 -> " + pattern + " " +
                        std::string(RATE_RULE_META_PREFIX) + name + "() TotalRate");
    }

    return lines;
}

std::string write_reaction_rules_flat(SBMLModel& model,
                                      const CoreSCT& sct,
                                      const WriteReactionRulesOptions& options) {
    return section_block("reaction rules", write_reaction_rules(model, sct, false, options));
}

std::string write_reaction_rules_atomized(SBMLModel& model,
                                          const CoreSCT& sct,
                                          const WriteReactionRulesOptions& options) {
    return section_block("reaction rules", write_reaction_rules(model, sct, true, options));
}

std::string write_reaction_rules_flat_v2(SBMLModel& model,
                                         const CoreSCT& sct,
                                         const WriteReactionRulesOptions& options) {
    return section_block("reaction rules", write_reaction_rules(model, sct, false, options));
}

// ---------------------------------------------------------------------------
// Top-level BNGL generator
// ---------------------------------------------------------------------------

BNGLGenerationResult generate_bngl(
    SBMLModel& caller_model,
    const CoreSCT& sct,
    const std::vector<Molecule>& molecule_types,
    const std::vector<CoreSeedSpeciesEntry>& seed_species_in,
    const GenerateBnglOptions& options) {
    auto disamb = disambiguate_colliding_compartment_parameters(caller_model);
    std::optional<SBMLModel> owned_model = std::move(disamb.modified_model);
    SBMLModel* model_ptr = owned_model.has_value() ? &(*owned_model) : &caller_model;
    std::vector<CoreSeedSpeciesEntry> seed_species = seed_species_in;

    auto ensure_owned = [&]() -> SBMLModel& {
        if (!owned_model.has_value()) {
            owned_model = caller_model;
            model_ptr = &(*owned_model);
        }
        return *owned_model;
    };

    if (!options.promoted_event_parameters.has_value() && !model_ptr->initial_assignments.empty()) {
        auto distrib_closure = distrib_initial_assignment_closure(*model_ptr);
        const auto& distrib_ia_symbols = std::get<0>(distrib_closure);
        const auto& distrib_dep_symbols = std::get<1>(distrib_closure);
        if (!distrib_ia_symbols.empty()) {
            SBMLModel& working = ensure_owned();
            std::unordered_map<std::string, const SBMLInitialAssignment*> ia_by_sym;
            for (const auto& ia : working.initial_assignments) {
                if (distrib_ia_symbols.count(ia.symbol) > 0) {
                    ia_by_sym[ia.symbol] = &ia;
                }
            }
            std::unordered_map<std::string, std::string> assign_by_sym;
            for (const auto& rule : working.rules) {
                if (rule.type == "assignment" && rule.variable.has_value() &&
                    !rule.variable->empty() && !rule.math_from_empty_boolean) {
                    assign_by_sym[*rule.variable] = rule.math;
                }
            }
            std::unordered_map<std::string, int> dep_cache;
            std::function<int(const std::string&, std::set<std::string>&)> ia_rank =
                [&](const std::string& sym, std::set<std::string>& visiting) -> int {
                if (auto it = dep_cache.find(sym); it != dep_cache.end()) return it->second;
                if (visiting.count(sym) > 0) return 0;
                std::string expr;
                if (auto iit = ia_by_sym.find(sym); iit != ia_by_sym.end()) {
                    expr = iit->second->math;
                } else if (auto ait = assign_by_sym.find(sym); ait != assign_by_sym.end()) {
                    expr = ait->second;
                } else {
                    return 0;
                }
                std::vector<std::string> deps;
                for (const auto& other : distrib_dep_symbols) {
                    if (other != sym && contains_word_literal(expr, other)) {
                        deps.push_back(other);
                    }
                }
                if (auto sit = working.species.find(sym); sit != working.species.end() &&
                    !sit->second.has_only_substance_units &&
                    distrib_dep_symbols.count(sit->second.compartment) > 0) {
                    if (std::find(deps.begin(), deps.end(), sit->second.compartment) == deps.end()) {
                        deps.push_back(sit->second.compartment);
                    }
                }
                int rank = 0;
                if (!deps.empty()) {
                    visiting.insert(sym);
                    int max_dep = 0;
                    for (const auto& dep : deps) {
                        max_dep = std::max(max_dep, ia_rank(dep, visiting));
                    }
                    visiting.erase(sym);
                    rank = 1 + max_dep;
                }
                dep_cache[sym] = rank;
                return rank;
            };

            std::vector<SBMLInitialAssignment> remaining_ia;
            for (std::size_t idx = 0; idx < working.initial_assignments.size(); ++idx) {
                const auto& ia = working.initial_assignments[idx];
                if (distrib_ia_symbols.count(ia.symbol) > 0) {
                    if (auto pit = working.parameters.find(ia.symbol);
                        pit != working.parameters.end()) {
                        pit->second.constant = false;
                    }
                    if (auto cit = working.compartments.find(ia.symbol);
                        cit != working.compartments.end()) {
                        cit->second.constant = false;
                    }
                    std::set<std::string> visiting;
                    int rank = ia_rank(ia.symbol, visiting);
                    SBMLEvent ev;
                    ev.id = "__distrib_ia_" + std::to_string(idx) + "_" + standardize_name(ia.symbol);
                    ev.trigger = "eq(time, 0)";
                    ev.trigger_initial_value = false;
                    ev.trigger_persistent = true;
                    ev.use_values_from_trigger_time = false;
                    ev.priority = std::to_string(1000000000 - rank);
                    ev.assignments.push_back(SBMLEventAssignment{ia.symbol, ia.math});
                    working.events.push_back(std::move(ev));
                } else {
                    remaining_ia.push_back(ia);
                }
            }
            working.initial_assignments = std::move(remaining_ia);
            std::set<std::string> distrib_seed_names;
            for (const auto& sym : distrib_ia_symbols) {
                if (working.species.contains(sym)) {
                    distrib_seed_names.insert(standardize_name(sym));
                }
            }
            if (!distrib_seed_names.empty()) {
                for (auto& entry : seed_species) {
                    if (distrib_seed_names.count(standardize_name(entry.sbml_id)) > 0 ||
                        distrib_ia_symbols.count(entry.sbml_id) > 0) {
                        entry.concentration = "0";
                    }
                }
            }
        }
    }

    SBMLModel& model = *model_ptr;
    std::vector<SBMLImportWarning> import_warnings_before_generation = model.import_warnings;

    for (const auto& w : model.import_warnings) {
        if ((w.category == "constraint" || w.category == "compFlattening" ||
             w.category == "arraysFlattening") &&
            w.severity == "dropped") {
            throw std::runtime_error(w.message);
        }
    }

    bool native_algebraic_supported = false;
    std::set<std::string> algebraic_target_ids;
    if (options.native_dae_runtime) {
        bool has_alg = false;
        for (const auto& r : model.rules) {
            if (r.type == "algebraic") {
                has_alg = true;
                break;
            }
        }
        if (has_alg) {
            try {
                for (const auto& t : native_algebraic_targets(model)) {
                    algebraic_target_ids.insert(t);
                }
                native_algebraic_supported = !algebraic_target_ids.empty();
            } catch (const std::exception&) {
            }
            if (native_algebraic_supported) {
                std::vector<SBMLImportWarning> kept;
                for (auto& w : model.import_warnings) {
                    if (w.category != "algebraicRule") kept.push_back(std::move(w));
                }
                model.import_warnings = std::move(kept);
            }
        }
    }

    std::set<std::string> promoted_event_parameters =
        options.promoted_event_parameters.value_or(std::set<std::string>{});

    WriterHooks resolved_hooks = make_events_writer_hooks();
    attach_multi_writer_hooks(resolved_hooks);
    if (options.hooks != nullptr) {
        if (options.hooks->lower_bounded_delays) {
            resolved_hooks.lower_bounded_delays = options.hooks->lower_bounded_delays;
        }
        if (options.hooks->lower_events) {
            resolved_hooks.lower_events = options.hooks->lower_events;
        }
        if (options.hooks->expand_multi_reaction) {
            resolved_hooks.expand_multi_reaction = options.hooks->expand_multi_reaction;
        }
    }

    if (resolved_hooks.lower_bounded_delays) {
        resolved_hooks.lower_bounded_delays(model, options.t_end);
    } else {
        lower_bounded_event_state_delays(model, options.t_end);
    }

    WriterModelCacheScope writer_cache_scope(model);

    auto lowerable_species_assignment_rules = _lowerable_species_assignment_rules(model);
    std::set<std::string> algebraic_reaction_species;
    for (const auto& [_, rxn] : model.reactions) {
        auto scan_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (!is_ghost_empty_set(ref.species, &model) &&
                    lowerable_species_assignment_rules.contains(ref.species)) {
                    algebraic_reaction_species.insert(ref.species);
                }
            }
        };
        scan_refs(rxn.reactants);
        scan_refs(rxn.products);
    }
    if (!algebraic_reaction_species.empty()) {
        _record_import_warning(
            model,
            "Algebraic assignment-" "rule species used as reaction participants "
            "are emitted as functions and removed from reaction state patterns. "
            "Deterministic SBML ODE semantics are preserved; stochastic reaction "
            "event trajectories are not preserved for these species.",
            "speciesAssignmentRule",
            "info");
    }

    std::set<std::string> species_assignment_variables;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() &&
            !rule.variable->empty() && model.species.contains(*rule.variable)) {
            species_assignment_variables.insert(*rule.variable);
        }
    }
    for (const auto& var : species_assignment_variables) {
        if (!lowerable_species_assignment_rules.contains(var)) {
            _record_import_warning(
                model,
                "SBML assignment rule targets species \"" + var +
                    "\"; BNGL cannot enforce an algebraic species state, so the rule was not applied.",
                "speciesAssignmentRule",
                "dropped");
        }
    }

    // Scope checks for local parameters & species references
    std::set<std::string> reaction_local_symbols;
    std::set<std::string> species_reference_symbols;
    OrderedMap<std::string, std::set<std::string>> reaction_scopes;
    for (const auto& [rxn_id, rxn] : model.reactions) {
        std::set<std::string> scope;
        if (rxn.kinetic_law.has_value()) {
            for (const auto& lp : rxn.kinetic_law->local_parameters) {
                if (!lp.id.empty()) scope.insert(lp.id);
            }
        }
        auto scan_srefs = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (ref.id.has_value() && !ref.id->empty()) {
                    scope.insert(*ref.id);
                    species_reference_symbols.insert(*ref.id);
                }
            }
        };
        scan_srefs(rxn.reactants);
        scan_srefs(rxn.products);
        reaction_local_symbols.insert(scope.begin(), scope.end());
        reaction_scopes.insert_or_assign(rxn_id, std::move(scope));
    }

    std::set<std::string> globally_visible{"time"};
    for (const auto& [k, _] : model.parameters) globally_visible.insert(k);
    for (const auto& [k, _] : model.species) globally_visible.insert(k);
    for (const auto& [k, _] : model.compartments) globally_visible.insert(k);
    for (const auto& [k, _] : model.function_definitions) globally_visible.insert(k);
    globally_visible.insert(species_reference_symbols.begin(), species_reference_symbols.end());
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && !r.variable->empty()) globally_visible.insert(*r.variable);
    }
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) globally_visible.insert(ia.symbol);
    }

    std::vector<std::string> global_math_sources;
    for (const auto& r : model.rules) global_math_sources.push_back(r.math);
    for (const auto& ia : model.initial_assignments) global_math_sources.push_back(ia.math);
    for (const auto& ev : model.events) {
        global_math_sources.push_back(ev.trigger);
        if (ev.delay.has_value()) global_math_sources.push_back(*ev.delay);
        if (ev.priority.has_value()) global_math_sources.push_back(*ev.priority);
        for (const auto& assign : ev.assignments) global_math_sources.push_back(assign.math);
    }

    std::vector<std::string> local_only;
    for (const auto& s : reaction_local_symbols) {
        if (globally_visible.count(s) == 0) local_only.push_back(s);
    }
    std::sort(local_only.begin(), local_only.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });
    for (const auto& symbol : local_only) {
        for (const auto& expr : global_math_sources) {
            if (contains_word_literal(expr, symbol)) {
                _record_import_warning(
                    model,
                    "Reaction-local SBML symbol \"" + symbol + "\" is referenced by a "
                    "global rule or initial assignment and has no BNGL-wide scope.",
                    "scope",
                    "dropped");
                break;
            }
        }
    }

    for (const auto& [rxn_id, rxn] : model.reactions) {
        const auto& current_scope = reaction_scopes.at(rxn_id);
        std::string expr = get_kinetic_math(rxn.kinetic_law);
        for (const auto& symbol : local_only) {
            if (current_scope.count(symbol) > 0) continue;
            if (!contains_word_literal(expr, symbol)) continue;
            std::string owner = "another reaction";
            for (const auto& [oid, oscope] : reaction_scopes) {
                if (oid != rxn_id && oscope.count(symbol) > 0) {
                    owner = oid;
                    break;
                }
            }
            _record_import_warning(
                model,
                "Reaction \"" + rxn_id + "\" references reaction-local SBML symbol \"" +
                symbol + "\" scoped to \"" + owner + "\"; it has no BNGL-wide scope.",
                "scope",
                "dropped");
        }
    }

    std::vector<std::string> math_sources;
    for (const auto& [_, rxn] : model.reactions) {
        math_sources.push_back(get_kinetic_math(rxn.kinetic_law));
    }
    for (const auto& r : model.rules) math_sources.push_back(r.math);
    for (const auto& [_, fn] : model.function_definitions) math_sources.push_back(fn.math);
    for (const auto& ia : model.initial_assignments) math_sources.push_back(ia.math);
    for (const auto& ev : model.events) {
        math_sources.push_back(ev.trigger);
        if (ev.priority.has_value()) math_sources.push_back(*ev.priority);
        for (const auto& assign : ev.assignments) math_sources.push_back(assign.math);
    }

    bool dynamic_delay = model_has_dynamic_delay(model, math_sources);
    for (const auto* fn_name : {"gcd", "lcm", "rint", "delay"}) {
        for (const auto& expr : math_sources) {
            if (contains_call_literal(expr, fn_name, true)) {
                _record_import_warning(
                    model,
                    unrepresentable_math_function_message(
                        fn_name, std::string_view(fn_name) == "delay" ? dynamic_delay : false),
                    "mathml",
                    std::string_view(fn_name) == "delay" ? "info" : "dropped");
                break;
            }
        }
    }

    _report_identifier_collisions(model);
    _report_unspellable_identifiers(model);

    if (!native_algebraic_supported) {
        for (const auto& rule : model.rules) {
            if (rule.type != "algebraic") continue;
            std::string variable = rule.variable.value_or("");
            std::string message = "Algebraic rule \"" + variable +
                                  "\" is an implicit DAE constraint with no BNGL equivalent; it was not applied.";
            bool already = false;
            for (const auto& w : model.import_warnings) {
                if (w.category == "algebraicRule") {
                    already = true;
                    break;
                }
            }
            if (!already) {
                model.import_warnings.push_back(
                    SBMLImportWarning{"algebraicRule", std::move(message), 1, "dropped"});
            }
        }
    }

    CoreSCT augmented_sct = sct;
    std::vector<Molecule> augmented_molecule_types = molecule_types;
    std::vector<CoreSeedSpeciesEntry> augmented_seed_species = seed_species;
    auto [seed_symbol_values, initial_values] = _seed_symbol_values(model, seed_species, algebraic_target_ids);

    std::set<std::string> delay_referenced_symbols;
    bool has_any_delay = false;
    auto scan_delay_expr = [&](std::string_view expr) {
        for (const auto& args_opt : delay_arguments(expr)) {
            has_any_delay = true;
            if (args_opt.has_value()) {
                for (const auto& tok : expression_identifiers((*args_opt)[0])) {
                    delay_referenced_symbols.insert(standardize_name(tok));
                }
            }
        }
    };
    for (const auto& expr : math_sources) scan_delay_expr(expr);
    for (const auto& ev : model.events) {
        if (ev.delay.has_value()) scan_delay_expr(*ev.delay);
    }

    if (!initial_values.empty()) {
        if (model.species.empty() && model.reactions.empty() && !has_any_delay) {
            freeze_initial_only_parameters(model, initial_values);
        } else {
            std::set<std::string> varying_names = _time_varying_symbol_names(model);
            std::set<std::string> freeze_targets;
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol.empty()) continue;
                std::string std_sym = standardize_name(ia.symbol);
                if (_expression_is_time_varying(ia.math, varying_names) &&
                    !(contains_word_literal(ia.math, "time", true) &&
                      delay_referenced_symbols.count(std_sym) > 0)) {
                    freeze_targets.insert(std_sym);
                }
            }
            if (!freeze_targets.empty()) {
                freeze_initial_only_parameters(model, initial_values, &freeze_targets);
            }
        }
    }

    if (!model.initial_assignments.empty()) {
        std::set<std::string> varying_names = _time_varying_symbol_names(model);
        std::set<std::string> controlled_targets;
        for (const auto& rule : model.rules) {
            if (rule.variable.has_value() && !rule.variable->empty()) {
                controlled_targets.insert(standardize_name(*rule.variable));
            }
        }
        for (const auto& ev : model.events) {
            for (const auto& assign : ev.assignments) {
                if (!assign.variable.empty()) {
                    controlled_targets.insert(standardize_name(assign.variable));
                }
            }
        }
        std::set<std::string> species_norm_names;
        for (const auto& [sid, _] : model.species) {
            species_norm_names.insert(standardize_name(sid));
        }
        for (const auto& ia : model.initial_assignments) {
            if (ia.symbol.empty()) continue;
            std::string std_sym = standardize_name(ia.symbol);
            if (species_norm_names.count(std_sym) > 0 ||
                controlled_targets.count(std_sym) > 0 ||
                !_expression_is_time_varying(ia.math, varying_names)) {
                continue;
            }
            if (contains_word_literal(ia.math, "time", true) &&
                delay_referenced_symbols.count(std_sym) > 0) {
                continue;
            }
            _record_import_warning(
                model,
                "Initial assignment for \"" + ia.symbol + "\" depends on time-varying "
                "state and could not be resolved to a fixed time-zero value; "
                "it cannot be lowered as a live assignment rule.",
                "initialAssignment",
                "dropped");
        }
    }

    std::set<std::string> assignment_variables;
    for (const auto& rule : _assignment_rules_for_writer(model)) {
        if (rule.variable.has_value() && !rule.variable->empty() &&
            species_assignment_variables.count(*rule.variable) == 0) {
            assignment_variables.insert(standardize_name(*rule.variable));
        }
    }
    for (const auto& v : promoted_event_parameters) {
        assignment_variables.insert(standardize_name(v));
    }

    std::unordered_map<std::string, int> compartment_name_counts;
    for (const auto& [cid, _] : model.compartments) {
        compartment_name_counts[standardize_name(cid)] += 1;
    }
    for (auto& [cid, comp] : model.compartments) {
        std::string name = standardize_name(cid);
        if (compartment_name_counts[name] != 1) continue;
        if (auto it = seed_symbol_values.find("__compartment_" + name + "__");
            it != seed_symbol_values.end() && std::isfinite(it->second)) {
            comp.size = it->second;
        }
    }

    std::set<std::string> synthetic_rate_rule_variables;
    std::string default_compartment =
        model.compartments.empty() ? std::string{} : model.compartments.begin()->first;
    std::set<std::string> existing_seed_ids;
    for (const auto& seed : augmented_seed_species) existing_seed_ids.insert(seed.sbml_id);
    std::set<std::string> existing_molecule_names;
    for (const auto& mol : augmented_molecule_types) {
        existing_molecule_names.insert(standardize_name(mol.name));
    }
    auto stoich_symbols = species_reference_stoichiometry_symbols(model);

    for (const auto& rule : model.rules) {
        if (rule.type != "rate" || !rule.variable.has_value() || rule.variable->empty()) {
            continue;
        }
        const std::string& variable = *rule.variable;
        std::string target = standardize_name(variable);
        if (model.species.contains(variable) || model.species.contains(target) ||
            existing_seed_ids.count(variable) > 0 || existing_seed_ids.count(target) > 0) {
            continue;
        }
        synthetic_rate_rule_variables.insert(variable);
        std::string molecule_name = std::string(SYNTH_RATE_RULE_SPECIES_PREFIX) + target;
        if (existing_molecule_names.count(standardize_name(molecule_name)) == 0) {
            augmented_molecule_types.emplace_back(molecule_name);
            existing_molecule_names.insert(standardize_name(molecule_name));
        }
        Species structure;
        structure.add_molecule(Molecule(molecule_name));
        std::string state_compartment =
            (promoted_event_parameters.count(variable) > 0) ? std::string{} : default_compartment;
        if (!state_compartment.empty()) {
            structure.add_compartment(state_compartment);
        }
        structure.renumber_bonds();

        const SBMLParameter* param = nullptr;
        if (auto pit = model.parameters.find(variable); pit != model.parameters.end()) param = &pit->second;
        else if (auto pit2 = model.parameters.find(target); pit2 != model.parameters.end()) param = &pit2->second;

        const SBMLCompartment* comp_obj = nullptr;
        if (auto cit = model.compartments.find(variable); cit != model.compartments.end()) comp_obj = &cit->second;
        else if (auto cit2 = model.compartments.find(target); cit2 != model.compartments.end()) comp_obj = &cit2->second;

        std::optional<double> initial_value;
        if (auto it = seed_symbol_values.find(variable); it != seed_symbol_values.end()) {
            initial_value = it->second;
        } else if (auto it2 = seed_symbol_values.find(target); it2 != seed_symbol_values.end()) {
            initial_value = it2->second;
        } else if (comp_obj != nullptr) {
            if (auto it3 = seed_symbol_values.find("__compartment_" + target + "__");
                it3 != seed_symbol_values.end()) {
                initial_value = it3->second;
            }
        }
        bool resolved = initial_value.has_value();
        if (!initial_value.has_value()) {
            if (comp_obj != nullptr) {
                initial_value = comp_obj->size;
                resolved = true;
            } else if (param != nullptr) {
                initial_value = param->value;
            } else {
                initial_value = 0.0;
            }
        }
        if (!resolved && stoich_symbols.contains(variable)) {
            _record_import_warning(
                model,
                "The stoichiometry symbol \"" + variable + "\" has no defined value at t=0: " +
                species_reference_stoichiometry_undefined_reason(model, variable),
                "stoichiometry",
                "dropped");
        }
        double initial = (initial_value.has_value() && std::isfinite(*initial_value))
            ? *initial_value
            : 0.0;
        augmented_seed_species.push_back(CoreSeedSpeciesEntry{
            structure.copy(), format_number(initial), state_compartment, variable});
        existing_seed_ids.insert(variable);
        if (!augmented_sct.entries.contains(variable)) {
            CoreSCTEntry entry;
            entry.structure = std::move(structure);
            entry.sbml_id = variable;
            entry.is_elemental = true;
            entry.weight = 0;
            augmented_sct.entries.insert_or_assign(variable, std::move(entry));
        }
    }

    std::set<std::string> synthetic_algebraic_variables;
    if (options.native_dae_runtime) {
        try {
            for (const auto& v : native_algebraic_targets(model)) {
                if (!model.species.contains(v)) {
                    synthetic_algebraic_variables.insert(v);
                }
            }
        } catch (const std::exception&) {
        }
    }
    for (const auto& variable : synthetic_algebraic_variables) {
        std::string target = standardize_name(variable);
        std::string molecule_name = std::string(SYNTH_RATE_RULE_SPECIES_PREFIX) + target;
        if (existing_molecule_names.count(standardize_name(molecule_name)) == 0) {
            augmented_molecule_types.emplace_back(molecule_name);
            existing_molecule_names.insert(standardize_name(molecule_name));
        }
        Species structure;
        structure.add_molecule(Molecule(molecule_name));
        structure.renumber_bonds();
        auto sv_it = seed_symbol_values.find(variable);
        if (sv_it == seed_symbol_values.end()) {
            throw std::runtime_error("Algebraic state parameter \"" + variable +
                                     "\" has no defined time-zero value");
        }
        if (!std::isfinite(sv_it->second)) {
            throw std::runtime_error("Algebraic state parameter \"" + variable +
                                     "\" has a non-finite time-zero value");
        }
        augmented_seed_species.push_back(CoreSeedSpeciesEntry{
            structure.copy(), format_number(sv_it->second), "", variable});
        existing_seed_ids.insert(variable);
        if (!augmented_sct.entries.contains(variable)) {
            CoreSCTEntry entry;
            entry.structure = std::move(structure);
            entry.sbml_id = variable;
            entry.is_elemental = true;
            entry.weight = 0;
            augmented_sct.entries.insert_or_assign(variable, std::move(entry));
        }
    }

    std::set<std::string> synthetic_state_variables = synthetic_rate_rule_variables;
    synthetic_state_variables.insert(synthetic_algebraic_variables.begin(),
                                     synthetic_algebraic_variables.end());
    for (const auto& v : synthetic_state_variables) {
        assignment_variables.insert(standardize_name(v));
    }

    std::set<std::string> rate_ruled_compartment_ids;
    for (const auto& rule : model.rules) {
        if (rule.type == "rate" && rule.variable.has_value() &&
            model.compartments.contains(*rule.variable) &&
            synthetic_rate_rule_variables.count(*rule.variable) > 0) {
            rate_ruled_compartment_ids.insert(*rule.variable);
        }
    }

    std::vector<std::string> sections;
    sections.push_back("# BNGL model generated by the Playground-derived Python atomizer");
    sections.push_back("# Model: " + sanitize_bngl_comment(model.name));
    sections.push_back("# Species: " + std::to_string(model.species.size()) +
                       ", Reactions: " + std::to_string(model.reactions.size()));
    sections.push_back("");
    sections.push_back("begin model");
    sections.push_back(section_block(
        "parameters",
        write_parameters(model, assignment_variables, !options.replace_loc_params)));
    if (!model.compartments.empty()) {
        sections.push_back(section_block("compartments", write_compartments(model)));
    }
    sections.push_back(
        section_block("molecule types", write_molecule_types(augmented_molecule_types)));

    auto seed_res = write_seed_species(
        augmented_seed_species, augmented_sct, model, algebraic_target_ids);
    if (!seed_res.lines.empty()) {
        sections.push_back(section_block("seed species", seed_res.lines));
    }

    auto obs_res = write_observables(model, sct, seed_res.sbml_to_pattern);
    std::set<std::string> reserved_model_names = _reserved_model_names(model);
    std::set<std::string> emitted_species_observables;
    for (const auto& line : obs_res.lines) {
        std::istringstream iss(line);
        std::string kind, name;
        if ((iss >> kind >> name) && (kind == "Species" || kind == "Molecules")) {
            emitted_species_observables.insert(name);
        }
    }
    std::set<std::string> observable_rule_variables;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            std::string prefix = "Molecules " + standardize_name(*rule.variable) + " ";
            for (const auto& line : obs_res.lines) {
                if (line.size() >= prefix.size() &&
                    line.compare(0, prefix.size(), prefix) == 0) {
                    observable_rule_variables.insert(*rule.variable);
                    break;
                }
            }
        }
    }

    for (const auto& variable : synthetic_state_variables) {
        if (auto pit = seed_res.sbml_to_pattern.find(variable);
            pit != seed_res.sbml_to_pattern.end()) {
            std::string visible_name = standardize_name(variable);
            std::string amt_obs = _synthetic_amount_observable_name(variable, reserved_model_names);
            obs_res.lines.push_back("Species " + amt_obs + " " + pit->second);
            if (promoted_event_parameters.count(variable) > 0 ||
                (amt_obs != visible_name + "_amt" &&
                 emitted_species_observables.count(visible_name) == 0 &&
                 !model.species.contains(variable) &&
                 !model.compartments.contains(variable))) {
                obs_res.lines.push_back("Species " + visible_name + " " + pit->second);
                emitted_species_observables.insert(visible_name);
            }
        }
    }
    if (!obs_res.lines.empty()) {
        sections.push_back(section_block("observables", obs_res.lines));
    }

    std::vector<std::string> function_lines = write_functions(
        model,
        synthetic_state_variables,
        observable_rule_variables,
        false,
        options.replace_loc_params,
        options.native_dae_runtime);

    std::vector<std::string> time_rate_functions;
    WriteReactionRulesOptions rr_opts;
    rr_opts.observable_converted_rules = observable_rule_variables;
    rr_opts.time_rate_functions = &time_rate_functions;
    rr_opts.replace_loc_params = options.replace_loc_params;
    rr_opts.species_compartment_prefix = true;
    rr_opts.synthetic_rate_rule_variables = synthetic_state_variables;
    rr_opts.algebraic_targets = algebraic_target_ids;
    rr_opts.hooks = &resolved_hooks;

    std::string reaction_rule_section = options.atomize
        ? write_reaction_rules_atomized(model, augmented_sct, rr_opts)
        : write_reaction_rules_flat_v2(model, augmented_sct, rr_opts);
    sections.push_back(reaction_rule_section);

    // Extract rule labels ending with ` TotalRate`
    std::vector<std::string> absolute_flux_rules;
    {
        std::size_t pos = 0;
        while (pos <= reaction_rule_section.size()) {
            std::size_t nl = reaction_rule_section.find('\n', pos);
            std::string_view line = (nl == std::string_view::npos)
                ? std::string_view(reaction_rule_section).substr(pos)
                : std::string_view(reaction_rule_section).substr(pos, nl - pos);
            std::size_t i = 0;
            while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
            if (i < line.size() && is_ident_start(line[i])) {
                std::size_t lstart = i;
                while (i < line.size() && is_word_char(line[i])) ++i;
                if (i < line.size() && line[i] == ':') {
                    std::string_view trimmed_end = line;
                    while (!trimmed_end.empty() &&
                           std::isspace(static_cast<unsigned char>(trimmed_end.back()))) {
                        trimmed_end.remove_suffix(1);
                    }
                    static constexpr std::string_view kTr = "TotalRate";
                    if (trimmed_end.size() > kTr.size() &&
                        trimmed_end.compare(trimmed_end.size() - kTr.size(), kTr.size(), kTr) == 0 &&
                        std::isspace(static_cast<unsigned char>(
                            trimmed_end[trimmed_end.size() - kTr.size() - 1]))) {
                        absolute_flux_rules.emplace_back(line.substr(lstart, i - lstart));
                    }
                }
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
    }

    if (!absolute_flux_rules.empty()) {
        sections.insert(
            sections.begin() + 5,
            "setOption(\"BNG3AbsoluteFluxRules\",\"" +
                join_strings(absolute_flux_rules, ",") + "\")");
    }
    for (auto& trf : time_rate_functions) {
        function_lines.push_back(std::move(trf));
    }
    if (!function_lines.empty()) {
        sections.insert(sections.end() - 1, section_block("functions", function_lines));
    }
    sections.push_back("end model");

    std::string model_text;
    for (const auto& sec : sections) {
        if (sec.empty()) continue;
        if (!model_text.empty()) model_text += "\n\n";
        model_text += sec;
    }
    model_text.push_back('\n');

    if (_contains_static_zero_divisor(model_text)) {
        _record_import_warning(
            model,
            "SBML contains a literal division by zero; the affected expression "
            "has undefined numerical semantics and cannot be represented by a "
            "finite BNGL model.",
            "mathml",
            "dropped");
    }

    EventLoweringResult event_res;
    std::string native_event_block;
    if (!model.events.empty()) {
        if (resolved_hooks.lower_events) {
            event_res = resolved_hooks.lower_events(
                model, sct, molecule_types, seed_species, options.atomize, options.actions,
                options.t_end, options.n_steps, options.replace_loc_params,
                options.native_dae_runtime, model_text, seed_res.sbml_to_pattern,
                synthetic_state_variables, rate_ruled_compartment_ids,
                emitted_species_observables, obs_res.observable_map,
                options.promoted_event_parameters, options.allow_event_parameter_promotion,
                options.force_all_native_events, options.native_event_ids,
                options.delayed_volume_snapshots, options.or_trigger_vars,
                import_warnings_before_generation);
        }
        if (event_res.override_result.has_value()) {
            if (!disamb.swaps.empty()) {
                for (const auto& [orig_std, pair_val] : disamb.swaps) {
                    event_res.override_result->bngl = replace_word_literal(
                        event_res.override_result->bngl, orig_std, pair_val.second);
                    event_res.override_result->bngl = replace_all_literal(
                        event_res.override_result->bngl, pair_val.first, orig_std);
                }
            }
            if (owned_model.has_value()) {
                caller_model.import_warnings = model.import_warnings;
                caller_model.reaction_rate_functions = model.reaction_rate_functions;
            }
            return std::move(*event_res.override_result);
        }
        native_event_block = event_res.native_event_block;
    }

    // Emit piecewise discontinuity breakpoint events so native event/ODE solvers
    // restart cleanly across piecewise switching surfaces.
    {
        auto pw_breakpoints = extract_piecewise_time_breakpoints(model, model_text);
        auto pw_state_breakpoints = extract_piecewise_state_breakpoints(model, model_text);
        if (!pw_breakpoints.empty() || !pw_state_breakpoints.empty()) {
            std::string discont_param = "__pw_discont";
            std::set<std::string> existing_names;
            for (const auto& [k, _] : model.parameters) existing_names.insert(standardize_name(k));
            for (const auto& [k, _] : model.species) existing_names.insert(standardize_name(k));
            for (const auto& [k, _] : model.compartments) existing_names.insert(standardize_name(k));
            while (existing_names.count(discont_param) > 0) {
                discont_param.push_back('_');
            }
            auto end_params = model_text.find("end parameters");
            if (end_params != std::string::npos) {
                model_text.insert(end_params, "  " + discont_param + " 0\n");
            } else {
                auto beg_model = model_text.find("begin model");
                if (beg_model != std::string::npos) {
                    std::size_t nl = model_text.find('\n', beg_model);
                    std::size_t ins = (nl == std::string::npos) ? model_text.size() : (nl + 1);
                    model_text.insert(
                        ins, "\nbegin parameters\n  " + discont_param + " 0\nend parameters\n");
                }
            }
            std::vector<std::string> bp_blocks;
            int bp_val = 1;
            for (std::size_t i = 0; i < pw_breakpoints.size(); ++i) {
                bp_blocks.push_back(
                    "  event \"__pw_bp_" + std::to_string(i + 1) + "\"\n"
                    "    trigger: time >= " + format_number(pw_breakpoints[i]) + "\n"
                    "    initial_value: true\n"
                    "    persistent: true\n"
                    "    use_values_from_trigger_time: true\n"
                    "    assignment: " + discont_param + " = " + std::to_string(bp_val++) + "\n"
                    "  end event");
            }
            for (std::size_t i = 0; i < pw_state_breakpoints.size(); ++i) {
                const auto& [lhs_surf, rhs_surf] = pw_state_breakpoints[i];
                for (const auto& [suffix, cmp_op] : {std::make_pair("hi", ">"),
                                                     std::make_pair("lo", "<")}) {
                    bp_blocks.push_back(
                        "  event \"__pw_bp_s_" + std::to_string(i + 1) + "_" + suffix + "\"\n"
                        "    trigger: (" + lhs_surf + ") " + cmp_op + " (" + rhs_surf + ")\n"
                        "    initial_value: true\n"
                        "    persistent: true\n"
                        "    use_values_from_trigger_time: true\n"
                        "    assignment: " + discont_param + " = " + std::to_string(bp_val++) + "\n"
                        "  end event");
                }
            }
            std::string bp_text = join_strings(bp_blocks, "\n");
            auto end_ev = native_event_block.find("end bng3_events");
            if (!native_event_block.empty() && end_ev != std::string::npos) {
                native_event_block.insert(end_ev, bp_text + "\n");
            } else {
                native_event_block = "begin bng3_events version 1\n" + bp_text + "\nend bng3_events";
            }
        }
    }

    if (!native_event_block.empty()) {
        std::size_t end_model_pos = model_text.rfind("end model");
        if (end_model_pos != std::string::npos) {
            model_text.insert(end_model_pos, native_event_block + "\n\n");
        }
    }

    if (event_res.handled && native_event_block.empty() &&
        (!event_res.actions_block.empty() || !event_res.untranslated.empty())) {
        std::string notes = "# ==== SBML DYNAMICS NOTES ====\n";
        if (event_res.converted > 0) {
            notes += "# " + std::to_string(event_res.converted) +
                     " time-triggered event(s) converted to scheduled actions.\n";
        }
        if (!event_res.untranslated.empty()) {
            notes += "# Events NOT simulated (state-dependent or non-constant); listed for reference:\n";
            if (!event_res.native_event_refusal.empty()) {
                notes += "#   native event runtime: " +
                         sanitize_bngl_comment(event_res.native_event_refusal) + "\n";
            }
            for (const auto& [ev, reason] : event_res.untranslated) {
                std::string label = sanitize_bngl_comment(
                    !ev.id.empty() ? ev.id : (!ev.name.empty() ? ev.name : "event"));
                notes += "#   event " + label + ": " + sanitize_bngl_comment(reason) + "\n";
                notes += "#     trigger: " +
                         sanitize_bngl_comment(!ev.trigger.empty() ? ev.trigger : "(none)") + "\n";
                if (ev.delay.has_value() && !ev.delay->empty()) {
                    notes += "#     delay: " + sanitize_bngl_comment(*ev.delay) + "\n";
                }
                if (ev.priority.has_value() && !ev.priority->empty()) {
                    notes += "#     priority: " + sanitize_bngl_comment(*ev.priority) + "\n";
                }
                for (const auto& assign : ev.assignments) {
                    notes += "#     assign: " + sanitize_bngl_comment(assign.variable) +
                             " := " + sanitize_bngl_comment(assign.math) + "\n";
                }
            }
        }
        notes += "# ============================\n";
        model_text += "\n" + notes;
    }

    if (event_res.handled && !event_res.actions_block.empty()) {
        std::vector<std::string> action_lines;
        std::size_t pos = 0;
        while (pos <= event_res.actions_block.size()) {
            std::size_t nl = event_res.actions_block.find('\n', pos);
            std::string line = (nl == std::string::npos)
                ? event_res.actions_block.substr(pos)
                : event_res.actions_block.substr(pos, nl - pos);
            if (!native_event_block.empty() &&
                trim_copy(line) == "generate_network({overwrite=>1})") {
                // Skip .net export when native events are present
            } else {
                if (!line.empty() && line.front() != '#') {
                    action_lines.push_back("  " + line);
                } else {
                    action_lines.push_back(line);
                }
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        model_text += "\nbegin actions\n" + join_strings(action_lines, "\n") + "\nend actions\n";
    } else if (!options.actions.empty()) {
        std::string trimmed_actions = trim_copy(options.actions);
        std::vector<std::string> action_lines;
        std::size_t pos = 0;
        while (pos <= trimmed_actions.size()) {
            std::size_t nl = trimmed_actions.find('\n', pos);
            std::string line = (nl == std::string::npos)
                ? trimmed_actions.substr(pos)
                : trimmed_actions.substr(pos, nl - pos);
            action_lines.push_back("  " + line);
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        model_text += "\nbegin actions\n" + join_strings(action_lines, "\n") + "\nend actions\n";
    }

    if (!model.events.empty()) {
        auto ev_meta = event_metadata_block(model, seed_res.sbml_to_pattern);
        if (!ev_meta.empty()) {
            model_text += "\n" + join_strings(ev_meta, "\n") + "\n";
        }
    }

    auto src_meta = source_metadata_block(model);
    if (!src_meta.empty()) {
        model_text += "\n" + join_strings(src_meta, "\n") + "\n";
    }

    {
        static constexpr std::string_view kUnrepFns[5] = {"gcd", "lcm", "rint", "delay", "rateOf"};
        static constexpr std::string_view kUnrepFnsLower[5] = {"gcd", "lcm", "rint", "delay", "rateof"};
        unsigned found_mask = 0;
        std::size_t lparen = model_text.find('(');
        while (lparen != std::string::npos && found_mask != 0x1Fu) {
            std::size_t end = lparen;
            while (end > 0 && std::isspace(static_cast<unsigned char>(model_text[end - 1]))) {
                --end;
            }
            std::size_t start = end;
            while (start > 0 && is_word_char(model_text[start - 1])) {
                --start;
            }
            const std::size_t len = end - start;
            if (len >= 3 && len <= 6) {
                for (unsigned fi = 0; fi < 5; ++fi) {
                    if ((found_mask & (1u << fi)) != 0 || kUnrepFnsLower[fi].size() != len) {
                        continue;
                    }
                    bool eq = true;
                    for (std::size_t k = 0; k < len; ++k) {
                        if (ascii_fold_lower(static_cast<unsigned char>(model_text[start + k])) !=
                            static_cast<unsigned char>(kUnrepFnsLower[fi][k])) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        found_mask |= (1u << fi);
                        break;
                    }
                }
            }
            lparen = model_text.find('(', lparen + 1);
        }
        for (unsigned fi = 0; fi < 5; ++fi) {
            if ((found_mask & (1u << fi)) == 0) continue;
            const std::string_view fn_name = kUnrepFns[fi];
            std::string needle = "SBML math function \"" + std::string(fn_name) + "\"";
            bool already = false;
            for (const auto& w : model.import_warnings) {
                if (w.message.find(needle) != std::string::npos) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            std::string message;
            if (fn_name == "delay") {
                bool dyn = model_has_dynamic_delay(model, {model_text});
                message = unrepresentable_math_function_message(fn_name, dyn);
            } else {
                message = "Generated BNGL math function \"" + std::string(fn_name) +
                          "\" is not losslessly representable in the C++ SBML writer/libRoadRunner path: " +
                          unrepresentable_math_function_reason(fn_name) + ".";
            }
            _record_import_warning(
                model,
                message,
                "mathml",
                fn_name == "delay" ? "info" : "dropped");
        }
    }

    bool has_multi = !model.multi_molecule_types.empty() ||
                     !model.multi_complex_patterns.empty() ||
                     !model.multi_seed_patterns.empty() ||
                     !model.multi_species_patterns.empty() ||
                     !model.multi_reaction_mappings_json.empty();
    if (!model.import_warnings.empty() || has_multi) {
        model_text += "\n# ==== SBML IMPORT NOTES ====\n";
        for (const auto& w : model.import_warnings) {
            std::string cat = sanitize_bngl_comment(!w.category.empty() ? w.category : "import");
            std::string sev = sanitize_bngl_comment(!w.severity.empty() ? w.severity : "info");
            std::string msg = sanitize_bngl_comment(w.message);
            std::string suffix = (w.count != 0 && w.count != 1)
                ? (" (x" + std::to_string(w.count) + ")")
                : "";
            model_text += "# [" + sev + "] " + cat + ": " + msg + suffix + "\n";
        }
        if (!model.multi_molecule_types.empty() && !model.multi_executable) {
            model_text += "# SBML Multi molecule-type skeletons (reference only):\n";
            for (const auto& mt : model.multi_molecule_types) {
                model_text += "#     " + sanitize_bngl_comment(mt) + "\n";
            }
        }
        if (!model.multi_complex_patterns.empty() && !model.multi_executable) {
            model_text += "# SBML Multi bonded complex patterns (reference only):\n";
            for (const auto& pat : model.multi_complex_patterns) {
                model_text += "#     " + sanitize_bngl_comment(pat) + "\n";
            }
        }
        if (!model.multi_seed_patterns.empty() && !model.multi_executable) {
            model_text += "# SBML Multi seed patterns (reference only):\n";
            for (const auto& pat : model.multi_seed_patterns) {
                model_text += "#     " + sanitize_bngl_comment(pat) + "\n";
            }
        }
        if (model.multi_executable) {
            model_text += "# SBML Multi species types, patterns, and product mappings were "
                          "translated into the executable BNGL model.\n";
        } else if (has_multi) {
            model_text += "# Multi structures are not yet fed into the simulated network.\n";
        }
        model_text += "# ============================\n";
    }

    if (!disamb.swaps.empty()) {
        for (const auto& [orig_std, pair_val] : disamb.swaps) {
            model_text = replace_word_literal(model_text, orig_std, pair_val.second);
            model_text = replace_all_literal(model_text, pair_val.first, orig_std);
        }
    }

    if (owned_model.has_value()) {
        caller_model.import_warnings = model.import_warnings;
        caller_model.reaction_rate_functions = model.reaction_rate_functions;
    }

    BNGLGenerationResult res;
    res.bngl = std::move(model_text);
    res.observable_map = std::move(obs_res.observable_map);
    for (const auto& w : caller_model.import_warnings) {
        if (!w.message.empty()) {
            res.warnings.push_back(w.message);
        }
    }
    return res;
}

namespace {

struct ExactRat {
#if defined(__SIZEOF_INT128__)
    using Int = __int128;
    static constexpr Int kLim = (static_cast<Int>(1) << 110);
#else
    using Int = int64_t;
    static constexpr Int kLim = (static_cast<Int>(1) << 52);
#endif
    Int num = 0;
    Int den = 1;
    bool valid = true;

    static Int abs_int(Int x) noexcept { return x < 0 ? -x : x; }
    static Int gcd_int(Int a, Int b) noexcept {
        a = abs_int(a);
        b = abs_int(b);
        while (b != 0) {
            Int t = a % b;
            a = b;
            b = t;
        }
        return a == 0 ? 1 : a;
    }

    static ExactRat make(Int n, Int d) noexcept {
        if (d == 0) return {0, 1, false};
        if (n == 0) return {0, 1, true};
        if (d < 0) {
            n = -n;
            d = -d;
        }
        Int g = gcd_int(n, d);
        return {n / g, d / g, true};
    }

    static ExactRat from_decimal_str(std::string_view s) noexcept {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
        if (s.empty()) return {0, 1, false};
        bool neg = false;
        if (s.front() == '-') {
            neg = true;
            s.remove_prefix(1);
        } else if (s.front() == '+') {
            s.remove_prefix(1);
        }
        auto epos = s.find_first_of("eE");
        std::string_view mant = (epos == std::string_view::npos) ? s : s.substr(0, epos);
        long long exp10 = 0;
        if (epos != std::string_view::npos) {
            std::string_view es = s.substr(epos + 1);
            if (es.empty()) return {0, 1, false};
            bool eneg = false;
            if (es.front() == '-') {
                eneg = true;
                es.remove_prefix(1);
            } else if (es.front() == '+') {
                es.remove_prefix(1);
            }
            if (es.empty()) return {0, 1, false};
            for (char c : es) {
                if (c < '0' || c > '9') return {0, 1, false};
                exp10 = exp10 * 10 + (c - '0');
                if (exp10 > 30) return {0, 1, false};
            }
            if (eneg) exp10 = -exp10;
        }
        auto dot = mant.find('.');
        std::string digits;
        long long frac_digits = 0;
        if (dot == std::string_view::npos) {
            digits = std::string(mant);
        } else {
            digits = std::string(mant.substr(0, dot)) + std::string(mant.substr(dot + 1));
            frac_digits = static_cast<long long>(mant.size() - dot - 1);
        }
        if (digits.empty()) return {0, 1, false};
        Int num = 0;
        for (char c : digits) {
            if (c < '0' || c > '9') return {0, 1, false};
            if (num > kLim) return {0, 1, false};
            num = num * 10 + (c - '0');
        }
        if (neg) num = -num;
        long long pow10 = exp10 - frac_digits;
        Int den = 1;
        if (pow10 > 0) {
            for (long long i = 0; i < pow10; ++i) {
                if (abs_int(num) > kLim / 10) return {0, 1, false};
                num *= 10;
            }
        } else if (pow10 < 0) {
            for (long long i = 0; i < -pow10; ++i) {
                if (den > kLim / 10) return {0, 1, false};
                den *= 10;
            }
        }
        return make(num, den);
    }

    static ExactRat from_double(double v) {
        if (!std::isfinite(v)) return {0, 1, false};
        return from_decimal_str(unparse_math_expr(make_number(v)));
    }

    static bool mul_overflow(Int a, Int b, Int& out) noexcept {
#if defined(__SIZEOF_INT128__)
        return __builtin_mul_overflow(a, b, &out);
#else
        if (a == 0 || b == 0) {
            out = 0;
            return false;
        }
        constexpr Int kMax = std::numeric_limits<Int>::max();
        constexpr Int kMin = std::numeric_limits<Int>::min();
        if (a > 0) {
            if (b > 0 ? (a > kMax / b) : (b < kMin / a)) return true;
        } else {
            if (b > 0 ? (a < kMin / b) : (a != 0 && b < kMax / a)) return true;
        }
        out = a * b;
        return false;
#endif
    }
    static bool add_overflow(Int a, Int b, Int& out) noexcept {
#if defined(__SIZEOF_INT128__)
        return __builtin_add_overflow(a, b, &out);
#else
        constexpr Int kMax = std::numeric_limits<Int>::max();
        constexpr Int kMin = std::numeric_limits<Int>::min();
        if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) return true;
        out = a + b;
        return false;
#endif
    }

    ExactRat operator+(const ExactRat& o) const noexcept {
        if (!valid || !o.valid) return {0, 1, false};
        Int g = gcd_int(den, o.den);
        Int d1 = den / g;
        Int d2 = o.den / g;
        Int t1, t2, n, d;
        if (mul_overflow(num, d2, t1) || mul_overflow(o.num, d1, t2) ||
            add_overflow(t1, t2, n) || mul_overflow(den, d2, d)) {
            return {0, 1, false};
        }
        return make(n, d);
    }
    ExactRat operator-(const ExactRat& o) const noexcept {
        if (!valid || !o.valid) return {0, 1, false};
        return *this + ExactRat{-o.num, o.den, true};
    }
    ExactRat operator*(const ExactRat& o) const noexcept {
        if (!valid || !o.valid) return {0, 1, false};
        Int g1 = gcd_int(num, o.den);
        Int g2 = gcd_int(o.num, den);
        Int n, d;
        if (mul_overflow(num / g1, o.num / g2, n) ||
            mul_overflow(den / g2, o.den / g1, d)) {
            return {0, 1, false};
        }
        return make(n, d);
    }
    ExactRat operator/(const ExactRat& o) const noexcept {
        if (!valid || !o.valid || o.num == 0) return {0, 1, false};
        return *this * ExactRat{o.den, o.num, true};
    }
    ExactRat operator-() const noexcept { return {-num, den, valid}; }
    int cmp(const ExactRat& o) const noexcept {
        Int g = gcd_int(den, o.den);
        Int l, r;
        if (mul_overflow(num, o.den / g, l) || mul_overflow(o.num, den / g, r)) {
            long double dl = static_cast<long double>(num) * static_cast<long double>(o.den / g);
            long double dr = static_cast<long double>(o.num) * static_cast<long double>(den / g);
            return (dl < dr) ? -1 : (dl > dr ? 1 : 0);
        }
        return (l < r) ? -1 : (l > r ? 1 : 0);
    }
    bool operator<(const ExactRat& o) const noexcept { return cmp(o) < 0; }
    bool operator<=(const ExactRat& o) const noexcept { return cmp(o) <= 0; }
    bool operator>(const ExactRat& o) const noexcept { return cmp(o) > 0; }
    bool operator>=(const ExactRat& o) const noexcept { return cmp(o) >= 0; }
    bool operator==(const ExactRat& o) const noexcept { return cmp(o) == 0; }
    bool operator!=(const ExactRat& o) const noexcept { return cmp(o) != 0; }
    double to_double() const noexcept {
        return static_cast<double>(num) / static_cast<double>(den);
    }
};

std::string repr_double(double value) {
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

bool contains_if_call_exact(std::string_view value, std::string_view& inner_out) {
    std::string s_own = trim_copy(value);
    std::string_view s = s_own;
    if (s.size() < 4) return false;
    if (!((s[0] == 'i' || s[0] == 'I') && (s[1] == 'f' || s[1] == 'F'))) return false;
    std::size_t pos = 2;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size() || s[pos] != '(' || s.back() != ')') return false;
    int depth = 0;
    for (std::size_t i = pos; i < s.size(); ++i) {
        if (s[i] == '(') ++depth;
        else if (s[i] == ')') {
            --depth;
            if (depth == 0 && i != s.size() - 1) return false;
        }
    }
    if (depth != 0) return false;
    std::size_t orig_if = value.find_first_not_of(" \t\r\n");
    std::size_t orig_lp = value.find('(', orig_if + 2);
    std::size_t orig_rp = value.rfind(')');
    if (orig_lp == std::string_view::npos || orig_rp == std::string_view::npos || orig_rp <= orig_lp) {
        return false;
    }
    inner_out = value.substr(orig_lp + 1, orig_rp - orig_lp - 1);
    return true;
}

std::string trim_parens_outer(std::string_view sv) {
    std::string s = trim_copy(sv);
    while (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
        int depth = 0;
        bool balanced = true;
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(') ++depth;
            else if (s[i] == ')') {
                --depth;
                if (depth == 0 && i != s.size() - 1) {
                    balanced = false;
                    break;
                }
            }
        }
        if (!balanced || depth != 0) break;
        s = trim_copy(std::string_view(s).substr(1, s.size() - 2));
    }
    return s;
}

bool contains_fn_call_ci(std::string_view text, std::string_view name) {
    return contains_call_literal(text, name, true);
}

bool has_any_delay_call_in_model(const SBMLModel& model) {
    for (const auto& rule : model.rules) {
        if (contains_fn_call_ci(rule.math, "delay")) return true;
    }
    for (const auto& [_, fn] : model.function_definitions) {
        if (contains_fn_call_ci(fn.math, "delay")) return true;
    }
    for (const auto& ia : model.initial_assignments) {
        if (contains_fn_call_ci(ia.math, "delay")) return true;
    }
    for (const auto& ev : model.events) {
        if (contains_fn_call_ci(ev.trigger, "delay")) return true;
        if (ev.delay.has_value() && contains_fn_call_ci(*ev.delay, "delay")) return true;
        if (ev.priority.has_value() && contains_fn_call_ci(*ev.priority, "delay")) return true;
        for (const auto& a : ev.assignments) {
            if (contains_fn_call_ci(a.math, "delay")) return true;
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        if (rxn.kinetic_law.has_value() &&
            contains_fn_call_ci(rxn.kinetic_law->math, "delay")) {
            return true;
        }
    }
    return false;
}

bool has_any_delay_or_ia_time(const SBMLModel& model) {
    if (has_any_delay_call_in_model(model)) return true;
    for (const auto& ia : model.initial_assignments) {
        if (contains_word_literal(ia.math, "time", true, true)) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> local_id_runs(std::string_view expr) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expr.size()) {
        if (is_ident_start(expr[i]) && (i == 0 || !is_id_run_cont(expr[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expr.size() && is_id_run_cont(expr[i])) ++i;
            out.emplace_back(expr.substr(start, i - start));
        } else {
            ++i;
        }
    }
    return out;
}

std::string format_t_end_g(double t_end) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", t_end);
    return std::string(buf);
}

} // namespace

int lower_bounded_event_state_delays(SBMLModel& model, double t_end) {
    if (std::isnan(t_end) || t_end < 0.0) {
        return 0;
    }
    if (!has_any_delay_or_ia_time(model)) {
        return 0;
    }
    const bool horizon_bounded = std::isfinite(t_end);

    std::set<std::string> event_targets;
    for (const auto& ev : model.events) {
        for (const auto& a : ev.assignments) {
            auto [var, _] = _event_assignment(a);
            if (!var.empty()) event_targets.insert(var);
        }
    }
    std::set<std::string> initial_assignment_targets;
    std::set<std::string> time_dependent_ia_targets;
    for (const auto& ia : model.initial_assignments) {
        if (ia.symbol.empty()) continue;
        initial_assignment_targets.insert(ia.symbol);
        if (contains_word_literal(ia.math, "time", true, false)) {
            time_dependent_ia_targets.insert(ia.symbol);
        }
    }

    std::function<std::optional<double>(std::string_view)> initial_value;
    std::function<std::optional<double>(std::string_view, bool)> initial_expression;

    initial_value = [&](std::string_view target_sv) -> std::optional<double> {
        std::string target(target_sv);
        if (initial_assignment_targets.count(target) > 0) {
            std::vector<const SBMLInitialAssignment*> matches;
            for (const auto& ia : model.initial_assignments) {
                if (ia.symbol == target) matches.push_back(&ia);
            }
            if (matches.size() != 1) return std::nullopt;
            std::string expr = replace_word_literal(matches[0]->math, "time", "0", true, false);
            return initial_expression(expr, true);
        }
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == target && r.type == "assignment") {
                return std::nullopt;
            }
        }
        if (auto pit = model.parameters.find(target); pit != model.parameters.end()) {
            return pit->second.value;
        }
        if (auto sit = model.species.find(target); sit != model.species.end()) {
            const auto& sp = sit->second;
            auto cit = model.compartments.find(sp.compartment);
            if (!sp.compartment.empty()) {
                if (cit == model.compartments.end() ||
                    initial_assignment_targets.count(sp.compartment) > 0) {
                    return std::nullopt;
                }
                for (const auto& r : model.rules) {
                    if (r.type == "assignment" && r.variable.has_value() &&
                        *r.variable == sp.compartment) {
                        return std::nullopt;
                    }
                }
            }
            double volume = (cit != model.compartments.end()) ? cit->second.size : 1.0;
            double amount = sp.initial_amount;
            double conc = sp.initial_concentration;
            if (sp.has_only_substance_units) {
                return sp.initial_amount_set.value_or(false) ? amount : (conc * volume);
            }
            if (sp.initial_concentration_set.value_or(false)) {
                return conc;
            }
            return volume != 0.0 ? std::optional<double>(amount / volume) : std::nullopt;
        }
        if (auto cit = model.compartments.find(target); cit != model.compartments.end()) {
            return cit->second.size;
        }
        std::vector<double> ref_vals;
        for (const auto& [_, rxn] : model.reactions) {
            for (const auto& ref : rxn.reactants) {
                if (ref.id == target && ref.stoichiometry_math.empty()) {
                    ref_vals.push_back(ref.stoichiometry);
                }
            }
            for (const auto& ref : rxn.products) {
                if (ref.id == target && ref.stoichiometry_math.empty()) {
                    ref_vals.push_back(ref.stoichiometry);
                }
            }
        }
        if (!ref_vals.empty()) {
            bool all_eq = true;
            for (double v : ref_vals) {
                if (v != ref_vals[0]) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) return ref_vals[0];
        }
        return std::nullopt;
    };

    auto has_constant_compartment = [&](const SBMLSpecies& sp) -> bool {
        if (sp.has_only_substance_units) return true;
        auto cit = model.compartments.find(sp.compartment);
        if (cit == model.compartments.end() || !cit->second.constant ||
            cit->second.size == 0.0 ||
            initial_assignment_targets.count(sp.compartment) > 0 ||
            event_targets.count(sp.compartment) > 0) {
            return false;
        }
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == sp.compartment) return false;
        }
        return true;
    };

    initial_expression = [&](std::string_view expression,
                             bool require_immutable_symbols) -> std::optional<double> {
        std::string expanded = inline_sbml_functions(expression, model.function_definitions);
        auto resolve = [&](std::string_view id_sv) -> std::optional<double> {
            std::string lower = ascii_lower(id_sv);
            if (lower == "pi") return 3.14159265358979323846;
            if (lower == "exponentiale") return 2.71828182845904523536;
            std::string id(id_sv);
            if (require_immutable_symbols) {
                if (initial_assignment_targets.count(id) > 0 || event_targets.count(id) > 0) {
                    return std::nullopt;
                }
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && *r.variable == id) return std::nullopt;
                }
                if (auto pit = model.parameters.find(id); pit != model.parameters.end()) {
                    return pit->second.constant ? std::optional<double>(pit->second.value) : std::nullopt;
                }
                if (auto cit = model.compartments.find(id); cit != model.compartments.end()) {
                    return cit->second.constant ? std::optional<double>(cit->second.size) : std::nullopt;
                }
                if (auto sit = model.species.find(id); sit != model.species.end()) {
                    return (sit->second.constant && has_constant_compartment(sit->second))
                        ? initial_value(id) : std::nullopt;
                }
                return std::nullopt;
            }
            return initial_value(id);
        };
        return fold_numeric(expanded, resolve);
    };

    auto eval_affine_rat = [&](const MathExprPtr& node,
                               auto& self) -> std::optional<std::pair<ExactRat, ExactRat>> {
        if (!node) return std::nullopt;
        if (const auto* n = std::get_if<NumberExpr>(&node->node)) {
            if (!std::isfinite(n->value)) return std::nullopt;
            ExactRat r = !n->raw.empty() ? ExactRat::from_decimal_str(n->raw)
                                         : ExactRat::from_double(n->value);
            if (!r.valid) return std::nullopt;
            return std::make_pair(ExactRat{0, 1, true}, r);
        }
        if (const auto* s = std::get_if<SymbolExpr>(&node->node)) {
            if (s->name == "time") {
                return std::make_pair(ExactRat{1, 1, true}, ExactRat{0, 1, true});
            }
            auto c = initial_expression(s->name, true);
            if (!c.has_value() || !std::isfinite(*c)) return std::nullopt;
            ExactRat r = ExactRat::from_double(*c);
            if (!r.valid) return std::nullopt;
            return std::make_pair(ExactRat{0, 1, true}, r);
        }
        if (const auto* u = std::get_if<UnaryOpExpr>(&node->node)) {
            if (u->op != UnaryOpKind::Plus && u->op != UnaryOpKind::Minus) return std::nullopt;
            auto v = self(u->operand, self);
            if (!v.has_value()) return std::nullopt;
            if (u->op == UnaryOpKind::Minus) {
                return std::make_pair(-v->first, -v->second);
            }
            return v;
        }
        if (const auto* b = std::get_if<BinOpExpr>(&node->node)) {
            auto l = self(b->left, self);
            auto r = self(b->right, self);
            if (!l.has_value() || !r.has_value()) return std::nullopt;
            if (b->op == BinOpKind::Add) {
                ExactRat s = l->first + r->first;
                ExactRat c = l->second + r->second;
                if (!s.valid || !c.valid) return std::nullopt;
                return std::make_pair(s, c);
            }
            if (b->op == BinOpKind::Sub) {
                ExactRat s = l->first - r->first;
                ExactRat c = l->second - r->second;
                if (!s.valid || !c.valid) return std::nullopt;
                return std::make_pair(s, c);
            }
            if (b->op == BinOpKind::Mul) {
                if (l->first.num != 0 && r->first.num != 0) return std::nullopt;
                if (l->first.num != 0) {
                    ExactRat s = l->first * r->second;
                    ExactRat c = l->second * r->second;
                    if (!s.valid || !c.valid) return std::nullopt;
                    return std::make_pair(s, c);
                }
                if (r->first.num != 0) {
                    ExactRat s = r->first * l->second;
                    ExactRat c = r->second * l->second;
                    if (!s.valid || !c.valid) return std::nullopt;
                    return std::make_pair(s, c);
                }
                ExactRat c = l->second * r->second;
                if (!c.valid) return std::nullopt;
                return std::make_pair(ExactRat{0, 1, true}, c);
            }
            if (b->op == BinOpKind::Div) {
                if (r->first.num != 0 || r->second.num == 0) return std::nullopt;
                ExactRat s = l->first / r->second;
                ExactRat c = l->second / r->second;
                if (!s.valid || !c.valid) return std::nullopt;
                return std::make_pair(s, c);
            }
        }
        return std::nullopt;
    };

    auto time_condition_over_horizon = [&](std::string_view expr) -> std::optional<bool> {
        if (!horizon_bounded) return std::nullopt;
        auto ast = parse_math_expr(expr);
        if (!ast) return std::nullopt;
        const auto* cmp = std::get_if<CompareExpr>(&ast->node);
        if (!cmp || cmp->ops.size() != 1 || cmp->operands.size() != 2) return std::nullopt;
        auto l = eval_affine_rat(cmp->operands[0], eval_affine_rat);
        auto r = eval_affine_rat(cmp->operands[1], eval_affine_rat);
        if (!l.has_value() || !r.has_value()) return std::nullopt;
        ExactRat slope = l->first - r->first;
        ExactRat intercept = l->second - r->second;
        ExactRat t_rat = ExactRat::from_double(t_end);
        ExactRat e1 = slope * t_rat + intercept;
        if (!slope.valid || !intercept.valid || !t_rat.valid || !e1.valid) return std::nullopt;
        ExactRat low = (intercept < e1) ? intercept : e1;
        ExactRat high = (intercept > e1) ? intercept : e1;
        ExactRat zero{0, 1, true};
        switch (cmp->ops[0]) {
            case CmpOpKind::Lt:
                return (high < zero) ? std::optional<bool>(true)
                     : ((low >= zero) ? std::optional<bool>(false) : std::nullopt);
            case CmpOpKind::Le:
                return (high <= zero) ? std::optional<bool>(true)
                     : ((low > zero) ? std::optional<bool>(false) : std::nullopt);
            case CmpOpKind::Gt:
                return (low > zero) ? std::optional<bool>(true)
                     : ((high <= zero) ? std::optional<bool>(false) : std::nullopt);
            case CmpOpKind::Ge:
                return (low >= zero) ? std::optional<bool>(true)
                     : ((high < zero) ? std::optional<bool>(false) : std::nullopt);
            case CmpOpKind::Eq:
                if (slope == zero) return (intercept == zero);
                return (high < zero || low > zero) ? std::optional<bool>(false) : std::nullopt;
            case CmpOpKind::Ne:
                if (slope == zero) return (intercept != zero);
                return (high < zero || low > zero) ? std::optional<bool>(true) : std::nullopt;
        }
        return std::nullopt;
    };

    auto affine_time_bounds = [&](std::string_view expr) -> std::optional<std::pair<ExactRat, ExactRat>> {
        if (!horizon_bounded) return std::nullopt;
        auto ast = parse_math_expr(expr);
        if (!ast) return std::nullopt;
        auto val = eval_affine_rat(ast, eval_affine_rat);
        if (!val.has_value()) return std::nullopt;
        ExactRat t_rat = ExactRat::from_double(t_end);
        ExactRat e1 = val->first * t_rat + val->second;
        if (!e1.valid) return std::nullopt;
        ExactRat low = (val->second < e1) ? val->second : e1;
        ExactRat high = (val->second > e1) ? val->second : e1;
        if (!std::isfinite(low.to_double()) || !std::isfinite(high.to_double())) {
            return std::nullopt;
        }
        return std::make_pair(low, high);
    };

    std::function<std::optional<double>(std::string_view, const std::set<std::string>&)>
        bounded_constant_expression =
            [&](std::string_view expr, const std::set<std::string>& resolving) -> std::optional<double> {
        auto direct = initial_expression(expr, true);
        if (direct.has_value()) return direct;
        std::string value = trim_parens_outer(expr);
        std::string_view inner;
        if (contains_if_call_exact(value, inner)) {
            auto args = split_arguments(inner);
            if (args.size() == 3) {
                auto cond = time_condition_over_horizon(args[0]);
                if (cond == true) return bounded_constant_expression(args[1], resolving);
                if (cond == false) return bounded_constant_expression(args[2], resolving);
                auto tv = bounded_constant_expression(args[1], resolving);
                auto ev = bounded_constant_expression(args[2], resolving);
                if (tv.has_value() && ev.has_value() && *tv == *ev) return tv;
                return std::nullopt;
            }
        }
        if (!is_plain_ascii_ident(value)) return std::nullopt;
        std::string sym(value);
        if (resolving.count(sym) > 0 || event_targets.count(sym) > 0 ||
            initial_assignment_targets.count(sym) > 0) {
            return std::nullopt;
        }
        std::vector<const SBMLRule*> target_rules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == sym) target_rules.push_back(&r);
        }
        if (target_rules.size() != 1 || target_rules[0]->type != "assignment") {
            return std::nullopt;
        }
        auto next_resolving = resolving;
        next_resolving.insert(sym);
        return bounded_constant_expression(target_rules[0]->math, next_resolving);
    };

    auto affine_trajectory = [&](std::string_view target_sv) -> std::optional<std::pair<double, double>> {
        std::string target(target_sv);
        auto initial = initial_value(target);
        if (!initial.has_value() || !std::isfinite(*initial)) return std::nullopt;
        std::vector<const SBMLRule*> target_rules;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == target) target_rules.push_back(&r);
        }
        for (const auto* r : target_rules) {
            if (r->type == "assignment") return std::nullopt;
        }
        if (event_targets.count(target) > 0) return std::nullopt;

        std::vector<const SBMLRule*> rate_rules;
        for (const auto* r : target_rules) {
            if (r->type == "rate") rate_rules.push_back(r);
        }
        if (!rate_rules.empty()) {
            if (rate_rules.size() != 1) return std::nullopt;
            std::string deriv = inline_sbml_functions(rate_rules[0]->math, model.function_definitions);
            auto slope = initial_expression(deriv, true);
            if (slope.has_value()) return std::make_pair(*initial, *slope);
            return std::nullopt;
        }
        for (const auto* r : target_rules) {
            if (r->type == "algebraic") return std::nullopt;
        }
        if (model.parameters.contains(target)) {
            return std::make_pair(*initial, 0.0);
        }
        auto sit = model.species.find(target);
        if (sit == model.species.end()) return std::nullopt;
        const auto& sp = sit->second;
        // A concentration species (hasOnlySubstanceUnits=false) in a non-constant
        // compartment changes concentration as amount / C(t) even when no reactions
        // modify its amount or boundaryCondition=true.
        if (!has_constant_compartment(sp)) return std::nullopt;
        if (sp.constant || sp.boundary_condition) return std::make_pair(*initial, 0.0);
        if ((sp.conversion_factor.has_value() && !sp.conversion_factor->empty()) ||
            (model.conversion_factor.has_value() && !model.conversion_factor->empty())) {
            return std::nullopt;
        }
        double net_amount_rate = 0.0;
        bool found = false;
        for (const auto& [_, rxn] : model.reactions) {
            bool has_sp = false;
            for (const auto& ref : rxn.reactants) {
                if (ref.species == target) { has_sp = true; break; }
            }
            if (!has_sp) {
                for (const auto& ref : rxn.products) {
                    if (ref.species == target) { has_sp = true; break; }
                }
            }
            if (!has_sp) continue;
            if (rxn.fast || (rxn.conversion_factor.has_value() && !rxn.conversion_factor->empty())) {
                return std::nullopt;
            }
            double net_coeff = 0.0;
            for (const auto& ref : rxn.reactants) {
                if (ref.species != target) continue;
                if (ref.variable_stoichiometry) return std::nullopt;
                net_coeff -= ref.stoichiometry;
            }
            for (const auto& ref : rxn.products) {
                if (ref.species != target) continue;
                if (ref.variable_stoichiometry) return std::nullopt;
                net_coeff += ref.stoichiometry;
            }
            if (net_coeff == 0.0) continue;
            std::string math_s = rxn.kinetic_law.has_value() ? trim_copy(rxn.kinetic_law->math) : std::string{};
            if (math_s.empty()) return std::nullopt;
            auto flux = initial_expression(math_s, true);
            if (!flux.has_value() || !std::isfinite(*flux)) return std::nullopt;
            net_amount_rate += net_coeff * (*flux);
            found = true;
        }
        if (!found) return std::make_pair(*initial, 0.0);
        if (!sp.has_only_substance_units) {
            auto cit = model.compartments.find(sp.compartment);
            net_amount_rate /= cit->second.size;
        }
        if (!std::isfinite(net_amount_rate)) return std::nullopt;
        return std::make_pair(*initial, net_amount_rate);
    };

    auto single_fixed_event_lag = [&](std::string_view expr)
        -> std::optional<std::tuple<double, double, double>> {
        std::string s = trim_copy(expr);
        if (!is_plain_ascii_ident(s) || model.events.size() != 1) return std::nullopt;
        std::string sym(s);
        auto pit = model.parameters.find(sym);
        if (pit == model.parameters.end() || pit->second.constant ||
            initial_assignment_targets.count(sym) > 0) {
            return std::nullopt;
        }
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == sym) return std::nullopt;
        }
        const auto& ev = model.events[0];
        if ((ev.delay.has_value() && !ev.delay->empty()) ||
            (ev.priority.has_value() && !ev.priority->empty()) ||
            ev.assignments.size() != 1) {
            return std::nullopt;
        }
        // Starts with `geq(time,` case-insensitive
        {
            std::string trig_s = trim_copy(ev.trigger);
            std::string_view trig = trig_s;
            if (trig.size() < 9) return std::nullopt;
            std::string pfx = ascii_lower(trig.substr(0, 3));
            if (pfx != "geq") return std::nullopt;
            std::size_t p = 3;
            while (p < trig.size() && std::isspace(static_cast<unsigned char>(trig[p]))) ++p;
            if (p >= trig.size() || trig[p] != '(') return std::nullopt;
            ++p;
            while (p < trig.size() && std::isspace(static_cast<unsigned char>(trig[p]))) ++p;
            if (p + 4 > trig.size() || trig.substr(p, 4) != "time") return std::nullopt;
            p += 4;
            while (p < trig.size() && std::isspace(static_cast<unsigned char>(trig[p]))) ++p;
            if (p >= trig.size() || trig[p] != ',') return std::nullopt;
        }
        std::vector<std::pair<std::string, std::string>> assigns;
        for (const auto& a : ev.assignments) {
            auto kv = _event_assignment(a);
            if (kv.first == sym) assigns.push_back(std::move(kv));
        }
        if (assigns.size() != 1) return std::nullopt;
        auto thresh = parse_time_threshold(ev.trigger);
        if (!thresh.has_value()) return std::nullopt;
        auto init_dur = initial_value(sym);
        auto ev_time = initial_expression(*thresh, true);
        auto assign_dur = initial_expression(assigns[0].second, true);
        if (!init_dur.has_value() || !ev_time.has_value() || !assign_dur.has_value() ||
            !std::isfinite(*init_dur) || !std::isfinite(*ev_time) || !std::isfinite(*assign_dur) ||
            *ev_time <= 0.0 || *init_dur < 0.0 || *assign_dur < 0.0) {
            return std::nullopt;
        }
        return std::make_tuple(*ev_time, *init_dur, *assign_dur);
    };

    auto pre_simulation_history = [&](std::string_view target_sv, double duration)
        -> std::optional<std::string> {
        std::string target(target_sv);
        if (initial_assignment_targets.count(target) == 0) return std::nullopt;
        std::vector<const SBMLInitialAssignment*> matches;
        for (const auto& ia : model.initial_assignments) {
            if (ia.symbol == target) matches.push_back(&ia);
        }
        if (matches.size() != 1 || matches[0]->math.empty()) return std::nullopt;
        const std::string& expr = matches[0]->math;
        for (std::size_t i = 0; i < expr.size();) {
            if (is_ident_start(expr[i]) && (i == 0 || !is_word_char(expr[i - 1]))) {
                std::size_t st = i;
                while (i < expr.size() && is_word_char(expr[i])) ++i;
                std::string tok = expr.substr(st, i - st);
                if (is_followed_by_lparen(expr, i)) {
                    if (model.function_definitions.contains(tok)) return std::nullopt;
                } else {
                    if (ascii_lower(tok) == "time") continue;
                    if (model.species.contains(tok) || model.compartments.contains(tok) ||
                        initial_assignment_targets.count(tok) > 0 ||
                        event_targets.count(tok) > 0) {
                        return std::nullopt;
                    }
                    auto pit = model.parameters.find(tok);
                    if (pit == model.parameters.end() || !pit->second.constant) {
                        return std::nullopt;
                    }
                }
            } else {
                ++i;
            }
        }
        return replace_word_literal(expr, "time", "(time - " + repr_double(duration) + ")", true, false);
    };

    auto affine_delayed_value = [&](std::string_view target,
                                    std::pair<double, double> trajectory,
                                    double duration) -> std::optional<std::string> {
        auto [initial, slope] = trajectory;
        if (duration == 0.0) return std::string(target);
        auto history = pre_simulation_history(target, duration);
        if (duration >= t_end) {
            return history.has_value() ? *history : repr_double(initial);
        }
        double displacement = slope * duration;
        if (!std::isfinite(displacement)) return std::nullopt;
        std::string hist_str = history.has_value() ? *history : repr_double(initial);
        if (slope == 0.0) {
            return "if(time < " + repr_double(duration) + ", " + hist_str + ", " +
                   repr_double(initial) + ")";
        }
        return "if(time < " + repr_double(duration) + ", " + hist_str + ", (" +
               std::string(target) + " - " + repr_double(displacement) + "))";
    };

    auto pre_simulation_expression_history = [&](std::string_view expr, double duration)
        -> std::optional<std::string> {
        if (contains_fn_call_ci(expr, "delay") || contains_fn_call_ci(expr, "rateOf")) {
            return std::nullopt;
        }
        std::string out;
        out.reserve(expr.size());
        std::size_t i = 0;
        while (i < expr.size()) {
            if (is_ident_start(expr[i]) && (i == 0 || !is_word_char(expr[i - 1]))) {
                std::size_t st = i;
                while (i < expr.size() && is_word_char(expr[i])) ++i;
                std::string tok(expr.substr(st, i - st));
                if (is_followed_by_lparen(expr, i)) {
                    if (model.function_definitions.contains(tok)) return std::nullopt;
                    out += tok;
                } else if (tok == "time") {
                    out += "(time - " + repr_double(duration) + ")";
                } else if (tok == "pi" || tok == "exponentiale" || tok == "true" ||
                           tok == "false" || tok == "__Avogadro__") {
                    out += tok;
                } else if (time_dependent_ia_targets.count(tok) > 0) {
                    auto hist = pre_simulation_history(tok, duration);
                    if (!hist.has_value()) return std::nullopt;
                    out += "(" + *hist + ")";
                } else {
                    auto val = initial_value(tok);
                    if (!val.has_value() || !std::isfinite(*val)) return std::nullopt;
                    out += repr_double(*val);
                }
            } else {
                out.push_back(expr[i++]);
            }
        }
        return out;
    };

    auto expr_uses_time_dependent_pre_history = [&](std::string_view expr) -> bool {
        if (contains_word_literal(expr, "time", false, false)) return true;
        if (time_dependent_ia_targets.empty()) return false;
        for (const auto& tok : expression_identifiers(expr)) {
            if (time_dependent_ia_targets.count(tok) > 0) return true;
        }
        return false;
    };

    std::set<std::string> unwrapped_delay_ia_symbols;
    auto record_unwrapped_ia_symbols = [&](std::string_view expr) {
        if (time_dependent_ia_targets.empty()) return;
        for (const auto& tok : expression_identifiers(expr)) {
            if (time_dependent_ia_targets.count(tok) > 0) {
                unwrapped_delay_ia_symbols.insert(tok);
            }
        }
    };

    auto fold_bounded_delays = [&](std::string_view expr_in,
                                   bool lower_affine_state_history = true)
        -> std::pair<std::string, int> {
        std::string expression(expr_in);
        struct Repl { std::size_t start; std::size_t end; std::string val; };
        std::vector<Repl> replacements;
        std::size_t position = 0;
        while (position + 5 <= expression.size()) {
            std::size_t found_pos = std::string::npos;
            std::size_t lp = std::string::npos;
            for (std::size_t p = position; p + 5 <= expression.size(); ++p) {
                if ((expression[p] == 'd' || expression[p] == 'D') &&
                    (expression[p + 1] == 'e' || expression[p + 1] == 'E') &&
                    (expression[p + 2] == 'l' || expression[p + 2] == 'L') &&
                    (expression[p + 3] == 'a' || expression[p + 3] == 'A') &&
                    (expression[p + 4] == 'y' || expression[p + 4] == 'Y') &&
                    has_word_boundaries(expression, p, p + 5) &&
                    is_followed_by_lparen(expression, p + 5)) {
                    found_pos = p;
                    lp = p + 5;
                    while (lp < expression.size() &&
                           std::isspace(static_cast<unsigned char>(expression[lp]))) {
                        ++lp;
                    }
                    break;
                }
            }
            if (found_pos == std::string::npos) break;
            int depth = 1;
            std::size_t closing = lp + 1;
            while (closing < expression.size() && depth > 0) {
                if (expression[closing] == '(') ++depth;
                else if (expression[closing] == ')') --depth;
                ++closing;
            }
            if (depth != 0) return {expression, 0};
            std::size_t call_end = closing;
            auto arguments = split_arguments(
                std::string_view(expression).substr(lp + 1, closing - lp - 2));
            if (arguments.size() != 2) return {expression, 0};
            auto duration = initial_expression(arguments[1], true);
            if (!duration.has_value()) {
                duration = bounded_constant_expression(arguments[1], {});
            }
            std::string delayed_expression = trim_copy(arguments[0]);
            bool state_match = is_plain_ascii_ident(delayed_expression);
            if (!duration.has_value() && horizon_bounded) {
                auto dur_bounds = affine_time_bounds(arguments[1]);
                auto delayed_val = initial_expression(delayed_expression, true);
                if (!delayed_val.has_value() && state_match) {
                    delayed_val = bounded_constant_expression(delayed_expression, {});
                }
                if (dur_bounds.has_value() && delayed_val.has_value()) {
                    ExactRat dur_low = dur_bounds->first;
                    auto lag = affine_time_bounds("time - (" + arguments[1] + ")");
                    ExactRat zero{0, 1, true};
                    ExactRat t_rat = ExactRat::from_double(t_end);
                    if (dur_low >= zero && std::isfinite(*delayed_val) &&
                        lag.has_value() && lag->first >= zero &&
                        t_rat.valid && lag->second <= t_rat) {
                        replacements.push_back({found_pos, call_end, repr_double(*delayed_val)});
                        position = call_end;
                        continue;
                    }
                }
            }
            if (!duration.has_value() && state_match && lower_affine_state_history) {
                auto lag_sched = single_fixed_event_lag(arguments[1]);
                if (lag_sched.has_value()) {
                    auto [trig_t, before_dur, after_dur] = *lag_sched;
                    auto traj = affine_trajectory(delayed_expression);
                    if (traj.has_value()) {
                        auto before = affine_delayed_value(delayed_expression, *traj, before_dur);
                        auto after = affine_delayed_value(delayed_expression, *traj, after_dur);
                        if (before.has_value() && after.has_value()) {
                            std::string repl = (horizon_bounded && trig_t > t_end)
                                ? *before
                                : ("if(time < " + repr_double(trig_t) + ", " +
                                   *before + ", " + *after + ")");
                            replacements.push_back({found_pos, call_end, std::move(repl)});
                            position = call_end;
                            continue;
                        }
                    }
                }
            }
            if (!duration.has_value() || !std::isfinite(*duration) || *duration < 0.0) {
                record_unwrapped_ia_symbols(delayed_expression);
                return {expression, 0};
            }
            if (*duration == 0.0) {
                replacements.push_back({found_pos, call_end, delayed_expression});
                position = call_end;
                continue;
            }
            if (0.0 < *duration && *duration < t_end && state_match) {
                auto traj = affine_trajectory(delayed_expression);
                if (traj.has_value()) {
                    if (!lower_affine_state_history) {
                        position = call_end;
                        continue;
                    }
                    auto repl = affine_delayed_value(delayed_expression, *traj, *duration);
                    if (repl.has_value()) {
                        replacements.push_back({found_pos, call_end, std::move(*repl)});
                        position = call_end;
                        continue;
                    }
                }
            }
            if (!horizon_bounded || *duration < t_end) {
                if (lower_affine_state_history &&
                    expr_uses_time_dependent_pre_history(delayed_expression)) {
                    auto pre_hist = pre_simulation_expression_history(delayed_expression, *duration);
                    if (pre_hist.has_value()) {
                        std::string repl = "if(time < " + repr_double(*duration) + ", (" +
                                           *pre_hist + "), delay(" + delayed_expression + ", " +
                                           repr_double(*duration) + "))";
                        replacements.push_back({found_pos, call_end, std::move(repl)});
                        position = call_end;
                        continue;
                    }
                }
                record_unwrapped_ia_symbols(delayed_expression);
                return {expression, 0};
            }
            auto delayed_symbols = local_id_runs(delayed_expression);
            bool boundary_false_trigger = false;
            if (*duration == t_end) {
                for (const auto& ev : model.events) {
                    if (ev.trigger_initial_value != std::optional<bool>(false)) continue;
                    for (const auto& sym : delayed_symbols) {
                        if (event_targets.count(sym) == 0) continue;
                        for (const auto& a : ev.assignments) {
                            if (a.variable == sym) {
                                boundary_false_trigger = true;
                                break;
                            }
                        }
                        if (boundary_false_trigger) break;
                    }
                    if (boundary_false_trigger) break;
                }
            }
            if (boundary_false_trigger) {
                record_unwrapped_ia_symbols(delayed_expression);
                return {expression, 0};
            }
            if (expr_uses_time_dependent_pre_history(delayed_expression)) {
                auto pre_hist = pre_simulation_expression_history(delayed_expression, *duration);
                if (!pre_hist.has_value()) {
                    record_unwrapped_ia_symbols(delayed_expression);
                    return {expression, 0};
                }
                replacements.push_back({found_pos, call_end, "(" + *pre_hist + ")"});
                position = call_end;
                continue;
            }
            auto val = initial_expression(delayed_expression, false);
            if (!val.has_value() || !std::isfinite(*val)) {
                record_unwrapped_ia_symbols(delayed_expression);
                return {expression, 0};
            }
            replacements.push_back({found_pos, call_end, repr_double(*val)});
            position = call_end;
        }
        if (replacements.empty()) return {expression, 0};
        for (auto it = replacements.rbegin(); it != replacements.rend(); ++it) {
            expression.replace(it->start, it->end - it->start, it->val);
        }
        return {expression, static_cast<int>(replacements.size())};
    };

    int lowered = 0;
    for (auto& rule : model.rules) {
        if (rule.math.empty()) continue;
        auto [folded, cnt] = fold_bounded_delays(rule.math, true);
        rule.math = std::move(folded);
        lowered += cnt;
    }
    for (auto& [_, fn] : model.function_definitions) {
        if (fn.math.empty()) continue;
        auto [folded, cnt] = fold_bounded_delays(fn.math, true);
        fn.math = std::move(folded);
        lowered += cnt;
    }
    for (auto& ia : model.initial_assignments) {
        if (ia.math.empty()) continue;
        auto [folded, cnt] = fold_bounded_delays(ia.math, true);
        ia.math = std::move(folded);
        lowered += cnt;
    }
    for (auto& ev : model.events) {
        if (!ev.trigger.empty()) {
            auto [folded, cnt] = fold_bounded_delays(ev.trigger, false);
            ev.trigger = std::move(folded);
            lowered += cnt;
        }
        for (auto& assign : ev.assignments) {
            auto [var, expr] = _event_assignment(assign);
            if (expr.empty()) continue;
            auto [folded, cnt] = fold_bounded_delays(expr, false);
            if (!cnt) continue;
            assign.math = std::move(folded);
            lowered += cnt;
        }
    }
    for (auto& [_, rxn] : model.reactions) {
        if (rxn.kinetic_law.has_value() && !rxn.kinetic_law->math.empty()) {
            auto [folded, cnt] = fold_bounded_delays(rxn.kinetic_law->math, true);
            if (cnt) {
                rxn.kinetic_law->math = std::move(folded);
                lowered += cnt;
            }
        }
        auto fold_refs = [&](std::vector<SBMLSpeciesReference>& refs) {
            for (auto& ref : refs) {
                if (ref.stoichiometry_math.empty()) continue;
                auto [folded, cnt] = fold_bounded_delays(ref.stoichiometry_math, true);
                if (!cnt) continue;
                char* endp = nullptr;
                double val = std::strtod(folded.c_str(), &endp);
                if (endp == folded.c_str() || *endp != '\0' || !std::isfinite(val)) continue;
                ref.stoichiometry = val;
                ref.stoichiometry_math.clear();
                ref.stoichiometry_set = true;
                ref.variable_stoichiometry = false;
                lowered += cnt;
            }
        };
        fold_refs(rxn.reactants);
        fold_refs(rxn.products);
    }

    for (auto& ia : model.initial_assignments) {
        if (ia.symbol.empty() || model.species.contains(ia.symbol)) continue;
        if (unwrapped_delay_ia_symbols.count(ia.symbol) > 0) continue;
        if (!contains_word_literal(ia.math, "time", false, false)) continue;
        bool in_rule = false;
        for (const auto& r : model.rules) {
            if (r.variable.has_value() && *r.variable == ia.symbol) { in_rule = true; break; }
        }
        if (in_rule) continue;
        bool in_ev = false;
        for (const auto& ev : model.events) {
            for (const auto& a : ev.assignments) {
                if (a.variable == ia.symbol) { in_ev = true; break; }
            }
            if (in_ev) break;
        }
        if (in_ev) continue;
        auto val = initial_value(ia.symbol);
        if (!val.has_value() || !std::isfinite(*val)) continue;
        ia.math = repr_double(*val);
    }

    if (!lowered) return 0;

    std::string horizon_note = horizon_bounded
        ? ("for simulation horizon t <= " + format_t_end_g(t_end) + ".")
        : "for all simulation times t >= 0.";
    _record_import_warning(
        model,
        "SBML delay calls with zero duration, bounded initial history, "
        "provable affine-state history, or a constant value over a bounded "
        "dynamic-delay interval were lowered exactly " + horizon_note,
        "delay",
        "info");

    if (!has_any_delay_call_in_model(model)) {
        std::vector<SBMLImportWarning> kept;
        for (auto& w : model.import_warnings) {
            std::string msg_l = ascii_lower(w.message);
            if (!(w.category == "mathml" && msg_l.find("delay") != std::string::npos)) {
                kept.push_back(std::move(w));
            }
        }
        model.import_warnings = std::move(kept);
    }
    return lowered;
}

void update_event_translation_warning(
    SBMLModel& model,
    int converted,
    const std::vector<std::pair<SBMLEvent, std::string>>& untranslated,
    int horizon_limited,
    std::string_view native_event_block,
    int native_event_count) {
    if (!native_event_block.empty()) {
        std::string message =
            std::to_string(native_event_count) +
            " SBML event(s) lowered to the native BNG3 event runtime";
        if (converted) {
            message += "; " + std::to_string(converted) +
                       " event(s) lowered to scheduled actions";
        }
        message += ", which detects trigger rising edges and applies the assignments "
                   "at the corresponding execution instant.";
        for (auto& w : model.import_warnings) {
            if (w.category != "event") continue;
            w.message = message;
            w.severity = "info";
            w.count = static_cast<int>(model.events.size());
        }
        return;
    }
    if (!converted && untranslated.empty()) {
        if (horizon_limited) {
            std::string message =
                std::to_string(horizon_limited) +
                " SBML event(s) are proven to make no state changes through the "
                "configured simulation horizon; no scheduled actions are required.";
            for (auto& w : model.import_warnings) {
                if (w.category != "event") continue;
                w.message = message;
                w.severity = "info";
                w.count = static_cast<int>(model.events.size());
                return;
            }
        }
        if (!model.events.empty()) {
            std::string message =
                std::to_string(model.events.size()) +
                " SBML event(s) were proven not to fire; no scheduled actions are required.";
            for (auto& w : model.import_warnings) {
                if (w.category != "event") continue;
                w.message = message;
                w.severity = "info";
                w.count = static_cast<int>(model.events.size());
                return;
            }
        }
        return;
    }
    std::string message;
    std::string severity;
    if (!untranslated.empty()) {
        message =
            std::to_string(model.events.size()) + " SBML event(s) parsed; " +
            std::to_string(converted) + " fixed-time event(s) lowered to scheduled actions, "
            "while " + std::to_string(untranslated.size()) +
            " state-dependent or non-constant event(s) remain untranslated.";
        severity = "dropped";
    } else {
        message =
            std::to_string(converted) +
            " fixed-time, constant-valued SBML event(s) lowered to scheduled BNGL actions; "
            "trigger-time semantics are represented by explicit simulation phase boundaries.";
        severity = "info";
    }
    for (auto& w : model.import_warnings) {
        if (w.category != "event") continue;
        w.message = message;
        w.severity = severity;
        w.count = static_cast<int>(model.events.size());
        return;
    }
}

} // namespace bng::atomizer
