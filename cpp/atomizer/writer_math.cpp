#include "atomizer/writer_math.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#include "atomizer/math_builtins.hpp"
#include "atomizer/mathml.hpp"

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Character & string utilities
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

bool is_plain_ascii_ident(std::string_view name) noexcept {
    if (name.empty() || !is_ident_start(name.front())) {
        return false;
    }
    for (std::size_t i = 1; i < name.size(); ++i) {
        if (!is_word_char(name[i])) {
            return false;
        }
    }
    return true;
}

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

std::string replace_dash_with_underscore(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c == '-') {
            c = '_';
        }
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

bool is_followed_by_lparen(std::string_view text, std::size_t pos) noexcept {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos < text.size() && text[pos] == '(';
}

// Match `^\s*\(\s*\)` starting at `pos`; returns end index on match, else npos.
std::size_t match_empty_parens_call(std::string_view text, std::size_t pos) noexcept {
    std::size_t p = pos;
    while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) {
        ++p;
    }
    if (p >= text.size() || text[p] != '(') {
        return std::string_view::npos;
    }
    ++p;
    while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) {
        ++p;
    }
    if (p >= text.size() || text[p] != ')') {
        return std::string_view::npos;
    }
    return p + 1;
}

std::string strip_outer_parens(std::string_view text) {
    std::string value = trim_copy(text);
    while (value.size() >= 2 && value.front() == '(' && value.back() == ')') {
        int depth = 0;
        bool encloses_all = true;
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (value[i] == '(' || value[i] == '[') {
                ++depth;
            } else if (value[i] == ')' || value[i] == ']') {
                --depth;
                if (depth == 0 && i + 1 < value.size()) {
                    encloses_all = false;
                    break;
                }
            }
        }
        if (!encloses_all || depth != 0) {
            break;
        }
        value = trim_copy(std::string_view(value).substr(1, value.size() - 2));
    }
    return value;
}

// Match regex `\b<word>\b` at `pos`..`end`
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

bool has_non_word_boundaries(std::string_view text, std::size_t start, std::size_t end) noexcept {
    bool prev_ok = (start == 0) || !is_word_char(text[start - 1]);
    bool next_ok = (end >= text.size()) || !is_word_char(text[end]);
    return prev_ok && next_ok;
}

std::string replace_word_literal(std::string_view text,
                                 std::string_view word,
                                 std::string_view replacement,
                                 bool case_insensitive = false,
                                 bool forbid_call = false,
                                 bool use_non_word_bounds = false) {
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
            bool bounds_ok = use_non_word_bounds
                ? has_non_word_boundaries(text, pos, end)
                : has_word_boundaries(text, pos, end);
            if (bounds_ok && forbid_call && is_followed_by_lparen(text, end)) {
                bounds_ok = false;
            }
            if (bounds_ok) {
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
        if (match) {
            std::size_t end = pos + word.size();
            if (has_word_boundaries(text, pos, end)) {
                if (!forbid_call || !is_followed_by_lparen(text, end)) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Replace `\b<word>\s*\(` (optionally case-insensitive) with `replacement`
std::string replace_call_prefix(std::string_view text,
                                std::string_view word,
                                std::string_view replacement,
                                bool case_insensitive = false) {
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
            if (has_word_boundaries(text, pos, end)) {
                std::size_t lp = end;
                while (lp < text.size() && std::isspace(static_cast<unsigned char>(text[lp]))) {
                    ++lp;
                }
                if (lp < text.size() && text[lp] == '(') {
                    out.append(text.substr(cursor, pos - cursor));
                    out.append(replacement);
                    pos = lp + 1;
                    cursor = lp + 1;
                    continue;
                }
            }
        }
        ++pos;
    }
    out.append(text.substr(cursor));
    return out;
}

bool contains_call_of_any(std::string_view text,
                          const std::vector<std::string_view>& names,
                          bool case_insensitive = false) noexcept {
    for (auto name : names) {
        if (name.empty() || text.size() < name.size()) continue;
        auto eq = [case_insensitive](char a, char b) noexcept {
            if (!case_insensitive) return a == b;
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        };
        for (std::size_t pos = 0; pos + name.size() <= text.size(); ++pos) {
            bool match = true;
            for (std::size_t k = 0; k < name.size(); ++k) {
                if (!eq(text[pos + k], name[k])) {
                    match = false;
                    break;
                }
            }
            if (match && has_word_boundaries(text, pos, pos + name.size()) &&
                is_followed_by_lparen(text, pos + name.size())) {
                return true;
            }
        }
    }
    return false;
}

std::vector<std::pair<std::size_t, std::size_t>> find_id_run_spans(std::string_view expression) {
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    std::size_t i = 0;
    while (i < expression.size()) {
        if (is_ident_start(expression[i])) {
            std::size_t start = i;
            ++i;
            while (i < expression.size() && is_id_run_cont(expression[i])) {
                ++i;
            }
            spans.emplace_back(start, i);
        } else {
            ++i;
        }
    }
    return spans;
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

std::vector<std::string> find_call_site_names(std::string_view expression) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expression.size()) {
        if (is_ident_start(expression[i]) && (i == 0 || !is_word_char(expression[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expression.size() && is_word_char(expression[i])) {
                ++i;
            }
            if (is_followed_by_lparen(expression, i)) {
                out.emplace_back(expression.substr(start, i - start));
            }
        } else {
            ++i;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Writer model cache (thread-local scope)
// ---------------------------------------------------------------------------

thread_local WriterModelCache* g_active_model_cache = nullptr;

WriterModelCache* active_model_cache(const SBMLModel& model) noexcept {
    if (g_active_model_cache != nullptr && g_active_model_cache->model == &model) {
        return g_active_model_cache;
    }
    return nullptr;
}

const OrderedMap<std::string, std::string>& cached_species_map(const SBMLModel& model,
                                                               OrderedMap<std::string, std::string>& local_storage,
                                                               bool* out_all_standardized = nullptr) {
    if (auto* cache = active_model_cache(model)) {
        if (!cache->species_map.has_value()) {
            OrderedMap<std::string, std::string> smap;
            bool all_std = true;
            for (const auto& [species_id, _] : model.species) {
                smap.insert_or_assign(species_id, species_id);
                std::string std_id = standardize_name(species_id);
                if (std_id != species_id) {
                    all_std = false;
                    smap.insert_or_assign(std::move(std_id), species_id);
                }
            }
            cache->species_map = std::move(smap);
            cache->species_map_all_standardized = all_std;
        }
        if (out_all_standardized) *out_all_standardized = cache->species_map_all_standardized;
        return *cache->species_map;
    }
    bool all_std = true;
    for (const auto& [species_id, _] : model.species) {
        local_storage.insert_or_assign(species_id, species_id);
        std::string std_id = standardize_name(species_id);
        if (std_id != species_id) {
            all_std = false;
            local_storage.insert_or_assign(std::move(std_id), species_id);
        }
    }
    if (out_all_standardized) *out_all_standardized = all_std;
    return local_storage;
}

const std::set<std::string>& cached_event_parameter_targets(
    const SBMLModel& model,
    std::set<std::string>& local_storage) {
    if (auto* cache = active_model_cache(model)) {
        if (!cache->event_parameter_targets.has_value()) {
            std::set<std::string> targets;
            for (const auto& event : model.events) {
                for (const auto& assign : event.assignments) {
                    if (!assign.variable.empty() && model.parameters.contains(assign.variable)) {
                        targets.insert(standardize_name(assign.variable));
                    }
                }
            }
            cache->event_parameter_targets = std::move(targets);
        }
        return *cache->event_parameter_targets;
    }
    for (const auto& event : model.events) {
        for (const auto& assign : event.assignments) {
            if (!assign.variable.empty() && model.parameters.contains(assign.variable)) {
                local_storage.insert(standardize_name(assign.variable));
            }
        }
    }
    return local_storage;
}

std::set<std::string> get_event_parameter_targets(const SBMLModel& model) {
    std::set<std::string> local;
    return cached_event_parameter_targets(model, local);
}

const std::vector<std::string>& cached_compartment_ids(
    const SBMLModel& model,
    std::vector<std::string>& local_storage) {
    if (auto* cache = active_model_cache(model)) {
        if (!cache->compartment_ids.has_value()) {
            std::vector<std::string> ids;
            ids.reserve(model.compartments.size());
            for (const auto& [cid, _] : model.compartments) {
                ids.push_back(cid);
            }
            cache->compartment_ids = std::move(ids);
        }
        return *cache->compartment_ids;
    }
    local_storage.reserve(model.compartments.size());
    for (const auto& [cid, _] : model.compartments) {
        local_storage.push_back(cid);
    }
    return local_storage;
}

std::vector<std::string> get_compartment_ids(const SBMLModel& model) {
    std::vector<std::string> local;
    return cached_compartment_ids(model, local);
}

// ---------------------------------------------------------------------------
// Config / env helpers
// ---------------------------------------------------------------------------

std::string resolve_missing_kinetic_rate_fallback() {
    const char* env = std::getenv("BNGL_MISSING_KINETIC_RATE");
    if (env != nullptr) {
        std::string val = trim_copy(env);
        if (!val.empty()) {
            return val;
        }
    }
    return "0";
}

bool enable_mass_action_check() {
    const char* env = std::getenv("BNGL_ENABLE_MASS_ACTION_CHECK");
    if (env != nullptr && trim_copy(env) == "0") {
        return false;
    }
    return true;
}

std::size_t mass_action_skip_min_reactions() {
    const char* env = std::getenv("BNGL_SKIP_MASS_ACTION_MIN_REACTIONS");
    if (env != nullptr) {
        char* endptr = nullptr;
        long v = std::strtol(env, &endptr, 10);
        if (endptr != env && *endptr == '\0' && v >= 0) {
            return static_cast<std::size_t>(v);
        }
    }
    return 500;
}

std::size_t mass_action_skip_expr_len() {
    const char* env = std::getenv("BNGL_SKIP_MASS_ACTION_EXPR_LEN");
    if (env != nullptr) {
        char* endptr = nullptr;
        long v = std::strtol(env, &endptr, 10);
        if (endptr != env && *endptr == '\0' && v >= 0) {
            return static_cast<std::size_t>(v);
        }
    }
    return 2000;
}

// ---------------------------------------------------------------------------
// Declared ID spans, nested function replacement, substitution
// ---------------------------------------------------------------------------

std::vector<std::pair<std::pair<std::size_t, std::size_t>, std::string>> declared_id_spans(
    std::string_view expression, const std::set<std::string>& names) {
    if (names.empty() || expression.empty()) {
        return {};
    }
    auto spans = find_id_run_spans(expression);
    if (spans.empty()) {
        return {};
    }
    std::optional<std::unordered_map<std::string, std::string>> by_standard;
    std::vector<std::pair<std::pair<std::size_t, std::size_t>, std::string>> matched;
    for (const auto& sp : spans) {
        std::string run(expression.substr(sp.first, sp.second - sp.first));
        if (names.count(run) > 0) {
            matched.emplace_back(sp, std::move(run));
            continue;
        }
        if (!by_standard.has_value()) {
            by_standard.emplace();
            for (const auto& name : names) {
                if (!name.empty()) {
                    by_standard->emplace(standardize_name(name), name);
                }
            }
        }
        auto it = by_standard->find(run);
        if (it != by_standard->end()) {
            matched.emplace_back(sp, it->second);
        }
    }
    return matched;
}

template <typename Replacer>
std::string replace_nested_function(std::string_view expression,
                                    std::string_view function,
                                    Replacer&& replacer) {
    std::string result(expression);
    if (function.empty() || result.find(function) == std::string::npos) {
        return result;
    }
    std::size_t search_index = 0;
    int guard = 0;
    while (guard < 10000 && search_index < result.size()) {
        std::size_t match_start = std::string::npos;
        std::size_t lparen = std::string::npos;
        std::size_t pos = search_index;
        while ((pos = result.find(function, pos)) != std::string::npos) {
            std::size_t after = pos + function.size();
            if (has_word_boundaries(result, pos, after)) {
                std::size_t lp = after;
                while (lp < result.size() &&
                       std::isspace(static_cast<unsigned char>(result[lp]))) {
                    ++lp;
                }
                if (lp < result.size() && result[lp] == '(') {
                    match_start = pos;
                    lparen = lp;
                    break;
                }
            }
            pos += 1;
        }
        if (match_start == std::string::npos) {
            break;
        }
        int depth = 1;
        std::size_t close = lparen + 1;
        while (close < result.size() && depth > 0) {
            if (result[close] == '(') {
                ++depth;
            } else if (result[close] == ')') {
                --depth;
            }
            ++close;
        }
        if (depth != 0) {
            break;
        }
        std::string_view inner =
            std::string_view(result).substr(lparen + 1, close - lparen - 2);
        std::string replacement = replacer(split_arguments(inner));
        std::string_view original =
            std::string_view(result).substr(match_start, close - match_start);
        if (replacement == original) {
            search_index = close;
        } else {
            result.replace(match_start, close - match_start, replacement);
            search_index = match_start;
        }
        ++guard;
    }
    return result;
}

std::string relation_expression(const std::vector<std::string>& args, std::string_view op) {
    if (args.empty()) {
        return "0";
    }
    if (args.size() == 1) {
        return args[0];
    }
    if (args.size() == 2) {
        return "(" + args[0] + " " + std::string(op) + " " + args[1] + ")";
    }
    std::string out = "(";
    for (std::size_t i = 0; i + 1 < args.size(); ++i) {
        if (i > 0) {
            out += " && ";
        }
        out += "(" + args[i] + " " + std::string(op) + " " + args[i + 1] + ")";
    }
    out.push_back(')');
    return out;
}

std::string piecewise_expression(const std::vector<std::string>& args) {
    if (args.empty()) {
        return "piecewise_undefined()";
    }
    if (args.size() == 1) {
        return args[0];
    }
    if (args.size() == 2) {
        return "if(" + args[1] + ", " + args[0] + ", piecewise_undefined())";
    }
    bool odd = (args.size() % 2) == 1;
    std::string result = odd ? args.back() : "piecewise_undefined()";
    std::ptrdiff_t start = odd ? static_cast<std::ptrdiff_t>(args.size()) - 3
                               : static_cast<std::ptrdiff_t>(args.size()) - 2;
    for (std::ptrdiff_t idx = start; idx >= 0; idx -= 2) {
        result = "if(" + args[static_cast<std::size_t>(idx + 1)] + ", " +
                 args[static_cast<std::size_t>(idx)] + ", " + result + ")";
    }
    return result;
}

std::string substitute_formal_arguments_single_pass(
    std::string_view body,
    const std::vector<std::string>& formals,
    const std::vector<std::string>& actuals) {
    std::unordered_map<std::string, std::string> mapping;
    std::vector<std::string> names;
    for (std::size_t i = 0; i < formals.size() && i < actuals.size(); ++i) {
        if (formals[i].empty()) continue;
        if (mapping.emplace(formals[i], actuals[i]).second) {
            names.push_back(formals[i]);
        }
    }
    if (mapping.empty()) {
        return std::string(body);
    }
    std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return a < b;
    });

    std::string out;
    out.reserve(body.size() + 16);
    std::size_t i = 0;
    while (i < body.size()) {
        bool matched = false;
        for (const auto& name : names) {
            if (i + name.size() <= body.size() &&
                body.compare(i, name.size(), name) == 0) {
                std::size_t end = i + name.size();
                if (has_word_boundaries(body, i, end) &&
                    !is_followed_by_lparen(body, end)) {
                    out.push_back('(');
                    out.append(mapping.at(name));
                    out.push_back(')');
                    i = end;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            out.push_back(body[i]);
            ++i;
        }
    }
    return out;
}

enum class SuffixMode {
    None,
    NotCall,        // (?!\s*\()
    EmptyCallOrVar  // (?:\s*\(\s*\)|(?!\s*\())
};

std::string substitute_id_map(
    std::string_view expression,
    const std::unordered_map<std::string, std::string>& mapping,
    SuffixMode suffix_mode) {
    if (mapping.empty() || expression.empty()) {
        return std::string(expression);
    }
    bool all_plain = true;
    for (const auto& [k, _] : mapping) {
        if (!is_plain_ascii_ident(k)) {
            all_plain = false;
            break;
        }
    }
    if (all_plain) {
        std::string out;
        out.reserve(expression.size() + 16);
        std::size_t i = 0;
        while (i < expression.size()) {
            if (is_ident_start(expression[i]) &&
                (i == 0 || !is_word_char(expression[i - 1]))) {
                std::size_t start = i;
                ++i;
                while (i < expression.size() && is_word_char(expression[i])) {
                    ++i;
                }
                std::string token(expression.substr(start, i - start));
                auto it = mapping.find(token);
                if (it != mapping.end()) {
                    if (suffix_mode == SuffixMode::None) {
                        out.append(it->second);
                        continue;
                    }
                    if (suffix_mode == SuffixMode::NotCall) {
                        if (!is_followed_by_lparen(expression, i)) {
                            out.append(it->second);
                            continue;
                        }
                    } else {
                        std::size_t empty_end = match_empty_parens_call(expression, i);
                        if (empty_end != std::string_view::npos) {
                            out.append(it->second);
                            i = empty_end;
                            continue;
                        }
                        if (!is_followed_by_lparen(expression, i)) {
                            out.append(it->second);
                            continue;
                        }
                    }
                }
                out.append(token);
            } else {
                out.push_back(expression[i]);
                ++i;
            }
        }
        return out;
    }

    std::vector<std::string> present_keys;
    for (const auto& [k, _] : mapping) {
        if (!k.empty() && expression.find(k) != std::string_view::npos) {
            present_keys.push_back(k);
        }
    }
    if (present_keys.empty()) {
        return std::string(expression);
    }
    std::sort(present_keys.begin(), present_keys.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });

    std::string out;
    out.reserve(expression.size() + 16);
    std::size_t i = 0;
    while (i < expression.size()) {
        bool matched = false;
        for (const auto& key : present_keys) {
            if (i + key.size() <= expression.size() &&
                expression.compare(i, key.size(), key) == 0) {
                std::size_t end = i + key.size();
                if (has_word_boundaries(expression, i, end)) {
                    if (suffix_mode == SuffixMode::None) {
                        out.append(mapping.at(key));
                        i = end;
                        matched = true;
                        break;
                    }
                    if (suffix_mode == SuffixMode::NotCall) {
                        if (!is_followed_by_lparen(expression, end)) {
                            out.append(mapping.at(key));
                            i = end;
                            matched = true;
                            break;
                        }
                    } else {
                        std::size_t empty_end = match_empty_parens_call(expression, end);
                        if (empty_end != std::string_view::npos) {
                            out.append(mapping.at(key));
                            i = empty_end;
                            matched = true;
                            break;
                        }
                        if (!is_followed_by_lparen(expression, end)) {
                            out.append(mapping.at(key));
                            i = end;
                            matched = true;
                            break;
                        }
                    }
                }
            }
        }
        if (!matched) {
            out.push_back(expression[i]);
            ++i;
        }
    }
    return out;
}

FunctionDefinitionLookup
build_function_definition_lookup(
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions,
    bool include_names) {
    FunctionDefinitionLookup lookup;
    lookup.entries.reserve(function_definitions.size() * (include_names ? 2 : 1));
    for (const auto& [fid, def] : function_definitions) {
        if (include_names) {
            std::string name = def.name.empty() ? fid : def.name;
            auto entry = std::make_pair(def.arguments, def.math);
            lookup.entries.try_emplace(name, entry);
            if (fid != name) {
                lookup.entries.try_emplace(fid, std::move(entry));
            }
        } else {
            lookup.entries.insert_or_assign(fid, std::make_pair(def.arguments, def.math));
        }
    }
    for (const auto& [k, _] : lookup.entries) {
        if (!is_plain_ascii_ident(k)) {
            lookup.all_plain = false;
            break;
        }
    }
    if (!lookup.all_plain) {
        lookup.ordered_keys.reserve(lookup.entries.size());
        for (const auto& [k, _] : lookup.entries) {
            lookup.ordered_keys.push_back(k);
        }
        std::sort(lookup.ordered_keys.begin(), lookup.ordered_keys.end(),
                  [](const std::string& a, const std::string& b) {
                      if (a.size() != b.size()) return a.size() > b.size();
                      return a < b;
                  });
    }
    return lookup;
}

const FunctionDefinitionLookup& cached_function_definition_lookup(
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions,
    bool include_names,
    FunctionDefinitionLookup& local_storage) {
    if (g_active_model_cache != nullptr && g_active_model_cache->model != nullptr &&
        &g_active_model_cache->model->function_definitions == &function_definitions) {
        auto& slot = include_names ? g_active_model_cache->fn_lookup_with_names
                                   : g_active_model_cache->fn_lookup_ids_only;
        if (!slot.has_value()) {
            slot = build_function_definition_lookup(function_definitions, include_names);
        }
        return *slot;
    }
    local_storage = build_function_definition_lookup(function_definitions, include_names);
    return local_storage;
}

std::string expand_calls_with_lookup(
    std::string_view expression,
    const FunctionDefinitionLookup& lookup,
    bool strict_arity,
    int max_passes = 20) {
    std::string result(expression);
    if (lookup.entries.empty() || result.find('(') == std::string::npos) {
        return result;
    }

    const bool all_plain = lookup.all_plain;
    const auto& ordered_keys = lookup.ordered_keys;

    for (int pass = 0; pass < max_passes; ++pass) {
        std::string next_result;
        next_result.reserve(result.size());
        std::size_t cursor = 0;
        std::size_t search_pos = 0;
        bool changed = false;

        while (search_pos < result.size()) {
            std::size_t match_start = std::string::npos;
            std::size_t lparen = std::string::npos;
            std::string call_name;

            if (all_plain) {
                std::size_t pos = search_pos;
                while (pos < result.size()) {
                    if (is_ident_start(result[pos]) &&
                        (pos == 0 || !is_word_char(result[pos - 1]))) {
                        std::size_t end = pos + 1;
                        while (end < result.size() && is_word_char(result[end])) {
                            ++end;
                        }
                        std::size_t lp = end;
                        while (lp < result.size() &&
                               std::isspace(static_cast<unsigned char>(result[lp]))) {
                            ++lp;
                        }
                        if (lp < result.size() && result[lp] == '(') {
                            match_start = pos;
                            lparen = lp;
                            call_name = result.substr(pos, end - pos);
                            break;
                        }
                        pos = end;
                    } else {
                        ++pos;
                    }
                }
            } else {
                std::size_t pos = search_pos;
                while (pos < result.size()) {
                    bool hit = false;
                    for (const auto& key : ordered_keys) {
                        if (pos + key.size() <= result.size() &&
                            result.compare(pos, key.size(), key) == 0) {
                            std::size_t end = pos + key.size();
                            if (has_word_boundaries(result, pos, end)) {
                                std::size_t lp = end;
                                while (lp < result.size() &&
                                       std::isspace(static_cast<unsigned char>(result[lp]))) {
                                    ++lp;
                                }
                                if (lp < result.size() && result[lp] == '(') {
                                    match_start = pos;
                                    lparen = lp;
                                    call_name = key;
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (hit) break;
                    ++pos;
                }
            }

            if (match_start == std::string::npos) {
                break;
            }
            auto entry_it = lookup.entries.find(call_name);
            if (entry_it == lookup.entries.end()) {
                search_pos = lparen + 1;
                continue;
            }

            int depth = 1;
            std::size_t close = lparen + 1;
            while (close < result.size() && depth > 0) {
                if (result[close] == '(') ++depth;
                else if (result[close] == ')') --depth;
                ++close;
            }
            if (depth != 0) {
                break;
            }

            std::string_view inner =
                std::string_view(result).substr(lparen + 1, close - lparen - 2);
            std::vector<std::string> args = split_arguments(inner);
            const auto& [arguments, body] = entry_it->second;
            std::string replacement;
            std::string original = result.substr(match_start, close - match_start);

            if (strict_arity) {
                if (arguments.empty() && args.size() == 1 && args[0].empty()) {
                    replacement = "(" + body + ")";
                } else if (args.size() == 1 && args[0].empty() && !arguments.empty()) {
                    replacement = original;
                } else if (args.size() != arguments.size()) {
                    replacement = original;
                } else {
                    std::string expanded =
                        substitute_formal_arguments_single_pass(body, arguments, args);
                    replacement = "(" + expanded + ")";
                }
            } else {
                std::vector<std::string> actuals;
                actuals.reserve(args.size());
                for (const auto& a : args) actuals.push_back(trim_copy(a));
                std::vector<std::string> formals;
                formals.reserve(arguments.size());
                for (const auto& f : arguments) formals.push_back(trim_copy(f));
                std::string expanded = formals.empty()
                    ? body
                    : substitute_formal_arguments_single_pass(body, formals, actuals);
                replacement = "(" + expanded + ")";
            }

            if (replacement == original) {
                search_pos = close;
                continue;
            }
            next_result.append(result, cursor, match_start - cursor);
            next_result.append(replacement);
            cursor = close;
            search_pos = close;
            changed = true;
        }

        if (!changed) {
            break;
        }
        next_result.append(result, cursor, result.size() - cursor);
        result = std::move(next_result);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Reaction species rendering
// ---------------------------------------------------------------------------

std::string print_reaction_species(
    const std::tuple<std::string, double, std::string>& chemical,
    std::string_view tag,
    const OrderedMap<std::string, Species>& translator) {
    const auto& [species, stoichiometry, _compartment] = chemical;
    (void)_compartment;
    std::string rendered;
    auto it = translator.find(species);
    if (it == translator.end()) {
        rendered = species + std::string(tag);
    } else {
        Species pattern = it->second.copy();
        pattern.add_compartment(tag);
        pattern.renumber_bonds();
        rendered = pattern.to_string();
    }
    if (std::isfinite(stoichiometry) && std::trunc(stoichiometry) == stoichiometry &&
        stoichiometry >= 0.0) {
        long long count = static_cast<long long>(stoichiometry);
        if (count == 0) {
            return "";
        }
        std::string out;
        for (long long i = 0; i < count; ++i) {
            if (i > 0) {
                out += " + ";
            }
            out += rendered;
        }
        return out;
    }
    return rendered;
}

std::string molecule_pattern(const Molecule& molecule) {
    std::string value = replace_dash_with_underscore(molecule.to_string(true));
    if (value.find('(') == std::string::npos) {
        value += "()";
    }
    return value;
}

long long factorial_int(int n) noexcept {
    if (n <= 1) return 1;
    long long res = 1;
    for (int i = 2; i <= n; ++i) {
        if (res > std::numeric_limits<long long>::max() / i) {
            return res;
        }
        res *= i;
    }
    return res;
}

long long pow_int_ll(long long base, int exp) noexcept {
    if (exp <= 0 || base == 1) return 1;
    long long res = 1;
    for (int i = 0; i < exp; ++i) {
        if (res > std::numeric_limits<long long>::max() / std::max(1LL, base)) {
            return res;
        }
        res *= base;
    }
    return res;
}

// ---------------------------------------------------------------------------
// _amt collision names
// ---------------------------------------------------------------------------

template <typename Range>
void collect_amt_suffixes(const Range& items, std::set<std::string>& out) {
    for (const auto& item : items) {
        std::string std = standardize_name(item);
        if (std.size() >= 4 && std.compare(std.size() - 4, 4, "_amt") == 0) {
            out.insert(std);
        }
    }
}

std::set<std::string> amt_collision_names(
    const std::set<std::string>* reserved_amt_names,
    const OrderedMap<std::string, std::string>* sbml_to_bngl_id,
    const std::vector<std::string>* parameter_names,
    const std::vector<std::string>* compartments,
    const std::set<std::string>* assignment_rule_variables,
    const std::set<std::string>* rate_rule_variables) {
    std::set<std::string> names;
    if (reserved_amt_names) {
        for (const auto& item : *reserved_amt_names) {
            if (item.size() >= 4 && item.compare(item.size() - 4, 4, "_amt") == 0) {
                names.insert(item);
            }
        }
    }
    if (sbml_to_bngl_id) {
        for (const auto& [k, _] : *sbml_to_bngl_id) {
            std::string std = standardize_name(k);
            if (std.size() >= 4 && std.compare(std.size() - 4, 4, "_amt") == 0) {
                names.insert(std);
            }
        }
    }
    if (parameter_names) {
        collect_amt_suffixes(*parameter_names, names);
    }
    if (compartments) {
        collect_amt_suffixes(*compartments, names);
    }
    if (assignment_rule_variables) {
        collect_amt_suffixes(*assignment_rule_variables, names);
    }
    if (rate_rule_variables) {
        collect_amt_suffixes(*rate_rule_variables, names);
    }
    return names;
}

// ---------------------------------------------------------------------------
// Reversible rate splitting helpers
// ---------------------------------------------------------------------------

std::vector<std::string> extract_top_level_additive_terms(std::string_view expression) {
    auto id_runs_spans = find_id_run_spans(expression);
    auto is_id_hyphen = [&](std::size_t index) noexcept -> bool {
        if (index + 1 < expression.size() && expression[index + 1] == '>') {
            return true;
        }
        for (const auto& sp : id_runs_spans) {
            if (sp.first < index && index < sp.second) {
                return true;
            }
        }
        return false;
    };

    std::vector<std::string> terms;
    int depth = 0;
    std::size_t current_start = 0;
    for (std::size_t index = 0; index < expression.size(); ++index) {
        char ch = expression[index];
        if (ch == '(' || ch == '[') {
            ++depth;
        } else if (ch == ')' || ch == ']') {
            --depth;
        } else if (depth == 0 && (ch == '+' || ch == '-') && index > 0 &&
                   std::string_view("eE*/^([").find(expression[index - 1]) == std::string_view::npos &&
                   !is_id_hyphen(index)) {
            std::string term = trim_copy(expression.substr(current_start, index - current_start));
            if (!term.empty()) {
                terms.push_back(std::move(term));
            }
            current_start = index;
        }
    }
    std::string last = trim_copy(expression.substr(current_start));
    if (!last.empty()) {
        terms.push_back(std::move(last));
    }
    return terms;
}

bool is_simple_ident_or_number(std::string_view s) noexcept {
    if (s.empty()) return false;
    if (is_plain_ascii_ident(s)) return true;
    // Match `[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?`
    std::size_t i = 0;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return i == s.size();
}

// ---------------------------------------------------------------------------
// MathExpr AST evaluation helpers (_evaluate_arithmetic & _safe_numeric_expression)
// ---------------------------------------------------------------------------

struct EvalResult {
    bool is_bool = false;
    bool bool_val = false;
    double num_val = 0.0;

    bool truthy() const noexcept {
        return is_bool ? bool_val : (num_val != 0.0);
    }
    double as_double() const {
        if (is_bool) return bool_val ? 1.0 : 0.0;
        return num_val;
    }
};

std::optional<double> eval_arithmetic_node(const MathExprPtr& node, bool reject_bool_top = true) {
    if (!node) return std::nullopt;
    std::function<EvalResult(const MathExprPtr&)> eval = [&](const MathExprPtr& cur) -> EvalResult {
        return std::visit([&](const auto& n) -> EvalResult {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return EvalResult{false, false, n.value};
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                if (n.op == UnaryOpKind::Plus) {
                    auto v = eval(n.operand);
                    if (v.is_bool) return EvalResult{false, false, v.as_double()};
                    return v;
                }
                if (n.op == UnaryOpKind::Minus) {
                    auto v = eval(n.operand);
                    return EvalResult{false, false, -v.as_double()};
                }
                throw std::runtime_error("unsupported unary op");
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                double l = eval(n.left).as_double();
                double r = eval(n.right).as_double();
                switch (n.op) {
                    case BinOpKind::Add: return EvalResult{false, false, l + r};
                    case BinOpKind::Sub: return EvalResult{false, false, l - r};
                    case BinOpKind::Mul: return EvalResult{false, false, l * r};
                    case BinOpKind::Div:
                        if (r == 0.0) throw std::runtime_error("division by zero");
                        return EvalResult{false, false, l / r};
                    case BinOpKind::Pow:
                        if (l < 0.0 && std::floor(r) != r) {
                            throw std::runtime_error("complex power");
                        }
                        if (l == 0.0 && r < 0.0) {
                            throw std::runtime_error("zero negative power");
                        }
                        return EvalResult{false, false, std::pow(l, r)};
                    default:
                        throw std::runtime_error("unsupported binop");
                }
            } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
                if (n.values.empty()) throw std::runtime_error("empty boolop");
                EvalResult res = eval(n.values[0]);
                for (std::size_t i = 1; i < n.values.size(); ++i) {
                    if (n.op == BoolOpKind::And && !res.truthy()) return res;
                    if (n.op == BoolOpKind::Or && res.truthy()) return res;
                    res = eval(n.values[i]);
                }
                return res;
            } else if constexpr (std::is_same_v<T, CompareExpr>) {
                EvalResult left = eval(n.operands[0]);
                double l = left.as_double();
                for (std::size_t i = 0; i < n.ops.size(); ++i) {
                    double r = eval(n.operands[i + 1]).as_double();
                    bool ok = false;
                    switch (n.ops[i]) {
                        case CmpOpKind::Eq: ok = (l == r); break;
                        case CmpOpKind::Ne: ok = (l != r); break;
                        case CmpOpKind::Lt: ok = (l < r); break;
                        case CmpOpKind::Le: ok = (l <= r); break;
                        case CmpOpKind::Gt: ok = (l > r); break;
                        case CmpOpKind::Ge: ok = (l >= r); break;
                    }
                    if (!ok) return EvalResult{true, false, 0.0};
                    l = r;
                }
                return EvalResult{true, true, 1.0};
            } else if constexpr (std::is_same_v<T, CallExpr>) {
                if ((n.func == "if" || n.func == "if_") && n.args.size() == 3) {
                    EvalResult cond = eval(n.args[0]);
                    return eval(cond.truthy() ? n.args[1] : n.args[2]);
                }
                throw std::runtime_error("unsupported function");
            } else if constexpr (std::is_same_v<T, IfExpr>) {
                EvalResult cond = eval(n.test);
                return eval(cond.truthy() ? n.body : n.orelse);
            } else {
                throw std::runtime_error("unsupported expression");
            }
        }, cur->node);
    };

    try {
        EvalResult res = eval(node);
        if (reject_bool_top && res.is_bool) {
            return std::nullopt;
        }
        double val = res.as_double();
        return std::isfinite(val) ? std::optional<double>(val) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

double sbml_rint(double x) {
    if (!std::isfinite(x)) return x;
    double fl = std::floor(x);
    return (x - fl >= 0.5) ? (fl + 1.0) : fl;
}

std::optional<double> eval_safe_numeric_node(
    const MathExprPtr& node,
    const std::unordered_map<std::string, double>& variables) {
    if (!node) return std::nullopt;

    std::function<double(const MathExprPtr&)> eval = [&](const MathExprPtr& cur) -> double {
        return std::visit([&](const auto& n) -> double {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return n.value;
            } else if constexpr (std::is_same_v<T, SymbolExpr>) {
                auto it = variables.find(n.name);
                if (it != variables.end()) {
                    return it->second;
                }
                std::string low = ascii_lower(n.name);
                if (low == "true") return 1.0;
                if (low == "false") return 0.0;
                throw std::runtime_error(n.name);
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                double operand = eval(n.operand);
                switch (n.op) {
                    case UnaryOpKind::Plus: return operand;
                    case UnaryOpKind::Minus: return -operand;
                    case UnaryOpKind::Not: return (operand == 0.0) ? 1.0 : 0.0;
                }
                throw std::runtime_error("unsupported unary");
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                double left = eval(n.left);
                double right = eval(n.right);
                switch (n.op) {
                    case BinOpKind::Add: return left + right;
                    case BinOpKind::Sub: return left - right;
                    case BinOpKind::Mul: return left * right;
                    case BinOpKind::Div:
                        if (right == 0.0) throw std::runtime_error("div by zero");
                        return left / right;
                    case BinOpKind::Mod:
                        if (right == 0.0) throw std::runtime_error("mod by zero");
                        return std::fmod(left, right);
                    case BinOpKind::Pow:
                        if (left < 0.0 && std::floor(right) != right) {
                            throw std::runtime_error("complex power");
                        }
                        if (left == 0.0 && right < 0.0) {
                            throw std::runtime_error("zero neg power");
                        }
                        return std::pow(left, right);
                }
                throw std::runtime_error("unsupported binop");
            } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
                if (n.op == BoolOpKind::And) {
                    for (const auto& v : n.values) {
                        if (eval(v) == 0.0) return 0.0;
                    }
                    return 1.0;
                }
                for (const auto& v : n.values) {
                    if (eval(v) != 0.0) return 1.0;
                }
                return 0.0;
            } else if constexpr (std::is_same_v<T, CompareExpr>) {
                double left = eval(n.operands[0]);
                for (std::size_t i = 0; i < n.ops.size(); ++i) {
                    double right = eval(n.operands[i + 1]);
                    bool passed = false;
                    switch (n.ops[i]) {
                        case CmpOpKind::Gt: passed = left > right; break;
                        case CmpOpKind::Ge: passed = left >= right; break;
                        case CmpOpKind::Lt: passed = left < right; break;
                        case CmpOpKind::Le: passed = left <= right; break;
                        case CmpOpKind::Eq: passed = left == right; break;
                        case CmpOpKind::Ne: passed = left != right; break;
                    }
                    if (!passed) return 0.0;
                    left = right;
                }
                return 1.0;
            } else if constexpr (std::is_same_v<T, IfExpr>) {
                return (eval(n.test) != 0.0) ? eval(n.body) : eval(n.orelse);
            } else {
                // CallExpr
                const std::string& fname = n.func;
                if (fname == "time") {
                    if (!n.args.empty()) throw std::runtime_error("time arguments");
                    return 0.0;
                }
                if (fname == "if" || fname == "if_") {
                    if (n.args.size() != 3) throw std::runtime_error("if arguments");
                    return (eval(n.args[0]) != 0.0) ? eval(n.args[1]) : eval(n.args[2]);
                }
                std::vector<double> vals;
                vals.reserve(n.args.size());
                for (const auto& a : n.args) {
                    vals.push_back(eval(a));
                }
                if (fname == "abs" && vals.size() == 1) return std::abs(vals[0]);
                if (fname == "acos" && vals.size() == 1) {
                    if (vals[0] < -1.0 || vals[0] > 1.0) throw std::runtime_error("acos domain");
                    return std::acos(vals[0]);
                }
                if (fname == "asin" && vals.size() == 1) {
                    if (vals[0] < -1.0 || vals[0] > 1.0) throw std::runtime_error("asin domain");
                    return std::asin(vals[0]);
                }
                if (fname == "atan" && vals.size() == 1) return std::atan(vals[0]);
                if (fname == "ceil" && vals.size() == 1) return std::ceil(vals[0]);
                if (fname == "cos" && vals.size() == 1) return std::cos(vals[0]);
                if (fname == "cosh" && vals.size() == 1) return std::cosh(vals[0]);
                if (fname == "exp" && vals.size() == 1) return std::exp(vals[0]);
                if (fname == "floor" && vals.size() == 1) return std::floor(vals[0]);
                if (fname == "ln" && vals.size() == 1) {
                    if (vals[0] <= 0.0) throw std::runtime_error("ln domain");
                    return std::log(vals[0]);
                }
                if ((fname == "log" || fname == "log10") && vals.size() == 1) {
                    if (vals[0] <= 0.0) throw std::runtime_error("log10 domain");
                    return std::log10(vals[0]);
                }
                if (fname == "max" && !vals.empty()) {
                    return *std::max_element(vals.begin(), vals.end());
                }
                if (fname == "min" && !vals.empty()) {
                    return *std::min_element(vals.begin(), vals.end());
                }
                if (fname == "pow" && vals.size() == 2) {
                    if (vals[0] < 0.0 && std::floor(vals[1]) != vals[1]) {
                        throw std::runtime_error("pow domain");
                    }
                    if (vals[0] == 0.0 && vals[1] < 0.0) {
                        throw std::runtime_error("pow zero");
                    }
                    return std::pow(vals[0], vals[1]);
                }
                if ((fname == "quotient" || fname == "rem") && vals.size() == 2) {
                    auto out = evaluate_math_builtin(fname, vals);
                    if (!out.has_value()) throw std::runtime_error(fname);
                    return *out;
                }
                if (fname == "rint" && vals.size() == 1) return sbml_rint(vals[0]);
                if (fname == "sin" && vals.size() == 1) return std::sin(vals[0]);
                if (fname == "sinh" && vals.size() == 1) return std::sinh(vals[0]);
                if (fname == "sqrt" && vals.size() == 1) {
                    if (vals[0] < 0.0) throw std::runtime_error("sqrt domain");
                    return std::sqrt(vals[0]);
                }
                if (fname == "tan" && vals.size() == 1) return std::tan(vals[0]);
                if (fname == "tanh" && vals.size() == 1) return std::tanh(vals[0]);
                throw std::runtime_error(fname);
            }
        }, cur->node);
    };

    try {
        double result = eval(node);
        return std::isfinite(result) ? std::optional<double>(result) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

// ---------------------------------------------------------------------------
// Polynomial AST helpers
// ---------------------------------------------------------------------------

bool ast_is_number(const MathExprPtr& node) noexcept {
    return node && std::holds_alternative<NumberExpr>(node->node);
}

bool ast_is_const(const MathExprPtr& node, double target) noexcept {
    if (!ast_is_number(node)) return false;
    return std::get<NumberExpr>(node->node).value == target;
}

MathExprPtr ast_num(double value) {
    if (std::isfinite(value) && std::trunc(value) == value && std::abs(value) < 1e15) {
        if (value == 0.0) {
            return make_number(0.0, "0", true);
        }
        return make_number(value, std::to_string(static_cast<long long>(value)), true);
    }
    return make_number(value, format_number(value), false);
}

MathExprPtr ast_neg(const MathExprPtr& node) {
    if (ast_is_number(node)) {
        double v = std::get<NumberExpr>(node->node).value;
        return ast_num(-v);
    }
    if (node && std::holds_alternative<UnaryOpExpr>(node->node)) {
        const auto& u = std::get<UnaryOpExpr>(node->node);
        if (u.op == UnaryOpKind::Minus) {
            return u.operand;
        }
    }
    return make_unary(UnaryOpKind::Minus, node);
}

MathExprPtr ast_add(const MathExprPtr& left, const MathExprPtr& right) {
    if (ast_is_const(left, 0.0)) return right;
    if (ast_is_const(right, 0.0)) return left;
    if (ast_is_number(left) && ast_is_number(right)) {
        return ast_num(std::get<NumberExpr>(left->node).value +
                       std::get<NumberExpr>(right->node).value);
    }
    if (right && std::holds_alternative<UnaryOpExpr>(right->node)) {
        const auto& u = std::get<UnaryOpExpr>(right->node);
        if (u.op == UnaryOpKind::Minus) {
            return make_binop(BinOpKind::Sub, left, u.operand);
        }
    }
    return make_binop(BinOpKind::Add, left, right);
}

MathExprPtr ast_mul(const MathExprPtr& left, const MathExprPtr& right) {
    if (ast_is_const(left, 0.0) || ast_is_const(right, 0.0)) {
        return make_number(0.0, "0", true);
    }
    if (ast_is_const(left, 1.0)) return right;
    if (ast_is_const(right, 1.0)) return left;
    if (ast_is_const(left, -1.0)) return ast_neg(right);
    if (ast_is_const(right, -1.0)) return ast_neg(left);
    if (ast_is_number(left) && ast_is_number(right)) {
        return ast_num(std::get<NumberExpr>(left->node).value *
                       std::get<NumberExpr>(right->node).value);
    }
    return make_binop(BinOpKind::Mul, left, right);
}

MathExprPtr ast_div(const MathExprPtr& left, const MathExprPtr& right) {
    if (ast_is_const(left, 0.0)) return make_number(0.0, "0", true);
    if (ast_is_const(right, 1.0)) return left;
    if (ast_is_const(right, -1.0)) return ast_neg(left);
    return make_binop(BinOpKind::Div, left, right);
}

MathExprPtr ast_pow(const MathExprPtr& base, const MathExprPtr& exp) {
    if (ast_is_const(exp, 1.0)) return base;
    if (ast_is_const(exp, 0.0)) return make_number(1.0, "1", true);
    MathExprPtr safe_base = base;
    if (ast_is_number(base) && std::get<NumberExpr>(base->node).value < 0.0) {
        double v = std::get<NumberExpr>(base->node).value;
        safe_base = make_unary(UnaryOpKind::Minus, ast_num(-v));
    }
    return make_binop(BinOpKind::Pow, safe_base, exp);
}

std::optional<int> ast_literal_int(const MathExprPtr& node) {
    std::function<std::optional<double>(const MathExprPtr&)> eval =
        [&](const MathExprPtr& cur) -> std::optional<double> {
        if (!cur) return std::nullopt;
        return std::visit([&](const auto& n) -> std::optional<double> {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return n.value;
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                auto v = eval(n.operand);
                if (!v.has_value()) return std::nullopt;
                if (n.op == UnaryOpKind::Plus) return *v;
                if (n.op == UnaryOpKind::Minus) return -*v;
                return std::nullopt;
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                auto l = eval(n.left);
                auto r = eval(n.right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                switch (n.op) {
                    case BinOpKind::Add: return *l + *r;
                    case BinOpKind::Sub: return *l - *r;
                    case BinOpKind::Mul: return *l * *r;
                    case BinOpKind::Div: return (*r == 0.0) ? std::nullopt : std::optional<double>(*l / *r);
                    case BinOpKind::Pow:
                        if (std::abs(*r) > 20.0) return std::nullopt;
                        if (*l < 0.0 && std::floor(*r) != *r) return std::nullopt;
                        if (*l == 0.0 && *r < 0.0) return std::nullopt;
                        return std::pow(*l, *r);
                    default: return std::nullopt;
                }
            } else {
                return std::nullopt;
            }
        }, cur->node);
    };
    auto v = eval(node);
    if (!v.has_value() || !std::isfinite(*v) || std::floor(*v) != *v) {
        return std::nullopt;
    }
    if (*v < static_cast<double>(std::numeric_limits<int>::min()) ||
        *v > static_cast<double>(std::numeric_limits<int>::max())) {
        return std::nullopt;
    }
    return static_cast<int>(*v);
}

MathExprPtr scale_ast_by_volume(const MathExprPtr& expr,
                                int vol_exp,
                                std::string_view vol_name) {
    if (vol_exp == 0 || vol_name.empty()) {
        return expr;
    }
    MathExprPtr vol_node = make_symbol(std::string(vol_name));
    if (vol_exp != 1) {
        vol_node = ast_pow(vol_node, ast_num(static_cast<double>(vol_exp)));
    }
    return ast_mul(expr, vol_node);
}

void poly_add_term(Polynomial& target,
                   const PolyMonomial& monomial,
                   const MathExprPtr& coeff,
                   int vol_exp,
                   std::string_view rxn_vol_name) {
    if (ast_is_const(coeff, 0.0)) {
        return;
    }
    auto it = target.find(monomial);
    if (it == target.end()) {
        target.emplace(monomial, PolyTerm{coeff, vol_exp});
        return;
    }
    MathExprPtr prev_coeff = it->second.coeff;
    int prev_vol = it->second.vol_exp;
    MathExprPtr combined;
    int common_vol = prev_vol;
    if (prev_vol == vol_exp) {
        combined = ast_add(prev_coeff, coeff);
    } else {
        common_vol = std::min(prev_vol, vol_exp);
        MathExprPtr scaled_prev =
            scale_ast_by_volume(prev_coeff, prev_vol - common_vol, rxn_vol_name);
        MathExprPtr scaled_new =
            scale_ast_by_volume(coeff, vol_exp - common_vol, rxn_vol_name);
        combined = ast_add(scaled_prev, scaled_new);
    }
    if (ast_is_const(combined, 0.0)) {
        target.erase(it);
    } else {
        it->second = PolyTerm{combined, common_vol};
    }
}

std::optional<Polynomial> poly_mul(const Polynomial& left,
                                   const Polynomial& right,
                                   std::string_view rxn_vol_name,
                                   int max_terms = 64) {
    if (left.empty() || right.empty()) {
        return Polynomial{};
    }
    if (left.size() * right.size() > static_cast<std::size_t>(max_terms)) {
        return std::nullopt;
    }
    Polynomial result;
    for (const auto& [m_left, t_left] : left) {
        for (const auto& [m_right, t_right] : right) {
            PolyMonomial merged;
            if (m_left.empty()) {
                merged = m_right;
            } else if (m_right.empty()) {
                merged = m_left;
            } else {
                std::map<std::string, int> counts;
                for (const auto& [v, e] : m_left) counts[v] += e;
                for (const auto& [v, e] : m_right) counts[v] += e;
                for (const auto& [v, e] : counts) {
                    if (e != 0) merged.emplace_back(v, e);
                }
            }
            poly_add_term(result, merged, ast_mul(t_left.coeff, t_right.coeff),
                          t_left.vol_exp + t_right.vol_exp, rxn_vol_name);
            if (result.size() > static_cast<std::size_t>(max_terms)) {
                return std::nullopt;
            }
        }
    }
    return result;
}

std::string unparse_python_ast(const MathExprPtr& expr) {
    UnparseOptions opts;
    opts.caret_power = false;
    opts.unwrap_bng_prefix = true;
    opts.c_logical_ops = false;
    opts.normalize_numbers = true;
    return unparse_math_expr(expr, opts);
}

// ---------------------------------------------------------------------------
// Multi feature count spec lightweight JSON helper
// ---------------------------------------------------------------------------

std::optional<std::string> extract_feature_count_value_from_json(std::string_view json_text) {
    if (json_text.empty()) {
        return std::nullopt;
    }
    auto find_key = [&](std::string_view key) -> std::optional<std::string_view> {
        std::string quoted = "\"" + std::string(key) + "\"";
        std::size_t pos = json_text.find(quoted);
        if (pos == std::string::npos) return std::nullopt;
        pos += quoted.size();
        while (pos < json_text.size() &&
               std::isspace(static_cast<unsigned char>(json_text[pos]))) {
            ++pos;
        }
        if (pos >= json_text.size() || json_text[pos] != ':') return std::nullopt;
        ++pos;
        while (pos < json_text.size() &&
               std::isspace(static_cast<unsigned char>(json_text[pos]))) {
            ++pos;
        }
        return json_text.substr(pos);
    };

    if (auto rest = find_key("fixed_count")) {
        if (rest->compare(0, 4, "null") != 0) {
            std::size_t end = 0;
            while (end < rest->size() &&
                   (std::isdigit(static_cast<unsigned char>((*rest)[end])) ||
                    (*rest)[end] == '-' || (*rest)[end] == '.')) {
                ++end;
            }
            if (end > 0) {
                return std::string(rest->substr(0, end));
            }
        }
    }
    if (auto rest = find_key("variant_counts")) {
        if (!rest->empty() && (*rest)[0] == '[') {
            std::size_t pos = 1;
            while (pos < rest->size() &&
                   std::isspace(static_cast<unsigned char>((*rest)[pos]))) {
                ++pos;
            }
            if (pos < rest->size() && (*rest)[pos] != ']') {
                std::size_t end = pos;
                while (end < rest->size() &&
                       (std::isdigit(static_cast<unsigned char>((*rest)[end])) ||
                        (*rest)[end] == '-' || (*rest)[end] == '.')) {
                    ++end;
                }
                if (end > pos) {
                    return std::string(rest->substr(pos, end - pos));
                }
            }
        }
    }
    if (auto rest = find_key("occur")) {
        std::size_t end = 0;
        while (end < rest->size() &&
               (std::isdigit(static_cast<unsigned char>((*rest)[end])) ||
                (*rest)[end] == '-' || (*rest)[end] == '.')) {
            ++end;
        }
        if (end > 0) {
            return std::string(rest->substr(0, end));
        }
    }
    return "1";
}

// ---------------------------------------------------------------------------
// Compartment factor & species reference helpers
// ---------------------------------------------------------------------------

bool law_references_compartment(std::string_view expression,
                                const SBMLModel& model,
                                std::string_view exclude = "") {
    for (const auto& [compartment_id, _] : model.compartments) {
        if (!exclude.empty() && compartment_id == exclude) {
            continue;
        }
        std::string name = standardize_name(compartment_id);
        if (contains_word_literal(expression, compartment_id)) return true;
        if (contains_word_literal(expression, name)) return true;
        if (contains_word_literal(expression, "__compartment_" + name + "__")) return true;
    }
    return false;
}

std::string compartment_factor_shape(std::string_view expression,
                                     std::string_view compartment_id) {
    if (compartment_id.empty()) {
        return "none";
    }
    std::string name = standardize_name(compartment_id);
    std::set<std::string> identifiers{
        std::string(compartment_id),
        name,
        "__compartment_" + name + "__",
    };

    int multiplicative = 0;
    int divisive = 0;
    for (const auto& ident : identifiers) {
        // Count `\*\s*<ident>\b`
        for (std::size_t i = 0; i < expression.size(); ++i) {
            if (expression[i] == '*') {
                std::size_t p = i + 1;
                while (p < expression.size() &&
                       std::isspace(static_cast<unsigned char>(expression[p]))) {
                    ++p;
                }
                if (p + ident.size() <= expression.size() &&
                    expression.compare(p, ident.size(), ident) == 0 &&
                    has_word_boundaries(expression, p, p + ident.size())) {
                    ++multiplicative;
                }
            } else if (expression[i] == '/') {
                std::size_t p = i + 1;
                while (p < expression.size() &&
                       std::isspace(static_cast<unsigned char>(expression[p]))) {
                    ++p;
                }
                if (p + ident.size() <= expression.size() &&
                    expression.compare(p, ident.size(), ident) == 0 &&
                    has_word_boundaries(expression, p, p + ident.size())) {
                    ++divisive;
                }
            }
        }
        // Check `^\s*<ident>\b\s*\*`
        std::size_t p = 0;
        while (p < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[p]))) {
            ++p;
        }
        if (p + ident.size() <= expression.size() &&
            expression.compare(p, ident.size(), ident) == 0 &&
            has_word_boundaries(expression, p, p + ident.size())) {
            std::size_t q = p + ident.size();
            while (q < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[q]))) {
                ++q;
            }
            if (q < expression.size() && expression[q] == '*') {
                ++multiplicative;
            }
        }
    }
    if (multiplicative == divisive) {
        return "none";
    }
    return multiplicative > divisive ? "multiplicative" : "divisive";
}

std::pair<std::string, bool> strip_mass_action_factors_checked(
    std::string_view expression,
    const std::vector<std::string>& reactant_ids) {
    std::string value = trim_copy(expression);
    if (reactant_ids.empty()) {
        return {value.empty() ? "1" : value, false};
    }
    std::vector<std::string> pieces;
    int depth = 0;
    std::size_t start = 0;
    std::size_t idx = 0;
    while (idx < value.size()) {
        char ch = value[idx];
        if (ch == '(' || ch == '[') {
            ++depth;
        } else if (ch == ')' || ch == ']') {
            --depth;
        } else if (ch == '*' && depth == 0) {
            if ((idx + 1 < value.size() && value[idx + 1] == '*') ||
                (idx > 0 && value[idx - 1] == '*')) {
                ++idx;
                continue;
            }
            pieces.push_back(trim_copy(std::string_view(value).substr(start, idx - start)));
            start = idx + 1;
        }
        ++idx;
    }
    pieces.push_back(trim_copy(std::string_view(value).substr(start)));
    if (pieces.size() <= 1 && reactant_ids.size() > 1) {
        return {value.empty() ? "1" : value, false};
    }

    std::vector<std::set<std::string>> species_aliases;
    species_aliases.reserve(reactant_ids.size());
    for (const auto& sid : reactant_ids) {
        std::string name = standardize_name(sid);
        std::string low_raw = ascii_lower(sid);
        std::string low_name = ascii_lower(name);
        species_aliases.push_back({
            low_raw,
            low_name,
            low_name + "_amt",
            "_c_" + low_name + "()",
            "obs_" + low_name,
            "obs_" + low_name + "()",
        });
    }

    std::vector<std::string> remaining;
    std::size_t removed = 0;
    for (const auto& piece : pieces) {
        std::string normalized = trim_copy(piece);
        while (normalized.size() >= 2 && normalized.front() == '(' &&
               normalized.back() == ')') {
            normalized = trim_copy(
                std::string_view(normalized).substr(1, normalized.size() - 2));
        }
        std::string key = ascii_lower(normalized);
        std::size_t match_idx = species_aliases.size();
        for (std::size_t i = 0; i < species_aliases.size(); ++i) {
            if (species_aliases[i].count(key) > 0) {
                match_idx = i;
                break;
            }
        }
        if (match_idx < species_aliases.size()) {
            species_aliases.erase(species_aliases.begin() +
                                  static_cast<std::ptrdiff_t>(match_idx));
            ++removed;
        } else {
            remaining.push_back(piece);
        }
    }
    if (removed != reactant_ids.size()) {
        return {value.empty() ? "1" : value, false};
    }
    return {remaining.empty() ? "1" : join_strings(remaining, " * "), true};
}

std::pair<std::string, bool> strip_explicit_reactant_factors_checked(
    std::string_view expression,
    const std::vector<std::string>& reactant_ids) {
    std::string value = strip_outer_parens(expression);
    if (reactant_ids.empty()) {
        return {value.empty() ? "1" : value, false};
    }
    std::vector<std::string> factors;
    int depth = 0;
    std::size_t start = 0;
    std::size_t idx = 0;
    while (idx < value.size()) {
        char ch = value[idx];
        if (ch == '(' || ch == '[') {
            ++depth;
        } else if (ch == ')' || ch == ']') {
            --depth;
        } else if (ch == '*' && depth == 0) {
            if ((idx + 1 < value.size() && value[idx + 1] == '*') ||
                (idx > 0 && value[idx - 1] == '*')) {
                ++idx;
                continue;
            }
            factors.push_back(trim_copy(std::string_view(value).substr(start, idx - start)));
            start = idx + 1;
        }
        ++idx;
    }
    factors.push_back(trim_copy(std::string_view(value).substr(start)));

    std::vector<std::set<std::string>> species_aliases;
    species_aliases.reserve(reactant_ids.size());
    for (const auto& sid : reactant_ids) {
        std::string name = standardize_name(sid);
        std::string low_raw = ascii_lower(sid);
        std::string low_name = ascii_lower(name);
        species_aliases.push_back({
            low_raw,
            low_name,
            low_name + "_amt",
            "_c_" + low_name + "()",
            "obs_" + low_name,
            "obs_" + low_name + "()",
        });
    }

    std::vector<std::string> kept;
    std::size_t removed = 0;
    for (const auto& factor : factors) {
        std::string normalized = trim_copy(factor);
        while (normalized.size() >= 2 && normalized.front() == '(' &&
               normalized.back() == ')') {
            normalized = trim_copy(
                std::string_view(normalized).substr(1, normalized.size() - 2));
        }
        std::string key = ascii_lower(normalized);
        std::size_t match_idx = species_aliases.size();
        for (std::size_t i = 0; i < species_aliases.size(); ++i) {
            if (species_aliases[i].count(key) > 0) {
                match_idx = i;
                break;
            }
        }
        if (match_idx < species_aliases.size()) {
            species_aliases.erase(species_aliases.begin() +
                                  static_cast<std::ptrdiff_t>(match_idx));
            ++removed;
        } else {
            kept.push_back(factor);
        }
    }
    if (removed != reactant_ids.size()) {
        return {value.empty() ? "1" : value, false};
    }
    return {kept.empty() ? "1" : join_strings(kept, " * "), true};
}

std::optional<std::string> apply_stripped_reactant_volume_correction(
    std::string_view expression,
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::vector<std::string>& reactants) {
    if (reactants.empty()) {
        return std::string(expression);
    }
    std::vector<const SBMLSpecies*> known;
    known.reserve(reactants.size());
    for (const auto& sp_id : reactants) {
        auto it = model.species.find(sp_id);
        if (it != model.species.end()) {
            known.push_back(&it->second);
        }
    }
    if (known.size() != reactants.size()) {
        return std::nullopt;
    }
    std::set<std::string> comp_ids;
    for (const SBMLSpecies* sp : known) {
        if (!sp->compartment.empty()) {
            comp_ids.insert(sp->compartment);
        }
    }
    if (comp_ids.size() > 1) {
        return std::nullopt;
    }
    std::string comp_id = !comp_ids.empty()
        ? *comp_ids.begin()
        : _reaction_compartment_id(reaction, model);
    bool is_0d = false;
    if (!comp_id.empty()) {
        auto cit = model.compartments.find(comp_id);
        if (cit != model.compartments.end()) {
            is_0d = (cit->second.spatial_dimensions == 0.0);
        }
    }
    int conc_count = 0;
    for (const SBMLSpecies* sp : known) {
        if (!sp->has_only_substance_units && !is_0d) {
            ++conc_count;
        }
    }
    int order = static_cast<int>(reactants.size());
    int vol_exp = (!comp_id.empty() && !is_0d) ? ((order - 1) - conc_count) : 0;

    std::unordered_map<std::string, int> counts;
    for (const auto& sp_id : reactants) {
        counts[sp_id] += 1;
    }
    long long sym_factor = 1;
    for (const auto& [_, count] : counts) {
        if (count > 1) {
            sym_factor *= factorial_int(count);
        }
    }
    std::string result(expression);
    if (sym_factor != 1) {
        result = "(" + std::to_string(sym_factor) + ") * (" + result + ")";
    }
    if (vol_exp != 0 && !comp_id.empty()) {
        std::string vol_name = "__compartment_" + standardize_name(comp_id) + "__";
        if (vol_exp == -1) {
            result = "(" + result + ") / (" + vol_name + ")";
        } else if (vol_exp == 1) {
            result = "(" + result + ") * (" + vol_name + ")";
        } else if (vol_exp < 0) {
            result = "(" + result + ") / ((" + vol_name + ")^" + std::to_string(-vol_exp) + ")";
        } else {
            result = "(" + result + ") * ((" + vol_name + ")^" + std::to_string(vol_exp) + ")";
        }
    }
    return result;
}

bool is_functional_rate_expression(std::string_view expression) noexcept {
    if (contains_call_of_any(expression, {"if", "piecewise"}, true)) {
        return true;
    }
    for (std::size_t i = 0; i < expression.size(); ++i) {
        char c = expression[i];
        if (c == '<' || c == '>') return true;
        if ((c == '=' || c == '!') && i + 1 < expression.size() && expression[i + 1] == '=') {
            return true;
        }
    }
    return false;
}

bool has_negative_power_literal(std::string_view expression) noexcept {
    for (std::size_t i = 0; i < expression.size(); ++i) {
        if (expression[i] == '^') {
            std::size_t p = i + 1;
            while (p < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[p]))) {
                ++p;
            }
            if (p < expression.size() && expression[p] == '(') {
                ++p;
                while (p < expression.size() &&
                       std::isspace(static_cast<unsigned char>(expression[p]))) {
                    ++p;
                }
            }
            if (p < expression.size() && expression[p] == '-') {
                ++p;
                while (p < expression.size() &&
                       std::isspace(static_cast<unsigned char>(expression[p]))) {
                    ++p;
                }
                if (p < expression.size() &&
                    std::isdigit(static_cast<unsigned char>(expression[p]))) {
                    return true;
                }
            }
        }
    }
    return false;
}

std::string dynamic_species_reference_expression(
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
        return "";
    }
    SBMLReaction synthetic;
    synthetic.id = std::string(reaction_id) + "_stoichiometry";
    synthetic.kinetic_law = SBMLKineticLaw{expression, "", {}};
    std::string prepared = _prepared_kinetic_math(synthetic, model, false);
    return _rate_for_reaction(synthetic, model, std::nullopt, {}, nullptr,
                              nullptr, prepared, false, false, {});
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
    const std::optional<std::string>& prepared_math_opt = std::nullopt) {
    std::string prepared_math;
    if (prepared_math_opt.has_value()) {
        prepared_math = *prepared_math_opt;
    } else {
        prepared_math = reaction_flux_math(reaction, model, reaction_id, replace_loc_params);
        if (trim_copy(prepared_math).empty()) {
            return resolve_missing_kinetic_rate_fallback();
        }
    }
    std::set<std::string> local_param_amt;
    const auto& param_amt = cached_parameter_amt_names(model, local_param_amt);
    std::set<std::string> local_reserved_amt;
    const auto& reserved_amt = cached_reserved_model_amt_names(model, local_reserved_amt);
    std::vector<std::string> local_comp_ids;
    const auto& comp_ids = cached_compartment_ids(model, local_comp_ids);

    std::vector<std::string> local_param_names;
    const std::vector<std::string>* param_names_ptr = &local_param_names;
    std::set<std::string> local_protected_names;
    const std::set<std::string>* protected_names_ptr = &local_protected_names;
    if (auto* cache = active_model_cache(model)) {
        if (!cache->parameter_amt_names_vec.has_value()) {
            cache->parameter_amt_names_vec =
                std::vector<std::string>(param_amt.begin(), param_amt.end());
        }
        param_names_ptr = &(*cache->parameter_amt_names_vec);
        if (!cache->protected_math_names.has_value()) {
            cache->protected_math_names = _protected_math_names(model);
        }
        protected_names_ptr = &(*cache->protected_math_names);
    } else {
        local_param_names.assign(param_amt.begin(), param_amt.end());
        local_protected_names = _protected_math_names(model);
    }

    BnglFunctionContext ctx;
    ctx.function_title = std::string(reaction_id);
    ctx.compartments_ref = &comp_ids;
    ctx.parameter_names_ref = param_names_ptr;
    ctx.assignment_rule_variables_ref = &assignment_rule_variables;
    ctx.observable_converted_rules_ref = &observable_converted_rules;
    ctx.species_with_conc_functions_ref = &species_with_conc_functions;
    ctx.sbml_to_bngl_id_ref = &sbml_to_bngl_id;
    ctx.rate_rule_variables_ref = &rate_rule_variables;
    ctx.reserved_amt_names_ref = &reserved_amt;
    ctx.protected_names_ref = protected_names_ptr;
    return bngl_function(prepared_math, ctx);
}

bool expression_mentions_species(std::string_view expression, std::string_view species_id) {
    std::string standardized = standardize_name(species_id);
    for (const auto& run : id_runs(expression)) {
        if (standardize_name(run) == standardized) {
            return true;
        }
    }
    std::string conc_needle = "_c_" + ascii_lower(standardized);
    for (const auto& cname : find_call_site_names(expression)) {
        if (ascii_lower(cname) == conc_needle) {
            return true;
        }
    }
    std::string amt_needle = ascii_lower(standardized) + "_amt";
    return contains_word_literal(expression, amt_needle, true);
}

std::size_t count_word_occurrences_non_word_bounds(std::string_view text,
                                                   std::string_view word) noexcept {
    if (word.empty() || text.size() < word.size()) return 0;
    std::size_t count = 0;
    std::size_t pos = 0;
    while ((pos = text.find(word, pos)) != std::string_view::npos) {
        std::size_t end = pos + word.size();
        if (has_non_word_boundaries(text, pos, end)) {
            ++count;
            pos = end;
        } else {
            ++pos;
        }
    }
    return count;
}

std::size_t count_species_mentions(std::string_view expression,
                                   std::string_view species_id,
                                   bool allow_amt_alias = true) {
    std::string standardized = standardize_name(species_id);
    std::size_t count = 0;
    for (const auto& run : id_runs(expression)) {
        if (standardize_name(run) == standardized) {
            count += count_word_occurrences_non_word_bounds(expression, run);
        }
    }
    std::string conc_needle = "_c_" + ascii_lower(standardized);
    for (const auto& cname : find_call_site_names(expression)) {
        if (ascii_lower(cname) == conc_needle) {
            ++count;
        }
    }
    if (allow_amt_alias) {
        std::string amt_needle = ascii_lower(standardized) + "_amt";
        std::size_t pos = 0;
        while (pos + amt_needle.size() <= expression.size()) {
            bool match = true;
            for (std::size_t k = 0; k < amt_needle.size(); ++k) {
                if (std::tolower(static_cast<unsigned char>(expression[pos + k])) !=
                    static_cast<unsigned char>(amt_needle[k])) {
                    match = false;
                    break;
                }
            }
            if (match && has_word_boundaries(expression, pos, pos + amt_needle.size())) {
                ++count;
                pos += amt_needle.size();
            } else {
                ++pos;
            }
        }
    }
    return count;
}

std::string strip_compartment_factor_patterns(std::string_view expr,
                                              std::string_view token,
                                              bool word_bound_after) {
    // Strip `\s*[*/]\s*<token>` (with optional word-delimiter after) -> `" "`
    std::string res;
    res.reserve(expr.size());
    std::size_t i = 0;
    while (i < expr.size()) {
        std::size_t ws_start = i;
        while (i < expr.size() && std::isspace(static_cast<unsigned char>(expr[i]))) {
            ++i;
        }
        if (i < expr.size() && (expr[i] == '*' || expr[i] == '/')) {
            // Do not treat `**` as `*`
            if (expr[i] == '*' &&
                ((i + 1 < expr.size() && expr[i + 1] == '*') ||
                 (i > 0 && expr[i - 1] == '*'))) {
                res.append(expr.substr(ws_start, i - ws_start + 1));
                ++i;
                continue;
            }
            std::size_t after_op = i + 1;
            while (after_op < expr.size() &&
                   std::isspace(static_cast<unsigned char>(expr[after_op]))) {
                ++after_op;
            }
            if (after_op + token.size() <= expr.size() &&
                expr.compare(after_op, token.size(), token) == 0) {
                std::size_t after_tok = after_op + token.size();
                bool ok = !word_bound_after ||
                          after_tok >= expr.size() || !is_word_char(expr[after_tok]);
                if (ok) {
                    std::size_t ws_end = after_tok;
                    while (ws_end < expr.size() &&
                           std::isspace(static_cast<unsigned char>(expr[ws_end]))) {
                        ++ws_end;
                    }
                    res.push_back(' ');
                    i = ws_end;
                    continue;
                }
            }
        }
        res.append(expr.substr(ws_start, i - ws_start));
        if (i < expr.size()) {
            res.push_back(expr[i]);
            ++i;
        }
    }
    return res;
}

std::string strip_leading_compartment_factor(std::string_view expr,
                                             std::string_view token,
                                             bool word_bound_after) {
    std::size_t i = 0;
    while (i < expr.size() && std::isspace(static_cast<unsigned char>(expr[i]))) ++i;
    if (i + token.size() <= expr.size() && expr.compare(i, token.size(), token) == 0) {
        std::size_t after_tok = i + token.size();
        bool ok = !word_bound_after ||
                  after_tok >= expr.size() || !is_word_char(expr[after_tok]);
        if (ok) {
            std::size_t j = after_tok;
            while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) ++j;
            if (j < expr.size() && expr[j] == '*' &&
                (j + 1 >= expr.size() || expr[j + 1] != '*')) {
                ++j;
                while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) ++j;
                return std::string(expr.substr(j));
            }
        }
    }
    return std::string(expr);
}

std::string format_15g(double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.15g", value);
    return std::string(buf);
}

} // namespace

std::set<std::string> compute_amt_collision_names(
    const std::set<std::string>* reserved_amt_names,
    const OrderedMap<std::string, std::string>* sbml_to_bngl_id,
    const std::vector<std::string>* parameter_names,
    const std::vector<std::string>* compartments,
    const std::set<std::string>* assignment_rule_variables,
    const std::set<std::string>* rate_rule_variables) {
    return amt_collision_names(
        reserved_amt_names,
        sbml_to_bngl_id,
        parameter_names,
        compartments,
        assignment_rule_variables,
        rate_rule_variables);
}

// ---------------------------------------------------------------------------
// WriterModelCacheScope
// ---------------------------------------------------------------------------

WriterModelCacheScope::WriterModelCacheScope(const SBMLModel& model) {
    if (g_active_model_cache != nullptr && g_active_model_cache->model == &model) {
        active_ = g_active_model_cache;
        prev_ = nullptr;
    } else {
        owned_.model = &model;
        prev_ = g_active_model_cache;
        active_ = &owned_;
        g_active_model_cache = active_;
    }
}

WriterModelCacheScope::~WriterModelCacheScope() {
    if (active_ == &owned_) {
        g_active_model_cache = prev_;
    }
}

// ---------------------------------------------------------------------------
// Constants & basic helpers
// ---------------------------------------------------------------------------

const std::set<std::string>& protected_builtin_operands() {
    static const std::set<std::string> kSet = {"time", "_pi", "_e", "true", "false"};
    return kSet;
}

const std::set<std::string>& bngl_function_identifier_reserved() {
    static const std::set<std::string> kSet = {
        "function", "functions", "parameter", "param", "modifier", "mod",
        "substrate", "model", "begin", "end", "reaction", "reactions",
        "rule", "rules",
    };
    return kSet;
}

std::string get_kinetic_math(const std::optional<SBMLKineticLaw>& kinetic_law) {
    return kinetic_law.has_value() ? kinetic_law->math : std::string{};
}

std::string sanitize_bngl_comment(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    bool in_ctrl = false;
    for (std::size_t i = 0; i < value.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(value[i]);
        // UTF-8 U+2028 / U+2029: 0xE2 0x80 (0xA8|0xA9)
        bool is_unicode_sep = (c == 0xE2 && i + 2 < value.size() &&
                               static_cast<unsigned char>(value[i + 1]) == 0x80 &&
                               (static_cast<unsigned char>(value[i + 2]) == 0xA8 ||
                                static_cast<unsigned char>(value[i + 2]) == 0xA9));
        if (is_unicode_sep) {
            if (!in_ctrl) {
                out.push_back(' ');
                in_ctrl = true;
            }
            i += 2;
        } else if (c < 0x20 || c == 0x7F) {
            if (!in_ctrl) {
                out.push_back(' ');
                in_ctrl = true;
            }
        } else {
            in_ctrl = false;
            out.push_back(static_cast<char>(c));
        }
    }
    return trim_copy(out);
}

std::string section_block(std::string_view name, const std::vector<std::string>& lines) {
    if (lines.empty()) {
        return {};
    }
    std::string out = "begin " + std::string(name) + "\n";
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) out.push_back('\n');
        out += "  " + lines[i];
    }
    out += "\nend " + std::string(name);
    return out;
}

// ---------------------------------------------------------------------------
// Identifier / run scanning & rewriting
// ---------------------------------------------------------------------------

std::set<std::string> id_runs(std::string_view expression) {
    std::set<std::string> out;
    for (const auto& sp : find_id_run_spans(expression)) {
        out.emplace(expression.substr(sp.first, sp.second - sp.first));
    }
    return out;
}

std::set<std::string> expression_identifiers(std::string_view expression) {
    // Strip numeric literals `(?<![A-Za-z_0-9.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?`
    std::string text;
    text.reserve(expression.size());
    std::size_t i = 0;
    while (i < expression.size()) {
        char c = expression[i];
        bool prev_bad = (i > 0) && (is_word_char(expression[i - 1]) || expression[i - 1] == '.');
        if (!prev_bad && std::isdigit(static_cast<unsigned char>(c))) {
            std::size_t p = i;
            while (p < expression.size() && std::isdigit(static_cast<unsigned char>(expression[p]))) {
                ++p;
            }
            if (p < expression.size() && expression[p] == '.' &&
                p + 1 < expression.size() && std::isdigit(static_cast<unsigned char>(expression[p + 1]))) {
                ++p;
                while (p < expression.size() && std::isdigit(static_cast<unsigned char>(expression[p]))) {
                    ++p;
                }
            }
            if (p < expression.size() && (expression[p] == 'e' || expression[p] == 'E')) {
                std::size_t q = p + 1;
                if (q < expression.size() && (expression[q] == '+' || expression[q] == '-')) {
                    ++q;
                }
                if (q < expression.size() && std::isdigit(static_cast<unsigned char>(expression[q]))) {
                    p = q;
                    while (p < expression.size() && std::isdigit(static_cast<unsigned char>(expression[p]))) {
                        ++p;
                    }
                }
            }
            text.push_back(' ');
            i = p;
        } else {
            text.push_back(c);
            ++i;
        }
    }
    return id_runs(text);
}

std::string rewrite_declared_id_runs(
    std::string_view expression,
    const std::set<std::string>& names,
    const std::function<std::string(std::string_view)>& replacement,
    bool skip_callees) {
    auto matched = declared_id_spans(expression, names);
    if (matched.empty()) {
        return std::string(expression);
    }
    std::string out;
    out.reserve(expression.size() + 16);
    std::size_t position = 0;
    bool any = false;
    for (const auto& [span, source] : matched) {
        if (skip_callees && is_followed_by_lparen(expression, span.second)) {
            continue;
        }
        out.append(expression.substr(position, span.first - position));
        out.append(replacement(source));
        position = span.second;
        any = true;
    }
    if (!any) {
        return std::string(expression);
    }
    out.append(expression.substr(position));
    return out;
}

std::string standardize_declared_id_runs(std::string_view expression,
                                         const std::set<std::string>& names) {
    return rewrite_declared_id_runs(
        expression,
        names,
        [](std::string_view src) { return standardize_name(src); },
        true);
}

std::string _sanitize_function_identifier(std::string_view value) {
    std::string standardized = standardize_name(value);
    if (standardized.empty()) {
        return "unnamed";
    }
    if (bngl_function_identifier_reserved().count(ascii_lower(standardized)) > 0) {
        return standardized + "_id";
    }
    return standardized;
}

std::string sanitize_function_identifier(std::string_view value) {
    return _sanitize_function_identifier(value);
}

// ---------------------------------------------------------------------------
// BNGL reaction & pattern formatting
// ---------------------------------------------------------------------------

std::string bngl_reaction(
    const std::vector<std::tuple<std::string, double, std::string>>& reactants,
    const std::vector<std::tuple<std::string, double, std::string>>& products,
    std::string_view rate,
    const OrderedMap<std::string, std::string>& tags,
    const OrderedMap<std::string, Species>* translator,
    bool is_compartments,
    bool reversible,
    std::string_view comment,
    std::optional<std::string_view> reaction_name) {
    static const OrderedMap<std::string, Species> kEmptyTranslator;
    const OrderedMap<std::string, Species>& trans = translator ? *translator : kEmptyTranslator;

    std::string result;
    if (reactants.empty() ||
        (reactants.size() == 1 && std::get<1>(reactants[0]) == 0.0)) {
        result = "0 ";
    } else {
        std::vector<std::string> rendered;
        rendered.reserve(reactants.size());
        for (const auto& chem : reactants) {
            std::string tag;
            if (is_compartments) {
                auto it = tags.find(std::get<2>(chem));
                if (it != tags.end()) tag = it->second;
            }
            rendered.push_back(print_reaction_species(chem, tag, trans));
        }
        result = join_strings(rendered, " + ");
    }

    result += reversible ? " <-> " : " -> ";

    if (products.empty()) {
        result += "0 ";
    } else {
        std::vector<std::string> rendered;
        rendered.reserve(products.size());
        for (const auto& chem : products) {
            std::string tag;
            if (is_compartments) {
                auto it = tags.find(std::get<2>(chem));
                if (it != tags.end()) tag = it->second;
            }
            rendered.push_back(print_reaction_species(chem, tag, trans));
        }
        result += join_strings(rendered, " + ");
    }

    result += " " + std::string(rate);
    if (!comment.empty()) {
        result += " " + std::string(comment);
    }

    // Replace `(^|\s)0\(\)(?=\s|$)` -> `\1 0`
    {
        std::string cleaned;
        cleaned.reserve(result.size());
        std::size_t i = 0;
        while (i < result.size()) {
            bool start_ok = (i == 0) || std::isspace(static_cast<unsigned char>(result[i - 1]));
            if (start_ok && i + 3 <= result.size() && result.compare(i, 3, "0()") == 0) {
                std::size_t after = i + 3;
                if (after == result.size() || std::isspace(static_cast<unsigned char>(result[after]))) {
                    cleaned += " 0";
                    i = after;
                    continue;
                }
            }
            cleaned.push_back(result[i]);
            ++i;
        }
        result = std::move(cleaned);
    }

    if (reaction_name.has_value() && !reaction_name->empty()) {
        result = std::string(*reaction_name) + ": " + result;
    }
    return result;
}

void override_structure_compartment(Species& structure,
                                    std::string_view compartment_override,
                                    std::string_view default_compartment) {
    if (compartment_override.empty()) {
        return;
    }
    std::string target = standardize_name(compartment_override);
    std::string default_std = default_compartment.empty()
        ? std::string{}
        : standardize_name(default_compartment);
    for (auto& mol : structure.molecules) {
        if (mol.compartment.empty() || default_std.empty() ||
            standardize_name(mol.compartment) == default_std) {
            mol.set_compartment(target);
        }
    }
}

std::string _pattern(Species species, std::string_view compartment) {
    species.renumber_bonds();
    std::vector<std::string> molecules;
    molecules.reserve(species.molecules.size());
    std::string std_comp = compartment.empty() ? std::string{} : standardize_name(compartment);
    for (const auto& mol : species.molecules) {
        std::string value = molecule_pattern(mol);
        if (value.compare(0, 2, "M_") != 0 && !value.empty() && is_ident_start(value[0])) {
            value = "M_" + value;
        }
        if (value.find('@') == std::string::npos && !std_comp.empty()) {
            value += "@" + std_comp;
        }
        molecules.push_back(std::move(value));
    }
    std::sort(molecules.begin(), molecules.end());
    return join_strings(molecules, ".");
}

std::string format_species_pattern(Species species, std::string_view compartment) {
    return _pattern(std::move(species), compartment);
}

// ---------------------------------------------------------------------------
// Protected math names, convert_math_expression, extend_function
// ---------------------------------------------------------------------------

std::set<std::string> _protected_math_names(const SBMLModel& model) {
    if (auto* cache = active_model_cache(model)) {
        if (cache->protected_math_names.has_value()) {
            return *cache->protected_math_names;
        }
    }
    static const std::set<std::string> kExactNames = {
        "pi", "exponentiale", "true", "false", "time"
    };
    static const std::set<std::string> kCiNames = {
        "exponentiale", "true", "false"
    };

    std::set<std::string> found;
    auto maybe_add = [&](std::string_view raw) {
        if (raw.empty()) return;
        if (kExactNames.count(std::string(raw)) > 0 ||
            kCiNames.count(ascii_lower(raw)) > 0) {
            found.emplace(raw);
        }
    };

    for (const auto& [k, _] : model.parameters) maybe_add(k);
    for (const auto& [k, _] : model.species) maybe_add(k);
    for (const auto& [k, _] : model.compartments) maybe_add(k);
    for (const auto& [k, _] : model.function_definitions) maybe_add(k);
    for (const auto& [k, _] : model.reactions) maybe_add(k);
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value()) maybe_add(*rule.variable);
    }
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) {
            if (ref.id.has_value()) maybe_add(*ref.id);
        }
        for (const auto& ref : rxn.products) {
            if (ref.id.has_value()) maybe_add(*ref.id);
        }
        if (rxn.kinetic_law.has_value()) {
            for (const auto& lp : rxn.kinetic_law->local_parameters) {
                maybe_add(lp.id);
            }
        }
    }

    if (auto* cache = active_model_cache(model)) {
        cache->protected_math_names = found;
    }
    return found;
}

std::string convert_math_expression(std::string_view expression,
                                    const std::set<std::string>& protected_names) {
    std::string result = trim_copy(expression);
    if (result.empty()) {
        return result;
    }

    std::vector<std::pair<std::string, std::string>> placeholders;
    if (!protected_names.empty()) {
        placeholders.reserve(protected_names.size());
        std::size_t idx = 0;
        for (const auto& name : protected_names) {
            std::string token = "__SBML_DECLARED_SYMBOL_" + std::to_string(idx) + "__";
            // Case-sensitive substring absence makes replace_word_literal a no-op.
            if (!name.empty() && result.find(name) != std::string::npos) {
                result = replace_word_literal(result, name, token, false, false, true);
            }
            placeholders.emplace_back(std::move(token), name);
            ++idx;
        }
    }

    // Fast-exit pure numeric literals with no letters, '(', '--', or placeholders.
    if (placeholders.empty()) {
        bool has_alpha_or_special = false;
        for (std::size_t i = 0; i < result.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(result[i]);
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
                c == '(' || (c == '-' && i + 1 < result.size() && result[i + 1] == '-')) {
                has_alpha_or_special = true;
                break;
            }
        }
        if (!has_alpha_or_special) {
            return result;
        }
    }

    // Skip copies for functions absent from the text (replace_nested_function
    // returns its input unchanged when `function` is not a substring or '(' is absent).
    auto nested = [&result](std::string_view function, auto&& replacer) {
        if (!function.empty() && result.find(function) != std::string::npos) {
            result = replace_nested_function(result, function, replacer);
        }
    };
    // Fast ASCII case-insensitive substring presence; absence makes the
    // case-insensitive word/call replacements below no-ops.
    auto ascii_lo = [](unsigned char c) noexcept -> unsigned char {
        return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c | 0x20) : c;
    };
    auto contains_ci = [&result, &ascii_lo](std::string_view word) noexcept {
        if (word.empty() || result.size() < word.size()) return false;
        const unsigned char first = ascii_lo(static_cast<unsigned char>(word[0]));
        const std::size_t limit = result.size() - word.size();
        for (std::size_t i = 0; i <= limit; ++i) {
            if (ascii_lo(static_cast<unsigned char>(result[i])) != first) continue;
            std::size_t k = 1;
            while (k < word.size() &&
                   ascii_lo(static_cast<unsigned char>(result[i + k])) ==
                       ascii_lo(static_cast<unsigned char>(word[k]))) {
                ++k;
            }
            if (k == word.size()) return true;
        }
        return false;
    };

    const bool has_lparen_initial = result.find('(') != std::string::npos;
    if (has_lparen_initial) {
        // Same order as MathBuiltin::lowering_names() without building the vector.
        for (const auto& builtin : math_builtins()) {
            if (!builtin.lower) continue;
            nested(builtin.name, builtin.lower);
            for (const auto& name : builtin.mathml_names) {
                if (name != builtin.name) nested(name, builtin.lower);
            }
        }

        auto make_nary_op = [](std::string_view fn_name, std::string_view op_str) {
            return [fn_name = std::string(fn_name), op_str = std::string(op_str)](
                       const std::vector<std::string>& args) -> std::string {
                if (args.size() >= 2) {
                    std::string out = "(";
                    for (std::size_t i = 0; i < args.size(); ++i) {
                        if (i > 0) out += " " + op_str + " ";
                        out += "(" + args[i] + ")";
                    }
                    out.push_back(')');
                    return out;
                }
                if (args.size() == 1) {
                    return args[0];
                }
                return (fn_name == "multiply" || fn_name == "times" || fn_name == "divide")
                    ? "1"
                    : "0";
            };
        };

        nested("multiply", make_nary_op("multiply", "*"));
        nested("times", make_nary_op("times", "*"));
        nested("add", make_nary_op("add", "+"));
        nested("plus", make_nary_op("plus", "+"));
        nested("divide", make_nary_op("divide", "/"));

        auto subtract_replacer = [](const std::vector<std::string>& args) -> std::string {
            if (args.size() == 1) {
                return "(-(" + args[0] + "))";
            }
            if (args.size() >= 2) {
                std::string out = "(";
                for (std::size_t i = 0; i < args.size(); ++i) {
                    if (i > 0) out += " - ";
                    out += "(" + args[i] + ")";
                }
                out.push_back(')');
                return out;
            }
            return "0";
        };
        nested("subtract", subtract_replacer);
        nested("minus", subtract_replacer);

        struct OpPair {
            const char* fn;
            const char* op;
        };
        static constexpr OpPair kRelOps[] = {
            {"gt", ">"}, {"lt", "<"}, {"geq", ">="}, {"leq", "<="}, {"eq", "=="}, {"neq", "!="},
        };
        for (const auto& r : kRelOps) {
            nested(r.fn, [op = r.op](const std::vector<std::string>& args) {
                    return relation_expression(args, op);
                });
        }

        for (const auto& r : std::array<OpPair, 2>{{{"and", "&&"}, {"or", "||"}}}) {
            nested(r.fn, [fn = std::string(r.fn), op = std::string(r.op)](
                                  const std::vector<std::string>& args) -> std::string {
                    if (args.size() >= 2) {
                        return "(" + join_strings(args, " " + op + " ") + ")";
                    }
                    if (args.size() == 1) {
                        return args[0];
                    }
                    return fn == "and" ? "1" : "0";
                });
        }

        nested("xor", [](const std::vector<std::string>& args) {
            if (args.size() == 1) return args[0];
            if (args.empty()) return std::string("0");
            if (args.size() < 2) return "xor(" + join_strings(args, ", ") + ")";
            std::string value = "(" + args[0] + ")";
            for (std::size_t i = 1; i < args.size(); ++i) {
                std::string other = "(" + args[i] + ")";
                value = "((" + value + " || " + other + ") && !(" + value + " && " + other + "))";
            }
            return value;
        });

        nested("not", [](const std::vector<std::string>& args) {
            if (args.size() == 1) return "(!" + args[0] + ")";
            return "not(" + join_strings(args, ", ") + ")";
        });

        nested("piecewise", piecewise_expression);

        nested("Sat", [](const std::vector<std::string>& args) {
            if (args.size() == 3) {
                return "((" + args[0] + ") * Sat(" + args[2] + ", " + args[1] + "))";
            }
            return "Sat(" + join_strings(args, ", ") + ")";
        });
        nested("MM", [](const std::vector<std::string>& args) {
            if (args.size() == 3) {
                return "((" + args[0] + ") * MM(" + args[2] + ", " + args[1] + "))";
            }
            return "MM(" + join_strings(args, ", ") + ")";
        });
        nested("Hill", [](const std::vector<std::string>& args) {
            if (args.size() == 4) {
                return "((" + args[0] + ") * (" + args[2] + ")^(" + args[3] + ") / ((" +
                       args[1] + ")^(" + args[3] + ") + (" + args[2] + ")^(" + args[3] + ")))";
            }
            return "Hill(" + join_strings(args, ", ") + ")";
        });
    }

    if (result.find("pi") != std::string::npos) {
        result = replace_word_literal(result, "pi", "3.14159265358979", false);
    }
    if (has_lparen_initial || result.find('(') != std::string::npos) {
        if (contains_ci("min")) result = replace_call_prefix(result, "min", "min(", true);
        if (contains_ci("max")) result = replace_call_prefix(result, "max", "max(", true);
    }
    if (contains_ci("exponentiale")) {
        result = replace_word_literal(result, "exponentiale", "2.71828182845905", true);
    }
    if (contains_ci("true")) result = replace_word_literal(result, "true", "1", true);
    if (contains_ci("false")) result = replace_word_literal(result, "false", "0", true);
    if (result.find(TIME_CSYMBOL_TOKEN) != std::string::npos) {
        result = replace_word_literal(result, TIME_CSYMBOL_TOKEN, "time()", false, true);
    }
    if (result.find("time") != std::string::npos) {
        result = replace_word_literal(result, "time", "time()", false, true);
    }

    // Replace `(?<![A-Za-z0-9_])0\s*\(\s*\)` -> `0` (zero-copy when absent)
    if (result.find('(') != std::string::npos && result.find('0') != std::string::npos) {
        std::string out;
        std::size_t cursor = 0;
        std::size_t i = 0;
        while (i < result.size()) {
            if (result[i] == '0' && (i == 0 || !is_word_char(result[i - 1]))) {
                std::size_t end = match_empty_parens_call(result, i + 1);
                if (end != std::string_view::npos) {
                    if (out.empty()) out.reserve(result.size());
                    out.append(result, cursor, i - cursor);
                    out.push_back('0');
                    i = end;
                    cursor = i;
                    continue;
                }
            }
            ++i;
        }
        if (!out.empty()) {
            out.append(result, cursor, result.size() - cursor);
            result = std::move(out);
        }
    }

    if (result.find("--") != std::string::npos) {
        result = replace_all_literal(result, "--", "+");
    }
    for (const auto& [token, name] : placeholders) {
        if (result.find(token) != std::string::npos) {
            result = replace_all_literal(result, token, standardize_name(name));
        }
    }
    return result;
}

std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions) {
    std::string result(function_string);
    if (!function_definitions.empty() && result.find('(') != std::string::npos) {
        FunctionDefinitionLookup local_lookup;
        const auto& lookup =
            cached_function_definition_lookup(function_definitions, true, local_lookup);
        result = expand_calls_with_lookup(result, lookup, true, 20);
    }
    if (!parameter_dict.empty()) {
        std::unordered_map<std::string, std::string> pmap;
        pmap.reserve(parameter_dict.size());
        for (const auto& [k, v] : parameter_dict) {
            pmap.emplace(k, format_number(v));
        }
        result = substitute_id_map(result, pmap, SuffixMode::NotCall);
    }
    return result;
}

std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, SBMLParameter>& parameter_dict,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions) {
    OrderedMap<std::string, double> values;
    values.reserve(parameter_dict.size());
    for (const auto& [k, p] : parameter_dict) {
        values.insert_or_assign(k, p.value);
    }
    return extend_function(function_string, values, function_definitions);
}

std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions) {
    static const OrderedMap<std::string, double> kEmptyParams;
    return extend_function(function_string, kEmptyParams, function_definitions);
}

// ---------------------------------------------------------------------------
// Reserved names, synthetic amount observables, parameter curation
// ---------------------------------------------------------------------------

const std::set<std::string>& cached_reserved_model_names(
    const SBMLModel& model, std::set<std::string>& local_storage) {
    if (auto* cache = active_model_cache(model)) {
        if (cache->reserved_model_names.has_value()) {
            return *cache->reserved_model_names;
        }
    }

    std::set<std::string> species_std;
    for (const auto& [sid, _] : model.species) {
        species_std.insert(standardize_name(sid));
    }

    std::set<std::string> mirror_amt_aliases;
    for (const auto& rule : model.rules) {
        if (rule.type != "assignment" || !rule.variable.has_value() || rule.variable->empty()) {
            continue;
        }
        std::string math_text = trim_copy(rule.math);
        if (math_text.empty()) {
            continue;
        }
        std::string var_std = standardize_name(*rule.variable);
        std::string math_std = standardize_name(math_text);
        if (species_std.count(var_std) == 0 && species_std.count(math_std) > 0 &&
            var_std == (math_std + "_amt")) {
            mirror_amt_aliases.insert(var_std);
        }
    }

    std::set<std::string> names = species_std;
    for (const auto& [pid, _] : model.parameters) {
        std::string std = standardize_name(pid);
        if (mirror_amt_aliases.count(std) == 0) {
            names.insert(std);
        }
    }
    for (const auto& [cid, _] : model.compartments) {
        names.insert(standardize_name(cid));
    }
    for (const auto& [fid, _] : model.function_definitions) {
        names.insert(standardize_name(fid));
    }
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && !rule.variable->empty()) {
            std::string std = standardize_name(*rule.variable);
            if (mirror_amt_aliases.count(std) == 0) {
                names.insert(std);
            }
        }
    }

    if (auto* cache = active_model_cache(model)) {
        cache->reserved_model_names = std::move(names);
        return *cache->reserved_model_names;
    }
    local_storage = std::move(names);
    return local_storage;
}

std::set<std::string> _reserved_model_names(const SBMLModel& model) {
    std::set<std::string> local;
    return cached_reserved_model_names(model, local);
}

const std::set<std::string>& cached_reserved_model_names_lower(
    const SBMLModel& model,
    std::set<std::string>& local_storage,
    const std::set<std::string>* reserved_names) {
    if (auto* cache = active_model_cache(model)) {
        if (cache->reserved_model_names_lower.has_value()) {
            return *cache->reserved_model_names_lower;
        }
    }
    std::set<std::string> local_base;
    const std::set<std::string>& base = reserved_names
        ? *reserved_names
        : cached_reserved_model_names(model, local_base);
    std::set<std::string> lowered;
    for (const auto& token : base) {
        lowered.insert(ascii_lower(token));
    }
    if (auto* cache = active_model_cache(model)) {
        cache->reserved_model_names_lower = std::move(lowered);
        return *cache->reserved_model_names_lower;
    }
    local_storage = std::move(lowered);
    return local_storage;
}

std::set<std::string> _reserved_model_names_lower(
    const SBMLModel& model, const std::set<std::string>* reserved_names) {
    std::set<std::string> local;
    return cached_reserved_model_names_lower(model, local, reserved_names);
}

const std::set<std::string>& cached_reserved_model_amt_names(
    const SBMLModel& model, std::set<std::string>& local_storage) {
    if (auto* cache = active_model_cache(model)) {
        if (cache->reserved_model_amt_names.has_value()) {
            return *cache->reserved_model_amt_names;
        }
    }
    std::set<std::string> local_reserved;
    const auto& reserved = cached_reserved_model_names(model, local_reserved);
    std::set<std::string> amt_names;
    for (const auto& item : reserved) {
        if (item.size() >= 4 && item.compare(item.size() - 4, 4, "_amt") == 0) {
            amt_names.insert(item);
        }
    }
    if (auto* cache = active_model_cache(model)) {
        cache->reserved_model_amt_names = std::move(amt_names);
        return *cache->reserved_model_amt_names;
    }
    local_storage = std::move(amt_names);
    return local_storage;
}

const std::set<std::string>& cached_parameter_amt_names(
    const SBMLModel& model, std::set<std::string>& local_storage) {
    if (auto* cache = active_model_cache(model)) {
        if (cache->parameter_amt_names.has_value()) {
            return *cache->parameter_amt_names;
        }
    }
    std::set<std::string> amt_names;
    for (const auto& [pid, _] : model.parameters) {
        std::string std = standardize_name(pid);
        if (std.size() >= 4 && std.compare(std.size() - 4, 4, "_amt") == 0) {
            amt_names.insert(std::move(std));
        }
    }
    if (auto* cache = active_model_cache(model)) {
        cache->parameter_amt_names = std::move(amt_names);
        return *cache->parameter_amt_names;
    }
    local_storage = std::move(amt_names);
    return local_storage;
}

std::string _synthetic_amount_observable_name(
    std::string_view identifier, const std::set<std::string>& reserved_names) {
    std::string std = standardize_name(identifier);
    std::string candidate = std + "_amt";
    if (reserved_names.count(candidate) == 0) {
        return candidate;
    }
    candidate = "__bng_amt_" + std;
    int suffix = 2;
    while (reserved_names.count(candidate) > 0) {
        candidate = "__bng_amt_" + std + "_" + std::to_string(suffix);
        ++suffix;
    }
    return candidate;
}

std::string curated_parameter_value(const SBMLModel& /*model*/,
                                    std::string_view /*parameter_id*/,
                                    double value) {
    if (std::isnan(value)) {
        return "sqrt(-1)";
    }
    if (std::isinf(value)) {
        return value < 0.0 ? "-exp(1000)" : "exp(1000)";
    }
    return format_number(value);
}

OrderedMap<std::string, std::string> curate_parameters(
    const OrderedMap<std::string, SBMLParameter>& parameters) {
    OrderedMap<std::string, std::string> curated;
    curated.reserve(parameters.size());
    for (const auto& [pid, p] : parameters) {
        std::string val_text;
        if (std::isnan(p.value)) {
            val_text = "sqrt(-1)";
        } else if (std::isinf(p.value)) {
            val_text = p.value < 0.0 ? "-exp(1000)" : "exp(1000)";
        } else {
            val_text = format_number(p.value);
        }
        curated.insert_or_assign(standardize_name(pid), std::move(val_text));
    }
    return curated;
}

OrderedMap<std::string, std::string> curate_parameters(
    const OrderedMap<std::string, double>& parameters) {
    OrderedMap<std::string, std::string> curated;
    curated.reserve(parameters.size());
    for (const auto& [pid, v] : parameters) {
        std::string val_text;
        if (std::isnan(v)) {
            val_text = "sqrt(-1)";
        } else if (std::isinf(v)) {
            val_text = v < 0.0 ? "-exp(1000)" : "exp(1000)";
        } else {
            val_text = format_number(v);
        }
        curated.insert_or_assign(standardize_name(pid), std::move(val_text));
    }
    return curated;
}

// ---------------------------------------------------------------------------
// bngl_function
// ---------------------------------------------------------------------------

std::string bngl_function(std::string_view rule, const BnglFunctionContext& ctx) {
    const auto& compartments = ctx.compartments_ref ? *ctx.compartments_ref : ctx.compartments;
    const auto& parameter_names = ctx.parameter_names_ref ? *ctx.parameter_names_ref : ctx.parameter_names;
    const auto& assignment_rule_variables =
        ctx.assignment_rule_variables_ref ? *ctx.assignment_rule_variables_ref : ctx.assignment_rule_variables;
    const auto& observable_converted_rules =
        ctx.observable_converted_rules_ref ? *ctx.observable_converted_rules_ref : ctx.observable_converted_rules;
    const auto& species_with_conc_functions =
        ctx.species_with_conc_functions_ref ? *ctx.species_with_conc_functions_ref : ctx.species_with_conc_functions;
    const auto& sbml_to_bngl_id = ctx.sbml_to_bngl_id_ref ? *ctx.sbml_to_bngl_id_ref : ctx.sbml_to_bngl_id;
    const auto& rate_rule_variables =
        ctx.rate_rule_variables_ref ? *ctx.rate_rule_variables_ref : ctx.rate_rule_variables;
    const auto& reserved_amt_names =
        ctx.reserved_amt_names_ref ? *ctx.reserved_amt_names_ref : ctx.reserved_amt_names;
    const auto& protected_names =
        ctx.protected_names_ref ? *ctx.protected_names_ref : ctx.protected_names;

    std::string result(rule);
    std::set<std::string> local_reserved_names;
    const std::set<std::string>& reserved_names = ctx.prebuilt_amt_collision_names
        ? *ctx.prebuilt_amt_collision_names
        : (local_reserved_names = amt_collision_names(
               &reserved_amt_names,
               &sbml_to_bngl_id,
               &parameter_names,
               &compartments,
               &assignment_rule_variables,
               &rate_rule_variables));

    std::set<std::string> assignment_aliases;
    for (const auto& variable : assignment_rule_variables) {
        assignment_aliases.insert(variable);
        std::string std_var = standardize_name(variable);
        if (std_var != variable) {
            assignment_aliases.insert(std::move(std_var));
        }
    }
    std::set<std::string> rate_rule_aliases;
    for (const auto& variable : rate_rule_variables) {
        rate_rule_aliases.insert(variable);
        std::string std_var = standardize_name(variable);
        if (std_var != variable) {
            rate_rule_aliases.insert(std::move(std_var));
        }
    }

    bool is_saturation = contains_call_of_any(result, {"Sat", "MM", "Hill"}, false);

    if (!ctx.sbml_keys_all_standardized && !sbml_to_bngl_id.empty()) {
        std::set<std::string> sbml_keys;
        for (const auto& [k, _] : sbml_to_bngl_id) {
            sbml_keys.insert(k);
        }
        result = standardize_declared_id_runs(result, sbml_keys);
    }

    // Token mapping pass matching `\b([A-Za-z_][A-Za-z0-9_]*)\b`
    {
        std::string mapped_out;
        mapped_out.reserve(result.size() + 32);
        std::size_t i = 0;
        while (i < result.size()) {
            if (is_ident_start(result[i]) && (i == 0 || !is_word_char(result[i - 1]))) {
                std::size_t start = i;
                ++i;
                while (i < result.size() && is_word_char(result[i])) {
                    ++i;
                }
                const std::string_view token_sv(result.data() + start, i - start);
                if (is_followed_by_lparen(result, i)) {
                    mapped_out.append(token_sv);
                    continue;
                }
                std::string token(token_sv);
                const bool is_kw = is_bngl_lexer_keyword(token_sv);
                std::string std_tok_buf;
                if (is_kw) {
                    std_tok_buf.reserve(token_sv.size() + 3);
                    std_tok_buf.append(token_sv);
                    std_tok_buf.append("_id", 3);
                }
                const std::string& std_tok = is_kw ? std_tok_buf : token;
                const bool in_assign = !assignment_aliases.empty() &&
                    (assignment_aliases.count(token) > 0 ||
                     (is_kw && assignment_aliases.count(std_tok) > 0));
                const bool in_rate = !rate_rule_aliases.empty() &&
                    (rate_rule_aliases.count(token) > 0 ||
                     (is_kw && rate_rule_aliases.count(std_tok) > 0));
                if (in_assign && !in_rate) {
                    mapped_out.append(token);
                    continue;
                }
                if (sbml_to_bngl_id.contains(token)) {
                    const std::string& observed_name = std_tok;
                    std::string amt_name;
                    amt_name.reserve(observed_name.size() + 4);
                    amt_name.append(observed_name);
                    amt_name.append("_amt", 4);
                    const bool amt_collides =
                        !reserved_names.empty() && reserved_names.count(amt_name) > 0;
                    const bool has_conc_fn =
                        !species_with_conc_functions.empty() &&
                        species_with_conc_functions.count(observed_name) > 0;
                    if (is_saturation && has_conc_fn) {
                        mapped_out.append(amt_collides ? observed_name : amt_name);
                    } else if (has_conc_fn) {
                        mapped_out.append("_c_", 3);
                        mapped_out.append(observed_name);
                        mapped_out.append("()", 2);
                    } else {
                        mapped_out.append(amt_collides ? observed_name : amt_name);
                    }
                    continue;
                }
                if (is_kw && protected_builtin_operands().count(token) == 0) {
                    mapped_out.append(std_tok);
                    continue;
                }
                mapped_out.append(token);
            } else {
                mapped_out.push_back(result[i]);
                ++i;
            }
        }
        result = std::move(mapped_out);
    }

    result = convert_math_expression(result, protected_names);

    if (!compartments.empty()) {
        std::unordered_map<std::string, std::string> comp_map;
        for (const auto& compartment : compartments) {
            if (result.find(compartment) == std::string::npos) {
                continue;
            }
            if (assignment_rule_variables.count(compartment) == 0 &&
                assignment_rule_variables.count(standardize_name(compartment)) == 0) {
                comp_map.emplace(compartment,
                                 "__compartment_" + standardize_name(compartment) + "__");
            }
        }
        if (!comp_map.empty()) {
            result = substitute_id_map(result, comp_map, SuffixMode::NotCall);
        }
    }

    if (!ctx.reaction_dict.empty()) {
        std::unordered_map<std::string, std::string> rxn_map;
        for (const auto& [rxn_id, rxn_name] : ctx.reaction_dict) {
            if (result.find(rxn_id) != std::string::npos) {
                rxn_map.emplace(rxn_id, "netflux_" + rxn_name);
            }
        }
        if (!rxn_map.empty()) {
            result = substitute_id_map(result, rxn_map, SuffixMode::NotCall);
        }
    }

    if (!assignment_rule_variables.empty() || !rate_rule_variables.empty()) {
        std::unordered_map<std::string, std::string> rate_replace;
        std::unordered_map<std::string, std::string> assign_replace;
        std::vector<std::string> all_rule_vars;
        std::set<std::string> seen_rule_vars;
        for (const auto& v : assignment_rule_variables) {
            if (seen_rule_vars.insert(v).second) all_rule_vars.push_back(v);
        }
        for (const auto& v : rate_rule_variables) {
            if (seen_rule_vars.insert(v).second) all_rule_vars.push_back(v);
        }
        for (const auto& variable : all_rule_vars) {
            std::string standard = standardize_name(variable);
            bool is_obs_conv = observable_converted_rules.count(variable) > 0 ||
                               observable_converted_rules.count(standard) > 0;
            bool is_rate_rule = rate_rule_variables.count(variable) > 0 ||
                                rate_rule_variables.count(standard) > 0;
            std::string replacement;
            if (is_obs_conv) {
                replacement = standard;
            } else if (is_rate_rule) {
                replacement = _synthetic_amount_observable_name(standard, reserved_names);
            } else if (species_with_conc_functions.count(standard) > 0) {
                replacement = "_c_" + standard + "()";
            } else {
                replacement = standard + "()";
            }
            if (is_rate_rule) {
                rate_replace.emplace(variable, replacement);
            } else {
                assign_replace.emplace(variable, replacement);
            }
        }
        if (!rate_replace.empty()) {
            result = substitute_id_map(result, rate_replace, SuffixMode::EmptyCallOrVar);
        }
        if (!assign_replace.empty()) {
            result = substitute_id_map(result, assign_replace, SuffixMode::NotCall);
        }
    }

    std::string substrate = ctx.reactants.empty()
        ? std::string{}
        : (standardize_name(ctx.reactants[0]) + "_amt");
    if (!substrate.empty()) {
        if (result.find("Sat") != std::string::npos) {
            result = replace_nested_function(
                result, "Sat", [&](const std::vector<std::string>& args) {
                    if (args.size() == 2) {
                        return "Sat(" + join_strings(args, ", ") + ", " + substrate + ")";
                    }
                    return "Sat(" + join_strings(args, ", ") + ")";
                });
        }
        if (result.find("MM") != std::string::npos) {
            result = replace_nested_function(
                result, "MM", [&](const std::vector<std::string>& args) {
                    if (args.size() == 2) {
                        return "MM(" + join_strings(args, ", ") + ", " + substrate + ")";
                    }
                    return "MM(" + join_strings(args, ", ") + ")";
                });
        }
        if (result.find("Hill") != std::string::npos) {
            result = replace_nested_function(
                result, "Hill", [&](const std::vector<std::string>& args) {
                    if (args.size() == 3) {
                        return "Hill(" + join_strings(args, ", ") + ", " + substrate + ")";
                    }
                    return "Hill(" + join_strings(args, ", ") + ")";
                });
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Species automorphisms & symmetry factor extraction
// ---------------------------------------------------------------------------

long long _species_automorphism_count(const Species& species,
                                      std::string_view default_compartment) {
    const auto& molecules = species.molecules;
    if (molecules.empty()) {
        return 1;
    }

    std::string fallback_comp(default_compartment);
    if (fallback_comp.empty()) {
        std::set<std::string> non_empty_comps;
        for (const auto& m : molecules) {
            if (!m.compartment.empty()) {
                non_empty_comps.insert(m.compartment);
            }
        }
        if (non_empty_comps.size() == 1) {
            fallback_comp = *non_empty_comps.begin();
        }
    }

    using CompSig = std::pair<std::string, std::string>;
    if (molecules.size() == 1) {
        const auto& mol = molecules[0];
        std::map<CompSig, int> unbound_counts;
        std::map<std::string, std::vector<CompSig>> bound_by_label;
        for (const auto& comp : mol.components) {
            CompSig sig{comp.name, comp.active_state};
            if (comp.bonds.empty()) {
                unbound_counts[sig] += 1;
            } else {
                for (const auto& bond : comp.bonds) {
                    bound_by_label[bond].push_back(sig);
                }
            }
        }
        long long aut = 1;
        for (const auto& [_, count] : unbound_counts) {
            if (count > 1) aut *= factorial_int(count);
        }
        std::map<std::pair<CompSig, CompSig>, int> self_bond_counts;
        for (const auto& [_, endpoints] : bound_by_label) {
            if (endpoints.size() == 2) {
                auto a = endpoints[0];
                auto b = endpoints[1];
                if (b < a) std::swap(a, b);
                self_bond_counts[{a, b}] += 1;
                if (a == b) {
                    aut *= 2;
                }
            }
        }
        for (const auto& [_, count] : self_bond_counts) {
            if (count > 1) aut *= factorial_int(count);
        }
        return aut;
    }

    const std::size_t n = molecules.size();
    if (n > 10) {
        long long aut = 1;
        for (const auto& mol : molecules) {
            std::map<CompSig, int> unbound_counts;
            for (const auto& comp : mol.components) {
                if (comp.bonds.empty()) {
                    unbound_counts[{comp.name, comp.active_state}] += 1;
                }
            }
            for (const auto& [_, count] : unbound_counts) {
                if (count > 1) aut *= factorial_int(count);
            }
        }
        return aut;
    }

    using CompFullSig = std::tuple<std::string, std::string, std::size_t>;
    using MolSig = std::tuple<std::string, std::string, std::vector<CompFullSig>>;

    std::vector<MolSig> mol_sigs;
    mol_sigs.reserve(n);
    long long per_mol_unbound_aut = 1;
    std::map<std::string, std::vector<std::pair<int, CompSig>>> bond_endpoints;

    for (std::size_t m_idx = 0; m_idx < n; ++m_idx) {
        const auto& mol = molecules[m_idx];
        std::vector<CompFullSig> comp_sigs;
        comp_sigs.reserve(mol.components.size());
        std::map<CompSig, int> unbound_counts;
        for (const auto& comp : mol.components) {
            CompSig sig{comp.name, comp.active_state};
            std::size_t nbonds = comp.bonds.size();
            comp_sigs.emplace_back(comp.name, comp.active_state, nbonds);
            if (nbonds == 0) {
                unbound_counts[sig] += 1;
            } else {
                for (const auto& bond : comp.bonds) {
                    bond_endpoints[bond].emplace_back(static_cast<int>(m_idx), sig);
                }
            }
        }
        for (const auto& [_, count] : unbound_counts) {
            if (count > 1) per_mol_unbound_aut *= factorial_int(count);
        }
        std::sort(comp_sigs.begin(), comp_sigs.end());
        mol_sigs.emplace_back(
            mol.name,
            mol.compartment.empty() ? fallback_comp : mol.compartment,
            std::move(comp_sigs));
    }

    using EdgeSig = std::pair<CompSig, CompSig>;
    std::map<std::pair<int, int>, std::vector<EdgeSig>> raw_edges;
    long long parallel_bond_factor = 1;
    for (const auto& [_, endpoints] : bond_endpoints) {
        if (endpoints.size() != 2) continue;
        int u = endpoints[0].first;
        const CompSig& su = endpoints[0].second;
        int v = endpoints[1].first;
        const CompSig& sv = endpoints[1].second;
        raw_edges[{u, v}].emplace_back(su, sv);
        if (u != v) {
            raw_edges[{v, u}].emplace_back(sv, su);
        } else if (su == sv) {
            parallel_bond_factor *= 2;
        }
    }

    std::map<std::pair<int, int>, std::vector<EdgeSig>> edges;
    for (auto& [uv, elist] : raw_edges) {
        std::sort(elist.begin(), elist.end());
        edges[uv] = elist;
        if (uv.first <= uv.second) {
            std::map<EdgeSig, int> pair_counts;
            for (const auto& e : elist) {
                EdgeSig key = e;
                if (uv.first == uv.second && key.second < key.first) {
                    std::swap(key.first, key.second);
                }
                pair_counts[key] += 1;
            }
            for (const auto& [_, count] : pair_counts) {
                if (count > 1) parallel_bond_factor *= factorial_int(count);
            }
        }
    }

    std::map<MolSig, std::vector<int>> groups;
    for (std::size_t idx = 0; idx < n; ++idx) {
        groups[mol_sigs[idx]].push_back(static_cast<int>(idx));
    }
    bool all_unique = true;
    for (const auto& [_, members] : groups) {
        if (members.size() != 1) {
            all_unique = false;
            break;
        }
    }
    if (all_unique) {
        return per_mol_unbound_aut * parallel_bond_factor;
    }

    std::vector<int> perm(n, -1);
    std::vector<bool> used(n, false);
    long long mol_perms = 0;

    auto edge_get = [&](int a, int b) -> const std::vector<EdgeSig>* {
        auto it = edges.find({a, b});
        return it != edges.end() ? &it->second : nullptr;
    };
    auto edges_equal = [&](int a1, int b1, int a2, int b2) -> bool {
        const auto* e1 = edge_get(a1, b1);
        const auto* e2 = edge_get(a2, b2);
        if (e1 == nullptr && e2 == nullptr) return true;
        if (e1 == nullptr || e2 == nullptr) return false;
        return *e1 == *e2;
    };

    std::function<void(std::size_t)> backtrack = [&](std::size_t idx) {
        if (idx == n) {
            ++mol_perms;
            return;
        }
        int i_int = static_cast<int>(idx);
        for (int cand : groups.at(mol_sigs[idx])) {
            if (used[static_cast<std::size_t>(cand)]) continue;
            bool ok = edges_equal(i_int, i_int, cand, cand);
            if (ok) {
                for (std::size_t prev = 0; prev < idx; ++prev) {
                    if (!edges_equal(static_cast<int>(prev), i_int, perm[prev], cand)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) continue;
            perm[idx] = cand;
            used[static_cast<std::size_t>(cand)] = true;
            backtrack(idx + 1);
            used[static_cast<std::size_t>(cand)] = false;
            perm[idx] = -1;
        }
    };
    backtrack(0);
    return std::max(1LL, mol_perms) * per_mol_unbound_aut * parallel_bond_factor;
}

std::string _extract_statistical_factor(
    std::string_view rate,
    const OrderedMap<std::string, Species>& reactant_structures,
    const OrderedMap<std::string, Species>* product_structures,
    const OrderedMap<std::string, int>* reactant_counts,
    const OrderedMap<std::string, int>* product_counts) {
    long long lhs_internal_aut = 1;
    for (const auto& [species_id, species] : reactant_structures) {
        long long aut = _species_automorphism_count(species);
        int count = 1;
        if (reactant_counts) {
            auto it = reactant_counts->find(species_id);
            if (it != reactant_counts->end()) count = it->second;
        }
        if (aut > 1 && count > 0) {
            lhs_internal_aut *= pow_int_ll(aut, count);
        }
    }

    long long rhs_aut = 1;
    if (product_structures != nullptr) {
        for (const auto& [species_id, species] : *product_structures) {
            long long aut = _species_automorphism_count(species);
            int count = 1;
            if (product_counts) {
                auto it = product_counts->find(species_id);
                if (it != product_counts->end()) count = it->second;
            }
            if (count > 1) rhs_aut *= factorial_int(count);
            if (aut > 1 && count > 0) rhs_aut *= pow_int_ll(aut, count);
        }
    } else if (product_counts != nullptr) {
        for (const auto& [_, count] : *product_counts) {
            if (count > 1) rhs_aut *= factorial_int(count);
        }
    }

    long long expected = (lhs_internal_aut > 1)
        ? (lhs_internal_aut / std::gcd(lhs_internal_aut, rhs_aut))
        : 1LL;
    if (expected <= 1) {
        return std::string(rate);
    }

    // Match `^\s*\(?\s*(\d+(?:\.\d+)?)\s*\*\s*(.+?)\s*\)?\s*$`
    std::string_view s = rate;
    std::size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    bool had_lparen = false;
    if (i < s.size() && s[i] == '(') {
        had_lparen = true;
        ++i;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    std::size_t num_start = i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == num_start) return std::string(rate);
    if (i < s.size() && s[i] == '.') {
        std::size_t dot_pos = i++;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            i = dot_pos;
        } else {
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        }
    }
    std::string num_str(s.substr(num_start, i - num_start));
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= s.size() || s[i] != '*') return std::string(rate);
    ++i;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= s.size()) return std::string(rate);

    std::size_t end = s.size();
    while (end > i && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    if (had_lparen && end > i && s[end - 1] == ')') {
        --end;
        while (end > i && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    }
    std::string body = trim_copy(s.substr(i, end - i));
    if (body.empty()) return std::string(rate);

    char* endptr = nullptr;
    double coefficient = std::strtod(num_str.c_str(), &endptr);
    if (endptr != num_str.c_str() && std::abs(coefficient - static_cast<double>(expected)) < 1e-9) {
        return body;
    }
    return std::string(rate);
}

long long _bngl_reactant_symmetry_factorial(
    std::string_view species_id,
    int stoichiometry,
    const OrderedMap<std::string, int>& product_counts,
    const OrderedMap<std::string, Species>* reactant_structures,
    const OrderedMap<std::string, Species>* product_structures) {
    int r = stoichiometry;
    if (r <= 1) return 1;

    const Species* struct_ptr = nullptr;
    if (reactant_structures) {
        auto it = reactant_structures->find(std::string(species_id));
        if (it != reactant_structures->end()) {
            struct_ptr = &it->second;
        }
    }
    auto get_pcount = [&](std::string_view id) -> int {
        auto it = product_counts.find(std::string(id));
        return it != product_counts.end() ? it->second : 0;
    };

    if (struct_ptr == nullptr || struct_ptr->molecules.empty() || product_structures == nullptr) {
        int preserved = std::min(r, get_pcount(species_id));
        return factorial_int(preserved) * factorial_int(r - preserved);
    }

    using MolSig = std::pair<std::string, std::vector<std::string>>;
    auto mol_sig = [](const Molecule& mol) -> MolSig {
        std::vector<std::string> cnames;
        cnames.reserve(mol.components.size());
        for (const auto& c : mol.components) {
            cnames.push_back(c.name);
        }
        std::sort(cnames.begin(), cnames.end());
        return {mol.name, std::move(cnames)};
    };

    // DestKey: (kind_tag, p_str, copy_idx, slot_idx)  (kind_tag: 0=none, 1=single, 2=complex_sym, 3=complex_slot)
    using DestKey = std::tuple<int, std::string, int, int>;

    if (struct_ptr->molecules.size() > 1) {
        int preserved = std::min(r, get_pcount(species_id));
        int rem = r - preserved;
        if (rem <= 1) {
            return factorial_int(preserved);
        }
        std::map<MolSig, std::vector<DestKey>> slots_by_sig;
        for (const auto& [pid, raw_p_count] : product_counts) {
            int p_count = raw_p_count;
            if (pid == species_id) {
                p_count = std::max(0, p_count - preserved);
            }
            auto ps_it = product_structures->find(pid);
            if (p_count <= 0 || ps_it == product_structures->end()) {
                continue;
            }
            const Species& p_struct = ps_it->second;
            std::string p_str = p_struct.str2();
            bool is_single = p_struct.molecules.size() == 1;
            long long aut = is_single ? 1LL : _species_automorphism_count(p_struct);
            std::map<MolSig, int> sig_counts;
            for (const auto& pm : p_struct.molecules) {
                sig_counts[mol_sig(pm)] += 1;
            }
            for (int copy_idx = 0; copy_idx < p_count; ++copy_idx) {
                std::map<MolSig, int> sig_seen;
                for (const auto& pm : p_struct.molecules) {
                    MolSig sig = mol_sig(pm);
                    int k = sig_counts[sig];
                    int slot_idx = sig_seen[sig]++;
                    DestKey key;
                    if (is_single) {
                        key = DestKey{1, p_str, 0, 0};
                    } else if (k > 1 && (aut % factorial_int(k) == 0)) {
                        key = DestKey{2, p_str, copy_idx, 0};
                    } else {
                        key = DestKey{3, p_str, copy_idx, slot_idx};
                    }
                    slots_by_sig[sig].push_back(std::move(key));
                }
            }
        }
        std::map<std::vector<DestKey>, int> copy_dests;
        std::vector<MolSig> react_sigs;
        react_sigs.reserve(struct_ptr->molecules.size());
        for (const auto& m : struct_ptr->molecules) {
            react_sigs.push_back(mol_sig(m));
        }
        for (int c = 0; c < rem; ++c) {
            std::vector<DestKey> dest;
            dest.reserve(react_sigs.size());
            for (const auto& sig : react_sigs) {
                auto bucket_it = slots_by_sig.find(sig);
                if (bucket_it != slots_by_sig.end() && !bucket_it->second.empty()) {
                    dest.push_back(bucket_it->second.front());
                    bucket_it->second.erase(bucket_it->second.begin());
                } else {
                    dest.emplace_back(0, "", 0, 0);
                }
            }
            copy_dests[dest] += 1;
        }
        long long sym = factorial_int(preserved);
        for (const auto& [_, cnt] : copy_dests) {
            sym *= factorial_int(cnt);
        }
        return sym;
    }

    MolSig target_sig = mol_sig(struct_ptr->molecules[0]);
    std::map<DestKey, int> destinations;
    std::vector<std::string> ordered_pids;
    ordered_pids.reserve(product_counts.size());
    if (product_counts.contains(std::string(species_id))) {
        ordered_pids.emplace_back(species_id);
    }
    for (const auto& [pid, _] : product_counts) {
        if (pid != species_id) {
            ordered_pids.push_back(pid);
        }
    }
    int matched = 0;
    for (const auto& pid : ordered_pids) {
        if (matched >= r) break;
        int p_count = get_pcount(pid);
        auto ps_it = product_structures->find(pid);
        if (p_count <= 0 || ps_it == product_structures->end()) {
            continue;
        }
        const Species& p_struct = ps_it->second;
        int k = 0;
        for (const auto& pm : p_struct.molecules) {
            if (mol_sig(pm) == target_sig) ++k;
        }
        if (k == 0) continue;
        std::string p_str = p_struct.str2();
        if (p_struct.molecules.size() == 1) {
            int take = std::min(r - matched, p_count);
            destinations[DestKey{1, p_str, 0, 0}] += take;
            matched += take;
        } else {
            long long aut = _species_automorphism_count(p_struct);
            bool symmetric_within = k > 1 && (aut % factorial_int(k) == 0);
            for (int copy_idx = 0; copy_idx < p_count; ++copy_idx) {
                if (matched >= r) break;
                if (symmetric_within) {
                    int take = std::min(r - matched, k);
                    destinations[DestKey{2, p_str, copy_idx, 0}] += take;
                    matched += take;
                } else {
                    for (int slot_idx = 0; slot_idx < k; ++slot_idx) {
                        if (matched >= r) break;
                        destinations[DestKey{3, p_str, copy_idx, slot_idx}] += 1;
                        matched += 1;
                    }
                }
            }
        }
    }
    int deleted = std::max(0, r - matched);
    long long sym = factorial_int(deleted);
    for (const auto& [_, cnt] : destinations) {
        sym *= factorial_int(cnt);
    }
    return sym;
}

// ---------------------------------------------------------------------------
// Reversible rate splitting & numeric / zero-divisor checks
// ---------------------------------------------------------------------------

std::optional<std::pair<std::string, std::string>> _split_reversible_rate(
    std::string_view expression, bool distribute_outer_factors) {
    std::string value = trim_copy(expression);
    while (value.size() >= 2 && value.front() == '(' && value.back() == ')') {
        int depth = 0;
        bool encloses_all = true;
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (value[i] == '(') ++depth;
            else if (value[i] == ')') {
                --depth;
                if (depth == 0 && i + 1 < value.size()) {
                    encloses_all = false;
                    break;
                }
            }
        }
        if (!encloses_all || depth != 0) break;
        value = trim_copy(std::string_view(value).substr(1, value.size() - 2));
    }

    std::vector<std::string> positive;
    std::vector<std::string> negative;
    for (auto term : extract_top_level_additive_terms(value)) {
        term = trim_copy(term);
        if (!term.empty() && term[0] == '-') {
            std::string body = trim_copy(std::string_view(term).substr(1));
            if (!body.empty()) negative.push_back(std::move(body));
        } else if (!term.empty() && term[0] == '+') {
            std::string body = trim_copy(std::string_view(term).substr(1));
            if (!body.empty()) positive.push_back(std::move(body));
        } else if (!term.empty()) {
            positive.push_back(std::move(term));
        }
    }

    if (positive.empty() || negative.empty()) {
        if (!distribute_outer_factors) {
            return std::nullopt;
        }
        std::vector<std::pair<char, std::string>> factors;
        int depth = 0;
        std::size_t start = 0;
        char pending_op = '*';
        std::size_t idx = 0;
        while (idx < value.size()) {
            char ch = value[idx];
            if (ch == '(' || ch == '[') {
                ++depth;
            } else if (ch == ')' || ch == ']') {
                --depth;
            } else if (depth == 0 && (ch == '*' || ch == '/')) {
                if (ch == '*' && ((idx + 1 < value.size() && value[idx + 1] == '*') ||
                                  (idx > 0 && value[idx - 1] == '*'))) {
                    ++idx;
                    continue;
                }
                std::string part = trim_copy(std::string_view(value).substr(start, idx - start));
                if (!part.empty()) factors.emplace_back(pending_op, std::move(part));
                pending_op = ch;
                start = idx + 1;
            }
            ++idx;
        }
        std::string tail = trim_copy(std::string_view(value).substr(start));
        if (!tail.empty()) factors.emplace_back(pending_op, std::move(tail));

        if (factors.size() >= 2) {
            std::vector<std::pair<std::size_t, std::pair<std::string, std::string>>> splittable;
            for (std::size_t f_idx = 0; f_idx < factors.size(); ++f_idx) {
                if (factors[f_idx].first != '*') continue;
                auto inner = _split_reversible_rate(factors[f_idx].second, distribute_outer_factors);
                if (inner.has_value()) {
                    splittable.emplace_back(f_idx, std::move(*inner));
                }
            }
            if (splittable.size() == 1) {
                std::size_t split_idx = splittable[0].first;
                const auto& [inner_pos, inner_neg] = splittable[0].second;
                bool outer_safe = true;
                for (std::size_t f_idx = 0; f_idx < factors.size(); ++f_idx) {
                    if (f_idx == split_idx) continue;
                    char f_op = factors[f_idx].first;
                    const std::string& f_text = factors[f_idx].second;
                    if (f_op == '/') {
                        std::string stripped_f = f_text;
                        while (!stripped_f.empty() &&
                               (stripped_f.front() == '(' || stripped_f.front() == ')' ||
                                stripped_f.front() == ' ')) {
                            stripped_f.erase(stripped_f.begin());
                        }
                        while (!stripped_f.empty() &&
                               (stripped_f.back() == '(' || stripped_f.back() == ')' ||
                                stripped_f.back() == ' ')) {
                            stripped_f.pop_back();
                        }
                        if (!is_simple_ident_or_number(stripped_f)) {
                            outer_safe = false;
                            break;
                        }
                    } else {
                        if (_split_reversible_rate(f_text, false).has_value() ||
                            (!f_text.empty() && f_text[0] == '-')) {
                            outer_safe = false;
                            break;
                        }
                    }
                }
                if (outer_safe) {
                    auto rebuild_with = [&](const std::string& inner_expr) -> std::string {
                        std::string out;
                        for (std::size_t f_idx = 0; f_idx < factors.size(); ++f_idx) {
                            std::string term_text = (f_idx == split_idx)
                                ? ("(" + inner_expr + ")")
                                : factors[f_idx].second;
                            if (f_idx == 0) {
                                out += term_text;
                            } else {
                                out += std::string(" ") + factors[f_idx].first + " " + term_text;
                            }
                        }
                        return out;
                    };
                    return std::make_pair(rebuild_with(inner_pos), rebuild_with(inner_neg));
                }
            }
        }
        return std::nullopt;
    }

    auto combine = [](const std::vector<std::string>& terms) -> std::string {
        if (terms.size() == 1) return terms[0];
        std::string out;
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (i > 0) out += " + ";
            out += "(" + terms[i] + ")";
        }
        return out;
    };
    return std::make_pair(combine(positive), combine(negative));
}

ReversibleRateSplit split_reversible_rate(std::string_view rate_expression) {
    auto split = _split_reversible_rate(rate_expression);
    if (!split.has_value()) {
        return ReversibleRateSplit{false, std::string(rate_expression), "0"};
    }
    return ReversibleRateSplit{true, split->first, split->second};
}

std::optional<double> _evaluate_arithmetic(std::string_view expression) {
    std::string normalized = replace_call_prefix(expression, "if", "if_(", false);
    auto ast = parse_math_expr(normalized);
    if (!ast) return std::nullopt;
    return eval_arithmetic_node(ast, true);
}

std::optional<double> _safe_numeric_expression(
    std::string_view expression,
    const std::unordered_map<std::string, double>& variables) {
    std::string normalized = replace_call_prefix(expression, "if", "if_(", false);
    auto ast = parse_math_expr(normalized);
    if (!ast) return std::nullopt;
    return eval_safe_numeric_node(ast, variables);
}

bool _contains_static_zero_divisor(std::string_view expression) {
    auto is_numeric_only_char = [](char c) noexcept {
        return (c >= '0' && c <= '9') || c == 'e' || c == 'E' || c == '+' ||
               c == '-' || c == '*' || c == '/' || c == '^' || c == '(' ||
               c == ')' || c == '.' ||
               std::isspace(static_cast<unsigned char>(c)) != 0;
    };

    for (std::size_t pos = 0; pos < expression.size(); ++pos) {
        if (expression[pos] != '/') continue;
        std::size_t idx = pos + 1;
        while (idx < expression.size() &&
               std::isspace(static_cast<unsigned char>(expression[idx]))) {
            ++idx;
        }
        if (idx >= expression.size()) continue;
        std::size_t start = idx;
        if (expression[idx] == '(') {
            int depth = 0;
            while (idx < expression.size()) {
                if (expression[idx] == '(') ++depth;
                else if (expression[idx] == ')') {
                    --depth;
                    if (depth == 0) {
                        ++idx;
                        break;
                    }
                }
                ++idx;
            }
        } else {
            // `[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?`
            if (expression[idx] == '+' || expression[idx] == '-') ++idx;
            bool saw_digit = false;
            while (idx < expression.size() &&
                   std::isdigit(static_cast<unsigned char>(expression[idx]))) {
                saw_digit = true;
                ++idx;
            }
            if (idx < expression.size() && expression[idx] == '.') {
                ++idx;
                while (idx < expression.size() &&
                       std::isdigit(static_cast<unsigned char>(expression[idx]))) {
                    saw_digit = true;
                    ++idx;
                }
            }
            if (!saw_digit) continue;
            if (idx < expression.size() &&
                (expression[idx] == 'e' || expression[idx] == 'E')) {
                std::size_t epos = idx + 1;
                if (epos < expression.size() &&
                    (expression[epos] == '+' || expression[epos] == '-')) {
                    ++epos;
                }
                if (epos < expression.size() &&
                    std::isdigit(static_cast<unsigned char>(expression[epos]))) {
                    idx = epos;
                    while (idx < expression.size() &&
                           std::isdigit(static_cast<unsigned char>(expression[idx]))) {
                        ++idx;
                    }
                }
            }
        }
        std::string_view divisor = expression.substr(start, idx - start);
        if (divisor.empty()) continue;
        bool numeric_only = true;
        for (char c : divisor) {
            if (!is_numeric_only_char(c)) {
                numeric_only = false;
                break;
            }
        }
        if (!numeric_only) continue;
        auto val = _safe_numeric_expression(divisor, {});
        if (val.has_value() && *val == 0.0) {
            return true;
        }
    }
    return false;
}

bool _has_denominator_issue(std::string_view neutralized_rate,
                            const std::vector<std::string>& reactant_ids) {
    std::string normalized(neutralized_rate);
    for (const auto& species_id : reactant_ids) {
        std::string name = standardize_name(species_id);
        // Replace `_c_<name>()` case-insensitively
        {
            std::string needle = "_c_" + ascii_lower(name);
            std::string out;
            out.reserve(normalized.size());
            std::size_t i = 0;
            while (i < normalized.size()) {
                if (i + needle.size() <= normalized.size() &&
                    ascii_lower(std::string_view(normalized).substr(i, needle.size())) == needle &&
                    i + needle.size() + 2 <= normalized.size() &&
                    normalized[i + needle.size()] == '(' &&
                    normalized[i + needle.size() + 1] == ')') {
                    out.push_back('1');
                    i += needle.size() + 2;
                    continue;
                }
                out.push_back(normalized[i]);
                ++i;
            }
            normalized = std::move(out);
        }
        normalized = replace_word_literal(normalized, name + "_amt", "1", true);
        normalized = replace_word_literal(normalized, name, "1", true);
    }

    int depth = 0;
    std::ptrdiff_t div_idx = -1;
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        char ch = normalized[i];
        if (ch == '(' || ch == '[') ++depth;
        else if (ch == ')' || ch == ']') --depth;
        else if (ch == '/' && depth == 0) {
            div_idx = static_cast<std::ptrdiff_t>(i);
            break;
        }
    }
    if (div_idx < 0) return false;
    std::string denominator = trim_copy(
        std::string_view(normalized).substr(static_cast<std::size_t>(div_idx) + 1));
    if (denominator.find('+') == std::string::npos) return false;

    for (std::size_t i = 0; i < denominator.size(); ++i) {
        if (denominator[i] == '(' || denominator[i] == '+') {
            std::size_t p = i + 1;
            while (p < denominator.size() &&
                   std::isspace(static_cast<unsigned char>(denominator[p]))) {
                ++p;
            }
            if (p < denominator.size() && denominator[p] == '1') {
                std::size_t q = p + 1;
                while (q < denominator.size() &&
                       std::isspace(static_cast<unsigned char>(denominator[q]))) {
                    ++q;
                }
                if (q == denominator.size() || denominator[q] == '+' || denominator[q] == ')') {
                    return true;
                }
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Mass-action polynomial analysis & symbolic rate extraction
// ---------------------------------------------------------------------------

std::string _rewrite_mass_action_symbols(
    std::string_view expression,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const OrderedMap<std::string, SBMLCompartment>* /*compartments*/,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& protected_names) {
    std::string result(expression);
    if (result.empty()) return result;

    if (!species_to_compartment.empty()) {
        std::string lower_result = ascii_lower(result);
        bool has_conc = lower_result.find("_c_") != std::string::npos;
        bool has_amt = lower_result.find("_amt") != std::string::npos;
        if (has_conc || has_amt) {
            std::vector<std::pair<std::string, std::string>> ordered;
            ordered.reserve(species_to_compartment.size());
            std::unordered_map<std::string, std::string> species_names;
            for (const auto& [sid, cid] : species_to_compartment) {
                species_names.insert_or_assign(standardize_name(sid), cid);
            }
            for (const auto& kv : species_names) ordered.push_back(kv);
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first.size() != b.first.size()) {
                              return a.first.size() > b.first.size();
                          }
                          return a.first < b.first;
                      });

            if (has_conc) {
                std::unordered_map<std::string, std::string> conc_map;
                for (const auto& [name, cid] : ordered) {
                    std::string key = ascii_lower(name);
                    if (conc_map.find(key) == conc_map.end()) {
                        conc_map[key] = cid.empty()
                            ? name
                            : ("(" + name + " / __compartment_" + standardize_name(cid) + "__)");
                    }
                }
                // Match `_c_([A-Za-z0-9_]+)\s*\(\s*\)` case-insensitively
                std::string out;
                out.reserve(result.size());
                std::size_t i = 0;
                while (i < result.size()) {
                    if (i + 3 < result.size() &&
                        (result[i] == '_') &&
                        (result[i + 1] == 'c' || result[i + 1] == 'C') &&
                        (result[i + 2] == '_') &&
                        is_word_char(result[i + 3])) {
                        std::size_t id_start = i + 3;
                        std::size_t id_end = id_start;
                        while (id_end < result.size() && is_word_char(result[id_end])) {
                            ++id_end;
                        }
                        std::size_t call_end = match_empty_parens_call(result, id_end);
                        if (call_end != std::string_view::npos) {
                            std::string key = ascii_lower(
                                std::string_view(result).substr(id_start, id_end - id_start));
                            auto it = conc_map.find(key);
                            if (it != conc_map.end()) {
                                out.append(it->second);
                                i = call_end;
                                continue;
                            }
                        }
                    }
                    out.push_back(result[i]);
                    ++i;
                }
                result = std::move(out);
            }

            if (has_amt) {
                std::set<std::string> protected_lower;
                for (const auto& p : protected_names) protected_lower.insert(ascii_lower(p));
                for (const auto& [name, _] : ordered) protected_lower.insert(ascii_lower(name));
                std::unordered_map<std::string, std::string> amt_map;
                for (const auto& [name, _] : ordered) {
                    std::string low_name = ascii_lower(name);
                    if (protected_lower.count(low_name + "_amt") == 0) {
                        amt_map.try_emplace(low_name, name);
                    }
                }
                // Match `\b([A-Za-z0-9_]+)_amt\b` case-insensitively
                std::string out;
                out.reserve(result.size());
                std::size_t i = 0;
                while (i < result.size()) {
                    if (is_word_char(result[i]) && (i == 0 || !is_word_char(result[i - 1]))) {
                        std::size_t start = i;
                        while (i < result.size() && is_word_char(result[i])) ++i;
                        std::string tok = result.substr(start, i - start);
                        std::string low = ascii_lower(tok);
                        if (low.size() > 4 && low.compare(low.size() - 4, 4, "_amt") == 0) {
                            if (protected_lower.count(low) == 0) {
                                std::string stem = low.substr(0, low.size() - 4);
                                auto it = amt_map.find(stem);
                                if (it != amt_map.end()) {
                                    out.append(it->second);
                                    continue;
                                }
                            }
                        }
                        out.append(tok);
                    } else {
                        out.push_back(result[i]);
                        ++i;
                    }
                }
                result = std::move(out);
            }
        }
    }

    if (result.find('(') != std::string::npos && !assignment_rule_variables.empty()) {
        std::set<std::string> var_set;
        for (const auto& v : assignment_rule_variables) {
            var_set.insert(standardize_name(v));
        }
        if (!var_set.empty()) {
            std::string out;
            out.reserve(result.size());
            std::size_t i = 0;
            while (i < result.size()) {
                if (is_ident_start(result[i]) && (i == 0 || !is_word_char(result[i - 1]))) {
                    std::size_t start = i;
                    ++i;
                    while (i < result.size() && is_word_char(result[i])) ++i;
                    std::string tok = result.substr(start, i - start);
                    std::size_t call_end = match_empty_parens_call(result, i);
                    if (call_end != std::string_view::npos && var_set.count(tok) > 0) {
                        out.append(tok);
                        i = call_end;
                        continue;
                    }
                    out.append(tok);
                } else {
                    out.push_back(result[i]);
                    ++i;
                }
            }
            result = std::move(out);
        }
    }
    return result;
}

std::optional<Polynomial> _parse_expr_to_poly(
    std::string_view expression,
    const std::set<std::string>& state_vars,
    const std::unordered_map<std::string, std::string>& amt_token_to_var,
    const std::unordered_map<std::string, std::pair<std::string, std::string>>&
        conc_call_to_var_comp,
    std::string_view rxn_comp_id,
    std::string_view rxn_vol_name,
    int max_terms) {
    if (trim_copy(expression).empty()) {
        return std::nullopt;
    }
    auto tree = parse_math_expr(expression);
    if (!tree) {
        return std::nullopt;
    }

    std::function<bool(const MathExprPtr&)> contains_state = [&](const MathExprPtr& node) -> bool {
        if (!node) return false;
        return std::visit([&](const auto& n) -> bool {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                return false;
            } else if constexpr (std::is_same_v<T, SymbolExpr>) {
                return state_vars.count(n.name) > 0 || amt_token_to_var.count(n.name) > 0;
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                return contains_state(n.operand);
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                return contains_state(n.left) || contains_state(n.right);
            } else if constexpr (std::is_same_v<T, CompareExpr>) {
                for (const auto& o : n.operands) {
                    if (contains_state(o)) return true;
                }
                return false;
            } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
                for (const auto& v : n.values) {
                    if (contains_state(v)) return true;
                }
                return false;
            } else if constexpr (std::is_same_v<T, CallExpr>) {
                if (conc_call_to_var_comp.count(ascii_lower(n.func)) > 0 ||
                    state_vars.count(n.func) > 0) {
                    return true;
                }
                for (const auto& a : n.args) {
                    if (contains_state(a)) return true;
                }
                return false;
            } else {
                return contains_state(n.test) || contains_state(n.body) ||
                       contains_state(n.orelse);
            }
        }, node->node);
    };

    std::function<std::optional<Polynomial>(const MathExprPtr&)> walk;
    auto walk_pow = [&](const MathExprPtr& base_node,
                        const MathExprPtr& exp_node,
                        const MathExprPtr& orig_node) -> std::optional<Polynomial> {
        auto p_base = walk(base_node);
        auto p_exp = walk(exp_node);
        if (!p_base.has_value() || !p_exp.has_value()) {
            return std::nullopt;
        }
        for (const auto& [m, _] : *p_exp) {
            if (!m.empty()) return std::nullopt;
        }
        bool base_has_state = false;
        for (const auto& [m, _] : *p_base) {
            if (!m.empty()) {
                base_has_state = true;
                break;
            }
        }
        if (!base_has_state) {
            auto int_exp = ast_literal_int(exp_node);
            if (int_exp.has_value() && p_base->size() == 1 && p_base->count(PolyMonomial{}) > 0) {
                const auto& [c_base, v_base] = p_base->at(PolyMonomial{});
                if (ast_is_const(c_base, 1.0)) {
                    Polynomial out;
                    out.emplace(PolyMonomial{}, PolyTerm{make_number(1.0, "1", true), v_base * (*int_exp)});
                    return out;
                }
                if (v_base != 0) {
                    Polynomial out;
                    out.emplace(PolyMonomial{}, PolyTerm{ast_pow(c_base, exp_node), v_base * (*int_exp)});
                    return out;
                }
            }
            Polynomial out;
            out.emplace(PolyMonomial{}, PolyTerm{orig_node, 0});
            return out;
        }
        auto int_exp = ast_literal_int(exp_node);
        if (!int_exp.has_value() || *int_exp < 0 || *int_exp > 6) {
            return std::nullopt;
        }
        if (*int_exp == 0) {
            Polynomial out;
            out.emplace(PolyMonomial{}, PolyTerm{make_number(1.0, "1", true), 0});
            return out;
        }
        Polynomial acc = *p_base;
        for (int i = 0; i < *int_exp - 1; ++i) {
            auto next = poly_mul(acc, *p_base, rxn_vol_name, max_terms);
            if (!next.has_value()) return std::nullopt;
            acc = std::move(*next);
        }
        return acc;
    };

    walk = [&](const MathExprPtr& node) -> std::optional<Polynomial> {
        if (!node) return std::nullopt;
        return std::visit([&](const auto& n) -> std::optional<Polynomial> {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, NumberExpr>) {
                if (n.value == 0.0) {
                    return Polynomial{};
                }
                Polynomial out;
                out.emplace(PolyMonomial{}, PolyTerm{node, 0});
                return out;
            } else if constexpr (std::is_same_v<T, SymbolExpr>) {
                if (!rxn_vol_name.empty() && n.name == rxn_vol_name) {
                    Polynomial out;
                    out.emplace(PolyMonomial{}, PolyTerm{make_number(1.0, "1", true), 1});
                    return out;
                }
                auto ait = amt_token_to_var.find(n.name);
                if (ait != amt_token_to_var.end()) {
                    Polynomial out;
                    out.emplace(PolyMonomial{{ait->second, 1}},
                                PolyTerm{make_number(1.0, "1", true), 0});
                    return out;
                }
                if (state_vars.count(n.name) > 0) {
                    Polynomial out;
                    out.emplace(PolyMonomial{{n.name, 1}},
                                PolyTerm{make_number(1.0, "1", true), 0});
                    return out;
                }
                Polynomial out;
                out.emplace(PolyMonomial{}, PolyTerm{node, 0});
                return out;
            } else if constexpr (std::is_same_v<T, CallExpr>) {
                if (n.args.empty()) {
                    auto cit = conc_call_to_var_comp.find(ascii_lower(n.func));
                    if (cit != conc_call_to_var_comp.end()) {
                        const std::string& var = cit->second.first;
                        const std::string& comp_id = cit->second.second;
                        if (!comp_id.empty() && !rxn_comp_id.empty() &&
                            comp_id == rxn_comp_id && !rxn_vol_name.empty()) {
                            Polynomial out;
                            out.emplace(PolyMonomial{{var, 1}},
                                        PolyTerm{make_number(1.0, "1", true), -1});
                            return out;
                        }
                        if (!comp_id.empty()) {
                            MathExprPtr comp_vol =
                                make_symbol("__compartment_" + standardize_name(comp_id) + "__");
                            Polynomial out;
                            out.emplace(PolyMonomial{{var, 1}},
                                        PolyTerm{make_binop(BinOpKind::Div,
                                                            make_number(1.0, "1", true),
                                                            comp_vol),
                                                 0});
                            return out;
                        }
                        Polynomial out;
                        out.emplace(PolyMonomial{{var, 1}},
                                    PolyTerm{make_number(1.0, "1", true), 0});
                        return out;
                    }
                    if (state_vars.count(n.func) > 0) {
                        Polynomial out;
                        out.emplace(PolyMonomial{{n.func, 1}},
                                    PolyTerm{make_number(1.0, "1", true), 0});
                        return out;
                    }
                }
                if (n.func == "pow" && n.args.size() == 2) {
                    return walk_pow(n.args[0], n.args[1], node);
                }
                if (contains_state(node)) return std::nullopt;
                Polynomial out;
                out.emplace(PolyMonomial{}, PolyTerm{node, 0});
                return out;
            } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
                if (n.op == UnaryOpKind::Plus) {
                    return walk(n.operand);
                }
                if (n.op == UnaryOpKind::Minus) {
                    auto sub = walk(n.operand);
                    if (!sub.has_value()) return std::nullopt;
                    Polynomial out;
                    for (const auto& [m, t] : *sub) {
                        out.emplace(m, PolyTerm{ast_neg(t.coeff), t.vol_exp});
                    }
                    return out;
                }
                if (contains_state(node)) return std::nullopt;
                Polynomial out;
                out.emplace(PolyMonomial{}, PolyTerm{node, 0});
                return out;
            } else if constexpr (std::is_same_v<T, BinOpExpr>) {
                if (n.op == BinOpKind::Add || n.op == BinOpKind::Sub) {
                    auto left = walk(n.left);
                    auto right = walk(n.right);
                    if (!left.has_value() || !right.has_value()) return std::nullopt;
                    Polynomial result = *left;
                    bool is_sub = (n.op == BinOpKind::Sub);
                    for (const auto& [m, t] : *right) {
                        poly_add_term(result, m, is_sub ? ast_neg(t.coeff) : t.coeff,
                                      t.vol_exp, rxn_vol_name);
                        if (result.size() > static_cast<std::size_t>(max_terms)) {
                            return std::nullopt;
                        }
                    }
                    return result;
                }
                if (n.op == BinOpKind::Mul) {
                    auto left = walk(n.left);
                    auto right = walk(n.right);
                    if (!left.has_value() || !right.has_value()) return std::nullopt;
                    return poly_mul(*left, *right, rxn_vol_name, max_terms);
                }
                if (n.op == BinOpKind::Div) {
                    auto left = walk(n.left);
                    auto right = walk(n.right);
                    if (!left.has_value() || !right.has_value() || right->size() != 1) {
                        return std::nullopt;
                    }
                    const auto& [m_right, t_right] = *right->begin();
                    if (!m_right.empty()) return std::nullopt;
                    Polynomial out;
                    for (const auto& [m_left, t_left] : *left) {
                        out.emplace(m_left, PolyTerm{ast_div(t_left.coeff, t_right.coeff),
                                                     t_left.vol_exp - t_right.vol_exp});
                    }
                    return out;
                }
                if (n.op == BinOpKind::Pow) {
                    return walk_pow(n.left, n.right, node);
                }
                return std::nullopt;
            } else {
                return std::nullopt;
            }
        }, node->node);
    };

    return walk(tree);
}

std::pair<std::optional<std::string>, bool> _extract_symbolic_mass_action_rate(
    std::string_view converted_full,
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::vector<std::string>& reactants,
    const OrderedMap<std::string, std::string>& species_map,
    const OrderedMap<std::string, int>& product_counts,
    const OrderedMap<std::string, Species>* reactant_structures,
    const OrderedMap<std::string, Species>* product_structures,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& rate_rule_variables,
    const std::set<std::string>& reserved_amt_names,
    const std::set<std::string>* prebuilt_amt_collisions) {
    if (reactants.empty()) {
        return {std::nullopt, false};
    }
    for (const auto& sp_id : reactants) {
        if (!model.species.contains(sp_id)) {
            return {std::nullopt, false};
        }
    }
    std::set<std::string> reactant_comp_ids;
    for (const auto& sp_id : reactants) {
        const auto& sp = model.species.at(sp_id);
        if (!sp.compartment.empty()) {
            reactant_comp_ids.insert(sp.compartment);
        }
    }
    if (reactant_comp_ids.size() > 1) {
        return {std::nullopt, false};
    }

    std::string rxn_comp_id = _reaction_compartment_id(reaction, model);
    std::string rxn_vol_name = rxn_comp_id.empty()
        ? std::string{}
        : ("__compartment_" + standardize_name(rxn_comp_id) + "__");

    WriterModelCache* cache = active_model_cache(model);
    const bool can_use_sym_ma_cache =
        cache != nullptr &&
        cache->model_assignment_variables.has_value() &&
        cache->model_rate_rule_variables.has_value() &&
        &assignment_rule_variables == &(*cache->model_assignment_variables) &&
        &rate_rule_variables == &(*cache->model_rate_rule_variables);

    std::set<std::string> local_state_vars;
    std::unordered_map<std::string, std::string> local_amt_token_to_var;
    std::unordered_map<std::string, std::pair<std::string, std::string>>
        local_conc_call_to_var_comp;
    const std::set<std::string>* state_vars_ptr = &local_state_vars;
    const std::unordered_map<std::string, std::string>* amt_token_to_var_ptr =
        &local_amt_token_to_var;
    const std::unordered_map<std::string, std::pair<std::string, std::string>>*
        conc_call_to_var_comp_ptr = &local_conc_call_to_var_comp;

    auto populate_sym_ma_species =
        [&](std::set<std::string>& out_state_vars,
            std::unordered_map<std::string, std::string>& out_amt_token_to_var,
            std::unordered_map<std::string, std::pair<std::string, std::string>>&
                out_conc_call_to_var_comp) {
            std::set<std::string> local_amt_collisions;
            const std::set<std::string>* amt_collisions_ptr = prebuilt_amt_collisions;
            if (amt_collisions_ptr == nullptr) {
                std::set<std::string> local_param_amt;
                const auto& param_amt = cached_parameter_amt_names(model, local_param_amt);
                std::vector<std::string> local_param_names;
                const std::vector<std::string>* param_names_ptr = &local_param_names;
                if (cache != nullptr) {
                    if (!cache->parameter_amt_names_vec.has_value()) {
                        cache->parameter_amt_names_vec =
                            std::vector<std::string>(param_amt.begin(), param_amt.end());
                    }
                    param_names_ptr = &(*cache->parameter_amt_names_vec);
                } else {
                    local_param_names.assign(param_amt.begin(), param_amt.end());
                }
                std::vector<std::string> local_comp_ids;
                const auto& comp_ids = cached_compartment_ids(model, local_comp_ids);
                local_amt_collisions = amt_collision_names(
                    &reserved_amt_names,
                    &species_map,
                    param_names_ptr,
                    &comp_ids,
                    &assignment_rule_variables,
                    &rate_rule_variables);
                amt_collisions_ptr = &local_amt_collisions;
            }
            const auto& amt_collisions = *amt_collisions_ptr;
            out_amt_token_to_var.reserve(model.species.size());
            out_conc_call_to_var_comp.reserve(model.species.size());
            for (const auto& [sp_id, sp] : model.species) {
                std::string std_name = standardize_name(sp_id);
                std::string var = "__sp_" + std_name;
                out_state_vars.insert(var);
                std::string amt_name = std_name + "_amt";
                std::string amt_token = amt_collisions.count(amt_name) > 0 ? std_name : amt_name;
                out_amt_token_to_var[std::move(amt_token)] = var;
                out_conc_call_to_var_comp["_c_" + ascii_lower(std_name)] = {var, sp.compartment};
                if (assignment_rule_variables.count(sp_id) > 0 ||
                    assignment_rule_variables.count(std_name) > 0) {
                    out_state_vars.insert(std::move(std_name));
                }
            }
        };

    if (can_use_sym_ma_cache) {
        const bool dims_match =
            cache->sym_ma_species_size == model.species.size() &&
            cache->sym_ma_params_size == model.parameters.size() &&
            cache->sym_ma_comps_size == model.compartments.size() &&
            cache->sym_ma_rules_size == model.rules.size();
        if (!cache->sym_ma_state_vars.has_value() || !dims_match) {
            std::set<std::string> sv;
            std::unordered_map<std::string, std::string> atv;
            std::unordered_map<std::string, std::pair<std::string, std::string>> ccv;
            populate_sym_ma_species(sv, atv, ccv);
            cache->sym_ma_state_vars = std::move(sv);
            cache->sym_ma_amt_token_to_var = std::move(atv);
            cache->sym_ma_conc_call_to_var_comp = std::move(ccv);
            cache->sym_ma_eval_context.reset();
            cache->sym_ma_species_size = model.species.size();
            cache->sym_ma_params_size = model.parameters.size();
            cache->sym_ma_comps_size = model.compartments.size();
            cache->sym_ma_rules_size = model.rules.size();
        }
        state_vars_ptr = &(*cache->sym_ma_state_vars);
        amt_token_to_var_ptr = &(*cache->sym_ma_amt_token_to_var);
        conc_call_to_var_comp_ptr = &(*cache->sym_ma_conc_call_to_var_comp);
    } else {
        populate_sym_ma_species(
            local_state_vars, local_amt_token_to_var, local_conc_call_to_var_comp);
    }

    auto poly = _parse_expr_to_poly(
        converted_full,
        *state_vars_ptr,
        *amt_token_to_var_ptr,
        *conc_call_to_var_comp_ptr,
        rxn_comp_id,
        rxn_vol_name);
    if (!poly.has_value()) {
        return {std::nullopt, false};
    }

    OrderedMap<std::string, int> counts;
    for (const auto& sp_id : reactants) {
        counts[sp_id] += 1;
    }
    std::map<std::string, int> target_counts;
    long long sym_factor = 1;
    for (const auto& [sp_id, stoichiometry] : counts) {
        std::string var = "__sp_" + standardize_name(sp_id);
        target_counts[var] += stoichiometry;
        if (stoichiometry > 1) {
            sym_factor *= _bngl_reactant_symmetry_factorial(
                sp_id, stoichiometry, product_counts, reactant_structures, product_structures);
        }
    }
    PolyMonomial target_monomial;
    for (const auto& [var, exp] : target_counts) {
        if (exp != 0) target_monomial.emplace_back(var, exp);
    }

    if (poly->empty()) {
        return {"0", false};
    }
    auto target_it = poly->find(target_monomial);
    if (poly->size() != 1 || target_it == poly->end()) {
        return {std::nullopt, false};
    }

    MathExprPtr coeff_ast = target_it->second.coeff;
    int vol_exp = target_it->second.vol_exp;
    if (sym_factor != 1) {
        coeff_ast = ast_mul(ast_num(static_cast<double>(sym_factor)), coeff_ast);
    }
    int net_vol_exp = !rxn_vol_name.empty()
        ? (vol_exp + (static_cast<int>(reactants.size()) - 1))
        : 0;

    std::string coeff_expr = unparse_python_ast(coeff_ast);
    std::unordered_map<std::string, double> local_eval_context;
    const std::unordered_map<std::string, double>* eval_context_ptr = &local_eval_context;
    auto populate_eval_context = [&](std::unordered_map<std::string, double>& ctx_out) {
        ctx_out.reserve(1 + model.parameters.size() * 2 + model.compartments.size() * 2);
        ctx_out["__Avogadro__"] = 1.0;
        for (const auto& [pid, p] : model.parameters) {
            if (assignment_rule_variables.count(pid) > 0) continue;
            ctx_out[pid] = p.value;
            ctx_out[standardize_name(pid)] = p.value;
        }
        for (const auto& [cid, comp] : model.compartments) {
            std::string name = standardize_name(cid);
            ctx_out["__compartment_" + name + "__"] = comp.size;
            ctx_out[name] = comp.size;
        }
    };
    if (can_use_sym_ma_cache) {
        if (!cache->sym_ma_eval_context.has_value()) {
            std::unordered_map<std::string, double> ec;
            populate_eval_context(ec);
            cache->sym_ma_eval_context = std::move(ec);
        }
        eval_context_ptr = &(*cache->sym_ma_eval_context);
    } else {
        populate_eval_context(local_eval_context);
    }

    auto numeric_coeff = _safe_numeric_expression(coeff_expr, *eval_context_ptr);
    if (numeric_coeff.has_value() && *numeric_coeff < 0.0) {
        return {std::nullopt, true};
    }
    if (net_vol_exp == 0 || rxn_vol_name.empty()) {
        return {coeff_expr, false};
    }
    return {"(" + coeff_expr + ") * (" + rxn_vol_name + ")**" + std::to_string(net_vol_exp), false};
}

namespace {

std::optional<double> check_mass_action_impl(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const std::unordered_map<std::string, double>& param_values,
    const std::unordered_map<std::string, double>& comp_values,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables,
    std::optional<int> reaction_order) {
    std::set<std::string> protected_names;
    for (const auto& [k, _] : param_values) {
        protected_names.insert(standardize_name(k));
    }
    std::string rate = _rewrite_mass_action_symbols(
        rate_expression, species_to_compartment, nullptr,
        assignment_rule_variables, protected_names);
    std::string divisor = _rewrite_mass_action_symbols(
        divisor_expression, species_to_compartment, nullptr,
        assignment_rule_variables, protected_names);
    std::string volume = _rewrite_mass_action_symbols(
        volume_expression, species_to_compartment, nullptr,
        assignment_rule_variables, protected_names);

    std::unordered_map<std::string, double> base{{"__Avogadro__", 1.0}};
    for (const auto& [pid, val] : param_values) {
        base[pid] = val;
        base[standardize_name(pid)] = val;
    }
    for (const auto& [cid, size] : comp_values) {
        std::string name = standardize_name(cid);
        base["__compartment_" + name + "__"] = size;
        base[name] = size;
    }

    std::set<std::string> state_vars;
    for (const auto& [sid, _] : species_to_compartment) {
        state_vars.insert(standardize_name(sid));
    }
    for (const auto& v : assignment_rule_variables) {
        state_vars.insert(standardize_name(v));
    }

    int volume_power = std::max(0, reaction_order.value_or(1));
    std::string volume_factor = volume_power
        ? ("(" + volume + ")**" + std::to_string(volume_power))
        : "1";

    auto p_rate = _parse_expr_to_poly(rate, state_vars);
    auto p_divisor = _parse_expr_to_poly(divisor, state_vars);
    if (!p_rate.has_value() || !p_divisor.has_value() || p_divisor->size() != 1) {
        return std::nullopt;
    }
    const auto& [m_div, t_div] = *p_divisor->begin();
    if (p_rate->empty()) {
        return 0.0;
    }
    auto rit = p_rate->find(m_div);
    if (p_rate->size() != 1 || rit == p_rate->end()) {
        return std::nullopt;
    }
    std::string quotient_expr = "(" + unparse_python_ast(rit->second.coeff) + ") * (" +
                                volume_factor + ") / (" +
                                unparse_python_ast(t_div.coeff) + ")";
    auto value = _safe_numeric_expression(quotient_expr, base);
    if (!value.has_value()) {
        return std::nullopt;
    }
    std::string formatted = format_15g(*value);
    return std::strtod(formatted.c_str(), nullptr);
}

} // namespace

std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, SBMLParameter>& parameter_dict,
    const OrderedMap<std::string, SBMLCompartment>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables,
    std::optional<int> reaction_order) {
    std::unordered_map<std::string, double> pv;
    for (const auto& [k, p] : parameter_dict) pv[k] = p.value;
    std::unordered_map<std::string, double> cv;
    for (const auto& [k, c] : compartments) cv[k] = c.size;
    return check_mass_action_impl(rate_expression, divisor_expression, volume_expression,
                                  pv, cv, species_to_compartment,
                                  assignment_rule_variables, reaction_order);
}

std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, SBMLCompartment>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables,
    std::optional<int> reaction_order) {
    std::unordered_map<std::string, double> pv;
    for (const auto& [k, v] : parameter_dict) pv[k] = v;
    std::unordered_map<std::string, double> cv;
    for (const auto& [k, c] : compartments) cv[k] = c.size;
    return check_mass_action_impl(rate_expression, divisor_expression, volume_expression,
                                  pv, cv, species_to_compartment,
                                  assignment_rule_variables, reaction_order);
}

std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, double>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables,
    std::optional<int> reaction_order) {
    std::unordered_map<std::string, double> pv;
    for (const auto& [k, v] : parameter_dict) pv[k] = v;
    std::unordered_map<std::string, double> cv;
    for (const auto& [k, v] : compartments) cv[k] = v;
    return check_mass_action_impl(rate_expression, divisor_expression, volume_expression,
                                  pv, cv, species_to_compartment,
                                  assignment_rule_variables, reaction_order);
}

// ---------------------------------------------------------------------------
// Reaction rate preparation, compartment scaling & processing
// ---------------------------------------------------------------------------

namespace {

// Fast check matching _inline_reaction_fluxes's initial token presence test
// (id_runs(expr) U find_plain_identifiers(expr)) without heap set allocations
// or building model-wide rule/concentration tables when no reaction alias appears.
bool has_any_reaction_alias_token(
    std::string_view expression,
    const SBMLModel& model,
    std::optional<std::string_view> exclude_reaction_id) {
    if (model.reactions.empty() || expression.empty()) {
        return false;
    }
    std::unordered_map<std::string, std::string> local_alias_to_id;
    const std::unordered_map<std::string, std::string>* alias_to_id_ptr = &local_alias_to_id;
    if (auto* cache = active_model_cache(model)) {
        if (!cache->rxn_alias_to_id.has_value() ||
            cache->rxn_alias_reactions_size != model.reactions.size()) {
            std::unordered_map<std::string, std::string> a2id;
            std::unordered_map<std::string, std::pair<std::string, std::string>> ra;
            a2id.reserve(model.reactions.size() * 2);
            ra.reserve(model.reactions.size());
            for (const auto& [rxn_id, _] : model.reactions) {
                std::string std_id = standardize_name(rxn_id);
                ra.emplace(rxn_id, std::make_pair(rxn_id, std_id));
                a2id.try_emplace(rxn_id, rxn_id);
                a2id.try_emplace(std_id, rxn_id);
            }
            cache->rxn_alias_to_id = std::move(a2id);
            cache->rxn_aliases = std::move(ra);
            cache->rxn_alias_reactions_size = model.reactions.size();
        }
        alias_to_id_ptr = &(*cache->rxn_alias_to_id);
    } else {
        local_alias_to_id.reserve(model.reactions.size() * 2);
        for (const auto& [rxn_id, _] : model.reactions) {
            std::string std_id = standardize_name(rxn_id);
            local_alias_to_id.try_emplace(rxn_id, rxn_id);
            local_alias_to_id.try_emplace(std_id, rxn_id);
        }
    }

    std::string tok;
    auto matches_alias = [&](std::size_t start, std::size_t end) -> bool {
        tok.assign(expression.data() + start, end - start);
        auto it = alias_to_id_ptr->find(tok);
        return it != alias_to_id_ptr->end() &&
               !(exclude_reaction_id.has_value() && it->second == *exclude_reaction_id);
    };

    // Pass 1: plain identifiers (find_plain_identifiers)
    for (std::size_t i = 0; i < expression.size();) {
        if (is_ident_start(expression[i])) {
            const std::size_t start = i++;
            while (i < expression.size() && is_word_char(expression[i])) ++i;
            if (matches_alias(start, i)) return true;
        } else {
            ++i;
        }
    }
    // Pass 2: extended id runs (id_runs)
    for (std::size_t i = 0; i < expression.size();) {
        if (is_ident_start(expression[i])) {
            const std::size_t start = i++;
            bool extended = false;
            while (i < expression.size() && is_id_run_cont(expression[i])) {
                if (!is_word_char(expression[i])) extended = true;
                ++i;
            }
            if (extended && matches_alias(start, i)) return true;
        } else {
            ++i;
        }
    }
    return false;
}

std::string prepared_kinetic_math_impl(
    const SBMLReaction& reaction,
    const SBMLModel& model,
    SBMLModel* mutable_model,
    bool replace_loc_params,
    std::string_view reaction_id,
    const OrderedMap<std::pair<std::string, std::string>, int>* feature_count_overrides) {
    std::string math_expression = extend_function(
        get_kinetic_math(reaction.kinetic_law),
        model.function_definitions);
    std::string resolved_reaction_id = !reaction_id.empty()
        ? std::string(reaction_id)
        : reaction.id;

    auto record_warning = [&](std::string_view msg,
                              std::string_view cat,
                              std::string_view sev) {
        if (mutable_model != nullptr) {
            _record_import_warning(*mutable_model, msg, cat, sev);
        }
    };

    auto emit_sum_for = [&](const std::string& species_id) -> std::string {
        auto msp_it = model.multi_species_patterns.find(species_id);
        if (model.multi_executable && msp_it != model.multi_species_patterns.end() &&
            !msp_it->second.empty()) {
            std::string observable = "__multi_sum_" + standardize_name(species_id);
            auto sp_it = model.species.find(species_id);
            if (sp_it != model.species.end() && !sp_it->second.has_only_substance_units) {
                const std::string& cid = sp_it->second.compartment;
                if (!cid.empty() && model.compartments.contains(cid)) {
                    std::string volume = _current_compartment_size_expression(cid, model);
                    return "(" + observable + " / " + volume + ")";
                }
                record_warning(
                    "Multi sum representation for concentration species \"" + species_id +
                    "\" has no executable compartment size.",
                    "package:multi",
                    "dropped");
                return standardize_name(species_id);
            }
            return observable;
        }
        record_warning(
            "Multi sum representation for species \"" + species_id +
            "\" could not be lowered to a BNGL pattern observable.",
            "package:multi",
            "dropped");
        return standardize_name(species_id);
    };

    auto emit_sref_obs = [&](const std::string& sref_id,
                             const std::string& fallback_sp,
                             bool fallback_to_sum) -> std::string {
        auto sref_it = model.multi_species_ref_observables.find({resolved_reaction_id, sref_id});
        if (sref_it != model.multi_species_ref_observables.end()) {
            const auto& [ref_sp, ref_comp] = sref_it->second;
            std::string obs = "__multi_sref_" + standardize_name(resolved_reaction_id) +
                              "_" + standardize_name(sref_id);
            auto sp_it = model.species.find(ref_sp);
            if (sp_it != model.species.end() && !sp_it->second.has_only_substance_units) {
                if (!ref_comp.empty() && model.compartments.contains(ref_comp)) {
                    std::string volume = _current_compartment_size_expression(ref_comp, model);
                    return "(" + obs + " / " + volume + ")";
                }
            }
            return obs;
        }
        return fallback_to_sum ? emit_sum_for(fallback_sp) : fallback_sp;
    };

    // Expand Multi tokens (`__SBML_MULTI_*`)
    if (math_expression.find("__SBML_MULTI_") != std::string::npos) {
        auto scan_word_run = [](std::string_view text, std::size_t pos) -> std::size_t {
            if (pos >= text.size() || !is_ident_start(text[pos])) return std::string::npos;
            std::size_t end = pos + 1;
            while (end < text.size() && is_word_char(text[end])) ++end;
            return end;
        };

        std::string out;
        out.reserve(math_expression.size());
        std::size_t pos = 0;
        while (pos < math_expression.size()) {
            std::size_t hit = math_expression.find("__SBML_MULTI_", pos);
            if (hit == std::string::npos) {
                out.append(math_expression.substr(pos));
                break;
            }
            out.append(math_expression.substr(pos, hit - pos));
            std::string_view sv = math_expression;

            auto try_1arg = [&](std::string_view prefix, std::string& arg1, std::size_t& end_out) {
                if (sv.compare(hit, prefix.size(), prefix) != 0) return false;
                std::size_t start = hit + prefix.size();
                std::size_t run_end = scan_word_run(sv, start);
                if (run_end == std::string::npos || run_end - start < 3) return false;
                if (sv.compare(run_end - 2, 2, "__") != 0) return false;
                arg1.assign(sv.substr(start, run_end - 2 - start));
                end_out = run_end;
                return true;
            };
            auto try_2arg = [&](std::string_view prefix, std::string& arg1, std::string& arg2, std::size_t& end_out) {
                if (sv.compare(hit, prefix.size(), prefix) != 0) return false;
                std::size_t start = hit + prefix.size();
                std::size_t run_end = scan_word_run(sv, start);
                if (run_end == std::string::npos || run_end - start < 6) return false;
                if (sv.compare(run_end - 2, 2, "__") != 0) return false;
                std::string_view body = sv.substr(start, run_end - 2 - start);
                std::size_t sep = body.rfind("__");
                while (sep != std::string_view::npos) {
                    if (sep >= 1 && sep + 2 < body.size() && is_ident_start(body[sep + 2])) {
                        arg1.assign(body.substr(0, sep));
                        arg2.assign(body.substr(sep + 2));
                        end_out = run_end;
                        return true;
                    }
                    if (sep == 0) break;
                    sep = body.rfind("__", sep - 1);
                }
                return false;
            };

            std::string a1, a2;
            std::size_t next_pos = std::string::npos;
            if (try_2arg("__SBML_MULTI_SUMREF__", a1, a2, next_pos)) {
                out.append(emit_sref_obs(a1, a2, true));
                pos = next_pos;
            } else if (try_1arg("__SBML_MULTI_SUM__", a1, next_pos)) {
                out.append(emit_sum_for(a1));
                pos = next_pos;
            } else if (try_2arg("__SBML_MULTI_NUMREF__", a1, a2, next_pos)) {
                auto nv = model.multi_numeric_values.find(a2);
                if (nv != model.multi_numeric_values.end() && !nv->second.empty()) {
                    out.append(standardize_name(nv->second));
                } else {
                    record_warning(
                        "Multi numericValue \"" + a2 + "\" has no referenced parameter.",
                        "package:multi", "dropped");
                    out.append(standardize_name(a2));
                }
                pos = next_pos;
            } else if (try_1arg("__SBML_MULTI_NUMERIC__", a1, next_pos)) {
                auto nv = model.multi_numeric_values.find(a1);
                if (nv != model.multi_numeric_values.end() && !nv->second.empty()) {
                    out.append(standardize_name(nv->second));
                } else {
                    record_warning(
                        "Multi numericValue \"" + a1 + "\" has no referenced parameter.",
                        "package:multi", "dropped");
                    out.append(standardize_name(a1));
                }
                pos = next_pos;
            } else if (try_2arg("__SBML_MULTI_SREF__", a1, a2, next_pos)) {
                if (feature_count_overrides != nullptr) {
                    auto fco = feature_count_overrides->find({a1, a2});
                    if (fco != feature_count_overrides->end()) {
                        out.append(std::to_string(fco->second));
                        pos = next_pos;
                        continue;
                    }
                }
                auto fc_it = model.multi_feature_count_specs_json.find(
                    {resolved_reaction_id, a1 + "::" + a2});
                if (fc_it == model.multi_feature_count_specs_json.end()) {
                    fc_it = model.multi_feature_count_specs_json.find(
                        {resolved_reaction_id + "::" + a1, a2});
                }
                if (fc_it != model.multi_feature_count_specs_json.end()) {
                    auto extracted = extract_feature_count_value_from_json(fc_it->second);
                    out.append(extracted.value_or("1"));
                } else {
                    out.append(emit_sref_obs(a1, a2, false));
                }
                pos = next_pos;
            } else {
                out.append(sv.substr(hit, 13));
                pos = hit + 13;
            }
        }
        math_expression = std::move(out);
    }

    std::set<std::string> local_parameter_ids;
    if (reaction.kinetic_law.has_value()) {
        for (const auto& lp : reaction.kinetic_law->local_parameters) {
            if (lp.id.empty()) continue;
            local_parameter_ids.insert(lp.id);
            std::string replacement = replace_loc_params
                ? curated_parameter_value(model, lp.id, lp.value)
                : standardize_name(resolved_reaction_id + "_" + lp.id);
            math_expression = replace_word_literal(math_expression, lp.id, replacement);
        }
    }

    auto process_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
        for (const auto& ref : refs) {
            if (!ref.id.has_value() || ref.id->empty() ||
                local_parameter_ids.count(*ref.id) > 0) {
                continue;
            }
            if (ref.variable_stoichiometry) {
                std::string dyn = dynamic_species_reference_expression(
                    ref, model, resolved_reaction_id);
                if (dyn.empty()) {
                    record_warning(
                        "Reaction \"" + resolved_reaction_id +
                        "\" references variable stoichiometry symbol \"" + *ref.id +
                        "\" without a lowerable expression.",
                        "stoichiometry",
                        "dropped");
                    continue;
                }
                math_expression = replace_word_literal(
                    math_expression, *ref.id, "(" + dyn + ")");
                continue;
            }
            if (std::isfinite(ref.stoichiometry)) {
                math_expression = replace_word_literal(
                    math_expression, *ref.id, format_number(ref.stoichiometry));
            }
        }
    };
    process_refs(reaction.reactants);
    process_refs(reaction.products);

    if (has_any_reaction_alias_token(math_expression, model, resolved_reaction_id)) {
        std::set<std::string> assignment_variables;
        for (const auto& rule : model.rules) {
            if (rule.variable.has_value() && !rule.variable->empty() &&
                (rule.type == "assignment" || rule.type == "rate")) {
                assignment_variables.insert(*rule.variable);
            }
        }
        OrderedMap<std::string, std::string> local_smap;
        const auto& species_map = cached_species_map(model, local_smap);

        auto lowerable_species = _lowerable_species_assignment_rules(model);
        std::set<std::string> species_assignment_targets;
        for (const auto& [v, _] : lowerable_species) {
            species_assignment_targets.insert(standardize_name(v));
        }
        std::set<std::string> concentration_names;
        for (const auto& [sp_id, sp] : model.species) {
            std::string std = standardize_name(sp_id);
            if (!sp.has_only_substance_units && species_assignment_targets.count(std) == 0) {
                concentration_names.insert(std);
            }
        }
        math_expression = _inline_reaction_fluxes(
            math_expression,
            model,
            assignment_variables,
            {},
            concentration_names,
            species_map,
            replace_loc_params,
            resolved_reaction_id);
    }
    return math_expression;
}

} // namespace

std::string _prepared_kinetic_math(
    const SBMLReaction& reaction,
    SBMLModel& model,
    bool replace_loc_params,
    std::string_view reaction_id,
    const OrderedMap<std::pair<std::string, std::string>, int>* feature_count_overrides) {
    return prepared_kinetic_math_impl(reaction, model, &model, replace_loc_params,
                                      reaction_id, feature_count_overrides);
}

std::string _prepared_kinetic_math(
    const SBMLReaction& reaction,
    const SBMLModel& model,
    bool replace_loc_params,
    std::string_view reaction_id,
    const OrderedMap<std::pair<std::string, std::string>, int>* feature_count_overrides) {
    return prepared_kinetic_math_impl(reaction, model, nullptr, replace_loc_params,
                                      reaction_id, feature_count_overrides);
}

std::string _strip_compartment_rate_factors(
    std::string_view expression,
    const SBMLModel& model,
    const std::vector<std::string>& reactants,
    const std::optional<std::string>& reaction_compartment) {
    std::string result(expression);
    if (reactants.empty()) {
        return result;
    }
    bool mentions_any = false;
    for (const auto& sid : reactants) {
        if (contains_word_literal(result, standardize_name(sid))) {
            mentions_any = true;
            break;
        }
    }
    if (!mentions_any) {
        return result;
    }

    std::string target_compartment;
    std::set<std::string> reactant_compartments;
    for (const auto& sid : reactants) {
        auto it = model.species.find(sid);
        if (it != model.species.end() && !it->second.compartment.empty()) {
            reactant_compartments.insert(it->second.compartment);
        }
    }
    if (reactant_compartments.size() == 1) {
        target_compartment = *reactant_compartments.begin();
    }
    if (target_compartment.empty() && reaction_compartment.has_value()) {
        target_compartment = *reaction_compartment;
    }
    if (target_compartment.empty() || !model.compartments.contains(target_compartment)) {
        std::string trimmed = trim_copy(result);
        return trimmed.empty() ? "1" : trimmed;
    }

    std::string standardized = standardize_name(target_compartment);
    std::string comp_token = "__compartment_" + standardized + "__";
    result = strip_compartment_factor_patterns(result, comp_token, false);
    result = strip_compartment_factor_patterns(result, target_compartment, true);
    result = strip_leading_compartment_factor(result, comp_token, false);
    result = strip_leading_compartment_factor(result, target_compartment, true);

    std::string trimmed = trim_copy(result);
    return trimmed.empty() ? "1" : trimmed;
}

int _rate_law_volume_exponent(const SBMLReaction& reaction,
                              const SBMLModel& model,
                              const std::vector<std::string>& reactants,
                              std::string_view compartment_factor_shape) {
    (void)reaction;
    std::size_t order = reactants.size();
    if (order == 0) {
        return 0;
    }
    int amount_operands = 0;
    for (const auto& sid : reactants) {
        auto it = model.species.find(sid);
        if (it == model.species.end()) {
            return 0;
        }
        if (it->second.has_only_substance_units) {
            ++amount_operands;
        }
    }
    int explicit_exp = 0;
    if (compartment_factor_shape == "multiplicative") explicit_exp = 1;
    else if (compartment_factor_shape == "divisive") explicit_exp = -1;
    return amount_operands - 1 + explicit_exp;
}

std::string _volume_scaled_mass_action_constant(
    double mass_action_constant,
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::vector<std::string>& reactants,
    bool complete_flux,
    std::string_view compartment_factor_shape,
    bool law_references_other_compartment) {
    std::string constant = format_number(mass_action_constant);
    if (complete_flux || law_references_other_compartment) {
        return constant;
    }
    int exponent = _rate_law_volume_exponent(
        reaction, model, reactants, compartment_factor_shape);
    if (exponent == 0) {
        return constant;
    }
    std::string volume = _reaction_volume_expression(reaction, model);
    if (volume == "1") {
        return constant;
    }
    return "(" + constant + ") * (" + volume + ")**" + std::to_string(exponent);
}

std::string _reaction_compartment_id(const SBMLReaction& reaction, const SBMLModel& model) {
    const std::vector<SBMLSpeciesReference>* groups[2] = {&reaction.reactants, &reaction.products};
    for (const auto* refs : groups) {
        std::vector<std::string> participant_comps;
        for (const auto& ref : *refs) {
            if (is_ghost_empty_set(ref.species, &model)) continue;
            auto sp_it = model.species.find(ref.species);
            if (sp_it != model.species.end() && !sp_it->second.compartment.empty()) {
                const std::string& comp = sp_it->second.compartment;
                if (model.compartments.contains(comp) &&
                    std::find(participant_comps.begin(), participant_comps.end(), comp) ==
                        participant_comps.end()) {
                    participant_comps.push_back(comp);
                }
            }
        }
        if (!participant_comps.empty()) {
            return participant_comps.front();
        }
    }
    if (!reaction.compartment.has_value() || reaction.compartment->empty() ||
        !model.compartments.contains(*reaction.compartment)) {
        return {};
    }
    return *reaction.compartment;
}

std::string _reaction_volume_expression(const SBMLReaction& reaction, const SBMLModel& model) {
    std::string cid = _reaction_compartment_id(reaction, model);
    if (cid.empty()) {
        return "1";
    }
    return "__compartment_" + standardize_name(cid) + "__";
}

bool _requires_explicit_compartment_flux(const SBMLReaction& reaction, const SBMLModel& model) {
    std::set<std::string> compartment_ids;
    if (reaction.compartment.has_value() && !reaction.compartment->empty()) {
        compartment_ids.insert(*reaction.compartment);
    }
    auto add_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
        for (const auto& ref : refs) {
            auto it = model.species.find(ref.species);
            if (it != model.species.end() && !it->second.compartment.empty()) {
                compartment_ids.insert(it->second.compartment);
            }
        }
    };
    add_refs(reaction.reactants);
    add_refs(reaction.products);

    std::set<std::string> variable_compartments;
    for (const auto& rule : _assignment_rules_for_writer(model)) {
        if (rule.variable.has_value() && model.compartments.contains(*rule.variable) &&
            (rule.type == "assignment" || rule.type == "rate")) {
            variable_compartments.insert(*rule.variable);
        }
    }
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && model.compartments.contains(*rule.variable) &&
            (rule.type == "assignment" || rule.type == "rate")) {
            variable_compartments.insert(*rule.variable);
        }
    }
    for (const auto& cid : compartment_ids) {
        if (variable_compartments.count(cid) > 0) {
            return true;
        }
        auto cit = model.compartments.find(cid);
        if (cit != model.compartments.end()) {
            double dims = cit->second.spatial_dimensions;
            if (dims != 2.0 && dims != 3.0) {
                return true;
            }
        }
    }
    return false;
}

std::string _rate_for_reaction(
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::optional<std::string>& conversion_factor,
    const std::set<std::string>& observable_converted_rules,
    const OrderedMap<std::string, Species>* reactant_structures,
    const std::vector<std::string>* reactant_ids,
    const std::optional<std::string>& prepared_math,
    bool replace_loc_params,
    bool complete_flux,
    const std::set<std::string>& synthetic_rate_rule_variables) {
    std::set<std::string> local_protected_names;
    const std::set<std::string>* protected_names_ptr = &local_protected_names;
    if (auto* cache = active_model_cache(model)) {
        if (!cache->protected_math_names.has_value()) {
            (void)_protected_math_names(model);
        }
        protected_names_ptr = &(*cache->protected_math_names);
    } else {
        local_protected_names = _protected_math_names(model);
    }
    const std::set<std::string>& protected_names = *protected_names_ptr;
    auto apply_conversion = [&](std::string rate) -> std::string {
        if (!conversion_factor.has_value()) {
            return rate;
        }
        return *conversion_factor + " * (" + rate + ")";
    };

    std::string math = prepared_math.has_value()
        ? *prepared_math
        : _prepared_kinetic_math(reaction, model, replace_loc_params);
    if (trim_copy(math).empty()) {
        return apply_conversion(resolve_missing_kinetic_rate_fallback());
    }

    std::vector<std::string> reactants = reactant_ids
        ? *reactant_ids
        : _reaction_species_ids(reaction.reactants, &model);
    bool requires_explicit_compartment_flux =
        _requires_explicit_compartment_flux(reaction, model);

    OrderedMap<std::string, std::string> local_smap;
    bool species_map_all_std = false;
    const auto& species_map = cached_species_map(model, local_smap, &species_map_all_std);
    std::set<std::string> local_event_targets;
    const auto& event_parameter_targets =
        cached_event_parameter_targets(model, local_event_targets);
    std::vector<std::string> local_compartment_ids;
    const auto& compartment_ids = cached_compartment_ids(model, local_compartment_ids);

    std::set<std::string> local_assignment_vars;
    std::set<std::string> local_rate_rule_vars;
    std::set<std::string> local_concentration_names;
    const std::set<std::string>* base_assignment_vars = &local_assignment_vars;
    const std::set<std::string>* base_rate_rule_vars = &local_rate_rule_vars;
    const std::set<std::string>* concentration_names_ptr = &local_concentration_names;
    const std::set<std::string>* cached_amt_collisions = nullptr;

    auto populate_rate_sets = [&](std::set<std::string>& assign_out,
                                  std::set<std::string>& rate_out,
                                  std::set<std::string>& conc_out) {
        for (const auto& rule : _assignment_rules_for_writer(model)) {
            if (rule.variable.has_value() && !rule.variable->empty() &&
                (rule.type == "assignment" || rule.type == "rate")) {
                assign_out.insert(*rule.variable);
            }
        }
        for (const auto& rule : model.rules) {
            if (rule.variable.has_value() && !rule.variable->empty()) {
                if (rule.type == "assignment" || rule.type == "rate") {
                    assign_out.insert(*rule.variable);
                }
                if (rule.type == "rate") {
                    rate_out.insert(standardize_name(*rule.variable));
                }
            }
        }
        auto lowerable_species = _lowerable_species_assignment_rules(model);
        std::set<std::string> lowerable_species_std;
        for (const auto& [v, _] : lowerable_species) {
            lowerable_species_std.insert(standardize_name(v));
        }
        for (const auto& [sp_id, sp] : model.species) {
            if (!sp.has_only_substance_units) {
                std::string std_id = standardize_name(sp_id);
                if (lowerable_species_std.count(std_id) == 0) {
                    conc_out.insert(std::move(std_id));
                }
            }
        }
    };

    if (auto* cache = active_model_cache(model)) {
        if (!cache->model_assignment_variables.has_value() ||
            cache->rate_cache_species_size != model.species.size() ||
            cache->rate_cache_rules_size != model.rules.size()) {
            std::set<std::string> assign_vars, rate_vars, conc_names;
            populate_rate_sets(assign_vars, rate_vars, conc_names);
            cache->model_assignment_variables = std::move(assign_vars);
            cache->model_rate_rule_variables = std::move(rate_vars);
            cache->concentration_names = std::move(conc_names);
            cache->amt_collision_names_cache.reset();
            cache->sym_ma_state_vars.reset();
            cache->sym_ma_eval_context.reset();
            cache->rate_cache_species_size = model.species.size();
            cache->rate_cache_rules_size = model.rules.size();
        }
        base_assignment_vars = &(*cache->model_assignment_variables);
        base_rate_rule_vars = &(*cache->model_rate_rule_variables);
        concentration_names_ptr = &(*cache->concentration_names);
    } else {
        populate_rate_sets(local_assignment_vars, local_rate_rule_vars, local_concentration_names);
    }

    std::set<std::string> merged_assignment_vars;
    std::set<std::string> merged_rate_rule_vars;
    const std::set<std::string>& assignment_variables = synthetic_rate_rule_variables.empty()
        ? *base_assignment_vars
        : [&]() -> const std::set<std::string>& {
              merged_assignment_vars = *base_assignment_vars;
              for (const auto& v : synthetic_rate_rule_variables) {
                  merged_assignment_vars.insert(v);
              }
              return merged_assignment_vars;
          }();
    const std::set<std::string>& rate_rule_variables = synthetic_rate_rule_variables.empty()
        ? *base_rate_rule_vars
        : [&]() -> const std::set<std::string>& {
              merged_rate_rule_vars = *base_rate_rule_vars;
              for (const auto& v : synthetic_rate_rule_variables) {
                  merged_rate_rule_vars.insert(standardize_name(v));
                  merged_rate_rule_vars.insert(v);
              }
              return merged_rate_rule_vars;
          }();
    const std::set<std::string>& concentration_names = *concentration_names_ptr;

    auto references_event_parameter = [&](std::string_view expression) -> bool {
        for (const auto& ident : event_parameter_targets) {
            if (contains_word_literal(expression, ident)) {
                return true;
            }
        }
        return false;
    };

    OrderedMap<std::string, int> reactant_counts;
    for (const auto& sp_id : reactants) {
        reactant_counts[sp_id] += 1;
    }
    OrderedMap<std::string, int> product_counts;
    for (const auto& ref : reaction.products) {
        if (!is_ghost_empty_set(ref.species, &model)) {
            int stoich = std::max(0, static_cast<int>(std::llround(ref.stoichiometry)));
            if (stoich > 0) {
                product_counts[ref.species] += stoich;
            }
        }
    }

    OrderedMap<std::string, Species> filtered_reactant_structures;
    OrderedMap<std::string, Species> filtered_product_structures;
    const OrderedMap<std::string, Species>* react_structs_ptr = nullptr;
    const OrderedMap<std::string, Species>* prod_structs_ptr = nullptr;
    if (reactant_structures != nullptr) {
        for (const auto& [sp_id, _] : reactant_counts) {
            if (auto sit = reactant_structures->find(sp_id); sit != reactant_structures->end()) {
                filtered_reactant_structures.insert_or_assign(sp_id, sit->second);
            }
        }
        for (const auto& [sp_id, _] : product_counts) {
            if (auto sit = reactant_structures->find(sp_id); sit != reactant_structures->end()) {
                filtered_product_structures.insert_or_assign(sp_id, sit->second);
            }
        }
        react_structs_ptr = &filtered_reactant_structures;
        prod_structs_ptr = &filtered_product_structures;
    }

    std::string reaction_compartment_id = _reaction_compartment_id(reaction, model);
    std::string comp_factor_shape =
        compartment_factor_shape(math, reaction_compartment_id);
    bool law_refs_other_comp =
        law_references_compartment(math, model, reaction_compartment_id);
    bool has_saturation = contains_call_of_any(math, {"Sat", "MM", "Hill"}, false);
    bool functional = is_functional_rate_expression(math);

    if (react_structs_ptr != nullptr && !react_structs_ptr->empty()) {
        math = _extract_statistical_factor(
            convert_math_expression(math, protected_names),
            *react_structs_ptr,
            prod_structs_ptr,
            &reactant_counts,
            &product_counts);
    }

    bool multi_sum_rate = (math.find("__multi_sum_") != std::string::npos) ||
                          (math.find("__multi_sref_") != std::string::npos);
    std::string compartment_stripped_math = multi_sum_rate
        ? math
        : _strip_compartment_rate_factors(math, model, reactants, reaction.compartment);

    std::set<std::string> reactant_names;
    for (const auto& sp_id : reactants) {
        reactant_names.insert(standardize_name(sp_id));
    }

    const std::string& classification_math = compartment_stripped_math;
    std::vector<std::string> class_toks_vec = find_plain_identifiers(classification_math);
    std::set<std::string> classification_tokens(class_toks_vec.begin(), class_toks_vec.end());
    std::set<std::string> local_reserved_names;
    const auto& reserved_names = cached_reserved_model_names(model, local_reserved_names);
    std::set<std::string> local_reserved_lower;
    const auto& reserved_lower =
        cached_reserved_model_names_lower(model, local_reserved_lower, &reserved_names);
    std::set<std::string> classification_tokens_lower;
    for (const auto& t : classification_tokens) {
        classification_tokens_lower.insert(ascii_lower(t));
    }
    std::set<std::string> classification_calls_lower;
    for (const auto& c : find_call_site_names(classification_math)) {
        classification_calls_lower.insert(ascii_lower(c));
    }

    auto references_species_in_classification = [&](std::string_view sp_id) -> bool {
        std::string standardized = standardize_name(sp_id);
        std::string low = ascii_lower(standardized);
        std::string amt_low = low + "_amt";
        return classification_tokens.count(standardized) > 0 ||
               classification_calls_lower.count("_c_" + low) > 0 ||
               (reserved_lower.count(amt_low) == 0 &&
                classification_tokens_lower.count(amt_low) > 0);
    };

    auto references_species = [&](std::string_view expr, std::string_view sp_id) -> bool {
        std::string standardized = standardize_name(sp_id);
        std::string low = ascii_lower(standardized);
        auto toks = find_plain_identifiers(expr);
        for (const auto& t : toks) {
            if (t == standardized) return true;
        }
        std::string amt_low = low + "_amt";
        if (reserved_lower.count(amt_low) == 0) {
            for (const auto& t : toks) {
                if (ascii_lower(t) == amt_low) return true;
            }
        }
        std::string conc_call = "_c_" + low;
        for (const auto& cname : find_call_site_names(expr)) {
            if (ascii_lower(cname) == conc_call) return true;
        }
        return false;
    };

    bool has_missing_reactant = false;
    if (!reactants.empty()) {
        std::set<std::string> unique_reactants(reactants.begin(), reactants.end());
        for (const auto& sp_id : unique_reactants) {
            if (!references_species_in_classification(sp_id)) {
                has_missing_reactant = true;
                break;
            }
        }
    }

    std::unordered_map<std::string, std::string> local_std_to_std;
    std::unordered_map<std::string, std::string> local_amt_to_std;
    std::unordered_map<std::string, std::string> local_conc_to_std;
    const std::unordered_map<std::string, std::string>* std_to_std_ptr = &local_std_to_std;
    const std::unordered_map<std::string, std::string>* amt_to_std_ptr = &local_amt_to_std;
    const std::unordered_map<std::string, std::string>* conc_to_std_ptr = &local_conc_to_std;

    if (auto* cache = active_model_cache(model)) {
        if (!cache->std_to_std.has_value()) {
            std::unordered_map<std::string, std::string> s2s, a2s, c2s;
            for (const auto& [sp_id, _] : model.species) {
                std::string std = standardize_name(sp_id);
                std::string low = ascii_lower(std);
                s2s[std] = std;
                if (reserved_lower.count(low + "_amt") == 0) {
                    a2s[low + "_amt"] = std;
                }
                c2s["_c_" + low] = std;
            }
            cache->std_to_std = std::move(s2s);
            cache->amt_to_std = std::move(a2s);
            cache->conc_to_std = std::move(c2s);
        }
        std_to_std_ptr = &(*cache->std_to_std);
        amt_to_std_ptr = &(*cache->amt_to_std);
        conc_to_std_ptr = &(*cache->conc_to_std);
    } else {
        for (const auto& [sp_id, _] : model.species) {
            std::string std = standardize_name(sp_id);
            std::string low = ascii_lower(std);
            local_std_to_std[std] = std;
            if (reserved_lower.count(low + "_amt") == 0) {
                local_amt_to_std[low + "_amt"] = std;
            }
            local_conc_to_std["_c_" + low] = std;
        }
    }

    bool has_nonreactant_species = false;
    for (const auto& tok : classification_tokens) {
        auto it = std_to_std_ptr->find(tok);
        if (it != std_to_std_ptr->end() && reactant_names.count(it->second) == 0) {
            has_nonreactant_species = true;
            break;
        }
    }
    if (!has_nonreactant_species) {
        for (const auto& tok : classification_tokens_lower) {
            auto it = amt_to_std_ptr->find(tok);
            if (it != amt_to_std_ptr->end() && reactant_names.count(it->second) == 0) {
                has_nonreactant_species = true;
                break;
            }
        }
    }
    if (!has_nonreactant_species) {
        for (const auto& tok : classification_calls_lower) {
            auto it = conc_to_std_ptr->find(tok);
            if (it != conc_to_std_ptr->end() && reactant_names.count(it->second) == 0) {
                has_nonreactant_species = true;
                break;
            }
        }
    }

    bool nonlinear = multi_sum_rate ||
                     has_saturation ||
                     (classification_math.find('/') != std::string::npos) ||
                     functional ||
                     has_nonreactant_species ||
                     has_missing_reactant ||
                     requires_explicit_compartment_flux ||
                     has_negative_power_literal(classification_math);

    std::string original_math = math;
    if (!nonlinear) {
        math = compartment_stripped_math;
    }

    std::set<std::string> local_param_amt;
    const auto& param_amt = cached_parameter_amt_names(model, local_param_amt);
    std::vector<std::string> local_param_names;
    const std::vector<std::string>* param_names_ptr = &local_param_names;
    if (auto* cache = active_model_cache(model)) {
        if (!cache->parameter_amt_names_vec.has_value()) {
            cache->parameter_amt_names_vec =
                std::vector<std::string>(param_amt.begin(), param_amt.end());
        }
        param_names_ptr = &(*cache->parameter_amt_names_vec);
    } else {
        local_param_names.assign(param_amt.begin(), param_amt.end());
    }
    std::set<std::string> local_reserved_amt;
    const auto& reserved_amt = cached_reserved_model_amt_names(model, local_reserved_amt);

    if (synthetic_rate_rule_variables.empty()) {
        if (auto* cache = active_model_cache(model)) {
            if (!cache->amt_collision_names_cache.has_value()) {
                cache->amt_collision_names_cache = amt_collision_names(
                    &reserved_amt,
                    &species_map,
                    param_names_ptr,
                    &compartment_ids,
                    &assignment_variables,
                    &rate_rule_variables);
            }
            cached_amt_collisions = &(*cache->amt_collision_names_cache);
        }
    }

    BnglFunctionContext fn_ctx;
    fn_ctx.function_title = reaction.name.empty() ? reaction.id : reaction.name;
    fn_ctx.reactants = reactants;
    fn_ctx.compartments_ref = &compartment_ids;
    fn_ctx.parameter_names_ref = param_names_ptr;
    fn_ctx.assignment_rule_variables_ref = &assignment_variables;
    fn_ctx.observable_converted_rules_ref = &observable_converted_rules;
    fn_ctx.species_with_conc_functions_ref = &concentration_names;
    fn_ctx.sbml_to_bngl_id_ref = &species_map;
    fn_ctx.rate_rule_variables_ref = &rate_rule_variables;
    fn_ctx.reserved_amt_names_ref = &reserved_amt;
    fn_ctx.protected_names_ref = &protected_names;
    fn_ctx.prebuilt_amt_collision_names = cached_amt_collisions;
    fn_ctx.sbml_keys_all_standardized = species_map_all_std;
    std::string converted_full = bngl_function(
        convert_math_expression(original_math, protected_names), fn_ctx);

    if (enable_mass_action_check() &&
        !complete_flux &&
        !reactants.empty() &&
        !functional &&
        !has_saturation &&
        !multi_sum_rate &&
        !has_nonreactant_species &&
        !requires_explicit_compartment_flux &&
        model.reactions.size() < mass_action_skip_min_reactions() &&
        converted_full.size() < mass_action_skip_expr_len() &&
        !contains_call_of_any(converted_full, {"time"}, false) &&
        !references_event_parameter(converted_full)) {
        auto [symbolic_rate, is_negative_ma] = _extract_symbolic_mass_action_rate(
            converted_full,
            reaction,
            model,
            reactants,
            species_map,
            product_counts,
            react_structs_ptr,
            prod_structs_ptr,
            assignment_variables,
            rate_rule_variables,
            reserved_amt,
            cached_amt_collisions);
        if (is_negative_ma) {
            return apply_conversion(converted_full);
        }
        if (symbolic_rate.has_value()) {
            return apply_conversion(*symbolic_rate);
        }
    }

    if (nonlinear) {
        std::string converted_function = bngl_function(
            convert_math_expression(math, protected_names), fn_ctx);
        if (functional && !reactants.empty() && !requires_explicit_compartment_flux) {
            auto [stripped_func, did_strip_func] =
                strip_explicit_reactant_factors_checked(converted_function, reactants);
            if (did_strip_func) {
                auto corrected_func = apply_stripped_reactant_volume_correction(
                    stripped_func, reaction, model, reactants);
                if (corrected_func.has_value()) {
                    converted_function = std::move(*corrected_func);
                }
            }
        }
        return apply_conversion(converted_function);
    }

    std::string converted = convert_math_expression(math, protected_names);
    auto [stripped_candidate, did_strip_converted] =
        strip_mass_action_factors_checked(converted, reactants);
    bool retains_reactants = false;
    for (const auto& sp_id : reactants) {
        if (references_species(stripped_candidate, sp_id)) {
            retains_reactants = true;
            break;
        }
    }

    bool needs_post_strip_correction = false;
    std::string stripped;
    if (retains_reactants) {
        std::string full_converted = convert_math_expression(original_math, protected_names);
        auto [stripped_full, did_strip_full] =
            strip_mass_action_factors_checked(full_converted, reactants);
        if (did_strip_full && !complete_flux && !requires_explicit_compartment_flux &&
            !law_refs_other_comp &&
            apply_stripped_reactant_volume_correction("1", reaction, model, reactants).has_value()) {
            stripped = stripped_full;
            needs_post_strip_correction = true;
        } else {
            stripped = full_converted;
        }
    } else {
        stripped = stripped_candidate;
        if (!complete_flux && !law_refs_other_comp && did_strip_converted) {
            int exponent = _rate_law_volume_exponent(
                reaction, model, reactants, comp_factor_shape);
            std::string rate_volume = _reaction_volume_expression(reaction, model);
            if (exponent != 0 && rate_volume != "1") {
                stripped = "(" + stripped + ") * (" + rate_volume + ")**" +
                           std::to_string(exponent);
            }
        }
    }

    std::string rendered_rate = bngl_function(stripped, fn_ctx);
    if (needs_post_strip_correction) {
        auto corrected = apply_stripped_reactant_volume_correction(
            rendered_rate, reaction, model, reactants);
        if (corrected.has_value()) {
            rendered_rate = std::move(*corrected);
        }
    }
    return apply_conversion(rendered_rate);
}

bool _rate_requires_total_rate(
    std::string_view rate,
    const std::vector<std::string>& reactant_ids,
    const std::optional<std::string>& source_rate,
    const std::set<std::string>& known_species_names) {
    auto split_or_single = [](std::string_view expr) -> std::vector<std::string> {
        auto sp = _split_reversible_rate(expr);
        if (sp.has_value()) {
            return {sp->first, sp->second};
        }
        return {std::string(expr)};
    };

    std::vector<std::string> parts = split_or_single(rate);
    if (reactant_ids.empty()) {
        return true;
    }

    bool saw_dynamic_part = false;
    std::vector<std::string> source_parts;
    if (source_rate.has_value() && !source_rate->empty()) {
        source_parts = split_or_single(*source_rate);
    }

    for (std::size_t index = 0; index < parts.size(); ++index) {
        const std::string& part = parts[index];
        std::string source_part = source_parts.empty()
            ? std::string{}
            : source_parts[std::min(index, source_parts.size() - 1)];

        bool source_has_reactant = false;
        if (!source_part.empty()) {
            for (const auto& sp_id : reactant_ids) {
                if (expression_mentions_species(source_part, sp_id)) {
                    source_has_reactant = true;
                    break;
                }
            }
        }
        bool lowered_has_reactant = false;
        for (const auto& sp_id : reactant_ids) {
            if (expression_mentions_species(part, sp_id)) {
                lowered_has_reactant = true;
                break;
            }
        }

        if (!source_parts.empty()) {
            if (!source_has_reactant) {
                return true;
            }
            bool count_dropped = false;
            for (const auto& sp_id : reactant_ids) {
                bool allow_amt =
                    known_species_names.count(standardize_name(sp_id) + "_amt") == 0;
                if (count_species_mentions(source_part, sp_id, allow_amt) >
                    count_species_mentions(part, sp_id, allow_amt)) {
                    count_dropped = true;
                    break;
                }
            }
            if (count_dropped) {
                continue;
            }
            if (lowered_has_reactant) {
                return true;
            }
            continue;
        }

        if (_evaluate_arithmetic(convert_math_expression(part)).has_value()) {
            continue;
        }
        saw_dynamic_part = true;
        if (lowered_has_reactant) {
            return true;
        }
    }
    return saw_dynamic_part;
}

namespace {

ProcessedRate process_reaction_rate_impl(
    const SBMLReaction& reaction,
    std::string_view reaction_id,
    const SBMLModel& model,
    SBMLModel* mutable_model,
    const ProcessReactionRateOptions& options) {
    WriterModelCacheScope writer_cache_scope(model);

    std::string prepared_math = prepared_kinetic_math_impl(
        reaction,
        model,
        mutable_model,
        options.replace_loc_params,
        reaction_id,
        options.feature_count_overrides.empty() ? nullptr : &options.feature_count_overrides);

    bool multi_reactant_compartments = false;
    if (reaction.reactants.size() > 1) {
        const std::string* first_comp = nullptr;
        for (const auto& ref : reaction.reactants) {
            auto it = model.species.find(ref.species);
            if (it != model.species.end()) {
                if (first_comp == nullptr) {
                    first_comp = &it->second.compartment;
                } else if (*first_comp != it->second.compartment) {
                    multi_reactant_compartments = true;
                    break;
                }
            }
        }
    }

    if (multi_reactant_compartments) {
        std::string rate_name;
        auto rf_it = model.reaction_rate_functions.find(reaction.id);
        if (rf_it != model.reaction_rate_functions.end()) {
            rate_name = rf_it->second;
        }
        std::string full_rate;
        if (!rate_name.empty()) {
            full_rate = options.conversion_factor.has_value()
                ? (*options.conversion_factor + " * (" + rate_name + "())")
                : (rate_name + "()");
        } else {
            full_rate = _rate_for_reaction(
                reaction,
                model,
                options.conversion_factor,
                options.observable_converted_rules,
                options.reactant_structures,
                nullptr,
                prepared_math,
                options.replace_loc_params,
                false,
                options.synthetic_rate_rule_variables);
        }
        return ProcessedRate{full_rate, true, true, true, false, false};
    }

    WriterModelCache& wcache = writer_cache_scope.cache();
    if (!wcache.known_species_names.has_value() ||
        wcache.known_species_names_size != model.species.size()) {
        std::set<std::string> names;
        for (const auto& [sid, _] : model.species) {
            names.insert(standardize_name(sid));
        }
        wcache.known_species_names = std::move(names);
        wcache.known_species_names_size = model.species.size();
    }
    const std::set<std::string>& known_species_names = *wcache.known_species_names;

    std::vector<std::string> forward_ids = _reaction_species_ids(reaction.reactants, &model);

    if (trim_copy(prepared_math).empty()) {
        std::string rate = _rate_for_reaction(
            reaction,
            model,
            options.conversion_factor,
            options.observable_converted_rules,
            options.reactant_structures,
            nullptr,
            prepared_math,
            options.replace_loc_params,
            false,
            options.synthetic_rate_rule_variables);
        bool is_tr = _rate_requires_total_rate(
            rate, forward_ids, prepared_math, known_species_names);
        return ProcessedRate{rate, reaction.reversible, false, is_tr, false, false};
    }

    std::optional<std::pair<std::string, std::string>> split;
    if (reaction.reversible) {
        if (!wcache.protected_math_names.has_value()) {
            (void)_protected_math_names(model);
        }
        std::string converted_prepared =
            convert_math_expression(prepared_math, *wcache.protected_math_names);
        split = _split_reversible_rate(converted_prepared, model.multi_executable);
    }

    if (!split.has_value()) {
        std::string rate = _rate_for_reaction(
            reaction,
            model,
            options.conversion_factor,
            options.observable_converted_rules,
            options.reactant_structures,
            nullptr,
            prepared_math,
            options.replace_loc_params,
            false,
            options.synthetic_rate_rule_variables);
        bool is_tr = _rate_requires_total_rate(
            rate, forward_ids, prepared_math, known_species_names);
        return ProcessedRate{rate, reaction.reversible, false, is_tr, false, false};
    }

    std::vector<std::string> reverse_ids = _reaction_species_ids(reaction.products, &model);
    std::string forward_rate = _rate_for_reaction(
        reaction,
        model,
        options.conversion_factor,
        options.observable_converted_rules,
        options.reactant_structures,
        &forward_ids,
        split->first,
        options.replace_loc_params,
        false,
        options.synthetic_rate_rule_variables);
    std::string reverse_rate = _rate_for_reaction(
        reaction,
        model,
        options.conversion_factor,
        options.observable_converted_rules,
        options.reactant_structures,
        &reverse_ids,
        split->second,
        options.replace_loc_params,
        false,
        options.synthetic_rate_rule_variables);

    if (_has_denominator_issue(forward_rate, forward_ids) ||
        _has_denominator_issue(reverse_rate, reverse_ids)) {
        std::string rate = _rate_for_reaction(
            reaction,
            model,
            options.conversion_factor,
            options.observable_converted_rules,
            options.reactant_structures,
            nullptr,
            prepared_math,
            options.replace_loc_params,
            false,
            options.synthetic_rate_rule_variables);
        return ProcessedRate{rate, true, true, false, false, false};
    }

    bool fwd_tr = _rate_requires_total_rate(
        forward_rate, forward_ids, split->first, known_species_names);
    bool rev_tr = _rate_requires_total_rate(
        reverse_rate, reverse_ids, split->second, known_species_names);
    return ProcessedRate{
        forward_rate + ", " + reverse_rate,
        false,
        false,
        fwd_tr || rev_tr,
        fwd_tr,
        rev_tr};
}

} // namespace

ProcessedRate process_reaction_rate(const SBMLReaction& reaction,
                                    std::string_view reaction_id,
                                    SBMLModel& model,
                                    const ProcessReactionRateOptions& options) {
    return process_reaction_rate_impl(reaction, reaction_id, model, &model, options);
}

ProcessedRate process_reaction_rate(const SBMLReaction& reaction,
                                    std::string_view reaction_id,
                                    const SBMLModel& model,
                                    const ProcessReactionRateOptions& options) {
    return process_reaction_rate_impl(reaction, reaction_id, model, nullptr, options);
}

// ---------------------------------------------------------------------------
// Supporting writer helpers (shared with M3B writer.cpp & Stage 6)
// ---------------------------------------------------------------------------

void _record_import_warning(SBMLModel& model,
                            std::string_view message,
                            std::string_view category,
                            std::string_view severity) {
    for (const auto& w : model.import_warnings) {
        if (w.category == category && w.message == message) {
            return;
        }
    }
    SBMLImportWarning w;
    w.category = std::string(category);
    w.message = std::string(message);
    w.count = 1;
    w.severity = std::string(severity);
    model.import_warnings.push_back(std::move(w));
}

OrderedMap<std::string, SBMLRule> _lowerable_species_assignment_rules(const SBMLModel& model) {
    OrderedMap<std::string, SBMLRule> candidates;
    std::set<std::string> duplicate_targets;
    std::set<std::string> event_targets;
    for (const auto& event : model.events) {
        for (const auto& assign : event.assignments) {
            if (!assign.variable.empty()) {
                event_targets.insert(assign.variable);
            }
        }
    }
    for (const auto& rule : model.rules) {
        if (!rule.variable.has_value() || rule.variable->empty()) continue;
        const std::string& variable = *rule.variable;
        if (rule.type != "assignment" ||
            !model.species.contains(variable) ||
            trim_copy(rule.math).empty() ||
            rule.math_from_empty_boolean) {
            continue;
        }
        if (candidates.contains(variable)) {
            duplicate_targets.insert(variable);
        } else {
            candidates.insert_or_assign(variable, rule);
        }
    }
    for (const auto& v : duplicate_targets) {
        candidates.erase(v);
    }
    for (const auto& v : event_targets) {
        candidates.erase(v);
    }
    if (candidates.empty()) {
        return candidates;
    }

    std::unordered_map<std::string, std::string> standardized_candidates;
    for (const auto& [v, _] : candidates) {
        standardized_candidates[v] = standardize_name(v);
    }
    std::unordered_map<std::string, std::set<std::string>> dependencies;
    for (const auto& [variable, rule] : candidates) {
        std::set<std::string> deps;
        for (const auto& [dep, _] : candidates) {
            if (dep == variable) continue;
            const std::string& dep_std = standardized_candidates.at(dep);
            if ((rule.math.find(dep) != std::string::npos ||
                 rule.math.find(dep_std) != std::string::npos) &&
                (contains_word_literal(rule.math, dep) ||
                 contains_word_literal(rule.math, dep_std))) {
                deps.insert(dep);
            }
        }
        dependencies[variable] = std::move(deps);
    }

    std::set<std::string> visiting;
    std::set<std::string> visited;
    std::set<std::string> cyclic;
    std::function<void(const std::string&, std::vector<std::string>&)> visit =
        [&](const std::string& variable, std::vector<std::string>& path) {
            if (visiting.count(variable) > 0) {
                auto it = std::find(path.begin(), path.end(), variable);
                if (it != path.end()) {
                    for (; it != path.end(); ++it) {
                        cyclic.insert(*it);
                    }
                } else {
                    cyclic.insert(variable);
                }
                return;
            }
            if (visited.count(variable) > 0) {
                return;
            }
            visiting.insert(variable);
            path.push_back(variable);
            for (const auto& dep : dependencies[variable]) {
                visit(dep, path);
            }
            path.pop_back();
            visiting.erase(variable);
            visited.insert(variable);
        };

    for (const auto& [variable, _] : candidates) {
        std::vector<std::string> path;
        visit(variable, path);
    }
    for (const auto& v : cyclic) {
        candidates.erase(v);
    }
    return candidates;
}

std::vector<SBMLRule> _ordered_assignment_rules(const std::vector<SBMLRule>& rules) {
    std::vector<SBMLRule> assignment_rules;
    for (const auto& rule : rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            assignment_rules.push_back(rule);
        }
    }
    if (assignment_rules.size() < 2) {
        return assignment_rules;
    }
    OrderedMap<std::string, SBMLRule> by_name;
    for (const auto& rule : assignment_rules) {
        by_name.insert_or_assign(*rule.variable, rule);
    }
    if (by_name.size() != assignment_rules.size()) {
        return assignment_rules;
    }

    std::vector<SBMLRule> ordered;
    std::set<std::string> visited;
    std::set<std::string> visiting;
    bool cycle = false;

    std::unordered_map<std::string, std::string> alias_to_var;
    std::vector<std::string> non_plain_deps;
    for (const auto& [dep, _] : by_name) {
        alias_to_var[dep] = dep;
        alias_to_var[standardize_name(dep)] = dep;
        if (!is_plain_ascii_ident(dep)) {
            non_plain_deps.push_back(dep);
        }
    }

    std::function<void(const std::string&)> visit = [&](const std::string& name) {
        if (visited.count(name) > 0) return;
        if (visiting.count(name) > 0) {
            cycle = true;
            return;
        }
        visiting.insert(name);
        const std::string& expr = by_name.at(name).math;
        std::set<std::string> tokens = id_runs(expr);
        for (const auto& pid : find_plain_identifiers(expr)) {
            tokens.insert(pid);
        }
        std::set<std::string> seen_deps;
        for (const auto& tok : tokens) {
            auto ait = alias_to_var.find(tok);
            if (ait != alias_to_var.end() && ait->second != name) {
                seen_deps.insert(ait->second);
            }
        }
        for (const auto& dep : non_plain_deps) {
            if (dep != name && seen_deps.count(dep) == 0 &&
                expr.find(dep) != std::string::npos &&
                contains_word_literal(expr, dep)) {
                seen_deps.insert(dep);
            }
        }
        for (const auto& [dep, _] : by_name) {
            if (seen_deps.count(dep) > 0) {
                visit(dep);
            }
        }
        visiting.erase(name);
        visited.insert(name);
        ordered.push_back(by_name.at(name));
    };

    for (const auto& rule : assignment_rules) {
        visit(*rule.variable);
    }
    return cycle ? assignment_rules : ordered;
}

std::set<std::string> _time_varying_symbol_names(const SBMLModel& model) {
    std::set<std::string> varying{"time"};
    for (const auto& rule : model.rules) {
        if (!rule.variable.has_value() || rule.variable->empty()) continue;
        if (rule.type == "rate") {
            varying.insert(*rule.variable);
            varying.insert(standardize_name(*rule.variable));
        }
    }
    for (const auto& rule : model.rules) {
        if (rule.type != "algebraic" || rule.math.empty()) continue;
        for (const auto& token : find_plain_identifiers(rule.math)) {
            std::string norm = standardize_name(token);
            auto p_it = model.parameters.find(token);
            auto c_it = model.compartments.find(token);
            auto s_it = model.species.find(token);
            if ((p_it != model.parameters.end() && !p_it->second.constant) ||
                (c_it != model.compartments.end() && !c_it->second.constant) ||
                (s_it != model.species.end() && !s_it->second.constant)) {
                varying.insert(token);
                varying.insert(norm);
            }
        }
    }
    for (const auto& event : model.events) {
        for (const auto& assign : event.assignments) {
            if (!assign.variable.empty()) {
                varying.insert(assign.variable);
                varying.insert(standardize_name(assign.variable));
            }
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        auto add_refs = [&](const std::vector<SBMLSpeciesReference>& refs) {
            for (const auto& ref : refs) {
                if (ref.species.empty()) continue;
                auto sit = model.species.find(ref.species);
                if (sit != model.species.end() &&
                    (sit->second.constant || sit->second.boundary_condition)) {
                    continue;
                }
                varying.insert(ref.species);
                varying.insert(standardize_name(ref.species));
            }
        };
        add_refs(rxn.reactants);
        add_refs(rxn.products);
    }

    std::vector<SBMLRule> assignment_rules;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            assignment_rules.push_back(rule);
        }
    }
    struct ConcSp {
        std::string sp_id;
        std::string sp_norm;
        std::string comp_id;
        std::string comp_norm;
    };
    std::vector<ConcSp> conc_species;
    for (const auto& [sp_id, sp] : model.species) {
        if (sp.constant || sp.has_only_substance_units || sp.compartment.empty()) {
            continue;
        }
        auto cit = model.compartments.find(sp.compartment);
        if (cit != model.compartments.end() && cit->second.spatial_dimensions == 0.0) {
            continue;
        }
        conc_species.push_back(ConcSp{
            sp_id, standardize_name(sp_id), sp.compartment, standardize_name(sp.compartment)
        });
    }
    std::size_t max_iters = assignment_rules.size() + conc_species.size() + 1;
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        for (const auto& cs : conc_species) {
            if (varying.count(cs.sp_id) > 0 && varying.count(cs.sp_norm) > 0) continue;
            if (varying.count(cs.comp_id) > 0 || varying.count(cs.comp_norm) > 0) {
                varying.insert(cs.sp_id);
                varying.insert(cs.sp_norm);
                changed = true;
            }
        }
        for (const auto& rule : assignment_rules) {
            const std::string& variable = *rule.variable;
            std::string norm = standardize_name(variable);
            if (varying.count(variable) > 0 && varying.count(norm) > 0) continue;
            if (_expression_is_time_varying(rule.math, varying)) {
                varying.insert(variable);
                varying.insert(norm);
                changed = true;
            }
        }
        if (!changed) break;
    }
    return varying;
}

bool _expression_is_time_varying(std::string_view expression,
                                 const std::set<std::string>& varying_names) {
    if (expression.empty()) return false;
    if (contains_word_literal(expression, "time", true) ||
        contains_word_literal(expression, "delay", true) ||
        contains_word_literal(expression, "rateOf", true)) {
        return true;
    }
    for (const auto& token : expression_identifiers(expression)) {
        if (varying_names.count(token) > 0 ||
            varying_names.count(standardize_name(token)) > 0) {
            return true;
        }
    }
    return false;
}

std::vector<SBMLRule> _assignment_rules_for_writer(const SBMLModel& model) {
    std::vector<SBMLRule> rules;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" && rule.variable.has_value() && !rule.variable->empty()) {
            rules.push_back(rule);
        }
    }
    if (model.initial_assignments.empty()) {
        return rules;
    }
    std::set<std::string> existing;
    for (const auto& r : rules) existing.insert(standardize_name(*r.variable));
    std::set<std::string> rate_rule_targets;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !r.variable->empty()) {
            rate_rule_targets.insert(standardize_name(*r.variable));
        }
    }
    std::set<std::string> species_names;
    for (const auto& [k, _] : model.species) species_names.insert(standardize_name(k));
    std::set<std::string> param_names;
    for (const auto& [k, _] : model.parameters) param_names.insert(standardize_name(k));
    std::set<std::string> comp_names;
    for (const auto& [k, _] : model.compartments) comp_names.insert(standardize_name(k));
    std::set<std::string> species_ref_names;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) {
            if (ref.id.has_value() && !ref.id->empty()) {
                species_ref_names.insert(standardize_name(*ref.id));
            }
        }
        for (const auto& ref : rxn.products) {
            if (ref.id.has_value() && !ref.id->empty()) {
                species_ref_names.insert(standardize_name(*ref.id));
            }
        }
    }
    std::set<std::string> event_param_targets;
    std::set<std::string> event_comp_targets;
    std::set<std::string> event_sref_targets;
    for (const auto& event : model.events) {
        for (const auto& assign : event.assignments) {
            if (assign.variable.empty()) continue;
            std::string std_var = standardize_name(assign.variable);
            if (param_names.count(std_var) > 0) event_param_targets.insert(std_var);
            if (comp_names.count(std_var) > 0) event_comp_targets.insert(std_var);
            if (species_ref_names.count(std_var) > 0) event_sref_targets.insert(std_var);
        }
    }
    std::set<std::string> varying_names = _time_varying_symbol_names(model);
    for (const auto& ia : model.initial_assignments) {
        if (ia.symbol.empty()) continue;
        std::string standardized = standardize_name(ia.symbol);
        if (species_names.count(standardized) > 0 ||
            existing.count(standardized) > 0 ||
            rate_rule_targets.count(standardized) > 0 ||
            event_param_targets.count(standardized) > 0 ||
            event_comp_targets.count(standardized) > 0 ||
            event_sref_targets.count(standardized) > 0 ||
            _expression_is_time_varying(ia.math, varying_names)) {
            continue;
        }
        SBMLRule r;
        r.type = "assignment";
        r.variable = ia.symbol;
        r.math = ia.math;
        rules.push_back(std::move(r));
        existing.insert(standardized);
    }
    return rules;
}

std::string _current_compartment_size_expression(std::string_view compartment_id,
                                                 const SBMLModel& model) {
    std::string name = standardize_name(compartment_id);
    for (const auto& rule : model.rules) {
        if (rule.variable.has_value() && *rule.variable == compartment_id &&
            rule.type == "rate") {
            return _synthetic_amount_observable_name(name, _reserved_model_names(model));
        }
    }
    for (const auto& rule : _assignment_rules_for_writer(model)) {
        if (rule.variable.has_value() && *rule.variable == compartment_id) {
            return name + "()";
        }
    }
    return "__compartment_" + name + "__";
}

std::string _inline_reaction_fluxes(
    std::string_view expression,
    const SBMLModel& model,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& observable_converted_rules,
    const std::set<std::string>& species_with_conc_functions,
    const OrderedMap<std::string, std::string>& sbml_to_bngl_id,
    bool replace_loc_params,
    std::optional<std::string_view> exclude_reaction_id) {
    if (model.reactions.empty()) {
        return std::string(expression);
    }
    std::set<std::string> initial_present = id_runs(expression);
    for (const auto& tok : find_plain_identifiers(expression)) {
        initial_present.insert(tok);
    }
    if (initial_present.empty()) {
        return std::string(expression);
    }

    std::unordered_map<std::string, std::string> local_alias_to_id;
    std::unordered_map<std::string, std::pair<std::string, std::string>> local_rxn_aliases;
    const auto* alias_to_id_ptr = &local_alias_to_id;
    const auto* rxn_aliases_ptr = &local_rxn_aliases;

    if (auto* cache = active_model_cache(model)) {
        if (!cache->rxn_alias_to_id.has_value() ||
            cache->rxn_alias_reactions_size != model.reactions.size()) {
            std::unordered_map<std::string, std::string> a2id;
            std::unordered_map<std::string, std::pair<std::string, std::string>> ra;
            a2id.reserve(model.reactions.size() * 2);
            ra.reserve(model.reactions.size());
            for (const auto& [rxn_id, _] : model.reactions) {
                std::string std_id = standardize_name(rxn_id);
                ra.emplace(rxn_id, std::make_pair(rxn_id, std_id));
                a2id.try_emplace(rxn_id, rxn_id);
                a2id.try_emplace(std_id, rxn_id);
            }
            cache->rxn_alias_to_id = std::move(a2id);
            cache->rxn_aliases = std::move(ra);
            cache->rxn_alias_reactions_size = model.reactions.size();
        }
        alias_to_id_ptr = &(*cache->rxn_alias_to_id);
        rxn_aliases_ptr = &(*cache->rxn_aliases);
    } else {
        for (const auto& [rxn_id, _] : model.reactions) {
            std::string std_id = standardize_name(rxn_id);
            local_rxn_aliases.emplace(rxn_id, std::make_pair(rxn_id, std_id));
            local_alias_to_id.try_emplace(rxn_id, rxn_id);
            local_alias_to_id.try_emplace(std_id, rxn_id);
        }
    }

    bool any_present = false;
    for (const auto& tok : initial_present) {
        auto it = alias_to_id_ptr->find(tok);
        if (it != alias_to_id_ptr->end() &&
            !(exclude_reaction_id.has_value() && it->second == *exclude_reaction_id)) {
            any_present = true;
            break;
        }
    }
    if (!any_present) {
        return std::string(expression);
    }

    std::set<std::string> defined;
    for (const auto& [k, _] : model.parameters) {
        defined.insert(k);
        defined.insert(standardize_name(k));
    }
    for (const auto& [k, _] : model.species) {
        defined.insert(k);
        defined.insert(standardize_name(k));
    }
    for (const auto& v : assignment_rule_variables) {
        defined.insert(v);
        defined.insert(standardize_name(v));
    }
    for (const auto& [fid, fn] : model.function_definitions) {
        defined.insert(fid);
        defined.insert(standardize_name(fid));
        if (!fn.name.empty()) {
            defined.insert(fn.name);
            defined.insert(standardize_name(fn.name));
        }
    }

    std::unordered_map<std::string, std::optional<std::string>> cache;
    std::string result(expression);
    std::set<std::string> handled;

    while (true) {
        std::set<std::string> present = id_runs(result);
        std::vector<std::pair<std::string, const SBMLReaction*>> candidates;
        for (const auto& [rxn_id, rxn] : model.reactions) {
            if (exclude_reaction_id.has_value() && rxn_id == *exclude_reaction_id) continue;
            if (handled.count(rxn_id) > 0) continue;
            if (defined.count(rxn_id) > 0 || defined.count(standardize_name(rxn_id)) > 0) {
                continue;
            }
            const auto& [raw_a, std_a] = rxn_aliases_ptr->at(rxn_id);
            if (present.count(raw_a) > 0 || present.count(std_a) > 0) {
                candidates.emplace_back(rxn_id, &rxn);
            }
        }
        if (candidates.empty()) break;

        bool changed = false;
        for (const auto& [rxn_id, rxn_ptr] : candidates) {
            std::optional<std::string> flux;
            auto cit = cache.find(rxn_id);
            if (cit != cache.end()) {
                flux = cit->second;
            } else {
                flux = reaction_rate_expression(
                    rxn_id, *rxn_ptr, model,
                    assignment_rule_variables,
                    observable_converted_rules,
                    species_with_conc_functions,
                    sbml_to_bngl_id,
                    {},
                    replace_loc_params,
                    std::nullopt);
                cache[rxn_id] = flux;
            }
            handled.insert(rxn_id);
            if (!flux.has_value()) continue;
            const auto& [raw_a, std_a] = rxn_aliases_ptr->at(rxn_id);
            std::set<std::string> aliases{raw_a, std_a};
            std::string rewritten = rewrite_declared_id_runs(
                result, aliases, [&](std::string_view) { return "(" + *flux + ")"; });
            if (rewritten == result) continue;
            result = std::move(rewritten);
            changed = true;
            break;
        }
        if (!changed) break;
    }
    return result;
}

std::string _reaction_rate_function_name(std::string_view reaction_id,
                                         const std::set<std::string>& taken) {
    std::string base = standardize_name(reaction_id) + "_rate";
    std::string name = base;
    int suffix = 1;
    while (taken.count(name) > 0) {
        name = base + "_" + std::to_string(suffix);
        ++suffix;
    }
    return name;
}

std::vector<std::string> _reaction_species_ids(
    const std::vector<SBMLSpeciesReference>& references,
    const SBMLModel* model) {
    std::vector<std::string> species_ids;
    for (const auto& ref : references) {
        if (is_ghost_empty_set(ref.species, model)) {
            continue;
        }
        int count = 0;
        if (std::isfinite(ref.stoichiometry)) {
            count = std::max(0, static_cast<int>(std::llround(ref.stoichiometry)));
        }
        for (int i = 0; i < count; ++i) {
            species_ids.push_back(ref.species);
        }
    }
    return species_ids;
}

std::string _map_compartment_references(
    std::string_view expression,
    const SBMLModel& model,
    const std::set<std::string>& rate_ruled_compartments,
    const std::set<std::string>& assignment_rule_compartments) {
    std::string result(expression);
    std::set<std::string> rate_ruled;
    for (const auto& cid : rate_ruled_compartments) {
        rate_ruled.insert(standardize_name(cid));
    }
    std::set<std::string> assignment_ruled;
    for (const auto& cid : assignment_rule_compartments) {
        assignment_ruled.insert(standardize_name(cid));
    }
    std::set<std::string> reserved_names = _reserved_model_names(model);
    for (const auto& [cid, _] : model.compartments) {
        std::string name = standardize_name(cid);
        std::string replacement;
        if (rate_ruled.count(name) > 0) {
            replacement = _synthetic_amount_observable_name(name, reserved_names);
        } else if (assignment_ruled.count(name) > 0) {
            replacement = name + "()";
        } else {
            replacement = "__compartment_" + name + "__";
        }
        result = replace_word_literal(result, cid, replacement, false, true);
    }
    return result;
}

std::string _rewrite_assignment_rule_references(
    std::string_view expression,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& rate_rule_variables,
    const std::set<std::string>& reserved_amt_names) {
    std::string result(expression);
    std::set<std::string> rate_aliases;
    for (const auto& v : rate_rule_variables) {
        rate_aliases.insert(v);
        rate_aliases.insert(standardize_name(v));
    }
    std::vector<std::string> rate_names(rate_aliases.begin(), rate_aliases.end());
    std::sort(rate_names.begin(), rate_names.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });
    if (!rate_names.empty()) {
        std::unordered_map<std::string, std::string> rate_map;
        for (const auto& name : rate_names) {
            rate_map.emplace(name, _synthetic_amount_observable_name(name, reserved_amt_names));
        }
        result = substitute_id_map(result, rate_map, SuffixMode::EmptyCallOrVar);
    }

    std::set<std::string> assign_names;
    for (const auto& name : assignment_rule_variables) {
        if (!name.empty() &&
            rate_aliases.count(standardize_name(name)) == 0 &&
            rate_aliases.count(name) == 0) {
            assign_names.insert(name);
        }
    }
    return rewrite_declared_id_runs(
        result, assign_names,
        [](std::string_view name) { return standardize_name(name) + "()"; });
}

std::string algebraic_residual_name(std::size_t index) {
    return std::string(ALGEBRAIC_RESIDUAL_PREFIX) + std::to_string(index);
}

std::vector<std::string> native_algebraic_targets(const SBMLModel& model) {
    std::vector<const SBMLRule*> rules;
    for (const auto& rule : model.rules) {
        if (rule.type == "algebraic") {
            rules.push_back(&rule);
        }
    }
    if (rules.empty()) {
        return {};
    }

    std::set<std::string> controlled;
    for (const auto& rule : model.rules) {
        if ((rule.type == "assignment" || rule.type == "rate") &&
            rule.variable.has_value() && !rule.variable->empty()) {
            controlled.insert(*rule.variable);
        }
    }
    for (const auto& event : model.events) {
        for (const auto& assign : event.assignments) {
            if (!assign.variable.empty()) {
                controlled.insert(assign.variable);
            }
        }
    }

    std::set<std::string> reaction_species;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) {
            if (!is_ghost_empty_set(ref.species, &model)) {
                reaction_species.insert(ref.species);
            }
        }
        for (const auto& ref : rxn.products) {
            if (!is_ghost_empty_set(ref.species, &model)) {
                reaction_species.insert(ref.species);
            }
        }
    }

    std::set<std::string> symbols;
    for (const SBMLRule* rule : rules) {
        for (const auto& tok : find_plain_identifiers(rule->math)) {
            symbols.insert(tok);
        }
    }

    std::vector<std::string> candidates;
    for (const auto& [identifier, param] : model.parameters) {
        if (!param.constant && controlled.count(identifier) == 0 &&
            symbols.count(identifier) > 0) {
            candidates.push_back(identifier);
        }
    }
    for (const auto& [identifier, sp] : model.species) {
        if (!sp.constant && controlled.count(identifier) == 0 &&
            (sp.boundary_condition || reaction_species.count(identifier) == 0) &&
            symbols.count(identifier) > 0) {
            candidates.push_back(identifier);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const std::string& a, const std::string& b) {
                  std::string la = ascii_lower(a);
                  std::string lb = ascii_lower(b);
                  if (la != lb) return la < lb;
                  return a < b;
              });

    if (candidates.size() != rules.size()) {
        throw std::runtime_error(
            "SBML algebraic rules require a square set of free mutable state "
            "candidates for the native DAE runtime");
    }

    std::set<std::string> lowered_names;
    for (const auto& target : candidates) {
        std::string std = standardize_name(target);
        if (!lowered_names.insert(std).second) {
            throw std::runtime_error(
                "SBML algebraic state identifiers collide after BNGL name normalization");
        }
    }
    return candidates;
}

} // namespace bng::atomizer
