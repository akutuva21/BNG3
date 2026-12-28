#include "atomizer/writer_multi.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "atomizer/math_builtins.hpp"
#include "atomizer/math_expr.hpp"
#include "atomizer/multi.hpp"
#include "atomizer/writer.hpp"
#include "atomizer/writer_math.hpp"

namespace bng::atomizer {

namespace {

bool is_word_char(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '_';
}

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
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

std::string join_strings(const std::vector<std::string>& items, std::string_view sep) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.append(sep);
        out.append(items[i]);
    }
    return out;
}

std::optional<std::pair<std::string, std::string>> split_top_level_comma(std::string_view text) {
    int depth = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        char ch = text[i];
        if (ch == '(') {
            ++depth;
        } else if (ch == ')') {
            --depth;
        } else if (ch == ',' && depth == 0) {
            return std::make_pair(trim_copy(text.substr(0, i)),
                                  trim_copy(text.substr(i + 1)));
        }
    }
    return std::nullopt;
}

std::string strip_compartment_suffix(std::string_view pattern, std::string_view normalized) {
    if (normalized.empty()) return std::string(pattern);
    std::string needle = "@" + std::string(normalized);
    std::string out;
    out.reserve(pattern.size());
    std::size_t pos = 0;
    while (pos < pattern.size()) {
        std::size_t hit = pattern.find(needle, pos);
        if (hit == std::string_view::npos) {
            out.append(pattern.substr(pos));
            break;
        }
        std::size_t after = hit + needle.size();
        if (after == pattern.size() || !is_word_char(pattern[after])) {
            out.append(pattern.substr(pos, hit - pos));
            pos = after;
        } else {
            out.append(pattern.substr(pos, after - pos));
            pos = after;
        }
    }
    return out;
}

std::optional<Species> parse_pattern_strict(std::string_view text) {
    auto [sp, unparsed] = read_from_string_with_diagnostics(text);
    if (!unparsed.empty()) return std::nullopt;
    return sp;
}

// Rewrites leading `@comp:` (when not already `@comp::`) to `@comp::` for read_from_string.
std::string rewrite_species_prefix_for_parser(std::string_view text) {
    if (text.size() >= 3 && text[0] == '@' && is_word_char(text[1])) {
        std::size_t i = 1;
        while (i < text.size() && is_word_char(text[i])) ++i;
        if (i < text.size() && text[i] == ':' &&
            (i + 1 >= text.size() || text[i + 1] != ':')) {
            std::string out;
            out.reserve(text.size() + 1);
            out.append(text.substr(0, i + 1));
            out.push_back(':');
            out.append(text.substr(i + 1));
            return out;
        }
    }
    return std::string(text);
}

bool contains_word_literal(std::string_view text,
                           std::string_view word,
                           bool case_insensitive = false) {
    if (word.empty() || text.size() < word.size()) return false;
    std::string low_text;
    std::string low_word;
    if (case_insensitive) {
        low_text = ascii_lower(text);
        low_word = ascii_lower(word);
        text = low_text;
        word = low_word;
    }
    std::size_t pos = 0;
    while ((pos = text.find(word, pos)) != std::string_view::npos) {
        bool left_ok = (pos == 0) || !is_word_char(text[pos - 1]);
        std::size_t end = pos + word.size();
        bool right_ok = (end == text.size()) || !is_word_char(text[end]);
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

std::vector<std::string> find_call_site_names(std::string_view expression) {
    std::vector<std::string> names;
    std::size_t i = 0;
    while (i < expression.size()) {
        if (is_ident_start(expression[i]) &&
            (i == 0 || !is_word_char(expression[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expression.size() && is_word_char(expression[i])) ++i;
            std::size_t j = i;
            while (j < expression.size() &&
                   std::isspace(static_cast<unsigned char>(expression[j]))) {
                ++j;
            }
            if (j < expression.size() && expression[j] == '(') {
                names.emplace_back(expression.substr(start, i - start));
            }
        } else {
            ++i;
        }
    }
    return names;
}

std::set<std::string> find_plain_identifiers(std::string_view expression) {
    std::set<std::string> out;
    std::size_t i = 0;
    while (i < expression.size()) {
        if (is_ident_start(expression[i]) &&
            (i == 0 || !is_word_char(expression[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expression.size() && is_word_char(expression[i])) ++i;
            out.emplace(expression.substr(start, i - start));
        } else {
            ++i;
        }
    }
    return out;
}

std::optional<std::string> conversion_factor_for_species(std::string_view species_id,
                                                         const SBMLModel& model) {
    std::optional<std::string> factor_id;
    if (auto sit = model.species.find(std::string(species_id)); sit != model.species.end()) {
        if (sit->second.conversion_factor.has_value() &&
            !sit->second.conversion_factor->empty()) {
            factor_id = sit->second.conversion_factor;
        }
    }
    if (!factor_id.has_value() && model.conversion_factor.has_value() &&
        !model.conversion_factor->empty()) {
        factor_id = model.conversion_factor;
    }
    if (!factor_id.has_value()) return std::nullopt;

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
            expressions.insert_or_assign(
                ref.species, conversion_factor_for_species(ref.species, model));
        }
    };
    collect(reaction.reactants);
    collect(reaction.products);
    std::set<std::optional<std::string>> unique_vals;
    for (const auto& [_, val] : expressions) {
        unique_vals.insert(val);
    }
    if (unique_vals.size() <= 1) return std::nullopt;
    return expressions;
}

std::optional<std::string> conversion_factor_for_reaction(const SBMLReaction& reaction,
                                                          SBMLModel& model) {
    if (mixed_conversion_factor_expressions(reaction, model).has_value()) {
        _record_import_warning(
            model,
            "Reaction \"" + reaction.id +
                "\" has species with differing conversionFactors; a single BNGL rule cannot apply different scalars per species, so the factor was not applied.",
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

// ---------------------------------------------------------------------------
// Minimal JSON parser for multi_component_aliases_json & feature_count_specs_json
// ---------------------------------------------------------------------------

struct JsonCursor {
    std::string_view s;
    std::size_t pos = 0;

    void skip_ws() noexcept {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    std::optional<std::string> parse_string() {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return std::nullopt;
        ++pos;
        std::string out;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= s.size()) return std::nullopt;
                char esc = s[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 <= s.size()) {
                            unsigned int cp = 0;
                            for (int k = 0; k < 4; ++k) {
                                char h = s[pos++];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= (h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            }
                            if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
                            else out.push_back('_');
                        }
                        break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return std::nullopt;
    }

    std::optional<int> parse_int() {
        skip_ws();
        if (pos >= s.size()) return std::nullopt;
        std::size_t start = pos;
        if (s[pos] == '-') ++pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos == start) return std::nullopt;
        int val = 0;
        auto [ptr, ec] = std::from_chars(s.data() + start, s.data() + pos, val);
        if (ec != std::errc{} || ptr != s.data() + pos) return std::nullopt;
        return val;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') return parse_string().has_value();
        if (c == '{') {
            ++pos;
            skip_ws();
            if (consume('}')) return true;
            while (true) {
                if (!parse_string().has_value()) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        std::size_t start = pos;
        while (pos < s.size() &&
               (std::isdigit(static_cast<unsigned char>(s[pos])) ||
                s[pos] == '-' || s[pos] == '+' || s[pos] == '.' ||
                s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
        }
        return pos > start;
    }
};

std::vector<MultiComponentAliasLocation> lookup_multi_alias_locations(
    const SBMLModel& model,
    const std::string& type_id,
    const std::string& token) {
    if (type_id.empty() || token.empty()) return {};
    auto jit = model.multi_component_aliases_json.find(type_id);
    if (jit == model.multi_component_aliases_json.end() || jit->second.empty()) return {};

    JsonCursor cur{jit->second, 0};
    if (!cur.consume('{')) return {};
    cur.skip_ws();
    if (cur.consume('}')) return {};

    while (true) {
        auto key = cur.parse_string();
        if (!key.has_value() || !cur.consume(':')) return {};
        if (*key != token) {
            if (!cur.skip_value()) return {};
        } else {
            if (!cur.consume('[')) return {};
            std::vector<MultiComponentAliasLocation> locs;
            cur.skip_ws();
            if (cur.consume(']')) return locs;
            while (true) {
                if (!cur.consume('[')) return {};
                auto kind = cur.parse_string();
                if (!kind.has_value() || !cur.consume(',')) return {};
                MultiComponentAliasLocation loc;
                loc.kind = *kind;
                cur.skip_ws();
                if (cur.pos < cur.s.size() && cur.s[cur.pos] == '[') {
                    cur.consume('[');
                    cur.skip_ws();
                    if (!cur.consume(']')) {
                        while (true) {
                            auto v = cur.parse_int();
                            if (!v.has_value()) return {};
                            loc.mol_group.push_back(*v);
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) return {};
                        }
                    }
                } else {
                    auto v = cur.parse_int();
                    if (!v.has_value()) return {};
                    loc.mol_index = *v;
                }
                if (!cur.consume(',')) return {};
                cur.skip_ws();
                if (cur.pos < cur.s.size() && cur.s[cur.pos] == '[') {
                    cur.consume('[');
                    cur.skip_ws();
                    if (!cur.consume(']')) {
                        while (true) {
                            auto v = cur.parse_int();
                            if (!v.has_value()) return {};
                            loc.comp_group.push_back(*v);
                            if (cur.consume(']')) break;
                            if (!cur.consume(',')) return {};
                        }
                    }
                } else {
                    auto v = cur.parse_int();
                    if (!v.has_value()) return {};
                    loc.comp_index = *v;
                }
                if (!cur.consume(']')) return {};
                locs.push_back(std::move(loc));
                if (cur.consume(']')) return locs;
                if (!cur.consume(',')) return {};
            }
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) break;
    }
    return {};
}

std::optional<MultiComponentAliasLocation> multi_alias_location(
    const SBMLModel& model,
    const std::string& type_id,
    const std::string& token) {
    auto locs = lookup_multi_alias_locations(model, type_id, token);
    if (locs.size() == 1) return locs[0];
    return std::nullopt;
}

struct ParsedFeatureCountSpec {
    bool is_dynamic = false;
    std::vector<int> variant_counts;
};

ParsedFeatureCountSpec parse_feature_count_spec_json(std::string_view json_text) {
    ParsedFeatureCountSpec out;
    JsonCursor cur{json_text, 0};
    if (!cur.consume('{')) return out;
    cur.skip_ws();
    if (cur.consume('}')) return out;
    bool fixed_is_null = true;
    while (true) {
        auto key = cur.parse_string();
        if (!key.has_value() || !cur.consume(':')) break;
        if (*key == "fixed_count") {
            cur.skip_ws();
            if (cur.s.compare(cur.pos, 4, "null") == 0) {
                cur.pos += 4;
                fixed_is_null = true;
            } else {
                fixed_is_null = false;
                if (!cur.skip_value()) break;
            }
        } else if (*key == "variant_counts") {
            if (!cur.consume('[')) break;
            cur.skip_ws();
            if (!cur.consume(']')) {
                while (true) {
                    auto v = cur.parse_int();
                    if (!v.has_value()) return out;
                    out.variant_counts.push_back(*v);
                    if (cur.consume(']')) break;
                    if (!cur.consume(',')) return out;
                }
            }
        } else {
            if (!cur.skip_value()) break;
        }
        if (cur.consume('}')) break;
        if (!cur.consume(',')) break;
    }
    out.is_dynamic = fixed_is_null;
    return out;
}

void clear_multi_component_state(Component& component) {
    component.states.clear();
    component.active_state.clear();
}

void copy_multi_component_state(const Component& source,
                                Component& target,
                                bool inherit_only = false,
                                bool explicit_product_binding = false) {
    if (!inherit_only || target.active_state.empty()) {
        target.states = source.states;
        target.active_state = source.active_state;
    }
    if (!(inherit_only && explicit_product_binding)) {
        std::vector<std::string> structural_bonds;
        for (const auto& b : target.bonds) {
            if (b != "+" && b != "?") structural_bonds.push_back(b);
        }
        if (!structural_bonds.empty()) {
            target.bonds = std::move(structural_bonds);
        } else {
            target.bonds.clear();
            for (const auto& b : source.bonds) {
                if (b == "+" || b == "?") target.bonds.push_back(b);
            }
        }
    }
}

void generate_combinations_with_replacement(
    int n,
    int k,
    int start,
    std::vector<int>& current,
    std::vector<std::vector<int>>& out) {
    if (static_cast<int>(current.size()) == k) {
        out.push_back(current);
        return;
    }
    for (int i = start; i < n; ++i) {
        current.push_back(i);
        generate_combinations_with_replacement(n, k, i, current, out);
        current.pop_back();
    }
}

void generate_combinations(
    const std::vector<int>& pool,
    std::size_t k,
    std::size_t start,
    std::vector<int>& current,
    std::vector<std::vector<int>>& out) {
    if (current.size() == k) {
        out.push_back(current);
        return;
    }
    for (std::size_t i = start; i < pool.size(); ++i) {
        current.push_back(pool[i]);
        generate_combinations(pool, k, i + 1, current, out);
        current.pop_back();
    }
}

} // namespace

std::string multi_reference_compartment(const SBMLSpeciesReference& reference,
                                        SBMLModel& model,
                                        std::string_view default_comp) {
    if (!reference.compartment_reference.has_value() ||
        reference.compartment_reference->empty()) {
        return std::string(default_comp);
    }
    const std::string& ref_id = *reference.compartment_reference;
    if (auto it = model.multi_compartment_references.find(std::string(default_comp));
        it != model.multi_compartment_references.end()) {
        if (auto rit = it->second.find(ref_id); rit != it->second.end()) {
            return rit->second;
        }
    }
    for (const auto& [_, refs] : model.multi_compartment_references) {
        if (auto rit = refs.find(ref_id); rit != refs.end()) {
            return rit->second;
        }
    }
    _record_import_warning(
        model,
        "Multi compartmentReference \"" + ref_id +
            "\" has no matching compartmentReference declaration; the species compartment was used.",
        "package:multi",
        "approximated");
    return std::string(default_comp);
}

std::string multi_reference_compartment(const SBMLSpeciesReference& reference,
                                        const SBMLModel& model,
                                        std::string_view default_comp) {
    if (!reference.compartment_reference.has_value() ||
        reference.compartment_reference->empty()) {
        return std::string(default_comp);
    }
    const std::string& ref_id = *reference.compartment_reference;
    if (auto it = model.multi_compartment_references.find(std::string(default_comp));
        it != model.multi_compartment_references.end()) {
        if (auto rit = it->second.find(ref_id); rit != it->second.end()) {
            return rit->second;
        }
    }
    for (const auto& [_, refs] : model.multi_compartment_references) {
        if (auto rit = refs.find(ref_id); rit != refs.end()) {
            return rit->second;
        }
    }
    return std::string(default_comp);
}

std::string multi_species_compartment_prefix(std::string_view pattern,
                                             std::string_view compartment) {
    if (compartment.empty()) return std::string(pattern);
    std::string normalized = standardize_name(compartment);
    std::string stripped = strip_compartment_suffix(pattern, normalized);
    std::string prefix = "@" + normalized + ":";
    if (stripped.size() >= prefix.size() && stripped.compare(0, prefix.size(), prefix) == 0) {
        return stripped;
    }
    return prefix + stripped;
}

std::string multi_reaction_pattern(std::string_view species_id,
                                   const CoreSCT& sct,
                                   const SBMLModel& model,
                                   std::optional<std::string_view> compartment_override,
                                   bool species_compartment_prefix) {
    auto render = [&](const std::string& pat) -> std::string {
        if (species_compartment_prefix) {
            return multi_species_compartment_prefix(
                pat, compartment_override.value_or(std::string_view{}));
        }
        return pat;
    };

    if (model.multi_executable) {
        if (auto mit = model.multi_species_patterns.find(std::string(species_id));
            mit != model.multi_species_patterns.end() && !mit->second.empty()) {
            if (auto structure = parse_pattern_strict(mit->second); structure.has_value()) {
                if (compartment_override.has_value() && !compartment_override->empty()) {
                    std::string default_comp;
                    if (auto sit = model.species.find(std::string(species_id));
                        sit != model.species.end()) {
                        default_comp = sit->second.compartment;
                    }
                    override_structure_compartment(*structure, *compartment_override, default_comp);
                }
                return render(_pattern(*structure));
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

MultiMoleculeTypeDefs multi_molecule_type_definitions(const SBMLModel& model) {
    MultiMoleculeTypeDefs defs;
    for (const auto& mt_str : model.multi_molecule_types) {
        auto parsed = parse_pattern_strict(mt_str);
        if (!parsed.has_value()) continue;
        for (const auto& mol : parsed->molecules) {
            std::vector<std::pair<std::string, std::vector<std::string>>> comps;
            comps.reserve(mol.components.size());
            for (const auto& c : mol.components) {
                comps.emplace_back(c.name, c.states);
            }
            defs.insert_or_assign(mol.name, comps);
            defs.insert_or_assign("M_" + standardize_name(mol.name), std::move(comps));
        }
    }
    return defs;
}

std::optional<Species> multi_product_structure(
    SBMLModel& model,
    std::string_view species_id_sv,
    const SBMLReaction& reaction,
    const SBMLSpeciesReference& reference,
    int variant_index,
    const std::unordered_map<std::string, int>* reactant_variant_overrides) {
    std::string species_id(species_id_sv);
    auto sp_it = model.species.find(species_id);
    if (sp_it == model.species.end() || !model.multi_executable) return std::nullopt;
    const SBMLSpecies& species = sp_it->second;

    std::string type_pattern;
    if (species.species_type.has_value()) {
        if (auto tit = model.multi_type_patterns.find(*species.species_type);
            tit != model.multi_type_patterns.end()) {
            type_pattern = tit->second;
        }
    }

    std::string species_pattern;
    if (auto vit = model.multi_species_pattern_variants.find(species_id);
        vit != model.multi_species_pattern_variants.end() &&
        variant_index >= 0 &&
        static_cast<std::size_t>(variant_index) < vit->second.size()) {
        species_pattern = vit->second[static_cast<std::size_t>(variant_index)];
    } else if (auto pit = model.multi_species_patterns.find(species_id);
               pit != model.multi_species_patterns.end()) {
        species_pattern = pit->second;
    }
    if (type_pattern.empty() || species_pattern.empty()) return std::nullopt;

    auto result_opt = parse_pattern_strict(type_pattern);
    auto explicit_opt = parse_pattern_strict(species_pattern);
    if (!result_opt.has_value() || !explicit_opt.has_value()) return std::nullopt;
    Species result = std::move(*result_opt);
    Species explicit_sp = std::move(*explicit_opt);

    std::set<std::size_t> used_explicit;
    std::set<std::pair<int, int>> explicit_binding_positions;
    if (auto ebp_it = model.multi_species_explicit_binding_positions.find(species_id);
        ebp_it != model.multi_species_explicit_binding_positions.end()) {
        for (const auto& pos : ebp_it->second) explicit_binding_positions.insert(pos);
    }
    std::set<std::pair<int, int>> mapped_positions;

    const std::vector<std::pair<int, int>>* retained_positions = nullptr;
    if (auto vpos_it = model.multi_species_variant_component_positions.find(species_id);
        vpos_it != model.multi_species_variant_component_positions.end() &&
        variant_index >= 0 &&
        static_cast<std::size_t>(variant_index) < vpos_it->second.size()) {
        retained_positions = &vpos_it->second[static_cast<std::size_t>(variant_index)];
    } else if (auto cpos_it = model.multi_species_component_positions.find(species_id);
               cpos_it != model.multi_species_component_positions.end()) {
        retained_positions = &cpos_it->second;
    }

    for (std::size_t target_index = 0; target_index < result.molecules.size(); ++target_index) {
        Molecule& target = result.molecules[target_index];
        std::optional<std::size_t> candidate_index;
        if (target_index < explicit_sp.molecules.size() &&
            explicit_sp.molecules[target_index].name == target.name) {
            candidate_index = target_index;
        }
        if (!candidate_index.has_value()) {
            for (std::size_t idx = 0; idx < explicit_sp.molecules.size(); ++idx) {
                if (used_explicit.count(idx) == 0 &&
                    explicit_sp.molecules[idx].name == target.name) {
                    candidate_index = idx;
                    used_explicit.insert(idx);
                    break;
                }
            }
        }
        if (!candidate_index.has_value()) {
            for (auto& comp : target.components) clear_multi_component_state(comp);
            continue;
        }
        used_explicit.insert(*candidate_index);
        const Molecule& candidate = explicit_sp.molecules[*candidate_index];
        if (!candidate.compartment.empty()) {
            target.compartment = candidate.compartment;
        }

        std::unordered_map<std::size_t, const Component*> explicit_by_index;
        if (retained_positions != nullptr) {
            std::vector<int> component_ordinals;
            for (const auto& [m_idx, c_idx] : *retained_positions) {
                if (m_idx == static_cast<int>(*candidate_index)) {
                    component_ordinals.push_back(c_idx);
                }
            }
            if (component_ordinals.size() != candidate.components.size()) {
                _record_import_warning(
                    model,
                    "Multi species \"" + species_id +
                        "\" has inconsistent retained component positions; mapped products cannot be reconstructed.",
                    "package:multi",
                    "dropped");
                return std::nullopt;
            }
            for (std::size_t k = 0; k < component_ordinals.size(); ++k) {
                int orig_idx = component_ordinals[k];
                const Component& src_comp = candidate.components[k];
                if (orig_idx < 0 ||
                    static_cast<std::size_t>(orig_idx) >= target.components.size() ||
                    target.components[static_cast<std::size_t>(orig_idx)].name != src_comp.name) {
                    _record_import_warning(
                        model,
                        "Multi species \"" + species_id +
                            "\" retained component positions disagree with its species type.",
                        "package:multi",
                        "dropped");
                    return std::nullopt;
                }
                explicit_by_index[static_cast<std::size_t>(orig_idx)] = &src_comp;
            }
        } else {
            std::vector<std::size_t> remaining;
            remaining.reserve(target.components.size());
            for (std::size_t i = 0; i < target.components.size(); ++i) remaining.push_back(i);
            for (const auto& src_comp : candidate.components) {
                std::vector<std::size_t> same_name;
                for (std::size_t idx : remaining) {
                    if (target.components[idx].name == src_comp.name) same_name.push_back(idx);
                }
                std::size_t cand_cnt = 0;
                for (const auto& c : candidate.components) {
                    if (c.name == src_comp.name) ++cand_cnt;
                }
                std::size_t tgt_cnt = 0;
                for (const auto& c : target.components) {
                    if (c.name == src_comp.name) ++tgt_cnt;
                }
                bool full_occurrence = (cand_cnt == tgt_cnt);
                if (same_name.size() > 1 && !full_occurrence) {
                    _record_import_warning(
                        model,
                        "Multi species \"" + species_id +
                            "\" has ambiguous repeated component names without occurrence metadata.",
                        "package:multi",
                        "dropped");
                    return std::nullopt;
                }
                if (same_name.empty()) continue;
                std::size_t orig_idx = same_name[0];
                explicit_by_index[orig_idx] = &src_comp;
                remaining.erase(std::remove(remaining.begin(), remaining.end(), orig_idx),
                                remaining.end());
            }
        }
        for (std::size_t ci = 0; ci < target.components.size(); ++ci) {
            auto ebit = explicit_by_index.find(ci);
            if (ebit == explicit_by_index.end()) {
                clear_multi_component_state(target.components[ci]);
            } else {
                copy_multi_component_state(*ebit->second, target.components[ci]);
            }
        }
    }

    auto source_components_for_molecule =
        [&](const std::string& src_sp_id,
            const Species& src_struct,
            int src_mol_idx,
            int src_variant_idx) -> std::optional<std::unordered_map<int, const Component*>> {
        if (src_mol_idx < 0 ||
            static_cast<std::size_t>(src_mol_idx) >= src_struct.molecules.size()) {
            return std::nullopt;
        }
        const Molecule& src_mol = src_struct.molecules[static_cast<std::size_t>(src_mol_idx)];
        const std::vector<std::pair<int, int>>* src_positions = nullptr;
        if (auto svit = model.multi_species_variant_component_positions.find(src_sp_id);
            svit != model.multi_species_variant_component_positions.end() &&
            src_variant_idx >= 0 &&
            static_cast<std::size_t>(src_variant_idx) < svit->second.size()) {
            src_positions = &svit->second[static_cast<std::size_t>(src_variant_idx)];
        } else if (auto cpit = model.multi_species_component_positions.find(src_sp_id);
                   cpit != model.multi_species_component_positions.end()) {
            src_positions = &cpit->second;
        }
        std::vector<int> src_indices;
        if (src_positions == nullptr) {
            src_indices.reserve(src_mol.components.size());
            for (std::size_t i = 0; i < src_mol.components.size(); ++i) {
                src_indices.push_back(static_cast<int>(i));
            }
        } else {
            for (const auto& [m_idx, c_idx] : *src_positions) {
                if (m_idx == src_mol_idx) src_indices.push_back(c_idx);
            }
            if (src_indices.size() != src_mol.components.size()) {
                _record_import_warning(
                    model,
                    "Multi species \"" + src_sp_id +
                        "\" has inconsistent retained component positions; mapped products cannot be reconstructed.",
                    "package:multi",
                    "dropped");
                return std::nullopt;
            }
        }
        std::unordered_map<int, const Component*> out;
        for (std::size_t i = 0; i < src_indices.size(); ++i) {
            out[src_indices[i]] = &src_mol.components[i];
        }
        return out;
    };

    for (const auto& mapping : reference.multi_component_maps) {
        const SBMLSpeciesReference* source_ref = nullptr;
        for (const auto& item : reaction.reactants) {
            if (item.id.has_value() && *item.id == mapping.reactant) {
                source_ref = &item;
                break;
            }
        }
        if (source_ref == nullptr) {
            _record_import_warning(
                model,
                "Reaction \"" + reaction.id +
                    "\" Multi product map references unknown reactant \"" +
                    mapping.reactant + "\"; mapping was not applied.",
                "package:multi",
                "dropped");
            continue;
        }
        auto src_sp_it = model.species.find(source_ref->species);
        std::string source_type = (src_sp_it != model.species.end() &&
                                   src_sp_it->second.species_type.has_value())
            ? *src_sp_it->second.species_type
            : std::string{};
        int source_variant_idx = 0;
        if (reactant_variant_overrides != nullptr) {
            if (auto oit = reactant_variant_overrides->find(mapping.reactant);
                oit != reactant_variant_overrides->end()) {
                source_variant_idx = oit->second;
            }
        }
        std::string source_pattern;
        if (auto svit = model.multi_species_pattern_variants.find(source_ref->species);
            svit != model.multi_species_pattern_variants.end() &&
            source_variant_idx >= 0 &&
            static_cast<std::size_t>(source_variant_idx) < svit->second.size()) {
            source_pattern = svit->second[static_cast<std::size_t>(source_variant_idx)];
        } else if (auto pit = model.multi_species_patterns.find(source_ref->species);
                   pit != model.multi_species_patterns.end()) {
            source_pattern = pit->second;
        }
        if (source_type.empty() || source_pattern.empty()) continue;

        auto source_structure = parse_pattern_strict(source_pattern);
        if (!source_structure.has_value()) continue;

        auto source_loc = multi_alias_location(model, source_type, mapping.reactant_component);
        std::string prod_type = species.species_type.value_or("");
        auto target_loc = multi_alias_location(model, prod_type, mapping.product_component);
        if (!source_loc.has_value() || !target_loc.has_value()) {
            _record_import_warning(
                model,
                "Reaction \"" + reaction.id + "\" Multi product map could not resolve \"" +
                    mapping.reactant_component + "\" to \"" + mapping.product_component +
                    "\"; mapping was not applied.",
                "package:multi",
                "dropped");
            continue;
        }

        if (source_loc->kind == "molecule" && target_loc->kind == "molecule") {
            auto src_comps = source_components_for_molecule(
                source_ref->species, *source_structure, source_loc->mol_index, source_variant_idx);
            if (!src_comps.has_value() || target_loc->mol_index < 0 ||
                static_cast<std::size_t>(target_loc->mol_index) >= result.molecules.size()) {
                continue;
            }
            Molecule& target_mol = result.molecules[static_cast<std::size_t>(target_loc->mol_index)];
            for (std::size_t idx = 0; idx < target_mol.components.size(); ++idx) {
                auto scit = src_comps->find(static_cast<int>(idx));
                if (scit != src_comps->end()) {
                    copy_multi_component_state(
                        *scit->second,
                        target_mol.components[idx],
                        true,
                        explicit_binding_positions.count(
                            {target_loc->mol_index, static_cast<int>(idx)}) > 0);
                    mapped_positions.emplace(target_loc->mol_index, static_cast<int>(idx));
                }
            }
        } else if (source_loc->kind == "molecule_group" &&
                   target_loc->kind == "molecule_group") {
            std::size_t count = std::min(source_loc->mol_group.size(), target_loc->mol_group.size());
            for (std::size_t g = 0; g < count; ++g) {
                int s_midx = source_loc->mol_group[g];
                int t_midx = target_loc->mol_group[g];
                auto src_comps = source_components_for_molecule(
                    source_ref->species, *source_structure, s_midx, source_variant_idx);
                if (!src_comps.has_value() || t_midx < 0 ||
                    static_cast<std::size_t>(t_midx) >= result.molecules.size()) {
                    continue;
                }
                Molecule& target_mol = result.molecules[static_cast<std::size_t>(t_midx)];
                for (std::size_t idx = 0; idx < target_mol.components.size(); ++idx) {
                    auto scit = src_comps->find(static_cast<int>(idx));
                    if (scit != src_comps->end()) {
                        copy_multi_component_state(
                            *scit->second,
                            target_mol.components[idx],
                            true,
                            explicit_binding_positions.count({t_midx, static_cast<int>(idx)}) > 0);
                        mapped_positions.emplace(t_midx, static_cast<int>(idx));
                    }
                }
            }
        } else if ((source_loc->kind == "component" || source_loc->kind == "component_group") &&
                   (target_loc->kind == "component" || target_loc->kind == "component_group")) {
            auto src_comps = source_components_for_molecule(
                source_ref->species, *source_structure, source_loc->mol_index, source_variant_idx);
            if (!src_comps.has_value() || target_loc->mol_index < 0 ||
                static_cast<std::size_t>(target_loc->mol_index) >= result.molecules.size()) {
                continue;
            }
            Molecule& target_mol = result.molecules[static_cast<std::size_t>(target_loc->mol_index)];
            std::vector<int> src_c_list = (source_loc->kind == "component_group")
                ? source_loc->comp_group
                : std::vector<int>{source_loc->comp_index};
            std::vector<int> tgt_c_list = (target_loc->kind == "component_group")
                ? target_loc->comp_group
                : std::vector<int>{target_loc->comp_index};
            std::size_t count = std::min(src_c_list.size(), tgt_c_list.size());
            for (std::size_t k = 0; k < count; ++k) {
                int s_cidx = src_c_list[k];
                int t_cidx = tgt_c_list[k];
                auto scit = src_comps->find(s_cidx);
                if (scit != src_comps->end() && t_cidx >= 0 &&
                    static_cast<std::size_t>(t_cidx) < target_mol.components.size()) {
                    copy_multi_component_state(
                        *scit->second,
                        target_mol.components[static_cast<std::size_t>(t_cidx)],
                        true,
                        explicit_binding_positions.count({target_loc->mol_index, t_cidx}) > 0);
                    mapped_positions.emplace(target_loc->mol_index, t_cidx);
                }
            }
        }
    }

    if (retained_positions != nullptr) {
        std::set<std::pair<int, int>> retained(
            retained_positions->begin(), retained_positions->end());
        retained.insert(mapped_positions.begin(), mapped_positions.end());
        for (std::size_t mi = 0; mi < result.molecules.size(); ++mi) {
            std::vector<Component> kept;
            for (std::size_t ci = 0; ci < result.molecules[mi].components.size(); ++ci) {
                if (retained.count({static_cast<int>(mi), static_cast<int>(ci)}) > 0) {
                    kept.push_back(std::move(result.molecules[mi].components[ci]));
                }
            }
            result.molecules[mi].components = std::move(kept);
        }
    }
    result.renumber_bonds();
    return result;
}

void align_multi_anchor_links(std::vector<std::string>& reactants,
                              std::vector<std::string>& products) {
    auto collect_links = [](const std::vector<std::string>& patterns) -> std::set<std::string> {
        std::set<std::string> found;
        for (const auto& pat : patterns) {
            std::size_t pos = 0;
            while ((pos = pat.find("__in_", pos)) != std::string::npos) {
                if (pos > 0 && is_word_char(pat[pos - 1])) {
                    ++pos;
                    continue;
                }
                std::size_t end = pos + 5;
                while (end < pat.size() && is_word_char(pat[end])) ++end;
                if (end < pat.size() && pat[end] == '!') {
                    std::size_t d = end + 1;
                    while (d < pat.size() && std::isdigit(static_cast<unsigned char>(pat[d]))) ++d;
                    if (d > end + 1) {
                        found.emplace(pat.substr(pos, end - pos));
                    }
                }
                pos = end;
            }
        }
        return found;
    };

    std::set<std::string> lhs_links = collect_links(reactants);
    std::set<std::string> rhs_links = collect_links(products);
    if (lhs_links == rhs_links) return;

    auto add_unbound_links = [](std::vector<std::string>& patterns,
                                const std::set<std::string>& needed) {
        if (needed.empty()) return;
        for (auto& pat : patterns) {
            std::string cur = pat;
            for (const auto& link : needed) {
                if (cur.find(link) != std::string::npos) continue;
                std::string next;
                next.reserve(cur.size() + link.size() * 2);
                std::size_t i = 0;
                while (i < cur.size()) {
                    if (cur.compare(i, 2, "M_") == 0 &&
                        cur.compare(i, 15, "M___multi_comp_") != 0) {
                        std::size_t name_end = i + 2;
                        while (name_end < cur.size() && is_word_char(cur[name_end])) ++name_end;
                        if (name_end < cur.size() && cur[name_end] == '(') {
                            std::size_t close = cur.find(')', name_end + 1);
                            if (close != std::string::npos) {
                                std::string_view inner(
                                    cur.data() + name_end + 1, close - (name_end + 1));
                                next.append(cur.substr(i, name_end + 1 - i));
                                if (!trim_copy(inner).empty()) {
                                    next.append(inner);
                                    next.push_back(',');
                                }
                                next.append(link);
                                next.push_back(')');
                                i = close + 1;
                                continue;
                            }
                        }
                    }
                    next.push_back(cur[i]);
                    ++i;
                }
                cur = std::move(next);
            }
            pat = std::move(cur);
        }
    };

    std::set<std::string> needed_lhs;
    std::set_difference(rhs_links.begin(), rhs_links.end(),
                        lhs_links.begin(), lhs_links.end(),
                        std::inserter(needed_lhs, needed_lhs.end()));
    std::set<std::string> needed_rhs;
    std::set_difference(lhs_links.begin(), lhs_links.end(),
                        rhs_links.begin(), rhs_links.end(),
                        std::inserter(needed_rhs, needed_rhs.end()));
    add_unbound_links(reactants, needed_lhs);
    add_unbound_links(products, needed_rhs);
}

std::pair<std::vector<std::string>, std::vector<std::string>>
aligned_multi_anchor_links(const std::vector<std::string>& reactants,
                           const std::vector<std::string>& products) {
    std::vector<std::string> r_copy = reactants;
    std::vector<std::string> p_copy = products;
    align_multi_anchor_links(r_copy, p_copy);
    return {std::move(r_copy), std::move(p_copy)};
}

std::optional<std::string> try_factor_elementary_multi_rate(
    std::string_view rate_expr,
    const std::vector<std::string>& reactant_species_ids,
    const SBMLModel& model) {
    if (reactant_species_ids.empty()) return std::nullopt;
    OrderedMap<std::string, int> counts;
    for (const auto& sp_id : reactant_species_ids) {
        counts[sp_id] += 1;
    }

    std::string parse_err;
    MathExprPtr tree = parse_math_expr(rate_expr, &parse_err);
    if (!tree) return std::nullopt;

    std::vector<MathExprPtr> factors;
    std::function<void(const MathExprPtr&)> collect_mul = [&](const MathExprPtr& node) {
        if (!node) return;
        if (const auto* bin = std::get_if<BinOpExpr>(&node->node);
            bin != nullptr && bin->op == BinOpKind::Mul) {
            collect_mul(bin->left);
            collect_mul(bin->right);
        } else {
            factors.push_back(node);
        }
    };
    collect_mul(tree);

    std::vector<MathExprPtr> remaining = std::move(factors);
    double extra_scalar = 1.0;
    std::vector<std::string> extra_divisors;
    std::set<std::string> reserved_names = _reserved_model_names(model);
    UnparseOptions uopts;
    uopts.caret_power = true;
    uopts.unwrap_bng_prefix = true;
    uopts.c_logical_ops = false;
    uopts.normalize_numbers = true;

    for (const auto& [sp_id, stoich] : counts) {
        std::string std = standardize_name(sp_id);
        std::string amt_name = (reserved_names.count(std + "_amt") == 0)
            ? (std + "_amt")
            : std::string{};
        std::string conc_call = "_c_" + std;
        int matched = 0;
        std::vector<MathExprPtr> next_remaining;

        auto sp_it = model.species.find(sp_id);
        for (const auto& fac : remaining) {
            if (matched < stoich) {
                if (const auto* sym = std::get_if<SymbolExpr>(&fac->node)) {
                    if (sym->name == std || (!amt_name.empty() && sym->name == amt_name)) {
                        ++matched;
                        continue;
                    }
                }
                if (const auto* call = std::get_if<CallExpr>(&fac->node)) {
                    if (call->func == conc_call && call->args.empty()) {
                        ++matched;
                        if (sp_it != model.species.end() && !sp_it->second.compartment.empty()) {
                            extra_divisors.push_back(_current_compartment_size_expression(
                                sp_it->second.compartment, model));
                        }
                        continue;
                    }
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&fac->node);
                    bin != nullptr && bin->op == BinOpKind::Div) {
                    if (const auto* lsym = std::get_if<SymbolExpr>(&bin->left->node)) {
                        if (lsym->name == std ||
                            (!amt_name.empty() && lsym->name == amt_name)) {
                            ++matched;
                            extra_divisors.push_back(unparse_math_expr(bin->right, uopts));
                            continue;
                        }
                    }
                }
            }
            next_remaining.push_back(fac);
        }
        if (matched != stoich) return std::nullopt;
        remaining = std::move(next_remaining);
        if (stoich > 1) {
            double fact = 1.0;
            for (int k = 2; k <= stoich; ++k) fact *= static_cast<double>(k);
            extra_scalar *= fact;
        }
    }

    std::string residual;
    if (remaining.empty()) {
        residual = "1";
    } else {
        std::vector<std::string> parts;
        parts.reserve(remaining.size());
        for (const auto& fac : remaining) {
            parts.push_back("(" + unparse_math_expr(fac, uopts) + ")");
        }
        residual = join_strings(parts, " * ");
    }

    for (const auto& [sp_id, _] : counts) {
        std::string std = standardize_name(sp_id);
        if (contains_word_literal(residual, "_c_" + std) ||
            contains_word_literal(residual, std) ||
            (reserved_names.count(std + "_amt") == 0 &&
             contains_word_literal(residual, std + "_amt"))) {
            return std::nullopt;
        }
    }
    if (extra_scalar != 1.0) {
        residual = "(" + format_number(extra_scalar) + ") * (" + residual + ")";
    }
    for (const auto& div : extra_divisors) {
        residual = "(" + residual + ") / (" + div + ")";
    }
    return residual;
}

bool multi_expression_mentions_species(std::string_view expression,
                                       std::string_view species_id) {
    std::string standardized = standardize_name(species_id);
    for (const auto& run : id_runs(expression)) {
        if (standardize_name(run) == standardized) return true;
    }
    std::string conc_needle = "_c_" + ascii_lower(standardized);
    for (const auto& cname : find_call_site_names(expression)) {
        if (ascii_lower(cname) == conc_needle) return true;
    }
    std::string amt_needle = ascii_lower(standardized) + "_amt";
    return contains_word_literal(expression, amt_needle, true);
}

std::optional<std::vector<std::string>> expand_multi_reaction_rules(
    std::string_view reaction_id_sv,
    const SBMLReaction& reaction,
    std::string_view candidate_label,
    SBMLModel& model,
    const CoreSCT& sct,
    const OrderedMap<std::string, Species>& structures,
    const std::set<std::string>& non_reaction_state_species,
    std::set<std::string>& used_labels,
    const std::set<std::string>& observable_converted_rules,
    std::vector<std::string>* time_rate_functions,
    bool replace_loc_params,
    bool species_compartment_prefix,
    const std::set<std::string>& synthetic_rate_rule_variables) {
    if (!model.multi_executable) return std::nullopt;

    std::string reaction_id(reaction_id_sv);
    std::string candidate(candidate_label);
    const auto& variants_map = model.multi_species_pattern_variants;

    OrderedMap<std::pair<std::string, std::string>, ParsedFeatureCountSpec> dynamic_fc_entries;
    for (const auto& [key_pair, raw_json] : model.multi_feature_count_specs_json) {
        std::string rxn;
        std::string sref;
        std::string sf_id;
        std::size_t sep2 = key_pair.second.find("::");
        if (sep2 != std::string::npos) {
            rxn = key_pair.first;
            sref = key_pair.second.substr(0, sep2);
            sf_id = key_pair.second.substr(sep2 + 2);
        } else {
            std::size_t sep1 = key_pair.first.find("::");
            if (sep1 == std::string::npos) continue;
            rxn = key_pair.first.substr(0, sep1);
            sref = key_pair.first.substr(sep1 + 2);
            sf_id = key_pair.second;
        }
        if (rxn != reaction_id) continue;
        ParsedFeatureCountSpec parsed = parse_feature_count_spec_json(raw_json);
        if (parsed.is_dynamic) {
            dynamic_fc_entries.insert_or_assign(
                std::make_pair(std::move(sref), std::move(sf_id)), std::move(parsed));
        }
    }

    std::vector<const SBMLSpeciesReference*> active_reactants;
    for (const auto& ref : reaction.reactants) {
        if (!is_ghost_empty_set(ref.species, &model) &&
            non_reaction_state_species.count(ref.species) == 0) {
            active_reactants.push_back(&ref);
        }
    }
    std::vector<const SBMLSpeciesReference*> active_products;
    for (const auto& ref : reaction.products) {
        if (!is_ghost_empty_set(ref.species, &model) &&
            non_reaction_state_species.count(ref.species) == 0) {
            active_products.push_back(&ref);
        }
    }

    bool has_multi_variant = false;
    auto check_variants = [&](const std::vector<const SBMLSpeciesReference*>& refs) {
        for (const auto* ref : refs) {
            if (auto vit = variants_map.find(ref->species);
                vit != variants_map.end() && vit->second.size() > 1) {
                has_multi_variant = true;
                return;
            }
        }
    };
    check_variants(active_reactants);
    if (!has_multi_variant) check_variants(active_products);
    if (!has_multi_variant && dynamic_fc_entries.empty()) return std::nullopt;

    std::set<std::string> mapped_ref_ids;
    for (const auto* prod : active_products) {
        for (const auto& mapping : prod->multi_component_maps) {
            mapped_ref_ids.insert(mapping.reactant);
        }
    }
    for (const auto& [key, _] : dynamic_fc_entries) {
        mapped_ref_ids.insert(key.first);
    }

    struct ReactantGroup {
        std::vector<std::pair<const SBMLSpeciesReference*, std::string>> refs;
        std::vector<std::vector<int>> combos;
    };
    std::vector<ReactantGroup> reactant_groups;
    std::set<std::size_t> consumed_ref_indices;

    auto species_default_comp = [&](const std::string& sp_id) -> std::string {
        auto sit = model.species.find(sp_id);
        return (sit != model.species.end()) ? sit->second.compartment : std::string{};
    };

    for (std::size_t idx = 0; idx < active_reactants.size(); ++idx) {
        if (consumed_ref_indices.count(idx) > 0) continue;
        const SBMLSpeciesReference* ref = active_reactants[idx];
        int stoich = static_cast<int>(std::nearbyint(ref->stoichiometry));
        std::string comp = multi_reference_compartment(
            *ref, model, species_default_comp(ref->species));
        int n_vars = 1;
        if (auto vit = variants_map.find(ref->species);
            vit != variants_map.end() && !vit->second.empty()) {
            n_vars = static_cast<int>(vit->second.size());
        }
        std::string ref_id = ref->id.value_or("");
        if (!ref_id.empty() && mapped_ref_ids.count(ref_id) > 0) {
            for (int s = 0; s < stoich; ++s) {
                ReactantGroup grp;
                grp.refs.emplace_back(ref, comp);
                for (int v = 0; v < n_vars; ++v) grp.combos.push_back({v});
                reactant_groups.push_back(std::move(grp));
            }
            consumed_ref_indices.insert(idx);
        } else {
            ReactantGroup grp;
            for (int s = 0; s < stoich; ++s) grp.refs.emplace_back(ref, comp);
            consumed_ref_indices.insert(idx);
            for (std::size_t j = idx + 1; j < active_reactants.size(); ++j) {
                if (consumed_ref_indices.count(j) > 0) continue;
                const SBMLSpeciesReference* other = active_reactants[j];
                std::string other_id = other->id.value_or("");
                std::string other_comp = multi_reference_compartment(
                    *other, model, species_default_comp(other->species));
                if ((other_id.empty() || mapped_ref_ids.count(other_id) == 0) &&
                    other->species == ref->species && other_comp == comp) {
                    int o_stoich = static_cast<int>(std::nearbyint(other->stoichiometry));
                    for (int s = 0; s < o_stoich; ++s) grp.refs.emplace_back(other, other_comp);
                    consumed_ref_indices.insert(j);
                }
            }
            int total_k = static_cast<int>(grp.refs.size());
            std::vector<int> cur;
            generate_combinations_with_replacement(n_vars, total_k, 0, cur, grp.combos);
            reactant_groups.push_back(std::move(grp));
        }
    }

    auto render_species_variant = [&](const std::string& sp_id,
                                      int v_idx,
                                      const std::string& comp_override) -> std::string {
        auto vit = variants_map.find(sp_id);
        if (vit != variants_map.end() && v_idx >= 0 &&
            static_cast<std::size_t>(v_idx) < vit->second.size()) {
            Species st = read_from_string(vit->second[static_cast<std::size_t>(v_idx)]);
            if (!comp_override.empty()) {
                override_structure_compartment(st, comp_override, species_default_comp(sp_id));
            }
            std::string rendered = _pattern(st);
            if (species_compartment_prefix && !comp_override.empty()) {
                rendered = multi_species_compartment_prefix(rendered, comp_override);
            }
            return rendered;
        }
        return multi_reaction_pattern(
            sp_id, sct, model, comp_override, species_compartment_prefix);
    };

    auto state_map_of = [](const Species& st) -> std::map<std::pair<int, std::string>, std::string> {
        std::map<std::pair<int, std::string>, std::string> out;
        for (std::size_t mi = 0; mi < st.molecules.size(); ++mi) {
            for (const auto& comp : st.molecules[mi].components) {
                if (!comp.active_state.empty()) {
                    out[{static_cast<int>(mi), comp.name}] = comp.active_state;
                }
            }
        }
        return out;
    };

    // Bounded Cartesian product of reactant_groups (cap at 256)
    std::size_t total_combos = 1;
    bool overflow = false;
    for (const auto& grp : reactant_groups) {
        if (grp.combos.empty()) {
            total_combos = 0;
            break;
        }
        if (total_combos > 256 / grp.combos.size()) {
            if (total_combos * grp.combos.size() > 256) {
                overflow = true;
                break;
            }
        }
        total_combos *= grp.combos.size();
        if (total_combos > 256) {
            overflow = true;
            break;
        }
    }
    if (overflow) {
        _record_import_warning(
            model,
            "Reaction \"" + reaction_id + "\" DNF expansion exceeds 256 rules; omitted.",
            "package:multi",
            "dropped");
        return std::vector<std::string>{};
    }

    std::vector<std::vector<std::vector<int>>> all_reactant_combos;
    if (total_combos > 0) {
        all_reactant_combos.emplace_back();
        for (const auto& grp : reactant_groups) {
            std::vector<std::vector<std::vector<int>>> next;
            next.reserve(all_reactant_combos.size() * grp.combos.size());
            for (const auto& prefix : all_reactant_combos) {
                for (const auto& choice : grp.combos) {
                    auto extended = prefix;
                    extended.push_back(choice);
                    next.push_back(std::move(extended));
                }
            }
            all_reactant_combos = std::move(next);
        }
    }

    std::vector<std::string> emitted_lines;
    int branch_num = 0;
    for (const auto& group_choices : all_reactant_combos) {
        ++branch_num;
        std::vector<std::string> chosen_reactants;
        std::vector<std::string> chosen_reactant_sp_ids;
        std::unordered_map<std::string, int> ref_variant_overrides;
        std::vector<std::pair<std::string, Species>> chosen_reactant_structs;

        for (std::size_t gi = 0; gi < reactant_groups.size(); ++gi) {
            const auto& grp = reactant_groups[gi];
            const auto& choice_tuple = group_choices[gi];
            for (std::size_t ri = 0; ri < grp.refs.size(); ++ri) {
                const SBMLSpeciesReference* ref = grp.refs[ri].first;
                const std::string& comp = grp.refs[ri].second;
                int v_idx = choice_tuple[ri];
                if (ref->id.has_value() && !ref->id->empty()) {
                    ref_variant_overrides[*ref->id] = v_idx;
                }
                chosen_reactants.push_back(render_species_variant(ref->species, v_idx, comp));
                chosen_reactant_sp_ids.push_back(ref->species);
                auto vit = variants_map.find(ref->species);
                if (vit != variants_map.end() && v_idx >= 0 &&
                    static_cast<std::size_t>(v_idx) < vit->second.size()) {
                    chosen_reactant_structs.emplace_back(
                        ref->species,
                        read_from_string(vit->second[static_cast<std::size_t>(v_idx)]));
                }
            }
        }

        OrderedMap<std::pair<std::string, std::string>, int> fc_overrides;
        for (const auto& [key, spec] : dynamic_fc_entries) {
            int v_idx = 0;
            if (auto oit = ref_variant_overrides.find(key.first);
                oit != ref_variant_overrides.end()) {
                v_idx = oit->second;
            }
            if (v_idx >= 0 &&
                static_cast<std::size_t>(v_idx) < spec.variant_counts.size()) {
                fc_overrides.insert_or_assign(
                    key, spec.variant_counts[static_cast<std::size_t>(v_idx)]);
            }
        }

        auto inherit_multi_spectators = [&](const std::string& prod_sp_id,
                                            const Species& base_struct) -> std::vector<Species> {
            auto psp_it = model.species.find(prod_sp_id);
            std::optional<std::string> prod_st = (psp_it != model.species.end())
                ? psp_it->second.species_type
                : std::nullopt;
            if (!prod_st.has_value() || prod_st->empty()) return {base_struct};

            std::vector<std::pair<std::string, const Species*>> same_type_reactants;
            for (const auto& [r_id, r_st] : chosen_reactant_structs) {
                auto rsp_it = model.species.find(r_id);
                std::optional<std::string> r_type = (rsp_it != model.species.end())
                    ? rsp_it->second.species_type
                    : std::nullopt;
                if (r_type == prod_st && r_st.molecules.size() == base_struct.molecules.size()) {
                    same_type_reactants.emplace_back(r_id, &r_st);
                }
            }
            if (same_type_reactants.size() != 1) return {base_struct};

            const std::string& r_sp_id = same_type_reactants[0].first;
            const Species& r_struct = *same_type_reactants[0].second;
            const OrderedMap<std::pair<int, std::string>, std::set<std::string>>* allowed_by_comp =
                nullptr;
            if (auto abit = model.multi_species_allowed_feature_states.find(r_sp_id);
                abit != model.multi_species_allowed_feature_states.end()) {
                allowed_by_comp = &abit->second;
            }

            std::vector<Species> candidates;
            candidates.push_back(base_struct.copy());
            for (std::size_t mi = 0; mi < r_struct.molecules.size(); ++mi) {
                const Molecule& r_mol = r_struct.molecules[mi];
                const Molecule& p_mol = base_struct.molecules[mi];
                if (r_mol.name != p_mol.name) continue;

                OrderedMap<std::string, std::vector<std::size_t>> r_groups;
                for (std::size_t ci = 0; ci < r_mol.components.size(); ++ci) {
                    r_groups[r_mol.components[ci].name].push_back(ci);
                }
                OrderedMap<std::string, std::vector<std::size_t>> p_groups;
                for (std::size_t ci = 0; ci < p_mol.components.size(); ++ci) {
                    p_groups[p_mol.components[ci].name].push_back(ci);
                }

                for (const auto& [comp_name, r_indices] : r_groups) {
                    std::vector<std::size_t> p_indices;
                    if (auto pgit = p_groups.find(comp_name); pgit != p_groups.end()) {
                        p_indices = pgit->second;
                    }
                    if (p_indices.empty()) {
                        for (auto& cand : candidates) {
                            for (std::size_t ri : r_indices) {
                                cand.molecules[mi].components.push_back(
                                    r_mol.components[ri].copy());
                            }
                        }
                        continue;
                    }
                    if (r_indices.size() == 1 && p_indices.size() == 1) {
                        const std::string& r_state = r_mol.components[r_indices[0]].active_state;
                        const std::string& p_state = p_mol.components[p_indices[0]].active_state;
                        if (!r_state.empty() && p_state.empty()) {
                            for (auto& cand : candidates) {
                                cand.molecules[mi].components[p_indices[0]].active_state = r_state;
                            }
                        }
                        continue;
                    }
                    if (r_indices.size() > 1 && p_indices.size() == r_indices.size()) {
                        std::vector<std::string> r_states;
                        r_states.reserve(r_indices.size());
                        bool any_r = false;
                        for (std::size_t ri : r_indices) {
                            const auto& st = r_mol.components[ri].active_state;
                            if (!st.empty()) any_r = true;
                            r_states.push_back(st);
                        }
                        std::vector<std::string> p_explicit;
                        for (std::size_t pi : p_indices) {
                            if (!p_mol.components[pi].active_state.empty()) {
                                p_explicit.push_back(p_mol.components[pi].active_state);
                            }
                        }
                        if (!any_r || p_explicit.size() >= p_indices.size()) continue;
                        if (p_explicit.empty()) {
                            for (auto& cand : candidates) {
                                for (std::size_t k = 0; k < r_indices.size(); ++k) {
                                    if (!r_mol.components[r_indices[k]].active_state.empty()) {
                                        cand.molecules[mi].components[p_indices[k]].active_state =
                                            r_mol.components[r_indices[k]].active_state;
                                    }
                                }
                            }
                            continue;
                        }
                        const std::set<std::string>* allowed_vals = nullptr;
                        if (allowed_by_comp != nullptr) {
                            auto avit = allowed_by_comp->find({static_cast<int>(mi), comp_name});
                            if (avit != allowed_by_comp->end()) allowed_vals = &avit->second;
                        }
                        std::vector<int> eligible;
                        for (std::size_t k = 0; k < r_states.size(); ++k) {
                            if (!r_states[k].empty() &&
                                (allowed_vals == nullptr || allowed_vals->empty() ||
                                 allowed_vals->count(r_states[k]) > 0)) {
                                eligible.push_back(static_cast<int>(k));
                            }
                        }
                        if (eligible.size() < p_explicit.size()) {
                            eligible.clear();
                            for (std::size_t k = 0; k < r_states.size(); ++k) {
                                if (!r_states[k].empty()) eligible.push_back(static_cast<int>(k));
                            }
                        }
                        if (eligible.size() < p_explicit.size()) {
                            eligible.clear();
                            for (std::size_t k = 0; k < r_indices.size(); ++k) {
                                eligible.push_back(static_cast<int>(k));
                            }
                        }

                        std::vector<std::vector<int>> chosen_combos;
                        std::vector<int> cur_c;
                        generate_combinations(eligible, p_explicit.size(), 0, cur_c, chosen_combos);

                        std::set<std::pair<std::vector<std::string>, std::vector<std::string>>> seen_trans;
                        std::vector<std::vector<std::string>> slot_assignments;
                        for (const auto& chosen_slots : chosen_combos) {
                            std::set<int> chosen_set(chosen_slots.begin(), chosen_slots.end());
                            std::vector<std::string> replaced_sig;
                            for (int k : chosen_slots) replaced_sig.push_back(r_states[k]);
                            std::sort(replaced_sig.begin(), replaced_sig.end());
                            std::vector<std::string> spectator_sig;
                            for (std::size_t k = 0; k < r_indices.size(); ++k) {
                                if (chosen_set.count(static_cast<int>(k)) == 0) {
                                    spectator_sig.push_back(r_states[k]);
                                }
                            }
                            std::sort(spectator_sig.begin(), spectator_sig.end());
                            if (!seen_trans.emplace(std::move(replaced_sig), std::move(spectator_sig))
                                     .second) {
                                continue;
                            }
                            std::vector<std::string> slots_out = r_states;
                            for (std::size_t pos_idx = 0; pos_idx < chosen_slots.size(); ++pos_idx) {
                                slots_out[static_cast<std::size_t>(chosen_slots[pos_idx])] =
                                    p_explicit[pos_idx];
                            }
                            slot_assignments.push_back(std::move(slots_out));
                        }
                        if (slot_assignments.empty()) continue;
                        std::vector<Species> next_candidates;
                        next_candidates.reserve(candidates.size() * slot_assignments.size());
                        for (const auto& cand : candidates) {
                            for (const auto& slots_out : slot_assignments) {
                                Species cloned = cand.copy();
                                for (std::size_t k = 0; k < p_indices.size(); ++k) {
                                    cloned.molecules[mi].components[p_indices[k]].active_state =
                                        slots_out[k];
                                }
                                next_candidates.push_back(std::move(cloned));
                            }
                        }
                        candidates = std::move(next_candidates);
                    }
                }
            }
            return candidates;
        };

        std::vector<std::vector<std::string>> product_variant_choices;
        bool product_failed = false;
        for (const SBMLSpeciesReference* prod_ref : active_products) {
            std::string prod_comp = multi_reference_compartment(
                *prod_ref, model, species_default_comp(prod_ref->species));
            std::vector<std::string> prod_variants;
            if (auto pvit = variants_map.find(prod_ref->species); pvit != variants_map.end()) {
                prod_variants = pvit->second;
            }
            int stoich_count = static_cast<int>(std::nearbyint(prod_ref->stoichiometry));
            if (prod_variants.size() <= 1) {
                auto mapped = multi_product_structure(
                    model, prod_ref->species, reaction, *prod_ref, 0, &ref_variant_overrides);
                std::optional<Species> base_struct = std::move(mapped);
                if (!base_struct.has_value()) {
                    std::string raw_pat;
                    if (!prod_variants.empty()) {
                        raw_pat = prod_variants[0];
                    } else if (auto pit = model.multi_species_patterns.find(prod_ref->species);
                               pit != model.multi_species_patterns.end()) {
                        raw_pat = pit->second;
                    }
                    if (!raw_pat.empty()) {
                        base_struct = parse_pattern_strict(raw_pat);
                    }
                }
                if (base_struct.has_value()) {
                    auto inherited_structs = inherit_multi_spectators(prod_ref->species, *base_struct);
                    std::vector<std::string> rendered_options;
                    for (auto& p_struct : inherited_structs) {
                        override_structure_compartment(
                            p_struct, prod_comp, species_default_comp(prod_ref->species));
                        std::string p_pat = _pattern(p_struct, prod_comp);
                        if (species_compartment_prefix) {
                            p_pat = multi_species_compartment_prefix(p_pat, prod_comp);
                        }
                        rendered_options.push_back(std::move(p_pat));
                    }
                    for (int s = 0; s < stoich_count; ++s) {
                        product_variant_choices.push_back(rendered_options);
                    }
                } else {
                    std::string p_pat = render_species_variant(prod_ref->species, 0, prod_comp);
                    for (int s = 0; s < stoich_count; ++s) {
                        product_variant_choices.push_back({p_pat});
                    }
                }
                continue;
            }

            // Disjunctive product: match uniquely against reactant variant states
            auto psp_it = model.species.find(prod_ref->species);
            std::optional<std::string> prod_type = (psp_it != model.species.end())
                ? psp_it->second.species_type
                : std::nullopt;
            std::map<std::pair<int, std::string>, std::string> expected_states;
            std::vector<std::pair<std::string, const Species*>> same_type_reactants;
            for (const auto& [r_id, r_st] : chosen_reactant_structs) {
                auto rsp_it = model.species.find(r_id);
                std::optional<std::string> r_type = (rsp_it != model.species.end())
                    ? rsp_it->second.species_type
                    : std::nullopt;
                if (r_type == prod_type) {
                    same_type_reactants.emplace_back(r_id, &r_st);
                }
            }
            if (same_type_reactants.size() == 1) {
                expected_states = state_map_of(*same_type_reactants[0].second);
            }
            std::vector<std::map<std::pair<int, std::string>, std::string>> all_p_states;
            all_p_states.reserve(prod_variants.size());
            for (const auto& vt : prod_variants) {
                all_p_states.push_back(state_map_of(read_from_string(vt)));
            }
            std::vector<int> matching_indices;
            for (std::size_t p_idx = 0; p_idx < prod_variants.size(); ++p_idx) {
                const auto& p_states = all_p_states[p_idx];
                if (!expected_states.empty()) {
                    std::set<std::pair<int, std::string>> shared_keys;
                    for (const auto& [k, _] : p_states) {
                        if (expected_states.find(k) != expected_states.end()) {
                            shared_keys.insert(k);
                        }
                    }
                    std::set<std::pair<int, std::string>> changed_keys;
                    for (const auto& k : shared_keys) {
                        std::set<std::string> vals_across;
                        for (const auto& st_map : all_p_states) {
                            auto it = st_map.find(k);
                            vals_across.insert(it != st_map.end() ? it->second : std::string{});
                        }
                        if (vals_across.size() == 1) {
                            auto it0 = all_p_states[0].find(k);
                            std::string v0 = (it0 != all_p_states[0].end()) ? it0->second : std::string{};
                            if (v0 != expected_states.at(k)) changed_keys.insert(k);
                        }
                    }
                    bool all_match = true;
                    for (const auto& k : shared_keys) {
                        if (changed_keys.count(k) > 0) continue;
                        if (p_states.at(k) != expected_states.at(k)) {
                            all_match = false;
                            break;
                        }
                    }
                    if (all_match) matching_indices.push_back(static_cast<int>(p_idx));
                }
            }
            if (matching_indices.size() != 1) {
                _record_import_warning(
                    model,
                    "Reaction \"" + reaction_id + "\" product \"" + prod_ref->species +
                        "\" has " + std::to_string(matching_indices.size()) +
                        " matching disjunctive variants; non-deterministic disjunctive products are not representable.",
                    "package:multi",
                    "dropped");
                product_failed = true;
                break;
            }
            int p_vidx = matching_indices[0];
            auto mapped = multi_product_structure(
                model, prod_ref->species, reaction, *prod_ref, p_vidx, &ref_variant_overrides);
            if (mapped.has_value()) {
                auto inherited_structs = inherit_multi_spectators(prod_ref->species, *mapped);
                std::vector<std::string> rendered_options;
                for (auto& p_struct : inherited_structs) {
                    std::string p_pat = _pattern(p_struct, prod_comp);
                    if (species_compartment_prefix) {
                        p_pat = multi_species_compartment_prefix(p_pat, prod_comp);
                    }
                    rendered_options.push_back(std::move(p_pat));
                }
                for (int s = 0; s < stoich_count; ++s) {
                    product_variant_choices.push_back(rendered_options);
                }
            } else {
                std::string p_pat = render_species_variant(prod_ref->species, p_vidx, prod_comp);
                for (int s = 0; s < stoich_count; ++s) {
                    product_variant_choices.push_back({p_pat});
                }
            }
        }
        if (product_failed) return std::vector<std::string>{};

        ProcessReactionRateOptions prr_opts;
        prr_opts.observable_converted_rules = observable_converted_rules;
        prr_opts.reactant_structures = &structures;
        prr_opts.conversion_factor = conversion_factor_for_reaction(reaction, model);
        prr_opts.replace_loc_params = replace_loc_params;
        prr_opts.synthetic_rate_rule_variables = synthetic_rate_rule_variables;
        prr_opts.feature_count_overrides = std::move(fc_overrides);

        ProcessedRate processed = process_reaction_rate(reaction, reaction_id, model, prr_opts);
        std::string rate = processed.rate_string;
        bool is_total = processed.is_total_rate;

        if (is_total && rate.find(',') == std::string::npos) {
            auto factored = try_factor_elementary_multi_rate(
                rate, chosen_reactant_sp_ids, model);
            if (factored.has_value()) {
                is_total = false;
                if (time_rate_functions != nullptr) {
                    std::string fn_name =
                        "_mrate_" + candidate + "_dnf" + std::to_string(branch_num);
                    time_rate_functions->push_back(fn_name + "() = " + *factored);
                    rate = fn_name + "()";
                } else {
                    rate = *factored;
                }
            }
        }

        if (is_total && model.multi_executable) {
            for (const auto& sp_id : chosen_reactant_sp_ids) {
                if (model.multi_abstract_species_ids.count(sp_id) > 0 &&
                    multi_expression_mentions_species(rate, sp_id)) {
                    _record_import_warning(
                        model,
                        "Reaction \"" + reaction_id +
                            "\" requires an aggregate TotalRate law on an abstract SBML-Multi pattern rule, which cannot be lowered soundly per concrete species.",
                        "package:multi",
                        "dropped");
                    return std::vector<std::string>{};
                }
            }
        }

        std::vector<std::vector<std::string>> product_combos{{}};
        if (!product_variant_choices.empty()) {
            for (const auto& choices : product_variant_choices) {
                std::vector<std::vector<std::string>> next;
                next.reserve(product_combos.size() * choices.size());
                for (const auto& prefix : product_combos) {
                    for (const auto& c : choices) {
                        auto ext = prefix;
                        ext.push_back(c);
                        next.push_back(std::move(ext));
                    }
                }
                product_combos = std::move(next);
            }
        }

        for (const auto& prod_combo : product_combos) {
            std::vector<std::string> branch_reactants = chosen_reactants;
            std::vector<std::string> branch_products = prod_combo;
            align_multi_anchor_links(branch_reactants, branch_products);
            std::string branch_rate = rate;

            std::vector<std::string> combined_pats = branch_reactants;
            combined_pats.insert(combined_pats.end(), branch_products.begin(), branch_products.end());
            if (reaction.multi_intra_species && has_real_multi_bond(combined_pats)) {
                std::size_t orig_branch_reactants = branch_reactants.size();
                if (branch_reactants.size() > 1) {
                    auto joined_r = join_intra_species_patterns(branch_reactants);
                    if (!joined_r.has_value()) {
                        _record_import_warning(
                            model,
                            "Intra-species reaction \"" + reaction_id +
                                "\" combines molecules in incompatible compartments and cannot be lowered.",
                            "package:multi",
                            "dropped");
                        return std::vector<std::string>{};
                    }
                    branch_reactants = {*joined_r};
                    if (!is_total) {
                        std::string branch_comp = _reaction_compartment_id(reaction, model);
                        if (!branch_comp.empty()) {
                            auto cit = model.compartments.find(branch_comp);
                            int sdim = (cit != model.compartments.end() &&
                                        cit->second.spatial_dimensions != 0.0)
                                ? static_cast<int>(cit->second.spatial_dimensions)
                                : 3;
                            if (cit == model.compartments.end() || sdim != 0) {
                                std::string vol_token =
                                    "__compartment_" + standardize_name(branch_comp) + "__";
                                std::string scale_div = (orig_branch_reactants > 2)
                                    ? ("(" + vol_token + ")**(" +
                                       std::to_string(orig_branch_reactants - 1) + ")")
                                    : vol_token;
                                if (auto sp = split_top_level_comma(branch_rate)) {
                                    branch_rate = "(" + sp->first + ") / (" + scale_div + "), " +
                                                  sp->second;
                                } else {
                                    branch_rate = "(" + branch_rate + ") / (" + scale_div + ")";
                                }
                            }
                        }
                    }
                }
                if (branch_products.size() > 1) {
                    auto joined_p = join_intra_species_patterns(branch_products);
                    if (!joined_p.has_value()) {
                        _record_import_warning(
                            model,
                            "Intra-species reaction \"" + reaction_id +
                                "\" produces molecules in incompatible compartments and cannot be lowered.",
                            "package:multi",
                            "dropped");
                        return std::vector<std::string>{};
                    }
                    branch_products = {*joined_p};
                }
            }

            std::vector<std::string> check_cross = branch_reactants;
            check_cross.insert(check_cross.end(), branch_products.begin(), branch_products.end());
            if (multi_has_incompatible_cross_compartment_bond(check_cross, model)) {
                _record_import_warning(
                    model,
                    "Reaction \"" + reaction_id +
                        "\" bonds Multi molecules across compartments whose spatial dimensions are not adjacent (|dim1 - dim2| != 1).",
                    "package:multi",
                    "dropped");
                return std::vector<std::string>{};
            }

            std::string base_rule_label = candidate + "_dnf" + std::to_string(branch_num);
            std::string rule_label = base_rule_label;
            int suffix = 2;
            while (used_labels.count(rule_label) > 0) {
                rule_label = base_rule_label + "_" + std::to_string(suffix);
                ++suffix;
            }
            used_labels.insert(rule_label);
            std::string total_mod = is_total ? " TotalRate" : "";
            std::string r_txt = branch_reactants.empty() ? "0" : join_strings(branch_reactants, " + ");
            std::string p_txt = branch_products.empty() ? "0" : join_strings(branch_products, " + ");
            emitted_lines.push_back(
                rule_label + ": " + r_txt + " -> " + p_txt + " " + branch_rate + total_mod);
        }
    }

    return emitted_lines;
}

MultiComponentMapOutcome handle_multi_component_map_permutation(
    std::string_view reaction_id_sv,
    const SBMLReaction& reaction,
    SBMLModel& model,
    bool species_compartment_prefix) {
    std::string reaction_id(reaction_id_sv);
    std::vector<const SBMLSpeciesReference*> active_reactants;
    for (const auto& ref : reaction.reactants) {
        if (!is_ghost_empty_set(ref.species, &model)) active_reactants.push_back(&ref);
    }
    std::vector<const SBMLSpeciesReference*> active_products;
    for (const auto& ref : reaction.products) {
        if (!is_ghost_empty_set(ref.species, &model)) active_products.push_back(&ref);
    }
    bool any_maps = false;
    for (const auto* ref : active_products) {
        if (!ref->multi_component_maps.empty()) {
            any_maps = true;
            break;
        }
    }
    if (!any_maps) return {};

    bool has_mapped_change = false;
    std::unordered_map<int, int> mol_map_1to1;
    bool can_expand_1to1 =
        active_reactants.size() == 1 && active_products.size() == 1 &&
        static_cast<int>(std::nearbyint(active_reactants[0]->stoichiometry)) == 1 &&
        static_cast<int>(std::nearbyint(active_products[0]->stoichiometry)) == 1;

    for (const auto* prod_ref : active_products) {
        if (prod_ref->multi_component_maps.empty()) continue;
        auto psp_it = model.species.find(prod_ref->species);
        std::string prod_type = (psp_it != model.species.end() &&
                                 psp_it->second.species_type.has_value())
            ? *psp_it->second.species_type
            : std::string{};
        auto pp_it = model.multi_species_patterns.find(prod_ref->species);
        std::string prod_pattern = (pp_it != model.multi_species_patterns.end())
            ? pp_it->second
            : std::string{};
        if (prod_type.empty() || prod_pattern.empty()) continue;
        auto prod_struct = parse_pattern_strict(prod_pattern);
        if (!prod_struct.has_value()) continue;

        for (const auto& mapping : prod_ref->multi_component_maps) {
            const SBMLSpeciesReference* src_ref = nullptr;
            for (const auto* item : active_reactants) {
                if (item->id.has_value() && *item->id == mapping.reactant) {
                    src_ref = item;
                    break;
                }
            }
            if (src_ref == nullptr) continue;
            auto ssp_it = model.species.find(src_ref->species);
            std::string src_type = (ssp_it != model.species.end() &&
                                    ssp_it->second.species_type.has_value())
                ? *ssp_it->second.species_type
                : std::string{};
            auto sp_it = model.multi_species_patterns.find(src_ref->species);
            std::string src_pattern = (sp_it != model.multi_species_patterns.end())
                ? sp_it->second
                : std::string{};
            if (src_type.empty() || src_pattern.empty()) continue;
            auto src_struct = parse_pattern_strict(src_pattern);
            if (!src_struct.has_value()) continue;

            auto src_loc = multi_alias_location(model, src_type, mapping.reactant_component);
            auto dst_loc = multi_alias_location(model, prod_type, mapping.product_component);
            if (!src_loc.has_value() || !dst_loc.has_value()) continue;

            std::vector<std::pair<int, int>> pairs;
            if (src_loc->kind == "molecule" && dst_loc->kind == "molecule") {
                pairs.emplace_back(src_loc->mol_index, dst_loc->mol_index);
            } else if (src_loc->kind == "molecule_group" && dst_loc->kind == "molecule_group") {
                std::size_t cnt = std::min(src_loc->mol_group.size(), dst_loc->mol_group.size());
                for (std::size_t k = 0; k < cnt; ++k) {
                    pairs.emplace_back(src_loc->mol_group[k], dst_loc->mol_group[k]);
                }
            } else if ((src_loc->kind == "component" || src_loc->kind == "component_group") &&
                       (dst_loc->kind == "component" || dst_loc->kind == "component_group")) {
                pairs.emplace_back(src_loc->mol_index, dst_loc->mol_index);
            }
            for (const auto& [s_idx, d_idx] : pairs) {
                if (s_idx < 0 || d_idx < 0 ||
                    static_cast<std::size_t>(s_idx) >= src_struct->molecules.size() ||
                    static_cast<std::size_t>(d_idx) >= prod_struct->molecules.size()) {
                    continue;
                }
                if (can_expand_1to1) mol_map_1to1[s_idx] = d_idx;
                const Molecule& s_mol = src_struct->molecules[static_cast<std::size_t>(s_idx)];
                const Molecule& d_mol = prod_struct->molecules[static_cast<std::size_t>(d_idx)];
                std::unordered_map<std::string, const Component*> s_by_name;
                for (const auto& c : s_mol.components) s_by_name[c.name] = &c;
                for (const auto& d_comp : d_mol.components) {
                    auto sit = s_by_name.find(d_comp.name);
                    if (sit == s_by_name.end()) continue;
                    const Component* s_comp = sit->second;
                    if (!s_comp->active_state.empty() && !d_comp.active_state.empty() &&
                        s_comp->active_state != d_comp.active_state) {
                        has_mapped_change = true;
                    }
                    if (s_comp->bonds != d_comp.bonds) {
                        has_mapped_change = true;
                    }
                }
            }
        }
    }

    if (!has_mapped_change) return {};

    auto dropped = [&](std::string msg) -> MultiComponentMapOutcome {
        MultiComponentMapOutcome out;
        out.kind = MultiComponentMapOutcome::Kind::Dropped;
        out.dropped_message = std::move(msg);
        return out;
    };

    if (!can_expand_1to1) {
        return dropped(
            "Reaction \"" + reaction_id +
            "\" speciesTypeComponentMapInProduct induces a non-identity permutation that collapses to a BNGL no-op and cannot be expanded automatically.");
    }

    const SBMLSpeciesReference* src_ref = active_reactants[0];
    const SBMLSpeciesReference* prod_ref = active_products[0];
    auto src_pit = model.multi_species_patterns.find(src_ref->species);
    auto prod_pit = model.multi_species_patterns.find(prod_ref->species);
    if (src_pit == model.multi_species_patterns.end() || src_pit->second.empty() ||
        prod_pit == model.multi_species_patterns.end() || prod_pit->second.empty()) {
        return dropped(
            "Reaction \"" + reaction_id +
            "\" speciesTypeComponentMapInProduct permutation collapsed to a BNGL no-op.");
    }

    Species src_struct = read_from_string(src_pit->second);
    auto mapped_prod_opt = multi_product_structure(model, prod_ref->species, reaction, *prod_ref);
    Species mapped_prod = mapped_prod_opt.has_value()
        ? std::move(*mapped_prod_opt)
        : read_from_string(prod_pit->second);

    bool bijection_ok = (src_struct.molecules.size() == mapped_prod.molecules.size()) &&
                        (mol_map_1to1.size() == src_struct.molecules.size());
    if (bijection_ok) {
        std::set<int> dst_vals;
        for (std::size_t k = 0; k < src_struct.molecules.size(); ++k) {
            auto mit = mol_map_1to1.find(static_cast<int>(k));
            if (mit == mol_map_1to1.end() || mit->second < 0 ||
                static_cast<std::size_t>(mit->second) >= mapped_prod.molecules.size()) {
                bijection_ok = false;
                break;
            }
            dst_vals.insert(mit->second);
        }
        if (dst_vals.size() != mapped_prod.molecules.size()) bijection_ok = false;
    }
    if (!bijection_ok) {
        return dropped(
            "Reaction \"" + reaction_id +
            "\" speciesTypeComponentMapInProduct permutation collapsed to a BNGL no-op without a complete molecule bijection.");
    }

    auto defs = multi_molecule_type_definitions(model);
    struct SlotSpec {
        int mol_idx;
        std::string comp_name;
        std::vector<std::string> states;
    };
    std::vector<SlotSpec> slots;

    for (std::size_t mi = 0; mi < src_struct.molecules.size(); ++mi) {
        const Molecule& mol = src_struct.molecules[mi];
        auto dit = defs.find(mol.name);
        if (dit == defs.end()) {
            return dropped(
                "Reaction \"" + reaction_id +
                "\" speciesTypeComponentMapInProduct permutation collapsed to a BNGL no-op for an undeclared molecule type.");
        }
        const auto& mt_comps = dit->second;
        std::unordered_map<std::string, std::vector<const Component*>> present_by_name;
        for (const auto& c : mol.components) present_by_name[c.name].push_back(&c);
        std::unordered_map<std::string, int> mt_counts;
        for (const auto& [cname, states] : mt_comps) {
            mt_counts[cname] += 1;
            if (states.empty()) {
                const auto& plist = present_by_name[cname];
                if (static_cast<int>(plist.size()) < mt_counts[cname]) {
                    return dropped(
                        "Reaction \"" + reaction_id +
                        "\" speciesTypeComponentMapInProduct permutation depends on an unspecified binding site and cannot be expanded losslessly.");
                }
                for (const Component* c : plist) {
                    for (const auto& b : c->bonds) {
                        if (b == "+" || b == "?") {
                            return dropped(
                                "Reaction \"" + reaction_id +
                                "\" speciesTypeComponentMapInProduct permutation depends on a wildcard binding site and cannot be expanded losslessly.");
                        }
                    }
                }
            }
        }
        std::set<std::string> seen_state_names;
        for (const auto& [cname, states] : mt_comps) {
            if (states.size() < 2 || !seen_state_names.insert(cname).second) continue;
            auto pbit = present_by_name.find(cname);
            if (pbit == present_by_name.end() || pbit->second.empty()) {
                slots.push_back(SlotSpec{static_cast<int>(mi), cname, states});
            } else if (pbit->second.size() == 1 && pbit->second[0]->active_state.empty()) {
                slots.push_back(SlotSpec{static_cast<int>(mi), cname, states});
            }
        }
    }

    if (slots.empty()) return {};

    std::size_t total_combos = 1;
    for (const auto& slot : slots) {
        if (slot.states.empty()) {
            total_combos = 0;
            break;
        }
        if (total_combos > 64 / slot.states.size()) {
            return dropped(
                "Reaction \"" + reaction_id +
                "\" speciesTypeComponentMapInProduct permutation requires expanding too many distinguishing feature states.");
        }
        total_combos *= slot.states.size();
        if (total_combos > 64) {
            return dropped(
                "Reaction \"" + reaction_id +
                "\" speciesTypeComponentMapInProduct permutation requires expanding too many distinguishing feature states.");
        }
    }

    auto species_default_comp = [&](const std::string& sp_id) -> std::string {
        auto sit = model.species.find(sp_id);
        return (sit != model.species.end()) ? sit->second.compartment : std::string{};
    };
    std::string src_default = species_default_comp(src_ref->species);
    std::string prod_default = species_default_comp(prod_ref->species);
    std::string src_comp = multi_reference_compartment(*src_ref, model, src_default);
    std::string prod_comp = multi_reference_compartment(*prod_ref, model, prod_default);

    std::vector<std::vector<std::string>> state_combos{{}};
    for (const auto& slot : slots) {
        std::vector<std::vector<std::string>> next;
        next.reserve(state_combos.size() * slot.states.size());
        for (const auto& prefix : state_combos) {
            for (const auto& st : slot.states) {
                auto ext = prefix;
                ext.push_back(st);
                next.push_back(std::move(ext));
            }
        }
        state_combos = std::move(next);
    }

    std::vector<std::pair<std::string, std::string>> expanded_pairs;
    std::set<std::pair<std::string, std::string>> seen_pairs;
    for (const auto& combo : state_combos) {
        Species r_clone = src_struct.copy();
        Species p_clone = mapped_prod.copy();
        for (std::size_t si = 0; si < slots.size(); ++si) {
            const auto& slot = slots[si];
            const std::string& chosen_state = combo[si];
            Molecule* r_mol = &r_clone.molecules[static_cast<std::size_t>(slot.mol_idx)];
            Molecule* p_mol = &p_clone.molecules[static_cast<std::size_t>(mol_map_1to1[slot.mol_idx])];
            for (Molecule* cmol : {r_mol, p_mol}) {
                Component* target_comp = nullptr;
                for (auto& c : cmol->components) {
                    if (c.name == slot.comp_name) {
                        target_comp = &c;
                        break;
                    }
                }
                if (target_comp != nullptr) {
                    target_comp->active_state = chosen_state;
                } else {
                    Component added(slot.comp_name, "", {}, {chosen_state});
                    added.set_active_state(chosen_state);
                    cmol->components.push_back(std::move(added));
                }
            }
        }
        override_structure_compartment(r_clone, src_comp, src_default);
        override_structure_compartment(p_clone, prod_comp, prod_default);
        std::string r_pat = _pattern(r_clone, src_comp);
        std::string p_pat = _pattern(p_clone, prod_comp);
        if (species_compartment_prefix) {
            r_pat = multi_species_compartment_prefix(r_pat, src_comp);
            p_pat = multi_species_compartment_prefix(p_pat, prod_comp);
        }
        if (r_pat != p_pat && seen_pairs.emplace(r_pat, p_pat).second) {
            expanded_pairs.emplace_back(std::move(r_pat), std::move(p_pat));
        }
    }

    if (!expanded_pairs.empty()) {
        MultiComponentMapOutcome out;
        out.kind = MultiComponentMapOutcome::Kind::Expanded;
        out.expanded_pairs = std::move(expanded_pairs);
        return out;
    }
    return {};
}

bool has_real_multi_bond(const std::vector<std::string>& patterns) {
    for (const auto& pat : patterns) {
        std::string cleaned;
        cleaned.reserve(pat.size());
        std::size_t i = 0;
        while (i < pat.size()) {
            if (pat.compare(i, 13, "__multi_comp_") == 0) {
                std::size_t lp = pat.find('(', i + 13);
                if (lp != std::string::npos) {
                    std::size_t rp = pat.find(')', lp + 1);
                    if (rp != std::string::npos) {
                        i = rp + 1;
                        continue;
                    }
                }
            }
            if (pat.compare(i, 5, "__in_") == 0 || pat.compare(i, 8, "__child_") == 0) {
                std::size_t excl = i;
                while (excl < pat.size() && pat[excl] != ',' && pat[excl] != ')' &&
                       pat[excl] != '!') {
                    ++excl;
                }
                if (excl < pat.size() && pat[excl] == '!') {
                    std::size_t d = excl + 1;
                    while (d < pat.size() && std::isdigit(static_cast<unsigned char>(pat[d]))) ++d;
                    if (d > excl + 1) {
                        i = d;
                        continue;
                    }
                }
            }
            cleaned.push_back(pat[i]);
            ++i;
        }
        for (std::size_t k = 0; k + 1 < cleaned.size(); ++k) {
            if (cleaned[k] == '!' &&
                std::isdigit(static_cast<unsigned char>(cleaned[k + 1]))) {
                return true;
            }
        }
    }
    return false;
}

std::optional<std::string> join_intra_species_patterns(
    const std::vector<std::string>& patterns) {
    if (patterns.empty()) return std::nullopt;
    if (patterns.size() == 1) return patterns[0];

    std::vector<std::string> comp_prefixes;
    std::vector<std::string> stripped;
    int next_bond = 1;

    for (const auto& pat : patterns) {
        std::string text = trim_copy(pat);
        std::string prefix;
        if (text.size() >= 3 && text[0] == '@' && is_word_char(text[1])) {
            std::size_t i = 1;
            while (i < text.size() && is_word_char(text[i])) ++i;
            if (i < text.size() && text[i] == ':') {
                prefix = text.substr(1, i - 1);
                text = trim_copy(text.substr(i + 1));
            }
        }
        comp_prefixes.push_back(prefix);

        std::unordered_map<std::string, std::string> bond_map;
        std::string remapped;
        remapped.reserve(text.size());
        std::size_t i = 0;
        while (i < text.size()) {
            if (text[i] == '!' && i + 1 < text.size() &&
                std::isdigit(static_cast<unsigned char>(text[i + 1]))) {
                std::size_t d = i + 1;
                while (d < text.size() && std::isdigit(static_cast<unsigned char>(text[d]))) ++d;
                std::string old_num = text.substr(i + 1, d - (i + 1));
                auto bit = bond_map.find(old_num);
                if (bit == bond_map.end()) {
                    bit = bond_map.emplace(old_num, std::to_string(next_bond++)).first;
                }
                remapped.push_back('!');
                remapped.append(bit->second);
                i = d;
            } else {
                remapped.push_back(text[i]);
                ++i;
            }
        }
        stripped.push_back(std::move(remapped));
    }

    std::set<std::string> unique_comps;
    for (const auto& c : comp_prefixes) {
        if (!c.empty()) unique_comps.insert(c);
    }
    if (unique_comps.size() > 1) return std::nullopt;
    std::string joined = join_strings(stripped, ".");
    if (!unique_comps.empty()) {
        return "@" + *unique_comps.begin() + ":" + joined;
    }
    return joined;
}

bool intra_products_can_stay_connected(const std::vector<std::string>& products,
                                       const SBMLModel& model) {
    auto defs = multi_molecule_type_definitions(model);
    if (defs.empty()) return true;

    for (const auto& pat : products) {
        std::string body = pat;
        if (!body.empty() && body[0] == '@') {
            std::size_t colon = body.find(':');
            if (colon != std::string::npos) {
                body = body.substr(colon + 1);
            }
        }
        auto parsed = parse_pattern_strict(body);
        if (!parsed.has_value()) return true;

        for (const auto& mol : parsed->molecules) {
            auto dit = defs.find(mol.name);
            if (dit == defs.end()) continue;
            const auto& mt_comps = dit->second;
            std::unordered_map<std::string, int> present_counts;
            for (const auto& comp : mol.components) {
                present_counts[comp.name] += 1;
                for (const auto& b : comp.bonds) {
                    if (b == "+" || b == "?") return true;
                }
            }
            std::unordered_map<std::string, int> mt_binding_counts;
            for (const auto& [cname, states] : mt_comps) {
                if (states.empty()) mt_binding_counts[cname] += 1;
            }
            for (const auto& [cname, total_cnt] : mt_binding_counts) {
                int have = present_counts.count(cname) ? present_counts[cname] : 0;
                if (have < total_cnt) return true;
            }
        }
    }
    return false;
}

bool multi_has_incompatible_cross_compartment_bond(
    const std::vector<std::string>& patterns,
    const SBMLModel& model) {
    if (!model.multi_executable || model.compartments.empty()) return false;
    std::unordered_map<std::string, int> comp_dims;
    for (const auto& [cid, comp] : model.compartments) {
        if (comp.is_type) continue;
        int dim = (comp.spatial_dimensions != 0.0)
            ? static_cast<int>(comp.spatial_dimensions)
            : 3;
        comp_dims[standardize_name(cid)] = std::max(1, dim);
    }

    for (const auto& pat : patterns) {
        std::string text = trim_copy(pat);
        if (text.empty() || text == "0") continue;
        std::string parse_text = rewrite_species_prefix_for_parser(text);
        auto parsed = parse_pattern_strict(parse_text);
        if (!parsed.has_value()) continue;

        std::string species_comp;
        if (text.size() >= 3 && text[0] == '@' && is_word_char(text[1])) {
            std::size_t i = 1;
            while (i < text.size() && is_word_char(text[i])) ++i;
            if (i < text.size() && text[i] == ':') {
                species_comp = standardize_name(text.substr(1, i - 1));
            }
        }

        std::unordered_map<std::string, std::set<std::string>> bond_comps;
        for (const auto& mol : parsed->molecules) {
            std::string mcomp = !mol.compartment.empty()
                ? standardize_name(mol.compartment)
                : species_comp;
            if (mcomp.empty()) continue;
            for (const auto& comp : mol.components) {
                for (const auto& b : comp.bonds) {
                    if (!b.empty() && b != "+" && b != "?") {
                        bond_comps[b].insert(mcomp);
                    }
                }
            }
        }
        for (const auto& [_bond, comps] : bond_comps) {
            if (comps.size() < 2) continue;
            std::vector<std::string> clist(comps.begin(), comps.end());
            for (std::size_t i = 0; i < clist.size(); ++i) {
                auto d1it = comp_dims.find(clist[i]);
                if (d1it == comp_dims.end()) continue;
                for (std::size_t j = i + 1; j < clist.size(); ++j) {
                    auto d2it = comp_dims.find(clist[j]);
                    if (d2it == comp_dims.end()) continue;
                    if (std::abs(d1it->second - d2it->second) != 1) return true;
                }
            }
        }
    }
    return false;
}

bool compartments_are_adjacent(std::string_view first_id,
                               std::string_view second_id,
                               const OrderedMap<std::string, SBMLCompartment>& compartments) {
    if (first_id.empty() || second_id.empty()) return false;
    auto fit = compartments.find(std::string(first_id));
    auto sit = compartments.find(std::string(second_id));
    if (fit == compartments.end() || sit == compartments.end()) return false;
    bool f_out_s = fit->second.outside.has_value() && *fit->second.outside == second_id;
    bool s_out_f = sit->second.outside.has_value() && *sit->second.outside == first_id;
    return f_out_s || s_out_f;
}

void attach_multi_writer_hooks(WriterHooks& hooks) {
    hooks.expand_multi_reaction = expand_multi_reaction_rules;
}

WriterHooks make_multi_writer_hooks() {
    WriterHooks hooks;
    attach_multi_writer_hooks(hooks);
    return hooks;
}

} // namespace bng::atomizer
