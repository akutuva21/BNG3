#include "atomizer/core.hpp"

#include <algorithm>
#include <cctype>
#include "atomizer/to_chars_compat.hpp"
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

#include "atomizer/math_builtins.hpp"

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Basic ASCII / UTF-8 / string utilities
// ---------------------------------------------------------------------------

bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool is_ident_start(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_ident_char(unsigned char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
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

bool contains_str(const std::vector<std::string>& items, std::string_view value) noexcept {
    for (const auto& item : items) {
        if (item == value) {
            return true;
        }
    }
    return false;
}

// Decode UTF-8 into Unicode code points (plus byte-offset mapping) so string
// edit distances and prefix/suffix slicing match Python's str semantics 1:1.
std::u32string utf8_to_u32(std::string_view s) {
    std::u32string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char32_t>(b0));
            ++i;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                out.push_back(static_cast<char32_t>(((b0 & 0x1F) << 6) | (b1 & 0x3F)));
                i += 2;
            } else {
                out.push_back(0xFFFD);
                ++i;
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                out.push_back(static_cast<char32_t>(
                    ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)));
                i += 3;
            } else {
                out.push_back(0xFFFD);
                ++i;
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                out.push_back(static_cast<char32_t>(
                    ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                    ((b2 & 0x3F) << 6) | (b3 & 0x3F)));
                i += 4;
            } else {
                out.push_back(0xFFFD);
                ++i;
            }
        } else {
            out.push_back(0xFFFD);
            ++i;
        }
    }
    return out;
}

std::string u32_to_utf8(std::u32string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char32_t cp : s) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

std::string u32_char_to_utf8(char32_t cp) {
    return u32_to_utf8(std::u32string_view(&cp, 1));
}

int dep_cycle_log_limit() {
#ifndef BNG3_HOSTED_PROFILE
    if (const char* env = std::getenv("ATOMIZER_DEP_CYCLE_LOG_LIMIT")) {
        char* endptr = nullptr;
        long val = std::strtol(env, &endptr, 10);
        if (endptr != env && *endptr == '\0') {
            return static_cast<int>(val);
        }
    }
#endif
    return 20;
}

// Format a double using Python's `str(float)` / `repr(float)` rules so
// expressions like `f"({item.initial_concentration} * __Avogadro__ * ...)"`
// match Python character-for-character (e.g., `5.0` -> `"5.0"`).
std::string format_python_float(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value > 0.0 ? "inf" : "-inf";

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

bool is_numeric_state(std::string_view s) noexcept {
    if (s.empty()) return false;
    std::size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    bool saw_digit = false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        saw_digit = true;
        ++i;
    }
    if (!saw_digit) return false;
    if (i == s.size()) return true;
    if (s[i] != '.') return false;
    ++i;
    bool saw_frac = false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        saw_frac = true;
        ++i;
    }
    return saw_frac && i == s.size();
}

bool is_molecule_name(std::string_view text) noexcept {
    if (text.empty() || !is_ident_start(static_cast<unsigned char>(text.front()))) {
        return false;
    }
    for (std::size_t i = 1; i < text.size(); ++i) {
        if (!is_ident_char(static_cast<unsigned char>(text[i]))) {
            return false;
        }
    }
    return true;
}

// Match `re.sub(r"\s+(?:complex|compound|assembly)$", "", text, flags=re.IGNORECASE)`
std::string strip_complex_suffix(std::string_view name) {
    static constexpr std::string_view kSuffixes[] = {"complex", "compound", "assembly"};
    std::string lower = ascii_lower(name);
    for (std::string_view suf : kSuffixes) {
        if (lower.size() > suf.size() &&
            std::string_view(lower).substr(lower.size() - suf.size()) == suf) {
            std::size_t pos = lower.size() - suf.size();
            if (is_ascii_space(static_cast<unsigned char>(name[pos - 1]))) {
                while (pos > 0 && is_ascii_space(static_cast<unsigned char>(name[pos - 1]))) {
                    --pos;
                }
                return std::string(name.substr(0, pos));
            }
        }
    }
    return std::string(name);
}

// Match `re.sub(r"^@[^:]+::", "", text)`
std::string_view strip_leading_compartment_prefix(std::string_view name,
                                                  std::string* out_compartment = nullptr) {
    if (name.size() >= 3 && name.front() == '@') {
        std::size_t sep = name.find("::", 1);
        if (sep != std::string_view::npos && sep > 1) {
            std::string_view comp = name.substr(1, sep - 1);
            if (comp.find(':') == std::string_view::npos) {
                if (out_compartment != nullptr) {
                    *out_compartment = std::string(comp);
                }
                return name.substr(sep + 2);
            }
        }
    }
    if (out_compartment != nullptr) {
        out_compartment->clear();
    }
    return name;
}

// Match `re.sub(r"@[A-Za-z_][A-Za-z0-9_]*$", "", text)`
std::string_view strip_trailing_ident_compartment(std::string_view text) noexcept {
    std::size_t at_pos = text.rfind('@');
    if (at_pos == std::string_view::npos || at_pos + 1 >= text.size()) {
        return text;
    }
    if (is_molecule_name(text.substr(at_pos + 1))) {
        return text.substr(0, at_pos);
    }
    return text;
}

// Match `re.search(r"@([^@.]+)$", mol_str)`
std::string find_trailing_molecule_compartment(std::string_view mol_str) {
    std::size_t at_pos = mol_str.rfind('@');
    if (at_pos == std::string_view::npos || at_pos + 1 >= mol_str.size()) {
        return {};
    }
    std::string_view tail = mol_str.substr(at_pos + 1);
    if (tail.find('.') != std::string_view::npos) {
        return {};
    }
    return std::string(tail);
}

std::string json_str_list(const std::vector<std::string>& items) {
    std::string out = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_escape(items[i]);
    }
    out.push_back(']');
    return out;
}

bool contains_whole_word(std::string_view text, std::string_view word) noexcept {
    if (word.empty()) return false;
    std::size_t pos = 0;
    while ((pos = text.find(word, pos)) != std::string_view::npos) {
        bool left_ok = (pos == 0) || !is_ident_char(static_cast<unsigned char>(text[pos - 1]));
        std::size_t end = pos + word.size();
        bool right_ok = (end == text.size()) || !is_ident_char(static_cast<unsigned char>(text[end]));
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

bool has_distrib_call(std::string_view text) noexcept {
    static constexpr std::string_view kPrefix = "distrib_";
    std::size_t pos = 0;
    while ((pos = text.find(kPrefix, pos)) != std::string_view::npos) {
        bool left_ok = (pos == 0) || !is_ident_char(static_cast<unsigned char>(text[pos - 1]));
        std::size_t i = pos + kPrefix.size();
        if (left_ok && i < text.size() && is_ident_char(static_cast<unsigned char>(text[i]))) {
            while (i < text.size() && is_ident_char(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            while (i < text.size() && is_ascii_space(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            if (i < text.size() && text[i] == '(') {
                return true;
            }
        }
        pos += kPrefix.size();
    }
    return false;
}

// ---------------------------------------------------------------------------
// Modification naming helpers
// ---------------------------------------------------------------------------

const std::vector<std::pair<std::string_view, std::string_view>>& named_modification_suffixes() {
    static const std::vector<std::pair<std::string_view, std::string_view>> kSuffixes = {
        {"phosphorylated", "Phosphorylation"},
        {"phosphorylation", "Phosphorylation"},
        {"phospho", "Phosphorylation"},
        {"phos", "Phosphorylation"},
        {"ubiquitinated", "Ubiquitination"},
        {"ubiquitination", "Ubiquitination"},
        {"ubiquitin", "Ubiquitination"},
        {"ubq", "Ubiquitination"},
        {"ubi", "Ubiquitination"},
        {"ub", "Ubiquitination"},
        {"acetylated", "Acetylation"},
        {"acetylation", "Acetylation"},
        {"acetyl", "Acetylation"},
        {"acet", "Acetylation"},
        {"ac", "Acetylation"},
        {"methylated", "Methylation"},
        {"methylation", "Methylation"},
        {"methyl", "Methylation"},
        {"glycosylated", "Glycosylation"},
        {"glycosylation", "Glycosylation"},
        {"glycosyl", "Glycosylation"},
        {"glyco", "Glycosylation"},
        {"gly", "Glycosylation"},
        {"hydroxylated", "Hydroxylation"},
        {"hydroxylation", "Hydroxylation"},
        {"hydroxyl", "Hydroxylation"},
        {"inactivated", "Inactivation"},
        {"inactivation", "Inactivation"},
        {"inactive", "Inactivation"},
        {"inact", "Inactivation"},
        {"activated", "Activation"},
        {"activation", "Activation"},
        {"active", "Activation"},
        {"act", "Activation"},
    };
    return kSuffixes;
}

std::optional<std::string> match_modification_suffix(std::string_view suffix) {
    std::string_view text = trim_sv(suffix);
    if (text.empty()) {
        return std::nullopt;
    }
    if (text.front() == '-' || text.front() == '_' || text.front() == '.' || text.front() == ' ') {
        text.remove_prefix(1);
    }
    if (text.empty()) {
        return std::nullopt;
    }
    if (text.size() <= 3) {
        bool all_p = true;
        for (char c : text) {
            if (c != 'p' && c != 'P') {
                all_p = false;
                break;
            }
        }
        if (all_p) {
            if (text.size() == 1) return "Phosphorylation";
            if (text.size() == 2) return "Double-Phosphorylation";
            return "Triple-Phosphorylation";
        }
    }
    std::string lowered = ascii_lower(text);
    for (const auto& [token, modification] : named_modification_suffixes()) {
        if (lowered == token) {
            return std::string(modification);
        }
    }
    return std::nullopt;
}

std::size_t trailing_p_run_len(std::string_view text) noexcept {
    std::size_t len = 0;
    while (len < text.size()) {
        char c = text[text.size() - 1 - len];
        if (c == 'p' || c == 'P') {
            ++len;
        } else {
            break;
        }
    }
    return len;
}

const std::vector<std::pair<std::vector<std::string>, std::string>>& resolve_naming_patterns(
    const NamingConventions* patterns) {
    static const NamingConventions kDefault = default_naming_conventions();
    return patterns != nullptr ? patterns->patterns : kDefault.patterns;
}

std::optional<std::string> lookup_pattern(
    const std::vector<std::pair<std::vector<std::string>, std::string>>& patterns,
    const std::vector<std::string>& diff) {
    // Match Python dict semantics: if duplicate keys exist, later wins.
    std::optional<std::string> match;
    for (const auto& [pat, mod] : patterns) {
        if (pat == diff) {
            match = mod;
        }
    }
    return match;
}

std::pair<std::string, std::string> modification_site(std::string_view modification) {
    const auto& sites = modification_sites();
    auto it = sites.find(std::string(modification));
    if (it != sites.end()) {
        return it->second;
    }
    std::string site = ascii_lower(modification);
    std::string state;
    if (!modification.empty()) {
        state.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(modification.front()))));
    }
    return {std::move(site), std::move(state)};
}

// ---------------------------------------------------------------------------
// Reaction & structural helpers
// ---------------------------------------------------------------------------

std::vector<std::string> reaction_species(const std::vector<SBMLSpeciesReference>& refs,
                                          const SBMLModel* model) {
    std::vector<std::string> result;
    for (const auto& ref : refs) {
        if (!ref.species.empty() && !is_ghost_empty_set(ref.species, model)) {
            result.push_back(ref.species);
        }
    }
    return result;
}

bool has_saturation_rate(const SBMLReaction& reaction) {
    std::string math = reaction.kinetic_law.has_value()
        ? ascii_lower(reaction.kinetic_law->math)
        : std::string{};
    if (math.find("sat") != std::string::npos ||
        math.find("mm") != std::string::npos ||
        math.find("hill") != std::string::npos) {
        return true;
    }
    if (math.find('/') != std::string::npos && math.find('+') != std::string::npos) {
        int mult_count = 0;
        for (char c : math) {
            if (c == '*') ++mult_count;
        }
        return mult_count >= 2;
    }
    return false;
}

std::vector<std::pair<std::string, double>> stoichiometric_species(
    const std::vector<SBMLSpeciesReference>& refs,
    const SBMLModel* model) {
    std::vector<std::pair<std::string, double>> result;
    for (const auto& ref : refs) {
        if (ref.species.empty() || is_ghost_empty_set(ref.species, model)) {
            continue;
        }
        result.emplace_back(ref.species, ref.stoichiometry);
    }
    return result;
}

std::vector<std::string> distinct_species(const std::vector<std::pair<std::string, double>>& refs) {
    std::vector<std::string> result;
    for (const auto& [sp, _stoich] : refs) {
        if (!contains_str(result, sp)) {
            result.push_back(sp);
        }
    }
    return result;
}

void sanitize_structure(Species& species) {
    for (auto& molecule : species.molecules) {
        molecule.name = standardize_name(molecule.name);
        molecule.compartment = molecule.compartment.empty()
            ? std::string{}
            : standardize_name(molecule.compartment);
        for (auto& component : molecule.components) {
            component.name = standardize_name(component.name);
            for (auto& state : component.states) {
                if (state != "+" && state != "?" && !is_numeric_state(state)) {
                    state = standardize_name(state);
                }
            }
            if (!component.active_state.empty() &&
                component.active_state != "+" &&
                component.active_state != "?" &&
                !is_numeric_state(component.active_state)) {
                component.active_state = standardize_name(component.active_state);
            }
        }
    }
}

void apply_name_compartments(std::string_view name, Species& species) {
    std::string species_compartment;
    std::string_view pattern = strip_leading_compartment_prefix(name, &species_compartment);
    std::vector<std::string_view> molecules;
    {
        std::size_t start = 0;
        while (true) {
            std::size_t dot = pattern.find('.', start);
            if (dot == std::string_view::npos) {
                molecules.push_back(pattern.substr(start));
                break;
            }
            molecules.push_back(pattern.substr(start, dot - start));
            start = dot + 1;
        }
    }
    const std::size_t count = std::min(species.molecules.size(), molecules.size());
    for (std::size_t i = 0; i < count; ++i) {
        std::string comp = find_trailing_molecule_compartment(molecules[i]);
        species.molecules[i].compartment = comp.empty() ? species_compartment : std::move(comp);
    }
}

Species elemental_species(const SBMLSpecies& sbml_species) {
    std::string_view name = sbml_species.name.empty()
        ? std::string_view(sbml_species.id)
        : std::string_view(sbml_species.name);
    std::string_view name_without_comp = strip_leading_compartment_prefix(name);
    Species parsed = read_from_string(name_without_comp);
    const bool explicit_bngl_pattern =
        name_without_comp.rfind("M_", 0) == 0 &&
        name_without_comp.find('(') != std::string_view::npos &&
        name_without_comp.find(')') != std::string_view::npos;
    bool has_components = false;
    for (const auto& mol : parsed.molecules) {
        if (!mol.components.empty()) {
            has_components = true;
            break;
        }
    }
    if (!parsed.molecules.empty() && (explicit_bngl_pattern || has_components)) {
        sanitize_structure(parsed);
        for (auto& mol : parsed.molecules) {
            mol.idx = sbml_species.id;
        }
        return parsed;
    }
    Species result;
    result.add_molecule(Molecule(standardize_name(sbml_species.id), sbml_species.id));
    return result;
}

Species complex_species(const std::vector<std::string>& component_ids,
                        const OrderedMap<std::string, CoreSCTEntry>& entries,
                        bool use_id = false) {
    Species result;
    struct GroupSpan {
        std::size_t first_idx = 0;
    };
    std::vector<GroupSpan> group_spans;
    group_spans.reserve(component_ids.size());

    for (std::size_t index = 0; index < component_ids.size(); ++index) {
        const std::string& component_id = component_ids[index];
        auto it = entries.find(component_id);
        if (it != entries.end()) {
            Species component_species = it->second.structure.copy();
            component_species.update_bonds(result.get_bond_numbers());
            for (auto& molecule : component_species.molecules) {
                if (index > 0) {
                    std::string bname = "b" + std::to_string(index);
                    if (!molecule.contains(bname)) {
                        molecule.add_component(Component(bname, molecule.idx + "_" + bname));
                    }
                }
                if (index + 1 < component_ids.size()) {
                    std::string bname = "b" + std::to_string(index + 1);
                    if (!molecule.contains(bname)) {
                        molecule.add_component(Component(bname, molecule.idx + "_" + bname));
                    }
                }
            }
            if (!component_species.molecules.empty()) {
                group_spans.push_back(GroupSpan{result.molecules.size()});
                for (auto& molecule : component_species.molecules) {
                    result.add_molecule(std::move(molecule));
                }
            }
        } else {
            std::string name = use_id ? component_id : standardize_name(component_id);
            Molecule molecule(std::move(name), component_id);
            if (index > 0) {
                std::string bname = "b" + std::to_string(index);
                molecule.add_component(Component(bname, molecule.idx + "_" + bname));
            }
            if (index + 1 < component_ids.size()) {
                std::string bname = "b" + std::to_string(index + 1);
                molecule.add_component(Component(bname, molecule.idx + "_" + bname));
            }
            group_spans.push_back(GroupSpan{result.molecules.size()});
            result.add_molecule(std::move(molecule));
        }
    }

    for (std::size_t index = 0; index + 1 < group_spans.size(); ++index) {
        const std::size_t left_idx = group_spans[index].first_idx;
        const std::size_t right_idx = group_spans[index + 1].first_idx;
        if (left_idx >= result.molecules.size() || right_idx >= result.molecules.size()) {
            continue;
        }
        Molecule& left = result.molecules[left_idx];
        Molecule& right = result.molecules[right_idx];
        auto bnums = result.get_bond_numbers();
        int max_bond = bnums.empty() ? 0 : *std::max_element(bnums.begin(), bnums.end());
        int bond = max_bond + 1;
        std::string bname = "b" + std::to_string(index + 1);
        Component* left_site = left.get_component(bname);
        Component* right_site = right.get_component(bname);
        if (left_site != nullptr && right_site != nullptr) {
            left_site->add_bond(bond);
            right_site->add_bond(bond);
            result.bonds.emplace_back(left_site->idx, right_site->idx);
        }
    }
    result.renumber_bonds();
    return result;
}

Species modified_species(const CoreSCTEntry* base,
                         std::string_view modification,
                         const SBMLSpecies& fallback) {
    if (base == nullptr) {
        return elemental_species(fallback);
    }
    Species result = base->structure.copy();
    if (result.molecules.empty()) {
        return result;
    }
    Molecule& molecule = result.molecules.front();
    auto [component_name, state] = modification_site(modification);
    Component* component = molecule.get_component(component_name);
    if (component == nullptr) {
        Component new_comp(component_name, molecule.idx + "_" + component_name);
        new_comp.add_state("0");
        new_comp.add_state(state);
        new_comp.set_active_state(state);
        molecule.add_component(std::move(new_comp));
    } else {
        component->set_active_state(state);
    }
    return result;
}

std::optional<Species> removal_species(const CoreSCTEntry* base,
                                       std::string_view modification) {
    if (base == nullptr) {
        return std::nullopt;
    }
    Species result = base->structure.copy();
    auto [component_name, state] = modification_site(modification);
    for (auto& molecule : result.molecules) {
        Component* component = molecule.get_component(component_name);
        if (component != nullptr) {
            component->set_active_state(state);
            return result;
        }
    }
    return std::nullopt;
}

void connect_unbound_molecules(Species& structure) {
    bool has_bonds = !structure.bonds.empty();
    if (!has_bonds) {
        for (const auto& mol : structure.molecules) {
            for (const auto& comp : mol.components) {
                if (!comp.bonds.empty()) {
                    has_bonds = true;
                    break;
                }
            }
            if (has_bonds) break;
        }
    }
    if (has_bonds || structure.molecules.size() < 2) {
        return;
    }
    bool added = false;
    for (std::size_t i = 0; i + 1 < structure.molecules.size(); ++i) {
        Molecule& left = structure.molecules[i];
        Molecule& right = structure.molecules[i + 1];
        std::string site = "__link" + std::to_string(i + 1);
        while (left.contains(site) || right.contains(site)) {
            site = "_" + site;
        }
        Component left_comp(site, left.idx + "_" + site);
        Component right_comp(site, right.idx + "_" + site);
        auto bnums = structure.get_bond_numbers();
        int max_bond = bnums.empty() ? 0 : *std::max_element(bnums.begin(), bnums.end());
        int bond = max_bond + 1;
        left_comp.add_bond(bond);
        right_comp.add_bond(bond);
        std::string left_idx = left_comp.idx;
        std::string right_idx = right_comp.idx;
        left.add_component(std::move(left_comp));
        right.add_component(std::move(right_comp));
        structure.bonds.emplace_back(std::move(left_idx), std::move(right_idx));
        added = true;
    }
    if (added) {
        structure.renumber_bonds();
    }
}

std::pair<std::optional<Species>, std::vector<std::string>> explicit_pattern_structure(
    std::string_view name) {
    std::string text = strip_complex_suffix(strip_leading_compartment_prefix(name));
    if (text.empty()) {
        return {std::nullopt, {}};
    }
    auto [parsed, unparsed] = read_from_string_with_diagnostics(text);
    if (parsed.molecules.empty()) {
        return {std::nullopt, std::move(unparsed)};
    }
    if (parsed.molecules.size() >= 2) {
        connect_unbound_molecules(parsed);
        return {std::move(parsed), std::move(unparsed)};
    }
    bool any_components = false;
    for (const auto& mol : parsed.molecules) {
        if (!mol.components.empty()) {
            any_components = true;
            break;
        }
    }
    if (any_components) {
        return {std::move(parsed), std::move(unparsed)};
    }
    return {std::nullopt, std::move(unparsed)};
}

std::vector<std::pair<std::string, std::vector<std::string>>> name_complex_candidates(
    std::string_view name,
    const OrderedMap<std::string, std::string>& known_names,
    bool require_known = true) {
    static constexpr std::string_view kSeparators[] = {".", "-", "_", "!"};
    std::string stripped = strip_complex_suffix(trim_sv(name));
    std::string_view text = strip_trailing_ident_compartment(stripped);
    if (text.empty()) {
        return {};
    }
    std::vector<std::pair<std::string, std::vector<std::string>>> candidates;
    for (std::string_view sep : kSeparators) {
        if (text.find(sep) == std::string_view::npos) {
            continue;
        }
        std::vector<std::string> parts;
        std::size_t start = 0;
        while (start <= text.size()) {
            std::size_t pos = text.find(sep, start);
            if (pos == std::string_view::npos) {
                std::string_view p = text.substr(start);
                if (!p.empty()) parts.emplace_back(p);
                break;
            }
            std::string_view p = text.substr(start, pos - start);
            if (!p.empty()) parts.emplace_back(p);
            start = pos + sep.size();
        }
        if (parts.size() < 2) {
            continue;
        }
        bool all_mol = true;
        for (const auto& part : parts) {
            if (!is_molecule_name(part)) {
                all_mol = false;
                break;
            }
        }
        if (!all_mol) {
            continue;
        }
        if (require_known && (sep == "-" || sep == "_")) {
            bool all_known = true;
            for (const auto& part : parts) {
                if (!known_names.contains(part)) {
                    all_known = false;
                    break;
                }
            }
            if (!all_known) {
                continue;
            }
        }
        candidates.emplace_back(std::string(sep), std::move(parts));
    }
    return candidates;
}

// ---------------------------------------------------------------------------
// Alternative reading builders (exact raw_json parity)
// ---------------------------------------------------------------------------

struct AlternativeRecord {
    std::string confidence;
    std::string reason;
    std::optional<std::string> code;
    std::optional<std::string> direction;
    std::optional<std::string> reaction;
    std::optional<std::vector<std::string>> source_reactions;
    std::optional<std::vector<std::string>> components;
    std::optional<std::vector<std::string>> component_compartments;
    std::optional<std::string> product_compartment;
    std::optional<std::vector<std::string>> reaction_participants;
    std::optional<std::vector<std::string>> reaction_compartments;
    std::optional<std::vector<std::string>> molecules;
    std::optional<std::string> fragment;
    std::optional<std::string> modification;

    StructuralInferenceAlternative to_ir() const {
        StructuralInferenceAlternative out;
        out.classification = confidence;
        out.reason = reason;
        if (reaction.has_value()) {
            out.reaction_id = *reaction;
        }
        std::string j = "{\"confidence\":";
        j += json_escape(confidence);
        j += ",\"reason\":";
        j += json_escape(reason);
        if (code.has_value()) {
            j += ",\"code\":";
            j += json_escape(*code);
        }
        if (direction.has_value()) {
            j += ",\"direction\":";
            j += json_escape(*direction);
        }
        if (reaction.has_value()) {
            j += ",\"reaction\":";
            j += json_escape(*reaction);
        }
        if (source_reactions.has_value()) {
            j += ",\"source_reactions\":";
            j += json_str_list(*source_reactions);
        }
        if (components.has_value()) {
            j += ",\"components\":";
            j += json_str_list(*components);
        }
        if (component_compartments.has_value()) {
            j += ",\"component_compartments\":";
            j += json_str_list(*component_compartments);
        }
        if (product_compartment.has_value()) {
            j += ",\"product_compartment\":";
            j += json_escape(*product_compartment);
        }
        if (reaction_participants.has_value()) {
            j += ",\"reaction_participants\":";
            j += json_str_list(*reaction_participants);
        }
        if (reaction_compartments.has_value()) {
            j += ",\"reaction_compartments\":";
            j += json_str_list(*reaction_compartments);
        }
        if (molecules.has_value()) {
            j += ",\"molecules\":";
            j += json_str_list(*molecules);
        }
        if (fragment.has_value()) {
            j += ",\"fragment\":";
            j += json_escape(*fragment);
        }
        if (modification.has_value()) {
            j += ",\"modification\":";
            j += json_escape(*modification);
        }
        j.push_back('}');
        out.raw_json = std::move(j);
        return out;
    }
};

struct IncompatibleReactantUse {
    std::string reaction;
    std::vector<std::string> reaction_participants;
    std::vector<std::string> reaction_compartments;
};

struct StructuralContext {
    const SBMLModel& model;
    OrderedMap<std::string, CoreSCTEntry>& entries;
    const StructuralTopologyResult& topology;
    const OrderedMap<std::string, std::vector<AlternativeRecord>>& cross_compartment_product_alternatives;
    const OrderedMap<std::string, std::vector<IncompatibleReactantUse>>& cross_compartment_reactant_uses;
    const NamingConventions* naming_config = nullptr;
    bool use_id = false;
    const OrderedMap<std::string, std::string>& names_to_ids;
    const OrderedMap<std::string, std::vector<std::string>>& binding;
    const OrderedMap<std::string, std::vector<std::string>>& modification_bases;
    const OrderedMap<std::string, std::vector<std::string>>& naming_dependencies;
    const std::set<std::string>& contested;
    std::vector<SBMLImportWarning>* warnings_out = nullptr;
};

void record_structural_warning(std::vector<SBMLImportWarning>* warnings_out,
                               const std::string& message,
                               std::string_view severity = "info",
                               std::string_view category = "structure") {
    if (warnings_out == nullptr) {
        return;
    }
    for (const auto& warning : *warnings_out) {
        if (warning.category == category && warning.message == message) {
            return;
        }
    }
    warnings_out->push_back(SBMLImportWarning{
        std::string(category),
        message,
        1,
        std::string(severity),
    });
}

void report_unparsed_fragments(std::vector<SBMLImportWarning>* warnings_out,
                               std::string_view species_id,
                               std::string_view name,
                               const std::vector<std::string>& fragments) {
    if (warnings_out == nullptr || fragments.empty()) {
        return;
    }
    if (name.find_first_of(".()!~") == std::string_view::npos) {
        return;
    }
    for (const auto& fragment : fragments) {
        std::string msg = "Species \"";
        msg.append(species_id);
        msg.append("\" name fragment \"");
        msg.append(fragment);
        msg.append("\" is not a BNGL molecule identifier; the fragment was left out of the inferred molecular structure, and the species keeps its exact flat representation.");
        record_structural_warning(warnings_out, msg);
    }
}

StructuralInference make_structure_inference(std::string_view species_id,
                                             std::string_view name,
                                             const Species& structure,
                                             std::string_view confidence,
                                             std::string_view reason) {
    StructuralInference inf;
    inf.species_id = std::string(species_id);
    inf.name = std::string(name);
    inf.molecules = structure.get_molecule_names();
    for (const auto& mol : structure.molecules) {
        for (const auto& comp : mol.components) {
            if (!contains_str(inf.sites, comp.name)) {
                inf.sites.push_back(comp.name);
            }
            if (!comp.active_state.empty()) {
                inf.states.insert_or_assign(comp.name, comp.active_state);
            }
        }
    }
    inf.bonds = structure.bonds;
    inf.confidence = std::string(confidence);
    inf.reason = std::string(reason);
    inf.is_elemental = (structure.molecules.size() <= 1 && inf.sites.empty());
    return inf;
}

std::string species_base_name(const SBMLModel& model, const std::string& base_id) {
    auto it = model.species.find(base_id);
    if (it != model.species.end() && !it->second.name.empty()) {
        return it->second.name;
    }
    return base_id;
}

std::optional<std::string> modification_from_name(const StructuralContext& ctx,
                                                  std::string_view name,
                                                  const std::string& base_id) {
    return infer_modification(name, {species_base_name(ctx.model, base_id), base_id}, ctx.naming_config)
        .modification;
}

bool topology_matches_molecules(const std::vector<std::string>& components,
                                const Species& explicit_sp,
                                const StructuralContext& ctx) {
    std::vector<std::string> remaining;
    remaining.reserve(explicit_sp.molecules.size());
    for (const auto& mol : explicit_sp.molecules) {
        remaining.push_back(standardize_name(mol.name));
    }
    for (const auto& component : components) {
        std::vector<std::string> candidates;
        auto it = ctx.model.species.find(component);
        if (it != ctx.model.species.end() && !it->second.name.empty()) {
            candidates.push_back(standardize_name(it->second.name));
        }
        candidates.push_back(standardize_name(component));
        auto match_it = remaining.end();
        for (const auto& cand : candidates) {
            auto found = std::find(remaining.begin(), remaining.end(), cand);
            if (found != remaining.end()) {
                match_it = found;
                break;
            }
        }
        if (match_it == remaining.end()) {
            return false;
        }
        remaining.erase(match_it);
    }
    return remaining.empty();
}

bool modification_inference_fires(const SBMLModel& model,
                                  const std::string& derived_id,
                                  const std::string& base_id,
                                  const std::optional<std::string>& sbo_term,
                                  const NamingConventions* naming_config) {
    if (sbo_term.has_value() && sbo_modification(*sbo_term).has_value()) {
        return true;
    }
    std::string derived_name = species_base_name(model, derived_id);
    std::string base_name = species_base_name(model, base_id);
    return infer_modification(derived_name, {base_name, base_id}, naming_config)
        .modification.has_value();
}

std::set<std::string> contested_molecules(
    const OrderedMap<std::string, std::vector<std::string>>& candidates) {
    std::unordered_map<std::string, std::set<std::set<std::string>>> partners;
    for (const auto& [_sp, comps] : candidates) {
        std::set<std::string> key(comps.begin(), comps.end());
        for (const auto& c : comps) {
            partners[c].insert(key);
        }
    }
    std::set<std::string> result;
    for (const auto& [mol, keys] : partners) {
        if (keys.size() > 1) {
            result.insert(mol);
        }
    }
    return result;
}

bool components_are_monomers(const std::vector<std::string>& components,
                             const StructuralContext& ctx) {
    for (const auto& comp : components) {
        auto it = ctx.entries.find(comp);
        if (it == ctx.entries.end()) continue;
        if (it->second.structure.molecules.size() > 1) {
            return false;
        }
    }
    return true;
}

bool components_are_uncontested(const std::vector<std::string>& components,
                                const StructuralContext& ctx) {
    for (const auto& comp : components) {
        if (ctx.contested.count(comp) > 0) {
            return false;
        }
    }
    return true;
}

std::optional<AlternativeRecord> cross_compartment_complex_alternative(
    const std::string& species_id,
    const std::vector<std::string>& components,
    const SBMLModel& model,
    std::string_view confidence) {
    if (components.empty()) {
        return std::nullopt;
    }
    for (const auto& comp : components) {
        if (!model.species.contains(comp)) {
            return std::nullopt;
        }
    }
    std::vector<std::string> species_compartments;
    species_compartments.reserve(components.size());
    std::set<std::string> distinct_compartments;
    for (const auto& comp : components) {
        const std::string& c = model.species.at(comp).compartment;
        species_compartments.push_back(c);
        distinct_compartments.insert(c);
    }
    std::string product_compartment;
    if (auto it = model.species.find(species_id); it != model.species.end()) {
        product_compartment = it->second.compartment;
    }
    distinct_compartments.insert(product_compartment);
    if (distinct_compartments.size() <= 1) {
        return std::nullopt;
    }
    AlternativeRecord alt;
    alt.confidence = std::string(confidence);
    alt.reason =
        "the inferred complex spans compartments; source-faithful structural "
        "lowering is not established for this reaction, so the source product "
        "is retained flat";
    alt.code = "cross-compartment-inference";
    alt.components = components;
    alt.component_compartments = std::move(species_compartments);
    alt.product_compartment = std::move(product_compartment);
    return alt;
}

std::pair<OrderedMap<std::string, std::vector<AlternativeRecord>>,
          OrderedMap<std::string, std::vector<IncompatibleReactantUse>>>
cross_compartment_reaction_alternatives(const SBMLModel& model) {
    OrderedMap<std::string, std::vector<AlternativeRecord>> inferred_products;
    OrderedMap<std::string, std::vector<IncompatibleReactantUse>> incompatible_reactant_uses;

    for (const auto& [reaction_id, reaction] : model.reactions) {
        auto reactants = stoichiometric_species(reaction.reactants, &model);
        auto products = stoichiometric_species(reaction.products, &model);
        auto distinct_reactants = distinct_species(reactants);
        auto distinct_products = distinct_species(products);
        bool unit_reactants = std::all_of(reactants.begin(), reactants.end(),
                                          [](const auto& p) { return p.second == 1.0; });
        bool unit_products = std::all_of(products.begin(), products.end(),
                                         [](const auto& p) { return p.second == 1.0; });
        std::vector<std::string> composition;
        bool has_composition = false;
        std::string target_id;
        std::string direction;
        if (unit_reactants && unit_products &&
            distinct_reactants.size() >= 2 && distinct_products.size() == 1 &&
            !contains_str(distinct_reactants, distinct_products[0])) {
            target_id = distinct_products[0];
            composition = distinct_reactants;
            has_composition = true;
            direction = "association";
        } else if (unit_reactants && unit_products &&
                   distinct_reactants.size() == 1 && distinct_products.size() >= 2 &&
                   !contains_str(distinct_products, distinct_reactants[0])) {
            target_id = distinct_reactants[0];
            composition = distinct_products;
            has_composition = true;
            direction = "dissociation";
        }
        if (has_composition) {
            auto alt = cross_compartment_complex_alternative(
                target_id, composition, model, "reaction-topology");
            if (alt.has_value()) {
                alt->reaction = reaction_id;
                alt->direction = direction;
                alt->reaction_participants = (direction == "association")
                    ? distinct_reactants
                    : distinct_products;
                inferred_products[target_id].push_back(std::move(*alt));
            }
        }

        if (distinct_reactants.size() < 2) {
            continue;
        }
        std::unordered_map<std::string, std::string> reaction_compartments;
        for (const auto& participant : distinct_reactants) {
            auto it = model.species.find(participant);
            reaction_compartments[participant] =
                (it != model.species.end()) ? it->second.compartment : std::string{};
        }
        for (const auto& participant : distinct_reactants) {
            const std::string& p_comp = reaction_compartments[participant];
            bool all_same = true;
            for (const auto& other : distinct_reactants) {
                if (other != participant && reaction_compartments[other] != p_comp) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                continue;
            }
            std::vector<std::string> comp_list;
            comp_list.reserve(distinct_reactants.size());
            for (const auto& other : distinct_reactants) {
                comp_list.push_back(reaction_compartments[other]);
            }
            incompatible_reactant_uses[participant].push_back(IncompatibleReactantUse{
                reaction_id,
                distinct_reactants,
                std::move(comp_list),
            });
        }
    }
    return {std::move(inferred_products), std::move(incompatible_reactant_uses)};
}

std::optional<AlternativeRecord> cross_compartment_complex_reactant_alternative(
    const std::string& species_id,
    const std::vector<std::string>& components,
    const StructuralContext& ctx,
    std::string_view confidence) {
    if (components.size() < 2) {
        return std::nullopt;
    }
    auto it = ctx.cross_compartment_reactant_uses.find(species_id);
    if (it == ctx.cross_compartment_reactant_uses.end() || it->second.empty()) {
        return std::nullopt;
    }
    std::string species_compartment;
    if (auto sp_it = ctx.model.species.find(species_id); sp_it != ctx.model.species.end()) {
        species_compartment = sp_it->second.compartment;
    }
    const auto& uses = it->second;
    const auto& first_use = uses.front();

    AlternativeRecord alt;
    alt.confidence = std::string(confidence);
    alt.reason =
        "the source reaction consumes this inferred complex with a species "
        "from another compartment; keeping it flat preserves the source "
        "species identifiers without relying on unverified cross-compartment "
        "structural matching";
    alt.code = "cross-compartment-inference";
    alt.direction = "complex-reactant";
    alt.reaction = first_use.reaction;
    std::vector<std::string> src_rxns;
    src_rxns.reserve(uses.size());
    for (const auto& u : uses) {
        src_rxns.push_back(u.reaction);
    }
    alt.source_reactions = std::move(src_rxns);
    alt.components = components;
    std::vector<std::string> comp_comps;
    comp_comps.reserve(components.size());
    for (const auto& c : components) {
        auto c_it = ctx.model.species.find(c);
        comp_comps.push_back(c_it != ctx.model.species.end() ? c_it->second.compartment : std::string{});
    }
    alt.component_compartments = std::move(comp_comps);
    alt.product_compartment = std::move(species_compartment);
    alt.reaction_participants = first_use.reaction_participants;
    alt.reaction_compartments = first_use.reaction_compartments;
    return alt;
}

struct InferredTuple {
    Species structure;
    std::vector<std::string> components;
    OrderedMap<std::string, std::string> modifications;
    StructuralInference inference;
};

InferredTuple flat_cross_compartment_inference(const std::string& species_id,
                                               const std::string& name,
                                               const AlternativeRecord& alt) {
    Species structure;
    structure.add_molecule(Molecule(standardize_name(species_id), species_id));
    sanitize_structure(structure);
    StructuralInference record = make_structure_inference(
        species_id,
        name,
        structure,
        "elemental",
        "the source reaction spans compartments, so its exact flat source "
        "species representation is kept");
    record.alternatives.push_back(alt.to_ir());
    return InferredTuple{std::move(structure), {}, {}, std::move(record)};
}

InferredTuple apply_cross_compartment_inference_fallback(
    const std::string& species_id,
    const SBMLSpecies& item,
    const StructuralContext& ctx,
    InferredTuple inferred) {
    auto prod_it = ctx.cross_compartment_product_alternatives.find(species_id);
    std::optional<AlternativeRecord> alternative;
    if (prod_it != ctx.cross_compartment_product_alternatives.end() && !prod_it->second.empty()) {
        alternative = prod_it->second.front();
        std::vector<std::string> src_rxns;
        src_rxns.reserve(prod_it->second.size());
        for (const auto& cand : prod_it->second) {
            src_rxns.push_back(cand.reaction.value_or(""));
        }
        alternative->source_reactions = std::move(src_rxns);
    } else if (inferred.structure.molecules.size() > 1) {
        std::vector<std::string> component_ids;
        component_ids.reserve(inferred.components.size());
        if (inferred.inference.confidence == "explicit-pattern") {
            for (const auto& n : inferred.components) {
                auto nit = ctx.names_to_ids.find(n);
                component_ids.push_back(nit != ctx.names_to_ids.end() ? nit->second : n);
            }
        } else {
            for (const auto& n : inferred.components) {
                if (ctx.model.species.contains(n)) {
                    component_ids.push_back(n);
                } else {
                    auto nit = ctx.names_to_ids.find(n);
                    component_ids.push_back(nit != ctx.names_to_ids.end() ? nit->second : n);
                }
            }
        }
        alternative = cross_compartment_complex_reactant_alternative(
            species_id, component_ids, ctx, inferred.inference.confidence);
        if (!alternative.has_value()) {
            alternative = cross_compartment_complex_alternative(
                species_id, component_ids, ctx.model, inferred.inference.confidence);
        }
    }
    if (!alternative.has_value()) {
        return inferred;
    }
    std::string disp_name = item.name.empty() ? species_id : item.name;
    InferredTuple flat = flat_cross_compartment_inference(species_id, disp_name, *alternative);
    flat.inference.alternatives.insert(
        flat.inference.alternatives.end(),
        inferred.inference.alternatives.begin(),
        inferred.inference.alternatives.end());
    return flat;
}

InferredTuple infer_species_structure(const std::string& species_id,
                                      const SBMLSpecies& item,
                                      const StructuralContext& ctx) {
    const std::string name = item.name.empty() ? species_id : item.name;
    std::vector<AlternativeRecord> alternatives;
    const auto& topology = ctx.topology;
    const bool is_rejected = topology.rejected.contains(species_id);

    std::vector<std::string> topology_components;
    if (!is_rejected) {
        if (auto it = topology.complexes.find(species_id);
            it != topology.complexes.end() && !it->second.empty()) {
            topology_components = it->second;
        } else if (auto uit = topology.unbindings.find(species_id);
                   uit != topology.unbindings.end() && !uit->second.empty()) {
            topology_components = uit->second;
        } else if (auto bit = ctx.binding.find(species_id);
                   bit != ctx.binding.end() && !bit->second.empty()) {
            topology_components = bit->second;
        }
    } else {
        AlternativeRecord alt;
        alt.confidence = "reaction-topology";
        alt.reason = topology.rejected.at(species_id);
        alternatives.push_back(std::move(alt));
    }

    auto append_alts = [](StructuralInference& rec, const std::vector<AlternativeRecord>& alts) {
        for (const auto& a : alts) {
            rec.alternatives.push_back(a.to_ir());
        }
    };

    auto [explicit_opt, unparsed] = explicit_pattern_structure(name);
    if (explicit_opt.has_value()) {
        Species explicit_sp = std::move(*explicit_opt);
        for (const auto& fragment : unparsed) {
            AlternativeRecord alt;
            alt.confidence = "name-fragment";
            alt.reason = "name fragment \"" + fragment + "\" is not a BNGL molecule "
                         "identifier and was left out of the inferred structure";
            alt.fragment = fragment;
            alternatives.push_back(std::move(alt));
        }
        if (!topology_components.empty() &&
            topology_matches_molecules(topology_components, explicit_sp, ctx)) {
            std::vector<std::string> components = topology_components;
            Species structure = complex_species(components, ctx.entries, ctx.use_id);
            sanitize_structure(structure);
            StructuralInference record = make_structure_inference(
                species_id,
                name,
                structure,
                "reaction-topology",
                "reaction topology makes the species a complex of " +
                    join_strings(components, ", "));
            AlternativeRecord exp_alt;
            exp_alt.confidence = "explicit-pattern";
            exp_alt.reason = "the species name spells out a BNGL molecular pattern";
            exp_alt.molecules = explicit_sp.get_molecule_names();
            record.alternatives.push_back(exp_alt.to_ir());
            report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
            append_alts(record, alternatives);
            return InferredTuple{std::move(structure), std::move(components), {}, std::move(record)};
        }
        sanitize_structure(explicit_sp);
        StructuralInference record = make_structure_inference(
            species_id,
            name,
            explicit_sp,
            "explicit-pattern",
            "the species name spells out a BNGL molecular pattern");
        if (!topology_components.empty()) {
            AlternativeRecord top_alt;
            top_alt.confidence = "reaction-topology";
            top_alt.reason = "reaction topology makes the species a complex of " +
                             join_strings(topology_components, ", ");
            top_alt.molecules = topology_components;
            record.alternatives.push_back(top_alt.to_ir());
        }
        report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
        append_alts(record, alternatives);
        auto mol_names = explicit_sp.get_molecule_names();
        return InferredTuple{std::move(explicit_sp), std::move(mol_names), {}, std::move(record)};
    }

    const TopologyModificationInfo* modification_info = nullptr;
    if (!is_rejected) {
        auto mit = topology.modifications.find(species_id);
        if (mit != topology.modifications.end()) {
            modification_info = &mit->second;
        }
    }
    const std::string base_id = modification_info != nullptr ? modification_info->reactant : std::string{};
    const CoreSCTEntry* base_entry = nullptr;
    if (!base_id.empty()) {
        auto bit = ctx.entries.find(base_id);
        if (bit != ctx.entries.end()) {
            base_entry = &bit->second;
        }
    }
    const std::optional<std::string> sbo =
        (modification_info != nullptr) ? modification_info->sbo : std::nullopt;
    const auto resolved = sbo.has_value() ? sbo_modification(*sbo) : std::nullopt;
    if (resolved.has_value() && base_entry != nullptr) {
        const auto& [modification, kind] = *resolved;
        std::optional<Species> structure_opt;
        if (kind == "additive") {
            structure_opt = modified_species(base_entry, modification, item);
        } else {
            structure_opt = removal_species(base_entry, modification);
        }
        if (structure_opt.has_value()) {
            Species structure = std::move(*structure_opt);
            sanitize_structure(structure);
            StructuralInference record = make_structure_inference(
                species_id,
                name,
                structure,
                "sbo-term",
                "SBML sboTerm \"" + *sbo + "\" names the " + ascii_lower(modification) +
                    " state of species \"" + base_id + "\"");
            report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
            append_alts(record, alternatives);
            OrderedMap<std::string, std::string> mods;
            mods.insert_or_assign("state", modification);
            return InferredTuple{std::move(structure), {base_id}, std::move(mods), std::move(record)};
        }
    }

    auto name_candidates = name_complex_candidates(name, ctx.names_to_ids);
    std::vector<std::string> binding_components;
    if (!is_rejected) {
        if (auto it = topology.complexes.find(species_id);
            it != topology.complexes.end() && !it->second.empty()) {
            binding_components = it->second;
        } else if (auto bit = ctx.binding.find(species_id);
                   bit != ctx.binding.end() && !bit->second.empty()) {
            binding_components = bit->second;
        }
    }
    std::vector<std::string> unbinding_components;
    if (!is_rejected) {
        if (auto uit = topology.unbindings.find(species_id);
            uit != topology.unbindings.end() && !uit->second.empty()) {
            unbinding_components = uit->second;
        }
    }
    std::vector<std::string> complex_components = binding_components;
    if (complex_components.empty() && !unbinding_components.empty()) {
        if (components_are_monomers(unbinding_components, ctx) &&
            components_are_uncontested(unbinding_components, ctx)) {
            complex_components = unbinding_components;
        } else {
            AlternativeRecord alt;
            alt.confidence = "reaction-topology";
            alt.reason = "reaction topology makes the species a complex of " +
                         join_strings(unbinding_components, ", ") +
                         ", but one of them takes part in another complex, which "
                         "has no exact binding-site representation";
            alt.molecules = unbinding_components;
            alternatives.push_back(std::move(alt));
        }
    }
    if (!complex_components.empty() && components_are_monomers(complex_components, ctx)) {
        Species structure = complex_species(complex_components, ctx.entries, ctx.use_id);
        sanitize_structure(structure);
        StructuralInference record = make_structure_inference(
            species_id,
            name,
            structure,
            "reaction-topology",
            "reaction topology makes the species a complex of " +
                join_strings(complex_components, ", "));
        for (const auto& [separator, parts] : name_candidates) {
            if (parts != complex_components) {
                AlternativeRecord alt;
                alt.confidence = "name-heuristic";
                alt.reason = "the species name splits on \"" + separator + "\" into " +
                             join_strings(parts, ", ");
                alt.molecules = parts;
                record.alternatives.push_back(alt.to_ir());
            }
        }
        report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
        append_alts(record, alternatives);
        return InferredTuple{std::move(structure), std::move(complex_components), {}, std::move(record)};
    }
    if (!complex_components.empty()) {
        AlternativeRecord alt;
        alt.confidence = "reaction-topology";
        alt.reason = "reaction topology makes the species a complex of " +
                     join_strings(complex_components, ", ") +
                     ", but one of them is itself a complex, which has no exact "
                     "binding-site representation";
        alt.molecules = complex_components;
        alternatives.push_back(std::move(alt));
    }

    if (!is_rejected && !base_id.empty() && base_entry != nullptr) {
        auto modification = modification_from_name(ctx, name, base_id);
        if (modification.has_value()) {
            Species structure = modified_species(base_entry, *modification, item);
            sanitize_structure(structure);
            StructuralInference record = make_structure_inference(
                species_id,
                name,
                structure,
                "name-heuristic",
                "the species name \"" + name + "\" names the " + ascii_lower(*modification) +
                    " state of species \"" + base_id + "\"");
            if (resolved.has_value() && resolved->first != *modification) {
                AlternativeRecord alt;
                alt.confidence = "sbo-term";
                alt.reason = "SBML sboTerm \"" + *sbo + "\" names " +
                             ascii_lower(resolved->first) + " instead";
                alt.modification = resolved->first;
                record.alternatives.push_back(alt.to_ir());
            }
            report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
            append_alts(record, alternatives);
            OrderedMap<std::string, std::string> mods;
            mods.insert_or_assign("state", *modification);
            return InferredTuple{std::move(structure), {base_id}, std::move(mods), std::move(record)};
        }
    }

    if (!is_rejected) {
        if (auto mb_it = ctx.modification_bases.find(species_id);
            mb_it != ctx.modification_bases.end()) {
            for (const auto& candidate_base : mb_it->second) {
                if (candidate_base == base_id) continue;
                auto cand_it = ctx.entries.find(candidate_base);
                if (cand_it == ctx.entries.end()) continue;
                auto modification = modification_from_name(ctx, name, candidate_base);
                if (!modification.has_value()) continue;
                Species structure = modified_species(&cand_it->second, *modification, item);
                sanitize_structure(structure);
                StructuralInference record = make_structure_inference(
                    species_id,
                    name,
                    structure,
                    "name-heuristic",
                    "the species name \"" + name + "\" names the " + ascii_lower(*modification) +
                        " state of species \"" + candidate_base + "\"");
                report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
                append_alts(record, alternatives);
                OrderedMap<std::string, std::string> mods;
                mods.insert_or_assign("state", *modification);
                return InferredTuple{std::move(structure), {candidate_base}, std::move(mods), std::move(record)};
            }
        }

        if (auto nd_it = ctx.naming_dependencies.find(species_id);
            nd_it != ctx.naming_dependencies.end() && !nd_it->second.empty()) {
            const std::vector<std::string>& naming_bases = nd_it->second;
            if (naming_bases.size() == 1) {
                const std::string& naming_base = naming_bases[0];
                auto nb_it = ctx.entries.find(naming_base);
                const CoreSCTEntry* naming_entry =
                    (nb_it != ctx.entries.end()) ? &nb_it->second : nullptr;
                std::optional<std::string> modification = (naming_entry != nullptr)
                    ? modification_from_name(ctx, name, naming_base)
                    : std::nullopt;
                if (modification.has_value() && naming_entry != nullptr) {
                    Species structure = modified_species(naming_entry, *modification, item);
                    sanitize_structure(structure);
                    StructuralInference record = make_structure_inference(
                        species_id,
                        name,
                        structure,
                        "name-heuristic",
                        "the species name \"" + name + "\" names the " + ascii_lower(*modification) +
                            " state of species \"" + naming_base + "\"");
                    report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
                    append_alts(record, alternatives);
                    OrderedMap<std::string, std::string> mods;
                    mods.insert_or_assign("state", *modification);
                    return InferredTuple{std::move(structure), {naming_base}, std::move(mods), std::move(record)};
                }
            }
            Species structure = complex_species(naming_bases, ctx.entries, ctx.use_id);
            sanitize_structure(structure);
            StructuralInference record = make_structure_inference(
                species_id,
                name,
                structure,
                "name-heuristic",
                "the species name is a naming-convention variant of " +
                    join_strings(naming_bases, ", "));
            report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
            append_alts(record, alternatives);
            return InferredTuple{std::move(structure), naming_bases, {}, std::move(record)};
        }

        if (!name_candidates.empty()) {
            const auto& [separator, parts] = name_candidates.front();
            std::vector<std::string> resolved_parts;
            resolved_parts.reserve(parts.size());
            for (const auto& part : parts) {
                auto nit = ctx.names_to_ids.find(part);
                resolved_parts.push_back(nit != ctx.names_to_ids.end() ? nit->second : part);
            }
            if (components_are_monomers(resolved_parts, ctx) &&
                components_are_uncontested(resolved_parts, ctx)) {
                Species structure = complex_species(resolved_parts, ctx.entries, ctx.use_id);
                sanitize_structure(structure);
                StructuralInference record = make_structure_inference(
                    species_id,
                    name,
                    structure,
                    "name-heuristic",
                    "the species name splits on \"" + separator + "\" into " +
                        join_strings(parts, ", "));
                for (std::size_t i = 1; i < name_candidates.size(); ++i) {
                    AlternativeRecord alt;
                    alt.confidence = "name-heuristic";
                    alt.reason = "the species name also splits on \"" +
                                 name_candidates[i].first + "\" into " +
                                 join_strings(name_candidates[i].second, ", ");
                    alt.molecules = name_candidates[i].second;
                    record.alternatives.push_back(alt.to_ir());
                }
                append_alts(record, alternatives);
                return InferredTuple{std::move(structure), std::move(resolved_parts), {}, std::move(record)};
            }
            AlternativeRecord alt;
            alt.confidence = "name-heuristic";
            alt.reason = "the species name splits on \"" + separator + "\" into " +
                         join_strings(parts, ", ") +
                         ", but one of them is itself a complex, which has no exact "
                         "binding-site representation";
            alt.molecules = parts;
            alternatives.push_back(std::move(alt));
        }
    }

    Species structure = elemental_species(item);
    sanitize_structure(structure);
    StructuralInference record = make_structure_inference(
        species_id,
        name,
        structure,
        "elemental",
        "the SBML source does not determine a molecular structure for the "
        "species, so the exact flat representation is kept");
    for (const auto& [separator, parts] :
         name_complex_candidates(name, ctx.names_to_ids, false)) {
        bool already = false;
        for (const auto& nc : name_candidates) {
            if (nc.first == separator && nc.second == parts) {
                already = true;
                break;
            }
        }
        if (already) continue;
        AlternativeRecord alt;
        alt.confidence = "name-heuristic";
        alt.reason = "the species name splits on \"" + separator + "\" into " +
                     join_strings(parts, ", ") +
                     ", but not every part names an existing species";
        alt.molecules = parts;
        record.alternatives.push_back(alt.to_ir());
    }
    report_unparsed_fragments(ctx.warnings_out, species_id, name, unparsed);
    append_alts(record, alternatives);
    return InferredTuple{std::move(structure), {}, {}, std::move(record)};
}

void update_molecule_type(Molecule& existing, const Molecule& incoming) {
    OrderedMap<std::string, std::vector<Component*>> existing_by_name;
    OrderedMap<std::string, std::vector<const Component*>> incoming_by_name;
    for (auto& comp : existing.components) {
        existing_by_name[comp.name].push_back(&comp);
    }
    for (const auto& comp : incoming.components) {
        incoming_by_name[comp.name].push_back(&comp);
    }
    for (const auto& [name, incoming_comps] : incoming_by_name) {
        std::size_t current_count = existing_by_name.contains(name)
            ? existing_by_name[name].size()
            : 0;
        for (std::size_t i = current_count; i < incoming_comps.size(); ++i) {
            existing.add_component(incoming_comps[i]->copy());
        }
        // Re-gather pointers after potential vector reallocation in add_component
        std::vector<Component*> current_ptrs;
        for (auto& comp : existing.components) {
            if (comp.name == name) {
                current_ptrs.push_back(&comp);
            }
        }
        const std::size_t n = std::min(current_ptrs.size(), incoming_comps.size());
        for (std::size_t i = 0; i < n; ++i) {
            current_ptrs[i]->add_states(incoming_comps[i]->states, false);
        }
    }
}

std::string written_molecule_name(std::string_view name) {
    std::size_t paren = name.find('(');
    std::string head = std::string(paren == std::string_view::npos ? name : name.substr(0, paren));
    std::string_view tail = (paren == std::string_view::npos) ? std::string_view{} : name.substr(paren);
    for (char& c : head) {
        if (c == '-') c = '_';
    }
    if (head.rfind("M_", 0) != 0 &&
        !head.empty() &&
        is_ident_start(static_cast<unsigned char>(head.front()))) {
        head.insert(0, "M_");
    }
    if (paren != std::string_view::npos) {
        head.append(tail);
    }
    return head;
}

std::set<std::string> distrib_initial_assignment_symbols(const SBMLModel& model) {
    std::set<std::string> distrib_ia_symbols;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty() && has_distrib_call(ia.math)) {
            distrib_ia_symbols.insert(ia.symbol);
        }
    }
    std::set<std::string> distrib_dep_symbols = distrib_ia_symbols;
    std::vector<const SBMLRule*> assign_rules;
    for (const auto& rule : model.rules) {
        if (rule.type == "assignment" &&
            rule.variable.has_value() &&
            !rule.variable->empty() &&
            !rule.math_from_empty_boolean) {
            assign_rules.push_back(&rule);
        }
    }
    auto is_conc_in_dep_comp = [&](const std::string& sym) -> bool {
        auto sp_it = model.species.find(sym);
        if (sp_it == model.species.end() ||
            sp_it->second.has_only_substance_units ||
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
                        if (contains_whole_word(ia.math, s)) {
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
                        if (contains_whole_word(rule->math, s)) {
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
        if (!added) {
            break;
        }
    }
    return distrib_ia_symbols;
}

} // namespace

// ---------------------------------------------------------------------------
// Vocabularies
// ---------------------------------------------------------------------------

const OrderedMap<std::string, std::string>& sbo_additive_modifications() {
    static const OrderedMap<std::string, std::string> kMap = {
        {"SBO:0000216", "Phosphorylation"},
        {"SBO:0000217", "Glycosylation"},
        {"SBO:0000214", "Methylation"},
        {"SBO:0000215", "Acetylation"},
        {"SBO:0000224", "Ubiquitination"},
        {"SBO:0000233", "Hydroxylation"},
        {"SBO:0000218", "Palmitoylation"},
        {"SBO:0000219", "Myristoylation"},
        {"SBO:0000221", "Prenylation"},
        {"SBO:0000222", "Farnesylation"},
        {"SBO:0000223", "Geranylgeranylation"},
        {"SBO:0000656", "Activation"},
        {"SBO:0000665", "Inactivation"},
    };
    return kMap;
}

const OrderedMap<std::string, std::string>& sbo_removal_modifications() {
    static const OrderedMap<std::string, std::string> kMap = {
        {"SBO:0000330", "Dephosphorylation"},
    };
    return kMap;
}

const OrderedMap<std::string, std::pair<std::string, std::string>>& modification_sites() {
    static const OrderedMap<std::string, std::pair<std::string, std::string>> kMap = {
        {"Phosphorylation", {"phosphorylation", "P"}},
        {"Double-Phosphorylation", {"phosphorylation", "PP"}},
        {"Triple-Phosphorylation", {"phosphorylation", "PPP"}},
        {"Dephosphorylation", {"phosphorylation", "0"}},
        {"Ubiquitination", {"ubiquitination", "Ub"}},
        {"Deubiquitination", {"ubiquitination", "0"}},
        {"Acetylation", {"acetylation", "Ac"}},
        {"Deacetylation", {"acetylation", "0"}},
        {"Methylation", {"methylation", "Me"}},
        {"Demethylation", {"methylation", "0"}},
        {"Glycosylation", {"glycosylation", "Gly"}},
        {"Hydroxylation", {"hydroxylation", "OH"}},
        {"Palmitoylation", {"palmitoylation", "Pal"}},
        {"Myristoylation", {"myristoylation", "Myr"}},
        {"Prenylation", {"prenylation", "Pre"}},
        {"Farnesylation", {"farnesylation", "Far"}},
        {"Geranylgeranylation", {"geranylgeranylation", "Ger"}},
        {"Activation", {"activation", "A"}},
        {"Inactivation", {"inactivation", "I"}},
        {"Binding", {"binding", "bound"}},
        {"Localization", {"localization", "loc"}},
        {"Dimerization", {"dimerization", "dim"}},
        {"Trimerization", {"trimerization", "trim"}},
    };
    return kMap;
}

// ---------------------------------------------------------------------------
// Edit distance & naming helpers
// ---------------------------------------------------------------------------

namespace {

int levenshtein_u32_impl(std::u32string_view left,
                         std::u32string_view right,
                         std::vector<int>& previous,
                         std::vector<int>& current,
                         int max_dist = -1) {
    if (left == right) {
        return 0;
    }
    std::size_t start = 0;
    const std::size_t min_len = std::min(left.size(), right.size());
    while (start < min_len && left[start] == right[start]) {
        ++start;
    }
    std::size_t left_end = left.size();
    std::size_t right_end = right.size();
    while (left_end > start && right_end > start &&
           left[left_end - 1] == right[right_end - 1]) {
        --left_end;
        --right_end;
    }
    left = left.substr(start, left_end - start);
    right = right.substr(start, right_end - start);
    if (left.empty()) return static_cast<int>(right.size());
    if (right.empty()) return static_cast<int>(left.size());
    if (left.size() > right.size()) {
        std::swap(left, right);
    }
    if (max_dist >= 0 && (right.size() - left.size()) > static_cast<std::size_t>(max_dist)) {
        return max_dist + 1;
    }

    const std::size_t cols = left.size() + 1;
    previous.resize(cols);
    std::iota(previous.begin(), previous.end(), 0);
    current.resize(cols);
    for (std::size_t row = 1; row <= right.size(); ++row) {
        current[0] = static_cast<int>(row);
        int row_min = current[0];
        char32_t right_char = right[row - 1];
        for (std::size_t col = 1; col <= left.size(); ++col) {
            int sub_cost = previous[col - 1] + (left[col - 1] != right_char ? 1 : 0);
            int ins_cost = current[col - 1] + 1;
            int del_cost = previous[col] + 1;
            int best = std::min({ins_cost, del_cost, sub_cost});
            current[col] = best;
            if (best < row_min) {
                row_min = best;
            }
        }
        if (max_dist >= 0 && row_min > max_dist) {
            return max_dist + 1;
        }
        std::swap(previous, current);
    }
    return previous.back();
}

int levenshtein_u32(std::u32string_view left, std::u32string_view right) {
    std::vector<int> previous;
    std::vector<int> current;
    return levenshtein_u32_impl(left, right, previous, current);
}

void get_differences_u32_into(std::u32string_view shorter,
                              std::u32string_view longer,
                              std::vector<std::string>& differences) {
    differences.clear();
    std::size_t left = 0;
    std::size_t right = 0;
    while (left < shorter.size() && right < longer.size()) {
        if (shorter[left] == longer[right]) {
            ++left;
            ++right;
        } else if (longer.substr(right).find(shorter[left]) != std::u32string_view::npos) {
            differences.push_back("+ " + u32_char_to_utf8(longer[right]));
            ++right;
        } else {
            differences.push_back("- " + u32_char_to_utf8(shorter[left]));
            ++left;
        }
    }
    while (right < longer.size()) {
        differences.push_back("+ " + u32_char_to_utf8(longer[right]));
        ++right;
    }
}

std::vector<std::string> get_differences_u32(std::u32string_view shorter,
                                             std::u32string_view longer) {
    std::vector<std::string> differences;
    get_differences_u32_into(shorter, longer, differences);
    return differences;
}

bool is_subsequence_u32(std::u32string_view shorter, std::u32string_view longer) noexcept {
    std::size_t li = 0;
    std::size_t ri = 0;
    while (li < shorter.size() && ri < longer.size()) {
        if (shorter[li] == longer[ri]) {
            ++li;
        }
        ++ri;
    }
    return li == shorter.size();
}

struct DiffVecHash {
    std::size_t operator()(const std::vector<std::string>& v) const noexcept {
        std::size_t h = v.size();
        for (const auto& s : v) {
            std::size_t sh = std::hash<std::string>{}(s);
            h ^= sh + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

NamingAnalysisResult analyze_naming_conventions_impl(
    const std::vector<std::string>& species_names,
    const NamingConventions* patterns,
    int similarity_threshold,
    bool collect_keys) {
    const auto& conventions = resolve_naming_patterns(patterns);
    NamingAnalysisResult out;
    out.patterns = conventions;

    const std::size_t n = species_names.size();
    if (n < 2 || similarity_threshold <= 0) {
        return out;
    }

    // Build O(1) lookup table preserving Python dict semantics (later duplicate wins).
    std::unordered_map<std::vector<std::string>, std::string, DiffVecHash> pattern_map;
    pattern_map.reserve(conventions.size());
    for (const auto& [pat, mod] : conventions) {
        pattern_map[pat] = mod;
    }

    bool has_nonempty_pattern = false;
    bool all_pure_insertions = true;
    std::uint64_t valid_len_mask = 0;
    bool has_large_pure_pattern = false;
    for (const auto& [pat, mod] : pattern_map) {
        if (mod.empty()) {
            continue;
        }
        has_nonempty_pattern = true;
        if (pat.empty()) {
            all_pure_insertions = false;
            continue;
        }
        bool pat_pure = true;
        for (const auto& tok : pat) {
            if (tok.size() < 3 || tok[0] != '+' || tok[1] != ' ' ||
                utf8_to_u32(std::string_view(tok).substr(2)).size() != 1) {
                pat_pure = false;
                break;
            }
        }
        if (!pat_pure) {
            all_pure_insertions = false;
        } else if (pat.size() <= static_cast<std::size_t>(similarity_threshold)) {
            if (pat.size() < 64) {
                valid_len_mask |= (std::uint64_t{1} << pat.size());
            } else {
                has_large_pure_pattern = true;
            }
        }
    }

    if (!collect_keys && !has_nonempty_pattern) {
        return out;
    }
    if (!collect_keys && all_pure_insertions && valid_len_mask == 0 && !has_large_pure_pattern) {
        return out;
    }

    std::vector<std::u32string> u32_names;
    u32_names.reserve(n);
    std::vector<std::uint64_t> char_masks;
    char_masks.reserve(n);
    for (const auto& s : species_names) {
        std::u32string u = utf8_to_u32(s);
        std::uint64_t mask = 0;
        for (char32_t cp : u) {
            mask |= (std::uint64_t{1} << (static_cast<std::uint32_t>(cp) & 63U));
        }
        char_masks.push_back(mask);
        u32_names.push_back(std::move(u));
    }

    std::unordered_set<std::string> seen_keys;
    std::vector<int> prev_buf;
    std::vector<int> curr_buf;
    std::vector<std::string> diff_buf;

    for (std::size_t i = 0; i < n; ++i) {
        const auto& left = u32_names[i];
        for (std::size_t j = i + 1; j < n; ++j) {
            const auto& right = u32_names[j];
            const std::size_t shorter_idx = (left.size() <= right.size()) ? i : j;
            const std::size_t longer_idx = (left.size() <= right.size()) ? j : i;
            const auto& shorter = u32_names[shorter_idx];
            const auto& longer = u32_names[longer_idx];
            const std::size_t len_diff = longer.size() - shorter.size();
            if (len_diff > static_cast<std::size_t>(similarity_threshold)) {
                continue;
            }

            if (!collect_keys && all_pure_insertions) {
                if (len_diff == 0) {
                    continue;
                }
                if (len_diff < 64 && ((valid_len_mask & (std::uint64_t{1} << len_diff)) == 0)) {
                    continue;
                }
                if ((char_masks[shorter_idx] & ~char_masks[longer_idx]) != 0) {
                    continue;
                }
                if (!is_subsequence_u32(shorter, longer)) {
                    continue;
                }
            } else {
                const int distance = levenshtein_u32_impl(
                    left, right, prev_buf, curr_buf, similarity_threshold);
                if (distance <= 0 || distance > similarity_threshold) {
                    continue;
                }
            }

            get_differences_u32_into(shorter, longer, diff_buf);
            if (collect_keys) {
                std::string key = json_str_list(diff_buf);
                if (seen_keys.insert(key).second) {
                    out.keys.push_back(std::move(key));
                }
            }
            if (auto pit = pattern_map.find(diff_buf);
                pit != pattern_map.end() && !pit->second.empty()) {
                out.pair_classification[pit->second].emplace_back(
                    species_names[shorter_idx], species_names[longer_idx]);
            }
        }
    }
    return out;
}

std::u32string longest_common_substring_u32(std::u32string_view left,
                                            std::u32string_view right) {
    if (left.empty() || right.empty()) {
        return {};
    }
    std::vector<std::size_t> previous(right.size() + 1, 0);
    std::vector<std::size_t> current(right.size() + 1, 0);
    std::size_t longest = 0;
    std::size_t end = 0;
    for (std::size_t li = 1; li <= left.size(); ++li) {
        current[0] = 0;
        for (std::size_t ri = 1; ri <= right.size(); ++ri) {
            std::size_t val = (left[li - 1] == right[ri - 1]) ? (previous[ri - 1] + 1) : 0;
            current[ri] = val;
            if (val > longest) {
                longest = val;
                end = li;
            }
        }
        std::swap(previous, current);
    }
    return std::u32string(left.substr(end - longest, longest));
}

} // namespace

int levenshtein(std::string_view left, std::string_view right) {
    if (left == right) return 0;
    return levenshtein_u32(utf8_to_u32(left), utf8_to_u32(right));
}

double similarity(std::string_view left, std::string_view right) {
    auto l = utf8_to_u32(left);
    auto r = utf8_to_u32(right);
    const std::size_t size = std::max(l.size(), r.size());
    return size == 0 ? 1.0 : (1.0 - static_cast<double>(levenshtein_u32(l, r)) / static_cast<double>(size));
}

void add_to_dependency_graph(
    OrderedMap<std::string, std::vector<std::string>>& dependency_graph,
    std::string_view label,
    const std::vector<std::string>& values) {
    auto& deps = dependency_graph[std::string(label)];
    for (const auto& dep : values) {
        if (!dep.empty() && !contains_str(deps, dep)) {
            deps.push_back(dep);
        }
    }
}

void add_to_dependency_graph(
    OrderedMap<std::string, std::vector<std::string>>& dependency_graph,
    std::string_view label,
    std::string_view value) {
    add_to_dependency_graph(dependency_graph, label, std::vector<std::string>{std::string(value)});
}

std::string longest_common_substring(std::string_view left, std::string_view right) {
    return u32_to_utf8(longest_common_substring_u32(utf8_to_u32(left), utf8_to_u32(right)));
}

std::string find_longest_substring(std::string_view left, std::string_view right) {
    return longest_common_substring(left, right);
}

std::vector<std::string> get_differences(std::string_view shorter, std::string_view longer) {
    return get_differences_u32(utf8_to_u32(shorter), utf8_to_u32(longer));
}

EditDistanceMatrixResult define_edit_distance_matrix(
    const std::vector<std::string>& species_names,
    int similarity_threshold) {
    const std::size_t n = species_names.size();
    EditDistanceMatrixResult res;
    res.matrix.assign(n, std::vector<int>(n, 0));

    std::vector<std::u32string> u32_names;
    u32_names.reserve(n);
    for (const auto& s : species_names) {
        u32_names.push_back(utf8_to_u32(s));
    }

    std::vector<int> prev_buf;
    std::vector<int> curr_buf;

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const auto& left = u32_names[i];
            const auto& right = u32_names[j];
            const std::size_t len_diff = left.size() > right.size()
                ? (left.size() - right.size())
                : (right.size() - left.size());
            if (static_cast<int>(len_diff) > similarity_threshold) {
                continue;
            }
            const int distance = levenshtein_u32_impl(left, right, prev_buf, curr_buf);
            res.matrix[i][j] = distance;
            res.matrix[j][i] = distance;
            if (distance > 0 && distance <= similarity_threshold) {
                if (left.size() <= right.size()) {
                    res.pairs.emplace_back(species_names[i], species_names[j]);
                    res.differences.push_back(get_differences_u32(left, right));
                } else {
                    res.pairs.emplace_back(species_names[j], species_names[i]);
                    res.differences.push_back(get_differences_u32(right, left));
                }
            }
        }
    }
    return res;
}

NamingAnalysisResult analyze_naming_conventions(
    const std::vector<std::string>& species_names,
    const NamingConventions* patterns,
    int similarity_threshold) {
    return analyze_naming_conventions_impl(
        species_names, patterns, similarity_threshold, /*collect_keys=*/true);
}

// ---------------------------------------------------------------------------
// SBO & Modification Inference
// ---------------------------------------------------------------------------

std::optional<std::string> normalize_sbo_term(std::string_view value) {
    std::string_view text = trim_sv(value);
    if (text.empty()) {
        return std::nullopt;
    }
    // Search for case-insensitive "SBO:" followed by 7 digits
    for (std::size_t i = 0; i + 11 <= text.size(); ++i) {
        if ((text[i] == 'S' || text[i] == 's') &&
            (text[i + 1] == 'B' || text[i + 1] == 'b') &&
            (text[i + 2] == 'O' || text[i + 2] == 'o') &&
            text[i + 3] == ':') {
            bool all_digits = true;
            for (std::size_t k = 0; k < 7; ++k) {
                if (!std::isdigit(static_cast<unsigned char>(text[i + 4 + k]))) {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) {
                return "SBO:" + std::string(text.substr(i + 4, 7));
            }
        }
    }
    if (text.size() == 7) {
        bool all_digits = true;
        for (char c : text) {
            if (!std::isdigit(static_cast<unsigned char>(c))) {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            return "SBO:" + std::string(text);
        }
    }
    return std::nullopt;
}

std::optional<std::pair<std::string, std::string>> sbo_modification(std::string_view sbo_term) {
    auto normalized = normalize_sbo_term(sbo_term);
    if (!normalized.has_value()) {
        return std::nullopt;
    }
    const auto& add_map = sbo_additive_modifications();
    if (auto it = add_map.find(*normalized); it != add_map.end()) {
        return std::make_pair(it->second, std::string("additive"));
    }
    const auto& rem_map = sbo_removal_modifications();
    if (auto it = rem_map.find(*normalized); it != rem_map.end()) {
        return std::make_pair(it->second, std::string("removal"));
    }
    return std::nullopt;
}

ModificationInference infer_modification(
    std::string_view species_name,
    const std::vector<std::string>& base_species,
    const NamingConventions* patterns) {
    const auto& conventions = resolve_naming_patterns(patterns);
    const std::u32string target_u32 = utf8_to_u32(species_name);

    std::vector<std::pair<std::string, std::u32string>> candidates;
    for (const auto& cand : base_species) {
        std::u32string cu32 = utf8_to_u32(cand);
        if (cu32.size() < target_u32.size()) {
            candidates.emplace_back(cand, std::move(cu32));
        }
    }

    ModificationInference best;

    // Pass 1: separator-tolerant suffix match
    for (const auto& [cand, cand_u32] : candidates) {
        if (target_u32.compare(0, cand_u32.size(), cand_u32) != 0) {
            continue;
        }
        std::string suffix = u32_to_utf8(std::u32string_view(target_u32).substr(cand_u32.size()));
        auto modification = match_modification_suffix(suffix);
        if (modification.has_value()) {
            const double conf = 1.0 - static_cast<double>(levenshtein_u32(cand_u32, target_u32)) /
                                          static_cast<double>(target_u32.size());
            if (conf > best.confidence) {
                best.base = cand;
                best.modification = *modification;
                best.confidence = conf;
            }
        }
    }
    if (best.modification.has_value()) {
        if (*best.modification == "Phosphorylation" && best.base.has_value()) {
            std::size_t base_run = trailing_p_run_len(*best.base);
            std::size_t prod_run = trailing_p_run_len(species_name);
            if (base_run > 0 && prod_run > base_run) {
                best.modification = (prod_run == 2) ? "Double-Phosphorylation" : "Triple-Phosphorylation";
            }
        }
        return best;
    }

    // Pass 2: edit-difference convention patterns
    for (const auto& [cand, cand_u32] : candidates) {
        auto diff = get_differences_u32(cand_u32, target_u32);
        auto modification = lookup_pattern(conventions, diff);
        if (modification.has_value() && !modification->empty()) {
            const double conf = 1.0 - static_cast<double>(levenshtein_u32(cand_u32, target_u32)) /
                                          static_cast<double>(target_u32.size());
            if (conf > best.confidence) {
                best.base = cand;
                best.modification = *modification;
                best.confidence = conf;
            }
        }
    }
    if (best.confidence > 0.0) {
        return best;
    }

    // Pass 3: LCS fallback
    for (const auto& [cand, cand_u32] : candidates) {
        std::u32string common = longest_common_substring_u32(cand_u32, target_u32);
        const std::size_t denom = std::max(cand_u32.size(), target_u32.size());
        const double conf = denom == 0 ? 1.0 : static_cast<double>(common.size()) / static_cast<double>(denom);
        if (conf <= std::max(best.confidence, 0.5)) {
            continue;
        }
        std::string suffix = u32_to_utf8(std::u32string_view(target_u32).substr(cand_u32.size()));
        std::optional<std::string> modification;

        std::string_view sv(suffix);
        std::string_view sv_no_lead = (!sv.empty() && sv.front() == '_') ? sv.substr(1) : sv;
        if (!sv_no_lead.empty()) {
            bool all_p = true;
            for (char c : sv_no_lead) {
                if (c != 'p' && c != 'P') {
                    all_p = false;
                    break;
                }
            }
            if (all_p) {
                modification = (sv_no_lead.size() > 1) ? "Double-Phosphorylation" : "Phosphorylation";
            } else if (sv_no_lead == "ac" || sv_no_lead == "Ac" ||
                       sv_no_lead == "act" || sv_no_lead == "Act") {
                modification = "Activation";
            } else if (sv_no_lead == "u" || sv_no_lead == "U" ||
                       sv_no_lead == "ub" || sv_no_lead == "Ub") {
                modification = "Ubiquitination";
            }
        }
        if (!modification.has_value() && !sv.empty() && sv.front() == '_') {
            modification = "Binding";
        }
        if (modification.has_value()) {
            best.base = cand;
            best.modification = *modification;
            best.confidence = conf;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Reaction classification & topology
// ---------------------------------------------------------------------------

ReactionPattern classify_reaction(
    const SBMLReaction& reaction,
    const SBMLModel* model) {
    auto reactants = reaction_species(reaction.reactants, model);
    auto products = reaction_species(reaction.products, model);
    std::vector<std::string> modifiers = reaction.modifiers;

    std::vector<std::string> common;
    for (const auto& sp : reactants) {
        if (contains_str(products, sp)) {
            common.push_back(sp);
        }
    }

    if (reactants.empty() && !products.empty()) {
        return ReactionPattern{"synthesis", {}, std::move(products), std::move(modifiers), std::nullopt};
    }
    if (!reactants.empty() && products.empty()) {
        return ReactionPattern{"degradation", std::move(reactants), {}, std::move(modifiers), std::nullopt};
    }
    if (reactants.size() == 2 && products.size() == 1 && common.size() == 1 &&
        has_saturation_rate(reaction)) {
        const std::string& catalyst = common[0];
        std::string substrate;
        for (const auto& sp : reactants) {
            if (sp != catalyst) {
                substrate = sp;
                break;
            }
        }
        std::vector<std::string> cat_mods;
        cat_mods.reserve(1 + modifiers.size());
        cat_mods.push_back(catalyst);
        cat_mods.insert(cat_mods.end(), modifiers.begin(), modifiers.end());
        return ReactionPattern{"catalysis", {substrate}, {substrate}, std::move(cat_mods), catalyst};
    }
    if (reactants.size() >= 2 && products.size() == 1) {
        return ReactionPattern{"binding", std::move(reactants), std::move(products), std::move(modifiers), std::nullopt};
    }
    if (reactants.size() == 1 && products.size() >= 2 && common.size() == 1) {
        const std::string& common_species = common[0];
        std::vector<std::string> syn_products;
        for (const auto& sp : products) {
            if (sp != common_species) {
                syn_products.push_back(sp);
            }
        }
        std::vector<std::string> syn_mods;
        syn_mods.reserve(1 + modifiers.size());
        syn_mods.push_back(common_species);
        syn_mods.insert(syn_mods.end(), modifiers.begin(), modifiers.end());
        return ReactionPattern{"synthesis", {}, std::move(syn_products), std::move(syn_mods), common_species};
    }
    if (reactants.size() == 1 && products.size() >= 2) {
        return ReactionPattern{"unbinding", std::move(reactants), std::move(products), std::move(modifiers), std::nullopt};
    }
    if (reactants.size() == 1 && products.size() == 1) {
        return ReactionPattern{"modification", std::move(reactants), std::move(products), std::move(modifiers), std::nullopt};
    }
    if (reactants.size() == 2 && products.size() == 2 && common.size() == 1) {
        const std::string& common_species = common[0];
        std::vector<std::string> sub_reactants;
        for (const auto& sp : reactants) {
            if (sp != common_species) sub_reactants.push_back(sp);
        }
        std::vector<std::string> sub_products;
        for (const auto& sp : products) {
            if (sp != common_species) sub_products.push_back(sp);
        }
        return ReactionPattern{"catalysis", std::move(sub_reactants), std::move(sub_products), std::move(modifiers), common_species};
    }
    return ReactionPattern{"transformation", std::move(reactants), std::move(products), std::move(modifiers), std::nullopt};
}

ReactionAnalysisResult analyze_reactions(const SBMLModel& model) {
    ReactionAnalysisResult out;
    for (const auto& [reaction_id, reaction] : model.reactions) {
        ReactionPattern pattern = classify_reaction(reaction, &model);
        if (pattern.type == "binding" && pattern.products.size() == 1) {
            const std::string& product = pattern.products[0];
            out.binding_reactions.insert_or_assign(product, pattern.reactants);
            auto& deps = out.dependencies[product];
            deps.insert(pattern.reactants.begin(), pattern.reactants.end());
        } else if (pattern.type == "unbinding" && pattern.reactants.size() == 1) {
            const std::string& complex_id = pattern.reactants[0];
            const std::string complex_name = species_base_name(model, complex_id);
            bool all_match = true;
            for (const auto& prod : pattern.products) {
                const std::string prod_name = species_base_name(model, prod);
                if (complex_name.find(prod_name) == std::string::npos &&
                    prod_name.find(complex_name) == std::string::npos) {
                    all_match = false;
                    break;
                }
            }
            if (all_match) {
                out.binding_reactions.emplace(complex_id, pattern.products);
                auto& deps = out.dependencies[complex_id];
                deps.insert(pattern.products.begin(), pattern.products.end());
            }
        } else if ((pattern.type == "modification" || pattern.type == "catalysis") &&
                   !pattern.reactants.empty() && !pattern.products.empty()) {
            const std::string& base = pattern.reactants[0];
            const std::string& derived = pattern.products[0];
            const std::string base_name = species_base_name(model, base);
            const std::string derived_name = species_base_name(model, derived);
            if (derived_name.find(base_name) != std::string::npos ||
                utf8_to_u32(derived_name).size() > utf8_to_u32(base_name).size()) {
                out.modification_reactions.insert_or_assign(derived, base);
                out.dependencies[derived].insert(base);
            }
        }
        out.patterns.insert_or_assign(reaction_id, std::move(pattern));
    }
    return out;
}

StructuralTopologyResult analyze_structural_topology(const SBMLModel& model) {
    StructuralTopologyResult out;
    for (const auto& [reaction_id, reaction] : model.reactions) {
        auto reactants = stoichiometric_species(reaction.reactants, &model);
        auto products = stoichiometric_species(reaction.products, &model);
        auto distinct_reactants = distinct_species(reactants);
        auto distinct_products = distinct_species(products);
        bool unit_reactants = std::all_of(reactants.begin(), reactants.end(),
                                          [](const auto& p) { return p.second == 1.0; });
        bool unit_products = std::all_of(products.begin(), products.end(),
                                         [](const auto& p) { return p.second == 1.0; });

        if (distinct_reactants.size() >= 2 &&
            distinct_products.size() == 1 &&
            !contains_str(distinct_reactants, distinct_products[0])) {
            if (unit_reactants && unit_products) {
                out.complexes.emplace(distinct_products[0], distinct_reactants);
            } else {
                out.rejected.emplace(
                    distinct_products[0],
                    "the association is not one to one, so the reaction "
                    "stoichiometry is a mass balance rather than a molecular "
                    "composition");
            }
        }
        if (distinct_reactants.size() == 1 &&
            distinct_products.size() >= 2 &&
            !contains_str(distinct_products, distinct_reactants[0])) {
            if (unit_reactants && unit_products) {
                out.unbindings.emplace(distinct_reactants[0], distinct_products);
            } else {
                out.rejected.emplace(
                    distinct_reactants[0],
                    "the dissociation is not one to one, so the reaction "
                    "stoichiometry is a mass balance rather than a molecular "
                    "composition");
            }
        }
        if (distinct_reactants.size() == 1 &&
            distinct_products.size() == 1 &&
            distinct_reactants[0] != distinct_products[0]) {
            if (unit_reactants && unit_products) {
                std::optional<std::string> sbo;
                if (auto sp_it = model.species.find(distinct_products[0]);
                    sp_it != model.species.end() && sp_it->second.sbo_term.has_value()) {
                    sbo = normalize_sbo_term(*sp_it->second.sbo_term);
                }
                auto [it, inserted] = out.modifications.emplace(
                    distinct_products[0],
                    TopologyModificationInfo{distinct_reactants[0], std::nullopt, reaction_id});
                (void)inserted;
                if (sbo.has_value() && !it->second.sbo.has_value()) {
                    it->second.sbo = sbo;
                    it->second.reaction = reaction_id;
                }
            } else {
                out.rejected.emplace(
                    distinct_products[0],
                    "the conversion is not one to one, so the reaction "
                    "stoichiometry is a mass balance rather than a molecular "
                    "modification");
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Topological sort & weights
// ---------------------------------------------------------------------------

std::vector<std::string> topological_sort(
    const std::vector<std::string>& species_ids,
    const OrderedMap<std::string, std::set<std::string>>& dependencies,
    std::vector<std::string>* cycle_warnings) {
    const int log_limit = dep_cycle_log_limit();
    int log_count = 0;

    std::vector<std::string> sorted_species;
    sorted_species.reserve(species_ids.size());
    std::unordered_set<std::string> visited;
    std::unordered_set<std::string> visiting;
    std::unordered_set<std::string> species_set(species_ids.begin(), species_ids.end());
    std::unordered_map<std::string, std::size_t> species_order;
    species_order.reserve(species_ids.size());
    for (std::size_t i = 0; i < species_ids.size(); ++i) {
        species_order[species_ids[i]] = i;
    }

    auto log_cycle = [&](const std::string& msg) {
        if (cycle_warnings != nullptr) {
            if (log_limit < 0 || log_count < log_limit) {
                cycle_warnings->push_back(msg);
            } else if (log_count == log_limit) {
                cycle_warnings->push_back("Additional dependency cycle logs suppressed.");
            }
        }
        ++log_count;
    };

    std::vector<std::string> path;
    auto visit = [&](auto& self, const std::string& species_id) -> void {
        if (visited.count(species_id) > 0) {
            return;
        }
        if (visiting.count(species_id) > 0) {
            std::string msg = "Dependency cycle detected: ";
            if (!path.empty()) {
                msg += join_strings(path, " -> ");
            }
            msg += " -> " + species_id;
            log_cycle(msg);
            return;
        }
        visiting.insert(species_id);
        path.push_back(species_id);

        auto dep_it = dependencies.find(species_id);
        if (dep_it != dependencies.end() && !dep_it->second.empty()) {
            std::vector<std::string> ordered_deps(dep_it->second.begin(), dep_it->second.end());
            std::sort(ordered_deps.begin(), ordered_deps.end(),
                      [&](const std::string& a, const std::string& b) {
                          auto oa = species_order.find(a);
                          auto ob = species_order.find(b);
                          const std::size_t ia = (oa != species_order.end()) ? oa->second : species_order.size();
                          const std::size_t ib = (ob != species_order.end()) ? ob->second : species_order.size();
                          if (ia != ib) return ia < ib;
                          return a < b;
                      });
            for (const auto& dep : ordered_deps) {
                if (species_set.count(dep) > 0) {
                    self(self, dep);
                }
            }
        }

        path.pop_back();
        visiting.erase(species_id);
        visited.insert(species_id);
        sorted_species.push_back(species_id);
    };

    for (const auto& species_id : species_ids) {
        visit(visit, species_id);
    }
    return sorted_species;
}

OrderedMap<std::string, int> compute_weights(
    const std::vector<std::string>& species_ids,
    const OrderedMap<std::string, std::set<std::string>>& dependencies) {
    OrderedMap<std::string, int> weights;
    for (const auto& species_id : topological_sort(species_ids, dependencies)) {
        int sum = 1;
        if (auto it = dependencies.find(species_id); it != dependencies.end()) {
            for (const auto& dep : it->second) {
                auto wit = weights.find(dep);
                sum += (wit != weights.end()) ? wit->second : 1;
            }
        }
        weights.insert_or_assign(species_id, sum);
    }
    return weights;
}

// ---------------------------------------------------------------------------
// SCT construction, molecule types, reconciliation, disambiguation, seeds
// ---------------------------------------------------------------------------

CoreSCT build_species_composition_table(
    const SBMLModel& model,
    bool use_id,
    bool use_annotations,
    bool atomize,
    const NamingConventions* naming_conventions,
    std::vector<SBMLImportWarning>* warnings_out) {
    (void)use_annotations;

    const std::vector<std::string> species_ids = model.species.keys();
    std::unordered_map<std::string, std::size_t> species_order;
    species_order.reserve(species_ids.size());
    for (std::size_t i = 0; i < species_ids.size(); ++i) {
        species_order[species_ids[i]] = i;
    }

    ReactionAnalysisResult relationships = analyze_reactions(model);
    const auto& binding = relationships.binding_reactions;
    const auto& modifications = relationships.modification_reactions;
    OrderedMap<std::string, std::set<std::string>> dependencies;
    for (const auto& [sp_id, deps] : relationships.dependencies) {
        dependencies[sp_id].insert(deps.begin(), deps.end());
    }

    OrderedMap<std::string, std::string> names_to_ids;
    for (const auto& species_id : species_ids) {
        const auto& item = model.species.at(species_id);
        if (!item.name.empty() && !names_to_ids.contains(item.name)) {
            names_to_ids.insert_or_assign(item.name, species_id);
        }
        names_to_ids.emplace(species_id, species_id);
    }

    std::vector<std::string> display_names;
    display_names.reserve(species_ids.size());
    for (const auto& species_id : species_ids) {
        const auto& item = model.species.at(species_id);
        display_names.push_back(item.name.empty() ? species_id : item.name);
    }

    NamingAnalysisResult naming = analyze_naming_conventions_impl(
        display_names, naming_conventions, 4, /*collect_keys=*/false);
    OrderedMap<std::string, std::vector<std::string>> naming_dependencies;
    for (const auto& [_mod, pairs] : naming.pair_classification) {
        for (const auto& [base_name, derived_name] : pairs) {
            auto base_it = names_to_ids.find(base_name);
            auto deriv_it = names_to_ids.find(derived_name);
            if (base_it != names_to_ids.end() &&
                deriv_it != names_to_ids.end() &&
                base_it->second != deriv_it->second) {
                dependencies[deriv_it->second].insert(base_it->second);
                naming_dependencies[deriv_it->second].push_back(base_it->second);
            }
        }
    }

    // Snapshot reverse_dependencies BEFORE `if (atomize)` augments dependencies!
    OrderedMap<std::string, std::set<std::string>> reverse;
    for (const auto& [species_id, deps] : dependencies) {
        std::vector<std::string> sorted_deps(deps.begin(), deps.end());
        std::sort(sorted_deps.begin(), sorted_deps.end(),
                  [&](const std::string& a, const std::string& b) {
                      auto oa = species_order.find(a);
                      auto ob = species_order.find(b);
                      const std::size_t ia = (oa != species_order.end()) ? oa->second : species_order.size();
                      const std::size_t ib = (ob != species_order.end()) ? ob->second : species_order.size();
                      if (ia != ib) return ia < ib;
                      return a < b;
                  });
        for (const auto& dep : sorted_deps) {
            reverse[dep].insert(species_id);
        }
    }

    std::vector<std::string> sorted_species = topological_sort(species_ids, dependencies);
    OrderedMap<std::string, int> weights = compute_weights(species_ids, dependencies);
    OrderedMap<std::string, CoreSCTEntry> entries;
    OrderedMap<std::string, StructuralInference> inferences;

    StructuralTopologyResult topology;
    OrderedMap<std::string, std::vector<AlternativeRecord>> cross_prod_alts;
    OrderedMap<std::string, std::vector<IncompatibleReactantUse>> cross_reactant_uses;
    OrderedMap<std::string, std::vector<std::string>> modification_bases;
    std::set<std::string> contested;
    std::optional<StructuralContext> context_holder;

    if (atomize) {
        topology = analyze_structural_topology(model);
        auto cross_pair = cross_compartment_reaction_alternatives(model);
        cross_prod_alts = std::move(cross_pair.first);
        cross_reactant_uses = std::move(cross_pair.second);

        for (const auto& [derived_id, base_id] : modifications) {
            modification_bases[derived_id].push_back(base_id);
        }
        for (const auto& [derived_id, info] : topology.modifications) {
            const std::string& base_id = info.reactant;
            auto& bases = modification_bases[derived_id];
            if (!contains_str(bases, base_id)) {
                bases.push_back(base_id);
            }
            if (modification_inference_fires(model, derived_id, base_id, info.sbo, naming_conventions)) {
                dependencies[derived_id].insert(base_id);
            }
        }
        for (const auto& [product_id, components] : topology.complexes) {
            dependencies[product_id].insert(components.begin(), components.end());
        }
        for (const auto& [complex_id, components] : topology.unbindings) {
            dependencies[complex_id].insert(components.begin(), components.end());
        }
        sorted_species = topological_sort(species_ids, dependencies);
        weights = compute_weights(species_ids, dependencies);

        OrderedMap<std::string, std::vector<std::string>> complex_candidates;
        for (const auto& [product_id, components] : topology.complexes) {
            complex_candidates.insert_or_assign(product_id, components);
        }
        for (const auto& [product_id, components] : binding) {
            complex_candidates.emplace(product_id, components);
        }
        for (const auto& [complex_id, components] : topology.unbindings) {
            complex_candidates.insert_or_assign(complex_id, components);
        }
        for (const auto& species_id : species_ids) {
            const auto& item = model.species.at(species_id);
            const std::string& item_name = item.name.empty() ? species_id : item.name;
            for (const auto& [_sep, parts] : name_complex_candidates(item_name, names_to_ids)) {
                std::vector<std::string> resolved;
                resolved.reserve(parts.size());
                for (const auto& part : parts) {
                    auto nit = names_to_ids.find(part);
                    resolved.push_back(nit != names_to_ids.end() ? nit->second : part);
                }
                complex_candidates.emplace(species_id, std::move(resolved));
            }
        }
        contested = contested_molecules(complex_candidates);
        context_holder.emplace(StructuralContext{
            model,
            entries,
            topology,
            cross_prod_alts,
            cross_reactant_uses,
            naming_conventions,
            use_id,
            names_to_ids,
            binding,
            modification_bases,
            naming_dependencies,
            contested,
            warnings_out,
        });
    }

    std::set<std::string> declared_compartments;
    for (const auto& [comp_id, _comp] : model.compartments) {
        declared_compartments.insert(standardize_name(comp_id));
    }

    std::unordered_set<std::string> cross_compartment_species;
    if (!atomize && !model.multi_executable) {
        for (const auto& [_rxn_id, reaction] : model.reactions) {
            std::set<std::string> rxn_compartments;
            std::vector<std::string> participants;
            auto collect = [&](const std::vector<SBMLSpeciesReference>& refs) {
                for (const auto& ref : refs) {
                    auto sp_it = model.species.find(ref.species);
                    if (sp_it == model.species.end()) continue;
                    participants.push_back(ref.species);
                    rxn_compartments.insert(sp_it->second.compartment);
                }
            };
            collect(reaction.reactants);
            collect(reaction.products);
            if (rxn_compartments.size() > 1) {
                cross_compartment_species.insert(participants.begin(), participants.end());
            }
        }
    }

    for (const auto& species_id : sorted_species) {
        const auto& item = model.species.at(species_id);
        const std::string& item_name = item.name.empty() ? species_id : item.name;
        bool is_elemental = true;
        bool flattened_cross_comp = false;
        std::vector<std::string> components;
        OrderedMap<std::string, std::string> modifications_info;
        std::optional<StructuralInference> inference;
        Species structure;

        std::optional<std::string> multi_pattern;
        if (model.multi_executable) {
            if (auto mit = model.multi_species_patterns.find(species_id);
                mit != model.multi_species_patterns.end() && !mit->second.empty()) {
                multi_pattern = mit->second;
            }
        }

        if (multi_pattern.has_value()) {
            structure = read_from_string(*multi_pattern);
            sanitize_structure(structure);
            components = structure.get_molecule_names();
            is_elemental = false;
        } else if (context_holder.has_value()) {
            InferredTuple tup = infer_species_structure(species_id, item, *context_holder);
            tup = apply_cross_compartment_inference_fallback(species_id, item, *context_holder, std::move(tup));
            structure = std::move(tup.structure);
            components = std::move(tup.components);
            modifications_info = std::move(tup.modifications);
            is_elemental = tup.inference.is_elemental;
            inference = std::move(tup.inference);
        } else {
            structure = elemental_species(item);
            if (structure.molecules.size() > 1 &&
                cross_compartment_species.count(species_id) > 0) {
                structure = Species{};
                structure.add_molecule(
                    Molecule(standardize_name(species_id), species_id));
                sanitize_structure(structure);
                flattened_cross_comp = true;
            }
        }

        if (!multi_pattern.has_value() && !flattened_cross_comp) {
            apply_name_compartments(item_name, structure);
        }
        if (!item.compartment.empty() &&
            declared_compartments.count(standardize_name(item.compartment)) > 0) {
            for (auto& molecule : structure.molecules) {
                if (!molecule.compartment.empty() &&
                    declared_compartments.count(standardize_name(molecule.compartment)) == 0) {
                    molecule.compartment = item.compartment;
                }
            }
        }

        entries.insert_or_assign(
            species_id,
            CoreSCTEntry{
                std::move(structure),
                std::move(components),
                species_id,
                is_elemental,
                std::move(modifications_info),
                weights.contains(species_id) ? weights.at(species_id) : 1,
                {},
                inference,
            });
        if (inference.has_value()) {
            inferences.insert_or_assign(species_id, std::move(*inference));
        }
    }

    // 2D surface compartment adjacent 3D monomer inference
    OrderedMap<std::string, const SBMLCompartment*> surface_compartments;
    for (const auto& [comp_id, comp] : model.compartments) {
        if (comp.spatial_dimensions == 2.0) {
            surface_compartments.insert_or_assign(comp_id, &comp);
        }
    }
    if (!surface_compartments.empty()) {
        std::unordered_map<std::string, std::set<std::string>> monomer_compartments;
        for (const auto& [sp_id, entry] : entries) {
            if (entry.structure.molecules.size() == 1) {
                const std::string& sp_comp = model.species.at(sp_id).compartment;
                if (!sp_comp.empty()) {
                    monomer_compartments[entry.structure.molecules[0].name].insert(sp_comp);
                }
            }
        }
        for (auto& [sp_id, entry] : entries) {
            if (entry.structure.molecules.size() <= 1) continue;
            const std::string& sp_comp = model.species.at(sp_id).compartment;
            auto surf_it = surface_compartments.find(sp_comp);
            if (surf_it == surface_compartments.end()) continue;
            const SBMLCompartment* surface = surf_it->second;
            const std::string std_surface = standardize_name(sp_comp);
            for (auto& molecule : entry.structure.molecules) {
                if (!molecule.compartment.empty() &&
                    standardize_name(molecule.compartment) != std_surface) {
                    continue;
                }
                auto mc_it = monomer_compartments.find(molecule.name);
                if (mc_it == monomer_compartments.end() || mc_it->second.size() != 1) {
                    continue;
                }
                const std::string& monomer_comp_id = *mc_it->second.begin();
                if (monomer_comp_id == sp_comp) {
                    continue;
                }
                auto mcomp_it = model.compartments.find(monomer_comp_id);
                if (mcomp_it == model.compartments.end() ||
                    mcomp_it->second.spatial_dimensions != 3.0) {
                    continue;
                }
                const SBMLCompartment& monomer_comp = mcomp_it->second;
                const bool adjacent =
                    (surface->outside.has_value() && *surface->outside == monomer_comp_id) ||
                    (monomer_comp.outside.has_value() && *monomer_comp.outside == sp_comp);
                if (adjacent) {
                    molecule.compartment = monomer_comp_id;
                }
            }
        }
    }

    std::vector<std::pair<std::string, int>> weights_vec;
    weights_vec.reserve(weights.size());
    for (const auto& kv : weights) {
        weights_vec.push_back(kv);
    }
    std::stable_sort(weights_vec.begin(), weights_vec.end(),
                     [](const auto& a, const auto& b) { return a.second < b.second; });

    CoreSCT table{
        std::move(entries),
        std::move(dependencies),
        std::move(reverse),
        std::move(sorted_species),
        std::move(weights_vec),
        std::move(inferences),
    };

    std::vector<std::string> multi_type_patterns_vec;
    if (model.multi_executable) {
        for (const auto& [_k, v] : model.multi_type_patterns) {
            multi_type_patterns_vec.push_back(v);
        }
    }
    auto mts = get_molecule_types(
        table, model.multi_executable ? &multi_type_patterns_vec : nullptr);
    reconcile_sct(table, mts, model.multi_executable);
    return table;
}

std::vector<Molecule> get_molecule_types(
    const CoreSCT& sct,
    const std::vector<std::string>* explicit_patterns) {
    OrderedMap<std::string, Molecule> molecule_types;
    for (const auto& [_sp_id, entry] : sct.entries) {
        for (const auto& molecule : entry.structure.molecules) {
            auto it = molecule_types.find(molecule.name);
            if (it == molecule_types.end()) {
                molecule_types.insert_or_assign(molecule.name, molecule.copy());
            } else {
                update_molecule_type(it->second, molecule);
            }
        }
    }
    if (explicit_patterns != nullptr) {
        for (const auto& pattern : *explicit_patterns) {
            Species parsed = read_from_string(pattern);
            for (const auto& molecule : parsed.molecules) {
                auto it = molecule_types.find(molecule.name);
                if (it == molecule_types.end()) {
                    molecule_types.insert_or_assign(molecule.name, molecule.copy());
                } else {
                    update_molecule_type(it->second, molecule);
                }
            }
        }
    }
    std::vector<Molecule> out;
    out.reserve(molecule_types.size());
    for (auto& [_k, m] : molecule_types) {
        out.push_back(std::move(m));
    }
    return out;
}

void reconcile_sct(
    CoreSCT& sct,
    const std::vector<Molecule>& molecule_types,
    bool preserve_partial) {
    if (preserve_partial) {
        return;
    }
    std::unordered_map<std::string, const Molecule*> type_map;
    type_map.reserve(molecule_types.size());
    for (const auto& mt : molecule_types) {
        type_map[mt.name] = &mt;
    }
    for (auto& [_sp_id, entry] : sct.entries) {
        for (auto& molecule : entry.structure.molecules) {
            auto t_it = type_map.find(molecule.name);
            if (t_it == type_map.end()) continue;
            const Molecule* tpl = t_it->second;

            OrderedMap<std::string, int> counts;
            OrderedMap<std::string, const Component*> templates;
            for (const auto& comp : tpl->components) {
                counts[comp.name] += 1;
                templates.emplace(comp.name, &comp);
            }
            std::unordered_map<std::string, int> present;
            for (const auto& comp : molecule.components) {
                present[comp.name] += 1;
            }
            for (const auto& [name, count] : counts) {
                const int have = present.count(name) ? present[name] : 0;
                const int missing = std::max(0, count - have);
                for (int i = 0; i < missing; ++i) {
                    Component comp = templates.at(name)->copy();
                    comp.bonds.clear();
                    if (contains_str(comp.states, "0")) {
                        comp.set_active_state("0");
                    } else if (!comp.states.empty()) {
                        comp.set_active_state(comp.states.front());
                    } else {
                        comp.set_active_state("");
                    }
                    molecule.add_component(std::move(comp));
                }
            }
        }
    }
}

int disambiguate_colliding_species(
    CoreSCT& sct,
    const SBMLModel& model,
    bool atomize) {
    if (model.multi_executable) {
        return 0;
    }
    int count = 0;
    if (atomize) {
        for (auto& [species_id, entry] : sct.entries) {
            if (entry.structure.molecules.size() < 2) {
                continue;
            }
            Molecule& first = entry.structure.molecules.front();
            bool has_sp = false;
            for (const auto& comp : first.components) {
                if (comp.name == "__sp") {
                    has_sp = true;
                    break;
                }
            }
            if (has_sp) continue;
            std::string state = standardize_name(species_id);
            Component discriminator("__sp", "", {}, {state});
            discriminator.set_active_state(state);
            first.add_component(std::move(discriminator));
            ++count;
        }
    }

    OrderedMap<std::pair<std::string, std::string>, std::vector<std::string>> groups;
    for (const auto& [species_id, entry] : sct.entries) {
        if (entry.structure.molecules.empty()) {
            continue;
        }
        std::vector<std::string> parts;
        parts.reserve(entry.structure.molecules.size());
        for (const auto& mol : entry.structure.molecules) {
            std::string full = mol.to_string(true);
            std::size_t at = full.find('@');
            std::string_view head = (at == std::string::npos) ? std::string_view(full)
                                                              : std::string_view(full).substr(0, at);
            parts.push_back(written_molecule_name(head));
        }
        std::sort(parts.begin(), parts.end());
        std::string pattern = join_strings(parts, ".");
        std::string compartment;
        if (auto it = model.species.find(species_id); it != model.species.end()) {
            compartment = it->second.compartment;
        }
        groups[{std::move(compartment), std::move(pattern)}].push_back(species_id);
    }

    for (const auto& [_key, species_ids] : groups) {
        std::unordered_set<std::string> unique_ids(species_ids.begin(), species_ids.end());
        if (unique_ids.size() < 2) {
            continue;
        }
        std::set<std::vector<std::string>> distinct_tuples;
        for (const auto& sp_id : species_ids) {
            distinct_tuples.insert(sct.entries.at(sp_id).structure.get_molecule_names());
        }
        const bool distinct_raw_molecules = distinct_tuples.size() > 1;
        for (const auto& sp_id : species_ids) {
            CoreSCTEntry& entry = sct.entries.at(sp_id);
            Molecule& molecule = entry.structure.molecules.front();
            bool has_sp = false;
            for (const auto& comp : molecule.components) {
                if (comp.name == "__sp") {
                    has_sp = true;
                    break;
                }
            }
            std::string std_id = standardize_name(sp_id);
            if (!has_sp) {
                Component discriminator("__sp", "", {}, {std_id});
                discriminator.set_active_state(std_id);
                molecule.add_component(std::move(discriminator));
            }
            if (distinct_raw_molecules) {
                molecule.name = molecule.name + "__" + std_id;
            }
            ++count;
        }
    }

    OrderedMap<std::string, std::vector<std::string>> written_to_raw;
    for (const auto& [_sp_id, entry] : sct.entries) {
        for (const auto& mol : entry.structure.molecules) {
            std::string written = written_molecule_name(mol.name);
            auto& raw_list = written_to_raw[written];
            if (!contains_str(raw_list, mol.name)) {
                raw_list.push_back(mol.name);
            }
        }
    }
    std::unordered_set<std::string> used_written;
    for (const auto& [written, _raw] : written_to_raw) {
        used_written.insert(written);
    }
    std::unordered_map<std::string, std::string> rename_map;
    for (const auto& [_written, raw_names] : written_to_raw) {
        if (raw_names.size() < 2) {
            continue;
        }
        for (std::size_t i = 1; i < raw_names.size(); ++i) {
            const std::string& raw_name = raw_names[i];
            std::string base = raw_name + "__" + standardize_name(raw_name);
            std::string candidate = base;
            int suffix = 2;
            while (used_written.count(written_molecule_name(candidate)) > 0) {
                candidate = base + "_" + std::to_string(suffix);
                ++suffix;
            }
            used_written.insert(written_molecule_name(candidate));
            rename_map[raw_name] = candidate;
        }
    }
    if (!rename_map.empty()) {
        for (auto& [_sp_id, entry] : sct.entries) {
            for (auto& mol : entry.structure.molecules) {
                auto it = rename_map.find(mol.name);
                if (it != rename_map.end()) {
                    mol.name = it->second;
                    ++count;
                }
            }
        }
    }
    return count;
}

StructuralInferenceReport structural_report(const CoreSCT& sct) {
    StructuralInferenceReport report;
    int structural = 0;
    for (const auto& [species_id, inference] : sct.inferences) {
        auto e_it = sct.entries.find(species_id);
        const Species* structure = (e_it != sct.entries.end()) ? &e_it->second.structure : nullptr;

        StructuralInferenceSpeciesReport rec;
        rec.species = inference.species_id;
        rec.name = inference.name;
        if (structure != nullptr) {
            rec.molecules = structure->get_molecule_names();
            for (const auto& mol : structure->molecules) {
                for (const auto& comp : mol.components) {
                    if (comp.name == "__sp" || comp.name.rfind("__link", 0) == 0) {
                        continue;
                    }
                    if (!contains_str(rec.sites, comp.name)) {
                        rec.sites.push_back(comp.name);
                    }
                    if (!comp.active_state.empty()) {
                        rec.states.insert_or_assign(comp.name, comp.active_state);
                    }
                }
            }
            for (const auto& bond : structure->bonds) {
                if (bond.first.find("__link") == std::string::npos &&
                    bond.second.find("__link") == std::string::npos) {
                    rec.bonds.push_back(bond);
                }
            }
        }
        rec.confidence = inference.confidence;
        rec.reason = inference.reason;
        rec.alternatives = inference.alternatives;

        report.species.insert_or_assign(species_id, std::move(rec));
        report.summary.confidence[inference.confidence] += 1;
        if (!inference.alternatives.empty()) {
            report.summary.uncertain_species.push_back(species_id);
        }
        if (inference.confidence != "elemental") {
            ++structural;
        }
    }
    const int total = static_cast<int>(report.species.size());
    report.summary.species_total = total;
    report.summary.structural_species = structural;
    report.summary.elemental_species = total - structural;
    return report;
}

std::vector<CoreSeedSpeciesEntry> get_seed_species(
    const CoreSCT& sct,
    const SBMLModel& model) {
    std::unordered_map<std::string, std::string> initial_assignments;
    for (const auto& ia : model.initial_assignments) {
        initial_assignments[ia.symbol] = ia.math;
    }
    std::set<std::string> distrib_ia_symbols = distrib_initial_assignment_symbols(model);

    std::vector<CoreSeedSpeciesEntry> result;
    for (const auto& [species_id, entry] : sct.entries) {
        const auto& item = model.species.at(species_id);
        if (model.multi_abstract_species_ids.count(species_id) > 0 &&
            item.initial_amount == 0.0 &&
            item.initial_concentration == 0.0 &&
            initial_assignments.count(species_id) == 0) {
            continue;
        }
        const std::string compartment = standardize_name(
            item.compartment.empty() ? std::string_view("Compartment")
                                     : std::string_view(item.compartment));
        const std::string volume = "__compartment_" + compartment + "__";
        const bool amount_set = item.initial_amount_set.has_value()
            ? *item.initial_amount_set
            : (item.initial_amount != 0.0);
        const bool concentration_set = item.initial_concentration_set.has_value()
            ? *item.initial_concentration_set
            : (item.initial_concentration != 0.0);

        std::string expression;
        if (distrib_ia_symbols.count(species_id) > 0) {
            expression = "0";
        } else if (auto ia_it = initial_assignments.find(species_id);
                   ia_it != initial_assignments.end()) {
            const std::string& ia_expr = ia_it->second;
            if (!item.has_only_substance_units) {
                expression = "((" + ia_expr + ") * __Avogadro__ * " + volume + ")";
            } else {
                expression = "(" + ia_expr + ")";
            }
        } else if (amount_set) {
            std::string amount_text = format_python_float(item.initial_amount);
            std::string lowered = ascii_lower(amount_text);
            if (lowered.find('e') == std::string::npos &&
                amount_text.find('.') != std::string::npos) {
                while (!amount_text.empty() && amount_text.back() == '0') {
                    amount_text.pop_back();
                }
                if (!amount_text.empty() && amount_text.back() == '.') {
                    amount_text.pop_back();
                }
            }
            expression = amount_text.empty() ? std::string("0") : std::move(amount_text);
        } else if (concentration_set) {
            expression = "(" + format_python_float(item.initial_concentration) +
                         " * __Avogadro__ * " + volume + ")";
        } else {
            expression = "0";
        }

        result.push_back(CoreSeedSpeciesEntry{
            entry.structure.copy(),
            std::move(expression),
            item.compartment,
            species_id,
        });
    }
    return result;
}

SpeciesCompositionTable to_ir_sct(const CoreSCT& sct) {
    SpeciesCompositionTable out;
    out.entries.reserve(sct.entries.size());
    for (const auto& [k, e] : sct.entries) {
        out.entries.insert_or_assign(
            k,
            SCTEntry{
                e.structure.to_string(),
                e.components,
                e.sbml_id,
                e.is_elemental,
                e.modifications,
                e.weight,
                e.bonds,
                e.inference,
            });
    }
    out.dependencies = sct.dependencies;
    out.reverse_dependencies = sct.reverse_dependencies;
    out.sorted_species = sct.sorted_species;
    out.weights = sct.weights;
    out.inferences = sct.inferences;
    return out;
}

std::vector<SeedSpeciesEntry> to_ir_seed_species(
    const std::vector<CoreSeedSpeciesEntry>& seeds) {
    std::vector<SeedSpeciesEntry> out;
    out.reserve(seeds.size());
    for (const auto& s : seeds) {
        out.push_back(SeedSpeciesEntry{
            s.species.to_string(),
            s.concentration,
            s.compartment,
            s.sbml_id,
        });
    }
    return out;
}

AtomizedSpeciesOutput atomize_species_table(
    const SBMLModel& model,
    const AtomizeSpeciesOptions& options,
    std::vector<SBMLImportWarning>* warnings_out) {
    CoreSCT sct = build_species_composition_table(
        model,
        options.use_id,
        options.use_annotations,
        options.atomize,
        &options.naming_conventions,
        warnings_out);
    disambiguate_colliding_species(sct, model, options.atomize);
    const std::vector<Molecule> molecule_types = get_molecule_types(
        sct,
        model.multi_executable ? &model.multi_molecule_types : nullptr);
    reconcile_sct(sct, molecule_types, model.multi_executable);
    const std::vector<CoreSeedSpeciesEntry> seeds = get_seed_species(sct, model);
    StructuralInferenceReport report = structural_report(sct);

    AtomizedSpeciesOutput output;
    output.molecule_types.reserve(molecule_types.size());
    for (const auto& mt : molecule_types) {
        output.molecule_types.push_back(mt.str2());
    }
    output.seed_species = to_ir_seed_species(seeds);
    output.sct = to_ir_sct(sct);
    output.structural_inference = std::move(report);
    return output;
}

} // namespace bng::atomizer
