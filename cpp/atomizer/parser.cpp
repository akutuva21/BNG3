#include "atomizer/parser.hpp"

#include <algorithm>
#include <cctype>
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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomizer/annotation.hpp"
#include "atomizer/arrays.hpp"
#include "atomizer/comp_flattener.hpp"
#include "atomizer/fast_reactions.hpp"
#include "atomizer/math_builtins.hpp"
#include "atomizer/math_expr.hpp"
#include "atomizer/mathml.hpp"
#include "atomizer/metadata.hpp"
#include "atomizer/multi.hpp"
#include "atomizer/units.hpp"
#include "atomizer/xml_dom.hpp"

namespace bng::atomizer {

namespace {

// ---------------------------------------------------------------------------
// Basic string / numeric helpers
// ---------------------------------------------------------------------------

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

std::string collapse_ws(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = false;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!in_ws && !out.empty()) {
                out.push_back(' ');
            }
            in_ws = true;
        } else {
            out.push_back(static_cast<char>(c));
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool parse_bool(const std::optional<std::string>& val, bool def) {
    if (!val.has_value()) return def;
    std::string low = ascii_lower(trim_copy(*val));
    return low == "1" || low == "true" || low == "yes";
}

double parse_declared_value(const std::optional<std::string>& val, double def = 0.0) {
    if (!val.has_value()) return def;
    std::string t = trim_copy(*val);
    if (t.empty()) return def;
    char* endptr = nullptr;
    double d = std::strtod(t.c_str(), &endptr);
    if (endptr == t.c_str() || *endptr != '\0') return def;
    return d;
}

double parse_finite_float(const std::optional<std::string>& val, double def = 0.0) {
    if (!val.has_value()) return def;
    double d = parse_declared_value(val, def);
    return std::isfinite(d) ? d : def;
}

std::optional<int> parse_opt_int(const std::optional<std::string>& val) {
    if (!val.has_value()) return std::nullopt;
    std::string t = trim_copy(*val);
    if (t.empty()) return std::nullopt;
    char* endptr = nullptr;
    long v = std::strtol(t.c_str(), &endptr, 10);
    if (endptr == t.c_str() || *endptr != '\0') return std::nullopt;
    return static_cast<int>(v);
}

std::string format_15g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.15g", v);
    return std::string(buf);
}

std::string format_g(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return std::string(buf);
}

bool is_ident_start(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

bool is_ident_cont(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

bool is_run_cont(char c) noexcept {
    return is_ident_cont(c) || c == '-';
}

std::vector<std::string> find_identifiers(std::string_view expr) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < expr.size()) {
        if (is_ident_start(expr[i]) && (i == 0 || !is_ident_cont(expr[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expr.size() && is_ident_cont(expr[i])) ++i;
            out.emplace_back(expr.substr(start, i - start));
        } else {
            ++i;
        }
    }
    return out;
}

bool contains_identifier_token(std::string_view expr, std::string_view ident) {
    if (ident.empty()) return false;
    std::size_t pos = 0;
    while ((pos = expr.find(ident, pos)) != std::string_view::npos) {
        bool left_ok = (pos == 0) || !is_ident_cont(expr[pos - 1]);
        std::size_t after = pos + ident.size();
        bool right_ok = (after == expr.size()) || !is_ident_cont(expr[after]);
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

std::string replace_identifier_token(std::string_view expr,
                                     std::string_view ident,
                                     std::string_view replacement,
                                     bool case_insensitive = false,
                                     bool skip_calls = false) {
    if (ident.empty()) return std::string(expr);
    std::string target_low = case_insensitive ? ascii_lower(ident) : std::string(ident);
    std::string out;
    out.reserve(expr.size() + 16);
    std::size_t i = 0;
    while (i < expr.size()) {
        if (is_ident_start(expr[i]) && (i == 0 || !is_ident_cont(expr[i - 1]))) {
            std::size_t start = i;
            ++i;
            while (i < expr.size() && is_ident_cont(expr[i])) ++i;
            std::string_view tok = expr.substr(start, i - start);
            bool match = case_insensitive ? (ascii_lower(tok) == target_low) : (tok == ident);
            if (match && skip_calls) {
                std::size_t j = i;
                while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) ++j;
                if (j < expr.size() && expr[j] == '(') match = false;
            }
            if (match) out.append(replacement);
            else out.append(tok);
        } else {
            out.push_back(expr[i]);
            ++i;
        }
    }
    return out;
}

bool split_top_level_args(std::string_view text, std::vector<std::string>& out) {
    out.clear();
    if (trim_copy(text).empty()) return true;
    std::size_t start = 0;
    int depth = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c == '(') ++depth;
        else if (c == ')') {
            --depth;
            if (depth < 0) return false;
        } else if (c == ',' && depth == 0) {
            std::string arg = trim_copy(text.substr(start, i - start));
            if (arg.empty()) return false;
            out.push_back(std::move(arg));
            start = i + 1;
        }
    }
    if (depth != 0) return false;
    std::string last = trim_copy(text.substr(start));
    if (last.empty()) return false;
    out.push_back(std::move(last));
    return true;
}

// ---------------------------------------------------------------------------
// Namespace-preserving XML snippet serialization (notes, annotation, mathML)
// ---------------------------------------------------------------------------

void collect_used_ns(const TiXmlElement* elem,
                     bool is_root,
                     std::set<std::string>& used_prefixes,
                     bool& uses_default_ns,
                     std::set<std::string>& root_declared_prefixes,
                     bool& root_declares_default) {
    if (!elem) return;
    std::string_view qname = raw_name(elem);
    std::string_view pfx = tag_prefix(qname);
    if (pfx.empty()) {
        uses_default_ns = true;
    } else {
        used_prefixes.insert(std::string(pfx));
    }
    for (const TiXmlAttribute* a = elem->FirstAttribute(); a != nullptr; a = a->Next()) {
        const std::string& aname = a->NameTStr();
        if (aname == "xmlns") {
            if (is_root) root_declares_default = true;
        } else if (aname.size() > 6 && aname.compare(0, 6, "xmlns:") == 0) {
            if (is_root) root_declared_prefixes.insert(aname.substr(6));
        } else {
            std::string_view apfx = tag_prefix(aname);
            if (!apfx.empty()) used_prefixes.insert(std::string(apfx));
        }
    }
    for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr; ch = ch->NextSiblingElement()) {
        collect_used_ns(ch, false, used_prefixes, uses_default_ns,
                        root_declared_prefixes, root_declares_default);
    }
}

std::string escape_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '"': out += "&quot;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::string serialize_element_with_ns(const TiXmlElement* elem, const XmlNsScope& parent_scope) {
    std::string xml = trim_copy(serialize_element(elem));
    if (xml.empty()) return xml;

    std::set<std::string> used_prefixes;
    bool uses_default_ns = false;
    std::set<std::string> root_declared;
    bool root_declares_default = false;
    collect_used_ns(elem, true, used_prefixes, uses_default_ns, root_declared, root_declares_default);

    std::string additions;
    if (uses_default_ns && !root_declares_default && !parent_scope.default_ns.empty()) {
        additions += " xmlns=\"" + escape_attr(parent_scope.default_ns) + "\"";
    }
    for (const auto& pfx : used_prefixes) {
        if (root_declared.count(pfx) > 0) continue;
        std::string uri = parent_scope.resolve_prefix(pfx);
        if (!uri.empty()) {
            additions += " xmlns:" + pfx + "=\"" + escape_attr(uri) + "\"";
        }
    }
    if (!additions.empty()) {
        std::size_t gt = xml.find('>');
        if (gt != std::string::npos) {
            std::size_t insert_pos = (gt > 0 && xml[gt - 1] == '/') ? (gt - 1) : gt;
            xml.insert(insert_pos, additions);
        }
    }
    return xml;
}

std::string raw_child_xml_with_ns(const TiXmlElement* parent,
                                  std::string_view child_local,
                                  const XmlNsScope& parent_scope) {
    if (!parent) return {};
    std::string out;
    for (const TiXmlElement* ch = parent->FirstChildElement(); ch != nullptr; ch = ch->NextSiblingElement()) {
        if (local_name(ch) != child_local) continue;
        std::string xml = serialize_element_with_ns(ch, parent_scope);
        if (!xml.empty()) {
            if (!out.empty()) out.push_back('\n');
            out += xml;
        }
    }
    return out;
}

struct ElementMetadata {
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

ElementMetadata extract_source_metadata(const TiXmlElement* elem, const XmlNsScope& elem_scope) {
    ElementMetadata m;
    if (!elem) return m;
    m.metaid = attribute_opt(elem, "metaid");
    m.sbo_term = attribute_opt(elem, "sboTerm");
    m.notes_xml = raw_child_xml_with_ns(elem, "notes", elem_scope);
    m.annotation_xml = raw_child_xml_with_ns(elem, "annotation", elem_scope);
    return m;
}

bool math_element_is_optional(std::optional<int> level, std::optional<int> version) {
    return level.has_value() && *level == 3 && version.has_value() && *version >= 2;
}

bool is_core_l3_ns(std::string_view uri) {
    std::string low = ascii_lower(uri);
    std::string_view sv(low);
    if (sv.rfind("https://", 0) == 0) sv.remove_prefix(8);
    else if (sv.rfind("http://", 0) == 0) sv.remove_prefix(7);
    else return false;
    constexpr std::string_view kPrefix = "www.sbml.org/sbml/level3/version";
    if (sv.rfind(kPrefix, 0) != 0) return false;
    sv.remove_prefix(kPrefix.size());
    std::size_t slash = sv.find('/');
    if (slash == std::string_view::npos || slash == 0) return false;
    for (std::size_t i = 0; i < slash; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(sv[i]))) return false;
    }
    return sv.substr(slash) == "/core";
}

std::optional<std::string> match_l3_pkg_uri(std::string_view uri) {
    std::string low = ascii_lower(uri);
    std::string_view sv(low);
    if (sv.rfind("https://", 0) == 0) sv.remove_prefix(8);
    else if (sv.rfind("http://", 0) == 0) sv.remove_prefix(7);
    else return std::nullopt;
    constexpr std::string_view kPrefix = "www.sbml.org/sbml/level3/version";
    if (sv.rfind(kPrefix, 0) != 0) return std::nullopt;
    sv.remove_prefix(kPrefix.size());
    std::size_t s1 = sv.find('/');
    if (s1 == std::string_view::npos || s1 == 0) return std::nullopt;
    for (std::size_t i = 0; i < s1; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(sv[i]))) return std::nullopt;
    }
    sv.remove_prefix(s1 + 1);
    std::size_t s2 = sv.find('/');
    if (s2 == std::string_view::npos || s2 == 0) return std::nullopt;
    std::string_view pkg = sv.substr(0, s2);
    if (!std::isalpha(static_cast<unsigned char>(pkg[0]))) return std::nullopt;
    for (unsigned char c : pkg) {
        if (!std::isalnum(c) && c != '_') return std::nullopt;
    }
    sv.remove_prefix(s2 + 1);
    if (sv.rfind("version", 0) != 0 || sv.size() <= 7) return std::nullopt;
    for (std::size_t i = 7; i < sv.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(sv[i]))) return std::nullopt;
    }
    return std::string(pkg);
}

std::optional<std::string> match_symbol_pkg_uri(std::string_view uri) {
    std::string low = ascii_lower(uri);
    std::string_view sv(low);
    if (sv.rfind("https://", 0) == 0) sv.remove_prefix(8);
    else if (sv.rfind("http://", 0) == 0) sv.remove_prefix(7);
    else return std::nullopt;
    constexpr std::string_view kPrefix = "www.sbml.org/sbml/symbols/";
    if (sv.rfind(kPrefix, 0) != 0) return std::nullopt;
    sv.remove_prefix(kPrefix.size());
    std::size_t s1 = sv.find('/');
    if (s1 == std::string_view::npos || s1 == 0 || s1 + 1 >= sv.size()) return std::nullopt;
    std::string_view pkg = sv.substr(0, s1);
    if (!std::isalpha(static_cast<unsigned char>(pkg[0]))) return std::nullopt;
    for (unsigned char c : pkg) {
        if (!std::isalnum(c) && c != '_') return std::nullopt;
    }
    std::string_view tail = sv.substr(s1 + 1);
    if (tail.find('/') != std::string_view::npos) return std::nullopt;
    return std::string(pkg);
}

// ---------------------------------------------------------------------------
// Alias resolution & formula identifier normalization
// ---------------------------------------------------------------------------

void register_alias(std::unordered_map<std::string, std::string>& aliases,
                    std::string_view alias_raw,
                    const std::string& canonical_id) {
    std::string direct = trim_copy(alias_raw);
    if (direct.empty()) return;
    std::string collapsed = collapse_ws(direct);
    std::string std_name = standardize_name(direct);
    std::vector<std::string> candidates = {direct, collapsed, std_name};
    std::unordered_set<std::string> seen;
    for (const auto& c : candidates) {
        std::string key = trim_copy(c);
        if (key.empty() || !seen.insert(key).second) continue;
        auto it = aliases.find(key);
        if (it == aliases.end() || it->second == canonical_id) {
            aliases[key] = canonical_id;
        }
    }
}

void reassert_raw_id_aliases(std::unordered_map<std::string, std::string>& aliases,
                             const OrderedMap<std::string, std::string>& raw_ids) {
    std::unordered_set<std::string> claimed;
    for (const auto& [raw_id, _] : raw_ids) {
        claimed.insert(raw_id);
    }
    for (const auto& [raw_id, canonical] : raw_ids) {
        aliases[raw_id] = canonical;
        std::string norm = standardize_name(raw_id);
        if (claimed.find(norm) == claimed.end()) {
            aliases[norm] = canonical;
        }
    }
}

std::string normalize_formula_identifiers(
    std::string_view formula,
    const std::unordered_map<std::string, std::string>* map1 = nullptr,
    const std::unordered_map<std::string, std::string>* map2 = nullptr) {
    std::string normalized(formula);
    if (normalized.empty()) return normalized;

    std::unordered_map<std::string, std::string> mapping;
    std::unordered_set<std::string> claimed;

    std::unordered_set<std::string> present_all;
    for (std::size_t i = 0; i < normalized.size();) {
        if (is_ident_start(normalized[i])) {
            std::size_t start = i;
            std::size_t end_tok = i + 1;
            while (end_tok < normalized.size() && is_ident_cont(normalized[end_tok])) ++end_tok;
            if (start == 0 || !is_ident_cont(normalized[start - 1])) {
                present_all.emplace(normalized.substr(start, end_tok - start));
            }
            std::size_t end_run = end_tok;
            while (end_run < normalized.size() && is_run_cont(normalized[end_run])) ++end_run;
            if (start == 0 || !is_run_cont(normalized[start - 1])) {
                present_all.emplace(normalized.substr(start, end_run - start));
            }
            i = end_tok;
        } else {
            ++i;
        }
    }

    const std::unordered_map<std::string, std::string>* maps[2] = {map1, map2};
    for (const auto* aliases : maps) {
        if (!aliases || aliases->empty()) continue;
        if (aliases->size() > present_all.size() * 2) {
            for (const auto& token : present_all) {
                if (claimed.count(token) > 0) continue;
                auto it = aliases->find(token);
                if (it == aliases->end()) continue;
                std::string canonical = trim_copy(it->second);
                if (!canonical.empty()) {
                    claimed.insert(token);
                    if (token != canonical) mapping[token] = canonical;
                }
            }
        } else {
            for (const auto& [raw_alias, raw_canon] : *aliases) {
                std::string alias = trim_copy(raw_alias);
                std::string canonical = trim_copy(raw_canon);
                if (!alias.empty() && !canonical.empty() && claimed.count(alias) == 0) {
                    claimed.insert(alias);
                    if (alias != canonical) mapping[alias] = canonical;
                }
            }
        }
    }

    if (!mapping.empty()) {
        std::vector<std::string> keys;
        keys.reserve(mapping.size());
        for (const auto& [k, _] : mapping) keys.push_back(k);
        std::sort(keys.begin(), keys.end(),
                  [](const std::string& a, const std::string& b) {
                      return a.size() > b.size();
                  });

        std::string out;
        out.reserve(normalized.size());
        std::size_t pos = 0;
        while (pos < normalized.size()) {
            bool matched = false;
            if (pos == 0 || !is_ident_cont(normalized[pos - 1])) {
                for (const auto& k : keys) {
                    if (pos + k.size() <= normalized.size() &&
                        normalized.compare(pos, k.size(), k) == 0) {
                        std::size_t after = pos + k.size();
                        if (after == normalized.size() || !is_ident_cont(normalized[after])) {
                            std::size_t j = after;
                            while (j < normalized.size() &&
                                   std::isspace(static_cast<unsigned char>(normalized[j]))) {
                                ++j;
                            }
                            if (j >= normalized.size() || normalized[j] != '(') {
                                out += mapping.at(k);
                                pos = after;
                                matched = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (!matched) {
                out.push_back(normalized[pos]);
                ++pos;
            }
        }
        normalized = std::move(out);
    }

    // Restore __sbml_time_csymbol__ -> time
    std::string needle(TIME_CSYMBOL_TOKEN);
    std::size_t pos = 0;
    while ((pos = normalized.find(needle, pos)) != std::string::npos) {
        normalized.replace(pos, needle.size(), "time");
        pos += 4;
    }
    return normalized;
}

// ---------------------------------------------------------------------------
// Core XML entity parsers
// ---------------------------------------------------------------------------

OrderedMap<std::string, SBMLCompartment> parse_xml_compartments(
    const TiXmlElement* model, const XmlNsScope& model_scope) {
    OrderedMap<std::string, SBMLCompartment> result;
    const TiXmlElement* parent = first_child(model, "listOfCompartments");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item : children(parent, "compartment")) {
        std::string item_id = attribute(item, "id");
        if (item_id.empty()) continue;
        XmlNsScope item_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, item_scope);

        SBMLCompartment c;
        c.id = item_id;
        std::string name_val = attribute(item, "name");
        c.name = name_val.empty() ? item_id : name_val;
        c.spatial_dimensions = parse_declared_value(attribute_opt(item, "spatialDimensions"), 3.0);
        auto size_opt = attribute_opt(item, "size");
        auto vol_opt = attribute_opt(item, "volume");
        c.size = parse_declared_value(size_opt.has_value() ? size_opt : vol_opt, 1.0);
        c.units = attribute(item, "units");
        c.constant = parse_bool(attribute_opt(item, "constant"), true);
        std::string out_val = attribute(item, "outside");
        c.outside = out_val.empty() ? std::nullopt : std::optional<std::string>(out_val);
        c.compartment_type = attribute_opt(item, "compartmentType");
        c.is_type = parse_bool(attribute_opt(item, "isType"), false);
        c.size_set = size_opt.has_value() || vol_opt.has_value();
        c.metaid = std::move(meta.metaid);
        c.sbo_term = std::move(meta.sbo_term);
        c.notes_xml = std::move(meta.notes_xml);
        c.annotation_xml = std::move(meta.annotation_xml);
        result.insert_or_assign(item_id, std::move(c));
    }
    return result;
}

OrderedMap<std::string, SBMLSpecies> parse_xml_species(
    const TiXmlElement* model, const XmlNsScope& model_scope) {
    OrderedMap<std::string, SBMLSpecies> result;
    const TiXmlElement* parent = first_child(model, "listOfSpecies");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item : children(parent, "species")) {
        std::string item_id = attribute(item, "id");
        if (item_id.empty()) continue;
        XmlNsScope item_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, item_scope);

        SBMLSpecies s;
        s.id = item_id;
        std::string name_val = attribute(item, "name");
        s.name = name_val.empty() ? item_id : name_val;
        s.compartment = attribute(item, "compartment");
        auto ic_opt = attribute_opt(item, "initialConcentration");
        auto ia_opt = attribute_opt(item, "initialAmount");
        s.initial_concentration = parse_declared_value(ic_opt, 0.0);
        s.initial_amount = parse_declared_value(ia_opt, 0.0);
        s.substance_units = attribute(item, "substanceUnits");
        s.has_only_substance_units = parse_bool(attribute_opt(item, "hasOnlySubstanceUnits"), false);
        s.boundary_condition = parse_bool(attribute_opt(item, "boundaryCondition"), false);
        s.constant = parse_bool(attribute_opt(item, "constant"), false);
        s.annotations = parse_xml_annotations(item);
        s.initial_amount_set = ia_opt.has_value();
        s.initial_concentration_set = ic_opt.has_value();
        s.conversion_factor = attribute_opt(item, "conversionFactor");
        auto chg_opt = attribute_opt(item, "charge");
        if (chg_opt.has_value()) {
            s.charge = parse_finite_float(chg_opt, 0.0);
        }
        s.species_type = attribute_opt(item, "speciesType");
        s.metaid = std::move(meta.metaid);
        s.sbo_term = std::move(meta.sbo_term);
        s.notes_xml = std::move(meta.notes_xml);
        s.annotation_xml = std::move(meta.annotation_xml);
        result.insert_or_assign(item_id, std::move(s));
    }
    return result;
}

OrderedMap<std::string, SBMLParameter> parse_xml_parameters(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    std::vector<SBMLImportWarning>& warnings,
    std::unordered_map<std::string, std::string>& aliases) {
    OrderedMap<std::string, SBMLParameter> result;
    OrderedMap<std::string, std::string> raw_parameter_ids;
    const TiXmlElement* parent = first_child(model, "listOfParameters");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item : children(parent, "parameter")) {
        std::string raw_id = attribute(item, "id");
        if (raw_id.empty()) continue;
        XmlNsScope item_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, item_scope);

        std::string item_id = standardize_name(raw_id);
        auto raw_value = attribute_opt(item, "value");
        double declared_val = parse_declared_value(raw_value, 0.0);

        SBMLParameter p;
        p.id = item_id;
        std::string name_val = attribute(item, "name");
        p.name = name_val.empty() ? item_id : name_val;
        p.value = declared_val;
        p.units = attribute(item, "units");
        p.constant = parse_bool(attribute_opt(item, "constant"), true);
        p.value_set = raw_value.has_value();
        p.scope = "global";
        p.metaid = std::move(meta.metaid);
        p.sbo_term = std::move(meta.sbo_term);
        p.notes_xml = std::move(meta.notes_xml);
        p.annotation_xml = std::move(meta.annotation_xml);

        auto existing_it = result.find(item_id);
        if (existing_it != result.end()) {
            const SBMLParameter& existing = existing_it->second;
            bool values_match = (existing.value == p.value) ||
                                (std::isnan(existing.value) && std::isnan(p.value)) ||
                                (std::isfinite(existing.value) && std::isfinite(p.value) &&
                                 std::abs(existing.value - p.value) <= 1e-12);
            if (values_match) {
                register_alias(aliases, p.name, existing.id);
                continue;
            }
            int suffix = 2;
            std::string remapped = item_id + "_" + std::to_string(suffix);
            while (result.contains(remapped)) {
                ++suffix;
                remapped = item_id + "_" + std::to_string(suffix);
            }
            p.id = remapped;
            warnings.push_back(SBMLImportWarning{
                "duplicateParameter",
                "Duplicate parameter id \"" + item_id + "\" remapped to \"" + remapped + "\"",
                1,
                "approximated",
            });
        }

        std::string pid = p.id;
        result.insert_or_assign(pid, p);
        if (!raw_parameter_ids.contains(raw_id)) {
            raw_parameter_ids.insert_or_assign(raw_id, pid);
        }
        register_alias(aliases, raw_id, pid);
        register_alias(aliases, pid, pid);
        register_alias(aliases, p.name, pid);
    }
    reassert_raw_id_aliases(aliases, raw_parameter_ids);
    return result;
}

SBMLSpeciesReference parse_xml_reference(
    const TiXmlElement* item,
    const std::unordered_map<std::string, std::string>& parameter_aliases) {
    SBMLSpeciesReference ref;
    ref.species = attribute(item, "species");
    auto stoich_opt = attribute_opt(item, "stoichiometry");
    ref.stoichiometry_set = stoich_opt.has_value();
    ref.stoichiometry = ref.stoichiometry_set ? parse_declared_value(stoich_opt, 1.0) : 1.0;
    double denom = parse_finite_float(attribute_opt(item, "denominator"), 0.0);
    if (denom != 0.0 && denom != 1.0) {
        ref.stoichiometry /= denom;
    }
    ref.constant = parse_bool(attribute_opt(item, "constant"), true);
    const TiXmlElement* smath_elem = first_child(item, "stoichiometryMath");
    ref.stoichiometry_math = normalize_formula_identifiers(
        extract_xml_math(smath_elem), &parameter_aliases);
    ref.id = attribute_opt(item, "id");
    ref.variable_stoichiometry = (!ref.constant) || (!ref.stoichiometry_math.empty());
    ref.compartment_reference = attribute_opt(item, "compartmentReference");

    if (const TiXmlElement* map_parent = first_child(item, "listOfSpeciesTypeComponentMapsInProduct")) {
        for (const TiXmlElement* m : children(map_parent, "speciesTypeComponentMapInProduct")) {
            SBMLMultiComponentMap mc;
            mc.reactant = attribute(m, "reactant");
            mc.reactant_component = attribute(m, "reactantComponent");
            mc.product_component = attribute(m, "productComponent");
            mc.id = attribute_opt(m, "id");
            mc.name = attribute(m, "name");
            ref.multi_component_maps.push_back(std::move(mc));
        }
    }
    return ref;
}

std::optional<SBMLKineticLaw> parse_xml_kinetic_law(
    const TiXmlElement* item,
    const XmlNsScope& rxn_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    const std::unordered_set<std::string>& protected_entity_ids,
    const std::unordered_set<std::string>& non_param_protected_ids) {
    if (!item) return std::nullopt;
    XmlNsScope kl_scope = rxn_scope.push_element(item);
    std::string math = extract_xml_math(item);

    std::vector<SBMLParameter> local_parameters;
    std::unordered_map<std::string, std::string> local_aliases;
    const TiXmlElement* local_parent = first_child(item, "listOfLocalParameters");
    if (!local_parent) local_parent = first_child(item, "listOfParameters");

    if (local_parent) {
        XmlNsScope lp_scope = kl_scope.push_element(local_parent);
        OrderedMap<std::string, std::string> raw_local_ids;
        std::vector<const TiXmlElement*> local_items;
        for (const TiXmlElement* ch = local_parent->FirstChildElement(); ch != nullptr;
             ch = ch->NextSiblingElement()) {
            std::string_view ln = local_name(ch);
            if (ln == "localParameter" || ln == "parameter") {
                local_items.push_back(ch);
            }
        }
        for (std::size_t idx = 0; idx < local_items.size(); ++idx) {
            const TiXmlElement* local = local_items[idx];
            std::string raw_local_id = attribute(local, "id");
            if (raw_local_id.empty()) continue;
            XmlNsScope l_scope = lp_scope.push_element(local);
            ElementMetadata meta = extract_source_metadata(local, l_scope);

            std::string local_id = standardize_name(raw_local_id);
            if (local_aliases.find(local_id) != local_aliases.end()) {
                local_id = local_id + "_" + std::to_string(idx + 1);
            }
            SBMLParameter lp;
            lp.id = local_id;
            std::string name_val = attribute(local, "name");
            lp.name = name_val.empty() ? local_id : name_val;
            lp.value = parse_declared_value(attribute_opt(local, "value"), 0.0);
            lp.units = attribute(local, "units");
            lp.constant = true;
            lp.value_set = false;
            lp.scope = "local";
            lp.metaid = std::move(meta.metaid);
            lp.sbo_term = std::move(meta.sbo_term);
            lp.notes_xml = std::move(meta.notes_xml);
            lp.annotation_xml = std::move(meta.annotation_xml);
            local_parameters.push_back(lp);

            register_alias(local_aliases, raw_local_id, lp.id);
            register_alias(local_aliases, lp.id, lp.id);
            register_alias(local_aliases, lp.name, lp.id);
            if (!raw_local_ids.contains(raw_local_id)) {
                raw_local_ids.insert_or_assign(raw_local_id, lp.id);
            }
        }
        reassert_raw_id_aliases(local_aliases, raw_local_ids);
        bool has_mathml = first_child(item, "math") != nullptr;
        const auto& ids_to_protect = has_mathml ? protected_entity_ids : non_param_protected_ids;
        if (!ids_to_protect.empty()) {
            std::unordered_set<std::string> own_local_ids;
            for (const auto& [rk, rv] : raw_local_ids) {
                own_local_ids.insert(rk);
                own_local_ids.insert(rv);
            }
            for (const auto& sym_id : ids_to_protect) {
                for (const auto& alias : {sym_id, standardize_name(sym_id)}) {
                    if (own_local_ids.find(alias) == own_local_ids.end()) {
                        local_aliases.erase(alias);
                    }
                }
            }
        }
    }

    const TiXmlElement* math_elem = first_child(item, "math");
    SBMLKineticLaw kl;
    kl.math = normalize_formula_identifiers(math, &local_aliases, &parameter_aliases);
    kl.math_ml = math_elem ? serialize_element_with_ns(math_elem, kl_scope) : std::string{};
    kl.local_parameters = std::move(local_parameters);
    return kl;
}

OrderedMap<std::string, SBMLReaction> parse_xml_reactions(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    std::vector<SBMLImportWarning>& warnings,
    const std::unordered_set<std::string>& protected_entity_ids,
    const std::unordered_set<std::string>& non_param_protected_ids) {
    OrderedMap<std::string, SBMLReaction> result;
    const TiXmlElement* reaction_parent = first_child(model, "listOfReactions");
    if (!reaction_parent) return result;
    XmlNsScope list_scope = model_scope.push_element(reaction_parent);

    std::vector<std::string> missing_kinetic_law;
    for (const TiXmlElement* item = reaction_parent->FirstChildElement(); item != nullptr;
         item = item->NextSiblingElement()) {
        std::string_view tag = local_name(item);
        if (tag != "reaction" && tag != "intraSpeciesReaction") continue;
        std::string item_id = attribute(item, "id");
        if (item_id.empty()) continue;

        XmlNsScope rxn_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, rxn_scope);

        SBMLReaction rxn;
        rxn.id = item_id;
        std::string name_val = attribute(item, "name");
        rxn.name = name_val.empty() ? item_id : name_val;
        rxn.reversible = parse_bool(attribute_opt(item, "reversible"), false);
        rxn.fast = parse_bool(attribute_opt(item, "fast"), false);

        if (const TiXmlElement* r_parent = first_child(item, "listOfReactants")) {
            for (const TiXmlElement* ref : children(r_parent, "speciesReference")) {
                rxn.reactants.push_back(parse_xml_reference(ref, parameter_aliases));
            }
        }
        if (const TiXmlElement* p_parent = first_child(item, "listOfProducts")) {
            for (const TiXmlElement* ref : children(p_parent, "speciesReference")) {
                rxn.products.push_back(parse_xml_reference(ref, parameter_aliases));
            }
        }
        if (const TiXmlElement* m_parent = first_child(item, "listOfModifiers")) {
            for (const TiXmlElement* ref : children(m_parent, "modifierSpeciesReference")) {
                rxn.modifiers.push_back(attribute(ref, "species"));
            }
        }
        rxn.kinetic_law = parse_xml_kinetic_law(
            first_child(item, "kineticLaw"), rxn_scope, parameter_aliases,
            protected_entity_ids, non_param_protected_ids);
        if (!rxn.kinetic_law.has_value() || trim_copy(rxn.kinetic_law->math).empty()) {
            missing_kinetic_law.push_back(item_id);
        }
        auto comp_opt = attribute_opt(item, "compartment");
        rxn.compartment = (comp_opt.has_value() && !comp_opt->empty()) ? comp_opt : std::nullopt;
        rxn.conversion_factor = attribute_opt(item, "conversionFactor");
        rxn.multi_intra_species = (tag == "intraSpeciesReaction");
        rxn.metaid = std::move(meta.metaid);
        rxn.sbo_term = std::move(meta.sbo_term);
        rxn.notes_xml = std::move(meta.notes_xml);
        rxn.annotation_xml = std::move(meta.annotation_xml);
        result.insert_or_assign(item_id, std::move(rxn));
    }

    if (!missing_kinetic_law.empty()) {
        std::string listed;
        std::size_t lim = std::min<std::size_t>(5, missing_kinetic_law.size());
        for (std::size_t i = 0; i < lim; ++i) {
            if (i > 0) listed += ", ";
            listed += missing_kinetic_law[i];
        }
        if (missing_kinetic_law.size() > 5) listed += ", ...";
        warnings.push_back(SBMLImportWarning{
            "missingMath",
            std::to_string(missing_kinetic_law.size()) +
                " reaction(s) have no MathML kinetic law (" + listed +
                "); the source document is valid SBML, but SBML Level 3 Version 2 Core "
                "Sec. 4.11.1 leaves the rate of such a reaction undefined and states "
                "that a simulator's choice is not standardized, so each is emitted with "
                "rate 0 (the 'effective rate is zero' reading) and the model is not "
                "claimed to be supported.",
            static_cast<int>(missing_kinetic_law.size()),
            "dropped",
        });
    }
    return result;
}

bool has_empty_boolean_identity_apply(const TiXmlElement* math_elem) {
    if (!math_elem) return false;
    bool found = false;
    std::function<void(const TiXmlElement*)> walk = [&](const TiXmlElement* el) {
        if (!el || found) return;
        if (local_name(el) == "apply") {
            auto ch = children(el);
            if (ch.size() == 1) {
                std::string_view op = local_name(ch[0]);
                if (op == "and" || op == "or") {
                    found = true;
                    return;
                }
            }
        }
        for (const TiXmlElement* c = el->FirstChildElement(); c != nullptr; c = c->NextSiblingElement()) {
            walk(c);
        }
    };
    walk(math_elem);
    return found;
}

std::vector<SBMLRule> parse_xml_rules(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    std::vector<SBMLImportWarning>& warnings,
    std::optional<int> level,
    std::optional<int> version) {
    std::vector<SBMLRule> result;
    const TiXmlElement* parent = first_child(model, "listOfRules");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item = parent->FirstChildElement(); item != nullptr;
         item = item->NextSiblingElement()) {
        std::string_view ln = local_name(item);
        std::string kind;
        if (ln == "assignmentRule") kind = "assignment";
        else if (ln == "rateRule") kind = "rate";
        else if (ln == "algebraicRule") kind = "algebraic";
        else continue;

        XmlNsScope item_scope = list_scope.push_element(item);
        std::string math = normalize_formula_identifiers(
            extract_xml_math(item), &parameter_aliases);
        const TiXmlElement* math_elem = first_child(item, "math");
        bool empty_bool = has_empty_boolean_identity_apply(math_elem);

        if (trim_copy(math).empty()) {
            auto var_opt = attribute_opt(item, "variable");
            std::string target = var_opt.has_value() ? (" for \"" + *var_opt + "\"") : std::string{};
            if (math_element_is_optional(level, version)) {
                warnings.push_back(SBMLImportWarning{
                    "missingMath",
                    kind + " rule" + target +
                        " has no MathML expression; SBML Level 3 Version 2 Core Sec. 4.9.1 "
                        "defines a rule without a math element as leaving the model unchanged, "
                        "so the rule is not emitted and the source dynamics are preserved.",
                    1,
                    "info",
                });
            } else {
                warnings.push_back(SBMLImportWarning{
                    "invalidSource",
                    kind + " rule" + target +
                        " has no MathML expression; the math element is required in SBML "
                        "Level 2 and Level 3 Version 1, so this source document does not "
                        "conform to the SBML specification and the rule was not emitted.",
                    1,
                    "dropped",
                });
            }
            continue;
        }

        ElementMetadata meta = extract_source_metadata(item, item_scope);
        SBMLRule rule;
        rule.type = std::move(kind);
        rule.variable = attribute_opt(item, "variable");
        rule.math = std::move(math);
        rule.math_from_empty_boolean = empty_bool;
        rule.metaid = std::move(meta.metaid);
        rule.sbo_term = std::move(meta.sbo_term);
        rule.notes_xml = std::move(meta.notes_xml);
        rule.annotation_xml = std::move(meta.annotation_xml);
        result.push_back(std::move(rule));
    }
    return result;
}

bool function_is_called(const TiXmlElement* model,
                        const std::string& function_id,
                        const TiXmlElement* definition) {
    if (function_id.empty()) return false;
    bool found = false;
    std::function<void(const TiXmlElement*, bool)> walk =
        [&](const TiXmlElement* el, bool inside_def) {
            if (!el || found) return;
            bool now_inside = inside_def || (el == definition);
            if (!now_inside && local_name(el) == "ci") {
                if (trim_copy(text_content(el)) == function_id) {
                    found = true;
                    return;
                }
            }
            for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                 ch = ch->NextSiblingElement()) {
                walk(ch, now_inside);
            }
        };
    walk(model, false);
    return found;
}

OrderedMap<std::string, SBMLFunctionDefinition> parse_xml_functions(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    std::vector<SBMLImportWarning>& warnings,
    std::optional<int> level,
    std::optional<int> version) {
    OrderedMap<std::string, SBMLFunctionDefinition> result;
    const TiXmlElement* parent = first_child(model, "listOfFunctionDefinitions");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item : children(parent, "functionDefinition")) {
        std::string item_id = attribute(item, "id");
        if (item_id.empty()) continue;
        XmlNsScope item_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, item_scope);

        const TiXmlElement* math_elem = first_child(item, "math");
        const TiXmlElement* lambda_elem = math_elem ? first_child(math_elem, "lambda") : nullptr;

        std::vector<std::string> arguments;
        const TiXmlElement* body = math_elem;
        if (lambda_elem) {
            for (const TiXmlElement* bvar : children(lambda_elem, "bvar")) {
                const TiXmlElement* arg_node = bvar->FirstChildElement();
                std::string name = arg_node ? mathml_to_formula(arg_node) : std::string{};
                if (!name.empty()) arguments.push_back(std::move(name));
            }
            const TiXmlElement* last_body = nullptr;
            for (const TiXmlElement* ch = lambda_elem->FirstChildElement(); ch != nullptr;
                 ch = ch->NextSiblingElement()) {
                if (local_name(ch) != "bvar") last_body = ch;
            }
            body = last_body;
        }

        std::unordered_set<std::string> bound;
        for (const auto& a : arguments) {
            bound.insert(a);
            bound.insert(standardize_name(a));
        }
        std::unordered_map<std::string, std::string> fn_aliases;
        for (const auto& [al, can] : parameter_aliases) {
            if (bound.find(al) == bound.end()) {
                fn_aliases.emplace(al, can);
            }
        }

        std::string math = normalize_formula_identifiers(
            mathml_to_formula(body), &fn_aliases);
        if (trim_copy(math).empty()) {
            bool called = function_is_called(model, item_id, item);
            if (math_element_is_optional(level, version)) {
                if (called) {
                    warnings.push_back(SBMLImportWarning{
                        "missingMath",
                        "Function definition \"" + item_id +
                            "\" has no MathML expression; SBML Level 3 Version 2 Core Sec. 4.3.4 "
                            "states that a call to a function with no math content is "
                            "mathematically meaningless, so the call site is emitted as the "
                            "constant zero function.",
                        1,
                        "approximated",
                    });
                } else {
                    warnings.push_back(SBMLImportWarning{
                        "missingMath",
                        "Function definition \"" + item_id +
                            "\" has no MathML expression; SBML Level 3 Version 2 Core Sec. 4.3.2 "
                            "gives it no mathematical meaning and the model never calls it, so "
                            "the definition is not emitted and the source dynamics are preserved.",
                        1,
                        "info",
                    });
                }
            } else {
                warnings.push_back(SBMLImportWarning{
                    "invalidSource",
                    "Function definition \"" + item_id +
                        "\" has no MathML expression; the math element is required in SBML "
                        "Level 2 and Level 3 Version 1, so this source document does not conform "
                        "to the SBML specification and the definition was emitted as the "
                        "constant zero function.",
                    1,
                    "dropped",
                });
            }
            math = (!called && math_element_is_optional(level, version)) ? "" : "0";
        }

        SBMLFunctionDefinition fn;
        fn.id = item_id;
        std::string name_val = attribute(item, "name");
        fn.name = name_val.empty() ? item_id : name_val;
        fn.math = std::move(math);
        fn.arguments = std::move(arguments);
        fn.metaid = std::move(meta.metaid);
        fn.sbo_term = std::move(meta.sbo_term);
        fn.notes_xml = std::move(meta.notes_xml);
        fn.annotation_xml = std::move(meta.annotation_xml);
        result.insert_or_assign(item_id, std::move(fn));
    }
    return result;
}

std::vector<SBMLEvent> parse_xml_events(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    std::optional<int> level,
    std::optional<int> version) {
    std::vector<SBMLEvent> result;
    const TiXmlElement* parent = first_child(model, "listOfEvents");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    std::size_t index = 0;
    for (const TiXmlElement* item : children(parent, "event")) {
        ++index;
        XmlNsScope item_scope = list_scope.push_element(item);
        ElementMetadata meta = extract_source_metadata(item, item_scope);

        std::string fallback_id = "event_" + std::to_string(index);
        std::string ev_id = attribute(item, "id");
        if (ev_id.empty()) ev_id = fallback_id;
        std::string ev_name = attribute(item, "name");
        if (ev_name.empty()) ev_name = ev_id;

        const TiXmlElement* trigger = first_child(item, "trigger");
        const TiXmlElement* priority = first_child(item, "priority");
        const TiXmlElement* delay = first_child(item, "delay");

        std::vector<SBMLEventAssignment> assignments;
        if (const TiXmlElement* ea_parent = first_child(item, "listOfEventAssignments")) {
            for (const TiXmlElement* ea : children(ea_parent, "eventAssignment")) {
                std::string ea_math = extract_xml_math(ea);
                if (ea_math.empty() && math_element_is_optional(level, version)) {
                    continue;
                }
                assignments.push_back(SBMLEventAssignment{
                    attribute(ea, "variable"),
                    normalize_formula_identifiers(ea_math, &parameter_aliases),
                });
            }
        }

        std::string delay_str = normalize_formula_identifiers(
            extract_xml_math(delay), &parameter_aliases);
        std::string prio_str = normalize_formula_identifiers(
            extract_xml_math(priority), &parameter_aliases);

        SBMLEvent ev;
        ev.id = std::move(ev_id);
        ev.name = std::move(ev_name);
        ev.trigger = complement_negated_comparison(
            normalize_formula_identifiers(extract_xml_math(trigger), &parameter_aliases));
        ev.delay = delay_str.empty() ? std::nullopt : std::optional<std::string>(std::move(delay_str));
        ev.use_values_from_trigger_time = parse_bool(
            attribute_opt(item, "useValuesFromTriggerTime"), true);
        ev.assignments = std::move(assignments);
        ev.trigger_initial_value = trigger
            ? std::optional<bool>(parse_bool(attribute_opt(trigger, "initialValue"), true))
            : std::nullopt;
        ev.trigger_persistent = trigger
            ? std::optional<bool>(parse_bool(attribute_opt(trigger, "persistent"), true))
            : std::nullopt;
        ev.priority = prio_str.empty() ? std::nullopt : std::optional<std::string>(std::move(prio_str));
        ev.metaid = std::move(meta.metaid);
        ev.sbo_term = std::move(meta.sbo_term);
        ev.notes_xml = std::move(meta.notes_xml);
        ev.annotation_xml = std::move(meta.annotation_xml);
        result.push_back(std::move(ev));
    }
    return result;
}

std::vector<SBMLInitialAssignment> parse_xml_initial_assignments(
    const TiXmlElement* model,
    const XmlNsScope& model_scope,
    const std::unordered_map<std::string, std::string>& parameter_aliases,
    std::vector<SBMLImportWarning>& warnings,
    std::optional<int> level,
    std::optional<int> version) {
    std::vector<SBMLInitialAssignment> result;
    const TiXmlElement* parent = first_child(model, "listOfInitialAssignments");
    if (!parent) return result;
    XmlNsScope list_scope = model_scope.push_element(parent);

    for (const TiXmlElement* item : children(parent, "initialAssignment")) {
        auto symbol_opt = attribute_opt(item, "symbol");
        if (!symbol_opt.has_value()) continue;
        XmlNsScope item_scope = list_scope.push_element(item);
        std::string math = normalize_formula_identifiers(
            extract_xml_math(item), &parameter_aliases);

        if (trim_copy(math).empty()) {
            if (math_element_is_optional(level, version)) {
                warnings.push_back(SBMLImportWarning{
                    "missingMath",
                    "Initial assignment \"" + *symbol_opt +
                        "\" has no MathML expression; SBML Level 3 Version 2 Core Sec. 4.8.3 "
                        "defines an initial assignment without a math element as leaving the "
                        "model unchanged, so the assignment is not emitted and the source "
                        "dynamics are preserved.",
                    1,
                    "info",
                });
            } else {
                warnings.push_back(SBMLImportWarning{
                    "invalidSource",
                    "Initial assignment \"" + *symbol_opt +
                        "\" has no MathML expression; the math element is required in SBML "
                        "Level 2 and Level 3 Version 1, so this source document does not "
                        "conform to the SBML specification and the assignment was not emitted.",
                    1,
                    "dropped",
                });
            }
            continue;
        }

        ElementMetadata meta = extract_source_metadata(item, item_scope);
        SBMLInitialAssignment ia;
        ia.symbol = *symbol_opt;
        ia.math = std::move(math);
        ia.metaid = std::move(meta.metaid);
        ia.sbo_term = std::move(meta.sbo_term);
        ia.notes_xml = std::move(meta.notes_xml);
        ia.annotation_xml = std::move(meta.annotation_xml);
        result.push_back(std::move(ia));
    }
    return result;
}

OrderedMap<std::string, std::vector<SBMLUnit>> parse_xml_units(const TiXmlElement* model) {
    OrderedMap<std::string, std::vector<SBMLUnit>> result;
    const TiXmlElement* parent = first_child(model, "listOfUnitDefinitions");
    if (!parent) return result;
    for (const TiXmlElement* def : children(parent, "unitDefinition")) {
        std::string def_id = attribute(def, "id");
        if (def_id.empty()) continue;
        std::vector<SBMLUnit> units;
        if (const TiXmlElement* ulist = first_child(def, "listOfUnits")) {
            for (const TiXmlElement* u : children(ulist, "unit")) {
                SBMLUnit unit;
                unit.kind = attribute(u, "kind");
                unit.scale = static_cast<int>(parse_finite_float(attribute_opt(u, "scale"), 0.0));
                unit.exponent = parse_finite_float(attribute_opt(u, "exponent"), 1.0);
                unit.multiplier = parse_finite_float(attribute_opt(u, "multiplier"), 1.0);
                units.push_back(std::move(unit));
            }
        }
        result.insert_or_assign(def_id, std::move(units));
    }
    return result;
}

// ---------------------------------------------------------------------------
// _lower_simple_algebraic_parameters (using math_expr.hpp)
// ---------------------------------------------------------------------------

std::string render_math_ast(const MathExprPtr& expr) {
    UnparseOptions opts;
    opts.caret_power = true;
    opts.unwrap_bng_prefix = true;
    opts.c_logical_ops = false;
    return unparse_math_expr(expr, opts);
}

MathExprPtr inline_user_functions_ast(
    const MathExprPtr& node,
    const OrderedMap<std::string, SBMLFunctionDefinition>& fn_by_norm,
    std::unordered_map<std::string, MathExprPtr>& parsed_bodies,
    const std::vector<std::string>& stack = {}) {
    if (!node) return nullptr;
    if (const auto* call = std::get_if<CallExpr>(&node->node)) {
        std::string fn_key = standardize_name(call->func);
        auto it = fn_by_norm.find(fn_key);
        if (it != fn_by_norm.end() &&
            std::find(stack.begin(), stack.end(), fn_key) == stack.end() &&
            call->args.size() == it->second.arguments.size()) {
            auto pb_it = parsed_bodies.find(fn_key);
            if (pb_it == parsed_bodies.end()) {
                std::string err;
                MathExprPtr body = parse_math_expr(it->second.math, &err);
                pb_it = parsed_bodies.emplace(fn_key, body).first;
            }
            if (pb_it->second != nullptr) {
                std::unordered_map<std::string, MathExprPtr> arg_map;
                for (std::size_t i = 0; i < it->second.arguments.size(); ++i) {
                    MathExprPtr arg_inlined = inline_user_functions_ast(
                        call->args[i], fn_by_norm, parsed_bodies, stack);
                    arg_map[it->second.arguments[i]] = arg_inlined;
                    arg_map[standardize_name(it->second.arguments[i])] = arg_inlined;
                }
                // Substitute by normalized name via transform_expr
                MathExprPtr sub = transform_expr(pb_it->second, [&](const MathExprPtr& sub_node) -> MathExprPtr {
                    if (const auto* sym = std::get_if<SymbolExpr>(&sub_node->node)) {
                        auto mit = arg_map.find(standardize_name(sym->name));
                        if (mit != arg_map.end()) return clone_expr(mit->second);
                    }
                    return sub_node;
                });
                std::vector<std::string> next_stack = stack;
                next_stack.push_back(fn_key);
                return inline_user_functions_ast(sub, fn_by_norm, parsed_bodies, next_stack);
            }
        }
    }
    return std::visit([&](const auto& v) -> MathExprPtr {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, NumberExpr> || std::is_same_v<T, SymbolExpr>) {
            return node;
        } else if constexpr (std::is_same_v<T, UnaryOpExpr>) {
            return make_unary(v.op, inline_user_functions_ast(v.operand, fn_by_norm, parsed_bodies, stack));
        } else if constexpr (std::is_same_v<T, BinOpExpr>) {
            return make_binop(v.op,
                              inline_user_functions_ast(v.left, fn_by_norm, parsed_bodies, stack),
                              inline_user_functions_ast(v.right, fn_by_norm, parsed_bodies, stack));
        } else if constexpr (std::is_same_v<T, CompareExpr>) {
            std::vector<MathExprPtr> ops;
            for (const auto& o : v.operands) ops.push_back(inline_user_functions_ast(o, fn_by_norm, parsed_bodies, stack));
            return make_compare(v.ops, std::move(ops));
        } else if constexpr (std::is_same_v<T, BoolOpExpr>) {
            std::vector<MathExprPtr> vals;
            for (const auto& o : v.values) vals.push_back(inline_user_functions_ast(o, fn_by_norm, parsed_bodies, stack));
            return make_boolop(v.op, std::move(vals));
        } else if constexpr (std::is_same_v<T, CallExpr>) {
            std::vector<MathExprPtr> args;
            for (const auto& a : v.args) args.push_back(inline_user_functions_ast(a, fn_by_norm, parsed_bodies, stack));
            return make_call(v.func, std::move(args));
        } else {
            return make_if_expr(inline_user_functions_ast(v.test, fn_by_norm, parsed_bodies, stack),
                                inline_user_functions_ast(v.body, fn_by_norm, parsed_bodies, stack),
                                inline_user_functions_ast(v.orelse, fn_by_norm, parsed_bodies, stack));
        }
    }, node->node);
}

void lower_simple_algebraic_parameters(SBMLModel& model) {
    std::unordered_set<std::string> controlled;
    for (const auto& rule : model.rules) {
        if ((rule.type == "assignment" || rule.type == "rate") && rule.variable.has_value()) {
            controlled.insert(standardize_name(*rule.variable));
        }
    }
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) controlled.insert(standardize_name(ia.symbol));
    }
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) controlled.insert(standardize_name(ea.variable));
        }
    }

    bool has_algebraic = false;
    for (const auto& r : model.rules) {
        if (r.type == "algebraic") { has_algebraic = true; break; }
    }
    if (!has_algebraic) return;

    std::unordered_map<std::string, std::string> mutable_parameters;
    for (const auto& [id, p] : model.parameters) {
        std::string norm = standardize_name(id);
        if (!p.constant && controlled.count(norm) == 0) {
            mutable_parameters[norm] = id;
        }
    }
    std::unordered_map<std::string, std::string> mutable_compartments;
    for (const auto& [id, c] : model.compartments) {
        std::string norm = standardize_name(id);
        if (!c.constant && controlled.count(norm) == 0) {
            mutable_compartments[norm] = id;
        }
    }
    std::unordered_set<std::string> reaction_species;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) {
            if (!is_ghost_empty_set(ref.species, &model)) {
                reaction_species.insert(standardize_name(ref.species));
            }
        }
        for (const auto& ref : rxn.products) {
            if (!is_ghost_empty_set(ref.species, &model)) {
                reaction_species.insert(standardize_name(ref.species));
            }
        }
    }
    std::unordered_set<std::string> event_targets;
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) event_targets.insert(standardize_name(ea.variable));
        }
    }
    std::unordered_map<std::string, std::string> mutable_algebraic_species;
    for (const auto& [id, s] : model.species) {
        std::string norm = standardize_name(id);
        if (!s.constant && controlled.count(norm) == 0 &&
            (s.boundary_condition || reaction_species.count(norm) == 0) &&
            event_targets.count(norm) == 0) {
            mutable_algebraic_species[norm] = id;
        }
    }

    std::unordered_set<std::string> possible_vars;
    for (const auto& [k, _] : mutable_parameters) possible_vars.insert(k);
    for (const auto& [k, _] : mutable_compartments) possible_vars.insert(k);
    for (const auto& [k, _] : mutable_algebraic_species) possible_vars.insert(k);

    OrderedMap<std::string, SBMLFunctionDefinition> fn_by_norm;
    for (const auto& [id, fn] : model.function_definitions) {
        fn_by_norm.insert_or_assign(standardize_name(id), fn);
    }
    std::unordered_map<std::string, MathExprPtr> parsed_bodies;

    std::unordered_map<std::string, int> uses;
    std::vector<MathExprPtr> parsed_rules(model.rules.size());
    std::vector<std::optional<std::string>> candidates(model.rules.size());

    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        if (model.rules[i].type != "algebraic") continue;
        std::string err;
        MathExprPtr expr = parse_math_expr(model.rules[i].math, &err);
        if (!expr) continue;
        expr = inline_user_functions_ast(expr, fn_by_norm, parsed_bodies);
        parsed_rules[i] = expr;
        std::set<std::string> names = collect_symbols(expr);
        std::set<std::string> matching;
        for (const auto& n : names) {
            std::string kn = standardize_name(n);
            if (possible_vars.count(kn) > 0) matching.insert(kn);
        }
        if (matching.size() != 1) continue;
        std::string vkey = *matching.begin();
        std::string var;
        if (auto paramIt = mutable_parameters.find(vkey); paramIt != mutable_parameters.end()) var = paramIt->second;
        else if (auto compIt = mutable_compartments.find(vkey); compIt != mutable_compartments.end()) var = compIt->second;
        else if (auto spIt = mutable_algebraic_species.find(vkey); spIt != mutable_algebraic_species.end()) var = spIt->second;
        if (var.empty()) continue;
        uses[standardize_name(var)] += 1;
        candidates[i] = var;
    }

    auto immutable_symbol_value = [&](const std::string& identifier) -> std::optional<double> {
        std::string key = standardize_name(identifier);
        if (controlled.count(key) > 0) return std::nullopt;
        for (const auto& [sym, p] : model.parameters) {
            if (standardize_name(sym) == key) {
                return p.constant ? std::optional<double>(p.value) : std::nullopt;
            }
        }
        for (const auto& [sym, c] : model.compartments) {
            if (standardize_name(sym) == key) {
                return c.constant ? std::optional<double>(c.size) : std::nullopt;
            }
        }
        for (const auto& [sym, sp] : model.species) {
            if (standardize_name(sym) == key) {
                if (!sp.constant) return std::nullopt;
                const SBMLCompartment* sc = nullptr;
                if (!sp.compartment.empty()) {
                    auto cit = model.compartments.find(sp.compartment);
                    if (cit == model.compartments.end() || !cit->second.constant) return std::nullopt;
                    sc = &cit->second;
                }
                double vol = sc ? sc->size : 1.0;
                double val = 0.0;
                if (sp.has_only_substance_units) {
                    val = sp.initial_amount_set.value_or(false) ? sp.initial_amount
                                                                : sp.initial_concentration * vol;
                } else if (sp.initial_concentration_set.value_or(false)) {
                    val = sp.initial_concentration;
                } else {
                    val = (vol != 0.0) ? (sp.initial_amount / vol)
                                       : std::numeric_limits<double>::quiet_NaN();
                }
                return std::isfinite(val) ? std::optional<double>(val) : std::nullopt;
            }
        }
        return std::nullopt;
    };

    std::function<std::optional<double>(const MathExprPtr&)> numeric =
        [&](const MathExprPtr& node) -> std::optional<double> {
            if (!node) return std::nullopt;
            if (const auto* num = std::get_if<NumberExpr>(&node->node)) {
                return std::isfinite(num->value) ? std::optional<double>(num->value) : std::nullopt;
            }
            if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
                auto v = immutable_symbol_value(sym->name);
                return (v.has_value() && std::isfinite(*v)) ? v : std::nullopt;
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto v = numeric(un->operand);
                if (!v.has_value()) return std::nullopt;
                return un->op == UnaryOpKind::Plus ? *v : -(*v);
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
                auto l = numeric(bin->left);
                auto r = numeric(bin->right);
                if (!l.has_value() || !r.has_value()) return std::nullopt;
                double res = 0.0;
                switch (bin->op) {
                    case BinOpKind::Add: res = *l + *r; break;
                    case BinOpKind::Sub: res = *l - *r; break;
                    case BinOpKind::Mul: res = *l * *r; break;
                    case BinOpKind::Div:
                        if (*r == 0.0) return std::nullopt;
                        res = *l / *r;
                        break;
                    case BinOpKind::Pow:
                        if (*l < 0.0 && std::floor(*r) != *r) return std::nullopt;
                        res = std::pow(*l, *r);
                        break;
                    default: return std::nullopt;
                }
                return std::isfinite(res) ? std::optional<double>(res) : std::nullopt;
            }
            return std::nullopt;
        };

    std::function<std::optional<std::pair<double, std::string>>(const MathExprPtr&, const std::string&)> linear =
        [&](const MathExprPtr& node, const std::string& variable) -> std::optional<std::pair<double, std::string>> {
            std::string vkey = standardize_name(variable);
            if (const auto* sym = std::get_if<SymbolExpr>(&node->node)) {
                if (standardize_name(sym->name) == vkey) {
                    return std::pair<double, std::string>{1.0, "0"};
                }
                return std::pair<double, std::string>{0.0, render_math_ast(node)};
            }
            if (auto nv = numeric(node); nv.has_value()) {
                return std::pair<double, std::string>{0.0, format_15g(*nv)};
            }
            if (const auto* un = std::get_if<UnaryOpExpr>(&node->node)) {
                if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                auto inner = linear(un->operand, variable);
                if (!inner.has_value()) return std::nullopt;
                double sign = (un->op == UnaryOpKind::Plus) ? 1.0 : -1.0;
                std::string rem = inner->second;
                if (rem != "0" && sign < 0.0) rem = "-(" + rem + ")";
                return std::pair<double, std::string>{sign * inner->first, rem};
            }
            if (const auto* bin = std::get_if<BinOpExpr>(&node->node)) {
                if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                    auto l = linear(bin->left, variable);
                    auto r = linear(bin->right, variable);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    double sign = (bin->op == BinOpKind::Add) ? 1.0 : -1.0;
                    std::string rem;
                    if (l->second == "0") {
                        rem = (sign > 0.0) ? r->second : ("-(" + r->second + ")");
                    } else if (r->second == "0") {
                        rem = l->second;
                    } else {
                        rem = "(" + l->second + ") " + (sign > 0.0 ? "+" : "-") + " (" + r->second + ")";
                    }
                    return std::pair<double, std::string>{l->first + sign * r->first, rem};
                }
                if (bin->op == BinOpKind::Mul) {
                    auto l = linear(bin->left, variable);
                    auto r = linear(bin->right, variable);
                    if (!l.has_value() || !r.has_value()) return std::nullopt;
                    if (l->first != 0.0 && r->first != 0.0) return std::nullopt;
                    if (l->first != 0.0) {
                        auto sc = numeric(bin->right);
                        if (!sc.has_value()) return std::nullopt;
                        std::string rem = (l->second == "0") ? "0" : ("(" + l->second + ") * (" + format_15g(*sc) + ")");
                        return std::pair<double, std::string>{l->first * (*sc), rem};
                    }
                    if (r->first != 0.0) {
                        auto sc = numeric(bin->left);
                        if (!sc.has_value()) return std::nullopt;
                        std::string rem = (r->second == "0") ? "0" : ("(" + r->second + ") * (" + format_15g(*sc) + ")");
                        return std::pair<double, std::string>{r->first * (*sc), rem};
                    }
                    return std::pair<double, std::string>{0.0, render_math_ast(node)};
                }
                if (bin->op == BinOpKind::Div) {
                    auto denom = numeric(bin->right);
                    auto num = linear(bin->left, variable);
                    if (!num.has_value()) return std::nullopt;
                    if (!denom.has_value()) {
                        if (num->first == 0.0) return std::pair<double, std::string>{0.0, render_math_ast(node)};
                        return std::nullopt;
                    }
                    if (*denom == 0.0) return std::nullopt;
                    std::string rem = (num->second == "0") ? "0" : ("(" + num->second + ") / (" + format_15g(*denom) + ")");
                    return std::pair<double, std::string>{num->first / (*denom), rem};
                }
            }
            if (const auto* call = std::get_if<CallExpr>(&node->node)) {
                std::string fn_low = ascii_lower(call->func);
                if (call->args.size() == 2) {
                    std::optional<BinOpKind> op;
                    if (fn_low == "add" || fn_low == "plus") op = BinOpKind::Add;
                    else if (fn_low == "subtract" || fn_low == "minus") op = BinOpKind::Sub;
                    else if (fn_low == "multiply" || fn_low == "times") op = BinOpKind::Mul;
                    else if (fn_low == "divide") op = BinOpKind::Div;
                    if (op.has_value()) {
                        return linear(make_binop(*op, call->args[0], call->args[1]), variable);
                    }
                }
            }
            std::set<std::string> syms = collect_symbols(node);
            for (const auto& s : syms) {
                if (standardize_name(s) == vkey) return std::nullopt;
            }
            return std::pair<double, std::string>{0.0, render_math_ast(node)};
        };

    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        if (!candidates[i].has_value() || !parsed_rules[i]) continue;
        const std::string& variable = *candidates[i];
        if (uses[standardize_name(variable)] != 1) continue;
        auto form = linear(parsed_rules[i], variable);
        if (!form.has_value()) continue;
        double coeff = form->first;
        const std::string& rem = form->second;
        if (!std::isfinite(coeff) || coeff == 0.0) continue;

        std::string value;
        if (rem == "0") value = "0";
        else if (coeff == 1.0) value = "-(" + rem + ")";
        else if (coeff == -1.0) value = rem;
        else value = "-(" + rem + ") / (" + format_15g(coeff) + ")";

        std::string perr;
        if (auto v_ast = parse_math_expr(value, &perr)) {
            if (auto folded = numeric(v_ast); folded.has_value()) {
                value = format_15g(*folded);
            }
        }
        model.rules[i].type = "assignment";
        model.rules[i].variable = variable;
        model.rules[i].math = value;
    }
}

// ---------------------------------------------------------------------------
// Static stoichiometry folding
// ---------------------------------------------------------------------------

void fold_static_stoichiometry(SBMLModel& model) {
    std::unordered_set<std::string> controlled;
    for (const auto& r : model.rules) {
        if (r.variable.has_value()) {
            controlled.insert(*r.variable);
            controlled.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) {
                controlled.insert(ea.variable);
                controlled.insert(standardize_name(ea.variable));
            }
        }
    }
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) {
            controlled.insert(ia.symbol);
            controlled.insert(standardize_name(ia.symbol));
        }
    }

    std::unordered_map<std::string, double> symbols;
    for (const auto& [pid, p] : model.parameters) {
        if (!p.constant || controlled.count(pid) > 0 || controlled.count(standardize_name(pid)) > 0) continue;
        if (!std::isfinite(p.value)) continue;
        symbols[pid] = p.value;
        symbols[standardize_name(pid)] = p.value;
    }
    for (const auto& [cid, c] : model.compartments) {
        if (!c.constant || controlled.count(cid) > 0 || controlled.count(standardize_name(cid)) > 0) continue;
        if (!std::isfinite(c.size)) continue;
        symbols[cid] = c.size;
        symbols[standardize_name(cid)] = c.size;
    }

    std::unordered_set<std::string> dynamic_targets;
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && r.type == "rate") {
            dynamic_targets.insert(*r.variable);
            dynamic_targets.insert(standardize_name(*r.variable));
        }
    }
    std::unordered_set<std::string> event_targets;
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) {
                event_targets.insert(ea.variable);
                event_targets.insert(standardize_name(ea.variable));
            }
        }
    }
    std::unordered_set<std::string> controlled_targets = controlled;
    controlled_targets.insert(event_targets.begin(), event_targets.end());

    auto static_symbols = symbols;
    for (auto& [_, rxn] : model.reactions) {
        for (auto* refs : {&rxn.reactants, &rxn.products}) {
            for (auto& ref : *refs) {
                std::string ref_id = ref.id.value_or("");
                if (ref_id.empty()) {
                    if (ref.stoichiometry_math.empty()) {
                        ref.variable_stoichiometry = false;
                    }
                    continue;
                }
                if (controlled_targets.count(ref_id) == 0 && std::isfinite(ref.stoichiometry)) {
                    static_symbols[ref_id] = ref.stoichiometry;
                    static_symbols[standardize_name(ref_id)] = ref.stoichiometry;
                }
            }
        }
    }

    std::size_t max_passes = model.rules.size() + model.initial_assignments.size() + 1;
    for (std::size_t pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        for (const auto& r : model.rules) {
            std::string var = r.variable.value_or("");
            if (var.empty() || r.type != "assignment" ||
                dynamic_targets.count(var) > 0 || event_targets.count(var) > 0) {
                continue;
            }
            auto val = evaluate_static_arithmetic(r.math, static_symbols, &model.function_definitions);
            if (!val.has_value()) continue;
            for (const auto& n : {var, standardize_name(var)}) {
                auto it = static_symbols.find(n);
                if (it == static_symbols.end() || it->second != *val) {
                    static_symbols[n] = *val;
                    changed = true;
                }
            }
        }
        for (const auto& ia : model.initial_assignments) {
            const std::string& sym = ia.symbol;
            if (sym.empty() || dynamic_targets.count(sym) > 0 || event_targets.count(sym) > 0) continue;
            bool has_rule = false;
            for (const auto& r : model.rules) {
                if (r.variable.value_or("") == sym && (r.type == "assignment" || r.type == "rate")) {
                    has_rule = true;
                    break;
                }
            }
            if (has_rule) continue;
            auto val = evaluate_static_arithmetic(ia.math, static_symbols, &model.function_definitions);
            if (!val.has_value()) continue;
            for (const auto& n : {sym, standardize_name(sym)}) {
                auto it = static_symbols.find(n);
                if (it == static_symbols.end() || it->second != *val) {
                    static_symbols[n] = *val;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    // Event-controlled parameters and species references t=0 evaluation
    std::unordered_map<std::string, double> event_target_initial_values;
    auto event_initial_symbols = static_symbols;
    event_initial_symbols.try_emplace("time", 0.0);
    event_initial_symbols.try_emplace("pi", 3.141592653589793);
    event_initial_symbols.try_emplace("exponentiale", 2.718281828459045);
    event_initial_symbols.try_emplace("avogadro", SBML_AVOGADRO_VALUE);
    event_initial_symbols.try_emplace("__Avogadro__", SBML_AVOGADRO_VALUE);
    event_initial_symbols.try_emplace("true", 1.0);
    event_initial_symbols.try_emplace("false", 0.0);

    std::unordered_set<std::string> ia_target_keys;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_target_keys.insert(standardize_name(ia.symbol));
    }
    std::unordered_set<std::string> ar_target_keys;
    for (const auto& r : model.rules) {
        if (r.type == "assignment" && r.variable.has_value()) ar_target_keys.insert(standardize_name(*r.variable));
    }
    std::unordered_set<std::string> alg_symbol_keys;
    for (const auto& r : model.rules) {
        if (r.type == "algebraic" && !r.math.empty()) {
            for (const auto& tok : find_identifiers(r.math)) {
                alg_symbol_keys.insert(standardize_name(tok));
            }
        }
    }
    std::unordered_set<std::string> overridden_t0 = ia_target_keys;
    overridden_t0.insert(ar_target_keys.begin(), ar_target_keys.end());

    for (const auto& [cid, comp] : model.compartments) {
        std::string norm = standardize_name(cid);
        if (overridden_t0.count(norm) > 0 || alg_symbol_keys.count(norm) > 0) continue;
        if (std::isfinite(comp.size)) {
            event_initial_symbols.try_emplace(cid, comp.size);
            event_initial_symbols.try_emplace(norm, comp.size);
        }
    }
    for (const auto& [pid, p] : model.parameters) {
        std::string norm = standardize_name(pid);
        if (overridden_t0.count(norm) > 0 || alg_symbol_keys.count(norm) > 0) continue;
        if (p.value_set && std::isfinite(p.value)) {
            event_initial_symbols.try_emplace(pid, p.value);
            event_initial_symbols.try_emplace(norm, p.value);
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                std::string ref_id = ref.id.value_or("");
                if (ref_id.empty() || !ref.stoichiometry_math.empty()) continue;
                std::string norm = standardize_name(ref_id);
                if (overridden_t0.count(norm) > 0 || alg_symbol_keys.count(norm) > 0) continue;
                if (std::isfinite(ref.stoichiometry)) {
                    event_initial_symbols.try_emplace(ref_id, ref.stoichiometry);
                    event_initial_symbols.try_emplace(norm, ref.stoichiometry);
                }
            }
        }
    }

    std::unordered_set<std::string> normalized_event_targets;
    for (const auto& t : event_targets) normalized_event_targets.insert(standardize_name(t));

    std::size_t max_t0_passes =
        model.initial_assignments.size() + model.rules.size() + model.species.size() +
        model.reactions.size() + 2;
    for (std::size_t pass = 0; pass < max_t0_passes; ++pass) {
        bool changed = false;
        for (const auto& [sid, sp] : model.species) {
            std::string norm = standardize_name(sid);
            if (overridden_t0.count(norm) > 0 || alg_symbol_keys.count(norm) > 0 ||
                event_initial_symbols.count(sid) > 0) {
                continue;
            }
            std::optional<double> comp_size;
            if (sp.compartment.empty()) {
                comp_size = 1.0;
            } else {
                auto cit = model.compartments.find(sp.compartment);
                if (cit != model.compartments.end() && cit->second.spatial_dimensions == 0.0) {
                    comp_size = 1.0;
                } else if (auto it = event_initial_symbols.find(sp.compartment); it != event_initial_symbols.end()) {
                    comp_size = it->second;
                } else if (auto it2 = event_initial_symbols.find(standardize_name(sp.compartment));
                           it2 != event_initial_symbols.end()) {
                    comp_size = it2->second;
                }
            }
            std::optional<double> sp_val;
            if (sp.has_only_substance_units) {
                if (sp.initial_amount_set.value_or(false) && std::isfinite(sp.initial_amount)) {
                    sp_val = sp.initial_amount;
                } else if (sp.initial_concentration_set.value_or(false) &&
                           std::isfinite(sp.initial_concentration) && comp_size.has_value()) {
                    sp_val = sp.initial_concentration * (*comp_size);
                }
            } else {
                if (sp.initial_concentration_set.value_or(false) && std::isfinite(sp.initial_concentration)) {
                    sp_val = sp.initial_concentration;
                } else if (sp.initial_amount_set.value_or(false) && std::isfinite(sp.initial_amount) &&
                           comp_size.has_value() && *comp_size != 0.0) {
                    sp_val = sp.initial_amount / (*comp_size);
                }
            }
            if (sp_val.has_value() && std::isfinite(*sp_val)) {
                for (const auto& n : {sid, norm}) {
                    auto it = event_initial_symbols.find(n);
                    if (it == event_initial_symbols.end() || it->second != *sp_val) {
                        event_initial_symbols[n] = *sp_val;
                        changed = true;
                    }
                }
            }
        }
        for (const auto& r : model.rules) {
            if (r.type != "assignment" || !r.variable.has_value()) continue;
            const std::string& var = *r.variable;
            std::string norm = standardize_name(var);
            auto val = evaluate_static_arithmetic(r.math, event_initial_symbols, &model.function_definitions);
            if (!val.has_value()) continue;
            for (const auto& n : {var, norm}) {
                auto it = event_initial_symbols.find(n);
                if (it == event_initial_symbols.end() || it->second != *val) {
                    event_initial_symbols[n] = *val;
                    changed = true;
                }
            }
        }
        for (const auto& ia : model.initial_assignments) {
            const std::string& sym = ia.symbol;
            std::string norm = standardize_name(sym);
            if (sym.empty() || ar_target_keys.count(norm) > 0) continue;
            auto val = evaluate_static_arithmetic(ia.math, event_initial_symbols, &model.function_definitions);
            if (!val.has_value()) continue;
            for (const auto& n : {sym, norm}) {
                auto it = event_initial_symbols.find(n);
                if (it == event_initial_symbols.end() || it->second != *val) {
                    event_initial_symbols[n] = *val;
                    changed = true;
                }
            }
            if (normalized_event_targets.count(norm) > 0) {
                bool has_ar = false;
                for (const auto& r : model.rules) {
                    if (r.variable.has_value() && standardize_name(*r.variable) == norm && r.type == "assignment") {
                        has_ar = true;
                        break;
                    }
                }
                if (!has_ar) {
                    event_target_initial_values[norm] = *val;
                }
            }
        }
        for (const auto& [rxn_id, rxn] : model.reactions) {
            if (!rxn.kinetic_law.has_value() || rxn.kinetic_law->math.empty()) continue;
            if (model.parameters.contains(rxn_id) || model.compartments.contains(rxn_id) ||
                model.species.contains(rxn_id)) {
                continue;
            }
            const auto* syms_ptr = &event_initial_symbols;
            std::unordered_map<std::string, double> local_syms;
            if (!rxn.kinetic_law->local_parameters.empty()) {
                local_syms = event_initial_symbols;
                for (const auto& lp : rxn.kinetic_law->local_parameters) {
                    if (std::isfinite(lp.value)) {
                        local_syms[lp.id] = lp.value;
                        local_syms[standardize_name(lp.id)] = lp.value;
                    }
                }
                syms_ptr = &local_syms;
            }
            auto val = evaluate_static_arithmetic(
                rxn.kinetic_law->math, *syms_ptr, &model.function_definitions);
            if (!val.has_value() || !std::isfinite(*val)) continue;
            std::string norm = standardize_name(rxn_id);
            for (const auto& n : {rxn_id, norm}) {
                auto it = event_initial_symbols.find(n);
                if (it == event_initial_symbols.end() || it->second != *val) {
                    event_initial_symbols[n] = *val;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    OrderedMap<std::string, int> matching_ref_counts;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                std::string rid = ref.id.value_or("");
                std::string norm = standardize_name(rid);
                if (!rid.empty() && normalized_event_targets.count(norm) > 0) {
                    matching_ref_counts[norm] += 1;
                }
            }
        }
    }
    std::unordered_map<std::string, int> ia_counts;
    for (const auto& ia : model.initial_assignments) {
        std::string norm = standardize_name(ia.symbol);
        if (normalized_event_targets.count(norm) > 0) {
            ia_counts[norm] += 1;
        }
    }
    for (const auto& [norm, cnt] : matching_ref_counts) {
        if (cnt != 1 || ia_counts[norm] != 1) continue;
        if (event_target_initial_values.count(norm) > 0) continue;
        model.import_warnings.push_back(SBMLImportWarning{
            "stoichiometry",
            "An event-controlled species-reference initial assignment could not be "
            "resolved to a numeric time-zero value.",
            1,
            "dropped",
        });
    }
    for (auto& [_, rxn] : model.reactions) {
        for (auto* refs : {&rxn.reactants, &rxn.products}) {
            for (auto& ref : *refs) {
                std::string rid = ref.id.value_or("");
                std::string norm = standardize_name(rid);
                auto it = event_target_initial_values.find(norm);
                if (!rid.empty() && matching_ref_counts[norm] == 1 && ia_counts[norm] == 1 &&
                    it != event_target_initial_values.end()) {
                    ref.stoichiometry = it->second;
                }
            }
        }
    }

    OrderedMap<std::string, std::vector<std::string>> matching_params;
    for (const auto& [pid, _] : model.parameters) {
        std::string norm = standardize_name(pid);
        if (normalized_event_targets.count(norm) > 0) {
            matching_params[norm].push_back(pid);
        }
    }
    for (const auto& [norm, pids] : matching_params) {
        if (pids.size() != 1 || ia_counts[norm] != 1) continue;
        auto it = event_target_initial_values.find(norm);
        if (it == event_target_initial_values.end()) {
            model.import_warnings.push_back(SBMLImportWarning{
                "parameter",
                "An event-controlled parameter initial assignment could not be "
                "resolved to a numeric time-zero value.",
                1,
                "dropped",
            });
            continue;
        }
        model.parameters[pids[0]].value = it->second;
    }

    for (auto& [_, rxn] : model.reactions) {
        for (auto* refs : {&rxn.reactants, &rxn.products}) {
            for (auto& ref : *refs) {
                std::string expr = !ref.stoichiometry_math.empty() ? ref.stoichiometry_math : ref.id.value_or("");
                if (expr.empty()) continue;
                auto val = evaluate_static_arithmetic(expr, static_symbols, &model.function_definitions);
                if (!val.has_value()) continue;
                ref.stoichiometry = *val;
                ref.variable_stoichiometry = false;
            }
        }
    }

    std::unordered_set<std::string> raw_ia_targets;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) raw_ia_targets.insert(ia.symbol);
    }
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                std::string rid = ref.id.value_or("");
                if (rid.empty() || raw_ia_targets.count(rid) == 0 || !ref.constant) continue;
                if (static_symbols.count(rid) > 0 || static_symbols.count(standardize_name(rid)) > 0) continue;
                if (!ref.stoichiometry_math.empty()) continue;
                model.import_warnings.push_back(SBMLImportWarning{
                    "stoichiometry",
                    "The stoichiometry of species \"" + ref.species + "\" in reaction \"" + rxn.id +
                        "\" is assigned by \"" + rid +
                        "\", whose value could not be resolved to a number at initialization.",
                    1,
                    "dropped",
                });
            }
        }
    }

    std::set<std::string> folded_ref_ids;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                if (ref.id.has_value() && !ref.id->empty() && !ref.variable_stoichiometry) {
                    folded_ref_ids.insert(*ref.id);
                }
            }
        }
    }
    for (const auto& rid : folded_ref_ids) {
        std::optional<double> val;
        if (auto it = static_symbols.find(rid); it != static_symbols.end()) val = it->second;
        else if (auto it2 = static_symbols.find(standardize_name(rid)); it2 != static_symbols.end()) val = it2->second;
        if (!val.has_value() || model.parameters.contains(rid)) continue;
        SBMLParameter p;
        p.id = rid;
        p.value = *val;
        p.constant = true;
        model.parameters.insert_or_assign(rid, std::move(p));
    }
    if (!folded_ref_ids.empty()) {
        model.rules.erase(
            std::remove_if(model.rules.begin(), model.rules.end(),
                           [&](const SBMLRule& r) {
                               return r.variable.has_value() && folded_ref_ids.count(*r.variable) > 0;
                           }),
            model.rules.end());
        model.initial_assignments.erase(
            std::remove_if(model.initial_assignments.begin(), model.initial_assignments.end(),
                           [&](const SBMLInitialAssignment& ia) {
                               return folded_ref_ids.count(ia.symbol) > 0;
                           }),
            model.initial_assignments.end());
    }
}

// ---------------------------------------------------------------------------
// rateOf expansion
// ---------------------------------------------------------------------------

constexpr const char* kRateOfMarker = "__sbml_rate_of__";

std::string replace_rateof_calls(
    std::string_view expr,
    const std::function<std::optional<std::string>(std::string_view)>& replacer,
    bool& changed) {
    std::string s(expr);
    std::string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        if (i + 6 < s.size() && (i == 0 || !is_ident_cont(s[i - 1])) &&
            ascii_lower(std::string_view(s).substr(i, 6)) == "rateof") {
            std::size_t j = i + 6;
            while (j < s.size() && std::isspace(static_cast<unsigned char>(s[j]))) ++j;
            if (j < s.size() && s[j] == '(') {
                std::size_t k = j + 1;
                while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
                if (k < s.size() && is_ident_start(s[k])) {
                    std::size_t id_start = k;
                    ++k;
                    while (k < s.size() && is_ident_cont(s[k])) ++k;
                    std::string_view ident = std::string_view(s).substr(id_start, k - id_start);
                    while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
                    if (k < s.size() && s[k] == ')') {
                        if (auto rep = replacer(ident); rep.has_value()) {
                            out += *rep;
                            changed = true;
                            i = k + 1;
                            continue;
                        }
                    }
                }
            }
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string mask_reaction_local_rate_of(std::string_view expr, const SBMLKineticLaw& kl) {
    std::string masked(expr);
    for (const auto& p : kl.local_parameters) {
        if (p.id.empty()) continue;
        std::string pnorm = standardize_name(p.id);
        bool dummy = false;
        masked = replace_rateof_calls(masked, [&](std::string_view ident) -> std::optional<std::string> {
            if (ident == p.id || standardize_name(ident) == pnorm) {
                return std::string("0");
            }
            return std::nullopt;
        }, dummy);
    }
    return masked;
}

bool expand_rate_of_from_rate_rules(SBMLModel& model) {
    std::unordered_map<std::string, std::string> rate_rules;
    std::unordered_set<std::string> ambiguous;
    for (const auto& r : model.rules) {
        if (r.type != "rate" || !r.variable.has_value() || trim_copy(r.math).empty()) continue;
        const std::string& var = *r.variable;
        for (const auto& k : {var, standardize_name(var)}) {
            auto it = rate_rules.find(k);
            if (it != rate_rules.end() && it->second != r.math) {
                ambiguous.insert(k);
            } else {
                rate_rules[k] = r.math;
            }
        }
    }
    for (const auto& k : ambiguous) rate_rules.erase(k);
    if (rate_rules.empty()) return false;

    bool changed = false;
    std::function<std::string(std::string_view, const std::vector<std::string>&, const std::unordered_set<std::string>&)> expand =
        [&](std::string_view expr, const std::vector<std::string>& stack,
            const std::unordered_set<std::string>& excluded) -> std::string {
            return replace_rateof_calls(expr, [&](std::string_view ident) -> std::optional<std::string> {
                std::string id_str(ident);
                if (excluded.count(id_str) > 0) return std::nullopt;
                std::string key = rate_rules.count(id_str) ? id_str : standardize_name(id_str);
                auto it = rate_rules.find(key);
                if (it == rate_rules.end()) return std::nullopt;
                if (std::find(stack.begin(), stack.end(), key) != stack.end()) return std::nullopt;
                std::vector<std::string> next_stack = stack;
                next_stack.push_back(key);
                changed = true;
                return std::string(kRateOfMarker) + "(" + expand(it->second, next_stack, excluded) + ")";
            }, changed);
        };

    std::unordered_set<std::string> empty_ex;
    for (auto& [_, rxn] : model.reactions) {
        if (!rxn.kinetic_law.has_value()) continue;
        std::string masked = mask_reaction_local_rate_of(rxn.kinetic_law->math, *rxn.kinetic_law);
        if (masked != rxn.kinetic_law->math) changed = true;
        rxn.kinetic_law->math = expand(masked, {}, empty_ex);
    }
    for (auto& r : model.rules) r.math = expand(r.math, {}, empty_ex);
    for (auto& [_, fn] : model.function_definitions) {
        std::unordered_set<std::string> ex(fn.arguments.begin(), fn.arguments.end());
        fn.math = expand(fn.math, {}, ex);
    }
    for (auto& ev : model.events) {
        ev.trigger = expand(ev.trigger, {}, empty_ex);
        if (ev.delay.has_value()) ev.delay = expand(*ev.delay, {}, empty_ex);
        if (ev.priority.has_value()) ev.priority = expand(*ev.priority, {}, empty_ex);
        for (auto& ea : ev.assignments) ea.math = expand(ea.math, {}, empty_ex);
    }
    for (auto& ia : model.initial_assignments) ia.math = expand(ia.math, {}, empty_ex);
    return changed;
}

bool expand_rate_of_from_simple_reactions(SBMLModel& model) {
    std::unordered_set<std::string> explicit_rate_targets;
    std::unordered_set<std::string> assignment_targets;
    std::unordered_set<std::string> algebraic_symbols;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value()) {
            explicit_rate_targets.insert(*r.variable);
            explicit_rate_targets.insert(standardize_name(*r.variable));
        } else if (r.type == "assignment" && r.variable.has_value()) {
            assignment_targets.insert(*r.variable);
            assignment_targets.insert(standardize_name(*r.variable));
        } else if (r.type == "algebraic" && !r.math.empty()) {
            for (const auto& tok : find_identifiers(r.math)) {
                algebraic_symbols.insert(tok);
                algebraic_symbols.insert(standardize_name(tok));
            }
        }
    }
    std::unordered_set<std::string> ia_targets;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_targets.insert(standardize_name(ia.symbol));
    }
    std::unordered_set<std::string> event_targets;
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) {
                event_targets.insert(ea.variable);
                event_targets.insert(standardize_name(ea.variable));
            }
        }
    }

    auto key_for = [&](const std::string& id) -> std::string {
        return model.species.contains(id) ? id : standardize_name(id);
    };

    auto stoichiometry_str = [&](const SBMLSpeciesReference& ref) -> std::optional<std::string> {
        if (!ref.variable_stoichiometry) {
            if (!std::isfinite(ref.stoichiometry) || ref.stoichiometry < 0.0) return std::nullopt;
            return format_15g(ref.stoichiometry);
        }
        std::string expr = trim_copy(ref.stoichiometry_math);
        if (!expr.empty()) return expr;
        std::string rid = trim_copy(ref.id.value_or(""));
        if (rid.empty()) return std::nullopt;
        std::string rnorm = standardize_name(rid);
        bool controlled = (ia_targets.count(rnorm) > 0);
        for (const auto& r : model.rules) {
            if ((r.type == "assignment" || r.type == "rate") && r.variable.has_value() &&
                standardize_name(*r.variable) == rnorm) {
                controlled = true;
            }
        }
        for (const auto& t : event_targets) {
            if (standardize_name(t) == rnorm) controlled = true;
        }
        if (controlled && algebraic_symbols.count(rnorm) == 0) return rid;
        return std::nullopt;
    };

    auto kinetic_math = [&](const SBMLReaction& rxn) -> std::string {
        if (!rxn.kinetic_law.has_value()) return {};
        std::string expr = rxn.kinetic_law->math;
        std::size_t pos = 0;
        std::string m(kRateOfMarker);
        while ((pos = expr.find(m, pos)) != std::string::npos) expr.erase(pos, m.size());
        for (const auto& p : rxn.kinetic_law->local_parameters) {
            if (p.id.empty() || !std::isfinite(p.value)) return {};
            bool dummy = false;
            std::string pnorm = standardize_name(p.id);
            expr = replace_rateof_calls(expr, [&](std::string_view id) -> std::optional<std::string> {
                if (id == p.id || standardize_name(id) == pnorm) return std::string("0");
                return std::nullopt;
            }, dummy);
            expr = replace_identifier_token(expr, p.id, format_15g(p.value));
        }
        return expr;
    };

    auto cf_expr = [&](const std::string& sid) -> std::pair<bool, std::string> {
        auto sit = model.species.find(sid);
        std::optional<std::string> fid = (sit != model.species.end() && sit->second.conversion_factor.has_value())
            ? sit->second.conversion_factor : model.conversion_factor;
        if (!fid.has_value() || fid->empty()) return {true, ""};
        auto pit = model.parameters.find(*fid);
        if (pit == model.parameters.end()) pit = model.parameters.find(standardize_name(*fid));
        if (pit == model.parameters.end()) return {false, ""};
        if (pit->second.constant && ia_targets.count(standardize_name(*fid)) == 0) {
            if (!std::isfinite(pit->second.value)) return {false, ""};
            return {true, format_15g(pit->second.value)};
        }
        return {true, pit->second.id};
    };

    std::unordered_map<std::string, std::vector<std::string>> terms;
    std::unordered_set<std::string> unsafe_syms;
    std::unordered_set<std::string> touched;
    std::unordered_map<std::string, std::string> rate_of_expressions;

    auto add_zero = [&](const std::string& id) {
        rate_of_expressions[id] = "0";
        rate_of_expressions[standardize_name(id)] = "0";
    };

    for (const auto& [pid, p] : model.parameters) {
        std::string key = standardize_name(pid);
        if (p.constant || (explicit_rate_targets.count(key) == 0 &&
                           assignment_targets.count(key) == 0 &&
                           algebraic_symbols.count(key) == 0)) {
            add_zero(pid);
        }
    }
    for (const auto& [cid, c] : model.compartments) {
        std::string key = standardize_name(cid);
        if (c.constant || (explicit_rate_targets.count(key) == 0 &&
                           assignment_targets.count(key) == 0 &&
                           algebraic_symbols.count(key) == 0)) {
            add_zero(cid);
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                std::string rid = ref.id.value_or("");
                if (rid.empty()) continue;
                std::string rkey = standardize_name(rid);
                if (explicit_rate_targets.count(rkey) == 0 &&
                    assignment_targets.count(rkey) == 0 &&
                    algebraic_symbols.count(rkey) == 0 &&
                    ref.stoichiometry_math.empty()) {
                    add_zero(rid);
                }
            }
        }
    }

    std::unordered_map<std::string, std::string> rate_rule_math;
    for (const auto& r : model.rules) {
        if (r.type == "rate" && r.variable.has_value() && !trim_copy(r.math).empty()) {
            rate_rule_math[standardize_name(*r.variable)] = r.math;
        }
    }

    for (const auto& [_, rxn] : model.reactions) {
        OrderedMap<std::string, std::vector<std::tuple<int, std::string, std::optional<double>>>> net_terms;
        bool valid = true;
        auto add_refs = [&](const std::vector<SBMLSpeciesReference>& refs, int sign) {
            for (const auto& ref : refs) {
                auto v = stoichiometry_str(ref);
                if (!v.has_value()) {
                    valid = false;
                } else if (!is_ghost_empty_set(ref.species, &model)) {
                    std::optional<double> num;
                    char* ep = nullptr;
                    double d = std::strtod(v->c_str(), &ep);
                    if (ep != v->c_str() && *ep == '\0') num = d;
                    net_terms[ref.species].emplace_back(sign, *v, num);
                }
            }
        };
        add_refs(rxn.reactants, -1);
        add_refs(rxn.products, 1);

        OrderedMap<std::string, std::string> affected;
        for (const auto& [sid, coeffs] : net_terms) {
            bool all_num = true;
            for (const auto& c : coeffs) {
                if (!std::get<2>(c).has_value()) { all_num = false; break; }
            }
            if (all_num) {
                double net = 0.0;
                for (const auto& c : coeffs) net += std::get<0>(c) * (*std::get<2>(c));
                if (std::abs(net) <= 1e-12) continue;
                affected.insert_or_assign(sid, format_15g(net));
            } else {
                std::string joined;
                for (std::size_t i = 0; i < coeffs.size(); ++i) {
                    if (i > 0) joined += " + ";
                    joined += (std::get<0>(coeffs[i]) > 0 ? "(" : "-(") + std::get<1>(coeffs[i]) + ")";
                }
                affected.insert_or_assign(sid, std::move(joined));
            }
        }
        if (affected.empty()) continue;
        for (const auto& [sid, _] : affected) touched.insert(key_for(sid));

        std::string expr = kinetic_math(rxn);
        bool has_rateof = false;
        {
            bool dummy = false;
            std::string t = replace_rateof_calls(expr, [&](std::string_view) -> std::optional<std::string> {
                has_rateof = true;
                return std::nullopt;
            }, dummy);
            (void)t;
        }
        if (!valid || trim_copy(expr).empty() || has_rateof || rxn.fast) {
            for (const auto& [sid, _] : affected) unsafe_syms.insert(key_for(sid));
            continue;
        }
        for (const auto& [sid, coeff] : affected) {
            auto sit = model.species.find(sid);
            if (sit == model.species.end()) {
                unsafe_syms.insert(key_for(sid));
                continue;
            }
            const SBMLSpecies& target = sit->second;
            std::string tkey = key_for(sid);
            if (explicit_rate_targets.count(tkey) > 0 || assignment_targets.count(tkey) > 0) continue;
            if (algebraic_symbols.count(tkey) > 0) {
                unsafe_syms.insert(tkey);
                continue;
            }
            auto [fsafe, factor] = cf_expr(sid);
            if (!fsafe) {
                unsafe_syms.insert(tkey);
                continue;
            }
            if (target.constant || target.boundary_condition) continue;
            std::string vol_str;
            if (!target.has_only_substance_units) {
                auto cit = model.compartments.find(target.compartment);
                if (target.compartment.empty() || cit == model.compartments.end()) {
                    unsafe_syms.insert(tkey);
                    continue;
                }
                std::string ckey = standardize_name(target.compartment);
                if (cit->second.constant) {
                    if (!std::isfinite(cit->second.size) || cit->second.size == 0.0) {
                        unsafe_syms.insert(tkey);
                        continue;
                    }
                } else if (assignment_targets.count(ckey) > 0 || algebraic_symbols.count(ckey) > 0) {
                    unsafe_syms.insert(tkey);
                    continue;
                }
                vol_str = " / (" + target.compartment + ")";
            }
            std::string flux = factor.empty() ? expr : ("(" + factor + ") * (" + expr + ")");
            terms[tkey].push_back("(" + coeff + ") * (" + flux + ")" + vol_str);
        }
    }

    for (const auto& [sid, target] : model.species) {
        std::string tkey = key_for(sid);
        if (explicit_rate_targets.count(tkey) > 0 || assignment_targets.count(tkey) > 0 ||
            unsafe_syms.count(tkey) > 0) {
            continue;
        }
        if (target.constant) {
            add_zero(sid);
            continue;
        }
        if (algebraic_symbols.count(tkey) > 0) continue;
        if (target.boundary_condition || touched.count(tkey) == 0) {
            if (target.has_only_substance_units) {
                add_zero(sid);
                continue;
            }
            auto cit = model.compartments.find(target.compartment);
            if (target.compartment.empty() || cit == model.compartments.end() ||
                cit->second.spatial_dimensions == 0.0) {
                add_zero(sid);
                continue;
            }
            std::string ckey = standardize_name(target.compartment);
            if (assignment_targets.count(ckey) > 0 || algebraic_symbols.count(ckey) > 0) continue;
            auto vrit = rate_rule_math.find(ckey);
            if (vrit != rate_rule_math.end()) {
                std::string expr = "(-(" + sid + ") * (" + vrit->second + ") / (" + target.compartment + "))";
                rate_of_expressions[tkey] = expr;
                rate_of_expressions[sid] = expr;
            } else {
                add_zero(sid);
            }
            continue;
        }
        auto tit = terms.find(tkey);
        if (tit == terms.end()) continue;
        std::vector<std::string> expr_terms = tit->second;
        if (!target.has_only_substance_units) {
            auto vrit = rate_rule_math.find(standardize_name(target.compartment));
            if (vrit != rate_rule_math.end()) {
                expr_terms.push_back("(-(" + sid + ") * (" + vrit->second + ") / (" + target.compartment + "))");
            }
        }
        std::string joined;
        for (std::size_t i = 0; i < expr_terms.size(); ++i) {
            if (i > 0) joined += " + ";
            joined += expr_terms[i];
        }
        rate_of_expressions[tkey] = joined;
        rate_of_expressions[sid] = joined;
    }
    if (rate_of_expressions.empty()) return false;

    bool changed = false;
    auto do_replace = [&](std::string_view expr, const std::unordered_set<std::string>& ex) -> std::string {
        return replace_rateof_calls(expr, [&](std::string_view ident) -> std::optional<std::string> {
            std::string id_str(ident);
            if (ex.count(id_str) > 0) return std::nullopt;
            auto it = rate_of_expressions.find(id_str);
            if (it == rate_of_expressions.end()) it = rate_of_expressions.find(standardize_name(id_str));
            if (it == rate_of_expressions.end()) return std::nullopt;
            changed = true;
            return std::string(kRateOfMarker) + "(" + it->second + ")";
        }, changed);
    };

    std::unordered_set<std::string> empty_ex;
    for (auto& [_, rxn] : model.reactions) {
        if (!rxn.kinetic_law.has_value()) continue;
        std::string masked = mask_reaction_local_rate_of(rxn.kinetic_law->math, *rxn.kinetic_law);
        if (masked != rxn.kinetic_law->math) changed = true;
        rxn.kinetic_law->math = do_replace(masked, empty_ex);
    }
    for (auto& r : model.rules) r.math = do_replace(r.math, empty_ex);
    for (auto& [_, fn] : model.function_definitions) {
        std::unordered_set<std::string> ex(fn.arguments.begin(), fn.arguments.end());
        fn.math = do_replace(fn.math, ex);
    }
    for (auto& ev : model.events) {
        ev.trigger = do_replace(ev.trigger, empty_ex);
        if (ev.delay.has_value()) ev.delay = do_replace(*ev.delay, empty_ex);
        if (ev.priority.has_value()) ev.priority = do_replace(*ev.priority, empty_ex);
        for (auto& ea : ev.assignments) ea.math = do_replace(ea.math, empty_ex);
    }
    for (auto& ia : model.initial_assignments) ia.math = do_replace(ia.math, empty_ex);
    return changed;
}

void expand_rate_of(SBMLModel& model) {
    std::size_t max_passes = std::max<std::size_t>(2, model.reactions.size() + model.rules.size() + 2);
    for (std::size_t i = 0; i < max_passes; ++i) {
        bool c1 = expand_rate_of_from_rate_rules(model);
        bool c2 = expand_rate_of_from_simple_reactions(model);
        if (!c1 && !c2) break;
    }
}

// ---------------------------------------------------------------------------
// Delay lowering & delayed read symbols
// ---------------------------------------------------------------------------

std::string strip_rate_of_marker(std::string s) {
    std::string m(kRateOfMarker);
    std::size_t pos = 0;
    while ((pos = s.find(m, pos)) != std::string::npos) {
        s.erase(pos, m.size());
    }
    return s;
}

std::unordered_set<std::string> delayed_read_symbols(const SBMLModel& model) {
    std::vector<std::string> exprs;
    for (const auto& r : model.rules) exprs.push_back(r.math);
    for (const auto& ia : model.initial_assignments) exprs.push_back(ia.math);
    for (const auto& [_, fn] : model.function_definitions) exprs.push_back(fn.math);
    for (const auto& [_, rxn] : model.reactions) {
        if (rxn.kinetic_law.has_value()) exprs.push_back(rxn.kinetic_law->math);
    }
    for (const auto& ev : model.events) {
        exprs.push_back(ev.trigger);
        if (ev.delay.has_value()) exprs.push_back(*ev.delay);
        if (ev.priority.has_value()) exprs.push_back(*ev.priority);
        for (const auto& ea : ev.assignments) exprs.push_back(ea.math);
    }

    std::unordered_set<std::string> syms;
    for (const auto& expr : exprs) {
        for (std::size_t i = 0; i < expr.size(); ++i) {
            if (i + 5 < expr.size() && (i == 0 || !is_ident_cont(expr[i - 1])) &&
                ascii_lower(std::string_view(expr).substr(i, 5)) == "delay") {
                std::size_t j = i + 5;
                while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) ++j;
                if (j >= expr.size() || expr[j] != '(') continue;
                int depth = 1;
                std::size_t sep = std::string::npos;
                std::size_t close = std::string::npos;
                for (std::size_t k = j + 1; k < expr.size(); ++k) {
                    if (expr[k] == '(') ++depth;
                    else if (expr[k] == ')') {
                        --depth;
                        if (depth == 0) { close = k; break; }
                    } else if (expr[k] == ',' && depth == 1 && sep == std::string::npos) {
                        sep = k;
                    }
                }
                if (close == std::string::npos) continue;
                if (sep == std::string::npos) sep = close;
                std::string_view first = std::string_view(expr).substr(j + 1, sep - (j + 1));
                for (const auto& id : find_identifiers(first)) {
                    syms.insert(standardize_name(id));
                }
            }
        }
    }
    return syms;
}

void lower_delays_of_static_expressions(SBMLModel& model) {
    auto has_marker = [](std::string_view s) {
        if (s.find(kRateOfMarker) != std::string_view::npos) return true;
        return ascii_lower(s).find("delay") != std::string::npos;
    };
    bool any = false;
    for (const auto& r : model.rules) if (has_marker(r.math)) { any = true; break; }
    if (!any) for (const auto& [_, rxn] : model.reactions) if (rxn.kinetic_law && has_marker(rxn.kinetic_law->math)) { any = true; break; }
    if (!any) for (const auto& ev : model.events) {
        if (has_marker(ev.trigger) || (ev.delay && has_marker(*ev.delay)) || (ev.priority && has_marker(*ev.priority))) { any = true; break; }
        for (const auto& ea : ev.assignments) if (has_marker(ea.math)) { any = true; break; }
        if (any) break;
    }
    if (!any) for (const auto& ia : model.initial_assignments) if (has_marker(ia.math)) { any = true; break; }
    if (!any) for (const auto& [_, fn] : model.function_definitions) if (has_marker(fn.math)) { any = true; break; }
    if (!any) return;

    std::unordered_set<std::string> controlled;
    for (const auto& r : model.rules) if (r.variable) controlled.insert(standardize_name(*r.variable));
    for (const auto& ev : model.events) for (const auto& ea : ev.assignments) if (!ea.variable.empty()) controlled.insert(standardize_name(ea.variable));
    for (const auto& ia : model.initial_assignments) if (!ia.symbol.empty()) controlled.insert(standardize_name(ia.symbol));

    std::unordered_set<std::string> algebraic_symbols;
    for (const auto& r : model.rules) if (r.type == "algebraic") for (const auto& n : find_identifiers(r.math)) algebraic_symbols.insert(standardize_name(n));

    std::unordered_set<std::string> intrinsic_fns = {
        "abs", "acos", "acosh", "and", "asin", "asinh", "atan", "atanh",
        "ceil", "cos", "cosh", "cot", "csc", "exp", "floor", "gcd",
        "if", "lcm", "ln", "log", "log10", "max", "min", "not", "or",
        "piecewise_undefined", "pow", "power", "quotient", "rem", "root",
        "sec", "sin", "sinh", "sqrt", "tan", "tanh", "xor"
    };
    for (const auto& [fn_id, _] : model.function_definitions) intrinsic_fns.insert(ascii_lower(fn_id));

    std::unordered_map<std::string, double> static_symbols;
    for (const auto& [pid, p] : model.parameters) {
        if (p.constant || controlled.count(standardize_name(pid)) == 0) static_symbols[pid] = p.value;
    }
    for (const auto& [cid, c] : model.compartments) {
        if (c.constant || controlled.count(standardize_name(cid)) == 0) static_symbols[cid] = c.size;
    }

    std::unordered_map<std::string, std::string> assignment_exprs;
    std::unordered_set<std::string> ambiguous_assign;
    for (const auto& r : model.rules) {
        if (r.type != "assignment" || !r.variable.has_value()) continue;
        std::string key = standardize_name(*r.variable);
        if (assignment_exprs.count(key)) ambiguous_assign.insert(key);
        else assignment_exprs[key] = r.math;
    }
    for (const auto& k : ambiguous_assign) assignment_exprs.erase(k);

    auto is_static = [&](const std::string& expr, const std::unordered_set<std::string>& extra_static) -> bool {
        for (const auto& id : find_identifiers(expr)) {
            std::string key = standardize_name(id);
            if (extra_static.count(key) > 0) continue;
            if (key == "time" || key == "avogadro") return false;
            if (intrinsic_fns.count(ascii_lower(id)) > 0) continue;
            if (algebraic_symbols.count(key) > 0) return false;
            bool matched = false;
            for (const auto& [pid, p] : model.parameters) {
                if (standardize_name(pid) == key) {
                    if (!p.constant && controlled.count(key) > 0) return false;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            for (const auto& [cid, c] : model.compartments) {
                if (standardize_name(cid) == key) {
                    if (!c.constant && controlled.count(key) > 0) return false;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            for (const auto& [sid, sp] : model.species) {
                if (standardize_name(sid) == key) {
                    auto cit = model.compartments.find(sp.compartment);
                    if ((sp.constant || sp.boundary_condition) && controlled.count(key) == 0 &&
                        cit != model.compartments.end() && cit->second.constant) {
                        matched = true;
                        break;
                    }
                    return false;
                }
            }
            if (!matched) return false;
        }
        return true;
    };

    std::function<std::optional<std::string>(const std::string&, const std::vector<std::string>&, const std::unordered_set<std::string>&)> time_expression =
        [&](const std::string& expr, const std::vector<std::string>& stack,
            const std::unordered_set<std::string>& extra_static) -> std::optional<std::string> {
            std::string result = expr;
            std::vector<std::string> seen;
            for (const auto& id : find_identifiers(expr)) {
                if (std::find(seen.begin(), seen.end(), id) == seen.end()) seen.push_back(id);
            }
            for (const auto& id : seen) {
                std::string key = standardize_name(id);
                if (ascii_lower(id) == "time" || intrinsic_fns.count(ascii_lower(id)) > 0) continue;
                auto it = assignment_exprs.find(key);
                if (it != assignment_exprs.end()) {
                    if (std::find(stack.begin(), stack.end(), key) != stack.end()) return std::nullopt;
                    std::vector<std::string> ns = stack;
                    ns.push_back(key);
                    auto expanded = time_expression(it->second, ns, extra_static);
                    if (!expanded.has_value()) return std::nullopt;
                    result = replace_identifier_token(result, id, "(" + *expanded + ")");
                    continue;
                }
                if (!is_static(id, extra_static)) return std::nullopt;
            }
            return result;
        };

    auto is_nonnegative_time_delay = [&](const std::string& expr,
                                         const std::unordered_set<std::string>& extra_static,
                                         const std::unordered_map<std::string, double>& extra_symbols) -> bool {
        auto expanded = time_expression(expr, {}, extra_static);
        if (!expanded.has_value()) return false;
        std::string err;
        MathExprPtr node = parse_math_expr(*expanded, &err);
        if (!node) return false;
        auto syms = static_symbols;
        for (const auto& [k, v] : extra_symbols) syms[k] = v;

        std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> affine_time =
            [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
                if (!n) return std::nullopt;
                if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                    if (ascii_lower(sym->name) == "time") return std::pair<double, double>{1.0, 0.0};
                }
                {
                    std::string rendered = render_math_ast(n);
                    bool mentions_time = false;
                    for (const auto& id : find_identifiers(rendered)) {
                        if (standardize_name(id) == "time") { mentions_time = true; break; }
                    }
                    if (!mentions_time) {
                        if (auto c = evaluate_static_arithmetic(rendered, syms, &model.function_definitions)) {
                            return std::pair<double, double>{0.0, *c};
                        }
                    }
                }
                if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                    if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                    auto inner = affine_time(un->operand);
                    if (!inner) return std::nullopt;
                    double f = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                    return std::pair<double, double>{f * inner->first, f * inner->second};
                }
                if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                    auto l = affine_time(bin->left);
                    auto r = affine_time(bin->right);
                    if (!l || !r) return std::nullopt;
                    if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                        double s = (bin->op == BinOpKind::Sub) ? -1.0 : 1.0;
                        return std::pair<double, double>{l->first + s * r->first, l->second + s * r->second};
                    }
                    if (bin->op == BinOpKind::Mul) {
                        if (l->first == 0.0) return std::pair<double, double>{r->first * l->second, r->second * l->second};
                        if (r->first == 0.0) return std::pair<double, double>{l->first * r->second, l->second * r->second};
                    }
                    if (bin->op == BinOpKind::Div && r->first == 0.0 && r->second > 0.0) {
                        return std::pair<double, double>{l->first / r->second, l->second / r->second};
                    }
                }
                return std::nullopt;
            };

        auto coeffs = affine_time(node);
        return coeffs.has_value() && coeffs->first >= 0.0 && coeffs->second >= 0.0;
    };

    std::unordered_map<std::string, const SBMLRule*> rate_rules;
    std::unordered_set<std::string> ambig_rr;
    for (const auto& r : model.rules) {
        if (r.type != "rate" || !r.variable.has_value()) continue;
        std::string key = standardize_name(*r.variable);
        if (rate_rules.count(key)) ambig_rr.insert(key);
        else rate_rules[key] = &r;
    }
    for (const auto& k : ambig_rr) rate_rules.erase(k);

    std::unordered_set<std::string> ev_targets;
    for (const auto& ev : model.events) for (const auto& ea : ev.assignments) if (!ea.variable.empty()) ev_targets.insert(standardize_name(ea.variable));
    std::unordered_set<std::string> ia_targets;
    for (const auto& ia : model.initial_assignments) if (!ia.symbol.empty()) ia_targets.insert(standardize_name(ia.symbol));

    std::unordered_map<std::string, std::pair<double, double>> reaction_rate_rules;
    for (const auto& [sid, sp] : model.species) {
        if (sp.boundary_condition) continue;
        double conv = 1.0;
        std::optional<std::string> fid = sp.conversion_factor.has_value() ? sp.conversion_factor : model.conversion_factor;
        bool bad = false;
        if (fid.has_value() && !fid->empty()) {
            const SBMLParameter* cp = nullptr;
            std::string fkey = standardize_name(*fid);
            for (const auto& [pn, pv] : model.parameters) {
                if (standardize_name(pn) == fkey) { cp = &pv; break; }
            }
            if (!cp || !cp->constant) bad = true;
            else conv = cp->value;
        }
        if (bad) continue;
        auto cit = model.compartments.find(sp.compartment);
        if (cit == model.compartments.end() || !cit->second.constant || cit->second.size <= 0.0) continue;

        double coeff_sum = 0.0, offset_sum = 0.0;
        bool affected = false, ok = true;
        std::string target = standardize_name(sid);

        for (const auto& [_, rxn] : model.reactions) {
            double net = 0.0;
            auto accum = [&](const std::vector<SBMLSpeciesReference>& refs, double s) {
                for (const auto& ref : refs) {
                    if (standardize_name(ref.species) != target) continue;
                    if (ref.variable_stoichiometry || !std::isfinite(ref.stoichiometry) || ref.stoichiometry < 0.0) {
                        ok = false; return;
                    }
                    net += s * ref.stoichiometry;
                }
            };
            accum(rxn.reactants, -1.0);
            accum(rxn.products, 1.0);
            if (!ok) break;
            if (net == 0.0) continue;
            affected = true;
            if (!rxn.kinetic_law.has_value()) { ok = false; break; }
            auto syms = static_symbols;
            for (const auto& lp : rxn.kinetic_law->local_parameters) {
                if (!lp.id.empty()) syms[lp.id] = lp.value;
            }
            std::string err;
            MathExprPtr expr_ast = parse_math_expr(rxn.kinetic_law->math, &err);
            if (!expr_ast) { ok = false; break; }

            std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> affine =
                [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
                    if (!n) return std::nullopt;
                    if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                        if (standardize_name(sym->name) == target) return std::pair<double, double>{1.0, 0.0};
                    }
                    if (auto st = evaluate_static_arithmetic(render_math_ast(n), syms, &model.function_definitions)) {
                        return std::pair<double, double>{0.0, *st};
                    }
                    if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                        if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                        auto inner = affine(un->operand);
                        if (!inner) return std::nullopt;
                        double f = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                        return std::pair<double, double>{f * inner->first, f * inner->second};
                    }
                    if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                        auto l = affine(bin->left);
                        auto r = affine(bin->right);
                        if (!l || !r) return std::nullopt;
                        if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                            double s = (bin->op == BinOpKind::Sub) ? -1.0 : 1.0;
                            return std::pair<double, double>{l->first + s * r->first, l->second + s * r->second};
                        }
                        if (bin->op == BinOpKind::Mul) {
                            if (l->first == 0.0) return std::pair<double, double>{r->first * l->second, r->second * l->second};
                            if (r->first == 0.0) return std::pair<double, double>{l->first * r->second, l->second * r->second};
                        }
                        if (bin->op == BinOpKind::Div && r->first == 0.0 && r->second != 0.0) {
                            return std::pair<double, double>{l->first / r->second, l->second / r->second};
                        }
                    }
                    return std::nullopt;
                };
            auto flux = affine(expr_ast);
            if (!flux.has_value()) { ok = false; break; }
            coeff_sum += net * flux->first * conv;
            offset_sum += net * flux->second * conv;
        }
        if (ok && affected) {
            if (!sp.has_only_substance_units) {
                coeff_sum /= cit->second.size;
                offset_sum /= cit->second.size;
            }
            if (std::isfinite(coeff_sum) && std::isfinite(offset_sum)) {
                reaction_rate_rules[target] = {coeff_sum, offset_sum};
            }
        }
    }

    auto delayed_constant_rate = [&](const std::string& val_str, const std::string& duration) -> std::optional<std::string> {
        std::string key = standardize_name(val_str);
        auto rrit = rate_rules.find(key);
        const SBMLRule* rule = (rrit != rate_rules.end()) ? rrit->second : nullptr;
        if (ambig_rr.count(key) > 0 || ev_targets.count(key) > 0 || ia_targets.count(key) > 0) return std::nullopt;

        std::optional<double> initial;
        for (const auto& [pn, pv] : model.parameters) {
            if (standardize_name(pn) == key) { initial = pv.value; break; }
        }
        if (!initial.has_value()) {
            for (const auto& [cn, cv] : model.compartments) {
                if (standardize_name(cn) == key) { initial = cv.size; break; }
            }
        }
        const SBMLSpecies* sp_ptr = nullptr;
        std::optional<std::pair<double, double>> slope;
        if (!initial.has_value()) {
            for (const auto& [sn, sv] : model.species) {
                if (standardize_name(sn) == key) { sp_ptr = &sv; break; }
            }
            if (sp_ptr) {
                auto cit = model.compartments.find(sp_ptr->compartment);
                if (cit == model.compartments.end() || cit->second.size <= 0.0) return std::nullopt;
                if (sp_ptr->has_only_substance_units) initial = sp_ptr->initial_amount;
                else if (sp_ptr->initial_concentration_set.value_or(false)) initial = sp_ptr->initial_concentration;
                else initial = sp_ptr->initial_amount / cit->second.size;
                if (!rule) {
                    if (auto sit = reaction_rate_rules.find(key); sit != reaction_rate_rules.end()) slope = sit->second;
                }
            }
        }
        if (!initial.has_value()) return std::nullopt;

        double linear_c = 0.0, offset_c = 0.0;
        if (rule) {
            std::string err;
            MathExprPtr ast_node = parse_math_expr(rule->math, &err);
            if (!ast_node) return std::nullopt;
            std::function<std::optional<std::pair<double, double>>(const MathExprPtr&)> affine =
                [&](const MathExprPtr& n) -> std::optional<std::pair<double, double>> {
                    if (!n) return std::nullopt;
                    if (const auto* sym = std::get_if<SymbolExpr>(&n->node)) {
                        if (standardize_name(sym->name) == key) return std::pair<double, double>{1.0, 0.0};
                    }
                    if (auto st = evaluate_static_arithmetic(render_math_ast(n), static_symbols, &model.function_definitions)) {
                        return std::pair<double, double>{0.0, *st};
                    }
                    if (const auto* un = std::get_if<UnaryOpExpr>(&n->node)) {
                        if (un->op != UnaryOpKind::Plus && un->op != UnaryOpKind::Minus) return std::nullopt;
                        auto inner = affine(un->operand);
                        if (!inner) return std::nullopt;
                        double f = (un->op == UnaryOpKind::Minus) ? -1.0 : 1.0;
                        return std::pair<double, double>{f * inner->first, f * inner->second};
                    }
                    if (const auto* bin = std::get_if<BinOpExpr>(&n->node)) {
                        auto l = affine(bin->left);
                        auto r = affine(bin->right);
                        if (!l || !r) return std::nullopt;
                        if (bin->op == BinOpKind::Add || bin->op == BinOpKind::Sub) {
                            double s = (bin->op == BinOpKind::Sub) ? -1.0 : 1.0;
                            return std::pair<double, double>{l->first + s * r->first, l->second + s * r->second};
                        }
                        if (bin->op == BinOpKind::Mul) {
                            if (l->first == 0.0) return std::pair<double, double>{r->first * l->second, r->second * l->second};
                            if (r->first == 0.0) return std::pair<double, double>{l->first * r->second, l->second * r->second};
                        }
                        if (bin->op == BinOpKind::Div && r->first == 0.0 && r->second != 0.0) {
                            return std::pair<double, double>{l->first / r->second, l->second / r->second};
                        }
                    }
                    return std::nullopt;
                };
            auto deriv = affine(ast_node);
            if (!deriv) return std::nullopt;
            linear_c = deriv->first;
            offset_c = deriv->second;
        } else if (sp_ptr && slope.has_value()) {
            linear_c = slope->first;
            offset_c = slope->second;
        } else {
            return std::nullopt;
        }
        std::string shifted_time = "(time - (" + duration + "))";
        std::string evolved;
        if (linear_c == 0.0) {
            evolved = format_15g(*initial) + " + (" + format_15g(offset_c) + ") * " + shifted_time;
        } else {
            double eq = offset_c / linear_c;
            evolved = "(" + format_15g(*initial) + " + (" + format_15g(eq) + ")) * exp((" +
                      format_15g(linear_c) + ") * " + shifted_time + ") - (" + format_15g(eq) + ")";
        }
        return "if(" + shifted_time + " <= 0, " + format_15g(*initial) + ", " + evolved + ")";
    };

    std::function<std::string(std::string_view, const std::unordered_set<std::string>&, const std::unordered_map<std::string, double>&, bool)> replace_delays =
        [&](std::string_view expr_sv, const std::unordered_set<std::string>& extra_static,
            const std::unordered_map<std::string, double>& extra_symbols, bool lower_affine_history) -> std::string {
            std::string expression(expr_sv);
            std::string result;
            std::size_t cursor = 0;
            while (cursor < expression.size()) {
                std::size_t found = std::string::npos;
                std::size_t open_paren = std::string::npos;
                for (std::size_t i = cursor; i + 5 < expression.size(); ++i) {
                    if ((i == 0 || !is_ident_cont(expression[i - 1])) &&
                        ascii_lower(std::string_view(expression).substr(i, 5)) == "delay") {
                        std::size_t j = i + 5;
                        while (j < expression.size() && std::isspace(static_cast<unsigned char>(expression[j]))) ++j;
                        if (j < expression.size() && expression[j] == '(') {
                            found = i;
                            open_paren = j;
                            break;
                        }
                    }
                }
                if (found == std::string::npos) {
                    result.append(expression, cursor, expression.size() - cursor);
                    break;
                }
                int depth = 1;
                std::size_t sep = std::string::npos;
                std::size_t close = std::string::npos;
                for (std::size_t i = open_paren + 1; i < expression.size(); ++i) {
                    if (expression[i] == '(') ++depth;
                    else if (expression[i] == ')') {
                        --depth;
                        if (depth == 0) { close = i; break; }
                    } else if (expression[i] == ',' && depth == 1 && sep == std::string::npos) {
                        sep = i;
                    }
                }
                if (close == std::string::npos || sep == std::string::npos) {
                    result.append(expression, cursor, expression.size() - cursor);
                    break;
                }
                std::string first = replace_delays(
                    trim_copy(std::string_view(expression).substr(open_paren + 1, sep - (open_paren + 1))),
                    extra_static, extra_symbols, lower_affine_history);
                std::string second = replace_delays(
                    trim_copy(std::string_view(expression).substr(sep + 1, close - (sep + 1))),
                    extra_static, extra_symbols, lower_affine_history);
                bool zero_delay = false;
                {
                    char* ep = nullptr;
                    double d = std::strtod(second.c_str(), &ep);
                    if (ep != second.c_str() && *ep == '\0' && d == 0.0) zero_delay = true;
                }

                std::optional<std::string> shifted;
                auto delay_syms = static_symbols;
                for (const auto& [k, v] : extra_symbols) delay_syms[k] = v;
                auto delay_val = evaluate_static_arithmetic(second, delay_syms, &model.function_definitions);
                bool nonneg_time_delay = is_nonnegative_time_delay(second, extra_static, extra_symbols);
                if (!zero_delay &&
                    ((delay_val.has_value() && *delay_val >= 0.0) || nonneg_time_delay) &&
                    (is_static(second, extra_static) || nonneg_time_delay)) {
                    std::optional<std::string> rate_of_body;
                    {
                        std::string ft = trim_copy(first);
                        std::string m(kRateOfMarker);
                        if (ft.rfind(m, 0) == 0) {
                            std::string body = trim_copy(ft.substr(m.size()));
                            if (body.size() >= 2 && body.front() == '(' && body.back() == ')') {
                                rate_of_body = body.substr(1, body.size() - 2);
                            }
                        }
                    }
                    std::string delayed_expr = rate_of_body.has_value() ? *rate_of_body : first;
                    std::unordered_set<std::string> delayed_syms;
                    for (const auto& id : find_identifiers(delayed_expr)) delayed_syms.insert(standardize_name(id));
                    bool defer_affine = !lower_affine_history && [&]() {
                        for (const auto& ds : delayed_syms) {
                            if (rate_rules.count(ds) > 0 || reaction_rate_rules.count(ds) > 0) return true;
                        }
                        return false;
                    }();
                    std::optional<std::string> expanded_first = defer_affine
                        ? std::nullopt : time_expression(delayed_expr, {}, extra_static);
                    if (expanded_first.has_value() && contains_identifier_token(ascii_lower(*expanded_first), "time")) {
                        std::string shifted_time = "(time - (" + second + "))";
                        shifted = replace_identifier_token(*expanded_first, "time", shifted_time, true);
                    }
                    if (!shifted.has_value()) {
                        std::vector<std::string> ids;
                        for (const auto& id : find_identifiers(delayed_expr)) {
                            if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
                        }
                        std::vector<std::string> dynamic;
                        for (const auto& id : ids) {
                            std::string kn = standardize_name(id);
                            if (rate_rules.count(kn) > 0 || reaction_rate_rules.count(kn) > 0) dynamic.push_back(id);
                        }
                        bool safe = !dynamic.empty() && lower_affine_history;
                        for (const auto& id : ids) {
                            if (std::find(dynamic.begin(), dynamic.end(), id) != dynamic.end() ||
                                is_static(id, extra_static)) {
                                continue;
                            }
                            safe = false;
                            break;
                        }
                        if (safe) {
                            std::string shifted_expr = delayed_expr;
                            for (const auto& id : dynamic) {
                                auto hist = delayed_constant_rate(id, second);
                                if (!hist.has_value()) { safe = false; break; }
                                shifted_expr = replace_identifier_token(shifted_expr, id, "(" + *hist + ")");
                            }
                            if (safe) shifted = std::move(shifted_expr);
                        } else if (lower_affine_history) {
                            bool single_id = !first.empty() && is_ident_start(first[0]);
                            for (std::size_t k = 1; k < first.size() && single_id; ++k) {
                                if (!is_ident_cont(first[k])) single_id = false;
                            }
                            if (single_id) shifted = delayed_constant_rate(first, second);
                        }
                    }
                    if (shifted.has_value() && rate_of_body.has_value()) {
                        shifted = "if(time < (" + second + "), 0, " + *shifted + ")";
                    }
                }
                result.append(expression, cursor, found - cursor);
                if (zero_delay || is_static(first, extra_static)) {
                    result += first;
                } else if (shifted.has_value()) {
                    result += *shifted;
                } else {
                    result += "delay(" + first + ", " + second + ")";
                }
                cursor = close + 1;
            }
            return result;
        };

    std::unordered_set<std::string> empty_set;
    std::unordered_map<std::string, double> empty_map;
    for (auto& [_, rxn] : model.reactions) {
        if (!rxn.kinetic_law.has_value()) continue;
        std::unordered_set<std::string> local_names;
        std::unordered_map<std::string, double> local_vals;
        for (const auto& lp : rxn.kinetic_law->local_parameters) {
            if (!lp.id.empty()) {
                local_names.insert(standardize_name(lp.id));
                if (std::isfinite(lp.value)) local_vals[lp.id] = lp.value;
            }
        }
        rxn.kinetic_law->math = strip_rate_of_marker(
            replace_delays(rxn.kinetic_law->math, local_names, local_vals, true));
    }
    for (auto& r : model.rules) r.math = strip_rate_of_marker(replace_delays(r.math, empty_set, empty_map, true));
    for (auto& [_, fn] : model.function_definitions) fn.math = strip_rate_of_marker(replace_delays(fn.math, empty_set, empty_map, true));
    for (auto& ev : model.events) {
        ev.trigger = strip_rate_of_marker(replace_delays(ev.trigger, empty_set, empty_map, false));
        if (ev.delay.has_value()) ev.delay = strip_rate_of_marker(replace_delays(*ev.delay, empty_set, empty_map, true));
        if (ev.priority.has_value()) ev.priority = strip_rate_of_marker(replace_delays(*ev.priority, empty_set, empty_map, true));
        for (auto& ea : ev.assignments) ea.math = strip_rate_of_marker(replace_delays(ea.math, empty_set, empty_map, false));
    }
    for (auto& ia : model.initial_assignments) ia.math = strip_rate_of_marker(replace_delays(ia.math, empty_set, empty_map, true));

    bool has_remaining_delay = false;
    auto check_delay = [&](std::string_view s) {
        std::string low = ascii_lower(s);
        for (std::size_t i = 0; i + 5 < low.size(); ++i) {
            if ((i == 0 || !is_ident_cont(low[i - 1])) && low.substr(i, 5) == "delay") {
                std::size_t j = i + 5;
                while (j < low.size() && std::isspace(static_cast<unsigned char>(low[j]))) ++j;
                if (j < low.size() && low[j] == '(') { has_remaining_delay = true; return; }
            }
        }
    };
    for (const auto& r : model.rules) check_delay(r.math);
    for (const auto& [_, fn] : model.function_definitions) check_delay(fn.math);
    for (const auto& ia : model.initial_assignments) check_delay(ia.math);
    for (const auto& [_, rxn] : model.reactions) if (rxn.kinetic_law) check_delay(rxn.kinetic_law->math);
    for (const auto& ev : model.events) {
        check_delay(ev.trigger);
        if (ev.delay) check_delay(*ev.delay);
        if (ev.priority) check_delay(*ev.priority);
        for (const auto& ea : ev.assignments) check_delay(ea.math);
    }
    if (!has_remaining_delay) {
        model.import_warnings.erase(
            std::remove_if(model.import_warnings.begin(), model.import_warnings.end(),
                           [](const SBMLImportWarning& w) {
                               return w.category == "mathml" &&
                                      ascii_lower(w.message).find("delay") != std::string::npos;
                           }),
            model.import_warnings.end());
    }
}

// ---------------------------------------------------------------------------
// Initial-value / t=0 folding passes
// ---------------------------------------------------------------------------

std::unordered_map<std::string, double> resolve_t0_initial_symbols(const SBMLModel& model, bool include_species) {
    std::unordered_map<std::string, int> ia_counts;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_counts[standardize_name(ia.symbol)] += 1;
    }
    std::unordered_map<std::string, int> ar_counts;
    for (const auto& r : model.rules) {
        if (r.type == "assignment" && r.variable.has_value()) ar_counts[standardize_name(*r.variable)] += 1;
    }
    std::unordered_set<std::string> overridden_keys;
    for (const auto& [k, _] : ia_counts) overridden_keys.insert(k);
    for (const auto& [k, _] : ar_counts) overridden_keys.insert(k);

    std::unordered_set<std::string> alg_symbol_keys;
    for (const auto& r : model.rules) {
        if (r.type == "algebraic" && !r.math.empty()) {
            for (const auto& tok : find_identifiers(r.math)) alg_symbol_keys.insert(standardize_name(tok));
        }
    }
    std::unordered_set<std::string> std_species_ids;
    for (const auto& [sid, _] : model.species) std_species_ids.insert(standardize_name(sid));

    std::unordered_map<std::string, double> base_symbols{{"time", 0.0}};
    for (const auto& [pid, p] : model.parameters) {
        std::string norm = standardize_name(pid);
        if (overridden_keys.count(norm) > 0) continue;
        if (!p.constant && alg_symbol_keys.count(norm) > 0) continue;
        if (!(p.value_set || p.constant)) continue;
        if (std::isfinite(p.value)) {
            base_symbols[pid] = p.value;
            base_symbols[norm] = p.value;
        }
    }
    for (const auto& [cid, c] : model.compartments) {
        std::string norm = standardize_name(cid);
        if (overridden_keys.count(norm) > 0) continue;
        if (!c.constant && alg_symbol_keys.count(norm) > 0) continue;
        if (std::isfinite(c.size)) {
            base_symbols[cid] = c.size;
            base_symbols[norm] = c.size;
        }
    }
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                std::string rid = ref.id.value_or("");
                if (rid.empty() || !ref.stoichiometry_math.empty()) continue;
                std::string norm = standardize_name(rid);
                if (overridden_keys.count(norm) > 0 || alg_symbol_keys.count(norm) > 0) continue;
                if (base_symbols.count(rid) > 0 || base_symbols.count(norm) > 0) continue;
                if (std::isfinite(ref.stoichiometry)) {
                    base_symbols[rid] = ref.stoichiometry;
                    base_symbols[norm] = ref.stoichiometry;
                }
            }
        }
    }

    std::unordered_map<std::string, double> species_vals, rule_vals, ia_vals, rxn_vals;
    auto merged = [&]() {
        auto view = base_symbols;
        for (const auto& [k, v] : rxn_vals) view.try_emplace(k, v);
        for (const auto& [k, v] : species_vals) view[k] = v;
        for (const auto& [k, v] : rule_vals) view[k] = v;
        for (const auto& [k, v] : ia_vals) view[k] = v;
        return view;
    };

    std::size_t max_passes =
        model.initial_assignments.size() + model.rules.size() + model.species.size() +
        model.reactions.size() + 2;
    for (std::size_t pass = 0; pass < max_passes; ++pass) {
        bool progressed = false;
        if (include_species) {
            auto view = merged();
            for (const auto& [sid, sp] : model.species) {
                std::string norm = standardize_name(sid);
                if (overridden_keys.count(norm) > 0 || (!sp.constant && alg_symbol_keys.count(norm) > 0) ||
                    species_vals.count(sid) > 0) {
                    continue;
                }
                std::optional<double> comp_size;
                if (sp.compartment.empty()) {
                    comp_size = 1.0;
                } else {
                    auto cit = model.compartments.find(sp.compartment);
                    if (cit != model.compartments.end() && cit->second.spatial_dimensions == 0.0) {
                        comp_size = 1.0;
                    } else if (auto it = view.find(sp.compartment); it != view.end()) {
                        comp_size = it->second;
                    } else if (auto it2 = view.find(standardize_name(sp.compartment)); it2 != view.end()) {
                        comp_size = it2->second;
                    }
                }
                std::optional<double> sp_val;
                if (sp.has_only_substance_units) {
                    if (sp.initial_amount_set.value_or(false) && std::isfinite(sp.initial_amount)) {
                        sp_val = sp.initial_amount;
                    } else if (sp.initial_concentration_set.value_or(false) &&
                               std::isfinite(sp.initial_concentration) && comp_size.has_value()) {
                        sp_val = sp.initial_concentration * (*comp_size);
                    }
                } else {
                    if (sp.initial_concentration_set.value_or(false) && std::isfinite(sp.initial_concentration)) {
                        sp_val = sp.initial_concentration;
                    } else if (sp.initial_amount_set.value_or(false) && std::isfinite(sp.initial_amount) &&
                               comp_size.has_value() && *comp_size != 0.0) {
                        sp_val = sp.initial_amount / (*comp_size);
                    }
                }
                if (sp_val.has_value() && std::isfinite(*sp_val)) {
                    species_vals[sid] = *sp_val;
                    species_vals[norm] = *sp_val;
                    progressed = true;
                }
            }
        }

        for (const auto& r : model.rules) {
            if (r.type != "assignment" || !r.variable.has_value()) continue;
            const std::string& var = *r.variable;
            std::string norm = standardize_name(var);
            if (ar_counts[norm] != 1) continue;
            if (!include_species && (model.species.contains(var) || std_species_ids.count(norm) > 0)) continue;
            auto val = evaluate_static_arithmetic(r.math, merged(), &model.function_definitions);
            if (!val.has_value() || !std::isfinite(*val)) continue;
            auto it1 = rule_vals.find(var);
            auto it2 = rule_vals.find(norm);
            if (it1 == rule_vals.end() || it1->second != *val || it2 == rule_vals.end() || it2->second != *val) {
                rule_vals[var] = *val;
                rule_vals[norm] = *val;
                progressed = true;
            }
        }

        for (const auto& ia : model.initial_assignments) {
            if (ia.symbol.empty()) continue;
            std::string norm = standardize_name(ia.symbol);
            if (ia_counts[norm] != 1) continue;
            if (!include_species && (model.species.contains(ia.symbol) || std_species_ids.count(norm) > 0)) continue;
            auto val = evaluate_static_arithmetic(ia.math, merged(), &model.function_definitions);
            if (!val.has_value() || !std::isfinite(*val)) continue;
            auto it1 = ia_vals.find(ia.symbol);
            auto it2 = ia_vals.find(norm);
            if (it1 == ia_vals.end() || it1->second != *val || it2 == ia_vals.end() || it2->second != *val) {
                ia_vals[ia.symbol] = *val;
                ia_vals[norm] = *val;
                progressed = true;
            }
        }

        if (!model.reactions.empty()) {
            auto view = merged();
            for (const auto& [rxn_id, rxn] : model.reactions) {
                if (!rxn.kinetic_law.has_value() || rxn.kinetic_law->math.empty()) continue;
                if (model.parameters.contains(rxn_id) || model.compartments.contains(rxn_id) ||
                    model.species.contains(rxn_id)) {
                    continue;
                }
                const auto* syms_ptr = &view;
                std::unordered_map<std::string, double> local_syms;
                if (!rxn.kinetic_law->local_parameters.empty()) {
                    local_syms = view;
                    for (const auto& lp : rxn.kinetic_law->local_parameters) {
                        if (std::isfinite(lp.value)) {
                            local_syms[lp.id] = lp.value;
                            local_syms[standardize_name(lp.id)] = lp.value;
                        }
                    }
                    syms_ptr = &local_syms;
                }
                auto val = evaluate_static_arithmetic(
                    rxn.kinetic_law->math, *syms_ptr, &model.function_definitions);
                if (!val.has_value() || !std::isfinite(*val)) continue;
                std::string norm = standardize_name(rxn_id);
                auto it1 = rxn_vals.find(rxn_id);
                auto it2 = rxn_vals.find(norm);
                if (it1 == rxn_vals.end() || it1->second != *val ||
                    it2 == rxn_vals.end() || it2->second != *val) {
                    rxn_vals[rxn_id] = *val;
                    rxn_vals[norm] = *val;
                    progressed = true;
                }
            }
        }

        if (!progressed) break;
    }
    return merged();
}

void fold_static_compartment_initial_assignments(SBMLModel& model) {
    if (model.initial_assignments.empty()) return;
    std::unordered_set<std::string> ar_targets;
    for (const auto& r : model.rules) {
        if (r.type == "assignment" && r.variable.has_value()) ar_targets.insert(*r.variable);
    }
    std::unordered_set<std::string> ev_targets;
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) ev_targets.insert(ea.variable);
        }
    }
    std::unordered_map<std::string, int> ia_counts;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_counts[standardize_name(ia.symbol)] += 1;
    }
    std::vector<const SBMLInitialAssignment*> pending;
    for (const auto& ia : model.initial_assignments) {
        if (!model.compartments.contains(ia.symbol)) continue;
        if (ar_targets.count(ia.symbol) > 0 || ev_targets.count(ia.symbol) > 0) continue;
        if (ia_counts[standardize_name(ia.symbol)] != 1) continue;
        pending.push_back(&ia);
    }
    if (pending.empty()) return;
    auto symbols = resolve_t0_initial_symbols(model, true);
    for (const auto* ia : pending) {
        if (ia->math.empty()) continue;
        auto it = symbols.find(ia->symbol);
        if (it == symbols.end() || !std::isfinite(it->second)) continue;
        model.compartments[ia->symbol].size = it->second;
        model.compartments[ia->symbol].size_set = true;
    }
}

void fold_static_species_assignments(SBMLModel& model) {
    std::vector<std::size_t> ar_indices;
    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        const auto& r = model.rules[i];
        if (r.type == "assignment" && r.variable.has_value() &&
            model.species.contains(*r.variable) && !r.math.empty()) {
            ar_indices.push_back(i);
        }
    }
    if (ar_indices.empty()) return;

    std::unordered_set<std::string> controlled;
    for (const auto& r : model.rules) if (r.variable) controlled.insert(*r.variable);
    for (const auto& ev : model.events) for (const auto& ea : ev.assignments) if (!ea.variable.empty()) controlled.insert(ea.variable);
    for (const auto& ia : model.initial_assignments) if (!ia.symbol.empty()) controlled.insert(ia.symbol);

    std::unordered_map<std::string, double> symbols;
    for (const auto& [pid, p] : model.parameters) {
        if (!p.constant || controlled.count(pid) > 0) continue;
        if (std::isfinite(p.value)) { symbols[pid] = p.value; symbols[standardize_name(pid)] = p.value; }
    }
    for (const auto& [cid, c] : model.compartments) {
        if (!c.constant || controlled.count(cid) > 0) continue;
        if (std::isfinite(c.size)) { symbols[cid] = c.size; symbols[standardize_name(cid)] = c.size; }
    }

    std::unordered_set<std::string> participants;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) participants.insert(ref.species);
        for (const auto& ref : rxn.products) participants.insert(ref.species);
    }
    std::unordered_set<std::string> ev_targets;
    for (const auto& ev : model.events) for (const auto& ea : ev.assignments) if (!ea.variable.empty()) ev_targets.insert(ea.variable);

    std::unordered_set<std::size_t> ar_set(ar_indices.begin(), ar_indices.end());
    std::vector<std::string> other_exprs;
    for (const auto& [_, rxn] : model.reactions) if (rxn.kinetic_law) other_exprs.push_back(rxn.kinetic_law->math);
    for (std::size_t i = 0; i < model.rules.size(); ++i) if (ar_set.count(i) == 0) other_exprs.push_back(model.rules[i].math);
    for (const auto& [_, fn] : model.function_definitions) other_exprs.push_back(fn.math);
    for (const auto& ev : model.events) {
        other_exprs.push_back(ev.trigger);
        if (ev.delay) other_exprs.push_back(*ev.delay);
        if (ev.priority) other_exprs.push_back(*ev.priority);
        for (const auto& ea : ev.assignments) other_exprs.push_back(ea.math);
    }
    for (const auto& ia : model.initial_assignments) other_exprs.push_back(ia.math);

    std::unordered_map<std::size_t, double> fold;
    for (std::size_t idx : ar_indices) {
        const auto& r = model.rules[idx];
        const std::string& var = *r.variable;
        int dup_cnt = 0;
        for (std::size_t idx2 : ar_indices) {
            if (model.rules[idx2].variable == r.variable) ++dup_cnt;
        }
        bool referenced = false;
        std::string norm = standardize_name(var);
        for (const auto& e : other_exprs) {
            if (contains_identifier_token(e, var) || contains_identifier_token(e, norm)) {
                referenced = true;
                break;
            }
        }
        if (r.math_from_empty_boolean || participants.count(var) > 0 || ev_targets.count(var) > 0 ||
            dup_cnt != 1 || referenced) {
            continue;
        }
        if (auto val = evaluate_static_arithmetic(r.math, symbols, &model.function_definitions)) {
            fold[idx] = *val;
        }
    }
    if (fold.empty()) return;
    for (std::size_t idx : ar_indices) {
        auto it = fold.find(idx);
        if (it == fold.end()) continue;
        const std::string& var = *model.rules[idx].variable;
        SBMLSpecies& sp = model.species[var];
        if (sp.has_only_substance_units) {
            sp.initial_amount = it->second;
            sp.initial_amount_set = true;
            sp.initial_concentration_set = false;
        } else {
            sp.initial_concentration = it->second;
            sp.initial_concentration_set = true;
            sp.initial_amount_set = false;
        }
        model.import_warnings.push_back(SBMLImportWarning{
            "speciesAssignmentRule",
            "Constant assignment rule for species \"" + var +
                "\" was lowered to its initial value; the species is not a reaction or event state.",
            1,
            "info",
        });
    }
    std::vector<SBMLRule> kept;
    kept.reserve(model.rules.size());
    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        if (fold.count(i) == 0) kept.push_back(std::move(model.rules[i]));
    }
    model.rules = std::move(kept);
}

void fold_constant_parameter_assignment_rules(SBMLModel& model) {
    auto resolve_param_key = [&](const std::string& sym) -> std::optional<std::string> {
        if (sym.empty()) return std::nullopt;
        if (model.parameters.contains(sym)) return sym;
        if (model.species.contains(sym) || model.compartments.contains(sym)) return std::nullopt;
        std::string st = standardize_name(sym);
        if (model.parameters.contains(st)) return st;
        return std::nullopt;
    };

    std::vector<std::pair<std::size_t, std::string>> rules;
    for (std::size_t i = 0; i < model.rules.size(); ++i) {
        if (model.rules[i].type != "assignment") continue;
        auto pk = resolve_param_key(model.rules[i].variable.value_or(""));
        if (pk.has_value() && model.parameters[*pk].constant) {
            rules.emplace_back(i, *pk);
        }
    }
    if (rules.empty()) return;

    auto symbols = resolve_t0_initial_symbols(model, true);
    std::unordered_map<std::string, int> ar_counts;
    for (const auto& r : model.rules) {
        if (r.type == "assignment" && r.variable.has_value()) ar_counts[standardize_name(*r.variable)] += 1;
    }

    std::unordered_set<std::size_t> folded;
    for (const auto& [idx, pk] : rules) {
        std::string var = *model.rules[idx].variable;
        if (ar_counts[standardize_name(var)] != 1) continue;
        std::optional<double> val;
        if (auto it = symbols.find(var); it != symbols.end()) val = it->second;
        else if (auto it2 = symbols.find(pk); it2 != symbols.end()) val = it2->second;
        if (!val.has_value() || !std::isfinite(*val)) continue;
        model.parameters[pk].value = *val;
        model.parameters[pk].value_set = true;
        folded.insert(idx);
    }
    if (!folded.empty()) {
        std::vector<SBMLRule> kept;
        for (std::size_t i = 0; i < model.rules.size(); ++i) {
            if (folded.count(i) == 0) kept.push_back(std::move(model.rules[i]));
        }
        model.rules = std::move(kept);
    }
}

void fold_static_parameter_initial_assignments(
    SBMLModel& model,
    const std::unordered_set<std::string>& delayed_history_symbols) {
    if (model.initial_assignments.empty()) return;

    std::unordered_set<std::string> rule_targets, rule_targets_norm;
    for (const auto& r : model.rules) {
        if (r.variable.has_value()) {
            rule_targets.insert(*r.variable);
            rule_targets_norm.insert(standardize_name(*r.variable));
        }
    }
    std::unordered_set<std::string> ev_targets, ev_targets_norm;
    for (const auto& ev : model.events) {
        for (const auto& ea : ev.assignments) {
            if (!ea.variable.empty()) {
                ev_targets.insert(ea.variable);
                ev_targets_norm.insert(standardize_name(ea.variable));
            }
        }
    }
    std::unordered_map<std::string, int> ia_counts;
    for (const auto& ia : model.initial_assignments) {
        if (!ia.symbol.empty()) ia_counts[standardize_name(ia.symbol)] += 1;
    }

    std::vector<std::pair<std::size_t, std::string>> pending;
    for (std::size_t i = 0; i < model.initial_assignments.size(); ++i) {
        const std::string& sym = model.initial_assignments[i].symbol;
        if (sym.empty() || model.species.contains(sym) || model.compartments.contains(sym)) continue;
        std::string norm = standardize_name(sym);
        std::optional<std::string> pk;
        if (model.parameters.contains(sym)) pk = sym;
        else if (model.parameters.contains(norm)) pk = norm;
        if (!pk.has_value() || rule_targets.count(sym) > 0 || rule_targets_norm.count(norm) > 0 ||
            ev_targets.count(sym) > 0 || ev_targets_norm.count(norm) > 0 || ia_counts[norm] != 1) {
            continue;
        }
        pending.emplace_back(i, *pk);
    }
    if (pending.empty()) return;

    std::unordered_set<std::string> dynamic_species_keys;
    for (const auto& [_, rxn] : model.reactions) {
        for (const auto& ref : rxn.reactants) if (!ref.species.empty()) dynamic_species_keys.insert(standardize_name(ref.species));
        for (const auto& ref : rxn.products) if (!ref.species.empty()) dynamic_species_keys.insert(standardize_name(ref.species));
    }
    for (const auto& r : model.rules) {
        if (r.variable.has_value() && model.species.contains(*r.variable)) {
            dynamic_species_keys.insert(standardize_name(*r.variable));
        }
    }
    for (const auto& t : ev_targets) {
        if (model.species.contains(t)) dynamic_species_keys.insert(standardize_name(t));
    }

    auto base_t0 = resolve_t0_initial_symbols(model, false);
    auto full_t0 = resolve_t0_initial_symbols(model, true);

    std::unordered_set<std::size_t> folded, retained;
    for (const auto& [idx, pk] : pending) {
        const auto& ia = model.initial_assignments[idx];
        if (ia.math.empty()) continue;
        SBMLParameter& param = model.parameters[pk];
        const auto& eval_syms = (param.constant || !dynamic_species_keys.empty()) ? full_t0 : base_t0;
        std::optional<double> val;
        if (auto it = eval_syms.find(ia.symbol); it != eval_syms.end()) val = it->second;
        else if (auto it2 = eval_syms.find(pk); it2 != eval_syms.end()) val = it2->second;
        if (!val.has_value() || !std::isfinite(*val)) continue;
        param.value = *val;
        param.value_set = true;
        if (contains_identifier_token(ia.math, "time") &&
            delayed_history_symbols.count(standardize_name(ia.symbol)) > 0) {
            retained.insert(idx);
        } else {
            folded.insert(idx);
        }
    }
    if (folded.empty()) return;

    std::vector<SBMLInitialAssignment> kept;
    for (std::size_t i = 0; i < model.initial_assignments.size(); ++i) {
        const auto& ia = model.initial_assignments[i];
        if (folded.count(i) > 0) {
            model.import_warnings.push_back(SBMLImportWarning{
                "initialAssignment",
                "Initial assignment for parameter \"" + ia.symbol +
                    "\" was evaluated at the start of the simulation and lowered to a fixed value.",
                1,
                "info",
            });
        } else {
            kept.push_back(ia);
            if (retained.count(i) > 0) {
                model.import_warnings.push_back(SBMLImportWarning{
                    "initialAssignment",
                    "Initial assignment for parameter \"" + ia.symbol +
                        "\" reads the simulation time, so it keeps the parameter's "
                        "pre-simulation history; the parameter itself holds the value "
                        "the assignment had at the start of the simulation.",
                    1,
                    "info",
                });
            }
        }
    }
    model.initial_assignments = std::move(kept);
}

} // namespace

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

std::string complement_negated_comparison(std::string_view trigger) {
    std::string text = trim_copy(trigger);
    if (text.size() < 6 || text.compare(0, 3, "not") != 0) {
        return std::string(trigger);
    }
    std::size_t pos = 3;
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
    if (pos >= text.size() || text[pos] != '(' || text.back() != ')') {
        return std::string(trigger);
    }
    std::string inner = trim_copy(std::string_view(text).substr(pos + 1, text.size() - pos - 2));
    int depth = 0;
    for (char c : inner) {
        if (c == '(') ++depth;
        else if (c == ')') --depth;
        if (depth < 0) return std::string(trigger);
    }
    if (depth != 0) return std::string(trigger);

    std::size_t lp = inner.find('(');
    if (lp == std::string::npos || inner.back() != ')') return std::string(trigger);
    std::string op = trim_copy(std::string_view(inner).substr(0, lp));
    std::string op_low = ascii_lower(op);

    static const std::unordered_map<std::string, std::string> kComplements = {
        {"gt", "leq"},
        {"lt", "geq"},
        {"geq", "lt"},
        {"leq", "gt"},
        {"eq", "neq"},
        {"neq", "eq"},
    };
    auto cit = kComplements.find(op_low);
    if (cit == kComplements.end()) return std::string(trigger);

    std::string args_text = inner.substr(lp + 1, inner.size() - lp - 2);
    if (inner != op + "(" + args_text + ")") return std::string(trigger);
    std::vector<std::string> args;
    if (!split_top_level_args(args_text, args) || args.size() != 2) {
        return std::string(trigger);
    }
    return cit->second + "(" + args_text + ")";
}

SBMLModel SBMLParser::parse(std::string_view sbml_xml, const ParseOptions& options) {
    auto original_packages = declared_package_uris(sbml_xml);
    bool original_comp_constructs = false;
    CompFlattenResult comp_res;
    std::string_view post_comp_xml = sbml_xml;
    if (original_packages.contains("comp")) {
        original_comp_constructs = has_comp_constructs(sbml_xml);
        if (original_comp_constructs) {
            comp_res = flatten_comp_package(sbml_xml, options.source_path);
            post_comp_xml = comp_res.sbml_xml;
        }
    }
    const bool original_arrays_constructs = has_arrays_constructs(post_comp_xml);
    ArraysFlattenResult arrays_res;
    std::string_view active_xml = post_comp_xml;
    if (original_arrays_constructs) {
        arrays_res = flatten_arrays_package(post_comp_xml);
        active_xml = arrays_res.sbml_xml;
    }
    const bool xml_rewritten = (active_xml.data() != sbml_xml.data());

    XmlDocument doc;
    std::string xml_err;
    if (!doc.parse(active_xml, xml_err)) {
        throw std::runtime_error("Invalid SBML XML: " + xml_err);
    }
    const TiXmlElement* root = doc.root();
    if (!root) {
        throw std::runtime_error("Invalid SBML XML: missing root element");
    }

    // Check req:listOfChangedMaths refusal
    constexpr std::string_view kReqUri = "http://www.sbml.org/sbml/level3/version1/req/version1";
    if (active_xml.find("listOfChangedMaths") != std::string_view::npos ||
        active_xml.find('\0') != std::string_view::npos) {
        bool found_req_changed = false;
        std::function<void(const TiXmlElement*, const XmlNsScope&, const TiXmlElement*, const std::string&)> check_req =
            [&](const TiXmlElement* el, const XmlNsScope& pscope, const TiXmlElement* parent, const std::string& parent_ns) {
                if (!el || found_req_changed) return;
                XmlNsScope scope = pscope.push_element(el);
                std::string ns = namespace_uri(el, scope);
                if (ns == kReqUri && local_name(el) == "listOfChangedMaths" &&
                    parent != nullptr && is_core_l3_ns(parent_ns)) {
                    bool has_core_math = false;
                    for (const TiXmlElement* pch = parent->FirstChildElement(); pch != nullptr;
                         pch = pch->NextSiblingElement()) {
                        XmlNsScope cscope = pscope.push_element(pch);
                        if (local_name(pch) == "math" &&
                            namespace_uri(pch, cscope) == "http://www.w3.org/1998/Math/MathML") {
                            has_core_math = true;
                            break;
                        }
                    }
                    if (has_core_math) {
                        for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                             ch = ch->NextSiblingElement()) {
                            XmlNsScope ch_scope = scope.push_element(ch);
                            if (local_name(ch) == "changedMath" && namespace_uri(ch, ch_scope) == kReqUri) {
                                found_req_changed = true;
                                return;
                            }
                        }
                    }
                }
                for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    check_req(ch, scope, el, ns);
                }
            };
        check_req(root, XmlNsScope{}, nullptr, "");
        if (found_req_changed) {
            throw std::runtime_error(
                "Unsupported SBML req changedMath record: package changes to "
                "mathematical semantics are not resolved by the Atomizer.");
        }
    }

    // Find <model>
    const TiXmlElement* model_elem = nullptr;
    XmlNsScope model_parent_scope;
    {
        std::function<void(const TiXmlElement*, const XmlNsScope&)> find_model =
            [&](const TiXmlElement* el, const XmlNsScope& pscope) {
                if (!el || model_elem) return;
                if (local_name(el) == "model") {
                    model_elem = el;
                    model_parent_scope = pscope;
                    return;
                }
                XmlNsScope scope = pscope.push_element(el);
                for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    find_model(ch, scope);
                    if (model_elem) return;
                }
            };
        find_model(root, XmlNsScope{});
    }
    if (!model_elem) {
        throw std::runtime_error("SBML document has no model");
    }

    XmlNsScope root_scope = XmlNsScope{}.push_element(root);
    XmlNsScope model_scope = model_parent_scope.push_element(model_elem);

    auto declared_pkgs = xml_rewritten ? declared_package_uris(active_xml) : original_packages;
    auto compartments = parse_xml_compartments(model_elem, model_scope);
    auto species = parse_xml_species(model_elem, model_scope);
    std::vector<SBMLImportWarning> parameter_warnings;
    std::unordered_map<std::string, std::string> parameter_aliases;
    auto parameters = parse_xml_parameters(model_elem, model_scope, parameter_warnings, parameter_aliases);

    std::unordered_set<std::string> raw_parameter_ids;
    if (const TiXmlElement* p_parent = first_child(model_elem, "listOfParameters")) {
        for (const TiXmlElement* item : children(p_parent, "parameter")) {
            std::string id = attribute(item, "id");
            if (!id.empty()) raw_parameter_ids.insert(id);
        }
    }
    std::vector<std::string> function_ids;
    if (const TiXmlElement* f_parent = first_child(model_elem, "listOfFunctionDefinitions")) {
        for (const TiXmlElement* item : children(f_parent, "functionDefinition")) {
            std::string id = attribute(item, "id");
            if (!id.empty()) function_ids.push_back(id);
        }
    }
    std::vector<std::string> reaction_ids, species_ref_ids;
    if (const TiXmlElement* r_parent = first_child(model_elem, "listOfReactions")) {
        for (const TiXmlElement* rxn = r_parent->FirstChildElement(); rxn != nullptr;
             rxn = rxn->NextSiblingElement()) {
            std::string_view tag = local_name(rxn);
            if (tag != "reaction" && tag != "intraSpeciesReaction") continue;
            std::string rid = attribute(rxn, "id");
            if (!rid.empty()) reaction_ids.push_back(rid);
            for (const char* ref_list_name : {"listOfReactants", "listOfProducts"}) {
                if (const TiXmlElement* rp = first_child(rxn, ref_list_name)) {
                    for (const TiXmlElement* ref : children(rp, "speciesReference")) {
                        std::string refid = attribute(ref, "id");
                        if (!refid.empty()) species_ref_ids.push_back(refid);
                    }
                }
            }
        }
    }

    std::unordered_set<std::string> exact_parameter_ids = raw_parameter_ids;
    for (const auto& [pid, _] : parameters) exact_parameter_ids.insert(pid);

    std::vector<std::string> non_param_entity_ids;
    for (const auto& [k, _] : species) non_param_entity_ids.push_back(k);
    for (const auto& [k, _] : compartments) non_param_entity_ids.push_back(k);
    non_param_entity_ids.insert(non_param_entity_ids.end(), function_ids.begin(), function_ids.end());
    non_param_entity_ids.insert(non_param_entity_ids.end(), reaction_ids.begin(), reaction_ids.end());
    non_param_entity_ids.insert(non_param_entity_ids.end(), species_ref_ids.begin(), species_ref_ids.end());

    for (const auto& sid : non_param_entity_ids) {
        for (const auto& alias : {sid, standardize_name(sid)}) {
            if (exact_parameter_ids.count(alias) == 0) {
                parameter_aliases.erase(alias);
            }
        }
    }
    std::unordered_set<std::string> protected_entity_ids = exact_parameter_ids;
    protected_entity_ids.insert(non_param_entity_ids.begin(), non_param_entity_ids.end());
    std::unordered_set<std::string> non_param_protected_ids(
        non_param_entity_ids.begin(), non_param_entity_ids.end());

    std::optional<std::string> renamed_time_species;
    if (species.contains("time")) {
        std::string cand = standardize_name("time");
        int suffix = 1;
        while (protected_entity_ids.count(cand) > 0) {
            cand = "time_id_" + std::to_string(suffix++);
        }
        renamed_time_species = cand;
        OrderedMap<std::string, SBMLSpecies> remapped;
        for (auto& [sp_key, sp_item] : species) {
            if (sp_key == "time") {
                sp_item.id = cand;
                remapped.insert_or_assign(cand, sp_item);
            } else {
                remapped.insert_or_assign(sp_key, sp_item);
            }
        }
        species = std::move(remapped);
        parameter_aliases["time"] = cand;
        protected_entity_ids.insert(cand);
        non_param_protected_ids.insert(cand);
    }

    std::vector<SBMLImportWarning> math_warnings;
    auto level_val = parse_opt_int(attribute_opt(root, "level"));
    auto version_val = parse_opt_int(attribute_opt(root, "version"));

    auto reactions = parse_xml_reactions(
        model_elem, model_scope, parameter_aliases, math_warnings,
        protected_entity_ids, non_param_protected_ids);
    auto rules = parse_xml_rules(
        model_elem, model_scope, parameter_aliases, math_warnings, level_val, version_val);
    auto functions = parse_xml_functions(
        model_elem, model_scope, parameter_aliases, math_warnings, level_val, version_val);
    auto events = parse_xml_events(
        model_elem, model_scope, parameter_aliases, level_val, version_val);
    auto initial_assignments = parse_xml_initial_assignments(
        model_elem, model_scope, parameter_aliases, math_warnings, level_val, version_val);

    if (renamed_time_species.has_value()) {
        for (auto& [_, rxn] : reactions) {
            for (auto& r : rxn.reactants) if (r.species == "time") r.species = *renamed_time_species;
            for (auto& p : rxn.products) if (p.species == "time") p.species = *renamed_time_species;
            for (auto& m : rxn.modifiers) if (m == "time") m = *renamed_time_species;
        }
        for (auto& r : rules) if (r.variable == "time") r.variable = *renamed_time_species;
        for (auto& ev : events) for (auto& ea : ev.assignments) if (ea.variable == "time") ea.variable = *renamed_time_species;
        for (auto& ia : initial_assignments) if (ia.symbol == "time") ia.symbol = *renamed_time_species;
    }

    OrderedMap<std::string, std::vector<std::string>> species_by_compartment;
    for (const auto& [sid, sp] : species) {
        species_by_compartment[sp.compartment].push_back(sid);
    }

    std::string model_id = attribute(model_elem, "id");
    if (model_id.empty()) model_id = "model";
    std::string model_name = attribute(model_elem, "name");
    if (model_name.empty()) model_name = model_id;

    OrderedMap<std::string, bool> package_required;
    OrderedMap<std::string, int> package_counts;
    for (const auto& [pkg, uri] : declared_pkgs) {
        if (!uri.empty()) {
            package_required.insert_or_assign(
                pkg, parse_bool(attribute_opt(root, "required", uri, &root_scope), false));
        }
        package_counts.insert_or_assign(pkg, 0);
    }

    OrderedMap<std::string, int> package_structure_counts;
    int supported_distrib_csymbol_count = 0;

    if (!declared_pkgs.empty()) {
        std::function<void(const TiXmlElement*, const XmlNsScope&, bool, bool)> scan_pkgs =
            [&](const TiXmlElement* el, const XmlNsScope& pscope, bool in_opaque_core, bool in_ev_or_ia) {
                if (!el) return;
                XmlNsScope scope = pscope.push_element(el);
                std::string uri = namespace_uri(el, scope);
                if (auto pkg = match_l3_pkg_uri(uri); pkg.has_value()) {
                    package_counts[*pkg] = (package_counts.contains(*pkg) ? package_counts[*pkg] : 0) + 1;
                    if (!in_opaque_core) {
                        package_structure_counts[*pkg] =
                            (package_structure_counts.contains(*pkg) ? package_structure_counts[*pkg] : 0) + 1;
                    }
                }
                if (auto def_url = attribute_opt(el, "definitionURL"); def_url.has_value()) {
                    if (auto spkg = match_symbol_pkg_uri(*def_url); spkg.has_value() && package_counts.contains(*spkg)) {
                        package_counts[*spkg] += 1;
                        std::string kind = csymbol_kind(el);
                        if (*spkg == "distrib" && kind.compare(0, 8, "distrib_") == 0 && in_ev_or_ia) {
                            supported_distrib_csymbol_count += 1;
                        }
                    }
                }
                std::string_view ln = local_name(el);
                bool next_opaque = in_opaque_core || ((ln == "annotation" || ln == "notes") && is_core_l3_ns(uri));
                bool next_ev_ia = in_ev_or_ia || (ln == "eventAssignment" || ln == "initialAssignment");
                for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    scan_pkgs(ch, scope, next_opaque, next_ev_ia);
                }
            };
        scan_pkgs(root, XmlNsScope{}, false, false);
    }

    ElementMetadata model_meta = extract_source_metadata(model_elem, model_scope);
    std::string raw_source_meta_payload;
    std::string pkg_metadata;
    if (options.extract_metadata) {
        raw_source_meta_payload = extract_source_metadata_payload(model_elem);
        pkg_metadata = extract_package_metadata_json(
            root, declared_pkgs, package_required, package_counts);
        if (pkg_metadata.empty() && !raw_source_meta_payload.empty()) {
            pkg_metadata = recover_package_metadata_from_payload(raw_source_meta_payload);
        }
    }

    int constraint_count = 0;
    if (const TiXmlElement* c_parent = first_child(model_elem, "listOfConstraints")) {
        constraint_count = static_cast<int>(children(c_parent, "constraint").size());
    }

    SBMLModel result;
    result.id = std::move(model_id);
    result.name = std::move(model_name);
    result.compartments = std::move(compartments);
    result.species = std::move(species);
    result.parameters = std::move(parameters);
    result.reactions = std::move(reactions);
    result.rules = std::move(rules);
    result.function_definitions = std::move(functions);
    result.events = std::move(events);
    result.initial_assignments = std::move(initial_assignments);
    result.species_by_compartment = std::move(species_by_compartment);
    result.unit_definitions = parse_xml_units(model_elem);
    result.level = level_val;
    result.version = version_val;
    result.substance_units = attribute(model_elem, "substanceUnits");
    result.time_units = attribute(model_elem, "timeUnits");
    result.volume_units = attribute(model_elem, "volumeUnits");
    result.area_units = attribute(model_elem, "areaUnits");
    result.length_units = attribute(model_elem, "lengthUnits");
    result.extent_units = attribute(model_elem, "extentUnits");
    result.conversion_factor = attribute_opt(model_elem, "conversionFactor");
    result.constraint_count = constraint_count;
    result.metaid = std::move(model_meta.metaid);
    result.sbo_term = std::move(model_meta.sbo_term);
    result.notes_xml = std::move(model_meta.notes_xml);
    result.annotation_xml = std::move(model_meta.annotation_xml);
    result.source_metadata_payload = std::move(raw_source_meta_payload);
    result.package_metadata_json = std::move(pkg_metadata);
    result.declared_packages = std::move(declared_pkgs);
    result.package_required = std::move(package_required);
    result.package_counts = std::move(package_counts);

    lower_simple_algebraic_parameters(result);
    MultiParseResult multi_res = parse_multi_package(root, active_xml);
    apply_multi_parse_result(result, multi_res, true);
    {
        auto m_warnings = collect_mathml_import_warnings(root);
        result.import_warnings.insert(result.import_warnings.end(), m_warnings.begin(), m_warnings.end());
    }
    fold_static_stoichiometry(result);
    expand_rate_of(result);
    {
        auto u_warnings = apply_unit_scaling(result);
        result.import_warnings.insert(result.import_warnings.end(), u_warnings.begin(), u_warnings.end());
    }
    result.import_warnings.insert(result.import_warnings.end(), parameter_warnings.begin(), parameter_warnings.end());
    result.import_warnings.insert(result.import_warnings.end(), math_warnings.begin(), math_warnings.end());

    auto fast_outcomes = lower_fast_reactions(
        result, options.native_dae_runtime, &result.event_affine_source_trajectory);
    auto fast_warnings = format_fast_reaction_warnings(fast_outcomes, result.level, result.version);
    lower_delays_of_static_expressions(result);
    fold_static_species_assignments(result);
    fold_static_parameter_initial_assignments(result, delayed_read_symbols(result));
    fold_constant_parameter_assignment_rules(result);
    fold_static_compartment_initial_assignments(result);
    result.import_warnings.insert(result.import_warnings.end(), fast_warnings.begin(), fast_warnings.end());

    // Compartment spatialDimensions warnings
    for (const auto& [cid, comp] : result.compartments) {
        double dim = comp.spatial_dimensions;
        if (result.level != 2 && std::isfinite(dim) && dim > 3.0 && std::floor(dim) == dim) {
            result.import_warnings.push_back(SBMLImportWarning{
                "compartment",
                "Compartment \"" + cid + "\" has spatialDimensions " + format_g(dim) +
                    "; the value and the compartment size are preserved, and reactions in it "
                    "keep their explicit SBML flux.",
                1,
                "info",
            });
            continue;
        }
        if (!std::isfinite(dim) || dim < 0.0 || dim > 3.0) {
            std::string reason;
            if (!std::isfinite(dim) || dim < 0.0) {
                reason = "BNG3 requires finite, non-negative compartment dimensions.";
            } else if (result.level == 2) {
                reason = "SBML Level 2 permits only values 0 through 3.";
            } else {
                reason = "BNG3 does not support spatialDimensions values greater than 3.";
            }
            result.import_warnings.push_back(SBMLImportWarning{
                "compartment",
                "Compartment \"" + cid + "\" has spatialDimensions " + format_g(dim) + "; " + reason,
                1,
                "dropped",
            });
        }
    }

    // Stoichiometry warnings
    for (const auto& [rid, rxn] : result.reactions) {
        for (const auto* refs : {&rxn.reactants, &rxn.products}) {
            for (const auto& ref : *refs) {
                double val = ref.stoichiometry;
                if (val == 0.0) continue;
                if (ref.variable_stoichiometry) {
                    result.import_warnings.push_back(SBMLImportWarning{
                        "stoichiometry",
                        "Reaction \"" + rid + "\" has a time-varying coefficient for species \"" +
                            ref.species + "\"; the expression was retained for deterministic "
                            "lowering or a clear import diagnostic.",
                        1,
                        "info",
                    });
                } else if (!std::isfinite(val)) {
                    result.import_warnings.push_back(SBMLImportWarning{
                        "stoichiometry",
                        "Reaction \"" + rid + "\" has unsupported stoichiometry " + format_g(val) +
                            " for species \"" + ref.species + "\"; the reaction will be omitted.",
                        1,
                        "dropped",
                    });
                } else if (val < 0.0) {
                    result.import_warnings.push_back(SBMLImportWarning{
                        "stoichiometry",
                        "Reaction \"" + rid + "\" has a negative fixed stoichiometry " + format_g(val) +
                            " for species \"" + ref.species + "\"; the sign is carried by the "
                            "deterministic flux lowering the writer selects.",
                        1,
                        "info",
                    });
                } else if (std::abs(val - std::round(val)) > 1e-9) {
                    result.import_warnings.push_back(SBMLImportWarning{
                        "stoichiometry",
                        "Reaction \"" + rid + "\" has fixed fractional stoichiometry " + format_g(val) +
                            " for species \"" + ref.species + "\"; a deterministic flux lowering "
                            "will be selected by the writer.",
                        1,
                        "info",
                    });
                }
            }
        }
    }

    if (!result.events.empty()) {
        int ev_cnt = static_cast<int>(result.events.size());
        result.import_warnings.push_back(SBMLImportWarning{
            "event",
            std::to_string(ev_cnt) + " SBML event(s) parsed; the event lowering decides whether "
            "the simulation engine executes them.",
            ev_cnt,
            "dropped",
        });
    }

    int alg_count = 0;
    for (const auto& r : result.rules) if (r.type == "algebraic") ++alg_count;
    if (alg_count > 0) {
        result.import_warnings.push_back(SBMLImportWarning{
            "algebraicRule",
            std::to_string(alg_count) + " algebraic rule(s) present; these are implicit DAE "
            "constraints with no BNGL equivalent and are not applied.",
            alg_count,
            "dropped",
        });
    }

    static const std::pair<const char*, const char*> kDynamicPackages[] = {
        {"comp", "hierarchical model composition (submodels/externalModelDefinitions are not flattened)"},
        {"fbc", "flux-balance constraints and objectives"},
        {"qual", "qualitative (logical) model transitions"},
        {"spatial", "spatial geometry and diffusion"},
        {"arrays", "array-expanded objects"},
        {"distrib", "distributions and uncertainty"},
        {"dyn", "dynamic (agent) behaviour"},
    };
    static const std::pair<const char*, const char*> kBenignPackages[] = {
        {"layout", "diagram layout"},
        {"render", "diagram rendering"},
        {"groups", "element grouping"},
        {"req", "requirements metadata without changed-math records"},
    };
    auto pkg_reason = [](std::string_view pkg) -> std::string {
        if (pkg == "fbc") return " This is a constraint-based flux-balance model, not a kinetic time-course model.";
        if (pkg == "qual") return " This is a discrete logical model, not a continuous-time kinetic network.";
        return "";
    };

    std::unordered_set<std::string> described_packages = {
        "comp", "fbc", "qual", "spatial", "arrays", "distrib", "dyn",
        "layout", "render", "groups", "req", "core", "multi"
    };

    for (const auto& [pkg, desc] : kDynamicPackages) {
        if (!result.package_counts.contains(pkg)) continue;
        int count = result.package_counts[pkg];
        if (count == 0) {
            if (std::string_view(pkg) == "dyn") {
                result.import_warnings.push_back(SBMLImportWarning{
                    "package:dyn",
                    "SBML \"dyn\" package metadata annotations (e.g. dyn:cboTerm) were preserved "
                    "and core kinetic/event semantics remain unaffected.",
                    1,
                    "info",
                });
                continue;
            }
            bool req = result.package_required.contains(pkg) && result.package_required[pkg];
            if (req && std::string_view(pkg) != "comp" && std::string_view(pkg) != "arrays" &&
                std::string_view(pkg) != "distrib" && std::string_view(pkg) != "dyn") {
                result.import_warnings.push_back(SBMLImportWarning{
                    std::string("package:") + pkg,
                    std::string("SBML \"") + pkg + "\" package is declared with " + pkg +
                        ":required=\"true\" (" + desc + ") and is not supported by the kinetic importer.",
                    1,
                    "dropped",
                });
                continue;
            }
            result.import_warnings.push_back(SBMLImportWarning{
                std::string("package:") + pkg,
                std::string("SBML \"") + pkg + "\" package is declared but contains no package "
                "elements; the core kinetic model is unaffected.",
                1,
                "info",
            });
            continue;
        }
        if (std::string_view(pkg) == "dyn") {
            bool has_spatial_component = false;
            std::vector<std::string> unlowered_dyn_targets;
            auto walk_dyn = [&](const TiXmlElement* elem, const XmlNsScope& scope,
                                const TiXmlElement* enclosing_event, auto& self) -> void {
                if (!elem) return;
                XmlNsScope cur_scope = scope.push_element(elem);
                std::string ns = ascii_lower(namespace_uri(elem, cur_scope));
                std::string_view lname = local_name(elem);
                const TiXmlElement* ev_parent =
                    (lname == "event") ? elem : enclosing_event;
                if (ns.find("/dyn/") != std::string::npos) {
                    if (lname == "spatialComponent") {
                        has_spatial_component = true;
                    } else if (lname == "dynElement") {
                        std::string target_ref = attribute(elem, "idRef");
                        if (target_ref.empty()) target_ref = attribute(elem, "metaIdRef");
                        if (target_ref.empty()) target_ref = attribute(elem, "metaidRef");
                        if (ev_parent == nullptr) {
                            unlowered_dyn_targets.push_back(
                                target_ref.empty() ? "<dynElement>" : target_ref);
                        } else {
                            std::string ev_id = attribute(ev_parent, "id");
                            bool matched = false;
                            if (!target_ref.empty()) {
                                for (const auto& ev : result.events) {
                                    if (ev.id == ev_id) {
                                        for (const auto& a : ev.assignments) {
                                            if (a.variable == target_ref) {
                                                matched = true;
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                            if (!matched) {
                                unlowered_dyn_targets.push_back(
                                    target_ref.empty() ? "<dynElement>" : target_ref);
                            }
                        }
                    }
                }
                for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    self(ch, cur_scope, ev_parent, self);
                }
            };
            XmlNsScope dyn_root_scope;
            walk_dyn(root, dyn_root_scope, nullptr, walk_dyn);
            if (!has_spatial_component && unlowered_dyn_targets.empty()) {
                result.import_warnings.push_back(SBMLImportWarning{
                    "package:dyn",
                    "SBML \"dyn\" package elements annotate events already represented by "
                    "core eventAssignments; core kinetic semantics are preserved.",
                    count,
                    "info",
                });
                continue;
            }
            std::string detail;
            if (has_spatial_component) {
                detail = "spatialComponent coordinate mappings";
            } else {
                detail = "dynamic cellular/agent elements (";
                for (std::size_t i = 0; i < unlowered_dyn_targets.size() && i < 3; ++i) {
                    if (i > 0) detail += ", ";
                    detail += unlowered_dyn_targets[i];
                }
                detail += ")";
            }
            result.import_warnings.push_back(SBMLImportWarning{
                "package:dyn",
                "SBML \"dyn\" package detected (" + std::to_string(count) +
                    " element(s)): " + detail +
                    " cannot be represented in BNGL ODE/SSA semantics.",
                count > 0 ? count : 1,
                "dropped",
            });
            continue;
        }
        if (std::string_view(pkg) == "distrib" &&
            (!package_structure_counts.contains("distrib") || package_structure_counts["distrib"] == 0) &&
            count == supported_distrib_csymbol_count) {
            result.import_warnings.push_back(SBMLImportWarning{
                "package:distrib",
                std::to_string(count) + " SBML distrib draw expression(s) are lowered to seeded "
                "native event assignments.",
                count,
                "info",
            });
            continue;
        }
        result.import_warnings.push_back(SBMLImportWarning{
            std::string("package:") + pkg,
            std::string("SBML \"") + pkg + "\" package detected (" + std::to_string(count) +
                " element(s)): " + desc + ". This package is not imported; affected structure "
                "is missing from the atomized model." + pkg_reason(pkg),
            count > 0 ? count : 1,
            "dropped",
        });
    }

    for (const auto& [pkg, count] : result.package_counts) {
        if (described_packages.count(pkg) > 0) continue;
        bool req = result.package_required.contains(pkg) && result.package_required[pkg];
        if (count == 0) {
            if (req) {
                result.import_warnings.push_back(SBMLImportWarning{
                    "package:" + pkg,
                    "SBML \"" + pkg + "\" package is declared with " + pkg +
                        ":required=\"true\" and is not supported by the kinetic importer.",
                    1,
                    "dropped",
                });
            }
            continue;
        }
        if (!package_structure_counts.contains(pkg) || package_structure_counts[pkg] == 0) {
            result.import_warnings.push_back(SBMLImportWarning{
                "package:" + pkg,
                "SBML \"" + pkg + "\" package detected (" + std::to_string(count) +
                    " element(s)); every element is inside a core annotation container. "
                    "The package is metadata only, so this does not affect the mathematical model.",
                count,
                "info",
            });
            continue;
        }
        std::string req_note = req
            ? (" The document declares " + pkg + ":required=\"true\", so it is not a valid core-only model.")
            : std::string{};
        result.import_warnings.push_back(SBMLImportWarning{
            "package:" + pkg,
            "SBML \"" + pkg + "\" package detected (" + std::to_string(count) +
                " element(s)): the package is not imported, so its structure is missing from "
                "the atomized model." + req_note,
            count,
            "dropped",
        });
    }

    for (const auto& [pkg, desc] : kBenignPackages) {
        if (!result.package_counts.contains(pkg)) continue;
        bool is_meta_pkg = (std::string_view(pkg) == "layout" ||
                            std::string_view(pkg) == "render" ||
                            std::string_view(pkg) == "groups");
        std::string status_note;
        if (is_meta_pkg) {
            bool in_pkg_meta = !result.package_metadata_json.empty() &&
                               result.package_metadata_json.find(std::string("\"") + pkg + "\"") != std::string::npos;
            status_note = in_pkg_meta
                ? "imported as preserved non-kinetic metadata"
                : "declared as non-kinetic metadata";
        } else {
            status_note = "not imported";
        }
        int cnt = result.package_counts[pkg];
        result.import_warnings.push_back(SBMLImportWarning{
            std::string("package:") + pkg,
            std::string("SBML \"") + pkg + "\" package detected (" + desc + "); " +
                status_note + ". This does not affect the mathematical model.",
            cnt > 0 ? cnt : 1,
            "info",
        });
    }

    if (result.package_counts.contains("qual") && result.package_counts["qual"] > 0 && result.reactions.empty()) {
        throw std::runtime_error(
            "Unsupported model class: SBML \"qual\" qualitative/logical "
            "model cannot be represented as a BNGL rule-based network.");
    }

    apply_multi_parse_result(result, multi_res, false);

    if (const TiXmlElement* c_parent = first_child(model_elem, "listOfConstraints")) {
        std::vector<std::string> unresolved;
        for (const TiXmlElement* constraint : children(c_parent, "constraint")) {
            if (level_val == 3 && version_val.has_value() && *version_val >= 2 &&
                first_child(constraint, "math") == nullptr) {
                continue;
            }
            auto val = evaluate_constant_constraint(constraint);
            if (val.has_value() && !*val) {
                unresolved.push_back("constraint is false at t=0");
            } else if (!val.has_value()) {
                unresolved.push_back("state-dependent constraint cannot be checked during execution");
            }
        }
        if (!unresolved.empty()) {
            std::string joined;
            std::vector<std::string> unique_reasons;
            for (const auto& r : unresolved) {
                if (std::find(unique_reasons.begin(), unique_reasons.end(), r) == unique_reasons.end()) {
                    unique_reasons.push_back(r);
                }
            }
            for (std::size_t i = 0; i < unique_reasons.size(); ++i) {
                if (i > 0) joined += "; ";
                joined += unique_reasons[i];
            }
            result.import_warnings.push_back(SBMLImportWarning{
                "constraint",
                std::to_string(unresolved.size()) + " SBML constraint element(s) cannot be preserved: " + joined,
                static_cast<int>(unresolved.size()),
                "dropped",
            });
        }
    }

    result.import_warnings.insert(result.import_warnings.end(),
                                  comp_res.checksum_warnings.begin(),
                                  comp_res.checksum_warnings.end());
    if (original_packages.contains("comp") && original_comp_constructs) {
        if (!comp_res.error.has_value()) {
            result.import_warnings.push_back(SBMLImportWarning{
                "compFlattened",
                "SBML comp hierarchy was flattened before Atomizer import.",
                1,
                "info",
            });
        } else {
            result.import_warnings.push_back(SBMLImportWarning{
                "compFlattening",
                *comp_res.error,
                1,
                "dropped",
            });
        }
    }
    if (original_arrays_constructs) {
        result.import_warnings.insert(result.import_warnings.end(),
                                      arrays_res.warnings.begin(),
                                      arrays_res.warnings.end());
    }

    return result;
}

SBMLModel parse_sbml_ir(const std::string& sbml_xml, const ParseOptions& options) {
    return SBMLParser::parse(sbml_xml, options);
}

} // namespace bng::atomizer
