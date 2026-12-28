#include "atomizer/multi.hpp"
#include "atomizer/xml_dom.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "atomizer/structures.hpp"
#include <functional>
#include <cstdint>

namespace bng::atomizer {

namespace {

constexpr std::string_view kCoreV1Ns = "http://www.sbml.org/sbml/level3/version1/core";
constexpr std::string_view kCoreV2Ns = "http://www.sbml.org/sbml/level3/version2/core";
constexpr std::string_view kMathmlNs = "http://www.w3.org/1998/Math/MathML";
constexpr int kMaxDnfPatterns = 256;

bool is_core_ns(std::string_view ns) noexcept {
    return ns == kCoreV1Ns || ns == kCoreV2Ns;
}

bool is_core_or_empty_ns(std::string_view ns) noexcept {
    return ns.empty() || is_core_ns(ns);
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

uint32_t decode_utf8_cp(std::string_view s, std::size_t& pos) noexcept {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        if ((b1 & 0xC0) == 0x80) {
            pos += 2;
            return ((b0 & 0x1F) << 6) | (b1 & 0x3F);
        }
    } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            pos += 3;
            return ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        }
    } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            pos += 4;
            return ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                   ((b2 & 0x3F) << 6) | (b3 & 0x3F);
        }
    }
    ++pos;
    return 0xFFFD;
}

// Matches Python multi.py `_clean`: re.sub(r"[^A-Za-z0-9_]", "_", value or "")
std::string clean_multi(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    std::size_t pos = 0;
    while (pos < value.size()) {
        uint32_t cp = decode_utf8_cp(value, pos);
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
            (cp >= '0' && cp <= '9') || cp == '_') {
            out.push_back(static_cast<char>(cp));
        } else {
            out.push_back('_');
        }
    }
    return out;
}

std::string clean_pattern_name(std::string_view value, std::string_view fallback) {
    std::string_view candidate = !value.empty() ? value : fallback;
    std::size_t lparen = candidate.find('(');
    if (lparen != std::string_view::npos) {
        candidate = candidate.substr(0, lparen);
    }
    std::string cleaned = clean_multi(candidate);
    if (!cleaned.empty()) return cleaned;
    std::string fb = clean_multi(fallback);
    if (!fb.empty()) return fb;
    return "Molecule";
}

bool is_positive_integer_str(std::string_view s) noexcept {
    if (s.empty() || s[0] < '1' || s[0] > '9') return false;
    for (std::size_t i = 1; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    return true;
}

std::optional<int> parse_int_strict(std::string_view s) noexcept {
    std::string trimmed = trim_copy(s);
    if (trimmed.empty()) return std::nullopt;
    const char* begin = trimmed.data();
    if (begin[0] == '+') ++begin;
    const char* end = trimmed.data() + trimmed.size();
    int val = 0;
    auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec != std::errc{} || ptr != end) return std::nullopt;
    return val;
}

std::optional<double> parse_double_strict(std::string_view s) noexcept {
    std::string trimmed = trim_copy(s);
    if (trimmed.empty()) return std::nullopt;
    char* end = nullptr;
    double val = std::strtod(trimmed.c_str(), &end);
    if (end != trimmed.c_str() + trimmed.size() || !std::isfinite(val)) {
        return std::nullopt;
    }
    return val;
}

bool is_xmlns_attr(std::string_view attr_name) noexcept {
    return attr_name == "xmlns" ||
           (attr_name.size() > 6 && attr_name.compare(0, 6, "xmlns:") == 0);
}

std::string attr_namespace(std::string_view attr_name, const XmlNsScope& scope) {
    std::string_view pfx = tag_prefix(attr_name);
    if (pfx.empty()) return {};
    return scope.resolve_prefix(pfx);
}

std::string attr_any(const TiXmlElement* elem,
                     std::string_view name,
                     std::string_view default_val = {}) {
    if (elem == nullptr) return std::string(default_val);
    for (const TiXmlAttribute* a = elem->FirstAttribute(); a != nullptr; a = a->Next()) {
        const std::string& raw = a->NameTStr();
        if (is_xmlns_attr(raw)) continue;
        if (raw == name || tag_local_name(raw) == name) {
            return a->ValueStr();
        }
    }
    return std::string(default_val);
}

std::string attr_ns(const TiXmlElement* elem,
                    const XmlNsScope& scope,
                    std::string_view ns,
                    std::string_view name,
                    std::string_view default_val = {}) {
    if (elem == nullptr) return std::string(default_val);
    for (const TiXmlAttribute* a = elem->FirstAttribute(); a != nullptr; a = a->Next()) {
        const std::string& raw = a->NameTStr();
        if (is_xmlns_attr(raw)) continue;
        if (tag_local_name(raw) != name) continue;
        if (attr_namespace(raw, scope) == ns) {
            return a->ValueStr();
        }
    }
    return std::string(default_val);
}

struct DomNode {
    const TiXmlElement* elem = nullptr;
    const TiXmlElement* parent = nullptr;
    XmlNsScope scope;
    std::string ns;
    std::string_view local;
};

void collect_dom_preorder(const TiXmlElement* elem,
                          const TiXmlElement* parent,
                          const XmlNsScope& parent_scope,
                          std::vector<DomNode>& out,
                          std::unordered_map<const TiXmlElement*, std::size_t>& index_map) {
    if (elem == nullptr) return;
    XmlNsScope scope = parent_scope.push_element(elem);
    std::string ns = namespace_uri(elem, scope);
    index_map[elem] = out.size();
    out.push_back(DomNode{elem, parent, scope, std::move(ns), local_name(elem)});
    for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr;
         ch = ch->NextSiblingElement()) {
        collect_dom_preorder(ch, elem, scope, out, index_map);
    }
}

std::vector<const TiXmlElement*> direct_children_ns(
    const TiXmlElement* elem,
    const XmlNsScope& parent_scope,
    std::string_view name,
    std::optional<std::string_view> exact_ns = std::nullopt,
    bool core_only = false) {
    std::vector<const TiXmlElement*> out;
    if (elem == nullptr) return out;
    for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr;
         ch = ch->NextSiblingElement()) {
        if (!name.empty() && local_name(ch) != name) continue;
        if (exact_ns.has_value() || core_only) {
            XmlNsScope cs = parent_scope.push_element(ch);
            std::string ns = namespace_uri(ch, cs);
            if (exact_ns.has_value() && ns != *exact_ns) continue;
            if (core_only && !is_core_ns(ns)) continue;
        }
        out.push_back(ch);
    }
    return out;
}

const TiXmlElement* first_child_ns(
    const TiXmlElement* elem,
    const XmlNsScope& parent_scope,
    std::string_view name,
    std::optional<std::string_view> exact_ns = std::nullopt,
    bool core_only = false) {
    if (elem == nullptr) return nullptr;
    for (const TiXmlElement* ch = elem->FirstChildElement(); ch != nullptr;
         ch = ch->NextSiblingElement()) {
        if (!name.empty() && local_name(ch) != name) continue;
        if (exact_ns.has_value() || core_only) {
            XmlNsScope cs = parent_scope.push_element(ch);
            std::string ns = namespace_uri(ch, cs);
            if (exact_ns.has_value() && ns != *exact_ns) continue;
            if (core_only && !is_core_ns(ns)) continue;
        }
        return ch;
    }
    return nullptr;
}

SBMLImportWarning make_warning(std::string message, std::string severity = "approximated") {
    return SBMLImportWarning{"package:multi", std::move(message), 1, std::move(severity)};
}

bool is_declared_multi_namespace_lower(std::string_view candidate_low) noexcept {
    // Match http://www.sbml.org/sbml/level3/version<d>/multi/version<d>
    static constexpr std::string_view kPrefix = "http://www.sbml.org/sbml/level3/version";
    static constexpr std::string_view kMultiSuffix = "/multi/version";
    if (candidate_low.compare(0, kPrefix.size(), kPrefix) != 0) {
        return false;
    }
    std::size_t qpos = kPrefix.size();
    std::size_t d1 = qpos;
    while (qpos < candidate_low.size() &&
           std::isdigit(static_cast<unsigned char>(candidate_low[qpos]))) {
        ++qpos;
    }
    if (qpos == d1 || candidate_low.compare(qpos, kMultiSuffix.size(), kMultiSuffix) != 0) {
        return false;
    }
    std::size_t d2 = qpos + kMultiSuffix.size();
    std::size_t q2 = d2;
    while (q2 < candidate_low.size() &&
           std::isdigit(static_cast<unsigned char>(candidate_low[q2]))) {
        ++q2;
    }
    return q2 > d2 && q2 == candidate_low.size();
}

std::string find_multi_namespace_in_source(std::string_view source) {
    if (source.empty()) return {};
    std::string lower = ascii_lower(source);
    std::size_t pos = 0;
    while (true) {
        std::size_t hit = lower.find("xmlns:", pos);
        if (hit == std::string::npos) break;
        if (hit > 0 && (std::isalnum(static_cast<unsigned char>(lower[hit - 1])) ||
                        lower[hit - 1] == '_')) {
            pos = hit + 6;
            continue;
        }
        std::size_t p = hit + 6;
        if (p >= lower.size() ||
            !(std::isalnum(static_cast<unsigned char>(lower[p])) || lower[p] == '_')) {
            pos = hit + 6;
            continue;
        }
        while (p < lower.size() &&
               (std::isalnum(static_cast<unsigned char>(lower[p])) || lower[p] == '_')) {
            ++p;
        }
        while (p < lower.size() && std::isspace(static_cast<unsigned char>(lower[p]))) ++p;
        if (p >= lower.size() || lower[p] != '=') {
            pos = p;
            continue;
        }
        ++p;
        while (p < lower.size() && std::isspace(static_cast<unsigned char>(lower[p]))) ++p;
        if (p >= lower.size() || (lower[p] != '"' && lower[p] != '\'')) {
            pos = p;
            continue;
        }
        char q = lower[p++];
        std::size_t end_q = lower.find(q, p);
        if (end_q == std::string::npos) break;
        std::string_view candidate_low(lower.data() + p, end_q - p);
        if (is_declared_multi_namespace_lower(candidate_low)) {
            return std::string(source.substr(p, end_q - p));
        }
        pos = end_q + 1;
    }
    return {};
}

std::string find_multi_namespace(const std::vector<DomNode>& nodes, std::string_view source) {
    if (!source.empty()) {
        std::string from_src = find_multi_namespace_in_source(source);
        if (!from_src.empty()) return from_src;
    }
    for (const auto& n : nodes) {
        if (n.ns.find("/multi/") != std::string::npos) {
            return n.ns;
        }
        for (const TiXmlAttribute* a = n.elem->FirstAttribute(); a != nullptr; a = a->Next()) {
            const std::string& raw = a->NameTStr();
            if (is_xmlns_attr(raw)) continue;
            std::string ans = attr_namespace(raw, n.scope);
            if (ans.find("/multi/") != std::string::npos) {
                return ans;
            }
        }
    }
    for (const auto& n : nodes) {
        for (const TiXmlAttribute* a = n.elem->FirstAttribute(); a != nullptr; a = a->Next()) {
            const std::string& raw = a->NameTStr();
            if (raw.size() <= 6 || raw.compare(0, 6, "xmlns:") != 0) continue;
            const std::string& val = a->ValueStr();
            if (is_declared_multi_namespace_lower(ascii_lower(val))) {
                return val;
            }
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Internal Multi SpeciesType & FlatType representation
// ---------------------------------------------------------------------------

struct InstanceDef {
    std::string id;
    std::string type_id;
    std::string name;
    std::string compartment_reference;
};

struct FeatureDef {
    std::string name;
    OrderedMap<std::string, std::string> value_labels; // value_id -> cleaned label
};

struct SpeciesTypeDef {
    std::string id;
    std::string name;
    bool is_binding_site = false;
    std::string compartment;
    std::vector<std::pair<std::string, std::vector<std::string>>> features;
    OrderedMap<std::string, FeatureDef> feature_definitions;
    OrderedMap<std::string, int> feature_occurs;
    OrderedMap<std::string, std::string> feature_numeric_values;
    std::set<std::string> indexed_feature_ids;
    std::vector<InstanceDef> instances;
    OrderedMap<std::string, std::pair<std::string, std::string>> component_indexes;
    std::vector<std::pair<std::string, std::string>> bonds;
};

struct FlatComponent {
    std::string label;
    std::set<std::string> aliases;
    std::string binding_site_type_id;
    std::vector<std::string> states;
    std::set<std::string> feature_ids;
    OrderedMap<std::string, OrderedMap<std::string, std::string>> feature_values;
    std::string active_state;
    std::string binding_status;
    std::vector<int> bonds;
    bool is_binding_site = false;
    std::shared_ptr<FlatComponent> owner_binding_site;
    bool is_anchor_link = false;
};

struct FlatMolecule {
    std::string name;
    std::set<std::string> aliases;
    std::vector<std::shared_ptr<FlatComponent>> components;
    std::string compartment;
    std::vector<std::string> compartment_path;
    bool is_anchor = false;
};

struct FlatType {
    std::vector<std::shared_ptr<FlatMolecule>> molecules;
    std::vector<std::pair<std::shared_ptr<FlatComponent>, std::shared_ptr<FlatComponent>>> bonds;
    OrderedMap<std::string, std::vector<std::vector<std::shared_ptr<FlatMolecule>>>> scopes;
};

FlatType clone_flat_type(const FlatType& flat) {
    std::unordered_map<const FlatComponent*, std::shared_ptr<FlatComponent>> comp_map;
    std::unordered_map<const FlatMolecule*, std::shared_ptr<FlatMolecule>> mol_map;
    FlatType out;
    out.molecules.reserve(flat.molecules.size());
    for (const auto& mol : flat.molecules) {
        auto new_mol = std::make_shared<FlatMolecule>();
        new_mol->name = mol->name;
        new_mol->aliases = mol->aliases;
        new_mol->compartment = mol->compartment;
        new_mol->compartment_path = mol->compartment_path;
        new_mol->is_anchor = mol->is_anchor;
        new_mol->components.reserve(mol->components.size());
        for (const auto& comp : mol->components) {
            auto copied = std::make_shared<FlatComponent>();
            copied->label = comp->label;
            copied->aliases = comp->aliases;
            copied->binding_site_type_id = comp->binding_site_type_id;
            copied->states = comp->states;
            copied->feature_ids = comp->feature_ids;
            copied->feature_values = comp->feature_values;
            copied->active_state = comp->active_state;
            copied->binding_status = comp->binding_status;
            copied->bonds = comp->bonds;
            copied->is_binding_site = comp->is_binding_site;
            copied->is_anchor_link = comp->is_anchor_link;
            comp_map[comp.get()] = copied;
            new_mol->components.push_back(copied);
        }
        for (std::size_t i = 0; i < mol->components.size(); ++i) {
            if (mol->components[i]->owner_binding_site) {
                auto it = comp_map.find(mol->components[i]->owner_binding_site.get());
                if (it != comp_map.end()) {
                    new_mol->components[i]->owner_binding_site = it->second;
                }
            }
        }
        mol_map[mol.get()] = new_mol;
        out.molecules.push_back(std::move(new_mol));
    }
    for (const auto& [left, right] : flat.bonds) {
        auto lit = comp_map.find(left.get());
        auto rit = comp_map.find(right.get());
        if (lit != comp_map.end() && rit != comp_map.end()) {
            out.bonds.emplace_back(lit->second, rit->second);
        }
    }
    for (const auto& [alias, groups] : flat.scopes) {
        std::vector<std::vector<std::shared_ptr<FlatMolecule>>> cloned_groups;
        for (const auto& grp : groups) {
            std::vector<std::shared_ptr<FlatMolecule>> cg;
            for (const auto& m : grp) {
                auto mit = mol_map.find(m.get());
                if (mit != mol_map.end()) cg.push_back(mit->second);
            }
            cloned_groups.push_back(std::move(cg));
        }
        out.scopes.insert_or_assign(alias, std::move(cloned_groups));
    }
    return out;
}

OrderedMap<std::string, std::vector<MultiComponentAliasLocation>> flat_component_aliases(
    const FlatType& flat) {
    OrderedMap<std::string, std::vector<MultiComponentAliasLocation>> result;
    std::unordered_map<const FlatMolecule*, int> mol_index_by_ptr;
    for (std::size_t i = 0; i < flat.molecules.size(); ++i) {
        mol_index_by_ptr[flat.molecules[i].get()] = static_cast<int>(i);
    }

    auto add = [&](const std::string& alias, const MultiComponentAliasLocation& loc) {
        if (alias.empty()) return;
        auto& vec = result[alias];
        if (std::find(vec.begin(), vec.end(), loc) == vec.end()) {
            vec.push_back(loc);
        }
    };

    std::set<std::string> scoped_aliases;
    for (const auto& [alias, groups] : flat.scopes) {
        if (groups.empty()) continue;
        scoped_aliases.insert(alias);
        for (const auto& group : groups) {
            std::vector<int> indices;
            for (const auto& m : group) {
                auto mit = mol_index_by_ptr.find(m.get());
                if (mit != mol_index_by_ptr.end()) indices.push_back(mit->second);
            }
            if (indices.size() == 1) {
                MultiComponentAliasLocation loc;
                loc.kind = "molecule";
                loc.mol_index = indices[0];
                loc.comp_index = -1;
                add(alias, loc);
            } else if (indices.size() > 1) {
                MultiComponentAliasLocation loc;
                loc.kind = "molecule_group";
                loc.mol_group = std::move(indices);
                loc.comp_index = -1;
                add(alias, loc);
            }
        }
    }

    for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
        const auto& mol = flat.molecules[mi];
        for (const auto& alias : mol->aliases) {
            if (scoped_aliases.count(alias) == 0) {
                MultiComponentAliasLocation loc;
                loc.kind = "molecule";
                loc.mol_index = static_cast<int>(mi);
                loc.comp_index = -1;
                add(alias, loc);
            }
        }
        std::unordered_map<const FlatComponent*, std::vector<int>> owned_by_site;
        for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
            const auto& comp = mol->components[ci];
            if (comp->owner_binding_site) {
                owned_by_site[comp->owner_binding_site.get()].push_back(static_cast<int>(ci));
            }
        }
        for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
            const auto& comp = mol->components[ci];
            if (comp->owner_binding_site) continue;
            auto oit = owned_by_site.find(comp.get());
            MultiComponentAliasLocation loc;
            loc.mol_index = static_cast<int>(mi);
            if (oit != owned_by_site.end() && !oit->second.empty()) {
                loc.kind = "component_group";
                loc.comp_group.push_back(static_cast<int>(ci));
                loc.comp_group.insert(loc.comp_group.end(),
                                      oit->second.begin(), oit->second.end());
            } else {
                loc.kind = "component";
                loc.comp_index = static_cast<int>(ci);
            }
            for (const auto& alias : comp->aliases) {
                add(alias, loc);
            }
        }
    }
    return result;
}

struct FeatureDefExpanded {
    std::string feature_id;
    std::string label;
    std::vector<std::string> states;
    int occurrence = 1;
};

std::vector<FeatureDefExpanded> feature_defs(const SpeciesTypeDef& st) {
    std::vector<FeatureDefExpanded> out;
    for (const auto& [fid, def] : st.feature_definitions) {
        int occur = 1;
        if (auto oit = st.feature_occurs.find(fid); oit != st.feature_occurs.end()) {
            occur = oit->second;
        }
        bool use_indexed = (occur > 1) && (st.indexed_feature_ids.count(fid) > 0);
        std::vector<std::string> states;
        states.reserve(def.value_labels.size());
        for (const auto& [_vid, lbl] : def.value_labels) {
            states.push_back(lbl);
        }
        for (int occ = 1; occ <= occur; ++occ) {
            std::string label = clean_multi(def.name);
            if (use_indexed) {
                label += "_" + std::to_string(occ);
            }
            out.push_back(FeatureDefExpanded{fid, std::move(label), states, occ});
        }
    }
    return out;
}

bool is_complex_type(const std::string& type_id,
                     const OrderedMap<std::string, SpeciesTypeDef>& types) {
    auto it = types.find(type_id);
    if (it == types.end()) return false;
    for (const auto& inst : it->second.instances) {
        auto cit = types.find(inst.type_id);
        if (cit != types.end() && !cit->second.is_binding_site) {
            return true;
        }
    }
    return false;
}

std::vector<std::pair<std::shared_ptr<FlatMolecule>, std::shared_ptr<FlatComponent>>>
find_components(const FlatType& flat_type,
                const std::string& token,
                const std::string& parent = "",
                bool binding_only = false,
                bool primary_only = false) {
    std::vector<std::pair<std::shared_ptr<FlatMolecule>, std::shared_ptr<FlatComponent>>> out;
    for (const auto& mol : flat_type.molecules) {
        if (!parent.empty() && mol->aliases.count(parent) == 0) continue;
        for (const auto& comp : mol->components) {
            if (binding_only && !comp->is_binding_site) continue;
            if (primary_only && comp->owner_binding_site) continue;
            if (comp->aliases.count(token) > 0) {
                out.emplace_back(mol, comp);
            }
        }
    }
    return out;
}

std::optional<std::pair<std::shared_ptr<FlatMolecule>, std::shared_ptr<FlatComponent>>>
find_component(const FlatType& flat_type,
               const std::string& token,
               const std::string& parent = "") {
    auto matches = find_components(flat_type, token, parent);
    if (matches.empty()) return std::nullopt;
    return matches[0];
}

std::vector<std::vector<std::shared_ptr<FlatMolecule>>> find_scope_groups(
    const FlatType& flat_type,
    const std::string& token,
    const std::string& parent = "") {
    std::unordered_set<const FlatMolecule*> allowed_ids;
    for (const auto& m : flat_type.molecules) {
        if (parent.empty() || m->aliases.count(parent) > 0) {
            allowed_ids.insert(m.get());
        }
    }
    std::vector<std::vector<std::shared_ptr<FlatMolecule>>> matched;
    std::set<std::vector<const FlatMolecule*>> seen_keys;
    if (auto sit = flat_type.scopes.find(token); sit != flat_type.scopes.end()) {
        for (const auto& group : sit->second) {
            if (group.empty()) continue;
            bool ok = true;
            std::vector<const FlatMolecule*> key;
            key.reserve(group.size());
            for (const auto& m : group) {
                if (allowed_ids.count(m.get()) == 0) {
                    ok = false;
                    break;
                }
                key.push_back(m.get());
            }
            if (ok && seen_keys.insert(key).second) {
                matched.push_back(group);
            }
        }
    }
    if (!matched.empty()) return matched;
    for (const auto& m : flat_type.molecules) {
        if (allowed_ids.count(m.get()) > 0 && m->aliases.count(token) > 0) {
            matched.push_back({m});
        }
    }
    return matched;
}

void propagate_component_alias(const std::shared_ptr<FlatMolecule>& molecule,
                               const std::shared_ptr<FlatComponent>& component,
                               const std::string& alias) {
    component->aliases.insert(alias);
    for (const auto& other : molecule->components) {
        if (other->owner_binding_site.get() == component.get()) {
            other->aliases.insert(alias);
        }
    }
}

void apply_component_indexes(const SpeciesTypeDef& species_type,
                             FlatType& flat_type,
                             std::vector<SBMLImportWarning>* warnings = nullptr) {
    struct PendingIdx {
        std::string index_id;
        std::string component;
        std::string parent;
    };
    std::vector<PendingIdx> pending;
    for (const auto& [idx_id, cp] : species_type.component_indexes) {
        pending.push_back(PendingIdx{idx_id, cp.first, cp.second});
    }
    while (!pending.empty()) {
        std::vector<PendingIdx> unresolved;
        bool progress = false;
        for (const auto& item : pending) {
            auto group_matches = find_scope_groups(flat_type, item.component, item.parent);
            auto comp_matches = find_components(
                flat_type, item.component, item.parent, false, true);
            std::size_t match_count = group_matches.size() + comp_matches.size();
            if (match_count == 1) {
                if (!group_matches.empty()) {
                    const auto& grp = group_matches[0];
                    for (const auto& mol : grp) {
                        mol->aliases.insert(item.index_id);
                    }
                    flat_type.scopes[item.index_id].push_back(grp);
                } else {
                    propagate_component_alias(comp_matches[0].first, comp_matches[0].second,
                                              item.index_id);
                }
                progress = true;
            } else if (match_count > 1 && warnings != nullptr) {
                std::string scope = item.parent.empty()
                    ? std::string{}
                    : (" under parent \"" + item.parent + "\"");
                warnings->push_back(make_warning(
                    "Multi speciesTypeComponentIndex \"" + item.index_id +
                        "\" in speciesType \"" + species_type.id +
                        "\" is ambiguous for component \"" + item.component + "\"" + scope + ".",
                    "dropped"));
            } else {
                unresolved.push_back(item);
            }
        }
        if (unresolved.empty() || !progress) {
            if (!unresolved.empty() && warnings != nullptr) {
                for (const auto& item : unresolved) {
                    std::string scope = item.parent.empty()
                        ? std::string{}
                        : (" under parent \"" + item.parent + "\"");
                    warnings->push_back(make_warning(
                        "Multi speciesTypeComponentIndex \"" + item.index_id +
                            "\" in speciesType \"" + species_type.id +
                            "\" could not resolve component \"" + item.component + "\"" + scope + ".",
                        "dropped"));
                }
            }
            return;
        }
        pending = std::move(unresolved);
    }
}

std::optional<std::pair<std::shared_ptr<FlatMolecule>, std::shared_ptr<FlatComponent>>>
resolve_bond_endpoint(const SpeciesTypeDef& species_type,
                      const FlatType& flat_type,
                      const std::string& reference) {
    auto direct = find_components(flat_type, reference, "", true, false);
    if (direct.size() == 1) return direct[0];

    std::string component = reference;
    std::string parent;
    if (auto it = species_type.component_indexes.find(reference);
        it != species_type.component_indexes.end()) {
        component = it->second.first;
        parent = it->second.second;
    }
    auto found_list = find_components(flat_type, component, parent, true, false);
    if (found_list.size() == 1) return found_list[0];
    if (auto found = find_component(flat_type, component, parent)) return found;
    if (component != reference) {
        if (auto found2 = find_component(flat_type, reference, parent)) return found2;
    }
    std::vector<std::pair<std::shared_ptr<FlatMolecule>, std::shared_ptr<FlatComponent>>> scoped;
    for (const auto& mol : flat_type.molecules) {
        for (const auto& cand : mol->components) {
            if (cand->is_binding_site && (parent.empty() || mol->aliases.count(parent) > 0)) {
                scoped.emplace_back(mol, cand);
            }
        }
    }
    if (scoped.size() == 1) return scoped[0];
    return std::nullopt;
}

bool bonded_component(const FlatType& flat_type, const FlatComponent* comp) {
    for (const auto& [l, r] : flat_type.bonds) {
        if (l.get() == comp || r.get() == comp) return true;
    }
    return false;
}

OrderedMap<std::string, std::vector<std::string>> compute_anchor_links_by_leaf(
    const OrderedMap<std::string, SpeciesTypeDef>& types) {
    std::function<std::optional<std::string>(const std::string&, std::set<std::string>)> first_leaf_type =
        [&](const std::string& type_id, std::set<std::string> stack) -> std::optional<std::string> {
            if (stack.count(type_id) > 0) return std::nullopt;
            auto tit = types.find(type_id);
            if (tit == types.end()) return std::nullopt;
            std::vector<const InstanceDef*> children;
            for (const auto& inst : tit->second.instances) {
                auto cit = types.find(inst.type_id);
                if (cit != types.end() && !cit->second.is_binding_site) {
                    children.push_back(&inst);
                }
            }
            if (children.empty()) return type_id;
            stack.insert(type_id);
            return first_leaf_type(children[0]->type_id, std::move(stack));
        };

    OrderedMap<std::string, std::vector<std::string>> links;
    for (const auto& [type_id, st] : types) {
        if (st.is_binding_site) continue;
        std::vector<const InstanceDef*> children;
        bool has_direct_sites = false;
        for (const auto& inst : st.instances) {
            auto cit = types.find(inst.type_id);
            if (cit == types.end()) continue;
            if (!cit->second.is_binding_site) {
                children.push_back(&inst);
            } else {
                has_direct_sites = true;
            }
        }
        if (children.empty()) continue;
        bool has_direct_features = !st.feature_definitions.empty();
        if (!has_direct_features && !has_direct_sites) continue;
        std::string link_label = "__in_" + clean_multi(type_id);
        for (const auto* inst : children) {
            auto leaf = first_leaf_type(inst->type_id, {});
            if (leaf.has_value()) {
                auto& vec = links[*leaf];
                if (std::find(vec.begin(), vec.end(), link_label) == vec.end()) {
                    vec.push_back(link_label);
                }
            }
        }
    }
    return links;
}

void add_binding_site_to_molecule(
    FlatMolecule& molecule,
    const InstanceDef& instance,
    const SpeciesTypeDef& target,
    const std::string& parent_type_id,
    const std::string& effective_compartment,
    std::vector<SBMLImportWarning>& warnings,
    const OrderedMap<std::string, OrderedMap<std::string, std::string>>& compartment_references,
    const OrderedMap<std::string, std::string>& compartment_types) {
    if (!instance.compartment_reference.empty()) {
        std::string resolved;
        if (auto it = compartment_references.find(effective_compartment);
            it != compartment_references.end()) {
            if (auto rit = it->second.find(instance.compartment_reference);
                rit != it->second.end()) {
                resolved = rit->second;
            }
        }
        if (resolved.empty()) {
            warnings.push_back(make_warning(
                "Multi speciesTypeInstance \"" + instance.id +
                    "\" references unknown compartmentReference \"" +
                    instance.compartment_reference + "\".",
                "dropped"));
        }
    }
    const std::string& target_compartment = target.compartment;
    std::string effective_comp_type;
    if (auto ctit = compartment_types.find(effective_compartment); ctit != compartment_types.end()) {
        effective_comp_type = ctit->second;
    }
    if (instance.compartment_reference.empty() &&
        !effective_compartment.empty() &&
        !target_compartment.empty() &&
        effective_compartment != target_compartment &&
        effective_comp_type != target_compartment) {
        warnings.push_back(make_warning(
            "Multi binding-site instance \"" + instance.id + "\" in speciesType \"" +
                parent_type_id + "\" uses compartment \"" + target_compartment +
                "\" inconsistent with containing compartment \"" + effective_compartment +
                "\" without a compartmentReference.",
            "dropped"));
    }

    std::string instance_label = (!instance.name.empty() && instance.name != instance.id)
        ? instance.name
        : (!target.name.empty() ? target.name : target.id);
    std::string label = clean_pattern_name(
        instance_label, !instance.id.empty() ? instance.id : target.id);
    std::set<std::string> aliases;
    if (!instance.id.empty()) aliases.insert(instance.id);
    if (!instance.type_id.empty()) aliases.insert(instance.type_id);
    if (!target.id.empty()) aliases.insert(target.id);

    bool has_repeated_or_multi = target.feature_definitions.size() > 1;
    if (!has_repeated_or_multi) {
        for (const auto& [_fid, occ] : target.feature_occurs) {
            if (occ > 1) {
                has_repeated_or_multi = true;
                break;
            }
        }
    }
    if (!has_repeated_or_multi) {
        std::vector<std::string> states;
        std::set<std::string> seen_states;
        std::set<std::string> feature_ids;
        OrderedMap<std::string, OrderedMap<std::string, std::string>> feature_values;
        for (const auto& fd : feature_defs(target)) {
            feature_ids.insert(fd.feature_id);
            feature_values.insert_or_assign(
                fd.feature_id, target.feature_definitions.at(fd.feature_id).value_labels);
            for (const auto& val : fd.states) {
                std::string cv = clean_multi(val);
                if (seen_states.insert(cv).second) {
                    states.push_back(std::move(cv));
                }
            }
        }
        auto comp = std::make_shared<FlatComponent>();
        comp->label = std::move(label);
        comp->aliases = std::move(aliases);
        comp->binding_site_type_id = instance.type_id;
        comp->states = std::move(states);
        comp->feature_ids = std::move(feature_ids);
        comp->feature_values = std::move(feature_values);
        comp->is_binding_site = true;
        molecule.components.push_back(std::move(comp));
        return;
    }

    auto site_comp = std::make_shared<FlatComponent>();
    site_comp->label = label;
    site_comp->aliases = aliases;
    site_comp->binding_site_type_id = instance.type_id;
    site_comp->is_binding_site = true;
    molecule.components.push_back(site_comp);

    std::set<std::string> existing_aux_labels;
    for (const auto& c : molecule.components) {
        if (c->owner_binding_site) existing_aux_labels.insert(c->label);
    }
    for (const auto& [fid, fdef] : target.feature_definitions) {
        int occur = 1;
        if (auto oit = target.feature_occurs.find(fid); oit != target.feature_occurs.end()) {
            occur = oit->second;
        }
        std::string clean_fname = clean_multi(fdef.name);
        if (clean_fname.empty()) clean_fname = clean_multi(fid);
        std::string aux_label = label + "__" + clean_fname;
        if (existing_aux_labels.count(aux_label) > 0) {
            aux_label = clean_multi(instance.id) + "__" + clean_fname;
        }
        existing_aux_labels.insert(aux_label);
        std::vector<std::string> cleaned_states;
        std::set<std::string> seen_st;
        for (const auto& [_vid, val] : fdef.value_labels) {
            std::string cv = clean_multi(val);
            if (seen_st.insert(cv).second) {
                cleaned_states.push_back(std::move(cv));
            }
        }
        for (int occ = 0; occ < occur; ++occ) {
            auto aux = std::make_shared<FlatComponent>();
            aux->label = aux_label;
            aux->aliases = aliases;
            aux->states = cleaned_states;
            aux->feature_ids = {fid};
            aux->feature_values.insert_or_assign(fid, fdef.value_labels);
            aux->is_binding_site = false;
            aux->owner_binding_site = site_comp;
            molecule.components.push_back(std::move(aux));
        }
    }
}

void attach_species_type_bonds(const SpeciesTypeDef& species_type,
                               FlatType& flat,
                               std::vector<SBMLImportWarning>& warnings) {
    const std::string& type_id = species_type.id;
    for (const auto& [site1, site2] : species_type.bonds) {
        auto ep1 = resolve_bond_endpoint(species_type, flat, site1);
        auto ep2 = resolve_bond_endpoint(species_type, flat, site2);
        if (!ep1.has_value() || !ep2.has_value()) {
            warnings.push_back(make_warning(
                "Multi bond in speciesType \"" + type_id +
                    "\" could not resolve its endpoints \"" + site1 + "\" and \"" + site2 + "\".",
                "dropped"));
            continue;
        }
        if (!ep1->second->is_binding_site || !ep2->second->is_binding_site) {
            warnings.push_back(make_warning(
                "Multi bond in speciesType \"" + type_id +
                    "\" must connect two binding-site components.",
                "dropped"));
            continue;
        }
        if (ep1->second.get() == ep2->second.get()) {
            warnings.push_back(make_warning(
                "Multi bond in speciesType \"" + type_id +
                    "\" connects a binding site instance to itself; a bond must connect two distinct binding-site instances.",
                "dropped"));
            continue;
        }
        if (bonded_component(flat, ep1->second.get()) ||
            bonded_component(flat, ep2->second.get())) {
            warnings.push_back(make_warning(
                "Multi bond in speciesType \"" + type_id +
                    "\" reuses a binding site; Multi bonds are one-to-one.",
                "dropped"));
            continue;
        }
        flat.bonds.emplace_back(ep1->second, ep2->second);
    }
}

FlatType flatten_type(
    const std::string& type_id,
    const OrderedMap<std::string, SpeciesTypeDef>& types,
    std::vector<SBMLImportWarning>& warnings,
    std::vector<std::string> stack,
    const OrderedMap<std::string, OrderedMap<std::string, std::string>>& compartment_references,
    const std::string& inherited_compartment,
    const OrderedMap<std::string, std::string>& compartment_types,
    std::vector<std::string> compartment_path,
    const OrderedMap<std::string, std::vector<std::string>>& anchor_links_by_leaf) {
    auto tit = types.find(type_id);
    if (tit == types.end()) {
        warnings.push_back(make_warning(
            "Multi speciesType \"" + type_id + "\" is undefined.", "dropped"));
        return FlatType{};
    }
    if (std::find(stack.begin(), stack.end(), type_id) != stack.end()) {
        warnings.push_back(make_warning(
            "SBML Multi speciesType hierarchy contains a cycle at \"" + type_id +
                "\"; the affected structure was not executable.",
            "dropped"));
        return FlatType{};
    }

    const SpeciesTypeDef& species_type = tit->second;
    std::string effective_compartment =
        !inherited_compartment.empty() ? inherited_compartment : species_type.compartment;
    if (!effective_compartment.empty() &&
        (compartment_path.empty() || compartment_path.back() != effective_compartment)) {
        compartment_path.push_back(effective_compartment);
    }

    std::vector<const InstanceDef*> children;
    std::vector<const InstanceDef*> direct_binding_instances;
    for (const auto& inst : species_type.instances) {
        auto it = types.find(inst.type_id);
        if (it != types.end()) {
            if (!it->second.is_binding_site) {
                children.push_back(&inst);
            } else {
                direct_binding_instances.push_back(&inst);
            }
        }
    }

    FlatType flat;
    if (children.empty()) {
        auto molecule = std::make_shared<FlatMolecule>();
        molecule->name = clean_pattern_name(species_type.name, species_type.id);
        molecule->aliases.insert(species_type.id);
        molecule->compartment = effective_compartment;
        molecule->compartment_path = compartment_path;

        for (const auto& fd : feature_defs(species_type)) {
            auto comp = std::make_shared<FlatComponent>();
            comp->label = clean_multi(fd.label);
            for (const auto& v : fd.states) {
                comp->states.push_back(clean_multi(v));
            }
            comp->feature_ids.insert(fd.feature_id);
            comp->feature_values.insert_or_assign(
                fd.feature_id, species_type.feature_definitions.at(fd.feature_id).value_labels);
            molecule->components.push_back(std::move(comp));
        }

        for (const auto& inst : species_type.instances) {
            auto it = types.find(inst.type_id);
            if (it == types.end()) {
                warnings.push_back(make_warning(
                    "SBML Multi speciesTypeInstance \"" + inst.id +
                        "\" references undefined speciesType \"" + inst.type_id + "\".",
                    "dropped"));
                continue;
            }
            if (!it->second.is_binding_site) continue;
            add_binding_site_to_molecule(
                *molecule, inst, it->second, type_id, effective_compartment,
                warnings, compartment_references, compartment_types);
        }

        if (auto alit = anchor_links_by_leaf.find(type_id); alit != anchor_links_by_leaf.end()) {
            for (const auto& link_label : alit->second) {
                auto link_comp = std::make_shared<FlatComponent>();
                link_comp->label = link_label;
                link_comp->is_binding_site = false;
                link_comp->is_anchor_link = true;
                molecule->components.push_back(std::move(link_comp));
            }
        }

        flat.molecules.push_back(molecule);
        flat.scopes[type_id].push_back({molecule});
        apply_component_indexes(species_type, flat, &warnings);
        attach_species_type_bonds(species_type, flat, warnings);
        return flat;
    }

    std::vector<std::pair<const InstanceDef*, FlatType>> child_results;
    stack.push_back(type_id);
    for (const auto& inst : species_type.instances) {
        auto it = types.find(inst.type_id);
        if (it == types.end()) {
            warnings.push_back(make_warning(
                "SBML Multi speciesTypeInstance \"" + inst.id +
                    "\" references undefined speciesType \"" + inst.type_id + "\".",
                "dropped"));
            continue;
        }
        if (it->second.is_binding_site) continue;

        std::string instance_compartment;
        if (!inst.compartment_reference.empty()) {
            if (auto crit = compartment_references.find(effective_compartment);
                crit != compartment_references.end()) {
                if (auto rit = crit->second.find(inst.compartment_reference);
                    rit != crit->second.end()) {
                    instance_compartment = rit->second;
                }
            }
            if (instance_compartment.empty()) {
                warnings.push_back(make_warning(
                    "Multi speciesTypeInstance \"" + inst.id +
                        "\" references unknown compartmentReference \"" +
                        inst.compartment_reference + "\".",
                    "dropped"));
            }
        }

        const std::string& child_compartment = it->second.compartment;
        std::string effective_comp_type;
        if (auto ctit = compartment_types.find(effective_compartment);
            ctit != compartment_types.end()) {
            effective_comp_type = ctit->second;
        }
        if (inst.compartment_reference.empty() &&
            !effective_compartment.empty() &&
            !child_compartment.empty() &&
            effective_compartment != child_compartment &&
            effective_comp_type != child_compartment) {
            warnings.push_back(make_warning(
                "SpeciesTypeInstance \"" + inst.id + "\" in speciesType \"" + type_id +
                    "\" uses child compartment \"" + child_compartment +
                    "\" inconsistent with containing compartment \"" + effective_compartment +
                    "\" without a compartmentReference.",
                "dropped"));
        }

        std::string target_compartment;
        if (!instance_compartment.empty()) {
            target_compartment = instance_compartment;
        } else if (!effective_compartment.empty() && !child_compartment.empty() &&
                   (effective_compartment == child_compartment ||
                    effective_comp_type == child_compartment)) {
            target_compartment = effective_compartment;
        } else {
            target_compartment = !child_compartment.empty() ? child_compartment : effective_compartment;
        }

        FlatType child = flatten_type(
            inst.type_id, types, warnings, stack, compartment_references,
            target_compartment, compartment_types, compartment_path, anchor_links_by_leaf);
        for (const auto& mol : child.molecules) {
            mol->aliases.insert(inst.id);
            mol->aliases.insert(inst.type_id);
        }
        for (const auto& [alias, groups] : child.scopes) {
            auto& dst = flat.scopes[alias];
            dst.insert(dst.end(), groups.begin(), groups.end());
        }
        if (!child.molecules.empty()) {
            flat.scopes[inst.id].push_back(child.molecules);
            flat.scopes[inst.type_id].push_back(child.molecules);
        }
        flat.molecules.insert(flat.molecules.end(), child.molecules.begin(), child.molecules.end());
        flat.bonds.insert(flat.bonds.end(), child.bonds.begin(), child.bonds.end());
        child_results.emplace_back(&inst, std::move(child));
    }

    if (!species_type.feature_definitions.empty() || !direct_binding_instances.empty()) {
        auto anchor = std::make_shared<FlatMolecule>();
        anchor->name = "__multi_comp_" + clean_multi(type_id);
        anchor->aliases.insert(type_id);
        anchor->compartment = effective_compartment;
        anchor->compartment_path = compartment_path;
        anchor->is_anchor = true;

        for (const auto& fd : feature_defs(species_type)) {
            auto comp = std::make_shared<FlatComponent>();
            comp->label = clean_multi(fd.label);
            for (const auto& v : fd.states) {
                comp->states.push_back(clean_multi(v));
            }
            comp->feature_ids.insert(fd.feature_id);
            comp->feature_values.insert_or_assign(
                fd.feature_id, species_type.feature_definitions.at(fd.feature_id).value_labels);
            anchor->components.push_back(std::move(comp));
        }
        for (const auto* inst : direct_binding_instances) {
            add_binding_site_to_molecule(
                *anchor, *inst, types.at(inst->type_id), type_id, effective_compartment,
                warnings, compartment_references, compartment_types);
        }
        std::string link_label = "__in_" + clean_multi(type_id);
        for (const auto& [inst, child] : child_results) {
            if (child.molecules.empty()) continue;
            auto child_root = child.molecules[0];
            std::shared_ptr<FlatComponent> child_link;
            for (const auto& comp : child_root->components) {
                if (comp->is_anchor_link && comp->label == link_label &&
                    !bonded_component(flat, comp.get())) {
                    child_link = comp;
                    break;
                }
            }
            if (!child_link) {
                child_link = std::make_shared<FlatComponent>();
                child_link->label = link_label;
                child_link->is_binding_site = false;
                child_link->is_anchor_link = true;
                child_root->components.push_back(child_link);
            }
            auto anchor_link = std::make_shared<FlatComponent>();
            anchor_link->label = "__child_" + clean_multi(inst->type_id);
            anchor_link->is_binding_site = false;
            anchor_link->is_anchor_link = true;
            anchor->components.push_back(anchor_link);
            flat.bonds.emplace_back(anchor_link, child_link);
        }
        flat.molecules.push_back(std::move(anchor));
    }

    for (const auto& mol : flat.molecules) {
        mol->aliases.insert(type_id);
    }
    if (!flat.molecules.empty()) {
        flat.scopes[type_id].push_back(flat.molecules);
    }
    apply_component_indexes(species_type, flat, &warnings);
    attach_species_type_bonds(species_type, flat, warnings);
    return flat;
}

std::string render_flat_type(FlatType& flat, bool show_states = true) {
    for (const auto& mol : flat.molecules) {
        for (const auto& comp : mol->components) {
            comp->bonds.clear();
        }
    }
    int bond_number = 0;
    for (const auto& [left, right] : flat.bonds) {
        ++bond_number;
        left->bonds.push_back(bond_number);
        right->bonds.push_back(bond_number);
    }

    std::vector<std::string> rendered_molecules;
    rendered_molecules.reserve(flat.molecules.size());
    for (const auto& mol : flat.molecules) {
        std::vector<std::string> comps;
        comps.reserve(mol->components.size());
        for (const auto& comp : mol->components) {
            std::string r = comp->label;
            if (!comp->active_state.empty()) {
                r += "~" + comp->active_state;
            } else if (show_states && !comp->states.empty()) {
                r += "~" + join_strings(comp->states, "~");
            }
            if (!comp->bonds.empty()) {
                for (int b : comp->bonds) {
                    r += "!" + std::to_string(b);
                }
            } else if (comp->binding_status == "bound") {
                r += "!+";
            } else if (comp->binding_status == "either") {
                r += "!?";
            }
            comps.push_back(std::move(r));
        }
        std::string rm = mol->name + "(" + join_strings(comps, ",") + ")";
        if (!mol->compartment.empty()) {
            rm += "@" + clean_multi(mol->compartment);
        }
        rendered_molecules.push_back(std::move(rm));
    }
    return join_strings(rendered_molecules, ".");
}

// ---------------------------------------------------------------------------
// Orthogonal DNF solver
// ---------------------------------------------------------------------------

struct DnfExpansionLimit : std::exception {};

struct FeatureAtom {
    std::string feature_id;
    std::vector<std::pair<int, int>> targets;
    int occur = 1;
    std::vector<std::string> unique_values;
    std::set<std::string> allowed;
    bool full_domain = false;
};

struct FeatureClause {
    std::string kind; // "and", "or", "not"
    std::vector<FeatureAtom> atoms;
};

using BranchAssignment = std::map<std::pair<int, int>, std::string>;

bool bipartite_satisfiable(const std::vector<std::string>& slot_values,
                           const std::vector<std::pair<int, const std::set<std::string>*>>& reqs) {
    std::vector<const std::set<std::string>*> expanded;
    for (const auto& [occur, allowed] : reqs) {
        for (int i = 0; i < occur; ++i) expanded.push_back(allowed);
    }
    if (expanded.size() > slot_values.size()) return false;
    std::vector<bool> used(slot_values.size(), false);
    std::function<bool(std::size_t)> match = [&](std::size_t req_idx) -> bool {
        if (req_idx == expanded.size()) return true;
        const std::set<std::string>* allowed = expanded[req_idx];
        for (std::size_t s = 0; s < slot_values.size(); ++s) {
            if (!used[s] && allowed->count(slot_values[s]) > 0) {
                used[s] = true;
                if (match(req_idx + 1)) return true;
                used[s] = false;
            }
        }
        return false;
    };
    return match(0);
}

std::vector<BranchAssignment> solve_orthogonal_dnf(
    const std::vector<std::pair<int, int>>& slots,
    const std::map<std::pair<int, int>, std::vector<std::string>>& domains,
    const std::vector<FeatureClause>& clauses) {
    auto eval_atom = [](const FeatureAtom& atom,
                        const BranchAssignment& assignment) -> std::optional<bool> {
        int definitely_in = 0;
        int unassigned = 0;
        for (const auto& pos : atom.targets) {
            auto it = assignment.find(pos);
            if (it == assignment.end()) {
                ++unassigned;
            } else if (atom.allowed.count(it->second) > 0) {
                ++definitely_in;
            }
        }
        if (definitely_in >= atom.occur) return true;
        if (definitely_in + unassigned < atom.occur) return false;
        return std::nullopt;
    };

    auto eval_and_atoms = [&](const std::vector<FeatureAtom>& atoms,
                              const BranchAssignment& assignment) -> std::optional<bool> {
        std::map<std::vector<std::pair<int, int>>, std::vector<const FeatureAtom*>> grouped;
        for (const auto& atom : atoms) {
            grouped[atom.targets].push_back(&atom);
        }
        bool undecided = false;
        for (const auto& [target_tuple, group] : grouped) {
            if (group.size() == 1) {
                auto val = eval_atom(*group[0], assignment);
                if (val.has_value() && !*val) return false;
                if (!val.has_value()) undecided = true;
                continue;
            }
            for (const auto* atom : group) {
                auto val = eval_atom(*atom, assignment);
                if (val.has_value() && !*val) return false;
            }
            bool all_assigned = true;
            for (const auto& pos : target_tuple) {
                if (assignment.find(pos) == assignment.end()) {
                    all_assigned = false;
                    break;
                }
            }
            if (all_assigned) {
                std::vector<std::string> slot_vals;
                slot_vals.reserve(target_tuple.size());
                for (const auto& pos : target_tuple) {
                    slot_vals.push_back(assignment.at(pos));
                }
                std::vector<std::pair<int, const std::set<std::string>*>> reqs;
                reqs.reserve(group.size());
                for (const auto* atom : group) {
                    reqs.emplace_back(atom->occur, &atom->allowed);
                }
                if (!bipartite_satisfiable(slot_vals, reqs)) return false;
            } else {
                undecided = true;
            }
        }
        return undecided ? std::nullopt : std::optional<bool>(true);
    };

    auto eval_clause = [&](const FeatureClause& clause,
                           const BranchAssignment& assignment) -> std::optional<bool> {
        if (clause.kind == "and") {
            return eval_and_atoms(clause.atoms, assignment);
        }
        if (clause.kind == "or") {
            bool undecided = false;
            for (const auto& atom : clause.atoms) {
                auto val = eval_atom(atom, assignment);
                if (val.has_value() && *val) return true;
                if (!val.has_value()) undecided = true;
            }
            return undecided ? std::nullopt : std::optional<bool>(false);
        }
        if (clause.kind == "not") {
            auto inner = eval_and_atoms(clause.atoms, assignment);
            if (!inner.has_value()) return std::nullopt;
            return !(*inner);
        }
        return false;
    };

    std::vector<FeatureAtom> top_and_atoms;
    std::vector<FeatureClause> other_clauses;
    for (const auto& c : clauses) {
        if (c.kind == "and") {
            top_and_atoms.insert(top_and_atoms.end(), c.atoms.begin(), c.atoms.end());
        } else {
            other_clauses.push_back(c);
        }
    }

    auto eval_all = [&](const BranchAssignment& assignment) -> std::optional<bool> {
        bool undecided = false;
        if (!top_and_atoms.empty()) {
            auto val = eval_and_atoms(top_and_atoms, assignment);
            if (val.has_value() && !*val) return false;
            if (!val.has_value()) undecided = true;
        }
        for (const auto& c : other_clauses) {
            auto val = eval_clause(c, assignment);
            if (val.has_value() && !*val) return false;
            if (!val.has_value()) undecided = true;
        }
        return undecided ? std::nullopt : std::optional<bool>(true);
    };

    int emitted_count = 0;
    std::function<std::vector<BranchAssignment>(std::size_t, BranchAssignment&)> solve =
        [&](std::size_t index, BranchAssignment& assignment) -> std::vector<BranchAssignment> {
        auto status = eval_all(assignment);
        if (status.has_value() && *status) {
            ++emitted_count;
            if (emitted_count > kMaxDnfPatterns) {
                throw DnfExpansionLimit{};
            }
            return {assignment};
        }
        if ((status.has_value() && !*status) || index >= slots.size()) {
            return {};
        }
        const auto& pos = slots[index];
        auto dit = domains.find(pos);
        if (dit == domains.end() || dit->second.empty()) return {};

        std::vector<std::vector<BranchAssignment>> per_value;
        per_value.reserve(dit->second.size());
        for (const auto& val : dit->second) {
            assignment[pos] = val;
            per_value.push_back(solve(index + 1, assignment));
        }
        assignment.erase(pos);

        // Collapse don't-care slot if all domain values yield identical downstream assignments
        using StrippedBranch = std::vector<std::pair<std::pair<int, int>, std::string>>;
        using StrippedSet = std::vector<StrippedBranch>;
        std::vector<StrippedSet> stripped_sets;
        stripped_sets.reserve(per_value.size());
        for (const auto& branches : per_value) {
            StrippedSet ss;
            ss.reserve(branches.size());
            for (const auto& branch : branches) {
                StrippedBranch sb;
                for (const auto& [k, v] : branch) {
                    if (k != pos) sb.emplace_back(k, v);
                }
                ss.push_back(std::move(sb));
            }
            std::sort(ss.begin(), ss.end());
            stripped_sets.push_back(std::move(ss));
        }
        bool all_equal = !stripped_sets.empty();
        for (std::size_t i = 1; i < stripped_sets.size(); ++i) {
            if (stripped_sets[i] != stripped_sets[0]) {
                all_equal = false;
                break;
            }
        }
        if (all_equal) {
            int reduce = static_cast<int>((per_value.size() - 1) * per_value[0].size());
            if (reduce > 0) emitted_count -= reduce;
            std::vector<BranchAssignment> collapsed;
            collapsed.reserve(per_value[0].size());
            for (const auto& branch : per_value[0]) {
                BranchAssignment copy = branch;
                copy.erase(pos);
                collapsed.push_back(std::move(copy));
            }
            return collapsed;
        }
        std::vector<BranchAssignment> combined;
        for (auto& branches : per_value) {
            for (auto& b : branches) combined.push_back(std::move(b));
        }
        return combined;
    };

    BranchAssignment init;
    return solve(0, init);
}

void specialize_flat_compartments(
    FlatType& flat,
    const std::string& species_id,
    const std::string& type_compartment,
    const std::string& species_compartment,
    const OrderedMap<std::string, OrderedMap<std::string, std::string>>& compartment_references,
    const OrderedMap<std::string, std::string>& compartment_types,
    const OrderedMap<std::string, std::string>& compartment_is_type,
    std::vector<SBMLImportWarning>& warnings) {
    if (species_compartment.empty() || type_compartment == species_compartment) return;
    if (type_compartment.empty()) {
        for (const auto& mol : flat.molecules) {
            if (mol->compartment.empty()) mol->compartment = species_compartment;
        }
        return;
    }
    auto ctit = compartment_types.find(species_compartment);
    if (ctit == compartment_types.end() || ctit->second != type_compartment) return;

    for (const auto& mol : flat.molecules) {
        if (mol->compartment == type_compartment) {
            mol->compartment = species_compartment;
            continue;
        }
        if (mol->compartment.empty()) continue;
        auto is_t_it = compartment_is_type.find(mol->compartment);
        if (is_t_it == compartment_is_type.end() || is_t_it->second != "true") continue;

        std::vector<std::string> path = mol->compartment_path;
        if (path.empty()) {
            path = {type_compartment, mol->compartment};
        } else if (path[0] != type_compartment) {
            path.insert(path.begin(), type_compartment);
        }
        std::string current = species_compartment;
        bool failed = false;
        for (std::size_t idx = 1; idx < path.size(); ++idx) {
            const std::string& step = path[idx];
            if (step.empty() || step == current) continue;
            auto step_ist = compartment_is_type.find(step);
            if (step_ist == compartment_is_type.end() || step_ist->second != "true") {
                current = step;
                continue;
            }
            std::set<std::string> matching_targets;
            if (auto r_it = compartment_references.find(current);
                r_it != compartment_references.end()) {
                for (const auto& [_ref_id, target_comp] : r_it->second) {
                    auto t_it = compartment_types.find(target_comp);
                    if (t_it != compartment_types.end() && t_it->second == step) {
                        matching_targets.insert(target_comp);
                    }
                }
            }
            if (matching_targets.size() == 1) {
                current = *matching_targets.begin();
            } else {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id + "\" in compartment \"" +
                        species_compartment +
                        "\" cannot unambiguously specialize nested compartmentType \"" +
                        step + "\" (" + std::to_string(matching_targets.size()) +
                        " concrete match(es)).",
                    "dropped"));
                failed = true;
                break;
            }
        }
        if (!failed) {
            mol->compartment = current;
        }
    }
}

std::optional<std::string> species_pattern_from_multi(
    const TiXmlElement* species_elem,
    const XmlNsScope& species_scope,
    const std::string& type_id,
    const OrderedMap<std::string, SpeciesTypeDef>& types,
    std::string_view ns,
    std::vector<SBMLImportWarning>& warnings,
    const OrderedMap<std::string, OrderedMap<std::string, std::string>>& compartment_references,
    const OrderedMap<std::string, std::string>& compartment_types,
    const OrderedMap<std::string, std::string>& compartment_is_type,
    const std::string& species_compartment,
    bool initialized_by_assignment,
    std::set<std::string>* abstract_species_ids,
    OrderedMap<std::string, std::vector<std::pair<int, int>>>* species_component_positions,
    OrderedMap<std::string, std::vector<std::pair<int, int>>>* species_explicit_binding_positions,
    OrderedMap<std::string, std::vector<std::string>>* species_pattern_variants,
    OrderedMap<std::string, std::vector<std::vector<std::pair<int, int>>>>* species_variant_component_positions,
    const OrderedMap<std::string, std::vector<std::string>>& anchor_links_by_leaf,
    const std::set<std::string>* force_expand_feature_ids,
    std::vector<BranchAssignment>* out_branch_assignments,
    OrderedMap<std::string, OrderedMap<std::pair<int, std::string>, std::set<std::string>>>* species_allowed_feature_states) {
    FlatType flat = flatten_type(
        type_id, types, warnings, {}, compartment_references, "",
        compartment_types, {}, anchor_links_by_leaf);
    if (flat.molecules.empty()) return std::nullopt;

    std::string species_id = attr_any(species_elem, "id");
    std::unordered_set<const FlatComponent*> bonded_components;
    for (const auto& [l, r] : flat.bonds) {
        bonded_components.insert(l.get());
        bonded_components.insert(r.get());
    }
    for (const auto& mol : flat.molecules) {
        for (const auto& comp : mol->components) {
            if (comp->is_binding_site && bonded_components.count(comp.get()) == 0) {
                comp->binding_status = "either";
            }
        }
    }
    const std::string& type_compartment = types.at(type_id).compartment;
    specialize_flat_compartments(
        flat, species_id, type_compartment, species_compartment,
        compartment_references, compartment_types, compartment_is_type, warnings);

    struct RawClauseEntry {
        const TiXmlElement* feature_elem;
        std::string inherited_component;
    };
    std::vector<std::pair<std::string, std::vector<RawClauseEntry>>> raw_clauses;
    if (const TiXmlElement* feature_parent = first_child_ns(
            species_elem, species_scope, "listOfSpeciesFeatures", ns)) {
        XmlNsScope fp_scope = species_scope.push_element(feature_parent);
        for (const TiXmlElement* ch = feature_parent->FirstChildElement(); ch != nullptr;
             ch = ch->NextSiblingElement()) {
            XmlNsScope cs = fp_scope.push_element(ch);
            std::string cns = namespace_uri(ch, cs);
            if (cns != ns) continue;
            std::string_view cloc = local_name(ch);
            if (cloc == "speciesFeature") {
                raw_clauses.push_back({"and", {{ch, ""}}});
            } else if (cloc == "subListOfSpeciesFeatures") {
                std::string rel = ascii_lower(attr_any(ch, "relation"));
                std::string inherited_comp = attr_any(ch, "component");
                if (rel == "and" || rel == "or" || rel == "not") {
                    std::vector<RawClauseEntry> entries;
                    for (const TiXmlElement* feat :
                         direct_children_ns(ch, cs, "speciesFeature", ns)) {
                        entries.push_back({feat, inherited_comp});
                    }
                    raw_clauses.push_back({std::move(rel), std::move(entries)});
                } else {
                    warnings.push_back(make_warning(
                        "SBML subListOfSpeciesFeatures relation \"" + rel + "\" is unsupported.",
                        "dropped"));
                }
            }
        }
    }

    auto resolve_feature_atom = [&](const TiXmlElement* feat,
                                    const std::string& inherited_component) -> std::optional<FeatureAtom> {
        XmlNsScope feat_scope = resolve_ns_scope(feat);
        std::string feature_id = attr_any(feat, "speciesFeatureType");
        std::string component_token = attr_any(feat, "component");
        if (component_token.empty()) component_token = inherited_component;
        std::string raw_occur = attr_any(feat, "occur");
        auto occ_opt = parse_int_strict(raw_occur);
        int occur = occ_opt.value_or(0);
        if (raw_occur.empty() || occur <= 0) {
            warnings.push_back(make_warning(
                "Multi speciesFeature \"" + feature_id +
                    "\" has an invalid occur; the species pattern was not reconstructed.",
                "dropped"));
            return std::nullopt;
        }

        const TiXmlElement* values_parent = first_child_ns(
            feat, feat_scope, "listOfSpeciesFeatureValues", ns);
        XmlNsScope vp_scope = values_parent ? feat_scope.push_element(values_parent) : feat_scope;
        std::vector<std::string> raw_values;
        for (const TiXmlElement* val_el :
             direct_children_ns(values_parent, vp_scope, "speciesFeatureValue", ns)) {
            raw_values.push_back(attr_any(val_el, "value"));
        }

        std::vector<std::pair<int, int>> target_positions;
        std::vector<std::shared_ptr<FlatComponent>> target_components;
        for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
            const auto& mol = flat.molecules[mi];
            for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
                const auto& comp = mol->components[ci];
                if (comp->feature_ids.count(feature_id) == 0) continue;
                if (!component_token.empty()) {
                    if (comp->aliases.count(component_token) > 0 ||
                        mol->aliases.count(component_token) > 0) {
                        target_positions.emplace_back(static_cast<int>(mi), static_cast<int>(ci));
                        target_components.push_back(comp);
                    }
                } else {
                    target_positions.emplace_back(static_cast<int>(mi), static_cast<int>(ci));
                    target_components.push_back(comp);
                }
            }
        }
        if (raw_values.empty()) {
            warnings.push_back(make_warning(
                "Multi speciesFeature \"" + feature_id +
                    "\" has no required speciesFeatureValue children.",
                "dropped"));
            return std::nullopt;
        }
        if (static_cast<int>(target_components.size()) < occur) {
            warnings.push_back(make_warning(
                "Multi speciesFeature \"" + feature_id + "\" occur=" + std::to_string(occur) +
                    " on species \"" + species_id + "\" is " +
                    (target_components.empty()
                         ? "not resolvable."
                         : "ambiguous or exceeds the remaining feature instances."),
                "dropped"));
            return std::nullopt;
        }

        const auto& fv_map = target_components[0]->feature_values;
        OrderedMap<std::string, std::string> empty_vl;
        const auto& value_labels = fv_map.contains(feature_id) ? fv_map.at(feature_id) : empty_vl;
        std::vector<std::string> values;
        for (const auto& rv : raw_values) {
            auto vlit = value_labels.find(rv);
            if (vlit == value_labels.end()) {
                warnings.push_back(make_warning(
                    "Multi speciesFeature \"" + feature_id + "\" value \"" + rv +
                        "\" is not defined by its component.",
                    "dropped"));
                continue;
            }
            values.push_back(clean_multi(vlit->second));
        }
        if (values.empty()) return std::nullopt;

        std::vector<std::string> unique_values;
        std::set<std::string> seen_u;
        for (const auto& v : values) {
            if (seen_u.insert(v).second) unique_values.push_back(v);
        }
        std::set<std::string> raw_set(raw_values.begin(), raw_values.end());
        std::set<std::string> label_keys;
        for (const auto& [k, _] : value_labels) label_keys.insert(k);
        bool full_domain = !value_labels.empty() && (raw_set == label_keys);

        FeatureAtom atom;
        atom.feature_id = std::move(feature_id);
        atom.targets = std::move(target_positions);
        atom.occur = occur;
        atom.unique_values = std::move(unique_values);
        atom.allowed = std::set<std::string>(atom.unique_values.begin(), atom.unique_values.end());
        atom.full_domain = full_domain;
        return atom;
    };

    std::vector<FeatureClause> resolved_clauses;
    bool needs_dnf = false;
    for (const auto& [rel, entries] : raw_clauses) {
        std::vector<FeatureAtom> atoms;
        for (const auto& entry : entries) {
            auto atom = resolve_feature_atom(entry.feature_elem, entry.inherited_component);
            if (atom.has_value()) {
                if (atom->unique_values.size() > 1 && !atom->full_domain) {
                    needs_dnf = true;
                }
                atoms.push_back(std::move(*atom));
            }
        }
        if (rel == "or" || rel == "not") {
            needs_dnf = true;
        }
        if (!atoms.empty()) {
            resolved_clauses.push_back(FeatureClause{rel, std::move(atoms)});
        }
    }

    // Apply outwardBindingSite annotations before DNF cloning
    std::vector<std::pair<int, int>> explicit_binding_positions;
    std::set<std::pair<int, int>> explicit_either_positions;
    std::set<std::string> seen_outward_components;
    std::unordered_set<const FlatComponent*> seen_outward_targets;
    if (const TiXmlElement* outward_list = first_child_ns(
            species_elem, species_scope, "listOfOutwardBindingSites", ns)) {
        XmlNsScope ol_scope = species_scope.push_element(outward_list);
        for (const TiXmlElement* outward :
             direct_children_ns(outward_list, ol_scope, "outwardBindingSite", ns)) {
            std::string component_token = attr_any(outward, "component");
            std::string raw_status = attr_any(outward, "bindingStatus");
            std::string status = ascii_lower(raw_status);
            if (component_token.empty() || raw_status.empty()) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite on species \"" + species_id +
                        "\" requires component and bindingStatus attributes.",
                    "dropped"));
                continue;
            }
            if (!seen_outward_components.insert(component_token).second) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite component \"" + component_token +
                        "\" is listed more than once on a species.",
                    "dropped"));
                continue;
            }
            if (status != "unbound" && status != "bound" && status != "either") {
                warnings.push_back(make_warning(
                    "Unsupported Multi bindingStatus \"" + status + "\" on species \"" +
                        species_id + "\".",
                    "dropped"));
                continue;
            }
            struct OutTarget {
                int mi;
                int ci;
                std::shared_ptr<FlatComponent> comp;
            };
            std::vector<OutTarget> targets;
            for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
                const auto& mol = flat.molecules[mi];
                for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
                    const auto& comp = mol->components[ci];
                    if (comp->aliases.count(component_token) > 0 && !comp->owner_binding_site) {
                        targets.push_back({static_cast<int>(mi), static_cast<int>(ci), comp});
                    }
                }
            }
            if (targets.size() != 1) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite component \"" + component_token + "\" on species \"" +
                        species_id + "\" is " +
                        (targets.empty() ? "not resolvable." : "ambiguous."),
                    "dropped"));
                continue;
            }
            const auto& tgt = targets[0];
            if (!tgt.comp->is_binding_site) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite component \"" + component_token +
                        "\" does not identify a binding-site component.",
                    "dropped"));
                continue;
            }
            if (bonded_components.count(tgt.comp.get()) > 0) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite component \"" + component_token +
                        "\" is already used by an inSpeciesTypeBond.",
                    "dropped"));
                continue;
            }
            if (!seen_outward_targets.insert(tgt.comp.get()).second) {
                warnings.push_back(make_warning(
                    "Multi outwardBindingSite component \"" + component_token + "\" on species \"" +
                        species_id + "\" refers to a binding site already listed via another alias.",
                    "dropped"));
                continue;
            }
            tgt.comp->binding_status = status;
            if (status == "unbound" || status == "bound") {
                explicit_binding_positions.emplace_back(tgt.mi, tgt.ci);
            } else if (status == "either") {
                explicit_either_positions.emplace(tgt.mi, tgt.ci);
            }
        }
    }

    if (species_allowed_feature_states != nullptr && !resolved_clauses.empty()) {
        OrderedMap<std::pair<int, std::string>, std::set<std::string>> allowed_map;
        for (const auto& clause : resolved_clauses) {
            for (const auto& atom : clause.atoms) {
                for (const auto& pos : atom.targets) {
                    const auto& comp = flat.molecules[pos.first]->components[pos.second];
                    std::pair<int, std::string> key{pos.first, comp->label};
                    std::set<std::string> vals;
                    if (clause.kind == "not") {
                        for (const auto& st : comp->states) {
                            if (atom.allowed.count(st) == 0) vals.insert(st);
                        }
                    } else {
                        vals = atom.allowed;
                    }
                    if (!vals.empty()) {
                        allowed_map[key].insert(vals.begin(), vals.end());
                    }
                }
            }
        }
        if (!allowed_map.empty()) {
            species_allowed_feature_states->insert_or_assign(species_id, std::move(allowed_map));
        }
    }

    if (force_expand_feature_ids != nullptr && !force_expand_feature_ids->empty()) {
        needs_dnf = true;
    }

    std::vector<BranchAssignment> branch_assignments;
    if (!needs_dnf) {
        BranchAssignment single_assignment;
        std::set<std::pair<std::string, std::pair<int, int>>> used_feature_occurrences;
        for (const auto& clause : resolved_clauses) {
            for (const auto& atom : clause.atoms) {
                std::vector<std::pair<int, int>> available;
                for (const auto& pos : atom.targets) {
                    if (used_feature_occurrences.count({atom.feature_id, pos}) == 0) {
                        available.push_back(pos);
                    }
                }
                if (static_cast<int>(available.size()) < atom.occur) {
                    warnings.push_back(make_warning(
                        "Multi speciesFeature \"" + atom.feature_id + "\" occur=" +
                            std::to_string(atom.occur) + " on species \"" + species_id +
                            "\" is " +
                            (available.empty()
                                 ? "not resolvable."
                                 : "ambiguous or exceeds the remaining feature instances."),
                        "dropped"));
                    continue;
                }
                for (int i = 0; i < atom.occur; ++i) {
                    used_feature_occurrences.insert({atom.feature_id, available[i]});
                    if (atom.unique_values.size() == 1) {
                        single_assignment[available[i]] = atom.unique_values[0];
                    }
                }
            }
        }
        branch_assignments.push_back(std::move(single_assignment));
    } else {
        std::vector<std::pair<int, int>> slots;
        std::map<std::pair<int, int>, std::vector<std::string>> domains;
        for (const auto& clause : resolved_clauses) {
            for (const auto& atom : clause.atoms) {
                for (const auto& pos : atom.targets) {
                    if (domains.find(pos) == domains.end()) {
                        slots.push_back(pos);
                        domains[pos] = flat.molecules[pos.first]->components[pos.second]->states;
                    }
                }
            }
        }
        if (force_expand_feature_ids != nullptr && !force_expand_feature_ids->empty()) {
            for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
                for (std::size_t ci = 0; ci < flat.molecules[mi]->components.size(); ++ci) {
                    const auto& comp = flat.molecules[mi]->components[ci];
                    bool intersects = false;
                    for (const auto& fid : comp->feature_ids) {
                        if (force_expand_feature_ids->count(fid) > 0) {
                            intersects = true;
                            break;
                        }
                    }
                    if (intersects) {
                        std::pair<int, int> pos{static_cast<int>(mi), static_cast<int>(ci)};
                        if (domains.find(pos) == domains.end()) {
                            slots.push_back(pos);
                            domains[pos] = comp->states;
                        }
                    }
                }
            }
        }
        try {
            branch_assignments = solve_orthogonal_dnf(slots, domains, resolved_clauses);
        } catch (const DnfExpansionLimit&) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id + "\" feature disjunction exceeds the " +
                    std::to_string(kMaxDnfPatterns) + "-pattern DNF expansion limit.",
                "dropped"));
            return std::nullopt;
        }
        if (branch_assignments.empty()) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id +
                    "\" feature constraints are unsatisfiable (empty state set).",
                "dropped"));
            return std::nullopt;
        }

        OrderedMap<std::pair<int, std::string>, std::vector<std::pair<int, int>>> repeated_label_groups;
        for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
            for (std::size_t ci = 0; ci < flat.molecules[mi]->components.size(); ++ci) {
                const auto& comp = flat.molecules[mi]->components[ci];
                if (!comp->feature_ids.empty() && !comp->is_binding_site) {
                    repeated_label_groups[{static_cast<int>(mi), comp->label}].emplace_back(
                        static_cast<int>(mi), static_cast<int>(ci));
                }
            }
        }
        std::vector<std::vector<std::pair<int, int>>> symmetric_groups;
        for (const auto& [_key, grp] : repeated_label_groups) {
            if (grp.size() > 1) {
                bool any_in_dom = false;
                for (const auto& pos : grp) {
                    if (domains.find(pos) != domains.end()) {
                        any_in_dom = true;
                        break;
                    }
                }
                if (any_in_dom) symmetric_groups.push_back(grp);
            }
        }
        std::vector<std::pair<int, int>> expand_slots;
        if (force_expand_feature_ids != nullptr && !force_expand_feature_ids->empty()) {
            for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
                for (std::size_t ci = 0; ci < flat.molecules[mi]->components.size(); ++ci) {
                    const auto& comp = flat.molecules[mi]->components[ci];
                    for (const auto& fid : comp->feature_ids) {
                        if (force_expand_feature_ids->count(fid) > 0) {
                            expand_slots.emplace_back(static_cast<int>(mi), static_cast<int>(ci));
                            break;
                        }
                    }
                }
            }
        }
        for (const auto& grp : symmetric_groups) {
            for (const auto& pos : grp) {
                if (domains.find(pos) == domains.end()) {
                    domains[pos] = flat.molecules[pos.first]->components[pos.second]->states;
                }
                if (std::find(expand_slots.begin(), expand_slots.end(), pos) == expand_slots.end()) {
                    expand_slots.push_back(pos);
                }
            }
        }
        if (!expand_slots.empty()) {
            std::vector<BranchAssignment> expanded;
            for (const auto& branch : branch_assignments) {
                std::vector<std::pair<int, int>> missing;
                for (const auto& pos : expand_slots) {
                    if (branch.find(pos) == branch.end()) missing.push_back(pos);
                }
                if (missing.empty()) {
                    expanded.push_back(branch);
                    continue;
                }
                std::vector<BranchAssignment> queue{branch};
                for (const auto& pos : missing) {
                    std::vector<BranchAssignment> next_queue;
                    auto dit = domains.find(pos);
                    if (dit != domains.end()) {
                        for (const auto& item : queue) {
                            for (const auto& val : dit->second) {
                                BranchAssignment nxt = item;
                                nxt[pos] = val;
                                next_queue.push_back(std::move(nxt));
                                if (static_cast<int>(next_queue.size()) > kMaxDnfPatterns) {
                                    warnings.push_back(make_warning(
                                        "Multi species \"" + species_id +
                                            "\" feature-count stratification exceeds " +
                                            std::to_string(kMaxDnfPatterns) + " patterns.",
                                        "dropped"));
                                    return std::nullopt;
                                }
                            }
                        }
                    }
                    queue = std::move(next_queue);
                }
                for (auto& item : queue) expanded.push_back(std::move(item));
            }
            branch_assignments = std::move(expanded);
        }
        if (!symmetric_groups.empty()) {
            std::set<std::pair<int, int>> sym_slot_set;
            for (const auto& grp : symmetric_groups) {
                for (const auto& pos : grp) sym_slot_set.insert(pos);
            }
            using SymSig = std::pair<
                std::vector<std::pair<std::pair<int, int>, std::string>>,
                std::vector<std::vector<std::string>>>;
            std::set<SymSig> seen_signatures;
            std::vector<BranchAssignment> deduped;
            for (auto& branch : branch_assignments) {
                std::vector<std::pair<std::pair<int, int>, std::string>> non_sym;
                for (const auto& [k, v] : branch) {
                    if (sym_slot_set.count(k) == 0) non_sym.emplace_back(k, v);
                }
                std::vector<std::vector<std::string>> sym_sig;
                sym_sig.reserve(symmetric_groups.size());
                for (const auto& grp : symmetric_groups) {
                    std::vector<std::string> gs;
                    gs.reserve(grp.size());
                    for (const auto& pos : grp) {
                        auto bit = branch.find(pos);
                        gs.push_back(bit != branch.end() ? bit->second : "");
                    }
                    std::sort(gs.begin(), gs.end());
                    sym_sig.push_back(std::move(gs));
                }
                SymSig sig{std::move(non_sym), std::move(sym_sig)};
                if (seen_signatures.insert(std::move(sig)).second) {
                    deduped.push_back(std::move(branch));
                }
            }
            branch_assignments = std::move(deduped);
        }
    }

    if (out_branch_assignments != nullptr) {
        *out_branch_assignments = branch_assignments;
    }

    bool has_positive_initial = initialized_by_assignment;
    for (const char* attr_name : {"initialAmount", "initialConcentration"}) {
        std::string raw = attr_any(species_elem, attr_name);
        if (auto dv = parse_double_strict(raw); dv.has_value() && *dv > 0.0) {
            has_positive_initial = true;
        }
    }

    bool multi_branch = branch_assignments.size() > 1;
    const BranchAssignment& first_branch = branch_assignments[0];
    bool has_unconstrained_site = false;
    bool has_unconstrained_feature = false;
    for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
        const auto& mol = flat.molecules[mi];
        for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
            const auto& comp = mol->components[ci];
            if (comp->is_binding_site &&
                bonded_components.count(comp.get()) == 0 &&
                comp->binding_status != "unbound") {
                has_unconstrained_site = true;
            }
            if (!comp->feature_ids.empty() &&
                first_branch.find({static_cast<int>(mi), static_cast<int>(ci)}) ==
                    first_branch.end()) {
                has_unconstrained_feature = true;
            }
        }
    }
    bool is_abstract = multi_branch || has_unconstrained_site || has_unconstrained_feature;
    if (abstract_species_ids != nullptr && is_abstract) {
        abstract_species_ids->insert(species_id);
    }

    if (has_positive_initial) {
        if (multi_branch) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id +
                    "\" has a positive initial pool but its feature disjunction matches multiple concrete states (not every speciesFeature occurrence has one value).",
                "dropped"));
        } else {
            for (std::size_t mi = 0; mi < flat.molecules.size(); ++mi) {
                const auto& mol = flat.molecules[mi];
                for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
                    const auto& comp = mol->components[ci];
                    if (comp->is_binding_site &&
                        bonded_components.count(comp.get()) == 0 &&
                        comp->binding_status != "unbound") {
                        warnings.push_back(make_warning(
                            "Multi species \"" + species_id +
                                "\" has a positive initial pool but not all outward binding sites are explicitly unbound.",
                            "dropped"));
                    }
                    if (!comp->feature_ids.empty() &&
                        first_branch.find({static_cast<int>(mi), static_cast<int>(ci)}) ==
                            first_branch.end()) {
                        warnings.push_back(make_warning(
                            "Multi species \"" + species_id +
                                "\" has a positive initial pool but not every speciesFeature occurrence has one value.",
                            "dropped"));
                    }
                }
            }
        }
    }

    std::vector<std::string> rendered_variants;
    std::vector<std::vector<std::pair<int, int>>> variant_positions;
    rendered_variants.reserve(branch_assignments.size());
    variant_positions.reserve(branch_assignments.size());

    for (const auto& assignment : branch_assignments) {
        FlatType branch_flat = clone_flat_type(flat);
        for (const auto& [pos, val] : assignment) {
            branch_flat.molecules[pos.first]->components[pos.second]->active_state = val;
        }
        std::unordered_set<const FlatComponent*> branch_bonded;
        for (const auto& [l, r] : branch_flat.bonds) {
            branch_bonded.insert(l.get());
            branch_bonded.insert(r.get());
        }
        std::vector<std::pair<int, int>> retained_positions;
        std::unordered_map<std::string, int> mol_name_counts;
        for (const auto& mol : branch_flat.molecules) {
            mol_name_counts[mol->name] += 1;
        }
        for (std::size_t mi = 0; mi < branch_flat.molecules.size(); ++mi) {
            const auto& mol = branch_flat.molecules[mi];
            std::unordered_map<std::string, int> comp_label_counts;
            for (const auto& c : mol->components) {
                comp_label_counts[c->label] += 1;
            }
            bool has_repeated_context = mol_name_counts[mol->name] > 1;
            std::vector<std::shared_ptr<FlatComponent>> retained;
            for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
                const auto& comp = mol->components[ci];
                std::pair<int, int> pos{static_cast<int>(mi), static_cast<int>(ci)};
                if (comp->is_binding_site &&
                    comp->binding_status == "either" &&
                    branch_bonded.count(comp.get()) == 0 &&
                    explicit_either_positions.count(pos) == 0 &&
                    comp->active_state.empty() &&
                    comp_label_counts[comp->label] <= 1 &&
                    !has_repeated_context) {
                    continue;
                }
                if (comp->is_anchor_link &&
                    branch_bonded.count(comp.get()) == 0 &&
                    is_abstract) {
                    continue;
                }
                retained.push_back(comp);
                retained_positions.push_back(pos);
            }
            mol->components = std::move(retained);
        }
        rendered_variants.push_back(render_flat_type(branch_flat, false));
        variant_positions.push_back(std::move(retained_positions));
    }

    if (species_component_positions != nullptr) {
        species_component_positions->insert_or_assign(species_id, variant_positions[0]);
    }
    if (species_variant_component_positions != nullptr) {
        species_variant_component_positions->insert_or_assign(species_id, variant_positions);
    }
    if (species_explicit_binding_positions != nullptr) {
        species_explicit_binding_positions->insert_or_assign(
            species_id, std::move(explicit_binding_positions));
    }
    if (species_pattern_variants != nullptr) {
        species_pattern_variants->insert_or_assign(species_id, rendered_variants);
    }
    return rendered_variants[0];
}

// ---------------------------------------------------------------------------
// Multi markup vocabulary validation
// ---------------------------------------------------------------------------

const std::unordered_set<std::string_view>& multi_elements() {
    static const std::unordered_set<std::string_view> kSet = {
        "listOfCompartmentReferences",
        "compartmentReference",
        "listOfSpeciesTypes",
        "speciesType",
        "bindingSiteSpeciesType",
        "listOfSpeciesTypeInstances",
        "speciesTypeInstance",
        "listOfSpeciesTypeComponentIndexes",
        "speciesTypeComponentIndex",
        "listOfInSpeciesTypeBonds",
        "inSpeciesTypeBond",
        "listOfSpeciesFeatureTypes",
        "speciesFeatureType",
        "listOfPossibleSpeciesFeatureValues",
        "possibleSpeciesFeatureValue",
        "listOfSpeciesFeatures",
        "speciesFeature",
        "listOfSpeciesFeatureValues",
        "speciesFeatureValue",
        "listOfOutwardBindingSites",
        "outwardBindingSite",
        "subListOfSpeciesFeatures",
        "intraSpeciesReaction",
        "listOfSpeciesTypeComponentMapsInProduct",
        "speciesTypeComponentMapInProduct",
    };
    return kSet;
}

const std::unordered_map<std::string_view, std::unordered_set<std::string_view>>&
multi_element_attributes() {
    static const std::unordered_map<std::string_view, std::unordered_set<std::string_view>> kMap = {
        {"bindingSiteSpeciesType", {"id", "name", "compartment"}},
        {"speciesType", {"id", "name", "compartment"}},
        {"speciesTypeInstance", {"id", "name", "speciesType", "compartmentReference"}},
        {"speciesTypeComponentIndex", {"id", "name", "component", "identifyingParent"}},
        {"inSpeciesTypeBond", {"id", "name", "bindingSite1", "bindingSite2"}},
        {"speciesFeatureType", {"id", "name", "occur"}},
        {"possibleSpeciesFeatureValue", {"id", "name", "numericValue"}},
        {"speciesFeature", {"id", "name", "speciesFeatureType", "occur", "component"}},
        {"speciesFeatureValue", {"value"}},
        {"outwardBindingSite", {"id", "name", "component", "bindingStatus"}},
        {"compartmentReference", {"id", "name", "compartment"}},
        {"subListOfSpeciesFeatures", {"id", "name", "relation", "component"}},
        {"speciesTypeComponentMapInProduct",
         {"id", "name", "reactant", "reactantComponent", "productComponent"}},
        {"ci", {"representationType", "speciesReference"}},
    };
    return kMap;
}

const std::unordered_map<std::string_view, std::unordered_set<std::string_view>>&
multi_list_children() {
    static const std::unordered_map<std::string_view, std::unordered_set<std::string_view>> kMap = {
        {"listOfCompartmentReferences", {"compartmentReference"}},
        {"listOfSpeciesTypes", {"speciesType", "bindingSiteSpeciesType"}},
        {"listOfSpeciesTypeInstances", {"speciesTypeInstance"}},
        {"listOfSpeciesTypeComponentIndexes", {"speciesTypeComponentIndex"}},
        {"listOfInSpeciesTypeBonds", {"inSpeciesTypeBond"}},
        {"listOfSpeciesFeatureTypes", {"speciesFeatureType"}},
        {"listOfPossibleSpeciesFeatureValues", {"possibleSpeciesFeatureValue"}},
        {"listOfSpeciesFeatures", {"speciesFeature", "subListOfSpeciesFeatures"}},
        {"subListOfSpeciesFeatures", {"speciesFeature"}},
        {"listOfSpeciesFeatureValues", {"speciesFeatureValue"}},
        {"listOfOutwardBindingSites", {"outwardBindingSite"}},
        {"listOfSpeciesTypeComponentMapsInProduct", {"speciesTypeComponentMapInProduct"}},
    };
    return kMap;
}

const std::unordered_map<std::string_view, std::unordered_set<std::string_view>>&
core_multi_attributes() {
    static const std::unordered_map<std::string_view, std::unordered_set<std::string_view>> kMap = {
        {"sbml", {"required"}},
        {"species", {"speciesType"}},
        {"compartment", {"compartmentType", "isType"}},
        {"speciesReference", {"compartmentReference"}},
        {"modifierSpeciesReference", {"compartmentReference"}},
        {"ci", {"representationType", "speciesReference"}},
    };
    return kMap;
}

const std::unordered_map<std::string_view, std::vector<std::string_view>>&
multi_required_attributes() {
    static const std::unordered_map<std::string_view, std::vector<std::string_view>> kMap = {
        {"compartmentReference", {"compartment"}},
        {"speciesType", {"id"}},
        {"bindingSiteSpeciesType", {"id"}},
        {"speciesTypeInstance", {"id", "speciesType"}},
        {"speciesTypeComponentIndex", {"id", "component"}},
        {"inSpeciesTypeBond", {"bindingSite1", "bindingSite2"}},
        {"speciesFeatureType", {"id", "occur"}},
        {"possibleSpeciesFeatureValue", {"id"}},
        {"speciesFeature", {"speciesFeatureType", "occur"}},
        {"speciesFeatureValue", {"value"}},
        {"outwardBindingSite", {"component", "bindingStatus"}},
        {"subListOfSpeciesFeatures", {"relation"}},
        {"intraSpeciesReaction", {"id"}},
        {"speciesTypeComponentMapInProduct",
         {"reactant", "reactantComponent", "productComponent"}},
    };
    return kMap;
}

const std::vector<std::string_view>& multi_container_names_sorted() {
    static const std::vector<std::string_view> kVec = {
        "listOfCompartmentReferences",
        "listOfInSpeciesTypeBonds",
        "listOfOutwardBindingSites",
        "listOfPossibleSpeciesFeatureValues",
        "listOfSpeciesFeatureTypes",
        "listOfSpeciesFeatureValues",
        "listOfSpeciesFeatures",
        "listOfSpeciesTypeComponentIndexes",
        "listOfSpeciesTypeComponentMapsInProduct",
        "listOfSpeciesTypeInstances",
        "listOfSpeciesTypes",
    };
    return kVec;
}

const std::unordered_map<std::string_view, std::unordered_set<std::string_view>>&
multi_allowed_parents() {
    static const std::unordered_map<std::string_view, std::unordered_set<std::string_view>> kMap = {
        {"listOfCompartmentReferences", {"compartment"}},
        {"compartmentReference", {"listOfCompartmentReferences"}},
        {"listOfSpeciesTypes", {"model"}},
        {"speciesType", {"listOfSpeciesTypes"}},
        {"bindingSiteSpeciesType", {"listOfSpeciesTypes"}},
        {"listOfSpeciesTypeInstances", {"speciesType", "bindingSiteSpeciesType"}},
        {"speciesTypeInstance", {"listOfSpeciesTypeInstances"}},
        {"listOfSpeciesTypeComponentIndexes", {"speciesType", "bindingSiteSpeciesType"}},
        {"speciesTypeComponentIndex", {"listOfSpeciesTypeComponentIndexes"}},
        {"listOfInSpeciesTypeBonds", {"speciesType", "bindingSiteSpeciesType"}},
        {"inSpeciesTypeBond", {"listOfInSpeciesTypeBonds"}},
        {"listOfSpeciesFeatureTypes", {"speciesType", "bindingSiteSpeciesType"}},
        {"speciesFeatureType", {"listOfSpeciesFeatureTypes"}},
        {"listOfPossibleSpeciesFeatureValues", {"speciesFeatureType"}},
        {"possibleSpeciesFeatureValue", {"listOfPossibleSpeciesFeatureValues"}},
        {"listOfSpeciesFeatures", {"species"}},
        {"speciesFeature", {"listOfSpeciesFeatures", "subListOfSpeciesFeatures"}},
        {"subListOfSpeciesFeatures", {"listOfSpeciesFeatures"}},
        {"listOfSpeciesFeatureValues", {"speciesFeature"}},
        {"speciesFeatureValue", {"listOfSpeciesFeatureValues"}},
        {"listOfOutwardBindingSites", {"species"}},
        {"outwardBindingSite", {"listOfOutwardBindingSites"}},
        {"intraSpeciesReaction", {"listOfReactions"}},
        {"listOfSpeciesTypeComponentMapsInProduct", {"speciesReference"}},
        {"speciesTypeComponentMapInProduct", {"listOfSpeciesTypeComponentMapsInProduct"}},
    };
    return kMap;
}

const std::unordered_map<std::string_view, std::unordered_set<std::string_view>>&
multi_allowed_children() {
    static const std::unordered_map<std::string_view, std::unordered_set<std::string_view>> kMap = {
        {"listOfCompartmentReferences", {"compartmentReference"}},
        {"compartmentReference", {}},
        {"listOfSpeciesTypes", {"speciesType", "bindingSiteSpeciesType"}},
        {"speciesType",
         {"listOfSpeciesFeatureTypes", "listOfSpeciesTypeInstances",
          "listOfSpeciesTypeComponentIndexes", "listOfInSpeciesTypeBonds"}},
        {"bindingSiteSpeciesType",
         {"listOfSpeciesFeatureTypes", "listOfSpeciesTypeComponentIndexes",
          "listOfInSpeciesTypeBonds"}},
        {"listOfSpeciesTypeInstances", {"speciesTypeInstance"}},
        {"speciesTypeInstance", {}},
        {"listOfSpeciesTypeComponentIndexes", {"speciesTypeComponentIndex"}},
        {"speciesTypeComponentIndex", {}},
        {"listOfInSpeciesTypeBonds", {"inSpeciesTypeBond"}},
        {"inSpeciesTypeBond", {}},
        {"listOfSpeciesFeatureTypes", {"speciesFeatureType"}},
        {"speciesFeatureType", {"listOfPossibleSpeciesFeatureValues"}},
        {"listOfPossibleSpeciesFeatureValues", {"possibleSpeciesFeatureValue"}},
        {"possibleSpeciesFeatureValue", {}},
        {"listOfSpeciesFeatures", {"speciesFeature", "subListOfSpeciesFeatures"}},
        {"speciesFeature", {"listOfSpeciesFeatureValues"}},
        {"listOfSpeciesFeatureValues", {"speciesFeatureValue"}},
        {"speciesFeatureValue", {}},
        {"listOfOutwardBindingSites", {"outwardBindingSite"}},
        {"outwardBindingSite", {}},
        {"subListOfSpeciesFeatures", {"speciesFeature"}},
        {"intraSpeciesReaction",
         {"listOfReactants", "listOfProducts", "listOfModifiers", "kineticLaw"}},
        {"listOfSpeciesTypeComponentMapsInProduct", {"speciesTypeComponentMapInProduct"}},
        {"speciesTypeComponentMapInProduct", {}},
    };
    return kMap;
}

bool is_sid_attr_key(std::string_view key) noexcept {
    return key == "id" || key == "component" || key == "identifyingParent" ||
           key == "bindingSite1" || key == "bindingSite2" || key == "speciesType" ||
           key == "compartmentReference" || key == "compartment" ||
           key == "compartmentType" || key == "reactant" ||
           key == "reactantComponent" || key == "productComponent" ||
           key == "value" || key == "numericValue" ||
           key == "speciesFeatureType" || key == "speciesReference";
}

bool validate_multi_markup(const std::vector<DomNode>& nodes,
                           const std::unordered_map<const TiXmlElement*, std::size_t>& index_map,
                           std::string_view ns,
                           std::vector<SBMLImportWarning>& warnings) {
    bool invalid = false;

    std::unordered_set<const TiXmlElement*> metadata_nodes;
    for (const auto& node : nodes) {
        if (is_core_ns(node.ns) && (node.local == "notes" || node.local == "annotation")) {
            std::function<void(const TiXmlElement*)> mark_desc = [&](const TiXmlElement* el) {
                metadata_nodes.insert(el);
                for (const TiXmlElement* ch = el->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    mark_desc(ch);
                }
            };
            mark_desc(node.elem);
        }
    }

    auto mark = [&](std::string msg) {
        invalid = true;
        warnings.push_back(make_warning(std::move(msg), "dropped"));
    };

    auto validate_value = [&](const DomNode& node,
                              std::string_view key,
                              std::string_view value,
                              std::string_view key_ns) {
        if (key_ns != ns && !key_ns.empty()) return;
        std::string loc(node.local);
        if (is_sid_attr_key(key)) {
            if (!is_valid_sid(value)) {
                mark("Multi attribute \"" + std::string(key) + "\" on " + loc +
                     " has invalid SId/SIdRef value \"" + std::string(value) + "\".");
            }
        } else if (key == "occur") {
            if (!is_positive_integer_str(value)) {
                mark("Multi attribute \"occur\" on " + loc + " must be a positiveInteger.");
            }
        } else if (key == "bindingStatus") {
            if (value != "bound" && value != "unbound" && value != "either") {
                mark("Multi attribute \"bindingStatus\" on " + loc +
                     " has invalid value \"" + std::string(value) + "\".");
            }
        } else if (key == "relation") {
            if (value != "and" && value != "or" && value != "not") {
                mark("Multi attribute \"relation\" on " + loc +
                     " has invalid value \"" + std::string(value) + "\".");
            }
        } else if (key == "representationType") {
            if (value != "sum" && value != "numericValue") {
                mark("Multi attribute \"representationType\" on " + loc +
                     " has invalid value \"" + std::string(value) + "\".");
            }
        } else if (key == "required" || key == "isType") {
            if (value != "true" && value != "false" && value != "1" && value != "0") {
                mark("Multi boolean attribute \"" + std::string(key) + "\" on " + loc +
                     " has invalid value \"" + std::string(value) + "\".");
            }
        }
    };

    static const std::unordered_set<std::string_view> kMultiCoreAttrs = {"metaid", "sboTerm"};
    static const std::unordered_set<std::string_view> kIntraCoreAttrs = {
        "id", "name", "reversible", "fast", "compartment", "metaid", "sboTerm"};
    static const std::unordered_set<std::string_view> kMultiCoreChildren = {
        "listOfReactants", "listOfProducts", "listOfModifiers", "kineticLaw"};
    static const std::unordered_set<std::string_view> kCoreParentNames = {
        "model", "compartment", "species", "listOfReactions", "speciesReference"};

    for (const auto& node : nodes) {
        if (metadata_nodes.count(node.elem) > 0) continue;
        if (node.ns.find("/multi/") != std::string::npos && node.ns != ns) {
            mark("Unsupported SBML Multi element namespace \"" + node.ns + "\".");
            continue;
        }
        if (node.ns == ns) {
            if (multi_elements().count(node.local) == 0) {
                mark("Unsupported SBML Multi element \"" + std::string(node.local) +
                     "\"; its semantics are not reconstructed.");
            }
            const DomNode* parent_node = nullptr;
            if (node.parent != nullptr) {
                auto pit = index_map.find(node.parent);
                if (pit != index_map.end()) parent_node = &nodes[pit->second];
            }
            std::string_view parent_local = parent_node ? parent_node->local : std::string_view{};
            auto ap_it = multi_allowed_parents().find(node.local);
            if (ap_it != multi_allowed_parents().end()) {
                if (ap_it->second.count(parent_local) == 0) {
                    mark("SBML Multi element \"" + std::string(node.local) +
                         "\" is not allowed inside core or Multi parent \"" +
                         (parent_local.empty() ? std::string("<root>") : std::string(parent_local)) +
                         "\".");
                } else if (!ap_it->second.empty() && parent_node != nullptr) {
                    if (kCoreParentNames.count(parent_local) > 0) {
                        if (!is_core_ns(parent_node->ns)) {
                            mark("SBML Multi element \"" + std::string(node.local) +
                                 "\" has parent \"" + std::string(parent_local) +
                                 "\" in namespace \"" + parent_node->ns +
                                 "\"; expected SBML Level 3 Core namespace.");
                        }
                    } else if (parent_node->ns != ns) {
                        mark("SBML Multi element \"" + std::string(node.local) +
                             "\" has parent \"" + std::string(parent_local) +
                             "\" in namespace \"" + parent_node->ns +
                             "\"; expected \"" + std::string(ns) + "\".");
                    }
                }
            }

            std::unordered_set<std::string_view> allowed;
            if (node.local != "intraSpeciesReaction") {
                if (auto a_it = multi_element_attributes().find(node.local);
                    a_it != multi_element_attributes().end()) {
                    allowed = a_it->second;
                }
            }
            if (auto r_it = multi_required_attributes().find(node.local);
                r_it != multi_required_attributes().end()) {
                for (std::string_view req_attr : r_it->second) {
                    if (attr_any(node.elem, req_attr).empty()) {
                        mark("Multi " + std::string(node.local) +
                             " is missing required attribute \"" + std::string(req_attr) + "\".");
                    }
                }
            }
            for (const TiXmlAttribute* a = node.elem->FirstAttribute(); a != nullptr; a = a->Next()) {
                const std::string& raw = a->NameTStr();
                if (is_xmlns_attr(raw)) continue;
                std::string key_ns = attr_namespace(raw, node.scope);
                std::string_view key_local = tag_local_name(raw);
                if (key_ns == ns) {
                    if (allowed.count(key_local) == 0) {
                        mark("Unexpected Multi attribute \"" + std::string(key_local) +
                             "\" on " + std::string(node.local) + ".");
                    } else {
                        validate_value(node, key_local, a->ValueStr(), key_ns);
                    }
                } else if (is_core_ns(key_ns)) {
                    if (kMultiCoreAttrs.count(key_local) == 0) {
                        mark("Unexpected core attribute \"" + std::string(key_local) +
                             "\" on Multi " + std::string(node.local) + ".");
                    }
                } else if (key_ns.empty()) {
                    bool ok_unqual = (node.local == "intraSpeciesReaction")
                        ? (kIntraCoreAttrs.count(key_local) > 0)
                        : (allowed.count(key_local) > 0 || kMultiCoreAttrs.count(key_local) > 0);
                    if (!ok_unqual) {
                        mark("Multi attribute \"" + std::string(key_local) + "\" on " +
                             std::string(node.local) + " must use the Multi namespace.");
                    } else {
                        validate_value(node, key_local, a->ValueStr(), key_ns);
                    }
                } else {
                    mark("Attribute \"" + std::string(key_local) + "\" on Multi element " +
                         std::string(node.local) + " uses an unsupported namespace.");
                }
            }

            if (auto lc_it = multi_list_children().find(node.local);
                lc_it != multi_list_children().end()) {
                std::vector<const DomNode*> pkg_children;
                for (const TiXmlElement* ch = node.elem->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    auto cit = index_map.find(ch);
                    if (cit != index_map.end() && nodes[cit->second].ns == ns) {
                        pkg_children.push_back(&nodes[cit->second]);
                    }
                }
                if (pkg_children.empty()) {
                    mark("SBML Multi " + std::string(node.local) +
                         " must contain at least one package child.");
                }
                for (const DomNode* ch_node : pkg_children) {
                    if (lc_it->second.count(ch_node->local) == 0) {
                        mark("SBML Multi " + std::string(node.local) +
                             " contains unsupported child \"" +
                             std::string(ch_node->local) + "\".");
                    }
                }
            }
            if (auto ac_it = multi_allowed_children().find(node.local);
                ac_it != multi_allowed_children().end()) {
                for (const TiXmlElement* ch = node.elem->FirstChildElement(); ch != nullptr;
                     ch = ch->NextSiblingElement()) {
                    auto cit = index_map.find(ch);
                    if (cit == index_map.end()) continue;
                    const DomNode& ch_node = nodes[cit->second];
                    if (is_core_ns(ch_node.ns) &&
                        (ch_node.local == "notes" || ch_node.local == "annotation")) {
                        continue;
                    }
                    if (ac_it->second.count(ch_node.local) == 0) {
                        mark("SBML Multi " + std::string(node.local) +
                             " contains unexpected child \"" +
                             std::string(ch_node.local) + "\".");
                    } else if (kMultiCoreChildren.count(ch_node.local) > 0) {
                        if (!is_core_ns(ch_node.ns)) {
                            mark("Core child \"" + std::string(ch_node.local) +
                                 "\" under Multi " + std::string(node.local) +
                                 " must use the SBML Core namespace.");
                        }
                    } else if (ch_node.ns != ns) {
                        mark("Multi child \"" + std::string(ch_node.local) + "\" under " +
                             std::string(node.local) + " must use the Multi namespace.");
                    }
                }
            }
            continue;
        }

        const auto& cmap = core_multi_attributes();
        auto cmit = cmap.find(node.local);
        for (const TiXmlAttribute* a = node.elem->FirstAttribute(); a != nullptr; a = a->Next()) {
            const std::string& raw = a->NameTStr();
            if (is_xmlns_attr(raw)) continue;
            std::string key_ns = attr_namespace(raw, node.scope);
            std::string_view key_local = tag_local_name(raw);
            if (key_ns == ns) {
                if (cmit == cmap.end() || cmit->second.count(key_local) == 0) {
                    invalid = true;
                    warnings.push_back(make_warning(
                        "Unexpected Multi attribute \"" + std::string(key_local) +
                            "\" on core " + std::string(node.local) + ".",
                        "dropped"));
                } else {
                    validate_value(node, key_local, a->ValueStr(), ns);
                }
            } else if (key_ns.empty()) {
                bool is_expected_core_multi =
                    (cmit != cmap.end() && cmit->second.count(key_local) > 0) ||
                    key_local == "speciesType" || key_local == "compartmentType" ||
                    key_local == "isType" || key_local == "compartmentReference";
                if (is_expected_core_multi) {
                    mark("Multi attribute \"" + std::string(key_local) + "\" on core " +
                         std::string(node.local) + " must use the Multi namespace.");
                }
            }
        }
    }
    return invalid;
}

// ---------------------------------------------------------------------------
// JSON serialization helpers for MultiParseResult
// ---------------------------------------------------------------------------

void append_json_str(std::string& out, std::string_view s) {
    out += json_escape(s);
}

void append_json_location(std::string& out, const MultiComponentAliasLocation& loc) {
    out.push_back('[');
    append_json_str(out, loc.kind);
    out.push_back(',');
    if (loc.kind == "molecule_group") {
        out.push_back('[');
        for (std::size_t i = 0; i < loc.mol_group.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += std::to_string(loc.mol_group[i]);
        }
        out += "],-1";
    } else if (loc.kind == "component_group") {
        out += std::to_string(loc.mol_index);
        out += ",[";
        for (std::size_t i = 0; i < loc.comp_group.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += std::to_string(loc.comp_group[i]);
        }
        out.push_back(']');
    } else {
        out += std::to_string(loc.mol_index);
        out.push_back(',');
        out += std::to_string(loc.comp_index);
    }
    out.push_back(']');
}

} // namespace

OrderedMap<std::string, std::string> MultiParseResult::component_aliases_json() const {
    OrderedMap<std::string, std::string> out;
    for (const auto& [type_id, alias_map] : component_aliases) {
        std::string json = "{";
        bool first_alias = true;
        for (const auto& [alias, locs] : alias_map) {
            if (!first_alias) json.push_back(',');
            first_alias = false;
            append_json_str(json, alias);
            json += ":[";
            for (std::size_t i = 0; i < locs.size(); ++i) {
                if (i > 0) json.push_back(',');
                append_json_location(json, locs[i]);
            }
            json.push_back(']');
        }
        json.push_back('}');
        out.insert_or_assign(type_id, std::move(json));
    }
    return out;
}

OrderedMap<std::string, std::string> MultiParseResult::reaction_mappings_json() const {
    OrderedMap<std::string, std::string> out;
    for (const auto& [rxn_id, prod_map] : reaction_product_maps) {
        std::string json = "{";
        bool first_prod = true;
        for (const auto& [prod_id, maps] : prod_map) {
            if (!first_prod) json.push_back(',');
            first_prod = false;
            append_json_str(json, prod_id);
            json += ":[";
            for (std::size_t i = 0; i < maps.size(); ++i) {
                if (i > 0) json.push_back(',');
                const auto& m = maps[i];
                json += "{\"reactant\":";
                append_json_str(json, m.reactant);
                json += ",\"reactant_component\":";
                append_json_str(json, m.reactant_component);
                json += ",\"product_component\":";
                append_json_str(json, m.product_component);
                json += ",\"id\":";
                if (m.id.has_value()) {
                    append_json_str(json, *m.id);
                } else {
                    json += "null";
                }
                json += ",\"name\":";
                append_json_str(json, m.name);
                json.push_back('}');
            }
            json.push_back(']');
        }
        json.push_back('}');
        out.insert_or_assign(rxn_id, std::move(json));
    }
    return out;
}

OrderedMap<std::pair<std::string, std::string>, std::string>
MultiParseResult::feature_count_specs_json() const {
    OrderedMap<std::pair<std::string, std::string>, std::string> out;
    for (const auto& [key_tuple, spec] : feature_count_specs) {
        const auto& [rxn_id, sref_id, sf_id] = key_tuple;
        std::string json = "{\"feature_id\":";
        append_json_str(json, spec.feature_id);
        json += ",\"component\":";
        append_json_str(json, spec.component);
        json += ",\"occur\":" + std::to_string(spec.occur);
        json += ",\"max_occur\":" + std::to_string(spec.max_occur);
        json += ",\"values\":[";
        for (std::size_t i = 0; i < spec.values.size(); ++i) {
            if (i > 0) json.push_back(',');
            append_json_str(json, spec.values[i]);
        }
        json += "],\"species\":";
        append_json_str(json, spec.species);
        json += ",\"fixed_count\":";
        if (spec.fixed_count.has_value()) {
            json += std::to_string(*spec.fixed_count);
        } else {
            json += "null";
        }
        if (!spec.variant_counts.empty()) {
            json += ",\"variant_counts\":[";
            for (std::size_t i = 0; i < spec.variant_counts.size(); ++i) {
                if (i > 0) json.push_back(',');
                json += std::to_string(spec.variant_counts[i]);
            }
            json.push_back(']');
        }
        json.push_back('}');
        out.insert_or_assign(std::make_pair(rxn_id, sref_id + "::" + sf_id), std::move(json));
    }
    return out;
}

OrderedMap<std::string, OrderedMap<std::string, std::string>>
MultiParseResult::binding_site_placements_json() const {
    OrderedMap<std::string, OrderedMap<std::string, std::string>> out;
    for (const auto& [tid, inst_map] : binding_site_placements) {
        OrderedMap<std::string, std::string> inner;
        for (const auto& [iid, place] : inst_map) {
            std::string json = "{\"reference\":";
            append_json_str(json, place.reference);
            json += ",\"compartment\":";
            append_json_str(json, place.compartment);
            json.push_back('}');
            inner.insert_or_assign(iid, std::move(json));
        }
        out.insert_or_assign(tid, std::move(inner));
    }
    return out;
}

bool has_multi_constructs(const TiXmlElement* root) {
    if (root == nullptr) return false;
    std::vector<DomNode> nodes;
    std::unordered_map<const TiXmlElement*, std::size_t> index_map;
    collect_dom_preorder(root, nullptr, XmlNsScope{}, nodes, index_map);
    return !find_multi_namespace(nodes, {}).empty();
}

bool has_multi_constructs(std::string_view sbml_xml) {
    if (trim_copy(sbml_xml).empty()) return false;
    if (!find_multi_namespace_in_source(sbml_xml).empty()) return true;
    XmlDocument doc;
    std::string err;
    if (!doc.parse(sbml_xml, err)) return false;
    return has_multi_constructs(doc.root());
}

MultiParseResult parse_multi_package(std::string_view sbml_xml) {
    if (trim_copy(sbml_xml).empty()) {
        return MultiParseResult{};
    }
    XmlDocument doc;
    std::string err;
    if (!doc.parse(sbml_xml, err)) {
        MultiParseResult res;
        res.warnings.push_back(make_warning(
            "SBML Multi document could not be parsed as XML: " + err + ".", "dropped"));
        return res;
    }
    return parse_multi_package(doc.root(), doc.normalized_xml());
}

MultiParseResult parse_multi_package(const TiXmlElement* root, std::string_view source_xml) {
    if (root == nullptr) return MultiParseResult{};
    if (!source_xml.empty() && source_xml.find('\0') == std::string_view::npos) {
        bool hasMultiToken = false;
        const std::size_t n = source_xml.size();
        for (std::size_t i = 0; i + 7 <= n; ++i) {
            if (source_xml[i] != '/') continue;
            const auto low = [](char c) noexcept -> char {
                return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
            };
            if (low(source_xml[i + 1]) == 'm' && low(source_xml[i + 2]) == 'u' &&
                low(source_xml[i + 3]) == 'l' && low(source_xml[i + 4]) == 't' &&
                low(source_xml[i + 5]) == 'i' && source_xml[i + 6] == '/') {
                hasMultiToken = true;
                break;
            }
        }
        if (!hasMultiToken) return MultiParseResult{};
    }

    std::vector<DomNode> nodes;
    std::unordered_map<const TiXmlElement*, std::size_t> index_map;
    collect_dom_preorder(root, nullptr, XmlNsScope{}, nodes, index_map);

    std::string ns = find_multi_namespace(nodes, source_xml);
    if (ns.empty()) return MultiParseResult{};

    std::vector<SBMLImportWarning> warnings;
    const DomNode* model_node = nullptr;
    for (const auto& n : nodes) {
        if (n.local == "model") {
            model_node = &n;
            break;
        }
    }
    if (model_node == nullptr) {
        MultiParseResult res;
        res.present = true;
        res.warnings.push_back(make_warning("SBML document has no core model element.", "dropped"));
        return res;
    }

    const DomNode& root_node = nodes[0];
    std::string required = attr_ns(root_node.elem, root_node.scope, ns, "required");
    bool required_is_true = (required == "true" || required == "1");
    bool required_is_false = (required == "false" || required == "0");
    bool package_valid = (ns == MULTI_V1_NAMESPACE) && required_is_true;
    if (ns != MULTI_V1_NAMESPACE) {
        warnings.push_back(make_warning(
            "Unsupported SBML Multi namespace \"" + ns + "\"; expected \"" +
                std::string(MULTI_V1_NAMESPACE) + "\".",
            "dropped"));
    }
    if (required.empty()) {
        warnings.push_back(make_warning(
            "SBML Multi is present without the required multi:required attribute; executable reconstruction is disabled.",
            "dropped"));
    } else if (required_is_true) {
        // valid
    } else if (!required_is_false) {
        warnings.push_back(make_warning(
            "SBML Multi has invalid boolean multi:required=\"" + required +
                "\"; executable reconstruction is disabled.",
            "dropped"));
    } else {
        warnings.push_back(make_warning(
            "SBML Multi has multi:required=\"false\"; executable reconstruction is disabled for a package the core model may ignore.",
            "dropped"));
    }

    bool namespace_violation = validate_multi_markup(nodes, index_map, ns, warnings);

    for (const auto& n : nodes) {
        for (std::string_view cname : multi_container_names_sorted()) {
            auto containers = direct_children_ns(n.elem, n.scope, cname, ns);
            if (containers.size() > 1) {
                warnings.push_back(make_warning(
                    "SBML Multi object " + std::string(n.local) + " contains multiple " +
                        std::string(cname) + " containers; the package allows at most one.",
                    "dropped"));
            }
        }
    }
    for (const auto& n : nodes) {
        if (n.local != "subListOfSpeciesFeatures") continue;
        std::string relation = ascii_lower(attr_any(n.elem, "relation"));
        auto ch = direct_children_ns(n.elem, n.scope, "speciesFeature", ns);
        if (relation != "and" && relation != "or" && relation != "not") {
            warnings.push_back(make_warning(
                "SBML subListOfSpeciesFeatures requires relation=\"and\", relation=\"or\", or relation=\"not\".",
                "dropped"));
        }
        if (ch.size() < 2) {
            warnings.push_back(make_warning(
                "SBML subListOfSpeciesFeatures must contain at least two speciesFeature children.",
                "dropped"));
        }
    }

    const TiXmlElement* model_elem = model_node->elem;
    const XmlNsScope& model_scope = model_node->scope;
    const TiXmlElement* list_types = first_child_ns(
        model_elem, model_scope, "listOfSpeciesTypes", ns);

    if (list_types == nullptr) {
        bool has_multi_model_use = false;
        for (const auto& n : nodes) {
            if (n.ns == ns && n.local != "listOfSpeciesTypes") {
                has_multi_model_use = true;
                break;
            }
            for (const TiXmlAttribute* a = n.elem->FirstAttribute(); a != nullptr; a = a->Next()) {
                const std::string& raw = a->NameTStr();
                if (is_xmlns_attr(raw)) continue;
                if (attr_namespace(raw, n.scope) == ns &&
                    !(n.elem == root_node.elem && tag_local_name(raw) == "required")) {
                    has_multi_model_use = true;
                    break;
                }
            }
            if (has_multi_model_use) break;
        }
        MultiParseResult res;
        res.present = true;
        res.warnings.push_back(make_warning(
            "SBML Multi package has no listOfSpeciesTypes; no typed Multi structures were reconstructed.",
            (package_valid && !has_multi_model_use) ? "info" : "dropped"));
        res.warnings.push_back(make_warning(
            "SBML Multi package has no referenced top-level species type.", "info"));
        res.warnings.insert(res.warnings.end(), warnings.begin(), warnings.end());
        res.executable = package_valid && !has_multi_model_use && !namespace_violation;
        return res;
    }

    OrderedMap<std::string, SpeciesTypeDef> types;
    OrderedMap<std::string, std::pair<std::string, std::string>> possible_value_owner;
    std::set<std::string> core_model_ids;
    std::size_t model_idx = index_map.at(model_elem);
    auto is_descendant_of_model = [&](const TiXmlElement* el) -> bool {
        for (const TiXmlNode* cur = el; cur != nullptr; cur = cur->Parent()) {
            if (cur == model_elem) return true;
        }
        return false;
    };
    for (std::size_t i = model_idx; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (!is_descendant_of_model(n.elem)) break;
        if (is_core_or_empty_ns(n.ns)) {
            std::string id = attr_any(n.elem, "id");
            if (!id.empty()) core_model_ids.insert(std::move(id));
        } else if (n.ns == ns && n.local == "intraSpeciesReaction") {
            std::string id = attr_any(n.elem, "id");
            if (!id.empty()) core_model_ids.insert(std::move(id));
        }
    }

    XmlNsScope lt_scope = model_scope.push_element(list_types);
    std::vector<const TiXmlElement*> raw_type_elements;
    for (const TiXmlElement* el :
         direct_children_ns(list_types, lt_scope, "bindingSiteSpeciesType", ns)) {
        raw_type_elements.push_back(el);
    }
    for (const TiXmlElement* el :
         direct_children_ns(list_types, lt_scope, "speciesType", ns)) {
        raw_type_elements.push_back(el);
    }

    std::set<std::string> all_type_ids;
    for (const TiXmlElement* el : raw_type_elements) {
        std::string id = attr_any(el, "id");
        if (!id.empty()) all_type_ids.insert(std::move(id));
    }
    std::set<std::string> all_possible_value_ids;
    for (const auto& n : nodes) {
        if (n.ns == ns && n.local == "possibleSpeciesFeatureValue") {
            std::string id = attr_any(n.elem, "id");
            if (!id.empty()) all_possible_value_ids.insert(std::move(id));
        }
    }
    for (const auto& id : all_type_ids) {
        if (all_possible_value_ids.count(id) > 0) {
            warnings.push_back(make_warning(
                "Multi identifier \"" + id +
                    "\" is used by both a speciesType and a possibleSpeciesFeatureValue; these IDs must be globally unique.",
                "dropped"));
        }
    }

    for (const TiXmlElement* item : raw_type_elements) {
        std::string type_id = attr_any(item, "id");
        if (type_id.empty()) {
            warnings.push_back(make_warning(
                "Multi " + std::string(local_name(item)) + " has no required multi:id.",
                "dropped"));
            continue;
        }
        if (types.contains(type_id)) {
            warnings.push_back(make_warning(
                "Duplicate Multi speciesType id \"" + type_id + "\".", "dropped"));
            continue;
        }
        if (core_model_ids.count(type_id) > 0) {
            warnings.push_back(make_warning(
                "Multi speciesType id \"" + type_id +
                    "\" collides with a core Model identifier.",
                "dropped"));
        }

        XmlNsScope item_scope = lt_scope.push_element(item);
        bool is_binding_site = (local_name(item) == "bindingSiteSpeciesType");
        SpeciesTypeDef species_type;
        species_type.id = type_id;
        std::string raw_name = attr_any(item, "name");
        species_type.name = clean_multi(!raw_name.empty() ? raw_name : type_id);
        species_type.is_binding_site = is_binding_site;
        species_type.compartment = attr_any(item, "compartment");

        if (const TiXmlElement* feature_list = first_child_ns(
                item, item_scope, "listOfSpeciesFeatureTypes", ns)) {
            XmlNsScope fl_scope = item_scope.push_element(feature_list);
            for (const TiXmlElement* feature :
                 direct_children_ns(feature_list, fl_scope, "speciesFeatureType", ns)) {
                XmlNsScope f_scope = fl_scope.push_element(feature);
                std::string feature_id = attr_any(feature, "id");
                if (feature_id.empty()) {
                    warnings.push_back(make_warning(
                        "Multi speciesFeatureType on \"" + type_id + "\" has no id.",
                        "dropped"));
                    continue;
                }
                if (species_type.feature_definitions.contains(feature_id)) {
                    warnings.push_back(make_warning(
                        "Duplicate Multi speciesFeatureType id \"" + feature_id +
                            "\" in speciesType \"" + type_id + "\".",
                        "dropped"));
                    continue;
                }
                OrderedMap<std::string, std::string> value_labels;
                if (const TiXmlElement* possible = first_child_ns(
                        feature, f_scope, "listOfPossibleSpeciesFeatureValues", ns)) {
                    XmlNsScope p_scope = f_scope.push_element(possible);
                    for (const TiXmlElement* val_el : direct_children_ns(
                             possible, p_scope, "possibleSpeciesFeatureValue", ns)) {
                        std::string value_id = attr_any(val_el, "id");
                        if (value_id.empty()) {
                            warnings.push_back(make_warning(
                                "Multi speciesFeatureType \"" + feature_id +
                                    "\" contains a possibleSpeciesFeatureValue without id.",
                                "dropped"));
                            continue;
                        }
                        std::pair<std::string, std::string> owner{type_id, feature_id};
                        if (auto oit = possible_value_owner.find(value_id);
                            oit != possible_value_owner.end()) {
                            warnings.push_back(make_warning(
                                "Duplicate Multi possibleSpeciesFeatureValue id \"" + value_id +
                                    "\" in ('" + owner.first + "', '" + owner.second + "') and ('" +
                                    oit->second.first + "', '" + oit->second.second + "').",
                                "dropped"));
                            continue;
                        }
                        if (all_type_ids.count(value_id) > 0) {
                            warnings.push_back(make_warning(
                                "Multi possibleSpeciesFeatureValue id \"" + value_id +
                                    "\" collides with a speciesType identifier.",
                                "dropped"));
                            continue;
                        }
                        if (core_model_ids.count(value_id) > 0) {
                            warnings.push_back(make_warning(
                                "Multi possibleSpeciesFeatureValue id \"" + value_id +
                                    "\" collides with a core Model identifier.",
                                "dropped"));
                        }
                        possible_value_owner.insert_or_assign(value_id, std::move(owner));
                        std::string vname = attr_any(val_el, "name");
                        value_labels.insert_or_assign(
                            value_id, clean_multi(!vname.empty() ? vname : value_id));
                        std::string num_val = attr_any(val_el, "numericValue");
                        if (!num_val.empty()) {
                            species_type.feature_numeric_values.insert_or_assign(
                                value_id, std::move(num_val));
                        }
                    }
                }
                std::string raw_fname = attr_any(feature, "name");
                std::string feature_name = clean_multi(!raw_fname.empty() ? raw_fname : feature_id);
                std::vector<std::string> vlist;
                vlist.reserve(value_labels.size());
                for (const auto& [_vid, lbl] : value_labels) vlist.push_back(lbl);
                species_type.features.emplace_back(feature_name, std::move(vlist));
                species_type.feature_definitions.insert_or_assign(
                    feature_id, FeatureDef{feature_name, value_labels});

                auto occ_opt = parse_int_strict(attr_any(feature, "occur"));
                int occur = occ_opt.value_or(0);
                if (occur <= 0) {
                    warnings.push_back(make_warning(
                        "Multi speciesFeatureType \"" + feature_id +
                            "\" has an invalid positive occur attribute.",
                        "dropped"));
                    occur = 1;
                }
                species_type.feature_occurs.insert_or_assign(feature_id, occur);
                if (value_labels.empty()) {
                    warnings.push_back(make_warning(
                        "Multi speciesFeatureType \"" + feature_id +
                            "\" has no possible species feature values.",
                        "dropped"));
                }
            }
        }

        const TiXmlElement* instance_list = first_child_ns(
            item, item_scope, "listOfSpeciesTypeInstances", ns);
        const TiXmlElement* index_list = first_child_ns(
            item, item_scope, "listOfSpeciesTypeComponentIndexes", ns);
        const TiXmlElement* bond_list = first_child_ns(
            item, item_scope, "listOfInSpeciesTypeBonds", ns);

        if (is_binding_site && instance_list != nullptr) {
            warnings.push_back(make_warning(
                "Multi bindingSiteSpeciesType \"" + type_id +
                    "\" must be atomic and cannot contain speciesTypeInstance children.",
                "dropped"));
        }

        std::set<std::string> instance_ids;
        if (instance_list != nullptr) {
            XmlNsScope il_scope = item_scope.push_element(instance_list);
            for (const TiXmlElement* inst :
                 direct_children_ns(instance_list, il_scope, "speciesTypeInstance", ns)) {
                std::string inst_id = attr_any(inst, "id");
                std::string inst_type = attr_any(inst, "speciesType");
                if (inst_id.empty() || inst_type.empty()) {
                    warnings.push_back(make_warning(
                        "Multi speciesType \"" + type_id +
                            "\" contains an incomplete speciesTypeInstance.",
                        "dropped"));
                    continue;
                }
                if (!instance_ids.insert(inst_id).second) {
                    warnings.push_back(make_warning(
                        "Duplicate Multi speciesTypeInstance id \"" + inst_id +
                            "\" in speciesType \"" + type_id + "\".",
                        "dropped"));
                    continue;
                }
                std::string iname = attr_any(inst, "name");
                species_type.instances.push_back(InstanceDef{
                    inst_id,
                    inst_type,
                    clean_multi(!iname.empty() ? iname : inst_id),
                    attr_any(inst, "compartmentReference"),
                });
            }
        }

        std::set<std::string> index_ids;
        if (index_list != nullptr) {
            XmlNsScope idl_scope = item_scope.push_element(index_list);
            for (const TiXmlElement* comp :
                 direct_children_ns(index_list, idl_scope, "speciesTypeComponentIndex", ns)) {
                std::string comp_id = attr_any(comp, "id");
                std::string comp_ref = attr_any(comp, "component");
                if (!comp_id.empty() && !comp_ref.empty()) {
                    if (!index_ids.insert(comp_id).second) {
                        warnings.push_back(make_warning(
                            "Duplicate Multi speciesTypeComponentIndex id \"" + comp_id +
                                "\" in speciesType \"" + type_id + "\".",
                            "dropped"));
                        continue;
                    }
                    species_type.component_indexes.insert_or_assign(
                        comp_id, std::make_pair(comp_ref, attr_any(comp, "identifyingParent")));
                } else {
                    warnings.push_back(make_warning(
                        "Multi speciesType \"" + type_id +
                            "\" contains an incomplete speciesTypeComponentIndex.",
                        "dropped"));
                }
            }
        }

        std::set<std::string> bond_ids;
        std::set<std::pair<std::string, std::string>> bond_pairs;
        if (bond_list != nullptr) {
            XmlNsScope bl_scope = item_scope.push_element(bond_list);
            for (const TiXmlElement* bond :
                 direct_children_ns(bond_list, bl_scope, "inSpeciesTypeBond", ns)) {
                std::string bond_id = attr_any(bond, "id");
                if (!bond_id.empty() && bond_ids.count(bond_id) > 0) {
                    warnings.push_back(make_warning(
                        "Duplicate Multi inSpeciesTypeBond id \"" + bond_id +
                            "\" in speciesType \"" + type_id + "\".",
                        "dropped"));
                    continue;
                }
                if (!bond_id.empty()) bond_ids.insert(bond_id);
                std::string site1 = attr_any(bond, "bindingSite1");
                std::string site2 = attr_any(bond, "bindingSite2");
                if (!site1.empty() && !site2.empty()) {
                    auto pair = (site1 <= site2) ? std::make_pair(site1, site2)
                                                 : std::make_pair(site2, site1);
                    if (site1 == site2 || !bond_pairs.insert(pair).second) {
                        warnings.push_back(make_warning(
                            "Multi speciesType \"" + type_id +
                                "\" contains a duplicate or self-referential inSpeciesTypeBond.",
                            "dropped"));
                        continue;
                    }
                    species_type.bonds.emplace_back(site1, site2);
                } else {
                    warnings.push_back(make_warning(
                        "Multi speciesType \"" + type_id +
                            "\" contains an incomplete inSpeciesTypeBond.",
                        "dropped"));
                }
            }
        }
        types.insert_or_assign(type_id, std::move(species_type));
    }

    std::function<const SpeciesTypeDef*(
        const SpeciesTypeDef&, const std::string&, std::vector<std::pair<std::string, std::string>>)>
        resolve_component_scope =
            [&](const SpeciesTypeDef& owner,
                const std::string& token,
                std::vector<std::pair<std::string, std::string>> seen) -> const SpeciesTypeDef* {
        std::pair<std::string, std::string> marker{owner.id, token};
        if (token.empty() || std::find(seen.begin(), seen.end(), marker) != seen.end()) {
            return nullptr;
        }
        if (token == owner.id) return &owner;
        std::vector<const InstanceDef*> direct_instances;
        for (const auto& inst : owner.instances) {
            if (inst.id == token) direct_instances.push_back(&inst);
        }
        if (direct_instances.size() == 1) {
            auto tit = types.find(direct_instances[0]->type_id);
            return tit != types.end() ? &tit->second : nullptr;
        }
        std::vector<const InstanceDef*> typed_instances;
        for (const auto& inst : owner.instances) {
            if (inst.type_id == token) typed_instances.push_back(&inst);
        }
        if (typed_instances.size() == 1) {
            auto tit = types.find(typed_instances[0]->type_id);
            return tit != types.end() ? &tit->second : nullptr;
        }
        if (typed_instances.size() > 1) return nullptr;
        if (auto cit = owner.component_indexes.find(token); cit != owner.component_indexes.end()) {
            const auto& [comp, parent] = cit->second;
            seen.push_back(marker);
            const SpeciesTypeDef* scope = &owner;
            if (!parent.empty()) {
                scope = resolve_component_scope(owner, parent, seen);
            }
            if (scope == nullptr) return nullptr;
            return resolve_component_scope(*scope, comp, seen);
        }
        seen.push_back(marker);
        std::vector<const SpeciesTypeDef*> nested_matches;
        for (const auto& inst : owner.instances) {
            auto tit = types.find(inst.type_id);
            if (tit == types.end() || tit->second.is_binding_site) continue;
            const SpeciesTypeDef* resolved = resolve_component_scope(tit->second, token, seen);
            if (resolved != nullptr) nested_matches.push_back(resolved);
        }
        if (nested_matches.size() == 1) return nested_matches[0];
        return nullptr;
    };

    std::function<std::set<std::string>(
        const SpeciesTypeDef&, const std::string&, bool, std::vector<std::string>)>
        scoped_component_tokens =
            [&](const SpeciesTypeDef& owner,
                const std::string& identifying_parent,
                bool include_descendants,
                std::vector<std::string> visited_types) -> std::set<std::string> {
        const SpeciesTypeDef* scope = identifying_parent.empty()
            ? &owner
            : resolve_component_scope(owner, identifying_parent, {});
        if (scope == nullptr ||
            std::find(visited_types.begin(), visited_types.end(), scope->id) != visited_types.end()) {
            return {};
        }
        std::set<std::string> tokens;
        tokens.insert(scope->id);
        for (const auto& [idx_id, _] : scope->component_indexes) tokens.insert(idx_id);
        visited_types.push_back(scope->id);
        for (const auto& inst : scope->instances) {
            tokens.insert(inst.id);
            tokens.insert(inst.type_id);
            if (include_descendants) {
                auto tit = types.find(inst.type_id);
                if (tit != types.end() && !tit->second.is_binding_site) {
                    auto sub = scoped_component_tokens(tit->second, "", true, visited_types);
                    tokens.insert(sub.begin(), sub.end());
                }
            }
        }
        return tokens;
    };

    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        for (const auto& inst : st.instances) {
            if (!types.contains(inst.type_id)) {
                warnings.push_back(make_warning(
                    "SBML Multi speciesTypeInstance \"" + inst.id + "\" in \"" + st.id +
                        "\" references undefined speciesType \"" + inst.type_id + "\".",
                    "dropped"));
            }
        }
        for (const auto& [idx_id, cp] : st.component_indexes) {
            const auto& [comp, id_parent] = cp;
            auto comp_ids = scoped_component_tokens(st, id_parent, id_parent.empty(), {});
            if (comp_ids.count(comp) == 0) {
                warnings.push_back(make_warning(
                    "Multi speciesTypeComponentIndex \"" + idx_id + "\" in \"" + st.id +
                        "\" references unknown component \"" + comp + "\".",
                    "dropped"));
            }
            auto parent_ids = scoped_component_tokens(st, "", true, {});
            if (!id_parent.empty() && parent_ids.count(id_parent) == 0) {
                warnings.push_back(make_warning(
                    "Multi speciesTypeComponentIndex \"" + idx_id + "\" in \"" + st.id +
                        "\" has unknown identifyingParent \"" + id_parent + "\".",
                    "dropped"));
            }
        }
        std::set<std::string> valid_bond_endpoints;
        for (const auto& [idx_id, _] : st.component_indexes) valid_bond_endpoints.insert(idx_id);
        for (const auto& inst : st.instances) valid_bond_endpoints.insert(inst.id);
        auto binding_type_for = [&](const std::string& tok) -> std::string {
            const SpeciesTypeDef* target = resolve_component_scope(st, tok, {});
            return (target != nullptr && target->is_binding_site) ? target->id : std::string{};
        };
        for (const auto& [site1, site2] : st.bonds) {
            if (valid_bond_endpoints.count(site1) == 0 ||
                valid_bond_endpoints.count(site2) == 0) {
                warnings.push_back(make_warning(
                    "Multi inSpeciesTypeBond in \"" + st.id +
                        "\" must reference a speciesTypeInstance or component index.",
                    "dropped"));
                continue;
            }
            if (binding_type_for(site1).empty() || binding_type_for(site2).empty()) {
                warnings.push_back(make_warning(
                    "Multi inSpeciesTypeBond in \"" + st.id +
                        "\" must resolve both endpoints to bindingSiteSpeciesType objects.",
                    "dropped"));
                continue;
            }
        }
    }

    if (types.empty()) {
        warnings.push_back(make_warning(
            "SBML Multi listOfSpeciesTypes is empty; the package cannot define species types, features, or binding sites.",
            "dropped"));
        warnings.push_back(make_warning(
            "SBML Multi package has species types but no referenced top-level species type.",
            "info"));
    }

    OrderedMap<std::string, OrderedMap<std::string, std::string>> compartment_references;
    OrderedMap<std::string, std::set<std::string>> compartment_reference_edges;
    const TiXmlElement* compartments_el = first_child_ns(
        model_elem, model_scope, "listOfCompartments");
    XmlNsScope comps_scope = compartments_el ? model_scope.push_element(compartments_el) : model_scope;
    std::set<std::string> compartment_ids;
    OrderedMap<std::string, std::string> compartment_outside;
    for (const TiXmlElement* comp : direct_children_ns(compartments_el, comps_scope, "compartment")) {
        std::string cid = attr_any(comp, "id");
        if (cid.empty()) {
            warnings.push_back(make_warning(
                "SBML core compartment is missing its required id.", "dropped"));
            continue;
        }
        if (!compartment_ids.insert(cid).second) {
            warnings.push_back(make_warning(
                "Duplicate core compartment id \"" + cid + "\".", "dropped"));
        }
        compartment_outside.insert_or_assign(cid, attr_any(comp, "outside"));
    }

    auto compartment_contains = [&](const std::string& ancestor, const std::string& child) -> bool {
        std::set<std::string> seen;
        std::string cur = child;
        while (!cur.empty() && seen.insert(cur).second) {
            if (cur == ancestor) return true;
            auto oit = compartment_outside.find(cur);
            cur = (oit != compartment_outside.end()) ? oit->second : std::string{};
        }
        return false;
    };

    OrderedMap<std::string, std::string> compartment_is_type;
    OrderedMap<std::string, std::string> compartment_types;
    for (const TiXmlElement* comp : direct_children_ns(compartments_el, comps_scope, "compartment")) {
        std::string cid = attr_any(comp, "id");
        if (cid.empty()) continue;
        XmlNsScope cs = comps_scope.push_element(comp);
        std::string raw_is_type = attr_ns(comp, cs, ns, "isType");
        compartment_is_type.insert_or_assign(
            cid, (raw_is_type == "true" || raw_is_type == "1") ? "true" : "false");
        compartment_types.insert_or_assign(cid, attr_ns(comp, cs, ns, "compartmentType"));
    }

    auto compartment_matches_type = [&](const std::string& actual,
                                        const std::string& expected) -> bool {
        if (actual.empty() || expected.empty() || actual == expected) return true;
        auto it = compartment_types.find(actual);
        return it != compartment_types.end() && it->second == expected;
    };

    for (const TiXmlElement* comp : direct_children_ns(compartments_el, comps_scope, "compartment")) {
        std::string cid = attr_any(comp, "id");
        XmlNsScope cs = comps_scope.push_element(comp);
        std::string ctype = attr_ns(comp, cs, ns, "compartmentType");
        std::string is_type = attr_ns(comp, cs, ns, "isType");
        if (is_type != "true" && is_type != "false" && is_type != "1" && is_type != "0") {
            warnings.push_back(make_warning(
                "Compartment \"" + (cid.empty() ? std::string("<anonymous>") : cid) +
                    "\" must have a valid required multi:isType attribute.",
                "dropped"));
        }
        std::string norm_is_type = (is_type == "true" || is_type == "1") ? "true" : "false";
        if (!ctype.empty() && compartment_ids.count(ctype) == 0) {
            warnings.push_back(make_warning(
                "Compartment \"" + cid + "\" references undefined Multi compartmentType \"" +
                    ctype + "\".",
                "dropped"));
        } else if (!ctype.empty()) {
            auto tit = compartment_is_type.find(ctype);
            if (tit == compartment_is_type.end() || tit->second != "true") {
                warnings.push_back(make_warning(
                    "Compartment \"" + cid + "\" compartmentType \"" + ctype +
                        "\" is not a compartment type.",
                    "dropped"));
            }
        }
        if (!ctype.empty() && norm_is_type != "false") {
            warnings.push_back(make_warning(
                "Compartment \"" + cid +
                    "\" uses multi:compartmentType without multi:isType=\"false\".",
                "dropped"));
        }
        const TiXmlElement* ref_list = first_child_ns(
            comp, cs, "listOfCompartmentReferences", ns);
        if (cid.empty() || ref_list == nullptr) continue;

        XmlNsScope rl_scope = cs.push_element(ref_list);
        OrderedMap<std::string, std::string> references;
        std::set<std::string> reference_ids{cid};
        std::vector<std::pair<std::string, bool>> reference_targets;
        for (const TiXmlElement* ref :
             direct_children_ns(ref_list, rl_scope, "compartmentReference", ns)) {
            std::string ref_id = attr_any(ref, "id");
            std::string ref_comp = attr_any(ref, "compartment");
            if (ref_comp.empty()) {
                warnings.push_back(make_warning(
                    "Compartment \"" + cid +
                        "\" contains a compartmentReference without multi:compartment.",
                    "dropped"));
                continue;
            }
            if (compartment_ids.count(ref_comp) == 0) {
                warnings.push_back(make_warning(
                    "CompartmentReference \"" +
                        (ref_id.empty() ? std::string("<anonymous>") : ref_id) +
                        "\" references undefined compartment \"" + ref_comp + "\".",
                    "dropped"));
            } else if (compartment_contains(ref_comp, cid)) {
                warnings.push_back(make_warning(
                    "CompartmentReference \"" +
                        (ref_id.empty() ? std::string("<anonymous>") : ref_id) +
                        "\" in compartment \"" + cid + "\" references ancestor compartment \"" +
                        ref_comp + "\".",
                    "dropped"));
            } else if (is_type == "true" || is_type == "false" || is_type == "1" || is_type == "0") {
                auto rcit = compartment_is_type.find(ref_comp);
                if (rcit == compartment_is_type.end() || rcit->second != norm_is_type) {
                    warnings.push_back(make_warning(
                        "CompartmentReference \"" +
                            (ref_id.empty() ? std::string("<anonymous>") : ref_id) +
                            "\" in compartment \"" + cid +
                            "\" has an isType value inconsistent with its parent compartment.",
                        "dropped"));
                }
            }
            reference_targets.emplace_back(ref_comp, !ref_id.empty());
            if (!ref_id.empty()) {
                if (!reference_ids.insert(ref_id).second) {
                    warnings.push_back(make_warning(
                        "Duplicate compartmentReference id \"" + ref_id +
                            "\" in compartment \"" + cid + "\".",
                        "dropped"));
                }
                references.insert_or_assign(ref_id, ref_comp);
            }
        }
        if (!reference_targets.empty()) {
            auto& edge_set = compartment_reference_edges[cid];
            for (const auto& [t, _] : reference_targets) edge_set.insert(t);
        }
        OrderedMap<std::string, int> target_counts;
        for (const auto& [t, _] : reference_targets) target_counts[t] += 1;
        bool bad_anon = false;
        for (const auto& [rep_t, cnt] : target_counts) {
            if (cnt > 1) {
                for (const auto& [t, has_id] : reference_targets) {
                    if (t == rep_t && !has_id) {
                        bad_anon = true;
                        break;
                    }
                }
            }
            if (bad_anon) break;
        }
        if (bad_anon) {
            warnings.push_back(make_warning(
                "Compartment \"" + cid +
                    "\" has multiple compartmentReferences to the same compartment; every such reference must have an id.",
                "dropped"));
        }
        if (!references.empty()) {
            compartment_references.insert_or_assign(cid, std::move(references));
        }
    }

    std::set<std::string> visiting_c;
    std::set<std::string> visited_c;
    std::function<void(const std::string&)> visit_compartment = [&](const std::string& cid) {
        if (visiting_c.count(cid) > 0) {
            warnings.push_back(make_warning(
                "Compartment references contain a cycle at \"" + cid + "\".", "dropped"));
            return;
        }
        if (visited_c.count(cid) > 0) return;
        visiting_c.insert(cid);
        if (auto eit = compartment_reference_edges.find(cid);
            eit != compartment_reference_edges.end()) {
            for (const auto& tgt : eit->second) visit_compartment(tgt);
        }
        visiting_c.erase(cid);
        visited_c.insert(cid);
    };
    for (const auto& [cid, _] : compartment_reference_edges) {
        visit_compartment(cid);
    }

    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        if (!st.compartment.empty() && compartment_ids.count(st.compartment) == 0) {
            warnings.push_back(make_warning(
                "Multi speciesType \"" + st.id + "\" references undefined compartment \"" +
                    st.compartment + "\".",
                "dropped"));
        }
        if (!st.compartment.empty()) {
            auto sc_it = compartment_references.find(st.compartment);
            for (const auto& inst : st.instances) {
                if (!inst.compartment_reference.empty() &&
                    (sc_it == compartment_references.end() ||
                     !sc_it->second.contains(inst.compartment_reference))) {
                    warnings.push_back(make_warning(
                        "SpeciesTypeInstance \"" + inst.id +
                            "\" references unknown compartmentReference \"" +
                            inst.compartment_reference + "\" in compartment \"" +
                            st.compartment + "\".",
                        "dropped"));
                }
            }
        } else {
            for (const auto& inst : st.instances) {
                if (!inst.compartment_reference.empty()) {
                    warnings.push_back(make_warning(
                        "SpeciesTypeInstance \"" + inst.id + "\" in \"" + st.id +
                            "\" uses compartmentReference without a containing speciesType compartment.",
                        "dropped"));
                }
            }
        }
        for (const auto& inst : st.instances) {
            if (inst.compartment_reference.empty() || !types.contains(inst.type_id)) continue;
            std::string target_comp;
            if (auto sc_it = compartment_references.find(st.compartment);
                sc_it != compartment_references.end()) {
                if (auto rit = sc_it->second.find(inst.compartment_reference);
                    rit != sc_it->second.end()) {
                    target_comp = rit->second;
                }
            }
            const std::string& child_comp = types.at(inst.type_id).compartment;
            std::string target_ct;
            if (auto tct = compartment_types.find(target_comp); tct != compartment_types.end()) {
                target_ct = tct->second;
            }
            if (!target_comp.empty() && !child_comp.empty() &&
                target_comp != child_comp && target_ct != child_comp) {
                warnings.push_back(make_warning(
                    "SpeciesTypeInstance \"" + inst.id + "\" in speciesType \"" + st.id +
                        "\" uses compartmentReference \"" + inst.compartment_reference +
                        "\" whose target \"" + target_comp +
                        "\" is inconsistent with child compartment \"" + child_comp + "\".",
                    "dropped"));
            }
        }
    }

    std::set<std::string> parameter_ids;
    if (const TiXmlElement* params_el = first_child_ns(model_elem, model_scope, "listOfParameters")) {
        XmlNsScope ps = model_scope.push_element(params_el);
        for (const TiXmlElement* p : direct_children_ns(params_el, ps, "parameter")) {
            std::string pid = attr_any(p, "id");
            if (!pid.empty()) parameter_ids.insert(std::move(pid));
        }
    }
    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        for (const auto& [vid, pid] : st.feature_numeric_values) {
            if (parameter_ids.count(pid) == 0) {
                warnings.push_back(make_warning(
                    "Multi possibleSpeciesFeatureValue \"" + vid +
                        "\" references undefined numericValue parameter \"" + pid + "\".",
                    "dropped"));
            }
        }
    }

    // Mark strictly concrete repeated features (occur > 1)
    {
        const TiXmlElement* species_list_el = first_child_ns(model_elem, model_scope, "listOfSpecies");
        XmlNsScope sl_scope = species_list_el ? model_scope.push_element(species_list_el) : model_scope;
        OrderedMap<std::string, std::vector<const TiXmlElement*>> direct_species_by_type;
        std::set<std::string> indirect_types;

        std::function<void(const std::string&, std::set<std::string>&)> collect_desc =
            [&](const std::string& tid, std::set<std::string>& seen) {
                auto tit = types.find(tid);
                if (tit == types.end()) return;
                for (const auto& inst : tit->second.instances) {
                    if (seen.insert(inst.type_id).second) {
                        indirect_types.insert(inst.type_id);
                        collect_desc(inst.type_id, seen);
                    }
                }
            };

        for (const TiXmlElement* sp_el : direct_children_ns(species_list_el, sl_scope, "species")) {
            XmlNsScope sps = sl_scope.push_element(sp_el);
            std::string sp_tid = attr_ns(sp_el, sps, ns, "speciesType");
            if (sp_tid.empty()) sp_tid = attr_any(sp_el, "speciesType");
            if (!sp_tid.empty() && types.contains(sp_tid)) {
                direct_species_by_type[sp_tid].push_back(sp_el);
                std::set<std::string> seen{sp_tid};
                collect_desc(sp_tid, seen);
            }
        }

        std::function<std::pair<bool, int>(
            const TiXmlElement*, const XmlNsScope&, const std::string&, bool)>
            inspect_feature_container =
                [&](const TiXmlElement* container,
                    const XmlNsScope& c_scope,
                    const std::string& target_fid,
                    bool in_non_and) -> std::pair<bool, int> {
            int total_occur = 0;
            for (const TiXmlElement* ch = container->FirstChildElement(); ch != nullptr;
                 ch = ch->NextSiblingElement()) {
                XmlNsScope cs = c_scope.push_element(ch);
                std::string_view loc = local_name(ch);
                if (loc == "speciesFeature") {
                    std::string fid = attr_ns(ch, cs, ns, "speciesFeatureType");
                    if (fid.empty()) fid = attr_any(ch, "speciesFeatureType");
                    if (fid != target_fid) continue;
                    if (in_non_and) return {false, 0};
                    const TiXmlElement* vp = first_child_ns(
                        ch, cs, "listOfSpeciesFeatureValues", ns);
                    XmlNsScope vps = vp ? cs.push_element(vp) : cs;
                    auto vals = direct_children_ns(vp, vps, "speciesFeatureValue", ns);
                    if (vals.size() != 1) return {false, 0};
                    std::string raw_occ = attr_ns(ch, cs, ns, "occur");
                    if (raw_occ.empty()) raw_occ = attr_any(ch, "occur");
                    int sf_occ = raw_occ.empty() ? 1 : parse_int_strict(raw_occ).value_or(0);
                    if (sf_occ < 1) return {false, 0};
                    total_occur += sf_occ;
                } else if (loc == "subListOfSpeciesFeatures") {
                    std::string rel = attr_ns(ch, cs, ns, "relation");
                    if (rel.empty()) rel = attr_any(ch, "relation");
                    if (rel.empty()) rel = "and";
                    rel = ascii_lower(rel);
                    auto [sub_ok, sub_occ] = inspect_feature_container(
                        ch, cs, target_fid, in_non_and || (rel != "and"));
                    if (!sub_ok) return {false, 0};
                    total_occur += sub_occ;
                }
            }
            return {true, total_occur};
        };

        std::set<std::string> reaction_species_ids;
        if (const TiXmlElement* rxns_el = first_child_ns(model_elem, model_scope, "listOfReactions")) {
            XmlNsScope rs = model_scope.push_element(rxns_el);
            for (const TiXmlElement* rxn_el = rxns_el->FirstChildElement(); rxn_el != nullptr;
                 rxn_el = rxn_el->NextSiblingElement()) {
                XmlNsScope rxs = rs.push_element(rxn_el);
                for (const char* cname : {"listOfReactants", "listOfProducts"}) {
                    if (const TiXmlElement* rl = first_child_ns(rxn_el, rxs, cname)) {
                        XmlNsScope rls = rxs.push_element(rl);
                        for (const TiXmlElement* ref_el :
                             direct_children_ns(rl, rls, "speciesReference")) {
                            std::string rsp = attr_any(ref_el, "species");
                            if (!rsp.empty()) reaction_species_ids.insert(std::move(rsp));
                        }
                    }
                }
            }
        }

        for (auto& [tid, st_obj] : types) {
            if (st_obj.is_binding_site || indirect_types.count(tid) > 0) continue;
            auto ds_it = direct_species_by_type.find(tid);
            if (ds_it == direct_species_by_type.end() || ds_it->second.empty()) continue;
            bool any_in_rxn = false;
            for (const TiXmlElement* sp_el : ds_it->second) {
                if (reaction_species_ids.count(attr_any(sp_el, "id")) > 0) {
                    any_in_rxn = true;
                    break;
                }
            }
            if (!any_in_rxn) continue;
            for (const auto& [fid, max_occur] : st_obj.feature_occurs) {
                if (max_occur <= 1) continue;
                bool all_concrete = true;
                for (const TiXmlElement* sp_el : ds_it->second) {
                    XmlNsScope sps = sl_scope.push_element(sp_el);
                    const TiXmlElement* flist = first_child_ns(
                        sp_el, sps, "listOfSpeciesFeatures", ns);
                    if (flist == nullptr) {
                        all_concrete = false;
                        break;
                    }
                    XmlNsScope fls = sps.push_element(flist);
                    auto [ok, total_occ] = inspect_feature_container(flist, fls, fid, false);
                    if (!ok || total_occ != max_occur) {
                        all_concrete = false;
                        break;
                    }
                }
                if (all_concrete) st_obj.indexed_feature_ids.insert(fid);
            }
        }
    }

    // Opaque unbonded composite speciesType collapse
    {
        std::set<std::string> reactive_species_ids;
        if (const TiXmlElement* rxns_el = first_child_ns(model_elem, model_scope, "listOfReactions")) {
            XmlNsScope rs = model_scope.push_element(rxns_el);
            for (const TiXmlElement* rxn_el = rxns_el->FirstChildElement(); rxn_el != nullptr;
                 rxn_el = rxn_el->NextSiblingElement()) {
                XmlNsScope rxs = rs.push_element(rxn_el);
                for (const char* cname : {"listOfReactants", "listOfProducts"}) {
                    if (const TiXmlElement* rl = first_child_ns(rxn_el, rxs, cname)) {
                        XmlNsScope rls = rxs.push_element(rl);
                        for (const TiXmlElement* ref_el :
                             direct_children_ns(rl, rls, "speciesReference")) {
                            std::string rsp = attr_any(ref_el, "species");
                            if (!rsp.empty()) reactive_species_ids.insert(std::move(rsp));
                        }
                    }
                }
            }
        }
        OrderedMap<std::string, std::vector<std::pair<const TiXmlElement*, XmlNsScope>>> sp_by_type;
        if (const TiXmlElement* sp_list = first_child_ns(model_elem, model_scope, "listOfSpecies")) {
            XmlNsScope sls = model_scope.push_element(sp_list);
            for (const TiXmlElement* sp_el : direct_children_ns(sp_list, sls, "species")) {
                XmlNsScope sps = sls.push_element(sp_el);
                std::string sp_tid = attr_ns(sp_el, sps, ns, "speciesType");
                if (!sp_tid.empty()) sp_by_type[sp_tid].emplace_back(sp_el, sps);
            }
        }
        for (auto& [tid, st_obj] : types) {
            if (st_obj.is_binding_site || !st_obj.bonds.empty() ||
                !st_obj.feature_definitions.empty() || !st_obj.component_indexes.empty()) {
                continue;
            }
            std::size_t non_bs = 0;
            for (const auto& inst : st_obj.instances) {
                auto tit = types.find(inst.type_id);
                if (tit != types.end() && !tit->second.is_binding_site) ++non_bs;
            }
            if (non_bs <= 1 || non_bs != st_obj.instances.size()) continue;
            auto spit = sp_by_type.find(tid);
            if (spit == sp_by_type.end() || spit->second.empty()) continue;
            bool any_reactive = false;
            bool any_multi_child = false;
            for (const auto& [sp_el, sps] : spit->second) {
                if (reactive_species_ids.count(attr_any(sp_el, "id")) > 0) any_reactive = true;
                if (first_child_ns(sp_el, sps, "listOfSpeciesFeatures", ns) != nullptr ||
                    first_child_ns(sp_el, sps, "listOfOutwardBindingSites", ns) != nullptr) {
                    any_multi_child = true;
                }
            }
            if (any_reactive && !any_multi_child) {
                st_obj.instances.clear();
            }
        }
    }

    auto anchor_links_by_leaf = compute_anchor_links_by_leaf(types);
    OrderedMap<std::string, std::string> type_patterns;
    OrderedMap<std::string, OrderedMap<std::string, std::vector<MultiComponentAliasLocation>>> component_aliases;
    std::vector<std::string> molecule_types;
    std::vector<MultiComplexPattern> complex_patterns;
    std::vector<SBMLImportWarning> structure_warnings;

    for (const auto& [type_id, st] : types) {
        if (st.is_binding_site) continue;
        FlatType flat = flatten_type(
            type_id, types, structure_warnings, {}, compartment_references, "",
            compartment_types, {}, anchor_links_by_leaf);
        if (flat.molecules.empty()) continue;
        auto aliases = flat_component_aliases(flat);
        for (const auto& [index_id, _] : st.component_indexes) {
            auto lit = aliases.find(index_id);
            std::size_t loc_cnt = (lit != aliases.end()) ? lit->second.size() : 0;
            if (loc_cnt == 0) {
                structure_warnings.push_back(make_warning(
                    "Multi speciesTypeComponentIndex \"" + index_id + "\" in speciesType \"" +
                        type_id + "\" could not resolve its component.",
                    "dropped"));
            } else if (loc_cnt > 1) {
                structure_warnings.push_back(make_warning(
                    "Multi speciesTypeComponentIndex \"" + index_id + "\" in speciesType \"" +
                        type_id + "\" resolves ambiguously to " +
                        std::to_string(loc_cnt) + " components.",
                    "dropped"));
            }
        }
        component_aliases.insert_or_assign(type_id, std::move(aliases));
        std::string rendered = render_flat_type(flat, true);
        type_patterns.insert_or_assign(type_id, rendered);
        if (is_complex_type(type_id, types)) {
            complex_patterns.push_back(MultiComplexPattern{type_id, rendered});
            for (const auto& mol : flat.molecules) {
                if (mol->is_anchor) {
                    FlatType single_anchor;
                    single_anchor.molecules.push_back(mol);
                    std::string anchor_decl = render_flat_type(single_anchor, true);
                    std::size_t at_pos = anchor_decl.find('@');
                    if (at_pos != std::string::npos) anchor_decl.resize(at_pos);
                    if (std::find(molecule_types.begin(), molecule_types.end(), anchor_decl) ==
                        molecule_types.end()) {
                        molecule_types.push_back(std::move(anchor_decl));
                    }
                }
            }
        } else {
            if (std::find(molecule_types.begin(), molecule_types.end(), rendered) ==
                molecule_types.end()) {
                molecule_types.push_back(std::move(rendered));
            }
        }
    }

    bool deep_hierarchy = false;
    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        for (const auto& inst : st.instances) {
            if (types.contains(inst.type_id) && is_complex_type(inst.type_id, types)) {
                deep_hierarchy = true;
                break;
            }
        }
        if (deep_hierarchy) break;
    }

    OrderedMap<std::string, std::string> species_patterns;
    OrderedMap<std::string, std::vector<std::string>> species_pattern_variants;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> species_component_positions;
    OrderedMap<std::string, std::vector<std::vector<std::pair<int, int>>>> species_variant_component_positions;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> species_explicit_binding_positions;
    OrderedMap<std::string, OrderedMap<std::pair<int, std::string>, std::set<std::string>>> species_allowed_feature_states;
    std::set<std::string> abstract_species_ids;
    std::vector<std::pair<std::string, std::string>> seed_patterns;
    OrderedMap<std::string, std::string> species_type_by_species;
    OrderedMap<std::string, std::string> species_compartments;
    OrderedMap<std::string, std::set<std::string>> species_feature_ids_by_species;

    struct SpeciesFeatureDetail {
        std::string feature_id;
        std::string component;
        int occur = 1;
        int max_occur = 1;
        std::vector<std::string> values;
    };
    OrderedMap<std::string, OrderedMap<std::string, SpeciesFeatureDetail>> species_feature_details_by_species;

    const TiXmlElement* species_parent = first_child_ns(model_elem, model_scope, "listOfSpecies");
    XmlNsScope sp_list_scope = species_parent ? model_scope.push_element(species_parent) : model_scope;

    std::set<std::string> initial_assignment_symbols;
    if (const TiXmlElement* ia_parent = first_child_ns(
            model_elem, model_scope, "listOfInitialAssignments", std::nullopt, true)) {
        XmlNsScope ia_p_scope = model_scope.push_element(ia_parent);
        for (const TiXmlElement* ia :
             direct_children_ns(ia_parent, ia_p_scope, "initialAssignment", std::nullopt, true)) {
            XmlNsScope ias = ia_p_scope.push_element(ia);
            std::string sym = attr_any(ia, "symbol");
            if (sym.empty()) {
                warnings.push_back(make_warning(
                    "Core initialAssignment is missing its required symbol.", "dropped"));
                continue;
            }
            if (initial_assignment_symbols.count(sym) > 0) {
                warnings.push_back(make_warning(
                    "Duplicate core initialAssignment target \"" + sym + "\".", "dropped"));
                continue;
            }
            if (core_model_ids.count(sym) == 0) {
                warnings.push_back(make_warning(
                    "Core initialAssignment symbol \"" + sym +
                        "\" does not identify a Model element.",
                    "dropped"));
                continue;
            }
            if (first_child_ns(ia, ias, "math", kMathmlNs) == nullptr) {
                warnings.push_back(make_warning(
                    "Core initialAssignment for \"" + sym +
                        "\" is missing its required MathML math child.",
                    "dropped"));
                continue;
            }
            initial_assignment_symbols.insert(std::move(sym));
        }
    }

    using VisibleFeatMap = OrderedMap<std::string, std::pair<int, std::set<std::string>>>;
    std::function<std::pair<VisibleFeatMap, std::set<std::string>>(
        const std::string&, std::set<std::string>)> visible_feature_types =
        [&](const std::string& type_id,
            std::set<std::string> stack) -> std::pair<VisibleFeatMap, std::set<std::string>> {
        if (stack.count(type_id) > 0 || !types.contains(type_id)) return {{}, {}};
        stack.insert(type_id);
        const SpeciesTypeDef& st = types.at(type_id);
        VisibleFeatMap visible;
        for (const auto& [fid, fdef] : st.feature_definitions) {
            int occ = st.feature_occurs.contains(fid) ? st.feature_occurs.at(fid) : 1;
            std::set<std::string> keys;
            for (const auto& [vid, _] : fdef.value_labels) keys.insert(vid);
            visible.insert_or_assign(fid, std::make_pair(occ, std::move(keys)));
        }
        std::set<std::string> ambiguous;
        for (const auto& inst : st.instances) {
            if (types.contains(inst.type_id)) {
                auto [nested, nested_amb] = visible_feature_types(inst.type_id, stack);
                ambiguous.insert(nested_amb.begin(), nested_amb.end());
                for (const auto& [fid, def] : nested) {
                    auto vit = visible.find(fid);
                    if (vit != visible.end() && vit->second != def) {
                        ambiguous.insert(fid);
                    } else {
                        visible.insert_or_assign(fid, def);
                    }
                }
            }
        }
        return {std::move(visible), std::move(ambiguous)};
    };

    for (const TiXmlElement* species :
         direct_children_ns(species_parent, sp_list_scope, "species")) {
        XmlNsScope sps = sp_list_scope.push_element(species);
        std::string species_id = attr_any(species, "id");
        std::string species_compartment = attr_any(species, "compartment");
        if (!species_id.empty()) {
            if (species_compartments.contains(species_id)) {
                warnings.push_back(make_warning(
                    "Duplicate core species id \"" + species_id + "\".", "dropped"));
            }
            species_compartments.insert_or_assign(species_id, species_compartment);
        }
        std::string type_id = attr_ns(species, sps, ns, "speciesType");
        if (type_id.empty()) type_id = attr_any(species, "speciesType");
        const TiXmlElement* feature_list = first_child_ns(
            species, sps, "listOfSpeciesFeatures", ns);
        const TiXmlElement* outward_list = first_child_ns(
            species, sps, "listOfOutwardBindingSites", ns);
        bool has_multi_species_children = (feature_list != nullptr || outward_list != nullptr);

        if (species_id.empty()) {
            warnings.push_back(make_warning(
                "SBML Multi species is missing its required core id.", "dropped"));
            continue;
        }
        if (has_multi_species_children && type_id.empty()) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id +
                    "\" has species features or outward binding sites but no speciesType attribute.",
                "dropped"));
            continue;
        }
        if (type_id.empty()) {
            std::string source_pattern = trim_copy(attr_any(species, "name"));
            if (source_pattern.empty()) source_pattern = species_id;
            Species parsed_source;
            bool ok_src = false;
            try {
                parsed_source = read_from_string(source_pattern);
                ok_src = !parsed_source.molecules.empty();
            } catch (const std::exception&) {
                ok_src = false;
            }
            if (!ok_src) {
                warnings.push_back(make_warning(
                    "Core species \"" + species_id +
                        "\" has no Multi speciesType and its name is not a parseable BNGL pattern.",
                    "dropped"));
                continue;
            }
            species_patterns.insert_or_assign(species_id, source_pattern);
            if (!attr_any(species, "initialAmount").empty() ||
                !attr_any(species, "initialConcentration").empty() ||
                initial_assignment_symbols.count(species_id) > 0) {
                seed_patterns.emplace_back(species_id, source_pattern);
            }
            continue;
        }
        if (!types.contains(type_id)) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id + "\" references undefined speciesType \"" +
                    type_id + "\".",
                "dropped"));
            continue;
        }
        const std::string& type_compartment = types.at(type_id).compartment;
        if (!type_compartment.empty() && !species_compartment.empty() &&
            !compartment_matches_type(species_compartment, type_compartment)) {
            warnings.push_back(make_warning(
                "Multi species \"" + species_id + "\" compartment \"" + species_compartment +
                    "\" conflicts with speciesType compartment \"" + type_compartment + "\".",
                "dropped"));
        }
        if (!species_compartment.empty()) {
            auto cit = compartment_is_type.find(species_compartment);
            if (cit != compartment_is_type.end() && cit->second == "true" &&
                (!attr_any(species, "initialAmount").empty() ||
                 !attr_any(species, "initialConcentration").empty() ||
                 initial_assignment_symbols.count(species_id) > 0)) {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id +
                        "\" is initialized in a compartment type and is not fully defined.",
                    "dropped"));
            }
        }
        species_type_by_species.insert_or_assign(species_id, type_id);
        auto [known_feature_types, ambiguous_feature_ids] = visible_feature_types(type_id, {});

        std::vector<std::pair<const TiXmlElement*, std::string>> feature_elements;
        if (feature_list != nullptr) {
            XmlNsScope fl_scope = sps.push_element(feature_list);
            for (const TiXmlElement* ch = feature_list->FirstChildElement(); ch != nullptr;
                 ch = ch->NextSiblingElement()) {
                XmlNsScope cs = fl_scope.push_element(ch);
                std::string_view cloc = local_name(ch);
                if (cloc == "speciesFeature") {
                    feature_elements.emplace_back(ch, "");
                } else if (cloc == "subListOfSpeciesFeatures") {
                    std::string inherited_comp = attr_any(ch, "component");
                    std::string sub_rel = ascii_lower(attr_any(ch, "relation"));
                    auto nested = direct_children_ns(ch, cs, "speciesFeature", ns);
                    bool has_occ_gt_1 = false;
                    for (const TiXmlElement* nf : nested) {
                        std::string nfid = attr_any(nf, "speciesFeatureType");
                        if (auto kfit = known_feature_types.find(nfid);
                            kfit != known_feature_types.end() && kfit->second.first > 1) {
                            has_occ_gt_1 = true;
                            break;
                        }
                    }
                    if (has_occ_gt_1 && sub_rel != "and") {
                        warnings.push_back(make_warning(
                            "SBML subListOfSpeciesFeatures relation=" + sub_rel +
                                " cannot reference a speciesFeatureType with occur>1 (SBML Multi v1.1 \xc2\xa7"
                                "3.17.2).",
                            "dropped"));
                    }
                    for (const TiXmlElement* nf : nested) {
                        feature_elements.emplace_back(nf, inherited_comp);
                    }
                }
            }
        }

        std::set<std::string> seen_feature_ids{species_id};
        if (feature_list != nullptr) {
            for (const TiXmlElement* ch = feature_list->FirstChildElement(); ch != nullptr;
                 ch = ch->NextSiblingElement()) {
                if (local_name(ch) != "subListOfSpeciesFeatures") continue;
                std::string sublist_id = attr_any(ch, "id");
                if (!sublist_id.empty()) {
                    if (!seen_feature_ids.insert(sublist_id).second) {
                        warnings.push_back(make_warning(
                            "Duplicate Multi species feature object id \"" + sublist_id +
                                "\" in species \"" + species_id + "\".",
                            "dropped"));
                    }
                }
            }
        }

        for (const auto& [feat, inherited_comp] : feature_elements) {
            XmlNsScope fs = resolve_ns_scope(feat);
            std::string feature_id = attr_any(feat, "speciesFeatureType");
            std::string component_token = attr_any(feat, "component");
            if (component_token.empty()) component_token = inherited_comp;
            std::string feature_object_id = attr_any(feat, "id");
            if (!feature_object_id.empty()) {
                species_feature_ids_by_species[species_id].insert(feature_object_id);
                if (!seen_feature_ids.insert(feature_object_id).second) {
                    warnings.push_back(make_warning(
                        "Duplicate Multi speciesFeature id \"" + feature_object_id +
                            "\" in species \"" + species_id + "\".",
                        "dropped"));
                }
            }
            std::string raw_occur = attr_any(feat, "occur");
            int occur = parse_int_strict(raw_occur).value_or(0);
            if (raw_occur.empty() || occur <= 0) {
                warnings.push_back(make_warning(
                    "Multi speciesFeature \"" + feature_id + "\" on species \"" +
                        species_id + "\" must have a positive occur attribute.",
                    "dropped"));
                continue;
            }
            if (feature_id.empty()) {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id +
                        "\" contains a speciesFeature without speciesFeatureType.",
                    "dropped"));
                continue;
            }
            if (ambiguous_feature_ids.count(feature_id) > 0 && component_token.empty()) {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id +
                        "\" references ambiguous speciesFeatureType \"" + feature_id +
                        "\" from nested components.",
                    "dropped"));
                continue;
            }
            std::optional<std::pair<int, std::set<std::string>>> known;
            if (auto kit = known_feature_types.find(feature_id);
                kit != known_feature_types.end()) {
                known = kit->second;
            }
            if (ambiguous_feature_ids.count(feature_id) > 0 && !component_token.empty()) {
                int max_occ = 0;
                std::set<std::string> union_vals;
                bool any_scoped = false;
                for (const auto& [owner_id, st_obj] : types) {
                    if (auto fit = st_obj.feature_definitions.find(feature_id);
                        fit != st_obj.feature_definitions.end()) {
                        any_scoped = true;
                        int o = st_obj.feature_occurs.contains(feature_id)
                            ? st_obj.feature_occurs.at(feature_id)
                            : 1;
                        max_occ = std::max(max_occ, o);
                        for (const auto& [vid, _] : fit->second.value_labels) {
                            union_vals.insert(vid);
                        }
                    }
                }
                if (any_scoped) {
                    known = std::make_pair(max_occ, std::move(union_vals));
                }
            }
            if (!known.has_value()) {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id +
                        "\" references undefined speciesFeatureType \"" + feature_id + "\".",
                    "dropped"));
                continue;
            }
            int max_occur = known->first;
            const std::set<std::string>& allowed_values = known->second;
            if (occur > max_occur) {
                warnings.push_back(make_warning(
                    "Multi species \"" + species_id + "\" speciesFeature \"" + feature_id +
                        "\" has occur=" + std::to_string(occur) +
                        ", exceeding its speciesFeatureType occur=" +
                        std::to_string(max_occur) + ".",
                    "dropped"));
            }
            const TiXmlElement* vp = first_child_ns(
                feat, fs, "listOfSpeciesFeatureValues", ns);
            XmlNsScope vps = vp ? fs.push_element(vp) : fs;
            auto values = direct_children_ns(vp, vps, "speciesFeatureValue", ns);
            if (values.empty()) {
                warnings.push_back(make_warning(
                    "Multi speciesFeature \"" + feature_id + "\" on species \"" +
                        species_id + "\" requires at least one value.",
                    "dropped"));
            }
            std::vector<std::string> raw_vals;
            for (const TiXmlElement* v : values) {
                std::string rv = attr_any(v, "value");
                if (rv.empty() || allowed_values.count(rv) == 0) {
                    warnings.push_back(make_warning(
                        "Multi speciesFeature \"" + feature_id + "\" on species \"" +
                            species_id + "\" references undefined value \"" + rv + "\".",
                        "dropped"));
                }
                raw_vals.push_back(std::move(rv));
            }
            if (!feature_object_id.empty()) {
                species_feature_details_by_species[species_id].insert_or_assign(
                    feature_object_id,
                    SpeciesFeatureDetail{feature_id, component_token, occur, max_occur, std::move(raw_vals)});
            }
        }

        if (outward_list != nullptr) {
            std::set<std::string> seen_outward_ids;
            XmlNsScope ols = sps.push_element(outward_list);
            for (const TiXmlElement* outward :
                 direct_children_ns(outward_list, ols, "outwardBindingSite", ns)) {
                std::string oid = attr_any(outward, "id");
                if (!oid.empty()) {
                    if (!seen_outward_ids.insert(oid).second) {
                        warnings.push_back(make_warning(
                            "Duplicate Multi outwardBindingSite id \"" + oid +
                                "\" in species \"" + species_id + "\".",
                            "dropped"));
                    }
                }
            }
        }

        auto pattern = species_pattern_from_multi(
            species,
            sps,
            type_id,
            types,
            ns,
            structure_warnings,
            compartment_references,
            compartment_types,
            compartment_is_type,
            (package_valid && !namespace_violation) ? species_compartment : std::string{},
            initial_assignment_symbols.count(species_id) > 0,
            &abstract_species_ids,
            &species_component_positions,
            &species_explicit_binding_positions,
            &species_pattern_variants,
            &species_variant_component_positions,
            anchor_links_by_leaf,
            nullptr,
            nullptr,
            &species_allowed_feature_states);
        if (pattern.has_value() && !pattern->empty()) {
            species_patterns.insert_or_assign(species_id, *pattern);
            if (!attr_any(species, "initialAmount").empty() ||
                !attr_any(species, "initialConcentration").empty() ||
                initial_assignment_symbols.count(species_id) > 0) {
                seed_patterns.emplace_back(species_id, *pattern);
            }
        }
    }

    // BindingSiteSpeciesType used directly as top-level SpeciesType
    std::set<std::string> used_bs_types;
    for (const auto& [_sp, tid] : species_type_by_species) {
        auto tit = types.find(tid);
        if (tit != types.end() && tit->second.is_binding_site) {
            used_bs_types.insert(tid);
        }
    }
    for (const auto& tid : used_bs_types) {
        FlatType flat = flatten_type(
            tid, types, structure_warnings, {}, compartment_references, "",
            compartment_types, {}, {});
        if (!flat.molecules.empty()) {
            std::string rendered = render_flat_type(flat, true);
            type_patterns.insert_or_assign(tid, rendered);
            if (std::find(molecule_types.begin(), molecule_types.end(), rendered) ==
                molecule_types.end()) {
                molecule_types.push_back(std::move(rendered));
            }
        }
    }

    OrderedMap<std::string, OrderedMap<std::string, std::vector<SBMLMultiComponentMap>>> reaction_product_maps;
    std::set<std::string> species_ids;
    for (const auto& [sid, _] : species_compartments) species_ids.insert(sid);
    OrderedMap<std::string, std::pair<const TiXmlElement*, XmlNsScope>> species_elements;
    for (const TiXmlElement* sp : direct_children_ns(species_parent, sp_list_scope, "species")) {
        std::string sid = attr_any(sp, "id");
        if (!sid.empty()) {
            species_elements.insert_or_assign(sid, std::make_pair(sp, sp_list_scope.push_element(sp)));
        }
    }

    auto has_explicit_unbound_site = [&](const std::string& sid) -> bool {
        auto spit = species_elements.find(sid);
        if (spit == species_elements.end()) return false;
        const TiXmlElement* ol = first_child_ns(
            spit->second.first, spit->second.second, "listOfOutwardBindingSites", ns);
        if (ol == nullptr) return false;
        XmlNsScope ols = spit->second.second.push_element(ol);
        for (const TiXmlElement* site : direct_children_ns(ol, ols, "outwardBindingSite", ns)) {
            if (ascii_lower(attr_any(site, "bindingStatus")) == "unbound") return true;
        }
        return false;
    };

    auto reference_stoichiometry = [](const TiXmlElement* ref) -> int {
        std::string raw = attr_any(ref, "stoichiometry", "1");
        auto dv = parse_double_strict(raw);
        if (!dv.has_value() || *dv < 0.0 || std::trunc(*dv) != *dv) return 0;
        return static_cast<int>(*dv);
    };

    bool untyped_reaction_species = false;
    const TiXmlElement* reaction_parent = first_child_ns(model_elem, model_scope, "listOfReactions");
    XmlNsScope rp_scope = reaction_parent ? model_scope.push_element(reaction_parent) : model_scope;
    std::set<std::string> reaction_ids;
    std::set<const TiXmlElement*> valid_product_map_containers;

    if (reaction_parent != nullptr) {
        for (const TiXmlElement* reaction = reaction_parent->FirstChildElement();
             reaction != nullptr; reaction = reaction->NextSiblingElement()) {
            std::string_view rloc = local_name(reaction);
            if (rloc != "reaction" && rloc != "intraSpeciesReaction") continue;
            XmlNsScope r_scope = rp_scope.push_element(reaction);
            std::string reaction_id = attr_any(reaction, "id");
            if (reaction_id.empty()) continue;
            if (!reaction_ids.insert(reaction_id).second) {
                warnings.push_back(make_warning(
                    "Duplicate core reaction id \"" + reaction_id + "\".", "dropped"));
            }

            std::set<std::string> reference_ids;
            OrderedMap<std::string, const TiXmlElement*> reactant_refs;
            const TiXmlElement* lr = first_child_ns(reaction, r_scope, "listOfReactants");
            XmlNsScope lr_scope = lr ? r_scope.push_element(lr) : r_scope;
            auto reactant_children = direct_children_ns(lr, lr_scope, "speciesReference");
            for (const TiXmlElement* ref : reactant_children) {
                std::string ref_id = attr_any(ref, "id");
                if (!ref_id.empty()) {
                    reactant_refs.insert_or_assign(ref_id, ref);
                    if (!reference_ids.insert(ref_id).second) {
                        warnings.push_back(make_warning(
                            "Duplicate speciesReference id \"" + ref_id +
                                "\" in reaction \"" + reaction_id + "\".",
                            "dropped"));
                    }
                }
            }
            for (const TiXmlElement* ref : reactant_children) {
                XmlNsScope ref_scope = lr_scope.push_element(ref);
                std::string sid = attr_any(ref, "species");
                if (species_ids.count(sid) == 0) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" references undefined species \"" +
                            sid + "\".",
                        "dropped"));
                } else if (!species_type_by_species.contains(sid) &&
                           !species_patterns.contains(sid)) {
                    untyped_reaction_species = true;
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" uses core species \"" + sid +
                            "\" without a Multi speciesType; the complete reaction semantics cannot be reconstructed.",
                        "dropped"));
                }
                std::string comp_ref = attr_ns(ref, ref_scope, ns, "compartmentReference");
                if (!comp_ref.empty()) {
                    std::string pcomp = species_compartments.contains(sid)
                        ? species_compartments.at(sid)
                        : std::string{};
                    if (!compartment_references.contains(pcomp) ||
                        !compartment_references.at(pcomp).contains(comp_ref)) {
                        warnings.push_back(make_warning(
                            "Reaction \"" + reaction_id + "\" reactant compartmentReference \"" +
                                comp_ref + "\" is not defined by species compartment \"" +
                                pcomp + "\".",
                            "dropped"));
                    }
                }
            }

            const TiXmlElement* lm = first_child_ns(reaction, r_scope, "listOfModifiers");
            XmlNsScope lm_scope = lm ? r_scope.push_element(lm) : r_scope;
            auto modifier_children = direct_children_ns(lm, lm_scope, "modifierSpeciesReference");
            for (const TiXmlElement* ref : modifier_children) {
                std::string ref_id = attr_any(ref, "id");
                if (!ref_id.empty() && !reference_ids.insert(ref_id).second) {
                    warnings.push_back(make_warning(
                        "Duplicate speciesReference id \"" + ref_id +
                            "\" in reaction \"" + reaction_id + "\".",
                        "dropped"));
                }
            }
            for (const TiXmlElement* ref : modifier_children) {
                XmlNsScope ref_scope = lm_scope.push_element(ref);
                std::string msp = attr_any(ref, "species");
                if (species_ids.count(msp) == 0) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id +
                            "\" modifier references undefined species \"" + msp + "\".",
                        "dropped"));
                }
                std::string comp_ref = attr_ns(ref, ref_scope, ns, "compartmentReference");
                if (!comp_ref.empty()) {
                    std::string pcomp = species_compartments.contains(msp)
                        ? species_compartments.at(msp)
                        : std::string{};
                    if (!compartment_references.contains(pcomp) ||
                        !compartment_references.at(pcomp).contains(comp_ref)) {
                        warnings.push_back(make_warning(
                            "Reaction \"" + reaction_id + "\" modifier compartmentReference \"" +
                                comp_ref + "\" is not defined by species compartment \"" +
                                pcomp + "\".",
                            "dropped"));
                    }
                }
            }

            const TiXmlElement* lp = first_child_ns(reaction, r_scope, "listOfProducts");
            XmlNsScope lp_scope = lp ? r_scope.push_element(lp) : r_scope;
            auto product_children = direct_children_ns(lp, lp_scope, "speciesReference");
            std::set<std::string> product_reference_ids;
            std::set<std::string> mapping_ids;
            for (std::size_t pidx = 0; pidx < product_children.size(); ++pidx) {
                const TiXmlElement* product = product_children[pidx];
                XmlNsScope prod_scope = lp_scope.push_element(product);
                std::string raw_pid = attr_any(product, "id");
                std::string prod_id = !raw_pid.empty()
                    ? raw_pid
                    : ("product_" + std::to_string(pidx + 1));
                if (!raw_pid.empty() &&
                    (product_reference_ids.count(raw_pid) > 0 ||
                     reference_ids.count(raw_pid) > 0)) {
                    warnings.push_back(make_warning(
                        "Duplicate product speciesReference id \"" + prod_id +
                            "\" in reaction \"" + reaction_id + "\".",
                        "dropped"));
                }
                if (!raw_pid.empty()) product_reference_ids.insert(raw_pid);

                std::string prod_species = attr_any(product, "species");
                if (species_ids.count(prod_species) == 0) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id +
                            "\" references undefined product species \"" + prod_species + "\".",
                        "dropped"));
                } else if (!species_type_by_species.contains(prod_species) &&
                           !species_patterns.contains(prod_species)) {
                    untyped_reaction_species = true;
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" uses core product species \"" +
                            prod_species +
                            "\" without a Multi speciesType; the complete reaction semantics cannot be reconstructed.",
                        "dropped"));
                }
                std::string comp_ref = attr_ns(product, prod_scope, ns, "compartmentReference");
                if (!comp_ref.empty()) {
                    std::string pcomp = species_compartments.contains(prod_species)
                        ? species_compartments.at(prod_species)
                        : std::string{};
                    if (!compartment_references.contains(pcomp) ||
                        !compartment_references.at(pcomp).contains(comp_ref)) {
                        warnings.push_back(make_warning(
                            "Reaction \"" + reaction_id + "\" product compartmentReference \"" +
                                comp_ref + "\" is not defined by species compartment \"" +
                                pcomp + "\".",
                            "dropped"));
                    }
                }

                const TiXmlElement* map_parent = first_child_ns(
                    product, prod_scope, "listOfSpeciesTypeComponentMapsInProduct");
                if (map_parent != nullptr) {
                    valid_product_map_containers.insert(map_parent);
                }
                XmlNsScope mp_scope = map_parent ? prod_scope.push_element(map_parent) : prod_scope;
                auto map_children = direct_children_ns(
                    map_parent, mp_scope, "speciesTypeComponentMapInProduct", ns);
                if (map_parent != nullptr && map_children.empty()) {
                    warnings.push_back(make_warning(
                        "Reaction product \"" + prod_id + "\" in \"" + reaction_id +
                            "\" has an empty Multi component-map list.",
                        "dropped"));
                }

                std::vector<SBMLMultiComponentMap> maps;
                std::vector<MultiComponentAliasLocation> mapped_product_locations;
                for (const TiXmlElement* mapping : map_children) {
                    std::string reactant = attr_any(mapping, "reactant");
                    std::string reactant_comp = attr_any(mapping, "reactantComponent");
                    std::string product_comp = attr_any(mapping, "productComponent");
                    if (reactant.empty() || reactant_comp.empty() || product_comp.empty()) {
                        warnings.push_back(make_warning(
                            "Reaction \"" + reaction_id +
                                "\" contains an incomplete Multi product component map.",
                            "dropped"));
                        continue;
                    }
                    std::string mapping_id = attr_any(mapping, "id");
                    if (!mapping_id.empty() && !mapping_ids.insert(mapping_id).second) {
                        warnings.push_back(make_warning(
                            "Duplicate Multi product component map id \"" + mapping_id +
                                "\" in reaction \"" + reaction_id + "\".",
                            "dropped"));
                        continue;
                    }
                    auto rref_it = reactant_refs.find(reactant);
                    if (rref_it == reactant_refs.end()) {
                        warnings.push_back(make_warning(
                            "Multi product map in reaction \"" + reaction_id +
                                "\" refers to unknown reactant speciesReference \"" +
                                reactant + "\".",
                            "dropped"));
                        continue;
                    }
                    std::string r_sp = attr_any(rref_it->second, "species");
                    std::string r_type = species_type_by_species.contains(r_sp)
                        ? species_type_by_species.at(r_sp)
                        : std::string{};
                    std::string p_type = species_type_by_species.contains(prod_species)
                        ? species_type_by_species.at(prod_species)
                        : std::string{};
                    if (r_type.empty() || p_type.empty()) {
                        warnings.push_back(make_warning(
                            "Multi product map in reaction \"" + reaction_id +
                                "\" requires Multi speciesType references on both reactant and product species.",
                            "dropped"));
                        continue;
                    }
                    std::vector<MultiComponentAliasLocation> r_locs;
                    if (auto rait = component_aliases.find(r_type); rait != component_aliases.end()) {
                        if (auto rcit = rait->second.find(reactant_comp); rcit != rait->second.end()) {
                            r_locs = rcit->second;
                        }
                    }
                    if (r_locs.size() != 1) {
                        warnings.push_back(make_warning(
                            "Multi product map in reaction \"" + reaction_id +
                                "\" cannot resolve reactant component \"" + reactant_comp +
                                "\" unambiguously (" + std::to_string(r_locs.size()) + " matches).",
                            "dropped"));
                        continue;
                    }
                    std::vector<MultiComponentAliasLocation> p_locs;
                    if (auto pait = component_aliases.find(p_type); pait != component_aliases.end()) {
                        if (auto pcit = pait->second.find(product_comp); pcit != pait->second.end()) {
                            p_locs = pcit->second;
                        }
                    }
                    if (p_locs.size() != 1) {
                        warnings.push_back(make_warning(
                            "Multi product map in reaction \"" + reaction_id +
                                "\" cannot resolve product component \"" + product_comp +
                                "\" unambiguously (" + std::to_string(p_locs.size()) + " matches).",
                            "dropped"));
                        continue;
                    }
                    const MultiComponentAliasLocation& ploc = p_locs[0];
                    bool already_mapped = false;
                    for (const auto& existing : mapped_product_locations) {
                        if (existing == ploc) {
                            already_mapped = true;
                            break;
                        }
                    }
                    if (already_mapped) {
                        warnings.push_back(make_warning(
                            "Multi product map in reaction \"" + reaction_id +
                                "\" maps product component \"" + product_comp +
                                "\" more than once.",
                            "dropped"));
                        continue;
                    }
                    mapped_product_locations.push_back(ploc);
                    SBMLMultiComponentMap mc;
                    mc.reactant = std::move(reactant);
                    mc.reactant_component = std::move(reactant_comp);
                    mc.product_component = std::move(product_comp);
                    mc.id = mapping_id.empty() ? std::nullopt : std::optional<std::string>(mapping_id);
                    mc.name = attr_any(mapping, "name");
                    maps.push_back(std::move(mc));
                }
                if (!maps.empty()) {
                    reaction_product_maps[reaction_id].insert_or_assign(prod_id, std::move(maps));
                }
            }

            if (rloc == "intraSpeciesReaction") {
                int reactant_count = 0;
                bool all_r_stoich_1 = true;
                for (const TiXmlElement* item : reactant_children) {
                    int s = reference_stoichiometry(item);
                    reactant_count += s;
                    if (s != 1) all_r_stoich_1 = false;
                }
                int product_count = 0;
                bool all_p_stoich_1 = true;
                for (const TiXmlElement* item : product_children) {
                    int s = reference_stoichiometry(item);
                    product_count += s;
                    if (s != 1) all_p_stoich_1 = false;
                }
                bool association_shape =
                    (reactant_children.size() == 2 && all_r_stoich_1 &&
                     product_children.size() == 1 && product_count == 1);
                bool dissociation_shape =
                    (reactant_children.size() == 1 && reactant_count == 1 &&
                     product_children.size() == 2 && all_p_stoich_1);

                auto leaf_species_types = [&](const std::string& tid) -> std::vector<std::string> {
                    std::set<std::string> seen_stack;
                    std::vector<std::string> leaves;
                    std::function<void(const std::string&)> collect = [&](const std::string& curr) {
                        if (seen_stack.count(curr) > 0) return;
                        auto tit = types.find(curr);
                        if (tit == types.end() || tit->second.is_binding_site) return;
                        std::vector<const InstanceDef*> non_bs;
                        for (const auto& inst : tit->second.instances) {
                            auto cit = types.find(inst.type_id);
                            if (cit != types.end() && !cit->second.is_binding_site) {
                                non_bs.push_back(&inst);
                            }
                        }
                        if (non_bs.empty()) {
                            leaves.push_back(curr);
                            return;
                        }
                        seen_stack.insert(curr);
                        for (const auto* inst : non_bs) collect(inst->type_id);
                        seen_stack.erase(curr);
                    };
                    collect(tid);
                    std::sort(leaves.begin(), leaves.end());
                    return leaves;
                };

                std::string r_one_type;
                if (reactant_children.size() == 1) {
                    std::string rsp = attr_any(reactant_children[0], "species");
                    if (species_type_by_species.contains(rsp)) {
                        r_one_type = species_type_by_species.at(rsp);
                    }
                }
                std::string p_one_type;
                if (product_children.size() == 1) {
                    std::string psp = attr_any(product_children[0], "species");
                    if (species_type_by_species.contains(psp)) {
                        p_one_type = species_type_by_species.at(psp);
                    }
                }
                bool one_to_one_shape =
                    (reactant_children.size() == 1 && reactant_count == 1 &&
                     product_children.size() == 1 && product_count == 1 &&
                     !r_one_type.empty() && !p_one_type.empty() &&
                     (r_one_type == p_one_type ||
                      (!leaf_species_types(r_one_type).empty() &&
                       leaf_species_types(r_one_type) == leaf_species_types(p_one_type))));

                if (association_shape) {
                    bool ok = true;
                    for (const TiXmlElement* item : reactant_children) {
                        if (!has_explicit_unbound_site(attr_any(item, "species"))) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        warnings.push_back(make_warning(
                            "IntraSpeciesReaction \"" + reaction_id +
                                "\" association requires an explicit unbound outward binding site on each reactant species.",
                            "dropped"));
                    }
                } else if (dissociation_shape) {
                    bool ok = true;
                    for (const TiXmlElement* item : product_children) {
                        if (!has_explicit_unbound_site(attr_any(item, "species"))) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        warnings.push_back(make_warning(
                            "IntraSpeciesReaction \"" + reaction_id +
                                "\" dissociation requires an explicit unbound outward binding site on each product species.",
                            "dropped"));
                    }
                } else if (!one_to_one_shape) {
                    warnings.push_back(make_warning(
                        "IntraSpeciesReaction \"" + reaction_id +
                            "\" must be a two-reactant association or two-product dissociation.",
                        "dropped"));
                }
            }
        }
    }

    for (const auto& n : nodes) {
        if (n.local == "listOfSpeciesTypeComponentMapsInProduct" && n.ns == ns &&
            valid_product_map_containers.count(n.elem) == 0) {
            warnings.push_back(make_warning(
                "SBML Multi component maps are only permitted on reaction product speciesReference objects.",
                "dropped"));
        }
    }

    OrderedMap<std::pair<std::string, std::string>, std::pair<std::string, std::string>>
        species_ref_observables;
    OrderedMap<std::tuple<std::string, std::string, std::string>, MultiFeatureCountSpec>
        feature_count_specs;

    if (reaction_parent != nullptr) {
        for (const TiXmlElement* reaction = reaction_parent->FirstChildElement();
             reaction != nullptr; reaction = reaction->NextSiblingElement()) {
            std::string_view rloc = local_name(reaction);
            if (rloc != "reaction" && rloc != "intraSpeciesReaction") continue;
            XmlNsScope r_scope = rp_scope.push_element(reaction);
            std::string reaction_id = attr_any(reaction, "id");
            if (reaction_id.empty()) reaction_id = "<anonymous>";

            std::set<std::string> reference_ids;
            std::vector<std::pair<const TiXmlElement*, XmlNsScope>> all_refs;
            for (const auto& [pname, cname] :
                 {std::pair<const char*, const char*>{"listOfReactants", "speciesReference"},
                  {"listOfProducts", "speciesReference"},
                  {"listOfModifiers", "modifierSpeciesReference"}}) {
                if (const TiXmlElement* p = first_child_ns(reaction, r_scope, pname)) {
                    XmlNsScope ps = r_scope.push_element(p);
                    for (const TiXmlElement* ref : direct_children_ns(p, ps, cname)) {
                        std::string rid = attr_any(ref, "id");
                        if (!rid.empty()) reference_ids.insert(rid);
                        all_refs.emplace_back(ref, ps.push_element(ref));
                    }
                }
            }

            std::size_t rxn_idx = index_map.at(reaction);
            for (std::size_t i = rxn_idx; i < nodes.size(); ++i) {
                const DomNode& ci_node = nodes[i];
                if (i > rxn_idx) {
                    bool inside = false;
                    for (const TiXmlNode* cur = ci_node.elem; cur != nullptr; cur = cur->Parent()) {
                        if (cur == reaction) {
                            inside = true;
                            break;
                        }
                    }
                    if (!inside) break;
                }
                if (ci_node.local != "ci" || ci_node.ns != kMathmlNs) continue;
                std::string representation = attr_ns(
                    ci_node.elem, ci_node.scope, ns, "representationType");
                std::string species_reference = attr_ns(
                    ci_node.elem, ci_node.scope, ns, "speciesReference");
                std::string content = trim_copy(text_content(ci_node.elem));

                if (!representation.empty() && representation != "sum" &&
                    representation != "numericValue") {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" has unsupported Multi representationType \"" +
                            representation + "\".",
                        "dropped"));
                }
                if (!species_reference.empty() && reference_ids.count(species_reference) == 0) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id +
                            "\" MathML ci references unknown speciesReference \"" +
                            species_reference + "\".",
                        "dropped"));
                }
                if (representation == "numericValue" && species_reference.empty()) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id +
                            "\" numericValue representation requires a speciesReference.",
                        "dropped"));
                }
                if (representation == "sum" && species_ids.count(content) == 0) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" sum ci content \"" + content +
                            "\" does not identify a core species.",
                        "dropped"));
                }
                if (representation == "numericValue" && !possible_value_owner.contains(content)) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" numericValue ci content \"" + content +
                            "\" does not identify a possibleSpeciesFeatureValue.",
                        "dropped"));
                }

                std::string referenced_species;
                const TiXmlElement* referenced_ref = nullptr;
                XmlNsScope referenced_ref_scope;
                if (!species_reference.empty()) {
                    for (const auto& [ref_el, rfs] : all_refs) {
                        if (attr_any(ref_el, "id") == species_reference) {
                            referenced_species = attr_any(ref_el, "species");
                            referenced_ref = ref_el;
                            referenced_ref_scope = rfs;
                            break;
                        }
                    }
                }
                bool content_is_referenced_feature = !referenced_species.empty() &&
                    species_feature_ids_by_species.contains(referenced_species) &&
                    species_feature_ids_by_species.at(referenced_species).count(content) > 0;
                bool content_is_referenced_species =
                    !referenced_species.empty() && content == referenced_species;
                if (!species_reference.empty() && !content_is_referenced_species &&
                    !content_is_referenced_feature &&
                    !(representation == "numericValue" && possible_value_owner.contains(content))) {
                    warnings.push_back(make_warning(
                        "Reaction \"" + reaction_id + "\" MathML ci content \"" + content +
                            "\" must identify a species or speciesFeature when multi:speciesReference is present.",
                        "dropped"));
                }
                if (!species_reference.empty() &&
                    representation != "sum" && representation != "numericValue" &&
                    referenced_ref != nullptr) {
                    if (content_is_referenced_feature) {
                        auto d_sp_it = species_feature_details_by_species.find(referenced_species);
                        if (d_sp_it != species_feature_details_by_species.end()) {
                            auto d_it = d_sp_it->second.find(content);
                            if (d_it != d_sp_it->second.end()) {
                                const auto& detail = d_it->second;
                                int total_accounted = 0;
                                for (const auto& [_fid_obj, item] : d_sp_it->second) {
                                    if (item.feature_id == detail.feature_id &&
                                        item.component == detail.component) {
                                        total_accounted += item.occur;
                                    }
                                }
                                std::optional<int> fixed_count;
                                if (total_accounted >= detail.max_occur) {
                                    fixed_count = detail.occur;
                                }
                                MultiFeatureCountSpec spec;
                                spec.feature_id = detail.feature_id;
                                spec.component = detail.component;
                                spec.occur = detail.occur;
                                spec.max_occur = detail.max_occur;
                                spec.values = detail.values;
                                spec.species = referenced_species;
                                spec.fixed_count = fixed_count;
                                feature_count_specs.insert_or_assign(
                                    std::make_tuple(reaction_id, species_reference, content),
                                    std::move(spec));
                            }
                        }
                    } else {
                        std::string comp_ref = attr_ns(
                            referenced_ref, referenced_ref_scope, ns, "compartmentReference");
                        if (!comp_ref.empty()) {
                            std::string parent_comp = species_compartments.contains(referenced_species)
                                ? species_compartments.at(referenced_species)
                                : std::string{};
                            std::string resolved_comp;
                            if (auto crit = compartment_references.find(parent_comp);
                                crit != compartment_references.end()) {
                                if (auto rit = crit->second.find(comp_ref);
                                    rit != crit->second.end()) {
                                    resolved_comp = rit->second;
                                }
                            }
                            if (!resolved_comp.empty()) {
                                species_ref_observables.insert_or_assign(
                                    std::make_pair(reaction_id, species_reference),
                                    std::make_pair(referenced_species, resolved_comp));
                            }
                        }
                    }
                }
                if (representation == "numericValue" && possible_value_owner.contains(content)) {
                    std::string num_param;
                    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
                        if (auto nit = st.feature_numeric_values.find(content);
                            nit != st.feature_numeric_values.end()) {
                            num_param = nit->second;
                            break;
                        }
                    }
                    if (num_param.empty()) {
                        warnings.push_back(make_warning(
                            "Reaction \"" + reaction_id + "\" numericValue ci content \"" +
                                content + "\" has no referenced parameter.",
                            "dropped"));
                    }
                }
            }
        }
    }

    // Stratify species referenced by dynamic feature-count MathML ci
    OrderedMap<std::string, std::set<std::string>> dynamic_by_species;
    for (const auto& [key, spec] : feature_count_specs) {
        (void)key;
        if (!spec.fixed_count.has_value()) {
            dynamic_by_species[spec.species].insert(spec.feature_id);
        }
    }
    for (const auto& [sp_id, forced_fids] : dynamic_by_species) {
        auto spe_it = species_elements.find(sp_id);
        auto spt_it = species_type_by_species.find(sp_id);
        if (spe_it == species_elements.end() || spt_it == species_type_by_species.end() ||
            spt_it->second.empty()) {
            continue;
        }
        std::string sp_comp = species_compartments.contains(sp_id)
            ? species_compartments.at(sp_id)
            : std::string{};
        std::vector<BranchAssignment> branch_assigns;
        auto pattern = species_pattern_from_multi(
            spe_it->second.first,
            spe_it->second.second,
            spt_it->second,
            types,
            ns,
            structure_warnings,
            compartment_references,
            compartment_types,
            compartment_is_type,
            (package_valid && !namespace_violation) ? sp_comp : std::string{},
            initial_assignment_symbols.count(sp_id) > 0,
            &abstract_species_ids,
            &species_component_positions,
            &species_explicit_binding_positions,
            &species_pattern_variants,
            &species_variant_component_positions,
            anchor_links_by_leaf,
            &forced_fids,
            &branch_assigns,
            &species_allowed_feature_states);
        if (pattern.has_value() && !pattern->empty()) {
            species_patterns.insert_or_assign(sp_id, *pattern);
        }
        std::vector<SBMLImportWarning> dummy_warnings;
        FlatType flat_for_count = flatten_type(
            spt_it->second, types, dummy_warnings, {}, compartment_references, "",
            compartment_types, {}, anchor_links_by_leaf);

        for (auto& [key, spec] : feature_count_specs) {
            (void)key;
            if (spec.species != sp_id || spec.fixed_count.has_value()) continue;
            const std::string& fid = spec.feature_id;
            const std::string& comp_tok = spec.component;
            std::vector<std::pair<int, int>> target_positions;
            std::set<std::string> allowed_cleaned;
            for (std::size_t mi = 0; mi < flat_for_count.molecules.size(); ++mi) {
                const auto& mol = flat_for_count.molecules[mi];
                for (std::size_t ci = 0; ci < mol->components.size(); ++ci) {
                    const auto& comp = mol->components[ci];
                    if (comp->feature_ids.count(fid) == 0) continue;
                    if (!comp_tok.empty() && comp->aliases.count(comp_tok) == 0 &&
                        mol->aliases.count(comp_tok) == 0) {
                        continue;
                    }
                    target_positions.emplace_back(static_cast<int>(mi), static_cast<int>(ci));
                    if (auto fvit = comp->feature_values.find(fid);
                        fvit != comp->feature_values.end()) {
                        for (const auto& raw_val : spec.values) {
                            if (auto vlit = fvit->second.find(raw_val);
                                vlit != fvit->second.end()) {
                                allowed_cleaned.insert(clean_multi(vlit->second));
                            }
                        }
                    }
                }
            }
            spec.variant_counts.clear();
            spec.variant_counts.reserve(branch_assigns.size());
            for (const auto& assign : branch_assigns) {
                int cnt = 0;
                for (const auto& pos : target_positions) {
                    auto ait = assign.find(pos);
                    if (ait != assign.end() && allowed_cleaned.count(ait->second) > 0) {
                        ++cnt;
                    }
                }
                spec.variant_counts.push_back(cnt);
            }
        }
    }

    warnings.insert(warnings.end(), structure_warnings.begin(), structure_warnings.end());
    if (!molecule_types.empty()) {
        warnings.push_back(make_warning(
            "SBML Multi parsed " + std::to_string(molecule_types.size()) +
                " molecule type(s), " + std::to_string(complex_patterns.size()) +
                " complex type(s), and " + std::to_string(species_patterns.size()) +
                " species pattern(s).",
            package_valid ? "info" : "approximated"));
    }

    bool any_dropped_warning = false;
    for (const auto& w : warnings) {
        if (w.severity == "dropped") {
            any_dropped_warning = true;
            break;
        }
    }
    bool any_dropped_struct = false;
    for (const auto& w : structure_warnings) {
        if (w.severity == "dropped") {
            any_dropped_struct = true;
            break;
        }
    }
    bool executable = package_valid &&
                      !types.empty() &&
                      (!species_patterns.empty() || !type_patterns.empty()) &&
                      !untyped_reaction_species &&
                      !namespace_violation &&
                      !any_dropped_warning &&
                      !any_dropped_struct;

    if (!executable && package_valid && !species_patterns.empty() && !structure_warnings.empty()) {
        warnings.push_back(make_warning(
            "SBML Multi structures were retained as diagnostics but execution was disabled because at least one structure was not representable.",
            "dropped"));
    }

    OrderedMap<std::string, OrderedMap<std::string, MultiBindingSitePlacement>> placements;
    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        OrderedMap<std::string, MultiBindingSitePlacement> inner;
        for (const auto& inst : st.instances) {
            if (!inst.compartment_reference.empty()) {
                auto tit = types.find(inst.type_id);
                if (tit != types.end() && tit->second.is_binding_site) {
                    std::string resolved_c;
                    if (auto crit = compartment_references.find(st.compartment);
                        crit != compartment_references.end()) {
                        if (auto rit = crit->second.find(inst.compartment_reference);
                            rit != crit->second.end()) {
                            resolved_c = rit->second;
                        }
                    }
                    inner.insert_or_assign(
                        inst.id, MultiBindingSitePlacement{inst.compartment_reference, resolved_c});
                }
            }
        }
        placements.insert_or_assign(st.id, std::move(inner));
    }

    OrderedMap<std::string, std::string> numeric_values;
    for (const auto& type_entry : types) {
        const auto& st = type_entry.second;
        for (const auto& [vid, pid] : st.feature_numeric_values) {
            numeric_values.insert_or_assign(vid, pid);
        }
    }

    MultiParseResult res;
    res.present = true;
    res.deep = deep_hierarchy;
    res.bngl_molecule_types = std::move(molecule_types);
    res.complex_patterns = std::move(complex_patterns);
    res.seed_patterns = std::move(seed_patterns);
    res.species_patterns = std::move(species_patterns);
    res.species_pattern_variants = std::move(species_pattern_variants);
    res.species_component_positions = std::move(species_component_positions);
    res.species_variant_component_positions = std::move(species_variant_component_positions);
    res.species_explicit_binding_positions = std::move(species_explicit_binding_positions);
    res.species_allowed_feature_states = std::move(species_allowed_feature_states);
    res.abstract_species_ids = std::move(abstract_species_ids);
    res.type_patterns = std::move(type_patterns);
    res.component_aliases = std::move(component_aliases);
    res.reaction_product_maps = std::move(reaction_product_maps);
    res.compartment_references = std::move(compartment_references);
    res.binding_site_placements = std::move(placements);
    res.numeric_values = std::move(numeric_values);
    res.species_ref_observables = std::move(species_ref_observables);
    res.feature_count_specs = std::move(feature_count_specs);
    res.anchor_links = std::move(anchor_links_by_leaf);
    res.executable = executable;
    res.warnings = std::move(warnings);
    return res;
}

void apply_multi_parse_result(SBMLModel& model,
                              const MultiParseResult& multi,
                              bool apply_early_rate_metadata_only) {
    model.multi_numeric_values = multi.numeric_values;
    model.multi_species_ref_observables = multi.species_ref_observables;
    model.multi_feature_count_specs_json = multi.feature_count_specs_json();
    if (apply_early_rate_metadata_only) {
        return;
    }

    model.import_warnings.insert(
        model.import_warnings.end(), multi.warnings.begin(), multi.warnings.end());
    model.multi_molecule_types = multi.bngl_molecule_types;
    model.multi_complex_patterns.clear();
    model.multi_complex_patterns.reserve(multi.complex_patterns.size());
    for (const auto& cp : multi.complex_patterns) {
        model.multi_complex_patterns.push_back(cp.pattern);
    }
    model.multi_seed_patterns.clear();
    model.multi_seed_patterns.reserve(multi.seed_patterns.size());
    for (const auto& [sp, pat] : multi.seed_patterns) {
        model.multi_seed_patterns.push_back(sp + ": " + pat);
    }
    model.multi_species_patterns = multi.species_patterns;
    model.multi_species_pattern_variants = multi.species_pattern_variants;
    model.multi_species_component_positions = multi.species_component_positions;
    model.multi_species_variant_component_positions = multi.species_variant_component_positions;
    model.multi_species_explicit_binding_positions = multi.species_explicit_binding_positions;
    model.multi_species_allowed_feature_states = multi.species_allowed_feature_states;
    model.multi_abstract_species_ids = multi.abstract_species_ids;
    model.multi_type_patterns = multi.type_patterns;
    model.multi_component_aliases_json = multi.component_aliases_json();
    model.multi_reaction_mappings_json = multi.reaction_mappings_json();
    model.multi_compartment_references = multi.compartment_references;
    model.multi_binding_site_placements = multi.binding_site_placements_json();
    model.multi_anchor_links = multi.anchor_links;
    model.multi_executable = multi.executable;
}

} // namespace bng::atomizer
