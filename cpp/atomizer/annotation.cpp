#include "atomizer/annotation.hpp"
#include "atomizer/xml_dom.hpp"

#include <algorithm>
#include <cctype>

namespace bng::atomizer {

namespace {

std::string camel_to_screaming_snake(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (std::size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (i > 0 && std::isupper(c)) {
            unsigned char prev = static_cast<unsigned char>(s[i - 1]);
            if (std::islower(prev) || std::isdigit(prev)) {
                out.push_back('_');
            }
        }
        out.push_back(static_cast<char>(std::toupper(c)));
    }
    return out;
}

std::pair<int, std::string> map_qualifier_name(std::string_view lname,
                                               std::string_view prefix,
                                               const std::map<int, std::string>& table,
                                               int unknown_code) {
    std::string qname = std::string(prefix) + camel_to_screaming_snake(lname);
    for (const auto& [code, canonical] : table) {
        if (canonical == qname) {
            return {code, canonical};
        }
    }
    return {unknown_code, std::move(qname)};
}

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::size_t find_ci(std::string_view haystack, std::string_view needle, std::size_t pos = 0) noexcept {
    if (needle.empty()) return pos <= haystack.size() ? pos : std::string_view::npos;
    if (haystack.size() < needle.size()) return std::string_view::npos;
    for (std::size_t i = pos; i + needle.size() <= haystack.size(); ++i) {
        if (iequals(haystack.substr(i, needle.size()), needle)) {
            return i;
        }
    }
    return std::string_view::npos;
}

bool is_alnum(char c) noexcept {
    unsigned char uc = static_cast<unsigned char>(c);
    return (uc >= 'A' && uc <= 'Z') || (uc >= 'a' && uc <= 'z') || (uc >= '0' && uc <= '9');
}

bool is_alpha(char c) noexcept {
    unsigned char uc = static_cast<unsigned char>(c);
    return (uc >= 'A' && uc <= 'Z') || (uc >= 'a' && uc <= 'z');
}

bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool is_sep(char c) noexcept {
    return c == ':' || c == '/';
}

bool is_ws(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

template <typename Pred>
std::optional<std::string> match_prefix_sep_group(std::string_view uri,
                                                  std::string_view prefix,
                                                  Pred pred,
                                                  std::string_view required_id_prefix = {}) {
    std::size_t pos = 0;
    while ((pos = find_ci(uri, prefix, pos)) != std::string_view::npos) {
        std::size_t sep = pos + prefix.size();
        if (sep < uri.size() && is_sep(uri[sep])) {
            std::size_t start = sep + 1;
            if (!required_id_prefix.empty()) {
                if (start + required_id_prefix.size() <= uri.size() &&
                    iequals(uri.substr(start, required_id_prefix.size()), required_id_prefix)) {
                    std::size_t end = start + required_id_prefix.size();
                    std::size_t tail_start = end;
                    while (end < uri.size() && pred(uri[end])) ++end;
                    if (end > tail_start) {
                        return std::string(uri.substr(start, end - start));
                    }
                }
            } else {
                std::size_t end = start;
                while (end < uri.size() && pred(uri[end])) ++end;
                if (end > start) {
                    return std::string(uri.substr(start, end - start));
                }
            }
        }
        pos += 1;
    }
    return std::nullopt;
}

std::optional<std::string> match_ec_code(std::string_view uri) {
    std::size_t pos = 0;
    while ((pos = find_ci(uri, "ec-code", pos)) != std::string_view::npos) {
        std::size_t sep = pos + 7;
        if (sep < uri.size() && is_sep(uri[sep])) {
            std::size_t start = sep + 1;
            std::size_t cur = start;
            bool ok = true;
            for (int seg = 0; seg < 4; ++seg) {
                if (seg > 0) {
                    if (cur >= uri.size() || uri[cur] != '.') {
                        ok = false;
                        break;
                    }
                    ++cur;
                }
                std::size_t dstart = cur;
                while (cur < uri.size() && is_digit(uri[cur])) ++cur;
                if (cur == dstart) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                return std::string(uri.substr(start, cur - start));
            }
        }
        pos += 1;
    }
    return std::nullopt;
}

std::optional<std::string> match_doi(std::string_view uri) {
    std::size_t pos = 0;
    while ((pos = find_ci(uri, "doi", pos)) != std::string_view::npos) {
        std::size_t sep = pos + 3;
        if (sep < uri.size() && is_sep(uri[sep])) {
            std::size_t start = sep + 1;
            if (start + 3 <= uri.size() && uri.substr(start, 3) == "10.") {
                std::size_t cur = start + 3;
                std::size_t dstart = cur;
                while (cur < uri.size() && is_digit(uri[cur])) ++cur;
                if (cur > dstart && cur < uri.size() && uri[cur] == '/') {
                    ++cur;
                    std::size_t sstart = cur;
                    while (cur < uri.size() && !is_ws(uri[cur])) ++cur;
                    if (cur > sstart) {
                        return std::string(uri.substr(start, cur - start));
                    }
                }
            }
        }
        pos += 1;
    }
    return std::nullopt;
}

std::string species_display_name(const SBMLModel& model, std::string_view species_id) {
    auto it = model.species.find(std::string(species_id));
    if (it != model.species.end() && !it->second.name.empty()) {
        return it->second.name;
    }
    return std::string(species_id);
}

} // namespace

const std::map<int, std::string>& biological_qualifier_names() {
    static const std::map<int, std::string> kNames = {
        {0, "BQB_IS"},
        {1, "BQB_HAS_PART"},
        {2, "BQB_IS_PART_OF"},
        {3, "BQB_IS_VERSION_OF"},
        {4, "BQB_HAS_VERSION"},
        {5, "BQB_IS_HOMOLOG_TO"},
        {6, "BQB_IS_DESCRIBED_BY"},
        {7, "BQB_IS_ENCODED_BY"},
        {8, "BQB_ENCODES"},
        {9, "BQB_OCCURS_IN"},
        {10, "BQB_HAS_PROPERTY"},
        {11, "BQB_IS_PROPERTY_OF"},
        {12, "BQB_HAS_TAXON"},
        {13, "BQB_UNKNOWN"},
    };
    return kNames;
}

const std::map<int, std::string>& model_qualifier_names() {
    static const std::map<int, std::string> kNames = {
        {0, "BQM_IS"},
        {1, "BQM_IS_DESCRIBED_BY"},
        {2, "BQM_IS_DERIVED_FROM"},
        {3, "BQM_IS_INSTANCE_OF"},
        {4, "BQM_HAS_INSTANCE"},
        {5, "BQM_UNKNOWN"},
    };
    return kNames;
}

std::vector<AnnotationInfo> parse_xml_annotations(const TiXmlElement* item) {
    std::vector<AnnotationInfo> result;
    if (!item) return result;
    XmlNsScope parent_scope = resolve_ns_scope(item);
    const auto& bio_names = biological_qualifier_names();
    const auto& mod_names = model_qualifier_names();

    auto collect_resources = [&](auto& self,
                                 const TiXmlElement* elem,
                                 const XmlNsScope& scope,
                                 std::vector<std::string>& out) -> void {
        XmlNsScope cur_scope = scope.push_element(elem);
        if (local_name(elem) == "li") {
            if (auto res = attribute_opt(elem, "resource", {}, &cur_scope)) {
                out.push_back(*res);
            }
        }
        for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
             child = child->NextSiblingElement()) {
            self(self, child, cur_scope, out);
        }
    };

    auto visit = [&](auto& self, const TiXmlElement* elem, const XmlNsScope& scope) -> void {
        XmlNsScope cur_scope = scope.push_element(elem);
        std::string_view lname = local_name(elem);
        std::string ns = namespace_uri(elem, cur_scope);
        if (ns.find("biology-qualifiers") != std::string::npos) {
            auto [code, qname] = map_qualifier_name(lname, "BQB_", bio_names, 13);
            std::vector<std::string> resources;
            collect_resources(collect_resources, elem, cur_scope, resources);
            if (!resources.empty()) {
                AnnotationInfo info;
                info.qualifier_type = 1;
                info.biological_qualifier = code;
                info.resources = std::move(resources);
                info.qualifier = std::move(qname);
                result.push_back(std::move(info));
            }
            return;
        }
        if (ns.find("model-qualifiers") != std::string::npos) {
            auto [code, qname] = map_qualifier_name(lname, "BQM_", mod_names, 5);
            std::vector<std::string> resources;
            collect_resources(collect_resources, elem, cur_scope, resources);
            if (!resources.empty()) {
                AnnotationInfo info;
                info.qualifier_type = 0;
                info.model_qualifier = code;
                info.resources = std::move(resources);
                info.qualifier = std::move(qname);
                result.push_back(std::move(info));
            }
            return;
        }
        for (const TiXmlElement* child = elem->FirstChildElement(); child != nullptr;
             child = child->NextSiblingElement()) {
            self(self, child, cur_scope);
        }
    };

    for (const TiXmlElement* annotation : children(item, "annotation")) {
        visit(visit, annotation, parent_scope);
    }
    return result;
}

std::pair<std::string, std::string> parse_resource_uri(std::string_view uri) {
    // 1. uniprot[:/]([A-Z0-9]+)
    if (auto m = match_prefix_sep_group(uri, "uniprot", is_alnum)) {
        return {"uniprot", std::move(*m)};
    }
    // 2. GO[:/](\d+)
    if (auto m = match_prefix_sep_group(uri, "GO", is_digit)) {
        return {"go", std::move(*m)};
    }
    // 3. CHEBI[:/](\d+)
    if (auto m = match_prefix_sep_group(uri, "CHEBI", is_digit)) {
        return {"chebi", std::move(*m)};
    }
    // 4. kegg\.(compound|reaction|pathway)[:/]([A-Za-z0-9]+) -> group(1)
    {
        std::size_t pos = 0;
        while ((pos = find_ci(uri, "kegg.", pos)) != std::string_view::npos) {
            std::size_t sub = pos + 5;
            std::string_view matched_sub;
            for (std::string_view kind : {"compound", "reaction", "pathway"}) {
                if (sub + kind.size() <= uri.size() &&
                    iequals(uri.substr(sub, kind.size()), kind)) {
                    matched_sub = uri.substr(sub, kind.size());
                    break;
                }
            }
            if (!matched_sub.empty()) {
                std::size_t sep = sub + matched_sub.size();
                if (sep < uri.size() && is_sep(uri[sep])) {
                    std::size_t id_start = sep + 1;
                    if (id_start < uri.size() && is_alnum(uri[id_start])) {
                        return {"kegg", std::string(matched_sub)};
                    }
                }
            }
            pos += 1;
        }
    }
    // 5. reactome[:/]([A-Z0-9_]+)
    if (auto m = match_prefix_sep_group(uri, "reactome", [](char c) {
            return is_alnum(c) || c == '_';
        })) {
        return {"reactome", std::move(*m)};
    }
    // 6. biomodels\.db[:/](BIOMD\d+)
    if (auto m = match_prefix_sep_group(uri, "biomodels.db", is_digit, "BIOMD")) {
        return {"biomodels", std::move(*m)};
    }
    // 7. pubmed[:/](\d+)
    if (auto m = match_prefix_sep_group(uri, "pubmed", is_digit)) {
        return {"pubmed", std::move(*m)};
    }
    // 8. doi[:/](10\.\d+/[^\s]+)
    if (auto m = match_doi(uri)) {
        return {"doi", std::move(*m)};
    }
    // 9. obo\.([A-Z]+)[:/]([A-Z0-9_:]+) -> group(1)
    {
        std::size_t pos = 0;
        while ((pos = find_ci(uri, "obo.", pos)) != std::string_view::npos) {
            std::size_t g1_start = pos + 4;
            std::size_t g1_end = g1_start;
            while (g1_end < uri.size() && is_alpha(uri[g1_end])) ++g1_end;
            if (g1_end > g1_start && g1_end < uri.size() && is_sep(uri[g1_end])) {
                std::size_t g2_start = g1_end + 1;
                if (g2_start < uri.size() &&
                    (is_alnum(uri[g2_start]) || uri[g2_start] == '_' || uri[g2_start] == ':')) {
                    return {"obo", std::string(uri.substr(g1_start, g1_end - g1_start))};
                }
            }
            pos += 1;
        }
    }
    // 10. taxonomy[:/](\d+)
    if (auto m = match_prefix_sep_group(uri, "taxonomy", is_digit)) {
        return {"ncbiTaxon", std::move(*m)};
    }
    // 11. ensembl[:/]([A-Z0-9]+)
    if (auto m = match_prefix_sep_group(uri, "ensembl", is_alnum)) {
        return {"ensembl", std::move(*m)};
    }
    // 12. interpro[:/](IPR\d+)
    if (auto m = match_prefix_sep_group(uri, "interpro", is_digit, "IPR")) {
        return {"interpro", std::move(*m)};
    }
    // 13. pfam[:/](PF\d+)
    if (auto m = match_prefix_sep_group(uri, "pfam", is_digit, "PF")) {
        return {"pfam", std::move(*m)};
    }
    // 14. ec-code[:/](\d+\.\d+\.\d+\.\d+)
    if (auto m = match_ec_code(uri)) {
        return {"ec", std::move(*m)};
    }

    // Fallback 1: identifiers.org/([^/]+)/([^/\s]+)
    {
        std::size_t pos = 0;
        while ((pos = find_ci(uri, "identifiers.org/", pos)) != std::string_view::npos) {
            std::size_t g1_start = pos + 16;
            std::size_t slash2 = uri.find('/', g1_start);
            if (slash2 != std::string_view::npos && slash2 > g1_start) {
                std::size_t g2_start = slash2 + 1;
                std::size_t g2_end = g2_start;
                while (g2_end < uri.size() && uri[g2_end] != '/' && !is_ws(uri[g2_end])) {
                    ++g2_end;
                }
                if (g2_end > g2_start) {
                    return {
                        std::string(uri.substr(g1_start, slash2 - g1_start)),
                        std::string(uri.substr(g2_start, g2_end - g2_start)),
                    };
                }
            }
            pos += 1;
        }
    }

    // Fallback 2: /([^/]+)/([^/\s]+)$
    {
        std::size_t last_slash = uri.rfind('/');
        if (last_slash != std::string_view::npos && last_slash > 0 &&
            last_slash + 1 < uri.size()) {
            bool valid_g2 = true;
            for (std::size_t k = last_slash + 1; k < uri.size(); ++k) {
                if (is_ws(uri[k])) {
                    valid_g2 = false;
                    break;
                }
            }
            if (valid_g2) {
                std::size_t prev_slash = uri.rfind('/', last_slash - 1);
                if (prev_slash != std::string_view::npos && prev_slash + 1 < last_slash) {
                    return {"unknown", std::string(uri.substr(last_slash + 1))};
                }
            }
        }
    }

    return {"unknown", std::string(uri)};
}

std::vector<std::string> extract_uniprot_ids(const std::vector<std::string>& resources) {
    std::vector<std::string> result;
    for (const auto& resource : resources) {
        if (auto m = match_prefix_sep_group(resource, "uniprot", is_alnum)) {
            result.push_back(std::move(*m));
        }
    }
    return result;
}

std::vector<std::string> extract_go_terms(const std::vector<std::string>& resources) {
    std::vector<std::string> result;
    for (const auto& resource : resources) {
        if (auto m = match_prefix_sep_group(resource, "GO", is_digit)) {
            result.push_back("GO:" + *m);
        }
    }
    return result;
}

std::vector<ParsedAnnotation> parse_species_annotations(const SBMLSpecies& species) {
    std::vector<ParsedAnnotation> result;
    const auto& bio_names = biological_qualifier_names();
    const auto& mod_names = model_qualifier_names();

    for (const auto& ann : species.annotations) {
        std::string qualifier_type;
        std::string qualifier;
        if (ann.qualifier_type == 1) {
            qualifier_type = "biological";
            if (ann.qualifier.has_value() && !ann.qualifier->empty()) {
                qualifier = *ann.qualifier;
            } else {
                int code = ann.biological_qualifier.value_or(13);
                auto it = bio_names.find(code);
                qualifier = (it != bio_names.end()) ? it->second : "BQB_UNKNOWN";
            }
        } else if (ann.qualifier_type == 0) {
            qualifier_type = "model";
            if (ann.qualifier.has_value() && !ann.qualifier->empty()) {
                qualifier = *ann.qualifier;
            } else {
                int code = ann.model_qualifier.value_or(5);
                auto it = mod_names.find(code);
                qualifier = (it != mod_names.end()) ? it->second : "BQM_UNKNOWN";
            }
        } else {
            qualifier_type = "unknown";
            if (ann.qualifier.has_value() && !ann.qualifier->empty()) {
                qualifier = *ann.qualifier;
            } else if (ann.biological_qualifier.has_value()) {
                auto it = bio_names.find(*ann.biological_qualifier);
                qualifier = (it != bio_names.end()) ? it->second : "BQB_UNKNOWN";
            } else if (ann.model_qualifier.has_value()) {
                auto it = mod_names.find(*ann.model_qualifier);
                qualifier = (it != mod_names.end()) ? it->second : "BQM_UNKNOWN";
            } else {
                qualifier = "UNKNOWN";
            }
        }

        for (const auto& resource : ann.resources) {
            auto [database, identifier] = parse_resource_uri(resource);
            result.push_back(ParsedAnnotation{
                species.id,
                species.name,
                qualifier_type,
                qualifier,
                {resource},
                std::move(database),
                std::move(identifier),
            });
        }
    }
    return result;
}

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_all_annotations(
    const SBMLModel& model) {
    OrderedMap<std::string, std::vector<ParsedAnnotation>> result;
    for (const auto& [species_id, species] : model.species) {
        auto annotations = parse_species_annotations(species);
        if (!annotations.empty()) {
            result.insert_or_assign(species_id, std::move(annotations));
        }
    }
    return result;
}

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_annotations_by_database(
    const SBMLModel& model, std::string_view database) {
    OrderedMap<std::string, std::vector<ParsedAnnotation>> result;
    std::string target = ascii_lower(database);
    for (const auto& [species_id, species] : model.species) {
        std::vector<ParsedAnnotation> filtered;
        for (auto& ann : parse_species_annotations(species)) {
            if (ascii_lower(ann.database) == target) {
                filtered.push_back(std::move(ann));
            }
        }
        if (!filtered.empty()) {
            result.insert_or_assign(species_id, std::move(filtered));
        }
    }
    return result;
}

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_annotations_by_qualifier(
    const SBMLModel& model,
    std::string_view qualifier_type,
    std::optional<std::string_view> qualifier) {
    OrderedMap<std::string, std::vector<ParsedAnnotation>> result;
    for (const auto& [species_id, species] : model.species) {
        std::vector<ParsedAnnotation> filtered;
        for (auto& ann : parse_species_annotations(species)) {
            if (ann.qualifier_type == qualifier_type &&
                (!qualifier.has_value() || ann.qualifier == *qualifier)) {
                filtered.push_back(std::move(ann));
            }
        }
        if (!filtered.empty()) {
            result.insert_or_assign(species_id, std::move(filtered));
        }
    }
    return result;
}

std::vector<std::string> get_annotations_by_qualifier_resources(
    const std::vector<AnnotationInfo>& annotations,
    int qualifier,
    bool is_biological) {
    std::vector<std::string> result;
    for (const auto& ann : annotations) {
        bool match_bio = is_biological && ann.qualifier_type == 1 &&
                         ann.biological_qualifier.has_value() &&
                         *ann.biological_qualifier == qualifier;
        bool match_mod = !is_biological && ann.qualifier_type == 0 &&
                         ann.model_qualifier.has_value() &&
                         *ann.model_qualifier == qualifier;
        if (match_bio || match_mod) {
            result.insert(result.end(), ann.resources.begin(), ann.resources.end());
        }
    }
    return result;
}

OrderedMap<std::string, std::vector<std::string>> find_equivalent_species(
    const SBMLModel& model) {
    OrderedMap<std::string, std::vector<std::string>> groups;
    for (const auto& [species_id, species] : model.species) {
        for (const auto& ann : parse_species_annotations(species)) {
            if (ann.qualifier != "BQB_IS" && ann.qualifier != "BQB_IS_VERSION_OF") {
                continue;
            }
            std::string key = ann.database + ":" + ann.identifier;
            auto& members = groups[key];
            if (std::find(members.begin(), members.end(), species_id) == members.end()) {
                members.push_back(species_id);
            }
        }
    }
    OrderedMap<std::string, std::vector<std::string>> out;
    for (const auto& [key, members] : groups) {
        if (members.size() > 1) {
            out.insert_or_assign(key, members);
        }
    }
    return out;
}

OrderedMap<std::string, std::string> get_canonical_species(
    const OrderedMap<std::string, std::vector<std::string>>& equivalence_map,
    const SBMLModel& model) {
    OrderedMap<std::string, std::string> result;
    for (const auto& [_, members] : equivalence_map) {
        if (members.empty()) continue;
        std::string canonical = *std::min_element(
            members.begin(), members.end(),
            [&](const std::string& a, const std::string& b) {
                std::string da = species_display_name(model, a);
                std::string db = species_display_name(model, b);
                if (da.size() != db.size()) return da.size() < db.size();
                return da < db;
            });
        for (const auto& sp_id : members) {
            if (sp_id != canonical) {
                result.insert_or_assign(sp_id, canonical);
            }
        }
    }
    return result;
}

OrderedMap<std::string, std::vector<std::string>> build_rdf_database(
    const SBMLModel& model, const std::vector<std::string>& filter_string) {
    OrderedMap<std::string, std::vector<std::string>> database;
    for (const auto& [species_id, species] : model.species) {
        for (const auto& ann : parse_species_annotations(species)) {
            if (ann.resources.empty()) continue;
            const std::string& resource = ann.resources[0];
            if (!filter_string.empty()) {
                bool match = false;
                for (const auto& f : filter_string) {
                    if (resource.find(f) != std::string::npos) {
                        match = true;
                        break;
                    }
                }
                if (!match) continue;
            }
            auto& members = database[resource];
            if (std::find(members.begin(), members.end(), species_id) == members.end()) {
                members.push_back(species_id);
            }
        }
    }
    for (auto& [_, members] : database) {
        std::stable_sort(members.begin(), members.end(),
                         [&](const std::string& a, const std::string& b) {
                             return species_display_name(model, a).size() <
                                    species_display_name(model, b).size();
                         });
    }
    return database;
}

std::vector<std::string> get_equivalence(
    std::string_view species_id,
    const OrderedMap<std::string, std::vector<std::string>>& rdf_database) {
    for (const auto& [_, members] : rdf_database) {
        auto it = std::find(members.begin(), members.end(), species_id);
        if (it == members.end()) continue;
        if (it == members.begin()) return {};
        return {members.front()};
    }
    return {};
}

AnnotationStats compute_annotation_stats(const SBMLModel& model) {
    AnnotationStats stats;
    stats.total_species = static_cast<int>(model.species.size());
    for (const auto& [_, species] : model.species) {
        auto annotations = parse_species_annotations(species);
        if (annotations.empty()) continue;
        ++stats.annotated_species;
        stats.annotation_count += static_cast<int>(annotations.size());
        for (const auto& ann : annotations) {
            stats.database_distribution[ann.database] += 1;
            stats.qualifier_distribution[ann.qualifier] += 1;
        }
    }
    stats.coverage_percent =
        (stats.total_species > 0)
            ? (static_cast<double>(stats.annotated_species) /
               static_cast<double>(stats.total_species) * 100.0)
            : 0.0;
    return stats;
}

OrderedMap<std::string, std::vector<std::string>> extract_uniprot_accessions(
    const SBMLModel& model) {
    OrderedMap<std::string, std::vector<std::string>> result;
    for (const auto& [species_id, species] : model.species) {
        std::vector<std::string> ids;
        for (const auto& ann : parse_species_annotations(species)) {
            if (ann.database == "uniprot") {
                ids.push_back(ann.identifier);
            }
        }
        if (!ids.empty()) {
            result.insert_or_assign(species_id, std::move(ids));
        }
    }
    return result;
}

std::string annotations_to_yaml(
    const SBMLModel& model,
    const OrderedMap<std::string, std::vector<ParsedAnnotation>>& annotation_map) {
    std::string out;
    bool first_line = true;
    auto push_line = [&](std::string_view line) {
        if (!first_line) out.push_back('\n');
        first_line = false;
        out.append(line);
    };
    for (const auto& [species_id, annotations] : annotation_map) {
        std::string name = species_display_name(model, species_id);
        push_line(species_id + ":");
        push_line("  name: " + name);
        push_line("  annotations:");
        for (const auto& ann : annotations) {
            std::string resource = ann.resources.empty() ? "" : ann.resources[0];
            push_line("    - qualifier: " + ann.qualifier);
            push_line("      database: " + ann.database);
            push_line("      identifier: " + ann.identifier);
            push_line("      uri: " + resource);
        }
    }
    return out;
}

std::string annotations_to_json(
    const SBMLModel& model,
    const OrderedMap<std::string, std::vector<ParsedAnnotation>>& annotation_map) {
    std::string out = "{\n";
    bool first_sp = true;
    for (const auto& [species_id, annotations] : annotation_map) {
        if (!first_sp) out += ",\n";
        first_sp = false;
        std::string name = species_display_name(model, species_id);
        out += "  " + json_escape(species_id) + ": {\n";
        out += "    \"name\": " + json_escape(name) + ",\n";
        out += "    \"annotations\": [";
        if (!annotations.empty()) {
            out.push_back('\n');
            for (std::size_t i = 0; i < annotations.size(); ++i) {
                if (i > 0) out += ",\n";
                const auto& ann = annotations[i];
                std::string resource = ann.resources.empty() ? "" : ann.resources[0];
                out += "      {\n";
                out += "        \"qualifier\": " + json_escape(ann.qualifier) + ",\n";
                out += "        \"database\": " + json_escape(ann.database) + ",\n";
                out += "        \"identifier\": " + json_escape(ann.identifier) + ",\n";
                out += "        \"uri\": " + json_escape(resource) + "\n";
                out += "      }";
            }
            out += "\n    ]";
        } else {
            out.push_back(']');
        }
        out += "\n  }";
    }
    if (!first_sp) out.push_back('\n');
    out.push_back('}');
    return out;
}

} // namespace bng::atomizer
