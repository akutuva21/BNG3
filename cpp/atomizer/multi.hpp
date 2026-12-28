#pragma once

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "atomizer/ir.hpp"

class TiXmlElement;

namespace bng::atomizer {

inline constexpr std::string_view MULTI_V1_NAMESPACE =
    "http://www.sbml.org/sbml/level3/version1/multi/version1";

struct MultiComplexPattern {
    std::string type_id;
    std::string pattern;

    bool operator==(const MultiComplexPattern& other) const = default;
};

struct MultiComponentAliasLocation {
    std::string kind; // "molecule", "molecule_group", "component", "component_group"
    int mol_index = -1;
    std::vector<int> mol_group;
    int comp_index = -1;
    std::vector<int> comp_group;

    bool operator==(const MultiComponentAliasLocation& other) const = default;
};

struct MultiBindingSitePlacement {
    std::string reference;
    std::string compartment;

    bool operator==(const MultiBindingSitePlacement& other) const = default;
};

struct MultiFeatureCountSpec {
    std::string feature_id;
    std::string component;
    int occur = 1;
    int max_occur = 1;
    std::vector<std::string> values;
    std::string species;
    std::optional<int> fixed_count;
    std::vector<int> variant_counts;

    bool operator==(const MultiFeatureCountSpec& other) const = default;
};

struct MultiParseResult {
    bool present = false;
    bool deep = false;
    std::vector<std::string> bngl_molecule_types;
    std::vector<MultiComplexPattern> complex_patterns;
    std::vector<std::pair<std::string, std::string>> seed_patterns;
    OrderedMap<std::string, std::string> species_patterns;
    OrderedMap<std::string, std::vector<std::string>> species_pattern_variants;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> species_component_positions;
    OrderedMap<std::string, std::vector<std::vector<std::pair<int, int>>>> species_variant_component_positions;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> species_explicit_binding_positions;
    OrderedMap<std::string, OrderedMap<std::pair<int, std::string>, std::set<std::string>>> species_allowed_feature_states;
    std::set<std::string> abstract_species_ids;
    OrderedMap<std::string, std::string> type_patterns;
    OrderedMap<std::string, OrderedMap<std::string, std::vector<MultiComponentAliasLocation>>> component_aliases;
    OrderedMap<std::string, OrderedMap<std::string, std::vector<SBMLMultiComponentMap>>> reaction_product_maps;
    OrderedMap<std::string, OrderedMap<std::string, std::string>> compartment_references;
    OrderedMap<std::string, OrderedMap<std::string, MultiBindingSitePlacement>> binding_site_placements;
    OrderedMap<std::string, std::string> numeric_values;
    OrderedMap<std::pair<std::string, std::string>, std::pair<std::string, std::string>> species_ref_observables;
    OrderedMap<std::tuple<std::string, std::string, std::string>, MultiFeatureCountSpec> feature_count_specs;
    OrderedMap<std::string, std::vector<std::string>> anchor_links;
    bool executable = false;
    std::vector<SBMLImportWarning> warnings;

    OrderedMap<std::string, std::string> component_aliases_json() const;
    OrderedMap<std::string, std::string> reaction_mappings_json() const;
    OrderedMap<std::pair<std::string, std::string>, std::string> feature_count_specs_json() const;
    OrderedMap<std::string, OrderedMap<std::string, std::string>> binding_site_placements_json() const;
};

bool has_multi_constructs(const TiXmlElement* root);
bool has_multi_constructs(std::string_view sbml_xml);

MultiParseResult parse_multi_package(const TiXmlElement* root,
                                     std::string_view source_xml = {});
MultiParseResult parse_multi_package(std::string_view sbml_xml);

void apply_multi_parse_result(SBMLModel& model,
                              const MultiParseResult& multi,
                              bool apply_early_rate_metadata_only = false);

} // namespace bng::atomizer
