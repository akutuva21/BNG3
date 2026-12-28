#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "atomizer/ir.hpp"

class TiXmlElement;

namespace bng::atomizer {

struct ParsedAnnotation {
    std::string species_id;
    std::string species_name;
    std::string qualifier_type;
    std::string qualifier;
    std::vector<std::string> resources;
    std::string database;
    std::string identifier;

    bool operator==(const ParsedAnnotation& other) const = default;
};

struct AnnotationStats {
    int total_species = 0;
    int annotated_species = 0;
    int annotation_count = 0;
    std::map<std::string, int> database_distribution;
    std::map<std::string, int> qualifier_distribution;
    double coverage_percent = 0.0;
};

const std::map<int, std::string>& biological_qualifier_names();
const std::map<int, std::string>& model_qualifier_names();

// Parse MIRIAM/RDF CVTerms inside `<annotation>` children of an SBML element.
std::vector<AnnotationInfo> parse_xml_annotations(const TiXmlElement* item);

// Return (database, identifier) using reference parser precedence.
std::pair<std::string, std::string> parse_resource_uri(std::string_view uri);

// Extract UniProt / GO identifiers from raw resource URIs.
std::vector<std::string> extract_uniprot_ids(const std::vector<std::string>& resources);
std::vector<std::string> extract_go_terms(const std::vector<std::string>& resources);

std::vector<ParsedAnnotation> parse_species_annotations(const SBMLSpecies& species);

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_all_annotations(
    const SBMLModel& model);

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_annotations_by_database(
    const SBMLModel& model, std::string_view database);

OrderedMap<std::string, std::vector<ParsedAnnotation>> get_annotations_by_qualifier(
    const SBMLModel& model,
    std::string_view qualifier_type,
    std::optional<std::string_view> qualifier = std::nullopt);

std::vector<std::string> get_annotations_by_qualifier_resources(
    const std::vector<AnnotationInfo>& annotations,
    int qualifier,
    bool is_biological = true);

// Group species sharing BQB_IS or BQB_IS_VERSION_OF resources (size > 1).
OrderedMap<std::string, std::vector<std::string>> find_equivalent_species(
    const SBMLModel& model);

// Map non-canonical members to shortest-name species in each equivalence group.
OrderedMap<std::string, std::string> get_canonical_species(
    const OrderedMap<std::string, std::vector<std::string>>& equivalence_map,
    const SBMLModel& model);

// Group species by raw RDF resource, sorted by display-name length.
OrderedMap<std::string, std::vector<std::string>> build_rdf_database(
    const SBMLModel& model, const std::vector<std::string>& filter_string = {});

std::vector<std::string> get_equivalence(
    std::string_view species_id,
    const OrderedMap<std::string, std::vector<std::string>>& rdf_database);

AnnotationStats compute_annotation_stats(const SBMLModel& model);

OrderedMap<std::string, std::vector<std::string>> extract_uniprot_accessions(
    const SBMLModel& model);

std::string annotations_to_yaml(
    const SBMLModel& model,
    const OrderedMap<std::string, std::vector<ParsedAnnotation>>& annotation_map);

std::string annotations_to_json(
    const SBMLModel& model,
    const OrderedMap<std::string, std::vector<ParsedAnnotation>>& annotation_map);

} // namespace bng::atomizer
