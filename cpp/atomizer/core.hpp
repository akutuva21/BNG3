#pragma once

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "atomizer/ir.hpp"
#include "atomizer/structures.hpp"

namespace bng::atomizer {

struct EditDistanceMatrixResult {
    std::vector<std::vector<int>> matrix;
    std::vector<std::pair<std::string, std::string>> pairs;
    std::vector<std::vector<std::string>> differences;
};

struct ModificationInference {
    std::optional<std::string> base;
    std::optional<std::string> modification;
    double confidence = 0.0;
};

struct NamingAnalysisResult {
    OrderedMap<std::string, std::vector<std::pair<std::string, std::string>>> pair_classification;
    std::vector<std::string> keys;
    std::vector<std::pair<std::vector<std::string>, std::string>> patterns;
};

struct ReactionAnalysisResult {
    OrderedMap<std::string, std::vector<std::string>> binding_reactions;
    OrderedMap<std::string, std::string> modification_reactions;
    OrderedMap<std::string, std::set<std::string>> dependencies;
    OrderedMap<std::string, ReactionPattern> patterns;
};

struct TopologyModificationInfo {
    std::string reactant;
    std::optional<std::string> sbo;
    std::string reaction;
};

struct StructuralTopologyResult {
    OrderedMap<std::string, std::vector<std::string>> complexes;
    OrderedMap<std::string, TopologyModificationInfo> modifications;
    OrderedMap<std::string, std::vector<std::string>> unbindings;
    OrderedMap<std::string, std::string> rejected;
};

struct CoreSCTEntry {
    Species structure;
    std::vector<std::string> components;
    std::string sbml_id;
    bool is_elemental = true;
    OrderedMap<std::string, std::string> modifications;
    int weight = 0;
    std::vector<std::pair<std::string, std::string>> bonds;
    std::optional<StructuralInference> inference;
};

struct CoreSCT {
    OrderedMap<std::string, CoreSCTEntry> entries;
    OrderedMap<std::string, std::set<std::string>> dependencies;
    OrderedMap<std::string, std::set<std::string>> reverse_dependencies;
    std::vector<std::string> sorted_species;
    std::vector<std::pair<std::string, int>> weights;
    OrderedMap<std::string, StructuralInference> inferences;
};

struct CoreSeedSpeciesEntry {
    Species species;
    std::string concentration;
    std::string compartment;
    std::string sbml_id;
};

// SBO & naming modification vocabularies
const OrderedMap<std::string, std::string>& sbo_additive_modifications();
const OrderedMap<std::string, std::string>& sbo_removal_modifications();
const OrderedMap<std::string, std::pair<std::string, std::string>>& modification_sites();

// String distance / naming heuristic helpers
int levenshtein(std::string_view left, std::string_view right);
double similarity(std::string_view left, std::string_view right);
void add_to_dependency_graph(
    OrderedMap<std::string, std::vector<std::string>>& dependency_graph,
    std::string_view label,
    const std::vector<std::string>& values);
void add_to_dependency_graph(
    OrderedMap<std::string, std::vector<std::string>>& dependency_graph,
    std::string_view label,
    std::string_view value);
std::string longest_common_substring(std::string_view left, std::string_view right);
std::string find_longest_substring(std::string_view left, std::string_view right);
std::vector<std::string> get_differences(std::string_view shorter, std::string_view longer);

EditDistanceMatrixResult define_edit_distance_matrix(
    const std::vector<std::string>& species_names,
    int similarity_threshold = 4);

NamingAnalysisResult analyze_naming_conventions(
    const std::vector<std::string>& species_names,
    const NamingConventions* patterns = nullptr,
    int similarity_threshold = 4);

std::optional<std::string> normalize_sbo_term(std::string_view value);
std::optional<std::pair<std::string, std::string>> sbo_modification(std::string_view sbo_term);

ModificationInference infer_modification(
    std::string_view species_name,
    const std::vector<std::string>& base_species,
    const NamingConventions* patterns = nullptr);

ReactionPattern classify_reaction(
    const SBMLReaction& reaction,
    const SBMLModel* model = nullptr);

ReactionAnalysisResult analyze_reactions(const SBMLModel& model);
StructuralTopologyResult analyze_structural_topology(const SBMLModel& model);

std::vector<std::string> topological_sort(
    const std::vector<std::string>& species_ids,
    const OrderedMap<std::string, std::set<std::string>>& dependencies,
    std::vector<std::string>* cycle_warnings = nullptr);

OrderedMap<std::string, int> compute_weights(
    const std::vector<std::string>& species_ids,
    const OrderedMap<std::string, std::set<std::string>>& dependencies);

CoreSCT build_species_composition_table(
    const SBMLModel& model,
    bool use_id = false,
    bool use_annotations = true,
    bool atomize = false,
    const NamingConventions* naming_conventions = nullptr,
    std::vector<SBMLImportWarning>* warnings_out = nullptr);

std::vector<Molecule> get_molecule_types(
    const CoreSCT& sct,
    const std::vector<std::string>* explicit_patterns = nullptr);

void reconcile_sct(
    CoreSCT& sct,
    const std::vector<Molecule>& molecule_types,
    bool preserve_partial = false);

int disambiguate_colliding_species(
    CoreSCT& sct,
    const SBMLModel& model,
    bool atomize = false);

StructuralInferenceReport structural_report(const CoreSCT& sct);

std::vector<CoreSeedSpeciesEntry> get_seed_species(
    const CoreSCT& sct,
    const SBMLModel& model);

// Convert internal Species-backed SCT/Seeds to IR string-backed structs
SpeciesCompositionTable to_ir_sct(const CoreSCT& sct);
std::vector<SeedSpeciesEntry> to_ir_seed_species(
    const std::vector<CoreSeedSpeciesEntry>& seeds);

// Stage 2 end-to-end species-table atomization from an already parsed SBMLModel
AtomizedSpeciesOutput atomize_species_table(
    const SBMLModel& model,
    const AtomizeSpeciesOptions& options = {},
    std::vector<SBMLImportWarning>* warnings_out = nullptr);

} // namespace bng::atomizer
