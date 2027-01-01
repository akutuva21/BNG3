#pragma once

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bng::atomizer {

namespace detail {

template <typename T>
struct KeyHash {
    std::size_t operator()(const T& v) const noexcept {
        return std::hash<T>{}(v);
    }
};

template <typename A, typename B>
struct KeyHash<std::pair<A, B>> {
    std::size_t operator()(const std::pair<A, B>& p) const noexcept {
        std::size_t h1 = KeyHash<A>{}(p.first);
        std::size_t h2 = KeyHash<B>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

template <typename A, typename B, typename C>
struct KeyHash<std::tuple<A, B, C>> {
    std::size_t operator()(const std::tuple<A, B, C>& t) const noexcept {
        std::size_t h1 = KeyHash<A>{}(std::get<0>(t));
        std::size_t h2 = KeyHash<B>{}(std::get<1>(t));
        std::size_t h3 = KeyHash<C>{}(std::get<2>(t));
        std::size_t h = h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        return h ^ (h3 + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
    }
};

} // namespace detail

/**
 * Insertion-ordered associative container matching Python's OrderedDict.
 */
template <typename K, typename V, typename Hash = detail::KeyHash<K>>
class OrderedMap {
public:
    using Entry = std::pair<K, V>;
    using Container = std::vector<Entry>;
    using iterator = typename Container::iterator;
    using const_iterator = typename Container::const_iterator;

    OrderedMap() = default;
    OrderedMap(std::initializer_list<Entry> init) {
        reserve(init.size());
        for (const auto& kv : init) {
            insert_or_assign(kv.first, kv.second);
        }
    }

    bool empty() const noexcept { return entries_.empty(); }
    std::size_t size() const noexcept { return entries_.size(); }
    void reserve(std::size_t n) {
        entries_.reserve(n);
        index_.reserve(n);
    }
    void clear() noexcept {
        entries_.clear();
        index_.clear();
    }

    bool contains(const K& key) const {
        return index_.find(key) != index_.end();
    }

    iterator find(const K& key) {
        auto it = index_.find(key);
        if (it == index_.end()) return entries_.end();
        return entries_.begin() + static_cast<std::ptrdiff_t>(it->second);
    }

    const_iterator find(const K& key) const {
        auto it = index_.find(key);
        if (it == index_.end()) return entries_.end();
        return entries_.begin() + static_cast<std::ptrdiff_t>(it->second);
    }

    V& operator[](const K& key) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            return entries_[it->second].second;
        }
        std::size_t idx = entries_.size();
        entries_.emplace_back(key, V{});
        index_.emplace(entries_.back().first, idx);
        return entries_.back().second;
    }

    V& at(const K& key) {
        auto it = index_.find(key);
        if (it == index_.end()) {
            throw std::out_of_range("OrderedMap::at: key not found");
        }
        return entries_[it->second].second;
    }

    const V& at(const K& key) const {
        auto it = index_.find(key);
        if (it == index_.end()) {
            throw std::out_of_range("OrderedMap::at: key not found");
        }
        return entries_[it->second].second;
    }

    template <typename Val>
    std::pair<iterator, bool> insert_or_assign(const K& key, Val&& val) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            entries_[it->second].second = std::forward<Val>(val);
            return {entries_.begin() + static_cast<std::ptrdiff_t>(it->second), false};
        }
        std::size_t idx = entries_.size();
        entries_.emplace_back(key, std::forward<Val>(val));
        index_.emplace(entries_.back().first, idx);
        return {entries_.begin() + static_cast<std::ptrdiff_t>(idx), true};
    }

    template <typename... Args>
    std::pair<iterator, bool> emplace(const K& key, Args&&... args) {
        auto it = index_.find(key);
        if (it != index_.end()) {
            return {entries_.begin() + static_cast<std::ptrdiff_t>(it->second), false};
        }
        std::size_t idx = entries_.size();
        entries_.emplace_back(std::piecewise_construct,
                              std::forward_as_tuple(key),
                              std::forward_as_tuple(std::forward<Args>(args)...));
        index_.emplace(entries_.back().first, idx);
        return {entries_.begin() + static_cast<std::ptrdiff_t>(idx), true};
    }

    bool erase(const K& key) {
        auto it = index_.find(key);
        if (it == index_.end()) return false;
        std::size_t idx = it->second;
        index_.erase(it);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(idx));
        for (std::size_t i = idx; i < entries_.size(); ++i) {
            index_[entries_[i].first] = i;
        }
        return true;
    }

    std::vector<K> keys() const {
        std::vector<K> out;
        out.reserve(entries_.size());
        for (const auto& kv : entries_) {
            out.push_back(kv.first);
        }
        return out;
    }

    iterator begin() noexcept { return entries_.begin(); }
    iterator end() noexcept { return entries_.end(); }
    const_iterator begin() const noexcept { return entries_.begin(); }
    const_iterator end() const noexcept { return entries_.end(); }
    const_iterator cbegin() const noexcept { return entries_.cbegin(); }
    const_iterator cend() const noexcept { return entries_.cend(); }

    const Container& entries() const noexcept { return entries_; }

    bool operator==(const OrderedMap& other) const {
        return entries_ == other.entries_;
    }

private:
    Container entries_;
    std::unordered_map<K, std::size_t, Hash> index_;
};

struct AnnotationInfo {
    int qualifier_type = -1;
    std::optional<int> biological_qualifier;
    std::optional<int> model_qualifier;
    std::vector<std::string> resources;
    std::optional<std::string> qualifier;
};

struct SBMLCompartment {
    std::string id;
    std::string name;
    double spatial_dimensions = 3.0;
    double size = 1.0;
    std::string units;
    bool constant = true;
    std::optional<std::string> outside;
    std::optional<std::string> compartment_type;
    bool is_type = false;
    bool size_set = false;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLParameter {
    std::string id;
    std::string name;
    double value = 0.0;
    std::string units;
    bool constant = true;
    bool value_set = false;
    std::string scope = "global";
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLSpecies {
    std::string id;
    std::string name;
    std::string compartment;
    double initial_concentration = 0.0;
    double initial_amount = 0.0;
    std::string substance_units;
    bool has_only_substance_units = false;
    bool boundary_condition = false;
    bool constant = false;
    std::vector<AnnotationInfo> annotations;
    std::optional<bool> initial_amount_set;
    std::optional<bool> initial_concentration_set;
    std::optional<std::string> sbo_term;
    std::optional<std::string> conversion_factor;
    std::optional<double> charge;
    std::optional<std::string> species_type;
    std::optional<std::string> metaid;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLMultiComponentMap {
    std::string reactant;
    std::string reactant_component;
    std::string product_component;
    std::optional<std::string> id;
    std::string name;
};

struct SBMLSpeciesReference {
    std::string species;
    double stoichiometry = 1.0;
    bool constant = true;
    std::optional<std::string> id;
    bool stoichiometry_set = false;
    bool variable_stoichiometry = false;
    std::string stoichiometry_math;
    std::optional<std::string> compartment_reference;
    std::vector<SBMLMultiComponentMap> multi_component_maps;
};

struct SBMLModifierSpeciesReference {
    std::string species;
};

struct SBMLKineticLaw {
    std::string math;
    std::string math_ml;
    std::vector<SBMLParameter> local_parameters;
};

struct SBMLReaction {
    std::string id;
    std::string name;
    bool reversible = false;
    bool fast = false;
    std::vector<SBMLSpeciesReference> reactants;
    std::vector<SBMLSpeciesReference> products;
    std::vector<std::string> modifiers;
    std::optional<SBMLKineticLaw> kinetic_law;
    std::optional<std::string> compartment;
    std::optional<std::string> conversion_factor;
    bool multi_intra_species = false;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLRule {
    std::string type;
    std::optional<std::string> variable;
    std::string math;
    bool math_from_empty_boolean = false;
    bool amount_units_rate = false;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLFunctionDefinition {
    std::string id;
    std::string name;
    std::string math;
    std::vector<std::string> arguments;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLEventAssignment {
    std::string variable;
    std::string math;

    bool operator==(const SBMLEventAssignment& other) const = default;
};

struct SBMLEvent {
    std::string id;
    std::string name;
    std::string trigger;
    std::optional<std::string> delay;
    bool use_values_from_trigger_time = true;
    std::vector<SBMLEventAssignment> assignments;
    std::optional<bool> trigger_initial_value;
    std::optional<bool> trigger_persistent;
    std::optional<std::string> priority;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLInitialAssignment {
    std::string symbol;
    std::string math;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
};

struct SBMLUnit {
    std::string kind;
    int scale = 0;
    double exponent = 1.0;
    double multiplier = 1.0;
};

struct SBMLUnitDefinition {
    std::string id;
    std::vector<SBMLUnit> units;
};

struct SBMLImportWarning {
    std::string category = "import";
    std::string message;
    int count = 1;
    std::string severity = "info";
};

struct SBMLModel {
    std::string id;
    std::string name;
    OrderedMap<std::string, SBMLCompartment> compartments;
    OrderedMap<std::string, SBMLSpecies> species;
    OrderedMap<std::string, SBMLParameter> parameters;
    OrderedMap<std::string, SBMLReaction> reactions;
    std::vector<SBMLRule> rules;
    OrderedMap<std::string, SBMLFunctionDefinition> function_definitions;
    std::vector<SBMLEvent> events;
    std::vector<SBMLInitialAssignment> initial_assignments;
    OrderedMap<std::string, std::vector<std::string>> species_by_compartment;
    OrderedMap<std::string, std::vector<SBMLUnit>> unit_definitions;
    std::optional<int> level;
    std::optional<int> version;
    std::string substance_units;
    std::string time_units;
    std::string volume_units;
    std::string area_units;
    std::string length_units;
    std::string extent_units;
    std::optional<std::string> conversion_factor;
    int constraint_count = 0;
    std::optional<std::string> metaid;
    std::optional<std::string> sbo_term;
    std::string notes_xml;
    std::string annotation_xml;
    std::string source_metadata_payload;
    std::string package_metadata_json;
    OrderedMap<std::string, std::string> declared_packages;
    OrderedMap<std::string, bool> package_required;
    OrderedMap<std::string, int> package_counts;

    // SBML L3 Multi reconstruction fields (populated in Stage 5)
    std::vector<std::string> multi_molecule_types;
    std::vector<std::string> multi_complex_patterns;
    std::vector<std::string> multi_seed_patterns;
    OrderedMap<std::string, std::string> multi_species_patterns;
    OrderedMap<std::string, std::vector<std::string>> multi_species_pattern_variants;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> multi_species_component_positions;
    OrderedMap<std::string, std::vector<std::vector<std::pair<int, int>>>> multi_species_variant_component_positions;
    OrderedMap<std::string, std::vector<std::pair<int, int>>> multi_species_explicit_binding_positions;
    OrderedMap<std::string, OrderedMap<std::pair<int, std::string>, std::set<std::string>>> multi_species_allowed_feature_states;
    std::set<std::string> multi_abstract_species_ids;
    OrderedMap<std::string, std::string> multi_type_patterns;
    OrderedMap<std::string, std::string> multi_component_aliases_json;
    OrderedMap<std::string, std::string> multi_reaction_mappings_json;
    OrderedMap<std::string, OrderedMap<std::string, std::string>> multi_compartment_references;
    OrderedMap<std::string, OrderedMap<std::string, std::string>> multi_binding_site_placements;
    OrderedMap<std::string, std::string> multi_numeric_values;
    OrderedMap<std::pair<std::string, std::string>, std::pair<std::string, std::string>> multi_species_ref_observables;
    OrderedMap<std::pair<std::string, std::string>, std::string> multi_feature_count_specs_json;
    OrderedMap<std::string, std::vector<std::string>> multi_anchor_links;
    bool multi_executable = false;

    OrderedMap<std::string, std::string> reaction_rate_functions;
    OrderedMap<std::string, std::pair<double, double>> event_affine_source_trajectory;
    std::vector<std::pair<std::string, std::string>> fast_equilibrium_rules;
    std::vector<SBMLImportWarning> import_warnings;

    bool has_lossy_warnings() const;
};

struct ReactionPattern {
    std::string type;
    std::vector<std::string> reactants;
    std::vector<std::string> products;
    std::vector<std::string> modifiers;
    std::optional<std::string> catalyst;
};

struct StructuralInferenceAlternative {
    std::string reaction_id;
    std::string partner;
    std::string classification;
    std::string reason;
    std::string pattern;
    double score = 0.0;
    std::string raw_json;
};

struct StructuralInference {
    std::string species_id;
    std::string name;
    std::vector<std::string> molecules;
    std::vector<std::string> sites;
    std::vector<std::pair<std::string, std::string>> bonds;
    OrderedMap<std::string, std::string> states;
    std::string confidence = "elemental";
    std::string reason;
    std::vector<StructuralInferenceAlternative> alternatives;
    bool is_elemental = true;
};

struct SCTEntry {
    std::string structure;
    std::vector<std::string> components;
    std::string sbml_id;
    bool is_elemental = true;
    OrderedMap<std::string, std::string> modifications;
    int weight = 0;
    std::vector<std::pair<std::string, std::string>> bonds;
    std::optional<StructuralInference> inference;
};

struct SpeciesCompositionTable {
    OrderedMap<std::string, SCTEntry> entries;
    OrderedMap<std::string, std::set<std::string>> dependencies;
    OrderedMap<std::string, std::set<std::string>> reverse_dependencies;
    std::vector<std::string> sorted_species;
    std::vector<std::pair<std::string, int>> weights;
    OrderedMap<std::string, StructuralInference> inferences;
};

struct SeedSpeciesEntry {
    std::string species;
    std::string concentration;
    std::string compartment;
    std::string sbml_id;
};

struct StructuralInferenceSpeciesReport {
    std::string species;
    std::string name;
    std::vector<std::string> molecules;
    std::vector<std::string> sites;
    std::vector<std::pair<std::string, std::string>> bonds;
    OrderedMap<std::string, std::string> states;
    std::string confidence = "elemental";
    std::string reason;
    std::vector<StructuralInferenceAlternative> alternatives;
};

struct StructuralInferenceSummary {
    int species_total = 0;
    int structural_species = 0;
    int elemental_species = 0;
    OrderedMap<std::string, int> confidence;
    std::vector<std::string> uncertain_species;
};

struct StructuralInferenceReport {
    OrderedMap<std::string, StructuralInferenceSpeciesReport> species;
    StructuralInferenceSummary summary;
};

struct NamingConventions {
    std::vector<std::string> modification_list;
    std::vector<std::string> reaction_site;
    std::vector<std::string> reaction_state;
    std::vector<std::map<std::string, int>> definitions;
    std::vector<std::pair<std::vector<std::string>, std::string>> patterns;
};

struct ArchiveMetadata {
    std::string member;
    std::vector<std::string> candidates;
    std::optional<std::string> manifest_member;
    std::vector<std::map<std::string, std::string>> manifest_entries;
    std::vector<std::string> warnings;
};

struct AtomizerOptions {
    bool use_id = false;
    bool annotation = false;
    bool atomize = false;
    NamingConventions naming_conventions;
    const NamingConventions* shared_naming_conventions = nullptr;
    bool quiet_mode = false;
    std::string log_level = "WARNING";
    std::string actions;
    double t_end = 10.0;
    std::size_t n_steps = 100;
    bool replace_loc_params = true;
    bool native_dae_runtime = false;
    std::optional<std::string> source_path;
    bool allow_lossy = false;
    bool bng2_dialect = false;
    bool populate_result_metadata = true;
};

struct ParseOptions {
    std::optional<std::string> source_path;
    bool native_dae_runtime = false;
    bool extract_metadata = true;
};

struct AtomizeSpeciesOptions {
    bool use_id = false;
    bool use_annotations = false;
    bool atomize = false;
    NamingConventions naming_conventions;
};

struct AtomizedSpeciesOutput {
    std::vector<std::string> molecule_types;
    std::vector<SeedSpeciesEntry> seed_species;
    SpeciesCompositionTable sct;
    StructuralInferenceReport structural_inference;
};

struct RulifyOutput {
    std::vector<std::string> rules;
    std::vector<std::string> collapsed_rules;
    std::size_t input_count = 0;
    std::size_t output_count = 0;
};

struct AtomizerResult {
    bool success = false;
    std::string bngl;
    std::string error;
    std::vector<std::pair<std::string, std::string>> observable_map;
    std::vector<std::pair<std::string, std::string>> reaction_rate_functions;
    std::vector<SBMLImportWarning> import_warnings;
    std::vector<std::string> log;
    std::vector<std::string> unsupported_packages;
    bool has_lossy_warnings = false;
    bool requires_ida = false;
    std::vector<std::pair<std::string, std::string>> algebraic_rules;
    std::vector<std::pair<std::string, std::string>> fast_equilibrium_rules;
    std::string source_metadata_payload;
    std::string package_metadata_json;
    std::optional<SBMLModel> model;
    std::optional<SpeciesCompositionTable> sct;
    std::optional<StructuralInferenceReport> structural_inference;
    std::optional<ArchiveMetadata> archive_metadata;
};

const std::set<std::string>& bngl_lexer_keywords();
bool is_bngl_lexer_keyword(std::string_view token);
std::string standardize_name(std::string_view value);
bool is_ghost_empty_set(std::string_view species_id, const SBMLModel* model = nullptr);
const NamingConventions& default_naming_conventions_ref();
NamingConventions default_naming_conventions();
AtomizerOptions default_atomizer_options();
AtomizeSpeciesOptions default_atomize_species_options();

// JSON serialization helpers matching parse_sbml_ir() schema
std::string json_escape(std::string_view value);
std::string to_json(const SBMLImportWarning& warning);
std::string to_json(const SBMLModel& model);
std::string to_json(const SpeciesCompositionTable& sct);
std::string to_json(const StructuralInferenceReport& report);
std::string to_json(const ArchiveMetadata& metadata);
std::string to_json(const AtomizerResult& result);

} // namespace bng::atomizer
