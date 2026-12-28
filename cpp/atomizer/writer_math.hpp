#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomizer/ir.hpp"
#include "atomizer/math_expr.hpp"
#include "atomizer/rate_rule_constants.hpp"
#include "atomizer/structures.hpp"
#include "atomizer/units.hpp"

namespace bng::atomizer {

struct BNGLGenerationResult {
    std::string bngl;
    OrderedMap<std::string, std::string> observable_map;
    std::vector<std::string> warnings;

    bool operator==(const BNGLGenerationResult& other) const = default;
};

struct ProcessedRate {
    std::string rate_string;
    bool force_irreversible = false;
    bool is_split_rxn = false;
    bool is_total_rate = false;
    bool forward_is_total_rate = false;
    bool reverse_is_total_rate = false;

    bool operator==(const ProcessedRate& other) const = default;
};

struct ReversibleRateSplit {
    bool success = false;
    std::string forward_rate;
    std::string reverse_rate;

    bool operator==(const ReversibleRateSplit& other) const = default;
};

struct BnglFunctionContext {
    std::string function_title;
    std::vector<std::string> reactants;
    std::vector<std::string> compartments;
    std::vector<std::string> parameter_names;
    OrderedMap<std::string, std::string> reaction_dict;
    std::set<std::string> assignment_rule_variables;
    std::set<std::string> observable_converted_rules;
    std::set<std::string> species_with_conc_functions;
    OrderedMap<std::string, std::string> sbml_to_bngl_id;
    std::set<std::string> rate_rule_variables;
    std::set<std::string> reserved_amt_names;
    std::set<std::string> protected_names;

    // Optional non-owning references used by hot internal callers to avoid
    // deep-copying model-wide containers per reaction. When non-null, each
    // pointer overrides the corresponding owned member above.
    const std::vector<std::string>* compartments_ref = nullptr;
    const std::vector<std::string>* parameter_names_ref = nullptr;
    const std::set<std::string>* assignment_rule_variables_ref = nullptr;
    const std::set<std::string>* observable_converted_rules_ref = nullptr;
    const std::set<std::string>* species_with_conc_functions_ref = nullptr;
    const OrderedMap<std::string, std::string>* sbml_to_bngl_id_ref = nullptr;
    const std::set<std::string>* rate_rule_variables_ref = nullptr;
    const std::set<std::string>* reserved_amt_names_ref = nullptr;
    const std::set<std::string>* protected_names_ref = nullptr;
    const std::set<std::string>* prebuilt_amt_collision_names = nullptr;
    bool sbml_keys_all_standardized = false;
};

struct ProcessReactionRateOptions {
    std::set<std::string> observable_converted_rules;
    const OrderedMap<std::string, Species>* reactant_structures = nullptr;
    std::optional<std::string> conversion_factor;
    bool replace_loc_params = true;
    std::set<std::string> synthetic_rate_rule_variables;
    OrderedMap<std::pair<std::string, std::string>, int> feature_count_overrides;
};

struct PolyTerm {
    MathExprPtr coeff;
    int vol_exp = 0;
};

using PolyMonomial = std::vector<std::pair<std::string, int>>;
using Polynomial = std::map<PolyMonomial, PolyTerm>;

struct FunctionDefinitionLookup {
    std::unordered_map<std::string, std::pair<std::vector<std::string>, std::string>> entries;
    bool all_plain = true;
    std::vector<std::string> ordered_keys;
};

/**
 * Read-only structural lookup cache scoped to one writer invocation.
 */
struct WriterModelCache {
    const SBMLModel* model = nullptr;
    std::optional<std::set<std::string>> protected_math_names;
    std::optional<std::set<std::string>> reserved_model_names;
    std::optional<std::set<std::string>> reserved_model_names_lower;
    std::optional<std::set<std::string>> reserved_model_amt_names;
    std::optional<std::set<std::string>> parameter_amt_names;
    std::optional<std::vector<std::string>> parameter_amt_names_vec;
    std::optional<OrderedMap<std::string, std::string>> species_map;
    bool species_map_all_standardized = false;
    std::optional<std::set<std::string>> species_amt_names;
    std::optional<std::vector<std::string>> compartment_ids;
    std::optional<std::set<std::string>> compartment_amt_names;
    std::optional<std::set<std::string>> event_parameter_targets;
    std::optional<FunctionDefinitionLookup> fn_lookup_with_names;
    std::optional<FunctionDefinitionLookup> fn_lookup_ids_only;
    std::optional<bool> parameters_plain_ascii;

    // Model-wide rate-classification sets (guarded by species/rules counts).
    std::size_t rate_cache_species_size = 0;
    std::size_t rate_cache_rules_size = 0;
    std::optional<std::set<std::string>> model_assignment_variables;
    std::optional<std::set<std::string>> model_rate_rule_variables;
    std::optional<std::set<std::string>> concentration_names;
    std::optional<std::set<std::string>> amt_collision_names_cache;

    // Symbolic mass-action extraction caches (guarded by counts + set identity).
    std::size_t sym_ma_species_size = 0;
    std::size_t sym_ma_params_size = 0;
    std::size_t sym_ma_comps_size = 0;
    std::size_t sym_ma_rules_size = 0;
    std::optional<std::set<std::string>> sym_ma_state_vars;
    std::optional<std::unordered_map<std::string, std::string>> sym_ma_amt_token_to_var;
    std::optional<std::unordered_map<std::string, std::pair<std::string, std::string>>>
        sym_ma_conc_call_to_var_comp;
    std::optional<std::unordered_map<std::string, double>> sym_ma_eval_context;

    // Species reference classification index (std_to_std, amt_to_std, conc_to_std)
    std::optional<std::unordered_map<std::string, std::string>> std_to_std;
    std::optional<std::unordered_map<std::string, std::string>> amt_to_std;
    std::optional<std::unordered_map<std::string, std::string>> conc_to_std;

    // Reaction alias index (alias_to_id, id -> [raw_id, std_id])
    std::size_t rxn_alias_reactions_size = 0;
    std::optional<std::unordered_map<std::string, std::string>> rxn_alias_to_id;
    std::optional<std::unordered_map<std::string, std::pair<std::string, std::string>>>
        rxn_aliases;

    // Standardized species name set (guarded by model.species.size()).
    std::size_t known_species_names_size = 0;
    std::optional<std::set<std::string>> known_species_names;
};

class WriterModelCacheScope {
public:
    explicit WriterModelCacheScope(const SBMLModel& model);
    ~WriterModelCacheScope();

    WriterModelCacheScope(const WriterModelCacheScope&) = delete;
    WriterModelCacheScope& operator=(const WriterModelCacheScope&) = delete;

    WriterModelCache& cache() noexcept { return *active_; }

private:
    WriterModelCache owned_;
    WriterModelCache* prev_ = nullptr;
    WriterModelCache* active_ = nullptr;
};

// Constants & basic helpers
const std::set<std::string>& protected_builtin_operands();
const std::set<std::string>& bngl_function_identifier_reserved();
std::string get_kinetic_math(const std::optional<SBMLKineticLaw>& kinetic_law);
std::string sanitize_bngl_comment(std::string_view value);
std::string section_block(std::string_view name, const std::vector<std::string>& lines);

// Identifier / run scanning & rewriting
std::set<std::string> id_runs(std::string_view expression);
std::set<std::string> expression_identifiers(std::string_view expression);
std::string rewrite_declared_id_runs(
    std::string_view expression,
    const std::set<std::string>& names,
    const std::function<std::string(std::string_view)>& replacement,
    bool skip_callees = true);
std::string standardize_declared_id_runs(std::string_view expression,
                                         const std::set<std::string>& names);
std::string _sanitize_function_identifier(std::string_view value);
std::string sanitize_function_identifier(std::string_view value);

// BNGL reaction / pattern formatting
std::string bngl_reaction(
    const std::vector<std::tuple<std::string, double, std::string>>& reactants,
    const std::vector<std::tuple<std::string, double, std::string>>& products,
    std::string_view rate,
    const OrderedMap<std::string, std::string>& tags,
    const OrderedMap<std::string, Species>* translator = nullptr,
    bool is_compartments = false,
    bool reversible = true,
    std::string_view comment = "",
    std::optional<std::string_view> reaction_name = std::nullopt);
void override_structure_compartment(Species& structure,
                                    std::string_view compartment_override,
                                    std::string_view default_compartment = "");
std::string _pattern(Species species, std::string_view compartment = "");
std::string format_species_pattern(Species species, std::string_view compartment = "");

// Math expression lowering & function expansion
std::set<std::string> _protected_math_names(const SBMLModel& model);
std::string convert_math_expression(std::string_view expression,
                                    const std::set<std::string>& protected_names = {});
std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions);
std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, SBMLParameter>& parameter_dict,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions);
std::string extend_function(
    std::string_view function_string,
    const OrderedMap<std::string, SBMLFunctionDefinition>& function_definitions);

// Reserved names, synthetic amount observables, parameter curation & BNGL functions
const std::set<std::string>& cached_reserved_model_names(
    const SBMLModel& model, std::set<std::string>& local_storage);
const std::set<std::string>& cached_reserved_model_names_lower(
    const SBMLModel& model,
    std::set<std::string>& local_storage,
    const std::set<std::string>* reserved_names = nullptr);
const std::set<std::string>& cached_reserved_model_amt_names(
    const SBMLModel& model, std::set<std::string>& local_storage);
const std::set<std::string>& cached_parameter_amt_names(
    const SBMLModel& model, std::set<std::string>& local_storage);
std::set<std::string> _reserved_model_names(const SBMLModel& model);
std::set<std::string> _reserved_model_names_lower(
    const SBMLModel& model, const std::set<std::string>* reserved_names = nullptr);
std::string _synthetic_amount_observable_name(std::string_view identifier,
                                              const std::set<std::string>& reserved_names);
std::string curated_parameter_value(const SBMLModel& model,
                                    std::string_view parameter_id,
                                    double value);
OrderedMap<std::string, std::string> curate_parameters(
    const OrderedMap<std::string, SBMLParameter>& parameters);
OrderedMap<std::string, std::string> curate_parameters(
    const OrderedMap<std::string, double>& parameters);
std::string bngl_function(std::string_view rule, const BnglFunctionContext& ctx = {});

// Species automorphisms & symmetry factor extraction
long long _species_automorphism_count(const Species& species,
                                      std::string_view default_compartment = "");
std::string _extract_statistical_factor(
    std::string_view rate,
    const OrderedMap<std::string, Species>& reactant_structures,
    const OrderedMap<std::string, Species>* product_structures = nullptr,
    const OrderedMap<std::string, int>* reactant_counts = nullptr,
    const OrderedMap<std::string, int>* product_counts = nullptr);
long long _bngl_reactant_symmetry_factorial(
    std::string_view species_id,
    int stoichiometry,
    const OrderedMap<std::string, int>& product_counts,
    const OrderedMap<std::string, Species>* reactant_structures,
    const OrderedMap<std::string, Species>* product_structures);

// Reversible splitting & numeric evaluation
std::optional<std::pair<std::string, std::string>> _split_reversible_rate(
    std::string_view expression, bool distribute_outer_factors = false);
ReversibleRateSplit split_reversible_rate(std::string_view rate_expression);
std::optional<double> _evaluate_arithmetic(std::string_view expression);
std::optional<double> _safe_numeric_expression(
    std::string_view expression,
    const std::unordered_map<std::string, double>& variables);
bool _contains_static_zero_divisor(std::string_view expression);
bool _has_denominator_issue(std::string_view neutralized_rate,
                            const std::vector<std::string>& reactant_ids);

// Mass-action polynomial analysis & symbolic rate extraction
std::string _rewrite_mass_action_symbols(
    std::string_view expression,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const OrderedMap<std::string, SBMLCompartment>* compartments = nullptr,
    const std::set<std::string>& assignment_rule_variables = {},
    const std::set<std::string>& protected_names = {});
std::optional<Polynomial> _parse_expr_to_poly(
    std::string_view expression,
    const std::set<std::string>& state_vars,
    const std::unordered_map<std::string, std::string>& amt_token_to_var = {},
    const std::unordered_map<std::string, std::pair<std::string, std::string>>&
        conc_call_to_var_comp = {},
    std::string_view rxn_comp_id = "",
    std::string_view rxn_vol_name = "",
    int max_terms = 64);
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
    const std::set<std::string>& rate_rule_variables = {},
    const std::set<std::string>& reserved_amt_names = {},
    const std::set<std::string>* prebuilt_amt_collisions = nullptr);
std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, SBMLParameter>& parameter_dict,
    const OrderedMap<std::string, SBMLCompartment>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables = {},
    std::optional<int> reaction_order = std::nullopt);
std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, SBMLCompartment>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables = {},
    std::optional<int> reaction_order = std::nullopt);
std::optional<double> check_mass_action(
    std::string_view rate_expression,
    std::string_view divisor_expression,
    std::string_view volume_expression,
    const OrderedMap<std::string, double>& parameter_dict,
    const OrderedMap<std::string, double>& compartments,
    const OrderedMap<std::string, std::string>& species_to_compartment,
    const std::set<std::string>& assignment_rule_variables = {},
    std::optional<int> reaction_order = std::nullopt);

std::set<std::string> compute_amt_collision_names(
    const std::set<std::string>* reserved_amt_names,
    const OrderedMap<std::string, std::string>* sbml_to_bngl_id,
    const std::vector<std::string>* parameter_names,
    const std::vector<std::string>* compartments,
    const std::set<std::string>* assignment_rule_variables,
    const std::set<std::string>* rate_rule_variables);

// Reaction rate preparation, compartment scaling & processing
std::string _prepared_kinetic_math(
    const SBMLReaction& reaction,
    SBMLModel& model,
    bool replace_loc_params = true,
    std::string_view reaction_id = "",
    const OrderedMap<std::pair<std::string, std::string>, int>* feature_count_overrides = nullptr);
std::string _prepared_kinetic_math(
    const SBMLReaction& reaction,
    const SBMLModel& model,
    bool replace_loc_params = true,
    std::string_view reaction_id = "",
    const OrderedMap<std::pair<std::string, std::string>, int>* feature_count_overrides = nullptr);
std::string _strip_compartment_rate_factors(
    std::string_view expression,
    const SBMLModel& model,
    const std::vector<std::string>& reactants,
    const std::optional<std::string>& reaction_compartment = std::nullopt);
int _rate_law_volume_exponent(const SBMLReaction& reaction,
                              const SBMLModel& model,
                              const std::vector<std::string>& reactants,
                              std::string_view compartment_factor_shape = "none");
std::string _volume_scaled_mass_action_constant(
    double mass_action_constant,
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::vector<std::string>& reactants,
    bool complete_flux = false,
    std::string_view compartment_factor_shape = "none",
    bool law_references_other_compartment = false);
std::string _reaction_compartment_id(const SBMLReaction& reaction, const SBMLModel& model);
std::string _reaction_volume_expression(const SBMLReaction& reaction, const SBMLModel& model);
bool _requires_explicit_compartment_flux(const SBMLReaction& reaction, const SBMLModel& model);
std::string _rate_for_reaction(
    const SBMLReaction& reaction,
    const SBMLModel& model,
    const std::optional<std::string>& conversion_factor = std::nullopt,
    const std::set<std::string>& observable_converted_rules = {},
    const OrderedMap<std::string, Species>* reactant_structures = nullptr,
    const std::vector<std::string>* reactant_ids = nullptr,
    const std::optional<std::string>& prepared_math = std::nullopt,
    bool replace_loc_params = true,
    bool complete_flux = false,
    const std::set<std::string>& synthetic_rate_rule_variables = {});
bool _rate_requires_total_rate(
    std::string_view rate,
    const std::vector<std::string>& reactant_ids = {},
    const std::optional<std::string>& source_rate = std::nullopt,
    const std::set<std::string>& known_species_names = {});
ProcessedRate process_reaction_rate(const SBMLReaction& reaction,
                                    std::string_view reaction_id,
                                    SBMLModel& model,
                                    const ProcessReactionRateOptions& options = {});
ProcessedRate process_reaction_rate(const SBMLReaction& reaction,
                                    std::string_view reaction_id,
                                    const SBMLModel& model,
                                    const ProcessReactionRateOptions& options = {});

// Supporting writer helpers (shared with M3B writer.cpp & Stage 6 bindings)
void _record_import_warning(SBMLModel& model,
                            std::string_view message,
                            std::string_view category = "conversionFactor",
                            std::string_view severity = "approximated");
OrderedMap<std::string, SBMLRule> _lowerable_species_assignment_rules(const SBMLModel& model);
std::vector<SBMLRule> _assignment_rules_for_writer(const SBMLModel& model);
std::vector<SBMLRule> _ordered_assignment_rules(const std::vector<SBMLRule>& rules);
std::set<std::string> _time_varying_symbol_names(const SBMLModel& model);
bool _expression_is_time_varying(std::string_view expression,
                                 const std::set<std::string>& varying_names);
std::string _current_compartment_size_expression(std::string_view compartment_id,
                                                 const SBMLModel& model);
std::string _inline_reaction_fluxes(
    std::string_view expression,
    const SBMLModel& model,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& observable_converted_rules,
    const std::set<std::string>& species_with_conc_functions,
    const OrderedMap<std::string, std::string>& sbml_to_bngl_id,
    bool replace_loc_params = true,
    std::optional<std::string_view> exclude_reaction_id = std::nullopt);
std::string _reaction_rate_function_name(std::string_view reaction_id,
                                         const std::set<std::string>& taken);
std::vector<std::string> _reaction_species_ids(
    const std::vector<SBMLSpeciesReference>& references,
    const SBMLModel* model = nullptr);
std::string _map_compartment_references(
    std::string_view expression,
    const SBMLModel& model,
    const std::set<std::string>& rate_ruled_compartments = {},
    const std::set<std::string>& assignment_rule_compartments = {});
std::string _rewrite_assignment_rule_references(
    std::string_view expression,
    const std::set<std::string>& assignment_rule_variables,
    const std::set<std::string>& rate_rule_variables = {},
    const std::set<std::string>& reserved_amt_names = {});
std::string algebraic_residual_name(std::size_t index);
std::vector<std::string> native_algebraic_targets(const SBMLModel& model);

} // namespace bng::atomizer
