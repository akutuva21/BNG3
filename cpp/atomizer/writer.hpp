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

#include "atomizer/core.hpp"
#include "atomizer/ir.hpp"
#include "atomizer/rate_rule_constants.hpp"
#include "atomizer/structures.hpp"
#include "atomizer/writer_math.hpp"

namespace bng::atomizer {

/**
 * Extension payload returned by Stage 4 event lowering hooks.
 */
struct EventLoweringResult {
    bool handled = false;
    std::string native_event_block;
    std::string actions_block;
    int converted = 0;
    std::vector<std::pair<SBMLEvent, std::string>> untranslated;
    int horizon_limited = 0;
    std::string native_event_refusal;
    std::optional<BNGLGenerationResult> override_result;
};

/**
 * Clean extension hooks allowing Stage 4 (events) and Stage 5 (multi) to plug
 * into the core writer without refactoring Stage 3.
 */
struct WriterHooks {
    std::function<int(SBMLModel& model, double t_end)> lower_bounded_delays;

    std::function<EventLoweringResult(
        SBMLModel& model,
        const CoreSCT& sct,
        const std::vector<Molecule>& molecule_types,
        const std::vector<CoreSeedSpeciesEntry>& seed_species,
        bool atomize,
        const std::string& actions,
        double t_end,
        std::size_t n_steps,
        bool replace_loc_params,
        bool native_dae_runtime,
        const std::string& model_text,
        const OrderedMap<std::string, std::string>& species_to_pattern,
        const std::set<std::string>& synthetic_state_variables,
        const std::set<std::string>& rate_ruled_compartment_ids,
        const std::set<std::string>& emitted_species_observables,
        const OrderedMap<std::string, std::string>& observable_map,
        const std::optional<std::set<std::string>>& promoted_event_parameters,
        bool allow_event_parameter_promotion,
        bool force_all_native_events,
        const std::optional<std::set<std::string>>& native_event_ids,
        const std::map<std::tuple<std::string, std::string, std::string>,
                       std::pair<std::string, std::vector<std::string>>>&
            delayed_volume_snapshots,
        const std::map<std::pair<std::string, std::string>,
                       std::pair<std::string, std::vector<std::string>>>&
            or_trigger_vars,
        const std::vector<SBMLImportWarning>& import_warnings_before_generation)>
        lower_events;

    std::function<std::optional<std::vector<std::string>>(
        std::string_view reaction_id,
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
        const std::set<std::string>& synthetic_rate_rule_variables)>
        expand_multi_reaction;
};

struct WriteSeedSpeciesResult {
    std::vector<std::string> lines;
    OrderedMap<std::string, std::string> sbml_to_pattern;
    OrderedMap<std::string, std::string> pattern_to_id;
};

struct WriteObservablesResult {
    std::vector<std::string> lines;
    OrderedMap<std::string, std::string> observable_map;
};

struct WriteReactionRulesOptions {
    std::set<std::string> observable_converted_rules;
    std::vector<std::string>* time_rate_functions = nullptr;
    bool replace_loc_params = true;
    bool species_compartment_prefix = false;
    std::set<std::string> synthetic_rate_rule_variables;
    std::set<std::string> algebraic_targets;
    const WriterHooks* hooks = nullptr;
};

struct GenerateBnglOptions {
    bool atomize = false;
    std::string actions;
    double t_end = 10.0;
    std::size_t n_steps = 100;
    bool replace_loc_params = true;
    bool native_dae_runtime = false;
    const WriterHooks* hooks = nullptr;

    // Internal Stage 4 promotion controls
    std::optional<std::set<std::string>> promoted_event_parameters;
    bool allow_event_parameter_promotion = true;
    bool force_all_native_events = false;
    std::optional<std::set<std::string>> native_event_ids;
    std::map<std::tuple<std::string, std::string, std::string>,
             std::pair<std::string, std::vector<std::string>>>
        delayed_volume_snapshots;
    std::map<std::pair<std::string, std::string>,
             std::pair<std::string, std::vector<std::string>>>
        or_trigger_vars;
};

int lower_bounded_event_state_delays(SBMLModel& model, double t_end = 100.0);

void update_event_translation_warning(
    SBMLModel& model,
    int converted,
    const std::vector<std::pair<SBMLEvent, std::string>>& untranslated,
    int horizon_limited = 0,
    std::string_view native_event_block = {},
    int native_event_count = 0);

// Diagnostics for colliding or unspellable SBML identifiers
void _report_identifier_collisions(SBMLModel& model);
void _report_unspellable_identifiers(SBMLModel& model);

// Core BNGL section writers
std::vector<std::string> write_parameters(
    const SBMLModel& model,
    const std::set<std::string>& assignment_variables = {},
    bool include_local_parameters = false);

std::vector<std::string> write_compartments(const SBMLModel& model);

std::vector<std::string> write_molecule_types(const std::vector<Molecule>& molecule_types);

std::pair<std::unordered_map<std::string, double>, std::unordered_map<std::string, double>>
_seed_symbol_values(const SBMLModel& model,
                    const std::vector<CoreSeedSpeciesEntry>& seed_species,
                    const std::set<std::string>& algebraic_targets = {});

WriteSeedSpeciesResult write_seed_species(
    const std::vector<CoreSeedSpeciesEntry>& seed_species,
    const CoreSCT& sct,
    const SBMLModel& model,
    const std::set<std::string>& algebraic_targets = {});

WriteObservablesResult write_observables(
    const SBMLModel& model,
    const CoreSCT& sct,
    const OrderedMap<std::string, std::string>& species_to_pattern);

std::vector<std::string> write_functions(
    SBMLModel& model,
    const std::set<std::string>& synthetic_rate_rule_variables = {},
    const std::set<std::string>& skip_assignment_rules = {},
    bool keep_parameterized = false,
    bool replace_loc_params = true,
    bool algebraic_residuals = false);

std::vector<std::string> write_reaction_rules(
    SBMLModel& model,
    const CoreSCT& sct,
    bool atomize,
    const WriteReactionRulesOptions& options = {});

std::string write_reaction_rules_flat(
    SBMLModel& model,
    const CoreSCT& sct,
    const WriteReactionRulesOptions& options = {});

std::string write_reaction_rules_atomized(
    SBMLModel& model,
    const CoreSCT& sct,
    const WriteReactionRulesOptions& options = {});

std::string write_reaction_rules_flat_v2(
    SBMLModel& model,
    const CoreSCT& sct,
    const WriteReactionRulesOptions& options = {});

BNGLGenerationResult generate_bngl(
    SBMLModel& model,
    const CoreSCT& sct,
    const std::vector<Molecule>& molecule_types,
    const std::vector<CoreSeedSpeciesEntry>& seed_species,
    const GenerateBnglOptions& options = {});

} // namespace bng::atomizer
