#pragma once

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "atomizer/core.hpp"
#include "atomizer/ir.hpp"
#include "atomizer/structures.hpp"

namespace bng::atomizer {

struct WriterHooks;

struct MultiComponentMapOutcome {
    enum class Kind { None, Dropped, Expanded };

    Kind kind = Kind::None;
    std::string dropped_message;
    std::vector<std::pair<std::string, std::string>> expanded_pairs;

    bool operator==(const MultiComponentMapOutcome& other) const = default;
};

using MultiMoleculeTypeDefs =
    OrderedMap<std::string, std::vector<std::pair<std::string, std::vector<std::string>>>>;

std::string multi_reference_compartment(const SBMLSpeciesReference& reference,
                                        SBMLModel& model,
                                        std::string_view default_comp = "");

std::string multi_reference_compartment(const SBMLSpeciesReference& reference,
                                        const SBMLModel& model,
                                        std::string_view default_comp = "");

std::string multi_species_compartment_prefix(std::string_view pattern,
                                             std::string_view compartment);

std::string multi_reaction_pattern(
    std::string_view species_id,
    const CoreSCT& sct,
    const SBMLModel& model,
    std::optional<std::string_view> compartment_override = std::nullopt,
    bool species_compartment_prefix = false);

MultiMoleculeTypeDefs multi_molecule_type_definitions(const SBMLModel& model);

std::optional<Species> multi_product_structure(
    SBMLModel& model,
    std::string_view species_id,
    const SBMLReaction& reaction,
    const SBMLSpeciesReference& reference,
    int variant_index = 0,
    const std::unordered_map<std::string, int>* reactant_variant_overrides = nullptr);

void align_multi_anchor_links(std::vector<std::string>& reactants,
                              std::vector<std::string>& products);

std::pair<std::vector<std::string>, std::vector<std::string>>
aligned_multi_anchor_links(const std::vector<std::string>& reactants,
                           const std::vector<std::string>& products);

std::optional<std::string> try_factor_elementary_multi_rate(
    std::string_view rate_expr,
    const std::vector<std::string>& reactant_species_ids,
    const SBMLModel& model);

std::optional<std::vector<std::string>> expand_multi_reaction_rules(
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
    const std::set<std::string>& synthetic_rate_rule_variables);

MultiComponentMapOutcome handle_multi_component_map_permutation(
    std::string_view reaction_id,
    const SBMLReaction& reaction,
    SBMLModel& model,
    bool species_compartment_prefix);

bool has_real_multi_bond(const std::vector<std::string>& patterns);

std::optional<std::string> join_intra_species_patterns(
    const std::vector<std::string>& patterns);

bool intra_products_can_stay_connected(const std::vector<std::string>& products,
                                       const SBMLModel& model);

bool multi_has_incompatible_cross_compartment_bond(
    const std::vector<std::string>& patterns,
    const SBMLModel& model);

bool compartments_are_adjacent(std::string_view first_id,
                               std::string_view second_id,
                               const OrderedMap<std::string, SBMLCompartment>& compartments);

bool multi_expression_mentions_species(std::string_view expression,
                                       std::string_view species_id);

void attach_multi_writer_hooks(WriterHooks& hooks);
WriterHooks make_multi_writer_hooks();

} // namespace bng::atomizer
