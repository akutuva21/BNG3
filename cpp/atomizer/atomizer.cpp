#include "atomizer/atomizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <tuple>

#include "atomizer/events.hpp"
#include "atomizer/metadata.hpp"
#include "atomizer/parser.hpp"
#include "atomizer/writer_multi.hpp"
#include <limits>

namespace bng::atomizer {

namespace {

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

double env_threshold(const char* name, double default_value) noexcept {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) {
        return default_value;
    }
    char* end = nullptr;
    double v = std::strtod(raw, &end);
    if (end == raw || *end != '\0') {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return v;
}

bool should_use_large_flat_fast_path(const SBMLModel& model,
                                     std::string_view sbml_xml,
                                     const AtomizerOptions& options) {
    if (options.atomize) {
        return false;
    }
    if (model.multi_executable ||
        !model.multi_molecule_types.empty() ||
        !model.multi_species_patterns.empty() ||
        !model.multi_complex_patterns.empty() ||
        !model.multi_seed_patterns.empty() ||
        !model.multi_reaction_mappings_json.empty()) {
        return false;
    }
    const char* enabled = std::getenv("ATOMIZER_LARGE_FASTPATH");
    if (enabled && std::string_view(enabled) == "0") {
        return false;
    }
    const double min_species = env_threshold("ATOMIZER_FASTPATH_MIN_SPECIES", 1500.0);
    const double min_reactions = env_threshold("ATOMIZER_FASTPATH_MIN_REACTIONS", 800.0);
    const double min_chars = env_threshold("ATOMIZER_FASTPATH_MIN_SBML_CHARS", 5000000.0);
    return static_cast<double>(model.species.size()) >= min_species ||
           static_cast<double>(model.reactions.size()) >= min_reactions ||
           static_cast<double>(sbml_xml.size()) >= min_chars;
}

std::tuple<CoreSCT, std::vector<Molecule>, std::vector<CoreSeedSpeciesEntry>>
build_large_flat_artifacts(const SBMLModel& model) {
    CoreSCT sct;
    OrderedMap<std::string, Molecule> molecule_types;
    std::set<std::string> used_molecule_names;

    auto unique_molecule_name = [&](const std::string& base, std::size_t index) -> std::string {
        if (used_molecule_names.insert(base).second) {
            return base;
        }
        std::size_t candidate = index;
        std::string name;
        do {
            name = base + "_" + std::to_string(candidate);
            ++candidate;
        } while (used_molecule_names.count(name) > 0);
        used_molecule_names.insert(name);
        return name;
    };

    std::size_t row = 0;
    for (const auto& [species_id, source_species] : model.species) {
        ++row;
        std::string raw = !species_id.empty()
            ? species_id
            : (!source_species.name.empty() ? source_species.name
                                            : ("sp_" + std::to_string(row)));
        std::string base_name = standardize_name(raw);
        std::string molecule_name = unique_molecule_name(base_name, row);
        Species structure;
        structure.add_molecule(Molecule(molecule_name));
        structure.renumber_bonds();

        CoreSCTEntry entry;
        entry.structure = std::move(structure);
        entry.sbml_id = species_id;
        entry.is_elemental = true;
        entry.weight = 0;
        sct.entries.insert_or_assign(species_id, std::move(entry));
        sct.dependencies.insert_or_assign(species_id, std::set<std::string>{});
        sct.reverse_dependencies.insert_or_assign(species_id, std::set<std::string>{});
        sct.sorted_species.push_back(species_id);
        sct.weights.emplace_back(species_id, 0);
        if (!molecule_types.contains(molecule_name)) {
            molecule_types.insert_or_assign(molecule_name, Molecule(molecule_name));
        }
    }

    std::vector<Molecule> mt_list;
    mt_list.reserve(molecule_types.size());
    for (auto& [_, mol] : molecule_types) {
        mt_list.push_back(std::move(mol));
    }
    auto seeds = get_seed_species(sct, model);
    return {std::move(sct), std::move(mt_list), std::move(seeds)};
}

std::vector<std::string> extract_unsupported_packages(
    const std::vector<SBMLImportWarning>& warnings) {
    std::set<std::string> pkgs;
    for (const auto& w : warnings) {
        if (w.category.size() > 8 && w.category.compare(0, 8, "package:") == 0 &&
            ascii_lower(w.severity) == "dropped") {
            std::string pkg = ascii_lower(trim_copy(std::string_view(w.category).substr(8)));
            if (!pkg.empty()) {
                pkgs.insert(std::move(pkg));
            }
        }
    }
    return std::vector<std::string>(pkgs.begin(), pkgs.end());
}

std::vector<std::pair<std::string, std::string>> compute_native_algebraic_rules(
    const SBMLModel& model) {
    bool has_alg = false;
    for (const auto& r : model.rules) {
        if (r.type == "algebraic") {
            has_alg = true;
            break;
        }
    }
    if (!has_alg) {
        return {};
    }
    std::vector<std::string> targets;
    try {
        targets = native_algebraic_targets(model);
    } catch (const std::exception&) {
        return {};
    }
    std::set<std::string> reserved = _reserved_model_names(model);
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(targets.size());
    for (std::size_t idx = 0; idx < targets.size(); ++idx) {
        const std::string& target = targets[idx];
        std::string obs_target = model.species.contains(target)
            ? standardize_name(target)
            : _synthetic_amount_observable_name(target, reserved);
        out.emplace_back(std::move(obs_target), algebraic_residual_name(idx) + "()");
    }
    return out;
}

void populate_common_result_metadata(AtomizerResult& result,
                                     SBMLModel& model,
                                     const CoreSCT& sct,
                                     const AtomizerOptions& options,
                                     BNGLGenerationResult& gen,
                                     bool move_model) {
    result.success = true;
    result.bngl = std::move(gen.bngl);

    if (options.populate_result_metadata) {
        result.observable_map.reserve(gen.observable_map.size());
        for (auto& [k, v] : gen.observable_map) {
            result.observable_map.emplace_back(k, std::move(v));
        }

        result.reaction_rate_functions.reserve(model.reaction_rate_functions.size());
        for (const auto& [k, v] : model.reaction_rate_functions) {
            result.reaction_rate_functions.emplace_back(k, v);
        }
    }

    result.import_warnings = model.import_warnings;
    result.unsupported_packages = extract_unsupported_packages(model.import_warnings);
    result.has_lossy_warnings = model.has_lossy_warnings();

    if (options.native_dae_runtime) {
        result.algebraic_rules = compute_native_algebraic_rules(model);
    }
    result.fast_equilibrium_rules = model.fast_equilibrium_rules;
    bool has_uneliminated_algebraic_rule = false;
    for (const auto& rule : model.rules) {
        if (rule.type == "algebraic") {
            has_uneliminated_algebraic_rule = true;
            break;
        }
    }
    result.requires_ida =
        !result.algebraic_rules.empty() || !result.fast_equilibrium_rules.empty() ||
        has_uneliminated_algebraic_rule;

    if (options.populate_result_metadata) {
        result.source_metadata_payload = source_metadata_payload(model);
        result.package_metadata_json = model.package_metadata_json;
        if (move_model) {
            result.model = std::move(model);
        } else {
            result.model = model;
        }
        result.sct = to_ir_sct(sct);
        if (options.atomize) {
            result.structural_inference = structural_report(sct);
        }
    }
}

const WriterHooks& default_writer_hooks() {
    static const WriterHooks hooks = []() {
        WriterHooks h = make_events_writer_hooks();
        attach_multi_writer_hooks(h);
        return h;
    }();
    return hooks;
}

} // namespace

Atomizer::Atomizer(AtomizerOptions options, const WriterHooks* hooks)
    : options_(std::move(options)), hooks_(hooks) {}

void Atomizer::set_options(const AtomizerOptions& options) {
    options_ = options;
}

void Atomizer::clear() {
    model_.reset();
    sct_.reset();
    databases_ = Databases{};
}

AtomizerResult Atomizer::atomize(const std::string& sbml_xml,
                                 const std::optional<std::string>& source_path) {
    return atomize_impl(sbml_xml, source_path, /*move_model=*/false);
}

AtomizerResult Atomizer::atomize_impl(const std::string& sbml_xml,
                                      const std::optional<std::string>& source_path,
                                      bool move_model) {
    AtomizerResult result;
    try {
        if (std::isnan(options_.t_end) || options_.t_end < 0.0) {
            throw std::invalid_argument("t_end must be a non-negative number");
        }
        ParseOptions parse_opts;
        parse_opts.source_path = source_path.has_value() ? source_path : options_.source_path;
        parse_opts.native_dae_runtime = options_.native_dae_runtime;
        parse_opts.extract_metadata = options_.populate_result_metadata;

        model_ = parse_sbml_ir(sbml_xml, parse_opts);
        SBMLModel& model = *model_;

        if (should_use_large_flat_fast_path(model, sbml_xml, options_)) {
            result.log.push_back(
                "Large-model flat fast path enabled (species=" +
                std::to_string(model.species.size()) + ", reactions=" +
                std::to_string(model.reactions.size()) + ", sbmlChars=" +
                std::to_string(sbml_xml.size()) + ")");
            auto [sct_val, molecule_types, seed_species] = build_large_flat_artifacts(model);
            sct_ = std::move(sct_val);

            GenerateBnglOptions gen_opts;
            gen_opts.atomize = false;
            gen_opts.actions = options_.actions;
            gen_opts.t_end = options_.t_end;
            gen_opts.n_steps = options_.n_steps;
            gen_opts.replace_loc_params = options_.replace_loc_params;
            gen_opts.native_dae_runtime = options_.native_dae_runtime;
            gen_opts.hooks = hooks_ ? hooks_ : &default_writer_hooks();

            BNGLGenerationResult gen =
                generate_bngl(model, *sct_, molecule_types, seed_species, gen_opts);
            populate_common_result_metadata(result, model, *sct_, options_, gen, move_model);
            return result;
        }

        CoreSCT built_sct = build_species_composition_table(
            model,
            options_.use_id,
            options_.annotation,
            options_.atomize,
            resolved_naming(),
            &model.import_warnings);
        int disambiguated = disambiguate_colliding_species(built_sct, model, options_.atomize);
        if (disambiguated > 0) {
            result.log.push_back("Disambiguated " + std::to_string(disambiguated) +
                                 " colliding species (isoform collapse)");
        }
        std::vector<Molecule> molecule_types = get_molecule_types(
            built_sct, model.multi_executable ? &model.multi_molecule_types : nullptr);
        reconcile_sct(built_sct, molecule_types, model.multi_executable);
        std::vector<CoreSeedSpeciesEntry> seed_species = get_seed_species(built_sct, model);
        sct_ = std::move(built_sct);

        GenerateBnglOptions gen_opts;
        gen_opts.atomize = options_.atomize;
        gen_opts.actions = options_.actions;
        gen_opts.t_end = options_.t_end;
        gen_opts.n_steps = options_.n_steps;
        gen_opts.replace_loc_params = options_.replace_loc_params;
        gen_opts.native_dae_runtime = options_.native_dae_runtime;
        gen_opts.hooks = hooks_ ? hooks_ : &default_writer_hooks();

        BNGLGenerationResult gen =
            generate_bngl(model, *sct_, molecule_types, seed_species, gen_opts);
        populate_common_result_metadata(result, model, *sct_, options_, gen, move_model);
        return result;
    } catch (const std::exception& exc) {
        result.success = false;
        result.bngl.clear();
        result.error = exc.what();
        result.log.push_back(std::string("Atomization failed: ") + exc.what());
        return result;
    }
}

AtomizerResult Atomizer::atomize_archive(std::span<const uint8_t> archive_bytes,
                                         const std::optional<std::string>& member) {
    ArchiveExtractionResult extraction =
        extract_sbml_from_combine_archive(archive_bytes, member);
    AtomizerResult result = atomize(extraction.sbml);
    result.archive_metadata = extraction.metadata();
    for (const auto& w : extraction.warnings) {
        result.log.push_back(w);
    }
    return result;
}

AtomizerResult Atomizer::flat_translation(const std::string& sbml_xml) {
    bool prev = options_.atomize;
    options_.atomize = false;
    try {
        AtomizerResult res = atomize(sbml_xml);
        options_.atomize = prev;
        return res;
    } catch (...) {
        options_.atomize = prev;
        throw;
    }
}

AtomizerResult Atomizer::full_atomization(const std::string& sbml_xml) {
    bool prev = options_.atomize;
    options_.atomize = true;
    try {
        AtomizerResult res = atomize(sbml_xml);
        options_.atomize = prev;
        return res;
    } catch (...) {
        options_.atomize = prev;
        throw;
    }
}

AtomizerResult atomize_sbml(const std::string& sbml_xml, const AtomizerOptions& options) {
    Atomizer atomizer(options);
    return atomizer.atomize_impl(sbml_xml, std::nullopt, /*move_model=*/true);
}

AtomizerResult atomize_archive(std::span<const uint8_t> archive_bytes,
                               const AtomizerOptions& options,
                               const std::optional<std::string>& member) {
    Atomizer atomizer(options);
    return atomizer.atomize_archive(archive_bytes, member);
}

} // namespace bng::atomizer
