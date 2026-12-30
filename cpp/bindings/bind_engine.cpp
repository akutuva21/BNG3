#include "compile/CompiledModel.hpp"
#include "compile/Document.hpp"
#include "compile/TotalRate.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <stdexcept>
#include <cstring>
#include <vector>

#include "ast/Model.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/ObservableProjection.hpp"
#include "engine/OdeIntegrator.hpp"
#include "engine/PlaSimulator.hpp"
#include "engine/PsaSimulator.hpp"
#include "engine/FiniteBackend.hpp"
#include "engine/BngsimBackend.hpp"
#include "actions/ActionDispatch.hpp"
#include "engine/BatchSsa.hpp"
#include "engine/gpu/GpuSsaBackend.hpp"
#include "io/NetWriter.hpp"

namespace py = pybind11;
using namespace bng::engine;
using namespace bng::ast;
using namespace bng::actions;

// TEMPORARY measurement probe (reverted before commit): reports engine vs
// conversion wall split in the returned dict when BNG3_BOUND is set.
namespace {

bool probeOn() { return std::getenv("BNG3_BOUND") != nullptr; }
double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}
double msBetween(std::chrono::steady_clock::time_point t0,
                 std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

template <typename T>
py::array_t<T> vector_to_array(const std::vector<T>& values) {
    py::array_t<T> array(values.size());
    if (!values.empty()) {
        std::memcpy(array.mutable_data(), values.data(), values.size() * sizeof(T));
    }
    return array;
}

constexpr std::size_t kMaxSimSteps = 10000000;
constexpr std::size_t kMaxBatchSize = 10000000;

void validateBatchSize(std::size_t batch_size) {
    if (batch_size > kMaxBatchSize) {
        throw std::invalid_argument(
            "batch_size exceeds maximum supported batch count (" +
            std::to_string(kMaxBatchSize) + ")");
    }
}

std::filesystem::path resolveTfunSourceDir(
    const Model& model, const std::string& sourcePathOverride = {}) {
    if (!sourcePathOverride.empty() && sourcePathOverride != "<string>") {
        std::error_code ec;
        const std::filesystem::path p(sourcePathOverride);
        if (std::filesystem::is_directory(p, ec) && !ec) {
            return p;
        }
        if (p.has_parent_path()) {
            return p.parent_path();
        }
    }
    const auto& modelSource = model.getSourcePath();
    if (!modelSource.empty() && modelSource != "<string>" &&
        modelSource.has_parent_path()) {
        return modelSource.parent_path();
    }
    return {};
}

std::string resolveTfunPath(const std::string& rawPath,
                            const std::filesystem::path& baseDir) {
    return bng::actions::resolveConfinedModelTfunPath(rawPath, baseDir).string();
}

unsigned int requireValidSeed(std::int64_t seed) {
    if (seed < 0) {
        throw std::invalid_argument("seed must be non-negative");
    }
    if (seed > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("seed exceeds maximum supported uint32 value");
    }
    return static_cast<unsigned int>(seed);
}

void requireFiniteTimeSpan(double t_start, double t_end) {
    if (std::isfinite(t_start) && std::isfinite(t_end) &&
        !std::isfinite(t_end - t_start)) {
        throw std::invalid_argument("t_end - t_start must be finite");
    }
}

std::size_t requireNonNegativeSteps(int n_steps) {
    if (n_steps < 0) {
        throw std::invalid_argument("n_steps must be non-negative");
    }
    if (static_cast<std::size_t>(n_steps) > kMaxSimSteps) {
        throw std::invalid_argument(
            "n_steps exceeds maximum supported step count (" +
            std::to_string(kMaxSimSteps) + ")");
    }
    return static_cast<std::size_t>(n_steps);
}

void collectModelTfunFiles(const Expression& expr,
                           std::set<std::string>& loaded,
                           OdeIntegrator& integrator,
                           const std::filesystem::path& baseDir) {
    if (expr.kind() == ExpressionKind::TableFunction &&
        !expr.tableFilePath().empty()) {
        const std::string key = expr.tableFileKey();
        if (loaded.insert(key).second) {
            integrator.loadTfun(
                key, resolveTfunPath(expr.tableFilePath(), baseDir),
                expr.tableMethod());
        }
    }
    for (const auto& child : expr.args()) {
        collectModelTfunFiles(child, loaded, integrator, baseDir);
    }
}

void loadModelTfunFiles(OdeIntegrator& integrator,
                        const Model& model,
                        const std::string& sourcePathOverride = {}) {
    const std::filesystem::path baseDir =
        resolveTfunSourceDir(model, sourcePathOverride);
    std::set<std::string> loaded;
    for (const auto& fn : model.getFunctions()) {
        collectModelTfunFiles(fn.getExpression(), loaded, integrator, baseDir);
    }
    for (const auto& param : model.getParameters().all()) {
        collectModelTfunFiles(param.getExpression(), loaded, integrator, baseDir);
    }
    for (const auto& rule : model.getReactionRules()) {
        for (const auto& rate : rule.getRates()) {
            collectModelTfunFiles(rate, loaded, integrator, baseDir);
        }
        if (rule.getDelayExpression().has_value()) {
            collectModelTfunFiles(
                *rule.getDelayExpression(), loaded, integrator, baseDir);
        }
    }
    for (const auto& ep : model.getEnergyPatterns()) {
        collectModelTfunFiles(ep.getExpression(), loaded, integrator, baseDir);
    }
    for (const auto& ev : model.getEvents()) {
        collectModelTfunFiles(ev.trigger, loaded, integrator, baseDir);
        if (ev.delay.has_value()) {
            collectModelTfunFiles(*ev.delay, loaded, integrator, baseDir);
        }
        if (ev.priority.has_value()) {
            collectModelTfunFiles(*ev.priority, loaded, integrator, baseDir);
        }
        for (const auto& assign : ev.assignments) {
            collectModelTfunFiles(assign.value, loaded, integrator, baseDir);
        }
    }
}
} // namespace

namespace {

using ActionOverrides =
    std::map<std::size_t, std::map<std::string, std::string>>;

double parseActionOverrideNumber(const std::string& value,
                                 const std::string& key) {
    std::size_t parsed = 0;
    double number = 0.0;
    try {
        number = std::stod(value, &parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "action override '" + key + "' must be a finite number");
    }
    if (parsed != value.size() || !std::isfinite(number)) {
        throw std::invalid_argument(
            "action override '" + key + "' must be a finite number");
    }
    return number;
}

class ScopedActionOverrides {
public:
    ScopedActionOverrides(Model& model, const ActionOverrides& overrides)
        : model_(model) {
        auto& actions = model_.getActions();
        const std::set<std::string> simulationActions = {
            "simulate", "simulate_ode", "simulate_ssa", "simulate_nf",
            "simulate_pla", "simulate_ps", "simulate_psa"};
        const std::set<std::string> supportedKeys = {
            "t_start", "t_end", "n_steps"};

        for (const auto& [index, values] : overrides) {
            if (index >= actions.size()) {
                throw std::invalid_argument(
                    "action override index is outside the model action list");
            }
            std::string actionName = actions[index].name;
            std::transform(actionName.begin(), actionName.end(), actionName.begin(),
                           [](unsigned char value) {
                               return static_cast<char>(std::tolower(value));
                           });
            if (simulationActions.find(actionName) == simulationActions.end()) {
                throw std::invalid_argument(
                    "time overrides are only supported for simulation actions");
            }

            std::optional<double> start;
            std::optional<double> end;
            for (const auto& [key, value] : values) {
                if (supportedKeys.find(key) == supportedKeys.end()) {
                    throw std::invalid_argument(
                        "unsupported action override key: " + key);
                }
                if (key == "t_start") {
                    start = parseActionOverrideNumber(value, key);
                } else if (key == "t_end") {
                    end = parseActionOverrideNumber(value, key);
                } else if (key == "n_steps") {
                    const double count = parseActionOverrideNumber(value, key);
                    if (count < 1.0 || std::floor(count) != count ||
                        count > static_cast<double>(kMaxSimSteps)) {
                        throw std::invalid_argument(
                            "action override 'n_steps' must be a positive integer within supported range");
                    }
                }
                const auto original = actions[index].arguments.find(key);
                changes_.push_back({
                    index,
                    key,
                    original == actions[index].arguments.end()
                        ? std::nullopt
                        : std::optional<std::string>(original->second)});
            }
            if (start.has_value() && end.has_value() && *end < *start) {
                throw std::invalid_argument(
                    "action override 't_end' must be greater than or equal to 't_start'");
            }
        }

        try {
            for (const auto& [index, values] : overrides) {
                for (const auto& [key, value] : values) {
                    actions[index].arguments[key] = value;
                }
            }
        } catch (...) {
            restore();
            throw;
        }
    }

    ScopedActionOverrides(const ScopedActionOverrides&) = delete;
    ScopedActionOverrides& operator=(const ScopedActionOverrides&) = delete;

    ~ScopedActionOverrides() { restore(); }

private:
    struct Change {
        std::size_t index;
        std::string key;
        std::optional<std::string> original;
    };

    void restore() noexcept {
        auto& actions = model_.getActions();
        for (auto change = changes_.rbegin(); change != changes_.rend(); ++change) {
            if (change->index >= actions.size()) {
                continue;
            }
            if (change->original.has_value()) {
                actions[change->index].arguments[change->key] = *change->original;
            } else {
                actions[change->index].arguments.erase(change->key);
            }
        }
        changes_.clear();
    }

    Model& model_;
    std::vector<Change> changes_;
};

bool isResultFunction(const std::string& name) {
    return !name.empty() && name.front() != '_' &&
           name.rfind("__assign_rule__", 0) != 0 &&
           name.rfind("__rate_rule_in_", 0) != 0 &&
           name.rfind("__rate_rule_out_", 0) != 0 &&
           name.rfind("__rate_rule__", 0) != 0 &&
           name.rfind("__rate_rule_pos__", 0) != 0 &&
           name.rfind("__rate_rule_neg__", 0) != 0;
}

py::dict result_to_dict(const OdeResult& result, const Model& model) {
    py::dict d;

    // Time array
    py::array_t<double> time_arr(result.timePoints.size());
    auto time_buf = time_arr.mutable_unchecked<1>();
    for (size_t i = 0; i < result.timePoints.size(); ++i) {
        time_buf(i) = result.timePoints[i];
    }
    d["time"] = time_arr;

    // Concentrations: (n_steps × n_species)
    if (!result.concentrations.empty()) {
        size_t n_steps = result.concentrations.size();
        size_t n_species = result.concentrations[0].size();
        py::array_t<double> conc({n_steps, n_species});
        auto conc_buf = conc.mutable_unchecked<2>();
        for (size_t i = 0; i < n_steps; ++i) {
            for (size_t j = 0; j < n_species; ++j) {
                conc_buf(i, j) = result.concentrations[i][j];
            }
        }
        d["concentrations"] = conc;
    }

    // Observables: dict of name → numpy array
    if (!result.observables.empty()) {
        py::dict obs_dict;
        const auto& obs_defs = model.getObservables();
        size_t n_steps = result.observables.size();
        size_t n_obs = result.observables.empty() ? 0 : result.observables[0].size();

        for (size_t j = 0; j < n_obs && j < obs_defs.size(); ++j) {
            py::array_t<double> obs_arr(n_steps);
            auto obs_buf = obs_arr.mutable_unchecked<1>();
            for (size_t i = 0; i < n_steps; ++i) {
                obs_buf(i) = result.observables[i][j];
            }
            obs_dict[py::cast(obs_defs[j].getName())] = obs_arr;
        }
        d["observables"] = obs_dict;
    }

    // Zero-argument BNGL functions are algebraic model outputs as well as
    // rate-law helpers.  Expose them separately so an SBML assignment rule
    // lowered from a species can still be compared on the same time grid.
    if (!result.functions.empty()) {
        py::dict function_dict;
        std::size_t function_index = 0;
        for (const auto& function : model.getFunctions()) {
            if (function.getArgs().empty() && isResultFunction(function.getName())) {
                if (function_index >= result.functions.front().size()) break;
                py::array_t<double> function_arr(result.functions.size());
                auto function_buf = function_arr.mutable_unchecked<1>();
                for (std::size_t i = 0; i < result.functions.size(); ++i) {
                    if (function_index < result.functions[i].size()) {
                        function_buf(i) = result.functions[i][function_index];
                    } else {
                        function_buf(i) = 0.0;
                    }
                }
                function_dict[py::cast(function.getName())] = function_arr;
                ++function_index;
            }
        }
        if (function_dict.size() > 0) {
            d["functions"] = function_dict;
        }
    }

    // Device attribution: only set when an accelerator actually produced the
    // result. CPU/native results keep the field absent so callers cannot claim
    // a device execution that did not happen.
    if (result.idaConstraintStats) {
        const auto& stats = *result.idaConstraintStats;
        py::dict info;
        info["mode"] = stats.mode;
        info["setups"] = stats.setups;
        info["identity_setups"] = stats.identitySetups;
        info["solves"] = stats.solves;
        info["analytic_jv_calls"] = stats.analyticJvCalls;
        d["ida_constraint_stats"] = info;
    }
    if (!result.backend.empty()) d["backend"] = result.backend;

    // Batch SSA fields (populated only when opts.batchSize > 0)
    d["batch_size"] = result.batchSize;
    if (result.batchSize > 0 && !result.batchObsStdDevs.empty()) {
        py::dict std_dict;
        const auto& obs_defs = model.getObservables();
        size_t n_steps = result.batchObsStdDevs.size();
        size_t n_obs   = result.batchObsStdDevs.empty() ? 0 : result.batchObsStdDevs[0].size();
        for (size_t j = 0; j < n_obs && j < obs_defs.size(); ++j) {
            py::array_t<double> sd_arr(n_steps);
            auto sd_buf = sd_arr.mutable_unchecked<1>();
            for (size_t i = 0; i < n_steps; ++i)
                sd_buf(i) = result.batchObsStdDevs[i][j];
            std_dict[py::cast(obs_defs[j].getName())] = sd_arr;
        }
        d["batch_std_devs"] = std_dict;
    }

    return d;
}
py::dict metrics_to_dict(const BatchSsaMetrics& m) {
    py::dict d;
    d["batch_size"] = m.batchSize;
    d["total_events"] = m.totalEvents;
    d["model_prep_time_ms"] = m.modelPrepTimeMs;
    d["h2d_transfer_ms"] = m.hostToDeviceTransferMs;
    d["sim_time_ms"] = m.simulationTimeMs;
    d["d2h_transfer_ms"] = m.deviceToHostTransferMs;
    d["total_wall_time_ms"] = m.totalWallTimeMs;
    d["trajectories_per_sec_sim"] = m.trajectoriesPerSecSim;
    d["trajectories_per_sec_total"] = m.trajectoriesPerSecTotal;
    d["events_per_sec_sim"] = m.eventsPerSecSim;
    d["events_per_sec_total"] = m.eventsPerSecTotal;
    d["memory_usage_bytes"] = m.memoryUsageBytes;

    const size_t numTimeSteps = !m.timePointsDouble.empty()
        ? m.timePointsDouble.size()
        : m.timePoints.size();
    py::array_t<double> times(numTimeSteps);
    auto tb = times.mutable_unchecked<1>();
    if (!m.timePointsDouble.empty()) {
        for (size_t i = 0; i < numTimeSteps; ++i) tb(i) = m.timePointsDouble[i];
    } else {
        for (size_t i = 0; i < numTimeSteps; ++i) tb(i) = static_cast<double>(m.timePoints[i]);
    }
    d["time"] = times;

    py::dict obs_means;
    py::dict obs_stds;
    const bool useDoubleMeans = !m.meanObservables.empty();
    const bool useDoubleStds = !m.stdObservables.empty();
    const size_t obsSteps = useDoubleMeans ? m.meanObservables.size() : m.observableMeans.size();
    for (size_t g = 0; g < m.observableNames.size(); ++g) {
        py::array_t<double> m_arr(obsSteps);
        py::array_t<double> s_arr(obsSteps);
        auto mb = m_arr.mutable_unchecked<1>();
        auto sb = s_arr.mutable_unchecked<1>();
        for (size_t step = 0; step < obsSteps; ++step) {
            mb(step) = useDoubleMeans
                ? m.meanObservables[step][g]
                : static_cast<double>(m.observableMeans[step][g]);
            sb(step) = (useDoubleStds && step < m.stdObservables.size())
                ? m.stdObservables[step][g]
                : (step < m.observableStdDevs.size()
                       ? static_cast<double>(m.observableStdDevs[step][g])
                       : 0.0);
        }
        obs_means[py::cast(m.observableNames[g])] = m_arr;
        obs_stds[py::cast(m.observableNames[g])] = s_arr;
    }
    d["observable_means"] = obs_means;
    d["observable_stds"] = obs_stds;

    if (!m.finalObservables.empty() && !m.observableNames.empty()) {
        size_t B = m.batchSize;
        size_t G = m.observableNames.size();
        py::array_t<float> f_obs({B, G});
        auto fb = f_obs.mutable_unchecked<2>();
        for (size_t b = 0; b < B; ++b) {
            for (size_t g = 0; g < G; ++g) {
                fb(b, g) = m.finalObservables[b * G + g];
            }
        }
        d["final_observables"] = f_obs;
        py::list names;
        for (const auto& name : m.observableNames) names.append(name);
        d["observable_names"] = names;
    }

    if (!m.finalSpecies.empty() && m.batchSize > 0) {
        size_t B = m.batchSize;
        size_t S = m.finalSpecies.size() / B;
        bool hasFractional = false;
        if (m.finalSpeciesDouble.size() == m.finalSpecies.size()) {
            for (double v : m.finalSpeciesDouble) {
                if (std::isfinite(v) && std::trunc(v) != v) {
                    hasFractional = true;
                    break;
                }
            }
        }
        if (hasFractional) {
            py::array_t<double> f_spec({B, S});
            auto sb = f_spec.mutable_unchecked<2>();
            for (size_t b = 0; b < B; ++b) {
                for (size_t s = 0; s < S; ++s) {
                    sb(b, s) = m.finalSpeciesDouble[b * S + s];
                }
            }
            d["final_species"] = f_spec;
        } else {
            py::array_t<int32_t> f_spec({B, S});
            auto sb = f_spec.mutable_unchecked<2>();
            for (size_t b = 0; b < B; ++b) {
                for (size_t s = 0; s < S; ++s) {
                    sb(b, s) = m.finalSpecies[b * S + s];
                }
            }
            d["final_species"] = f_spec;
        }
    }

    py::array_t<uint32_t> ev_counts(m.trajectoryEventCounts.size());
    auto eb = ev_counts.mutable_unchecked<1>();
    for (size_t i = 0; i < m.trajectoryEventCounts.size(); ++i) eb(i) = m.trajectoryEventCounts[i];
    d["event_counts"] = ev_counts;

    return d;
}

} // namespace

void bind_engine(py::module_& m) {

    py::class_<GeneratedNetwork>(m, "GeneratedNetwork")
        .def_property_readonly("num_species", [](const GeneratedNetwork& gn) {
            return gn.species.size();
        })
        .def_property_readonly("num_reactions", [](const GeneratedNetwork& gn) {
            return gn.reactions.size();
        })
        .def_property_readonly("generation_converged", [](const GeneratedNetwork& gn) {
            return gn.generationConverged;
        }, "Whether network expansion reached a fixed point before its iteration limit")
        .def_property_readonly("generation_pruned_species", [](const GeneratedNetwork& gn) {
            return gn.generationPrunedSpecies;
        }, "Whether max_agg or max_stoich rejected a candidate species")
        .def_property_readonly("species_names", [](const GeneratedNetwork& gn) {
            std::vector<std::string> names;
            for (const auto& sp : gn.species.all()) {
                // The BNG2-canonical identity keeps the species compartment,
                // so species that differ only by compartment stay distinct.
                names.push_back(sp.canonicalName());
            }
            return names;
        })
        .def_property_readonly("reaction_strings", [](const GeneratedNetwork& gn) {
            std::vector<std::string> strs;
            for (const auto& rxn : gn.reactions.all()) {
                strs.push_back(rxn.getLabel());
            }
            return strs;
        })
        .def_property_readonly("reaction_participants", [](const GeneratedNetwork& gn) {
            std::vector<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>>
                participants;
            participants.reserve(gn.reactions.size());
            for (const auto& reaction : gn.reactions.all()) {
                participants.emplace_back(
                    reaction.getReactants(), reaction.getProducts());
            }
            return participants;
        }, "Reactant and product species indices for each generated reaction, in network order")
        .def_property_readonly("reaction_rate_laws", [](const GeneratedNetwork& gn) {
            std::vector<std::string> laws;
            laws.reserve(gn.reactions.size());
            for (const auto& rxn : gn.reactions.all()) {
                laws.push_back(rxn.getRateLaw());
            }
            return laws;
        }, "Rate law expression string for each generated reaction, in network order")
        .def_property_readonly("reaction_factors", [](const GeneratedNetwork& gn) {
            std::vector<double> factors;
            factors.reserve(gn.reactions.size());
            for (const auto& rxn : gn.reactions.all()) {
                factors.push_back(rxn.getFactor());
            }
            return factors;
        }, "Multiplicative statistical/symmetry factor for each generated reaction, in network order")
        .def_property_readonly("reaction_rules", [](const GeneratedNetwork& gn) {
            std::vector<std::string> rules;
            rules.reserve(gn.reactions.size());
            for (const auto& rxn : gn.reactions.all()) {
                rules.push_back(rxn.getOriginRuleName());
            }
            return rules;
        }, "Origin rule name for each generated reaction, in network order")
        .def_property_readonly("reaction_origin_rules", [](const GeneratedNetwork& gn) {
            std::vector<std::vector<std::string>> origins;
            origins.reserve(gn.reactions.size());
            for (const auto& rxn : gn.reactions.all()) {
                const auto& names = rxn.getOriginRuleNames();
                if (!names.empty()) {
                    origins.push_back(names);
                } else if (!rxn.getOriginRuleName().empty()) {
                    origins.push_back({rxn.getOriginRuleName()});
                } else {
                    origins.emplace_back();
                }
            }
            return origins;
        }, "All contributing origin rule names for each generated reaction, preserving merged rules")
        .def_property_readonly("reaction_flags", [](const GeneratedNetwork& gn) {
            std::vector<std::tuple<bool, bool, bool, bool>> flags;
            flags.reserve(gn.reactions.size());
            for (const auto& rxn : gn.reactions.all()) {
                flags.emplace_back(
                    rxn.isNonConsuming(),
                    rxn.isAbsoluteFlux(),
                    rxn.isTotalRate(),
                    rxn.getDelayExpression().has_value());
            }
            return flags;
        }, "Per-reaction flags (is_non_consuming, is_absolute_flux, is_total_rate, has_delay)")
        .def_property_readonly("species_compartments", [](const GeneratedNetwork& gn) {
            std::vector<std::string> comps;
            comps.reserve(gn.species.size());
            for (const auto& sp : gn.species.all()) {
                comps.push_back(sp.getCompartment());
            }
            return comps;
        }, "Compartment name (empty string if none) for each generated species")
        .def_property_readonly("species_is_constant", [](const GeneratedNetwork& gn) {
            std::vector<bool> flags;
            flags.reserve(gn.species.size());
            for (const auto& sp : gn.species.all()) {
                flags.push_back(sp.isConstant());
            }
            return flags;
        }, "Whether each generated species is a constant/clamped species ($X)")
        .def_property_readonly("species_initial_amounts", [](const GeneratedNetwork& gn) {
            std::vector<double> amounts;
            amounts.reserve(gn.species.size());
            for (const auto& sp : gn.species.all()) {
                amounts.push_back(sp.getAmount());
            }
            return amounts;
        }, "Initial amount for each generated species")
        .def_property_readonly("species_molecule_stoichiometry", [](const GeneratedNetwork& gn) {
            std::vector<std::map<std::string, std::size_t>> stoich;
            stoich.reserve(gn.species.size());
            for (const auto& sp : gn.species.all()) {
                stoich.push_back(sp.getSpeciesGraph().stoichiometry());
            }
            return stoich;
        }, "Molecule-type stoichiometry map {molecule_name: count} for each generated species")
        .def_property_readonly("seed_species_indices", [](const GeneratedNetwork& gn) {
            return gn.seedSpeciesIndices;
        }, "Generated species index corresponding to each model seed species")
        .def_property_readonly("stoichiometric_matrix", [](const GeneratedNetwork& gn) {
            const auto speciesCount = static_cast<py::ssize_t>(gn.species.size());
            const auto reactionCount = static_cast<py::ssize_t>(gn.reactions.size());
            py::array_t<std::int64_t> matrix({speciesCount, reactionCount});
            auto entries = matrix.mutable_unchecked<2>();
            for (py::ssize_t species = 0; species < speciesCount; ++species) {
                for (py::ssize_t reaction = 0; reaction < reactionCount; ++reaction) {
                    entries(species, reaction) = 0;
                }
            }

            for (std::size_t reactionIndex = 0;
                 reactionIndex < gn.reactions.size(); ++reactionIndex) {
                const auto& reaction = gn.reactions.all()[reactionIndex];
                for (const auto speciesIndex : reaction.getReactants()) {
                    if (speciesIndex >= gn.species.size()) {
                        throw std::logic_error(
                            "generated reaction references an unknown reactant species");
                    }
                    --entries(static_cast<py::ssize_t>(speciesIndex),
                              static_cast<py::ssize_t>(reactionIndex));
                }
                for (const auto speciesIndex : reaction.getProducts()) {
                    if (speciesIndex >= gn.species.size()) {
                        throw std::logic_error(
                            "generated reaction references an unknown product species");
                    }
                    ++entries(static_cast<py::ssize_t>(speciesIndex),
                              static_cast<py::ssize_t>(reactionIndex));
                }
            }
            return matrix;
        }, "Dense integer matrix N[species, reaction] = products - reactants")
        .def("__repr__", [](const GeneratedNetwork& gn) {
            return "<GeneratedNetwork species=" + std::to_string(gn.species.size()) +
                   " reactions=" + std::to_string(gn.reactions.size()) + ">";
        });

    py::class_<OdeOptions>(m, "OdeOptions")
        .def(py::init<>())
        .def_readwrite("t_start", &OdeOptions::tStart)
        .def_readwrite("t_end", &OdeOptions::tEnd)
        .def_readwrite("n_steps", &OdeOptions::nSteps)
        .def_readwrite("rtol", &OdeOptions::rtol)
        .def_readwrite("atol", &OdeOptions::atol)
        .def_readwrite("method", &OdeOptions::method)
        .def_readwrite("max_step", &OdeOptions::maxStep)
        .def_readwrite("max_num_steps", &OdeOptions::maxNumSteps)
        .def_readwrite("steady_state", &OdeOptions::steadyState)
        .def_readwrite("steady_state_tol", &OdeOptions::steadyStateTol)
        .def_readwrite("stop_if", &OdeOptions::stopIf)
        .def_readwrite("sample_times", &OdeOptions::sampleTimes)
        .def_readwrite("max_sim_steps", &OdeOptions::maxSimSteps)
        .def_readwrite("output_step_interval", &OdeOptions::outputStepInterval)
        .def_readwrite("sparse", &OdeOptions::sparse)
        .def_readwrite("ida_constraint_preconditioner", &OdeOptions::idaConstraintPreconditioner)
        .def_readwrite("check_product_scale", &OdeOptions::checkProductScale)
        .def_readwrite("enforce_nonnegative", &OdeOptions::enforceNonnegative)
        .def_readwrite("continue_simulation", &OdeOptions::continueSimulation)
        .def_readwrite("batch_size", &OdeOptions::batchSize,
            "Number of independent SSA trajectories to run in batch mode (0 = single trajectory)")
        .def_readwrite("batch_gpu_preferred", &OdeOptions::batchGpuPreferred,
            "Try GPU first when running batch SSA; silently fall back to CPU thread pool on failure");

    m.def("generate_network", [](Model& model, size_t max_iter) {
        py::gil_scoped_release release;
        NetworkGenerator gen(model);
        return gen.generateNative(max_iter);
    }, py::arg("model"), py::arg("max_iter") = 100,
       "Generate the reaction network from a model");

    m.def("observable_species_weights", [](const Model& model, const GeneratedNetwork& network) {
        const bng::compile::CompiledModel compiledModel(model);
        const ObservableProjection projection(compiledModel);
        std::vector<std::tuple<std::string, std::string, std::vector<std::pair<std::size_t, int>>>> result;
        result.reserve(projection.size());
        const auto& modelObservables = model.getObservables();
        for (std::size_t obsIdx = 0; obsIdx < projection.size(); ++obsIdx) {
            const auto& sourceObs = modelObservables.at(obsIdx);
            const auto& indexedWeights = sourceObs.getIndexedSpeciesWeights();
            std::vector<int> directWeights;
            if (indexedWeights.has_value()) {
                directWeights.resize(network.species.size(), 0);
                for (const auto& [speciesIndex, weight] : *indexedWeights) {
                    if (speciesIndex >= network.species.size()) {
                        throw std::runtime_error(
                            "Indexed observable '" + sourceObs.getName() +
                            "' references species index " + std::to_string(speciesIndex) +
                            " outside the generated network");
                    }
                    if (!std::isfinite(weight) || weight < 0.0 ||
                        std::floor(weight) != weight ||
                        weight > static_cast<double>(std::numeric_limits<int>::max())) {
                        throw std::runtime_error(
                            "Indexed observable '" + sourceObs.getName() +
                            "' has a weight that is not a nonnegative integer");
                    }
                    const auto intWeight = static_cast<int>(weight);
                    if (intWeight > std::numeric_limits<int>::max() - directWeights[speciesIndex]) {
                        throw std::runtime_error(
                            "Indexed observable '" + sourceObs.getName() +
                            "' has a combined weight outside the supported range");
                    }
                    directWeights[speciesIndex] += intWeight;
                }
            }
            std::vector<std::pair<std::size_t, int>> weights;
            for (std::size_t spIdx = 0; spIdx < network.species.size(); ++spIdx) {
                const auto& sp = network.species.get(spIdx);
                const int w = indexedWeights.has_value()
                    ? directWeights[spIdx]
                    : projection.weight(obsIdx, sp.getSpeciesGraph().getGraph(), sp.getCompartment());
                if (w != 0) {
                    weights.emplace_back(spIdx, w);
                }
            }
            result.emplace_back(sourceObs.getName(), sourceObs.getType(), std::move(weights));
        }
        return result;
    }, py::arg("model"), py::arg("network"),
       "Compute exact (name, type, [(species_index, weight), ...]) observable projections for a generated network");

    m.def("reset_simulation", [](GeneratedNetwork& network) {
        network.resetSimulationSession();
    }, py::arg("network"),
       "Clear the native trajectory history, pending completions, and random stream");

    m.def("continue_simulation_from", [](const GeneratedNetwork& previous,
                                          GeneratedNetwork& regenerated) {
        auto session = previous.snapshotSimulationSession();
        if (session.state.size() == regenerated.species.size()) {
            session.initialState = session.state;
            session.networkAmountVersions.resize(regenerated.species.size());
            for (std::size_t i = 0; i < regenerated.species.size(); ++i) {
                regenerated.species.get(i).setAmount(session.state[i]);
                session.networkAmountVersions[i] =
                    regenerated.species.get(i).getAmountVersion();
            }
        }
        regenerated.replaceSimulationSession(std::move(session));
    }, py::arg("previous"), py::arg("regenerated"),
       "Carry a successful native trajectory into a regenerated network");

    m.def("jax_ode_flatten", [](Model& model, GeneratedNetwork& network,
                                const std::vector<std::pair<std::string, std::string>>& algebraic_rules,
                                const std::string& source_path) {
        bng::compile::requireNoNativeEvents(model, "JAX ODE flattening");
        bng::engine::requireNoDelayedSemantics(model, network, "JAX ODE flattening");
        if (!algebraic_rules.empty()) {
            throw std::runtime_error(
                "SBML algebraic rules are not supported by JAX ODE flattening");
        }
        for (const auto& func : model.getFunctions()) {
            if (func.getName().rfind("__algebraic_residual_", 0) == 0) {
                throw std::runtime_error(
                    "SBML algebraic rules are not supported by JAX ODE flattening");
            }
        }
        std::vector<double> initialState;
        std::vector<uint8_t> fixedSpecies;
        std::vector<double> rateConstants;
        std::vector<double> volumeScales;
        std::vector<double> effectiveStatFactors;
        std::vector<uint8_t> totalRates;
        std::vector<uint8_t> absoluteFluxes;
        std::vector<uint8_t> functionalRates;
        std::vector<uint8_t> timeDependentRates;
        std::vector<std::size_t> reactantOffsets{0};
        std::vector<std::size_t> reactantSpecies;
        std::vector<std::size_t> productOffsets{0};
        std::vector<std::size_t> productSpecies;
        std::vector<std::string> groupNames;
        std::vector<std::size_t> groupOffsets{0};
        std::vector<std::size_t> groupSpecies;
        std::vector<double> groupWeights;

        {
            py::gil_scoped_release release;
            OdeIntegrator integrator(model, network);
            loadModelTfunFiles(integrator, model, source_path);
            const auto& compiledReactions = integrator.getCompiledReactions();
            const auto& fixed = integrator.getFixedSpecies();
            const auto& groups = integrator.getCompiledGroups();
            const auto& rawReactions = network.reactions.all();
            initialState.reserve(network.species.size());
            fixedSpecies.reserve(network.species.size());
            for (std::size_t i = 0; i < network.species.size(); ++i) {
                initialState.push_back(network.species.get(i).getAmount());
                fixedSpecies.push_back(fixed[i] ? 1 : 0);
            }

            rateConstants.reserve(compiledReactions.size());
            volumeScales.reserve(compiledReactions.size());
            effectiveStatFactors.reserve(compiledReactions.size());
            totalRates.reserve(compiledReactions.size());
            absoluteFluxes.reserve(compiledReactions.size());
            functionalRates.reserve(compiledReactions.size());
            timeDependentRates.reserve(compiledReactions.size());
            for (std::size_t i = 0; i < compiledReactions.size(); ++i) {
                const auto& reaction = compiledReactions[i];
                const bool authoredTotalRate = (i < rawReactions.size()) &&
                    bng::compile::isTotalRateReaction(model, rawReactions[i].getOriginRuleName());
                const bool authoredAbsoluteFlux = (i < rawReactions.size()) &&
                    bng::compile::isAbsoluteFluxReaction(model, rawReactions[i]);
                double volScale = 1.0;
                if (!authoredTotalRate && !authoredAbsoluteFlux &&
                    i < rawReactions.size()) {
                    const auto unitFactor =
                        bng::io::NetWriter::computeUnitConversionFactor(
                            rawReactions[i], model, network);
                    if (unitFactor.has_value()) {
                        volScale = *unitFactor;
                    }
                }
                const double effStat = (reaction.isTotalRate || reaction.isAbsoluteFlux)
                    ? 1.0
                    : (reaction.statFactor * volScale);
                rateConstants.push_back(reaction.rateConstant);
                volumeScales.push_back(volScale);
                effectiveStatFactors.push_back(effStat);
                totalRates.push_back(reaction.isTotalRate ? 1 : 0);
                absoluteFluxes.push_back(reaction.isAbsoluteFlux ? 1 : 0);
                functionalRates.push_back(reaction.isFunctional ? 1 : 0);
                timeDependentRates.push_back(reaction.isTimeDependent ? 1 : 0);
                reactantSpecies.insert(
                    reactantSpecies.end(), reaction.reactantIndices.begin(),
                    reaction.reactantIndices.end());
                reactantOffsets.push_back(reactantSpecies.size());
                productSpecies.insert(
                    productSpecies.end(), reaction.productIndices.begin(),
                    reaction.productIndices.end());
                productOffsets.push_back(productSpecies.size());
            }

            groupNames.reserve(groups.size());
            for (const auto& group : groups) {
                groupNames.push_back(group.name);
                for (const auto& [speciesIdx, weight] : group.entries) {
                    groupSpecies.push_back(speciesIdx);
                    groupWeights.push_back(weight);
                }
                groupOffsets.push_back(groupSpecies.size());
            }
        }

        py::dict result;
        result["num_species"] = network.species.size();
        result["initial_state"] = vector_to_array(initialState);
        result["fixed_species"] = vector_to_array(fixedSpecies);
        result["rate_constants"] = vector_to_array(rateConstants);
        result["volume_scales"] = vector_to_array(volumeScales);
        result["effective_stat_factors"] = vector_to_array(effectiveStatFactors);
        result["total_rate"] = vector_to_array(totalRates);
        result["absolute_flux"] = vector_to_array(absoluteFluxes);
        result["functional_rates"] = vector_to_array(functionalRates);
        result["time_dependent_rates"] = vector_to_array(timeDependentRates);
        result["reactant_offsets"] = vector_to_array(reactantOffsets);
        result["reactant_species"] = vector_to_array(reactantSpecies);
        result["product_offsets"] = vector_to_array(productOffsets);
        result["product_species"] = vector_to_array(productSpecies);
        result["group_names"] = py::cast(groupNames);
        result["group_offsets"] = vector_to_array(groupOffsets);
        result["group_species"] = vector_to_array(groupSpecies);
        result["group_weights"] = vector_to_array(groupWeights);
        return result;
    }, py::arg("model"), py::arg("network"),
       py::arg("algebraic_rules") = std::vector<std::pair<std::string, std::string>>{},
       py::arg("source_path") = std::string(),
       "Export the native compiled ODE reaction data used by the optional JAX ODE backend");

    // Private validation hook: parity tests need the engine's instantaneous
    // derivative at arbitrary documented states, without inferring it from a
    // short integration step. Keep this out of the supported Python API.
    m.def("_validation_ode_rhs", [](Model& model,
                                    GeneratedNetwork& network,
                                    double time,
                                    const std::vector<double>& state,
                                    const std::string& source_path) {
        if (state.size() != network.species.size()) {
            throw std::invalid_argument(
                "RHS state length must match generated network species count");
        }
        std::vector<double> derivative(state.size(), 0.0);
        py::gil_scoped_release release;
        OdeIntegrator integrator(model, network);
        loadModelTfunFiles(integrator, model, source_path);
        integrator.derivs(time, state.data(), derivative.data());
        return derivative;
    }, py::arg("model"), py::arg("network"), py::arg("time"), py::arg("state"),
       py::arg("source_path") = std::string(),
       "Internal parity-validation hook for instantaneous ODE derivatives");

    // Private validation hook: return the engine's compiled per-reaction
    // coefficients before mass-action species factors are applied.
    m.def("_validation_ode_rate_coefficients", [](Model& model,
                                                  GeneratedNetwork& network,
                                                  double time,
                                                  const std::vector<double>& state,
                                                  const std::string& source_path) {
        if (state.size() != network.species.size()) {
            throw std::invalid_argument(
                "rate state length must match generated network species count");
        }
        py::gil_scoped_release release;
        OdeIntegrator integrator(model, network);
        loadModelTfunFiles(integrator, model, source_path);
        return integrator.evaluateRateCoefficients(time, state.data());
    }, py::arg("model"), py::arg("network"), py::arg("time"), py::arg("state"),
       py::arg("source_path") = std::string(),
       "Internal parity-validation hook for compiled per-reaction rate coefficients");

    m.def("simulate_ode", [](Model& model, GeneratedNetwork& network,
                             double t_end, int n_steps, double t_start,
                             double rtol, double atol, const std::string& method,
                             double max_step, bool steady_state,
                             double steady_state_tol, const std::string& stop_if,
                             const std::vector<double>& sample_times,
                             std::size_t max_sim_steps,
                             std::size_t output_step_interval, bool sparse,
                             double check_product_scale,
                             bool continue_simulation,
                             bool fresh_from_initial_state,
                             const std::vector<std::pair<std::string, std::string>>& algebraic_rules,
                             std::int64_t seed,
                             const std::string& source_path,
                             std::size_t max_num_steps, bool ida_constraint_preconditioner) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        if (const auto decision = bng::compile::positiveToleranceError(rtol)) {
            throw std::invalid_argument("rtol " + *decision);
        }
        if (const auto decision = bng::compile::positiveToleranceError(atol)) {
            throw std::invalid_argument("atol " + *decision);
        }
        if (const auto decision = bng::compile::positiveToleranceError(steady_state_tol)) {
            throw std::invalid_argument("steady_state_tol " + *decision);
        }
        if (!std::isfinite(max_step) || max_step < 0.0) {
            throw std::invalid_argument("max_step must be finite and non-negative");
        }
        const unsigned int validatedSeed = requireValidSeed(seed);
        if (max_sim_steps > 0 || output_step_interval > 0) {
            throw std::runtime_error(
                "max_sim_steps and output_step_interval are supported only "
                "for simulate_ssa");
        }
        py::gil_scoped_release release;

        auto t_entry = std::chrono::steady_clock::now();

        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.rtol = rtol;
        opts.atol = atol;
        opts.method = method;
        opts.seed = validatedSeed;
        opts.maxStep = max_step;
        opts.maxNumSteps = max_num_steps;
        opts.steadyState = steady_state;
        opts.steadyStateTol = steady_state_tol;
        opts.stopIf = stop_if;
        opts.sampleTimes = sample_times;
        opts.maxSimSteps = max_sim_steps;
        opts.outputStepInterval = output_step_interval;
        opts.sparse = sparse;
        opts.idaConstraintPreconditioner = ida_constraint_preconditioner;
        opts.checkProductScale = check_product_scale;
        opts.continueSimulation = continue_simulation;
        opts.freshFromInitialState = fresh_from_initial_state;
        auto t_opts = std::chrono::steady_clock::now();

        OdeIntegrator integrator(model, network);
        loadModelTfunFiles(integrator, model, source_path);
        integrator.setAlgebraicRules(algebraic_rules);
        auto t_ctor = std::chrono::steady_clock::now();
        const bool probe = probeOn();
        OdeResult result = integrator.integrate(opts);
        if (continue_simulation && !result.concentrations.empty()) {
            const auto& finalState = result.concentrations.back();
            if (finalState.size() == network.species.size()) {
                for (std::size_t i = 0; i < network.species.size(); ++i) {
                    network.species.get(i).setAmount(finalState[i]);
                }
                auto session = network.snapshotSimulationSession();
                if (session.initialized) {
                    session.networkAmountVersions.resize(network.species.size());
                    for (std::size_t i = 0; i < network.species.size(); ++i) {
                        session.networkAmountVersions[i] =
                            network.species.get(i).getAmountVersion();
                    }
                    network.replaceSimulationSession(std::move(session));
                }
            }
        }
        auto t_eng = std::chrono::steady_clock::now();

        py::gil_scoped_acquire acquire;
        auto tp1 = std::chrono::steady_clock::now();
        py::dict d = result_to_dict(result, model);
        if (probe) {
            d["_engine_ms"] = msBetween(t_ctor, t_eng); // integrate only
            d["_opts_ms"] = msBetween(t_entry, t_opts);
            d["_ctor_ms"] = msBetween(t_opts, t_ctor);
            d["_conv_ms"] = msBetween(tp1, std::chrono::steady_clock::now());
        }
        return d;
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("t_start") = 0.0,
        py::arg("rtol") = 1e-8,
        py::arg("atol") = 1e-12,
        py::arg("method") = "cvode",
        py::arg("max_step") = 0.0,
        py::arg("steady_state") = false,
        py::arg("steady_state_tol") = 1e-8,
        py::arg("stop_if") = "",
        py::arg("sample_times") = std::vector<double>{},
        py::arg("max_sim_steps") = 0,
        py::arg("output_step_interval") = 0,
        py::arg("sparse") = false,
        py::arg("check_product_scale") = 0.0,
        py::arg("continue_simulation") = false,
        py::arg("fresh_from_initial_state") = false,
        py::arg("algebraic_rules") = std::vector<std::pair<std::string, std::string>>{},
        py::arg("seed") = 0,
        py::arg("source_path") = std::string(),
        py::arg("max_num_steps") = 0,
        py::arg("ida_constraint_preconditioner") = false,
        "Run ODE simulation on a generated network");

    m.def("simulate_ssa", [](Model& model, GeneratedNetwork& network,
                             double t_end, int n_steps, double t_start, std::int64_t seed,
                             const std::string& stop_if,
                             const std::vector<double>& sample_times,
                             std::size_t max_sim_steps,
                             std::size_t output_step_interval,
                             std::size_t batch_size,
                             bool batch_gpu_preferred,
                             const std::string& batch_gpu_backend,
                             bool continue_simulation,
                             bool fresh_from_initial_state,
                             const std::string& source_path) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        validateBatchSize(batch_size);
        unsigned int effectiveSeed = requireValidSeed(seed);
        if (batch_size > 0 && output_step_interval > 0) {
            throw std::invalid_argument(
                "output_step_interval is not supported in batch SSA mode (batch_size > 0)");
        }
        if (batch_size > 0 && effectiveSeed == 0u) {
            std::random_device rd;
            effectiveSeed = rd();
            if (effectiveSeed == 0u) effectiveSeed = 1u;
        }
        py::gil_scoped_release release;

        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.method = "ssa";
        opts.seed = effectiveSeed;
        opts.stopIf = stop_if;
        opts.sampleTimes = sample_times;
        opts.maxSimSteps = max_sim_steps;
        opts.outputStepInterval = output_step_interval;
        opts.batchSize = batch_size;
        opts.batchGpuPreferred = batch_gpu_preferred;
        opts.batchGpuBackend = batch_gpu_backend;
        opts.continueSimulation = continue_simulation;
        opts.freshFromInitialState = fresh_from_initial_state;

        OdeIntegrator integrator(model, network);
        loadModelTfunFiles(integrator, model, source_path);
        OdeResult result = integrator.integrate(opts);
        if (continue_simulation && !result.concentrations.empty()) {
            const auto& finalState = result.concentrations.back();
            if (finalState.size() == network.species.size()) {
                for (std::size_t i = 0; i < network.species.size(); ++i) {
                    network.species.get(i).setAmount(finalState[i]);
                }
                auto session = network.snapshotSimulationSession();
                if (session.initialized) {
                    session.networkAmountVersions.resize(network.species.size());
                    for (std::size_t i = 0; i < network.species.size(); ++i) {
                        session.networkAmountVersions[i] =
                            network.species.get(i).getAmountVersion();
                    }
                    network.replaceSimulationSession(std::move(session));
                }
            }
        }

        py::gil_scoped_acquire acquire;
        return result_to_dict(result, model);
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("t_start") = 0.0,
        py::arg("seed") = 0,
        py::arg("stop_if") = "",
        py::arg("sample_times") = std::vector<double>{},
        py::arg("max_sim_steps") = 0,
        py::arg("output_step_interval") = 0,
        py::arg("batch_size") = static_cast<std::size_t>(0),
        py::arg("batch_gpu_preferred") = true,
        py::arg("batch_gpu_backend") = std::string("auto"),
        py::arg("continue_simulation") = false,
        py::arg("fresh_from_initial_state") = false,
        py::arg("source_path") = std::string(),
        "Run SSA simulation on a generated network. "
        "Set batch_size > 1 to run many independent trajectories and return mean + std-dev trajectories; "
        "uses a GPU backend (CUDA or Metal) when one is available and beneficial, "
        "otherwise the CPU thread pool. batch_gpu_backend selects 'auto', 'cuda', "
        "'metal', or 'none'.");

    m.def("simulate_pla", [](Model& model, GeneratedNetwork& network,
                             double t_end, int n_steps, const std::string& config_str,
                             double t_start, std::int64_t seed,
                             const std::vector<double>& sample_times,
                             const std::string& source_path) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        const unsigned int validatedSeed = requireValidSeed(seed);
        const std::filesystem::path sourceDir =
            resolveTfunSourceDir(model, source_path);
        bng::actions::validateConfinedModelTfunPaths(model, sourceDir);
        py::gil_scoped_release release;

        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.seed = validatedSeed;
        opts.sampleTimes = sample_times;

        PlaConfig config;
        if (!config_str.empty()) {
            config = PlaConfig::parse(config_str);
        }

        PlaSimulator simulator(model, network, sourceDir);
        OdeResult result = simulator.simulate(opts, config);

        py::gil_scoped_acquire acquire;
        return result_to_dict(result, model);
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("config_str") = "",
        py::arg("t_start") = 0.0,
        py::arg("seed") = 0,
        py::arg("sample_times") = std::vector<double>{},
        py::arg("source_path") = std::string(),
        "Run PLA simulation on a generated network");

    m.def("simulate_psa", [](Model& model, GeneratedNetwork& network,
                             double t_end, int n_steps, double poplevel,
                             double t_start, std::int64_t seed,
                             const std::vector<double>& sample_times,
                             py::object check_product_scale,
                             const std::string& source_path) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        const unsigned int validatedSeed = requireValidSeed(seed);
        if (!std::isfinite(poplevel) || poplevel < 0.0) {
            throw std::invalid_argument("poplevel must be finite and non-negative");
        }
        bool pScaleChecker = true;
        if (!check_product_scale.is_none()) {
            if (py::isinstance<py::bool_>(check_product_scale)) {
                pScaleChecker = check_product_scale.cast<bool>();
            } else {
                const double scaleVal = check_product_scale.cast<double>();
                if (!std::isfinite(scaleVal) || scaleVal < 0.0) {
                    throw std::invalid_argument(
                        "check_product_scale must be finite and non-negative");
                }
                pScaleChecker = (scaleVal != 0.0);
            }
        }
        const std::filesystem::path sourceDir =
            resolveTfunSourceDir(model, source_path);
        bng::actions::validateConfinedModelTfunPaths(model, sourceDir);
        py::gil_scoped_release release;

        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.seed = validatedSeed;
        opts.sampleTimes = sample_times;

        PsaSimulator simulator(model, network, sourceDir);
        OdeResult result = simulator.simulate(opts, poplevel, pScaleChecker);

        py::gil_scoped_acquire acquire;
        return result_to_dict(result, model);
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("poplevel") = 100,
        py::arg("t_start") = 0.0,
        py::arg("seed") = 0,
        py::arg("sample_times") = std::vector<double>{},
        py::arg("check_product_scale") = py::none(),
        py::arg("source_path") = std::string(),
        "Run PSA simulation on a generated network");

    // --- Finite backend dispatch (BNGsim canonical backend) ---
    m.def("bngsim_available", []() { return isBngsimAvailable(); },
          "Whether the BNGsim finite backend is available in this build");
    m.def("bngsim_version", []() { return bngsimVersion(); },
          "Pinned BNGsim version/revision or 'unavailable'");
    m.def("bngsim_capabilities", []() {
        py::dict d;
        auto caps = getBngsimCapabilities();
        d["available"] = caps.available;
        d["version"] = caps.version;
        d["supports_ode"] = caps.supportsOde;
        d["supports_ssa"] = caps.supportsSsa;
        d["supports_psa"] = caps.supportsPsa;
        d["supports_pla"] = caps.supportsPla;
        return d;
    }, "BNGsim capability object for the current build");
    m.def("check_bngsim_lowering", [](Model& model, GeneratedNetwork& network) {
        py::dict d;
        auto check = checkBngsimLowering(model, network);
        d["supported"] = check.supported;
        d["blockers"] = check.blockers;
        return d;
    }, py::arg("model"), py::arg("network"),
       "Whether this generated network can be faithfully lowered to BNGsim");
    m.def("simulate_ode_bngsim", [](Model& model, GeneratedNetwork& network,
                                     double t_end, int n_steps, double t_start,
                                     double rtol, double atol, const std::string& method,
                                     double max_step, bool steady_state,
                                     double steady_state_tol, const std::string& stop_if,
                                     const std::vector<double>& sample_times,
                                     std::size_t max_sim_steps,
                                     std::size_t output_step_interval, bool sparse,
                                     double check_product_scale,
                                     std::size_t max_num_steps) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        bng::actions::validateConfinedModelTfunPaths(
            model, resolveTfunSourceDir(model));
        if (const auto decision = bng::compile::positiveToleranceError(rtol)) {
            throw std::invalid_argument("rtol " + *decision);
        }
        if (const auto decision = bng::compile::positiveToleranceError(atol)) {
            throw std::invalid_argument("atol " + *decision);
        }
        if (const auto decision = bng::compile::positiveToleranceError(steady_state_tol)) {
            throw std::invalid_argument("steady_state_tol " + *decision);
        }
        if (!std::isfinite(max_step) || max_step < 0.0) {
            throw std::invalid_argument("max_step must be finite and non-negative");
        }
        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.rtol = rtol;
        opts.atol = atol;
        opts.method = method;
        opts.maxStep = max_step;
        opts.maxNumSteps = max_num_steps;
        opts.steadyState = steady_state;
        opts.steadyStateTol = steady_state_tol;
        opts.stopIf = stop_if;
        opts.sampleTimes = sample_times;
        opts.maxSimSteps = max_sim_steps;
        opts.outputStepInterval = output_step_interval;
        opts.sparse = sparse;
        opts.checkProductScale = check_product_scale;
        py::gil_scoped_release release;
        OdeResult result = simulateFiniteOde(model, network, opts, FiniteBackend::Bngsim);
        py::gil_scoped_acquire acquire;
        py::dict d = result_to_dict(result, model);
        d["backend"] = py::cast(std::string("bngsim"));
        return d;
    }, py::arg("model"), py::arg("network"),
       py::arg("t_end") = 100.0, py::arg("n_steps") = 100,
       py::arg("t_start") = 0.0, py::arg("rtol") = 1e-8, py::arg("atol") = 1e-12,
       py::arg("method") = "cvode", py::arg("max_step") = 0.0,
       py::arg("steady_state") = false, py::arg("steady_state_tol") = 1e-8,
       py::arg("stop_if") = "", py::arg("sample_times") = std::vector<double>{},
       py::arg("max_sim_steps") = 0, py::arg("output_step_interval") = 0,
       py::arg("sparse") = false, py::arg("check_product_scale") = 0.0,
       py::arg("max_num_steps") = 0,
       "Run ODE via the BNGsim backend (fails closed if model not lowerable)");
    m.def("simulate_ssa_bngsim", [](Model& model, GeneratedNetwork& network,
                                     double t_end, int n_steps, double t_start, std::int64_t seed,
                                     const std::string& stop_if,
                                     const std::vector<double>& sample_times,
                                     std::size_t max_sim_steps,
                                     std::size_t output_step_interval) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        const unsigned int validatedSeed = requireValidSeed(seed);
        bng::actions::validateConfinedModelTfunPaths(
            model, resolveTfunSourceDir(model));
        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.method = "ssa";
        opts.seed = validatedSeed;
        opts.stopIf = stop_if;
        opts.sampleTimes = sample_times;
        opts.maxSimSteps = max_sim_steps;
        opts.outputStepInterval = output_step_interval;
        py::gil_scoped_release release;
        OdeResult result = simulateFiniteSsa(model, network, opts, FiniteBackend::Bngsim);
        py::gil_scoped_acquire acquire;
        py::dict d = result_to_dict(result, model);
        d["backend"] = py::cast(std::string("bngsim"));
        return d;
    }, py::arg("model"), py::arg("network"),
       py::arg("t_end") = 100.0, py::arg("n_steps") = 100,
       py::arg("t_start") = 0.0, py::arg("seed") = 0,
       py::arg("stop_if") = "", py::arg("sample_times") = std::vector<double>{},
       py::arg("max_sim_steps") = 0, py::arg("output_step_interval") = 0,
       "Run SSA via the BNGsim backend (fails closed if not lowerable or not wired)");
    m.def("simulate_psa_bngsim", [](Model& model, GeneratedNetwork& network,
                                     double t_end, int n_steps, double poplevel,
                                     double t_start, std::int64_t seed,
                                     const std::string& stop_if,
                                     const std::vector<double>& sample_times,
                                     std::size_t max_sim_steps,
                                     std::size_t output_step_interval) {
        const std::size_t validatedSteps = requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        const unsigned int validatedSeed = requireValidSeed(seed);
        bng::actions::validateConfinedModelTfunPaths(
            model, resolveTfunSourceDir(model));
        if (!std::isfinite(poplevel) || poplevel < 0.0) {
            throw std::invalid_argument("poplevel must be finite and non-negative");
        }
        OdeOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = validatedSteps;
        opts.method = "psa";
        opts.seed = validatedSeed;
        opts.stopIf = stop_if;
        opts.sampleTimes = sample_times;
        opts.maxSimSteps = max_sim_steps;
        opts.outputStepInterval = output_step_interval;
        py::gil_scoped_release release;
        OdeResult result = simulateFinitePsa(
            model, network, opts, poplevel, FiniteBackend::Bngsim, true);
        py::gil_scoped_acquire acquire;
        py::dict d = result_to_dict(result, model);
        d["backend"] = py::cast(std::string("bngsim"));
        return d;
    }, py::arg("model"), py::arg("network"),
       py::arg("t_end") = 100.0, py::arg("n_steps") = 100,
       py::arg("poplevel") = 100.0,
       py::arg("t_start") = 0.0, py::arg("seed") = 0,
       py::arg("stop_if") = "", py::arg("sample_times") = std::vector<double>{},
       py::arg("max_sim_steps") = 0, py::arg("output_step_interval") = 0,
       "Run PSA via the BNGsim backend (fails closed if not lowerable or poplevel <= 1)");

    m.def("gpu_backends", []() {
        py::list out;
        for (const auto& status : gpuBackendInventory()) {
            py::dict entry;
            entry["name"] = status.name;
            entry["compiled"] = status.compiled;
            entry["available"] = status.available;
            entry["detail"] = status.detail;
            out.append(entry);
        }
        return out;
    }, "Report every finite-network batched-SSA GPU backend: whether it was compiled in and whether a usable device is present");

    m.def("gpu_backend_capabilities", []() {
        py::list out;
        for (const auto& status : gpuBackendInventory()) {
            py::dict entry;
            entry["name"] = status.name;
            entry["compiled"] = status.compiled;
            entry["available"] = status.available;
            entry["detail"] = status.detail;
            std::vector<std::string> routes;
            if (status.compiled) routes.emplace_back("finite_batch_ssa");
            if (status.compiled &&
                (status.kind == GpuBackendKind::Metal || status.kind == GpuBackendKind::Cuda)) {
                routes.emplace_back("nfnext_unary_state_change");
                routes.emplace_back("nfnext_graph_corpus");
            }
            entry["implemented_routes"] = py::cast(routes);
            out.append(entry);
        }
        return out;
    }, "Report compiled GPU execution routes and actual device availability.");

    m.def("default_gpu_backend", []() {
        return std::string(gpuBackendName(defaultGpuBackend()));
    }, "Name of the batched-SSA GPU backend that would be used by default ('none' when there is none)");

    m.def("simulate_batch_ssa_cpu", [](Model& model, GeneratedNetwork& network,
                                       std::size_t batch_size, double t_end, int n_steps,
                                       double t_start, uint64_t base_seed, unsigned int threads,
                                       std::size_t max_sim_steps) {
        (void)requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        validateBatchSize(batch_size);
        py::gil_scoped_release release;

        BatchSsaOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = n_steps;
        opts.baseSeed = base_seed;
        opts.batchSize = batch_size;
        opts.maxSimSteps = max_sim_steps;

        CpuBatchSsaSimulator simulator(model, network);
        const bool probe = probeOn();
        auto tp0 = std::chrono::steady_clock::now();
        BatchSsaMetrics metrics = (threads == 1)
            ? simulator.simulateSingleWorker(opts)
            : simulator.simulateMultiCore(opts, threads);
        const double engine_ms = probe ? msSince(tp0) : 0.0;

        py::gil_scoped_acquire acquire;
        auto tp1 = std::chrono::steady_clock::now();
        py::dict d = metrics_to_dict(metrics);
        if (probe) {
            d["_engine_ms"] = engine_ms;
            d["_conv_ms"] = msSince(tp1);
        }
        return d;
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("batch_size") = 1000,
        py::arg("t_end") = 10.0,
        py::arg("n_steps") = 10,
        py::arg("t_start") = 0.0,
        py::arg("base_seed") = 42,
        py::arg("threads") = 1,
        py::arg("max_sim_steps") = 0,
        "Run batched SSA simulation on CPU (single-worker or multi-core)");

    m.def("simulate_batch_ssa_gpu", [](Model& model, GeneratedNetwork& network,
                                       std::size_t batch_size, double t_end, int n_steps,
                                       double t_start, uint64_t base_seed,
                                       std::size_t max_sim_steps,
                                       const std::string& backend) {
        (void)requireNonNegativeSteps(n_steps);
        requireFiniteTimeSpan(t_start, t_end);
        validateBatchSize(batch_size);
        py::gil_scoped_release release;

        // Flatten and validate (fails closed on unsupported rate laws)
        FlattenedReactionNetwork flatNet = FlattenedReactionNetwork::fromModelAndNetwork(model, network);

        BatchSsaOptions opts;
        opts.tStart = t_start;
        opts.tEnd = t_end;
        opts.nSteps = n_steps;
        opts.baseSeed = base_seed;
        opts.batchSize = batch_size;
        opts.maxSimSteps = max_sim_steps;

        auto gpu = makeGpuSsaBackend(gpuBackendFromName(backend), flatNet);
        if (!gpu) {
            throw std::runtime_error(
                "No batched-SSA GPU backend selected (backend='" + backend + "')");
        }
        BatchSsaMetrics metrics = gpu->simulate(flatNet, opts);

        py::gil_scoped_acquire acquire;
        py::dict out = metrics_to_dict(metrics);
        out["backend"] = std::string(gpu->name());
        return out;
    },
        py::arg("model"),
        py::arg("network"),
        py::arg("batch_size") = 1000,
        py::arg("t_end") = 10.0,
        py::arg("n_steps") = 10,
        py::arg("t_start") = 0.0,
        py::arg("base_seed") = 42,
        py::arg("max_sim_steps") = 0,
        py::arg("backend") = std::string("auto"),
        "Run batched SSA on a GPU backend (auto/cuda/metal). Raises when the selected "
        "backend is unavailable; use simulate_batch_ssa_cpu for the CPU pool");
    m.def("execute", [](Model& model, const std::string& source_path, bool verbose,
                         const ActionOverrides& action_overrides) {
        ScopedActionOverrides scopedOverrides(model, action_overrides);
        py::gil_scoped_release release;
        ActionDispatch::execute(model, source_path, verbose);
    }, py::arg("model"), py::arg("source_path"), py::arg("verbose") = false,
       py::arg("action_overrides") = ActionOverrides{},
       "Execute model actions with temporary scalar time overrides");
}
