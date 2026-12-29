#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "analysis/NetworkMetrics.hpp"
#include "analysis/ParameterEstimation.hpp"
#include "analysis/ResidualAnalyzer.hpp"
#include "ast/Model.hpp"
#include "compile/StaticValidator.hpp"
#include "engine/NetworkGenerator.hpp"

namespace py = pybind11;

void bind_analysis(py::module_& m) {
    auto analysis = m.def_submodule("analysis", "Native C++ network and dynamical analysis");

    analysis.def(
        "network_metrics",
        [](const bng::engine::GeneratedNetwork& network,
           bool directed,
           bool computeCentrality,
           std::size_t maxCentralityNodes,
           double pagerankDamping,
           int pagerankMaxIter,
           double pagerankTol,
           std::size_t topHubs) {
            bng::analysis::NetworkMetricsOptions opts;
            opts.directed = directed;
            opts.computeCentrality = computeCentrality;
            opts.maxCentralityNodes = maxCentralityNodes;
            opts.pagerankDamping = pagerankDamping;
            opts.pagerankMaxIter = pagerankMaxIter;
            opts.pagerankTol = pagerankTol;
            opts.topHubs = topHubs;
            return bng::analysis::NetworkMetrics::analyze(network, opts).toJSON();
        },
        py::arg("network"),
        py::arg("directed") = false,
        py::arg("compute_centrality") = true,
        py::arg("max_centrality_nodes") = 300,
        py::arg("pagerank_damping") = 0.85,
        py::arg("pagerank_max_iter") = 100,
        py::arg("pagerank_tol") = 1e-8,
        py::arg("top_hubs") = 10,
        "Compute species coupling network metrics and return JSON with per-node centrality arrays");

    analysis.def(
        "network_metrics_adjacency",
        [](const std::vector<std::string>& nodeLabels,
           const std::vector<std::pair<std::size_t, std::size_t>>& edges,
           bool directed,
           bool computeCentrality,
           std::size_t maxCentralityNodes,
           double pagerankDamping,
           int pagerankMaxIter,
           double pagerankTol,
           std::size_t topHubs) {
            bng::analysis::NetworkMetricsOptions opts;
            opts.directed = directed;
            opts.computeCentrality = computeCentrality;
            opts.maxCentralityNodes = maxCentralityNodes;
            opts.pagerankDamping = pagerankDamping;
            opts.pagerankMaxIter = pagerankMaxIter;
            opts.pagerankTol = pagerankTol;
            opts.topHubs = topHubs;
            return bng::analysis::NetworkMetrics::analyzeAdjacency(nodeLabels, edges, opts).toJSON();
        },
        py::arg("node_labels"),
        py::arg("edges"),
        py::arg("directed") = false,
        py::arg("compute_centrality") = true,
        py::arg("max_centrality_nodes") = 300,
        py::arg("pagerank_damping") = 0.85,
        py::arg("pagerank_max_iter") = 100,
        py::arg("pagerank_tol") = 1e-8,
        py::arg("top_hubs") = 10,
        "Compute network metrics from explicit node labels and edges and return JSON");

    analysis.def(
        "analyze_residuals",
        [](const std::vector<double>& simTimes,
           const std::map<std::string, std::vector<double>>& simObservables,
           const py::sequence& experimentalData) {
            std::vector<bng::analysis::ExperimentalTimePoint> expPoints;
            expPoints.reserve(py::len(experimentalData));
            for (const auto& item : experimentalData) {
                const auto ptDict = item.cast<py::dict>();
                bng::analysis::ExperimentalTimePoint pt;
                pt.time = ptDict["time"].cast<double>();
                const auto obsDict = ptDict["observables"].cast<py::dict>();
                for (const auto kv : obsDict) {
                    pt.observables[kv.first.cast<std::string>()] = kv.second.cast<double>();
                }
                expPoints.push_back(std::move(pt));
            }
            return bng::analysis::ResidualAnalyzer::analyze(
                       simTimes, simObservables, expPoints)
                .toJSON();
        },
        py::arg("sim_times"),
        py::arg("sim_observables"),
        py::arg("experimental_data"),
        "Compute per-observable and overall residual statistics via piecewise-linear interpolation over sim_times");

    analysis.def(
        "posterior_predictive",
        [](bng::ast::Model& model,
           const bng::engine::GeneratedNetwork& network,
           const std::vector<std::string>& paramNames,
           const std::vector<std::vector<double>>& particles,
           const std::vector<double>& weights,
           std::size_t nSamples,
           double tEnd,
           std::size_t nSteps,
           const std::vector<double>& credibleLevels,
           const std::string& method,
           std::size_t ssaReplicates,
           const std::vector<std::string>& observables,
           std::uint64_t seed,
           bool keepTrajectories) {
            bng::analysis::PosteriorPredictiveOptions opts;
            opts.nSamples = nSamples;
            opts.tEnd = tEnd;
            opts.nSteps = nSteps;
            opts.credibleLevels = credibleLevels;
            opts.method = method;
            opts.ssaReplicates = ssaReplicates;
            opts.observables = observables;
            opts.seed = seed;
            opts.keepTrajectories = keepTrajectories;
            return bng::analysis::ParameterEstimation::posteriorPredictive(
                       model, network, paramNames, particles, weights, opts)
                .toJSON();
        },
        py::arg("model"),
        py::arg("network"),
        py::arg("param_names"),
        py::arg("particles"),
        py::arg("weights") = std::vector<double>{},
        py::arg("n_samples") = 200,
        py::arg("t_end") = 100.0,
        py::arg("n_steps") = 100,
        py::arg("credible_levels") = std::vector<double>{0.5, 0.9, 0.95},
        py::arg("method") = "ode",
        py::arg("ssa_replicates") = 1,
        py::arg("observables") = std::vector<std::string>{},
        py::arg("seed") = 12345,
        py::arg("keep_trajectories") = false,
        "Run posterior predictive forward simulations from weighted ABC-SMC particles and return JSON");

    analysis.def(
        "check_mass_balance",
        [](const bng::ast::Model& model,
           const bng::engine::GeneratedNetwork* network) {
            const auto issues = bng::compile::StaticValidator::checkMassBalance(
                model,
                network ? &network->species : nullptr,
                network ? &network->reactions : nullptr);
            py::list out;
            for (const auto& item : issues) {
                py::dict d;
                d["ruleName"] = item.ruleName;
                d["issue"] = item.issue;
                d["severity"] = item.severity;
                d["source"] = item.source;
                d["deltas"] = item.deltas;
                out.append(std::move(d));
            }
            return out;
        },
        py::arg("model"),
        py::arg("network") = nullptr,
        "Check molecule-level stoichiometry conservation across reaction rules and optional expanded network reactions");
}
