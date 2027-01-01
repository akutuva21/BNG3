#include "analysis/ParameterEstimation.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "ast/Model.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "analysis/ParameterPerturbation.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

double clampVal(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

double weightedQuantile(
    std::vector<std::pair<double, double>> valWeights, double q) {
    if (valWeights.empty()) return 0.0;
    std::sort(valWeights.begin(), valWeights.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    double total = 0.0;
    for (const auto& vw : valWeights) total += vw.second;
    if (total <= 0.0) return valWeights[valWeights.size() / 2].first;
    const double target = q * total;
    double cum = 0.0;
    for (const auto& vw : valWeights) {
        cum += vw.second;
        if (cum >= target) return vw.first;
    }
    return valWeights.back().first;
}

double halton(std::size_t idx, std::size_t base) {
    double f = 1.0;
    double r = 0.0;
    std::size_t i = idx;
    while (i > 0) {
        f /= static_cast<double>(base);
        r += f * static_cast<double>(i % base);
        i /= base;
    }
    return r;
}

// Compute discrete Hilbert analytic signal phases via O(N^2) exact DFT (good for temporal windows <= 1024)
std::vector<double> discreteHilbertPhases(const std::vector<double>& signal) {
    const std::size_t N = signal.size();
    std::vector<double> phases(N, 0.0);
    if (N == 0) return phases;

    double mean = 0.0;
    for (const double v : signal) mean += v;
    mean /= static_cast<double>(N);

    constexpr double kPi = 3.14159265358979323846;
    std::vector<std::complex<double>> X(N, {0.0, 0.0});
    for (std::size_t k = 0; k < N; ++k) {
        std::complex<double> acc(0.0, 0.0);
        for (std::size_t n = 0; n < N; ++n) {
            const double angle = -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(N);
            acc += (signal[n] - mean) * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        X[k] = acc;
    }

    // Analytic frequency multiplier H[k]: 1 at k=0 (and k=N/2 if even), 2 for 0 < k < N/2, 0 otherwise
    std::vector<std::complex<double>> H(N, {0.0, 0.0});
    H[0] = {1.0, 0.0};
    if (N % 2 == 0) {
        H[N / 2] = {1.0, 0.0};
        for (std::size_t k = 1; k < N / 2; ++k) H[k] = {2.0, 0.0};
    } else {
        for (std::size_t k = 1; k <= (N - 1) / 2; ++k) H[k] = {2.0, 0.0};
    }

    for (std::size_t n = 0; n < N; ++n) {
        std::complex<double> z(0.0, 0.0);
        for (std::size_t k = 0; k < N; ++k) {
            const double angle = 2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(N);
            z += (H[k] * X[k]) * std::complex<double>(std::cos(angle), std::sin(angle));
        }
        z /= static_cast<double>(N);
        phases[n] = std::atan2(z.imag(), z.real());
    }
    return phases;
}

} // namespace

ObjectiveFn ParameterEstimation::makeBnglSseObjective(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<std::string>& paramNames,
    const std::vector<std::string>& observableNames,
    const std::vector<double>& timePoints,
    const DenseMatrix& observedValues) {
    if (timePoints.empty() || observableNames.empty()) {
        throw std::runtime_error("ParameterEstimation: empty timePoints or observableNames");
    }
    if (observedValues.rows != timePoints.size() || observedValues.cols != observableNames.size()) {
        throw std::runtime_error("ParameterEstimation: observedValues dimension mismatch");
    }

    for (const double t : timePoints) {
        if (!std::isfinite(t) || t < 0.0) {
            throw std::runtime_error(
                "ParameterEstimation: timePoints must be finite and non-negative");
        }
    }

    // Build sorted strictly increasing unique sample times so ODE integration
    // always starts from t = 0 and supports unsorted or replicate measurements.
    std::vector<double> uniqueTimes = timePoints;
    std::sort(uniqueTimes.begin(), uniqueTimes.end());
    uniqueTimes.erase(std::unique(uniqueTimes.begin(), uniqueTimes.end()), uniqueTimes.end());

    std::vector<std::size_t> rowToUniqueIdx(timePoints.size(), 0);
    for (std::size_t i = 0; i < timePoints.size(); ++i) {
        const auto it = std::lower_bound(uniqueTimes.begin(), uniqueTimes.end(), timePoints[i]);
        rowToUniqueIdx[i] = static_cast<std::size_t>(std::distance(uniqueTimes.begin(), it));
    }

    std::vector<std::size_t> obsIdx;
    for (const auto& name : observableNames) {
        bool found = false;
        for (std::size_t i = 0; i < model.getObservables().size(); ++i) {
            if (model.getObservables()[i].getName() == name) {
                obsIdx.push_back(i);
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("ParameterEstimation: unknown observable '" + name + "'");
        }
    }

    return [&model, &network, paramNames, obsIdx, uniqueTimes, rowToUniqueIdx, observedValues](
               const std::vector<double>& theta) -> double {
        if (theta.size() != paramNames.size()) {
            throw std::runtime_error("ParameterEstimation: theta size mismatch");
        }
        std::vector<ast::Parameter> origParams;
        origParams.reserve(paramNames.size());
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            origParams.push_back(model.getParameters().get(paramNames[i]));
        }
        double sse = std::numeric_limits<double>::infinity();
        try {
            for (std::size_t i = 0; i < paramNames.size(); ++i) {
                setTrialParameter(model, paramNames[i], theta[i]);
            }
            model.getParameters().evaluateAll();
            model.refreshParameterDependentCompartments();
            const auto netCopy = cloneNetworkWithRefreshedSeeds(model, network);
            engine::OdeIntegrator integ(model, netCopy);
            engine::OdeOptions opts;
            opts.method = "cvode";
            opts.tStart = 0.0;
            opts.tEnd = uniqueTimes.back();
            opts.sampleTimes = uniqueTimes;
            const auto odeRes = integ.integrate(opts);

            if (odeRes.truncated || odeRes.observables.size() != uniqueTimes.size()) {
                sse = 1e30;
            } else {
                sse = 0.0;
                for (std::size_t t = 0; t < rowToUniqueIdx.size(); ++t) {
                    const std::size_t uIdx = rowToUniqueIdx[t];
                    for (std::size_t j = 0; j < obsIdx.size(); ++j) {
                        const double pred = odeRes.observables[uIdx][obsIdx[j]];
                        const double diff = pred - observedValues(t, j);
                        sse += diff * diff;
                    }
                }
            }
        } catch (...) {
            sse = 1e30;
        }

        for (const auto& p : origParams) {
            model.getParameters().add(p);
        }
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();
        return std::isfinite(sse) ? sse : 1e30;
    };
}

OptimizationResult ParameterEstimation::nelderMead(
    const ObjectiveFn& fn,
    const std::vector<double>& initialGuess,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const NelderMeadOptions& options) {
    const std::size_t n = initialGuess.size();
    if (lowerBounds.size() != n || upperBounds.size() != n) {
        throw std::runtime_error("nelderMead: dimension mismatch");
    }

    const auto evalClamped = [&](std::vector<double>& x, std::size_t& evals) -> double {
        for (std::size_t i = 0; i < n; ++i) x[i] = clampVal(x[i], lowerBounds[i], upperBounds[i]);
        ++evals;
        return fn(x);
    };

    OptimizationResult res;
    if (n == 0) {
        res.bestCost = fn({});
        res.evaluations = 1;
        res.converged = true;
        return res;
    }

    struct Vertex {
        std::vector<double> x;
        double f = 0.0;
    };

    std::vector<Vertex> simplex(n + 1);
    simplex[0].x = initialGuess;
    simplex[0].f = evalClamped(simplex[0].x, res.evaluations);

    for (std::size_t i = 0; i < n; ++i) {
        simplex[i + 1].x = simplex[0].x;
        const double span = upperBounds[i] - lowerBounds[i];
        double delta = std::abs(simplex[0].x[i]) > 1e-12
            ? options.initialStepFraction * std::abs(simplex[0].x[i])
            : 0.05 * (std::isfinite(span) && span > 0.0 ? span : 1.0);
        if (simplex[0].x[i] + delta > upperBounds[i]) delta = -delta;
        simplex[i + 1].x[i] += delta;
        simplex[i + 1].f = evalClamped(simplex[i + 1].x, res.evaluations);
    }

    while (res.evaluations < options.maxEvaluations) {
        std::sort(simplex.begin(), simplex.end(), [](const Vertex& a, const Vertex& b) {
            return a.f < b.f;
        });

        double maxParamDiff = 0.0;
        double maxCostDiff = 0.0;
        for (std::size_t k = 1; k <= n; ++k) {
            maxCostDiff = std::max(maxCostDiff, std::abs(simplex[k].f - simplex[0].f));
            for (std::size_t i = 0; i < n; ++i) {
                maxParamDiff = std::max(maxParamDiff, std::abs(simplex[k].x[i] - simplex[0].x[i]));
            }
        }
        if (maxParamDiff < options.paramTol && maxCostDiff < options.costTol) {
            res.converged = true;
            break;
        }

        std::vector<double> centroid(n, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t i = 0; i < n; ++i) centroid[i] += simplex[k].x[i];
        }
        for (std::size_t i = 0; i < n; ++i) centroid[i] /= static_cast<double>(n);

        std::vector<double> xr(n);
        for (std::size_t i = 0; i < n; ++i) xr[i] = 2.0 * centroid[i] - simplex[n].x[i];
        const double fr = evalClamped(xr, res.evaluations);

        if (fr >= simplex[0].f && fr < simplex[n - 1].f) {
            simplex[n] = {std::move(xr), fr};
        } else if (fr < simplex[0].f) {
            std::vector<double> xe(n);
            for (std::size_t i = 0; i < n; ++i) xe[i] = centroid[i] + 2.0 * (xr[i] - centroid[i]);
            const double fe = evalClamped(xe, res.evaluations);
            if (fe < fr) {
                simplex[n] = {std::move(xe), fe};
            } else {
                simplex[n] = {std::move(xr), fr};
            }
        } else {
            bool doShrink = false;
            if (fr < simplex[n].f) {
                std::vector<double> xc(n);
                for (std::size_t i = 0; i < n; ++i) xc[i] = centroid[i] + 0.5 * (xr[i] - centroid[i]);
                const double fc = evalClamped(xc, res.evaluations);
                if (fc <= fr) {
                    simplex[n] = {std::move(xc), fc};
                } else {
                    doShrink = true;
                }
            } else {
                std::vector<double> xic(n);
                for (std::size_t i = 0; i < n; ++i) xic[i] = centroid[i] + 0.5 * (simplex[n].x[i] - centroid[i]);
                const double fic = evalClamped(xic, res.evaluations);
                if (fic < simplex[n].f) {
                    simplex[n] = {std::move(xic), fic};
                } else {
                    doShrink = true;
                }
            }
            if (doShrink) {
                for (std::size_t k = 1; k <= n && res.evaluations < options.maxEvaluations; ++k) {
                    for (std::size_t i = 0; i < n; ++i) {
                        simplex[k].x[i] = simplex[0].x[i] + 0.5 * (simplex[k].x[i] - simplex[0].x[i]);
                    }
                    simplex[k].f = evalClamped(simplex[k].x, res.evaluations);
                }
            }
        }
    }

    std::sort(simplex.begin(), simplex.end(), [](const Vertex& a, const Vertex& b) {
        return a.f < b.f;
    });
    res.bestParams = simplex[0].x;
    res.bestCost = simplex[0].f;
    return res;
}

OptimizationResult ParameterEstimation::differentialEvolution(
    const ObjectiveFn& fn,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const DifferentialEvolutionOptions& options) {
    const std::size_t n = lowerBounds.size();
    if (upperBounds.size() != n || n == 0) {
        throw std::runtime_error("differentialEvolution: invalid bounds");
    }

    const std::size_t NP = std::max<std::size_t>(6, options.populationSize);
    std::mt19937_64 rng(options.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> pickPop(0, NP - 1);
    std::uniform_int_distribution<std::size_t> pickDim(0, n - 1);

    OptimizationResult res;
    std::vector<std::vector<double>> pop(NP, std::vector<double>(n));
    std::vector<double> costs(NP, 0.0);

    std::size_t bestIdx = 0;
    for (std::size_t i = 0; i < NP; ++i) {
        for (std::size_t d = 0; d < n; ++d) {
            pop[i][d] = lowerBounds[d] + u01(rng) * (upperBounds[d] - lowerBounds[d]);
        }
        costs[i] = fn(pop[i]);
        ++res.evaluations;
        if (costs[i] < costs[bestIdx]) bestIdx = i;
    }

    for (std::size_t gen = 0; gen < options.maxGenerations; ++gen) {
        for (std::size_t i = 0; i < NP; ++i) {
            std::size_t r1, r2, r3;
            do { r1 = pickPop(rng); } while (r1 == i);
            do { r2 = pickPop(rng); } while (r2 == i || r2 == r1);
            do { r3 = pickPop(rng); } while (r3 == i || r3 == r1 || r3 == r2);

            const std::size_t jRand = pickDim(rng);
            std::vector<double> trial = pop[i];
            for (std::size_t d = 0; d < n; ++d) {
                if (u01(rng) < options.crossoverProb || d == jRand) {
                    const double v = pop[r1][d] + options.mutationFactor * (pop[r2][d] - pop[r3][d]);
                    trial[d] = clampVal(v, lowerBounds[d], upperBounds[d]);
                }
            }
            const double fTrial = fn(trial);
            ++res.evaluations;
            if (fTrial <= costs[i]) {
                pop[i] = std::move(trial);
                costs[i] = fTrial;
                if (fTrial < costs[bestIdx]) bestIdx = i;
            }
        }
        const auto [minIt, maxIt] = std::minmax_element(costs.begin(), costs.end());
        if (*maxIt - *minIt < options.costTol) {
            res.converged = true;
            break;
        }
    }

    res.bestParams = pop[bestIdx];
    res.bestCost = costs[bestIdx];
    return res;
}

ProfileLikelihoodResult ParameterEstimation::profileLikelihood(
    const ObjectiveFn& chi2Fn,
    const std::vector<double>& mleParams,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const std::vector<std::string>& paramNames,
    const ProfileLikelihoodOptions& options) {
    const std::size_t P = mleParams.size();
    if (lowerBounds.size() != P || upperBounds.size() != P) {
        throw std::runtime_error("profileLikelihood: dimension mismatch");
    }

    ProfileLikelihoodResult res;
    res.bestChi2 = chi2Fn(mleParams);
    const double deltaCrit = DenseLinAlg::chi2Quantile(options.confidenceLevel, 1);
    res.chi2Threshold = res.bestChi2 + deltaCrit;

    const std::size_t nGrid = std::max<std::size_t>(5, options.numGridPoints);
    res.profiles.resize(P);

    for (std::size_t i = 0; i < P; ++i) {
        ParameterProfile prof;
        prof.name = (i < paramNames.size()) ? paramNames[i] : ("p" + std::to_string(i));
        prof.mleValue = mleParams[i];
        prof.gridValues.resize(nGrid);
        prof.profileChi2.resize(nGrid);

        for (std::size_t g = 0; g < nGrid; ++g) {
            const double frac = static_cast<double>(g) / static_cast<double>(nGrid - 1);
            const double fixedVal = lowerBounds[i] + frac * (upperBounds[i] - lowerBounds[i]);
            prof.gridValues[g] = fixedVal;

            if (P == 1) {
                prof.profileChi2[g] = chi2Fn({fixedVal});
            } else {
                std::vector<double> subInit, subLb, subUb;
                for (std::size_t j = 0; j < P; ++j) {
                    if (j != i) {
                        subInit.push_back(mleParams[j]);
                        subLb.push_back(lowerBounds[j]);
                        subUb.push_back(upperBounds[j]);
                    }
                }
                const auto subFn = [&](const std::vector<double>& subTheta) -> double {
                    std::vector<double> full(P);
                    std::size_t s = 0;
                    for (std::size_t j = 0; j < P; ++j) {
                        full[j] = (j == i) ? fixedVal : subTheta[s++];
                    }
                    return chi2Fn(full);
                };
                const auto optRes = nelderMead(subFn, subInit, subLb, subUb, options.innerOptimizer);
                prof.profileChi2[g] = optRes.bestCost;
            }
        }

        // Compute confidence bounds from crossings of chi2Threshold
        prof.ciLow = lowerBounds[i];
        prof.ciHigh = upperBounds[i];
        prof.leftBounded = (prof.profileChi2.front() > res.chi2Threshold);
        prof.rightBounded = (prof.profileChi2.back() > res.chi2Threshold);

        // Locate left crossing nearest to MLE
        for (std::size_t g = 0; g + 1 < nGrid; ++g) {
            if (prof.gridValues[g + 1] <= mleParams[i] &&
                prof.profileChi2[g] >= res.chi2Threshold &&
                prof.profileChi2[g + 1] <= res.chi2Threshold) {
                const double t = (res.chi2Threshold - prof.profileChi2[g]) /
                                 (prof.profileChi2[g + 1] - prof.profileChi2[g] - 1e-30);
                prof.ciLow = prof.gridValues[g] + clampVal(t, 0.0, 1.0) * (prof.gridValues[g + 1] - prof.gridValues[g]);
            }
            if (prof.gridValues[g] >= mleParams[i] &&
                prof.profileChi2[g] <= res.chi2Threshold &&
                prof.profileChi2[g + 1] >= res.chi2Threshold) {
                const double t = (res.chi2Threshold - prof.profileChi2[g]) /
                                 (prof.profileChi2[g + 1] - prof.profileChi2[g] + 1e-30);
                prof.ciHigh = prof.gridValues[g] + clampVal(t, 0.0, 1.0) * (prof.gridValues[g + 1] - prof.gridValues[g]);
                break;
            }
        }

        const double maxChi2 = *std::max_element(prof.profileChi2.begin(), prof.profileChi2.end());
        if (maxChi2 - res.bestChi2 < 1e-5) {
            prof.identifiability = "STRUCTURALLY_UNIDENTIFIABLE";
        } else if (prof.leftBounded && prof.rightBounded) {
            prof.identifiability = "IDENTIFIABLE";
        } else {
            prof.identifiability = "PRACTICALLY_UNIDENTIFIABLE";
        }
        res.profiles[i] = std::move(prof);
    }

    return res;
}

AbcSmcResult ParameterEstimation::abcSmc(
    const ObjectiveFn& distanceFn,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const AbcSmcOptions& options) {
    const std::size_t P = lowerBounds.size();
    if (upperBounds.size() != P || P == 0) {
        throw std::runtime_error("abcSmc: invalid bounds");
    }

    const std::size_t N = std::max<std::size_t>(10, options.numParticles);
    std::mt19937_64 rng(options.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> n01(0.0, 1.0);

    AbcSmcResult res;
    res.particles.assign(N, std::vector<double>(P, 0.0));
    res.weights.assign(N, 1.0 / static_cast<double>(N));
    res.distances.assign(N, 0.0);

    // Population 0: uniform prior sample
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t d = 0; d < P; ++d) {
            res.particles[i][d] = lowerBounds[d] + u01(rng) * (upperBounds[d] - lowerBounds[d]);
        }
        res.distances[i] = distanceFn(res.particles[i]);
        ++res.totalEvaluations;
    }

    std::vector<double> sortedD = res.distances;
    std::sort(sortedD.begin(), sortedD.end());
    double eps = std::max(options.targetEpsilon,
        sortedD[static_cast<std::size_t>(options.quantileDecay * static_cast<double>(N - 1))]);
    res.epsilonSchedule.push_back(eps);
    res.essSchedule.push_back(static_cast<double>(N));

    for (std::size_t pop = 1; pop < options.maxPopulations; ++pop) {
        // Compute weighted componentwise std dev * 2 as perturbation scale
        std::vector<double> mean(P, 0.0), sd(P, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t d = 0; d < P; ++d) mean[d] += res.weights[i] * res.particles[i][d];
        }
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t d = 0; d < P; ++d) {
                const double diff = res.particles[i][d] - mean[d];
                sd[d] += res.weights[i] * diff * diff;
            }
        }
        for (std::size_t d = 0; d < P; ++d) {
            const double span = upperBounds[d] - lowerBounds[d];
            if (span > 0.0) {
                sd[d] = std::max(1e-8 * span, 1.41421356 * std::sqrt(sd[d]));
            } else {
                sd[d] = 0.0;
            }
        }

        std::vector<double> cdf(N, 0.0);
        cdf[0] = res.weights[0];
        for (std::size_t i = 1; i < N; ++i) cdf[i] = cdf[i - 1] + res.weights[i];

        std::vector<std::vector<double>> nextParticles;
        std::vector<double> nextWeights;
        std::vector<double> nextDistances;
        nextParticles.reserve(N);
        nextWeights.reserve(N);
        nextDistances.reserve(N);

        std::size_t evalsThisPop = 0;
        std::size_t proposalAttempts = 0;
        const std::size_t maxProposalAttempts =
            std::max<std::size_t>(options.maxEvaluationsPerPop * 100, N * 1000);
        while (nextParticles.size() < N &&
               evalsThisPop < options.maxEvaluationsPerPop &&
               proposalAttempts < maxProposalAttempts) {
            ++proposalAttempts;
            const double r = u01(rng) * cdf.back();
            const std::size_t ancestor = static_cast<std::size_t>(
                std::lower_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
            const std::size_t idx = std::min(ancestor, N - 1);

            std::vector<double> cand(P);
            bool inPrior = true;
            for (std::size_t d = 0; d < P; ++d) {
                cand[d] = (sd[d] > 0.0)
                    ? (res.particles[idx][d] + sd[d] * n01(rng))
                    : lowerBounds[d];
                if (cand[d] < lowerBounds[d] || cand[d] > upperBounds[d]) {
                    inPrior = false;
                    break;
                }
            }
            if (!inPrior) continue;

            ++evalsThisPop;
            ++res.totalEvaluations;
            const double dVal = distanceFn(cand);
            if (dVal <= eps) {
                double kernelDenom = 0.0;
                for (std::size_t j = 0; j < N; ++j) {
                    double exponent = 0.0;
                    for (std::size_t d = 0; d < P; ++d) {
                        if (sd[d] <= 0.0) continue;
                        const double z = (cand[d] - res.particles[j][d]) / sd[d];
                        exponent += -0.5 * z * z;
                    }
                    kernelDenom += res.weights[j] * std::exp(exponent);
                }
                nextParticles.push_back(std::move(cand));
                nextDistances.push_back(dVal);
                nextWeights.push_back((kernelDenom > 0.0) ? (1.0 / kernelDenom) : 1.0);
            }
        }

        if (nextParticles.size() < N / 2) break;

        double wSum = 0.0;
        for (const double w : nextWeights) wSum += w;
        double wSqSum = 0.0;
        for (double& w : nextWeights) {
            w /= wSum;
            wSqSum += w * w;
        }
        res.particles = std::move(nextParticles);
        res.weights = std::move(nextWeights);
        res.distances = std::move(nextDistances);
        res.essSchedule.push_back(wSqSum > 0.0 ? 1.0 / wSqSum : 0.0);

        sortedD = res.distances;
        std::sort(sortedD.begin(), sortedD.end());
        const double nextEps = sortedD[static_cast<std::size_t>(
            options.quantileDecay * static_cast<double>(sortedD.size() - 1))];
        eps = std::max(options.targetEpsilon, std::min(eps * 0.9, nextEps));
        res.epsilonSchedule.push_back(eps);
        if (sortedD.back() <= options.targetEpsilon) break;
    }

    const std::size_t finalN = res.particles.size();
    res.posteriorMean.assign(P, 0.0);
    res.posteriorStd.assign(P, 0.0);
    res.q025.assign(P, 0.0);
    res.q50.assign(P, 0.0);
    res.q975.assign(P, 0.0);
    for (std::size_t d = 0; d < P; ++d) {
        std::vector<std::pair<double, double>> vw(finalN);
        for (std::size_t i = 0; i < finalN; ++i) {
            res.posteriorMean[d] += res.weights[i] * res.particles[i][d];
            vw[i] = {res.particles[i][d], res.weights[i]};
        }
        double var = 0.0;
        for (std::size_t i = 0; i < finalN; ++i) {
            const double diff = res.particles[i][d] - res.posteriorMean[d];
            var += res.weights[i] * diff * diff;
        }
        res.posteriorStd[d] = std::sqrt(std::max(0.0, var));
        res.q025[d] = weightedQuantile(vw, 0.025);
        res.q50[d] = weightedQuantile(vw, 0.50);
        res.q975[d] = weightedQuantile(vw, 0.975);
    }
    return res;
}

DenseMatrix ParameterEstimation::sobolSample(
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    std::size_t N,
    std::uint64_t seed) {
    const std::size_t k = lowerBounds.size();
    if (upperBounds.size() != k || k == 0 || N == 0) {
        throw std::runtime_error("sobolSample: invalid bounds or sample count");
    }

    // Use first primes for low-discrepancy quasi-random 2k-dimensional Halton/Cranley-Patterson sequence
    static constexpr std::size_t kPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
        59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131
    };
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> shifts(2 * k, 0.0);
    for (double& s : shifts) s = u01(rng);

    std::vector<std::vector<double>> A(N, std::vector<double>(k));
    std::vector<std::vector<double>> B(N, std::vector<double>(k));
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < k; ++c) {
            double uA = 0.0, uB = 0.0;
            if (c < 16) {
                uA = std::fmod(halton(r + 16, kPrimes[2 * c]) + shifts[2 * c], 1.0);
                uB = std::fmod(halton(r + 16, kPrimes[2 * c + 1]) + shifts[2 * c + 1], 1.0);
            } else {
                uA = u01(rng);
                uB = u01(rng);
            }
            const double span = upperBounds[c] - lowerBounds[c];
            A[r][c] = lowerBounds[c] + uA * span;
            B[r][c] = lowerBounds[c] + uB * span;
        }
    }

    // Layout matches gsa.py / SALib Saltelli order: N*(k+2) rows, blocks of (A_r, B_r, AB_r^(0), ..., AB_r^(k - 1))
    DenseMatrix samples(N * (k + 2), k, 0.0);
    for (std::size_t r = 0; r < N; ++r) {
        const std::size_t baseRow = r * (k + 2);
        for (std::size_t c = 0; c < k; ++c) {
            samples(baseRow, c) = A[r][c];
            samples(baseRow + 1, c) = B[r][c];
        }
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t c = 0; c < k; ++c) {
                samples(baseRow + 2 + i, c) = (c == i) ? B[r][c] : A[r][c];
            }
        }
    }
    return samples;
}

SobolResult ParameterEstimation::sobolAnalyze(
    const std::function<double(const std::vector<double>&)>& modelScalarFn,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const std::vector<std::string>& paramNames,
    const SobolOptions& options) {
    const std::size_t k = lowerBounds.size();
    const std::size_t N = std::max<std::size_t>(16, options.baseSamples);
    const DenseMatrix X = sobolSample(lowerBounds, upperBounds, N, options.seed);

    std::vector<double> fA(N), fB(N);
    std::vector<std::vector<double>> fAB(k, std::vector<double>(N));
    std::vector<double> row(k);

    for (std::size_t r = 0; r < N; ++r) {
        const std::size_t baseRow = r * (k + 2);
        for (std::size_t c = 0; c < k; ++c) row[c] = X(baseRow, c);
        fA[r] = modelScalarFn(row);
        for (std::size_t c = 0; c < k; ++c) row[c] = X(baseRow + 1, c);
        fB[r] = modelScalarFn(row);
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t c = 0; c < k; ++c) row[c] = X(baseRow + 2 + i, c);
            fAB[i][r] = modelScalarFn(row);
        }
    }

    const auto computeIndices = [&](const std::vector<std::size_t>& idx,
                                    std::vector<double>& outS1,
                                    std::vector<double>& outST,
                                    double& outMean,
                                    double& outVar) {
        const std::size_t m = idx.size();
        // Center before squaring. E[Y^2] - E[Y]^2 loses the variance
        // when the output has a large baseline relative to its spread.
        const double origin = fA[idx.front()];
        double sum = 0.0;
        for (const std::size_t r : idx) {
            sum += (fA[r] - origin) + (fB[r] - origin);
        }
        outMean = origin + sum / static_cast<double>(2 * m);
        double sumSq = 0.0;
        for (const std::size_t r : idx) {
            const double a = fA[r] - outMean;
            const double b = fB[r] - outMean;
            sumSq += a * a + b * b;
        }
        outVar = sumSq / static_cast<double>(2 * m);
        outS1.assign(k, 0.0);
        outST.assign(k, 0.0);
        if (outVar == 0.0) return;

        for (std::size_t i = 0; i < k; ++i) {
            // Jansen (1999) estimators
            double sumSqS1 = 0.0;
            double sumSqST = 0.0;
            for (const std::size_t r : idx) {
                const double d1 = fB[r] - fAB[i][r];
                const double dT = fA[r] - fAB[i][r];
                sumSqS1 += d1 * d1;
                sumSqST += dT * dT;
            }
            outS1[i] = 1.0 - (sumSqS1 / (2.0 * static_cast<double>(m) * outVar));
            outST[i] = sumSqST / (2.0 * static_cast<double>(m) * outVar);
        }
    };

    SobolResult res;
    res.totalEvaluations = N * (k + 2);
    for (std::size_t i = 0; i < k; ++i) {
        res.parameterNames.push_back(i < paramNames.size() ? paramNames[i] : ("p" + std::to_string(i)));
    }

    std::vector<std::size_t> allIdx(N);
    std::iota(allIdx.begin(), allIdx.end(), 0);
    computeIndices(allIdx, res.s1, res.sT, res.outputMean, res.outputVariance);

    res.s1ConfLow.assign(k, 0.0);
    res.s1ConfHigh.assign(k, 0.0);
    res.sTConfLow.assign(k, 0.0);
    res.sTConfHigh.assign(k, 0.0);

    if (options.numBootstrap > 0) {
        std::mt19937_64 brng(options.seed + 1337ULL);
        std::uniform_int_distribution<std::size_t> pick(0, N - 1);
        std::vector<std::vector<double>> bootS1(k), bootST(k);
        for (std::size_t b = 0; b < options.numBootstrap; ++b) {
            std::vector<std::size_t> bIdx(N);
            for (std::size_t r = 0; r < N; ++r) bIdx[r] = pick(brng);
            std::vector<double> bs1, bsT;
            double bm = 0.0, bv = 0.0;
            computeIndices(bIdx, bs1, bsT, bm, bv);
            for (std::size_t i = 0; i < k; ++i) {
                bootS1[i].push_back(bs1[i]);
                bootST[i].push_back(bsT[i]);
            }
        }
        const double alpha = 0.5 * (1.0 - options.confidenceLevel);
        for (std::size_t i = 0; i < k; ++i) {
            std::sort(bootS1[i].begin(), bootS1[i].end());
            std::sort(bootST[i].begin(), bootST[i].end());
            const std::size_t lo = static_cast<std::size_t>(alpha * static_cast<double>(options.numBootstrap));
            const std::size_t hi = std::min(
                options.numBootstrap - 1,
                static_cast<std::size_t>((1.0 - alpha) * static_cast<double>(options.numBootstrap)));
            res.s1ConfLow[i] = bootS1[i][lo];
            res.s1ConfHigh[i] = bootS1[i][hi];
            res.sTConfLow[i] = bootST[i][lo];
            res.sTConfHigh[i] = bootST[i][hi];
        }
    }
    return res;
}

TemporalInfoResult ParameterEstimation::analyzeFiringLog(
    const std::vector<FiringEvent>& events,
    const std::vector<std::string>& channelNames,
    double tStart,
    double tEnd,
    const TemporalInfoOptions& options) {
    const std::size_t C = channelNames.size();
    const std::size_t B = std::max<std::size_t>(4, options.numTimeBins);
    DenseMatrix series(B, C, 0.0);
    const double span = std::max(1e-12, tEnd - tStart);
    for (const auto& ev : events) {
        if (ev.ruleIndex >= C || ev.time < tStart || ev.time > tEnd) continue;
        std::size_t b = static_cast<std::size_t>(((ev.time - tStart) / span) * static_cast<double>(B));
        if (b >= B) b = B - 1;
        series(b, ev.ruleIndex) += 1.0;
    }
    return analyzeTimeSeriesMatrix(series, channelNames, options);
}

TemporalInfoResult ParameterEstimation::analyzeTimeSeriesMatrix(
    const DenseMatrix& series,
    const std::vector<std::string>& channelNames,
    const TemporalInfoOptions& options) {
    const std::size_t B = series.rows;
    const std::size_t C = series.cols;
    TemporalInfoResult res;
    res.numChannels = C;
    res.numBins = B;
    for (std::size_t c = 0; c < C; ++c) {
        res.channelNames.push_back(c < channelNames.size() ? channelNames[c] : ("Ch" + std::to_string(c)));
    }
    res.mutualInformationBits = DenseMatrix(C, C, 0.0);
    res.transferEntropyBits = DenseMatrix(C, C, 0.0);
    res.phaseLockingValue = DenseMatrix::identity(C);

    if (B < 3 || C == 0) return res;

    // Quantize each channel into [0 .. L-1] levels over range
    const std::size_t L = std::max<std::size_t>(2, options.stateQuantizationLevels);
    std::vector<std::vector<std::size_t>> qStates(C, std::vector<std::size_t>(B, 0));
    std::vector<std::vector<double>> rawSeries(C, std::vector<double>(B, 0.0));
    for (std::size_t c = 0; c < C; ++c) {
        double minV = series(0, c), maxV = series(0, c);
        for (std::size_t b = 0; b < B; ++b) {
            rawSeries[c][b] = series(b, c);
            minV = std::min(minV, series(b, c));
            maxV = std::max(maxV, series(b, c));
        }
        const double range = maxV - minV;
        for (std::size_t b = 0; b < B; ++b) {
            if (range <= 1e-12) {
                qStates[c][b] = 0;
            } else {
                std::size_t lvl = static_cast<std::size_t>(((series(b, c) - minV) / range) * static_cast<double>(L));
                if (lvl >= L) lvl = L - 1;
                qStates[c][b] = lvl;
            }
        }
    }

    // Mutual Information I(X; Y) in bits
    for (std::size_t i = 0; i < C; ++i) {
        for (std::size_t j = i; j < C; ++j) {
            std::vector<double> pX(L, 0.0), pY(L, 0.0), pXY(L * L, 0.0);
            for (std::size_t b = 0; b < B; ++b) {
                const auto x = qStates[i][b];
                const auto y = qStates[j][b];
                pX[x] += 1.0;
                pY[y] += 1.0;
                pXY[x * L + y] += 1.0;
            }
            double mi = 0.0;
            const double invB = 1.0 / static_cast<double>(B);
            for (std::size_t x = 0; x < L; ++x) {
                for (std::size_t y = 0; y < L; ++y) {
                    const double pxy = pXY[x * L + y] * invB;
                    const double px = pX[x] * invB;
                    const double py = pY[y] * invB;
                    if (pxy > 0.0 && px > 0.0 && py > 0.0) {
                        mi += pxy * std::log2(pxy / (px * py));
                    }
                }
            }
            res.mutualInformationBits(i, j) = res.mutualInformationBits(j, i) = std::max(0.0, mi);
        }
    }

    // Transfer Entropy TE(X -> Y) in bits with lag k
    const std::size_t lag = std::max<std::size_t>(1, options.lagSteps);
    if (B > lag) {
        const std::size_t M = B - lag;
        const double invM = 1.0 / static_cast<double>(M);
        for (std::size_t src = 0; src < C; ++src) {
            for (std::size_t dst = 0; dst < C; ++dst) {
                if (src == dst) continue;
                std::vector<double> cYnY(L * L, 0.0), cYX(L * L, 0.0), cY(L, 0.0), cYnYX(L * L * L, 0.0);
                for (std::size_t t = 0; t < M; ++t) {
                    const std::size_t yNext = qStates[dst][t + lag];
                    const std::size_t yCurr = qStates[dst][t];
                    const std::size_t xCurr = qStates[src][t];
                    cYnY[yNext * L + yCurr] += 1.0;
                    cYX[yCurr * L + xCurr] += 1.0;
                    cY[yCurr] += 1.0;
                    cYnYX[(yNext * L + yCurr) * L + xCurr] += 1.0;
                }
                double te = 0.0;
                for (std::size_t yn = 0; yn < L; ++yn) {
                    for (std::size_t y = 0; y < L; ++y) {
                        for (std::size_t x = 0; x < L; ++x) {
                            const double cnt = cYnYX[(yn * L + y) * L + x];
                            if (cnt <= 0.0) continue;
                            const double p3 = cnt * invM;
                            const double pCondFull = cnt / cYX[y * L + x];
                            const double pCondMarg = cYnY[yn * L + y] / cY[y];
                            if (pCondFull > 0.0 && pCondMarg > 0.0) {
                                te += p3 * std::log2(pCondFull / pCondMarg);
                            }
                        }
                    }
                }
                res.transferEntropyBits(src, dst) = std::max(0.0, te);
            }
        }
    }

    // Phase-Locking Value via discrete Hilbert analytic phases
    std::vector<std::vector<double>> phases(C);
    for (std::size_t c = 0; c < C; ++c) {
        phases[c] = discreteHilbertPhases(rawSeries[c]);
    }
    for (std::size_t i = 0; i < C; ++i) {
        for (std::size_t j = i + 1; j < C; ++j) {
            std::complex<double> acc(0.0, 0.0);
            for (std::size_t b = 0; b < B; ++b) {
                const double dphi = phases[i][b] - phases[j][b];
                acc += std::complex<double>(std::cos(dphi), std::sin(dphi));
            }
            const double plv = std::abs(acc) / static_cast<double>(B);
            res.phaseLockingValue(i, j) = res.phaseLockingValue(j, i) = plv;
        }
    }

    return res;
}

std::string OptimizationResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\"bestCost\": " << io::formatJsonDouble(bestCost)
        << ", \"evaluations\": " << evaluations
        << ", \"converged\": " << (converged ? "true" : "false") << ", \"bestParams\": [";
    for (std::size_t i = 0; i < bestParams.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(bestParams[i]);
    }
    oss << "]}";
    return oss.str();
}

std::string ProfileLikelihoodResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\"bestChi2\": " << io::formatJsonDouble(bestChi2)
        << ", \"chi2Threshold\": " << io::formatJsonDouble(chi2Threshold)
        << ", \"profiles\": [";
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "{\"name\": \"" << io::escapeJsonString(profiles[i].name)
            << "\", \"identifiability\": \"" << profiles[i].identifiability
            << "\", \"ciLow\": " << io::formatJsonDouble(profiles[i].ciLow)
            << ", \"ciHigh\": " << io::formatJsonDouble(profiles[i].ciHigh) << "}";
    }
    oss << "]}";
    return oss.str();
}

std::string AbcSmcResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\"numParticles\": " << particles.size()
        << ", \"totalEvaluations\": " << totalEvaluations
        << ", \"posteriorMean\": [";
    for (std::size_t i = 0; i < posteriorMean.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(posteriorMean[i]);
    }
    oss << "]}";
    return oss.str();
}

std::string SobolResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\"totalEvaluations\": " << totalEvaluations
        << ", \"outputVariance\": " << io::formatJsonDouble(outputVariance) << ", \"s1\": [";
    for (std::size_t i = 0; i < s1.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(s1[i]);
    }
    oss << "], \"sT\": [";
    for (std::size_t i = 0; i < sT.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(sT[i]);
    }
    oss << "]}";
    return oss.str();
}

std::string TemporalInfoResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\"numChannels\": " << numChannels << ", \"numBins\": " << numBins << "}";
    return oss.str();
}

OptimizationResult ParameterEstimation::levenbergMarquardt(
    const ResidualFn& residualFn,
    const std::vector<double>& initialGuess,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const LevenbergMarquardtOptions& options) {
    OptimizationResult out;
    const std::size_t P = initialGuess.size();
    if (P == 0) return out;

    auto clampVec = [&](std::vector<double>& x) {
        for (std::size_t j = 0; j < P; ++j) {
            if (j < lowerBounds.size()) x[j] = std::max(lowerBounds[j], x[j]);
            if (j < upperBounds.size()) x[j] = std::min(upperBounds[j], x[j]);
        }
    };
    auto evalCost = [&](const std::vector<double>& r, const std::vector<double>& x) {
        double c = 0.0;
        for (double v : r) c += v * v;
        if (options.l1Reg > 0.0 || options.l2Reg > 0.0) {
            for (double v : x) {
                c += options.l1Reg * std::abs(v) + options.l2Reg * v * v;
            }
        }
        return c;
    };

    std::vector<double> x = initialGuess;
    clampVec(x);
    std::vector<double> r = residualFn(x);
    out.evaluations = 1;
    const std::size_t M = r.size();
    if (M == 0) {
        out.bestParams = x;
        return out;
    }

    double cost = evalCost(r, x);
    double lambda = options.initialLambda;

    for (std::size_t iter = 0; iter < options.maxIterations; ++iter) {
        // Finite-difference Jacobian J (M x P)
        DenseMatrix J(M, P, 0.0);
        for (std::size_t j = 0; j < P; ++j) {
            const double h = options.finiteDiffStep * std::max(1.0, std::abs(x[j]));
            std::vector<double> xp = x;
            xp[j] += h;
            clampVec(xp);
            const double actualH = xp[j] - x[j];
            if (std::abs(actualH) < 1e-14) {
                xp[j] = x[j] - h;
                clampVec(xp);
            }
            const double dh = xp[j] - x[j];
            if (std::abs(dh) < 1e-14) continue;
            const auto rp = residualFn(xp);
            ++out.evaluations;
            for (std::size_t i = 0; i < M && i < rp.size(); ++i) {
                J(i, j) = (rp[i] - r[i]) / dh;
            }
        }

        // Normal equations (J^T J + lambda * diag(J^T J) + l2Reg * I) * dx = -J^T r - l2Reg * x
        DenseMatrix A(P, P, 0.0);
        std::vector<double> g(P, 0.0);
        for (std::size_t j = 0; j < P; ++j) {
            double grad = 0.0;
            for (std::size_t i = 0; i < M; ++i) grad += J(i, j) * r[i];
            g[j] = -(grad + options.l2Reg * x[j]);
            for (std::size_t k = j; k < P; ++k) {
                double s = 0.0;
                for (std::size_t i = 0; i < M; ++i) s += J(i, j) * J(i, k);
                A(j, k) = A(k, j) = s;
            }
            const double diag = std::max(A(j, j), 1e-8);
            A(j, j) += lambda * diag + options.l2Reg;
        }

        std::vector<double> dx;
        if (!DenseLinAlg::trySolveLU(A, g, dx)) {
            lambda *= options.lambdaUp;
            continue;
        }

        std::vector<double> cand = x;
        double stepNorm = 0.0;
        for (std::size_t j = 0; j < P; ++j) {
            cand[j] += dx[j];
        }
        clampVec(cand);
        for (std::size_t j = 0; j < P; ++j) {
            stepNorm += (cand[j] - x[j]) * (cand[j] - x[j]);
        }
        stepNorm = std::sqrt(stepNorm);

        const auto rc = residualFn(cand);
        ++out.evaluations;
        const double candCost = evalCost(rc, cand);
        if (candCost < cost) {
            const double improv = cost - candCost;
            x = std::move(cand);
            r = std::move(rc);
            cost = candCost;
            lambda = std::max(1e-12, lambda * options.lambdaDown);
            if (stepNorm < options.paramTol || improv < options.costTol) {
                out.converged = true;
                break;
            }
        } else {
            lambda = std::min(1e12, lambda * options.lambdaUp);
            if (stepNorm < options.paramTol) {
                out.converged = true;
                break;
            }
        }
    }

    out.bestParams = std::move(x);
    out.bestCost = cost;
    return out;
}

OptimizationResult ParameterEstimation::multiStartOptimize(
    const ObjectiveFn& fn,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const MultiStartOptions& options) {
    OptimizationResult best;
    best.bestCost = std::numeric_limits<double>::infinity();
    const std::size_t P = lowerBounds.size();
    if (P == 0 || upperBounds.size() != P) return best;

    auto regFn = [&](const std::vector<double>& x) {
        double c = fn(x);
        if (options.l1Reg > 0.0 || options.l2Reg > 0.0) {
            for (double v : x) {
                c += options.l1Reg * std::abs(v) + options.l2Reg * v * v;
            }
        }
        return c;
    };

    std::mt19937_64 rng(options.seed);
    const std::size_t nStarts = std::max<std::size_t>(1, options.numStarts);
    std::size_t totalEvals = 0;

    // Independent per-dimension Latin Hypercube permutations so multi-start covers
    // off-diagonal regions rather than collapsing onto the 1D main diagonal.
    std::vector<std::vector<std::size_t>> strata(P, std::vector<std::size_t>(nStarts));
    for (std::size_t j = 0; j < P; ++j) {
        std::iota(strata[j].begin(), strata[j].end(), std::size_t{0});
        std::shuffle(strata[j].begin(), strata[j].end(), rng);
    }

    for (std::size_t s = 0; s < nStarts; ++s) {
        std::vector<double> guess(P, 0.0);
        for (std::size_t j = 0; j < P; ++j) {
            const double u = (static_cast<double>(strata[j][s]) +
                              std::uniform_real_distribution<double>(0.0, 1.0)(rng)) /
                             static_cast<double>(nStarts);
            if (options.logSpace && lowerBounds[j] > 0.0 && upperBounds[j] > 0.0) {
                const double lo = std::log(lowerBounds[j]);
                const double hi = std::log(upperBounds[j]);
                guess[j] = std::exp(lo + u * (hi - lo));
            } else {
                guess[j] = lowerBounds[j] + u * (upperBounds[j] - lowerBounds[j]);
            }
        }
        const auto run = nelderMead(regFn, guess, lowerBounds, upperBounds, options.nelderMead);
        totalEvals += run.evaluations;
        if (run.bestCost < best.bestCost) {
            best = run;
        }
    }
    best.evaluations = totalEvals;
    return best;
}

SobolResult ParameterEstimation::sobolAnalyzeBngl(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<std::string>& paramNames,
    const std::vector<double>& lowerBounds,
    const std::vector<double>& upperBounds,
    const std::string& observableName,
    double evalTime,
    const SobolOptions& options) {
    std::size_t targetObsIdx = 0;
    bool hasObs = false;
    for (std::size_t i = 0; i < model.getObservables().size(); ++i) {
        if (model.getObservables()[i].getName() == observableName) {
            targetObsIdx = i;
            hasObs = true;
            break;
        }
    }

    if (!hasObs && !observableName.empty()) {
        throw std::runtime_error("Sobol: unknown observable '" + observableName + "'");
    }
    if (paramNames.size() != lowerBounds.size() || paramNames.size() != upperBounds.size()) {
        throw std::runtime_error("Sobol: parameter and bound counts must match");
    }

    std::vector<ast::Parameter> savedParams;
    savedParams.reserve(paramNames.size());
    for (const auto& name : paramNames) {
        savedParams.push_back(model.getParameters().get(name));
    }
    struct ParamGuard {
        ast::Model& m;
        const std::vector<ast::Parameter>& saved;
        ~ParamGuard() {
            for (const auto& p : saved) {
                m.getParameters().add(p);
            }
            m.getParameters().evaluateAll();
            m.refreshParameterDependentCompartments();
        }
    } guard{model, savedParams};

    auto scalarEval = [&](const std::vector<double>& theta) -> double {
        for (std::size_t i = 0; i < paramNames.size() && i < theta.size(); ++i) {
            setTrialParameter(model, paramNames[i], theta[i]);
        }
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();
        const auto netCopy = cloneNetworkWithRefreshedSeeds(model, network);
        engine::OdeIntegrator integ(model, netCopy);
        engine::OdeOptions odeOpts;
        odeOpts.method = "cvode";
        odeOpts.tStart = 0.0;
        odeOpts.tEnd = std::max(evalTime, 1e-9);
        odeOpts.nSteps = 10;
        odeOpts.atol = 1e-8;
        odeOpts.rtol = 1e-6;
        const auto res = integ.integrate(odeOpts);
        if (hasObs && !res.observables.empty() && targetObsIdx < res.observables.back().size()) {
            return res.observables.back()[targetObsIdx];
        }
        return (!res.concentrations.empty() && !res.concentrations.back().empty())
            ? res.concentrations.back()[0]
            : 0.0;
    };

    return sobolAnalyze(scalarEval, lowerBounds, upperBounds, paramNames, options);
}

std::vector<std::size_t> ParameterEstimation::systematicResample(
    const std::vector<double>& weights,
    std::size_t nSamples,
    std::uint64_t seed) {
    if (weights.empty()) {
        throw std::invalid_argument("ParameterEstimation::systematicResample: empty weights");
    }
    if (nSamples == 0) {
        return {};
    }

    const std::size_t n = weights.size();
    double sumW = 0.0;
    for (double w : weights) {
        if (!std::isfinite(w) || w < 0.0) {
            throw std::invalid_argument(
                "ParameterEstimation::systematicResample: weights must be finite and non-negative");
        }
        sumW += w;
    }

    std::vector<double> cdf(n, 0.0);
    if (sumW > 0.0) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            acc += weights[i] / sumW;
            cdf[i] = acc;
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            cdf[i] = static_cast<double>(i + 1) / static_cast<double>(n);
        }
    }
    cdf.back() = 1.0;

    std::mt19937_64 rng(seed);
    const double step = 1.0 / static_cast<double>(nSamples);
    const double u0 = std::uniform_real_distribution<double>(0.0, step)(rng);

    std::vector<std::size_t> indices;
    indices.reserve(nSamples);
    std::size_t j = 0;
    for (std::size_t k = 0; k < nSamples; ++k) {
        const double u = u0 + static_cast<double>(k) * step;
        while (j + 1 < n && cdf[j] < u) {
            ++j;
        }
        indices.push_back(j);
    }
    return indices;
}

PosteriorPredictiveResult ParameterEstimation::posteriorPredictive(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<std::string>& paramNames,
    const std::vector<std::vector<double>>& particles,
    const std::vector<double>& weights,
    const PosteriorPredictiveOptions& options) {
    if (particles.empty()) {
        throw std::invalid_argument("Posterior contains no particles");
    }
    if (options.nSamples == 0) {
        throw std::invalid_argument("PosteriorPredictive: nSamples must be positive");
    }
    if (!std::isfinite(options.tEnd) || options.tEnd <= 0.0) {
        throw std::invalid_argument("PosteriorPredictive: tEnd must be finite and positive");
    }
    for (const auto& p : particles) {
        if (p.size() != paramNames.size()) {
            throw std::invalid_argument(
                "PosteriorPredictive: particle length does not match paramNames");
        }
    }

    std::vector<double> effWeights = weights;
    if (effWeights.empty()) {
        effWeights.assign(particles.size(), 1.0 / static_cast<double>(particles.size()));
    } else if (effWeights.size() != particles.size()) {
        throw std::invalid_argument(
            "PosteriorPredictive: weights length does not match particles");
    }

    std::string normMethod = options.method;
    for (char& c : normMethod) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (normMethod != "ode" && normMethod != "ssa") {
        throw std::invalid_argument(
            "PosteriorPredictive: method must be 'ode' or 'ssa', got '" + options.method + "'");
    }

    for (double lvl : options.credibleLevels) {
        if (!std::isfinite(lvl) || lvl <= 0.0 || lvl >= 1.0) {
            throw std::invalid_argument(
                "PosteriorPredictive: credibleLevels entries must lie in (0, 1)");
        }
    }

    // Resolve observables to track
    const auto& modelObs = model.getObservables();
    std::vector<std::size_t> obsIndices;
    std::vector<std::string> obsNames;
    if (options.observables.empty()) {
        obsIndices.reserve(modelObs.size());
        obsNames.reserve(modelObs.size());
        for (std::size_t i = 0; i < modelObs.size(); ++i) {
            obsIndices.push_back(i);
            obsNames.push_back(modelObs[i].getName());
        }
    } else {
        for (const auto& reqName : options.observables) {
            bool found = false;
            for (std::size_t i = 0; i < modelObs.size(); ++i) {
                if (modelObs[i].getName() == reqName) {
                    obsIndices.push_back(i);
                    obsNames.push_back(reqName);
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::invalid_argument(
                    "PosteriorPredictive: unknown observable '" + reqName + "'");
            }
        }
    }

    // Validate parameter names and install RAII restore guard
    std::vector<ast::Parameter> savedParams;
    savedParams.reserve(paramNames.size());
    for (const auto& pname : paramNames) {
        savedParams.push_back(model.getParameters().get(pname));
    }
    struct ParamGuard {
        ast::Model& m;
        const std::vector<ast::Parameter>& saved;
        ~ParamGuard() {
            for (const auto& p : saved) {
                m.getParameters().add(p);
            }
            m.getParameters().evaluateAll();
            m.refreshParameterDependentCompartments();
        }
    } guard{model, savedParams};

    const auto sampledIndices = systematicResample(effWeights, options.nSamples, options.seed);
    std::mt19937_64 simSeedRng(options.seed ^ 0x9e3779b97f4a7c15ULL);

    PosteriorPredictiveResult result;
    result.observableOrder = obsNames;
    result.keepTrajectories = options.keepTrajectories;

    std::vector<std::vector<std::vector<double>>> trajsByObs(obsNames.size());
    const std::size_t replicateCount =
        (normMethod == "ssa") ? std::max<std::size_t>(1, options.ssaReplicates) : 1;

    for (std::size_t idx : sampledIndices) {
        const auto& theta = particles[idx];
        for (std::size_t i = 0; i < paramNames.size(); ++i) {
            model.getParameters().add(
                ast::Parameter(paramNames[i], ast::Expression::number(theta[i])));
        }
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();

        for (std::size_t rep = 0; rep < replicateCount; ++rep) {
            try {
                engine::GeneratedNetwork netCopy = network;
                netCopy.resetSimulationSession();
                const auto& seeds = model.getSeedSpecies();
                for (std::size_t k = 0; k < seeds.size() && k < netCopy.seedSpeciesIndices.size(); ++k) {
                    const std::size_t spIdx = netCopy.seedSpeciesIndices[k];
                    if (spIdx < netCopy.species.size()) {
                        const double amt = seeds[k].getAmount().evaluate([&](const std::string& nm) {
                            return model.getParameters().evaluate(nm);
                        }, 0.0);
                        if (std::isfinite(amt)) {
                            netCopy.species.get(spIdx).setAmount(amt);
                        }
                    }
                }

                engine::OdeIntegrator integ(model, netCopy);
                engine::OdeOptions odeOpts;
                odeOpts.method = (normMethod == "ssa") ? "ssa" : "cvode";
                odeOpts.tStart = 0.0;
                odeOpts.tEnd = options.tEnd;
                odeOpts.nSteps = std::max<std::size_t>(1, options.nSteps);
                odeOpts.atol = 1e-8;
                odeOpts.rtol = 1e-6;
                if (normMethod == "ssa") {
                    odeOpts.seed = static_cast<unsigned int>(1u + (simSeedRng() % 2147483646u));
                }

                const auto simRes = integ.integrate(odeOpts);
                if (simRes.truncated || simRes.timePoints.empty() ||
                    simRes.observables.size() != simRes.timePoints.size()) {
                    ++result.nFailed;
                    continue;
                }

                if (result.times.empty()) {
                    result.times = simRes.timePoints;
                }
                const std::size_t nTime = result.times.size();
                if (simRes.timePoints.size() != nTime) {
                    ++result.nFailed;
                    continue;
                }

                for (std::size_t o = 0; o < obsIndices.size(); ++o) {
                    const std::size_t modelObsIdx = obsIndices[o];
                    std::vector<double> series(nTime, 0.0);
                    for (std::size_t t = 0; t < nTime; ++t) {
                        if (modelObsIdx < simRes.observables[t].size()) {
                            series[t] = simRes.observables[t][modelObsIdx];
                        }
                    }
                    trajsByObs[o].push_back(std::move(series));
                }
                ++result.nSuccessful;
            } catch (...) {
                ++result.nFailed;
            }
        }
    }

    auto linearQuantile = [](const std::vector<double>& sorted, double p) -> double {
        const std::size_t n = sorted.size();
        if (n == 0) return 0.0;
        if (n == 1 || p <= 0.0) return sorted.front();
        if (p >= 1.0) return sorted.back();
        const double index = p * static_cast<double>(n - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(index));
        const std::size_t hi = std::min(n - 1, static_cast<std::size_t>(std::ceil(index)));
        const double frac = index - static_cast<double>(lo);
        if (lo == hi) return sorted[lo];
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };

    const std::size_t nTime = result.times.size();
    for (std::size_t o = 0; o < obsNames.size(); ++o) {
        const auto& trajs = trajsByObs[o];
        if (trajs.empty()) continue;

        ObservablePrediction pred;
        pred.mean.assign(nTime, 0.0);
        pred.median.assign(nTime, 0.0);
        pred.bands.reserve(options.credibleLevels.size());
        for (double lvl : options.credibleLevels) {
            PredictionBand band;
            band.level = lvl;
            band.lower.assign(nTime, 0.0);
            band.upper.assign(nTime, 0.0);
            pred.bands.push_back(std::move(band));
        }

        const std::size_t nTrajs = trajs.size();
        std::vector<double> vals(nTrajs, 0.0);
        for (std::size_t t = 0; t < nTime; ++t) {
            double sum = 0.0;
            for (std::size_t j = 0; j < nTrajs; ++j) {
                const double v = (t < trajs[j].size()) ? trajs[j][t] : 0.0;
                vals[j] = v;
                sum += v;
            }
            pred.mean[t] = sum / static_cast<double>(nTrajs);
            std::sort(vals.begin(), vals.end());
            pred.median[t] = linearQuantile(vals, 0.5);
            for (std::size_t b = 0; b < pred.bands.size(); ++b) {
                const double alpha = pred.bands[b].level;
                pred.bands[b].lower[t] = linearQuantile(vals, (1.0 - alpha) * 0.5);
                pred.bands[b].upper[t] = linearQuantile(vals, (1.0 + alpha) * 0.5);
            }
        }
        if (options.keepTrajectories) {
            pred.trajectories = trajs;
        }
        result.observables.emplace(obsNames[o], std::move(pred));
    }

    return result;
}

std::string PosteriorPredictiveResult::toJSON() const {
    auto writeArr = [](std::ostringstream& oss, const std::vector<double>& v) {
        oss << "[";
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) oss << ",";
            oss << bng::io::formatJsonDouble(v[i]);
        }
        oss << "]";
    };

    std::ostringstream oss;
    oss << "{\"times\":";
    writeArr(oss, times);
    oss << ",\"observables\":{";
    bool firstObs = true;
    for (const auto& name : observableOrder) {
        const auto it = observables.find(name);
        if (it == observables.end()) continue;
        if (!firstObs) oss << ",";
        firstObs = false;
        const auto& pred = it->second;
        oss << "\"" << bng::io::escapeJsonString(name) << "\":{";
        oss << "\"mean\":";
        writeArr(oss, pred.mean);
        oss << ",\"median\":";
        writeArr(oss, pred.median);
        oss << ",\"bands\":[";
        for (std::size_t b = 0; b < pred.bands.size(); ++b) {
            if (b > 0) oss << ",";
            oss << "{\"level\":" << bng::io::formatJsonDouble(pred.bands[b].level)
                << ",\"lower\":";
            writeArr(oss, pred.bands[b].lower);
            oss << ",\"upper\":";
            writeArr(oss, pred.bands[b].upper);
            oss << "}";
        }
        oss << "]";
        if (keepTrajectories) {
            oss << ",\"trajectories\":[";
            for (std::size_t j = 0; j < pred.trajectories.size(); ++j) {
                if (j > 0) oss << ",";
                writeArr(oss, pred.trajectories[j]);
            }
            oss << "]";
        }
        oss << "}";
    }
    oss << "},\"n_successful\":" << nSuccessful
        << ",\"n_failed\":" << nFailed << "}";
    return oss.str();
}

} // namespace bng::analysis
