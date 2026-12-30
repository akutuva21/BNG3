#include "analysis/LnaAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "ast/Model.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

DenseMatrix buildStoichMatrix(
    const engine::GeneratedNetwork& network,
    const std::vector<engine::OdeIntegrator::CompiledReaction>& compiledRxns) {
    const std::size_t nS = network.species.size();
    const std::size_t nR = compiledRxns.size();
    DenseMatrix N(nS, nR, 0.0);
    for (std::size_t r = 0; r < nR; ++r) {
        for (const std::size_t ri : compiledRxns[r].reactantIndices) {
            if (ri < nS) N(ri, r) -= 1.0;
        }
        for (const std::size_t pi : compiledRxns[r].productIndices) {
            if (pi < nS) N(pi, r) += 1.0;
        }
    }
    return N;
}

std::vector<double> computeReactionFluxes(
    const engine::OdeIntegrator& integrator,
    double t,
    const std::vector<double>& state) {
    const auto& compiledRxns = integrator.getCompiledReactions();
    const auto coeffs = integrator.evaluateRateCoefficients(t, state.data());
    std::vector<double> fluxes(compiledRxns.size(), 0.0);
    for (std::size_t r = 0; r < compiledRxns.size(); ++r) {
        double f = coeffs[r];
        if (!compiledRxns[r].isAbsoluteFlux) {
            for (const std::size_t ri : compiledRxns[r].reactantIndices) {
                f *= state[ri];
            }
        }
        fluxes[r] = std::isfinite(f) ? f : 0.0;
    }
    return fluxes;
}

DenseMatrix computeFullJacobian(
    const engine::OdeIntegrator& integrator,
    std::size_t nS,
    double t,
    const std::vector<double>& state,
    double step) {
    DenseMatrix J(nS, nS, 0.0);
    std::vector<double> yPert = state;
    std::vector<double> fPlus(nS, 0.0), fMinus(nS, 0.0);
    for (std::size_t c = 0; c < nS; ++c) {
        const double h = std::max(1e-8, step * std::max(1.0, std::abs(state[c])));
        const double orig = yPert[c];
        yPert[c] = orig + h;
        integrator.derivs(t, yPert.data(), fPlus.data());
        if (orig >= h) {
            yPert[c] = orig - h;
            integrator.derivs(t, yPert.data(), fMinus.data());
            for (std::size_t r = 0; r < nS; ++r) {
                J(r, c) = (fPlus[r] - fMinus[r]) / (2.0 * h);
            }
        } else {
            integrator.derivs(t, state.data(), fMinus.data());
            for (std::size_t r = 0; r < nS; ++r) {
                J(r, c) = (fPlus[r] - fMinus[r]) / h;
            }
        }
        yPert[c] = orig;
    }
    return J;
}

DenseMatrix buildReducedJacobian(
    const DenseMatrix& Jfull,
    const ConservedSubspaceResult& sub) {
    const std::size_t r = sub.reducedDim;
    const std::size_t nS = sub.fullDim;
    DenseMatrix A_I(r, r, 0.0);
    // A_I = P_I * J_full * L
    for (std::size_t i = 0; i < r; ++i) {
        const std::size_t rowFull = sub.independentIndices[i];
        for (std::size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (std::size_t c = 0; c < nS; ++c) {
                s += Jfull(rowFull, c) * sub.L(c, j);
            }
            A_I(i, j) = s;
        }
    }
    return A_I;
}

DenseMatrix buildReducedDiffusion(
    const DenseMatrix& N,
    const std::vector<double>& fluxes,
    const ConservedSubspaceResult& sub,
    double volume) {
    const std::size_t r = sub.reducedDim;
    const std::size_t nR = fluxes.size();
    DenseMatrix D_I(r, r, 0.0);
    if (!std::isfinite(volume) || volume <= 0.0) {
        throw std::invalid_argument("LnaAnalyzer: volume must be finite and positive");
    }
    const double invV = 1.0 / volume;
    for (std::size_t rxn = 0; rxn < nR; ++rxn) {
        const double v = std::abs(fluxes[rxn]) * invV;
        if (v == 0.0) continue;
        for (std::size_t i = 0; i < r; ++i) {
            const double ni = N(sub.independentIndices[i], rxn);
            if (ni == 0.0) continue;
            for (std::size_t j = 0; j < r; ++j) {
                const double nj = N(sub.independentIndices[j], rxn);
                D_I(i, j) += v * ni * nj;
            }
        }
    }
    return D_I;
}

} // namespace

LnaResult LnaAnalyzer::analyzeAtState(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<double>& state,
    double time,
    const LnaOptions& options) {
    const std::size_t nS = network.species.size();
    if (state.size() != nS) {
        throw std::runtime_error("LnaAnalyzer: state size does not match species count");
    }

    engine::requireNoDelayedSemantics(model, network, "LnaAnalyzer");
    engine::OdeIntegrator integrator(model, network);
    const auto& compiledRxns = integrator.getCompiledReactions();
    const auto& fixedSpecies = integrator.getFixedSpecies();

    const DenseMatrix N = buildStoichMatrix(network, compiledRxns);
    const ConservedSubspaceResult sub =
        DenseLinAlg::conservedSubspace(N, fixedSpecies, options.conservationTol);

    LnaResult res;
    res.fullDim = nS;
    res.reducedDim = sub.reducedDim;
    res.steadyState = state;
    res.independentSpeciesIndices = sub.independentIndices;
    res.fixedSpeciesIndices = sub.fixedIndices;
    res.conservationLaws = sub.conservationLaws;
    res.speciesNames.resize(nS);
    for (std::size_t i = 0; i < nS; ++i) {
        res.speciesNames[i] = network.species.get(i).canonicalName();
    }

    res.covarianceMatrix = DenseMatrix(nS, nS, 0.0);
    res.correlationMatrix = DenseMatrix::identity(nS);
    res.variances.assign(nS, 0.0);
    res.stdDevs.assign(nS, 0.0);
    res.fanoFactors.assign(nS, 0.0);
    res.cv.assign(nS, 0.0);

    if (sub.reducedDim == 0) {
        res.isStable = true;
        res.isCovariancePsd = true;
        return res;
    }

    const DenseMatrix Jfull = computeFullJacobian(integrator, nS, time, state, options.jacobianStep);
    const auto fluxes = computeReactionFluxes(integrator, time, state);
    res.reducedJacobian = buildReducedJacobian(Jfull, sub);
    res.reducedDiffusion = buildReducedDiffusion(N, fluxes, sub, options.volume);

    const auto eigs = DenseLinAlg::francisQrEigen(res.reducedJacobian);
    res.isStable = !eigs.empty();
    for (const auto& lam : eigs) {
        if (!std::isfinite(lam.real()) || lam.real() >= 0.0) {
            res.isStable = false;
            break;
        }
    }

    res.reducedCovariance = DenseLinAlg::solveLyapunov(res.reducedJacobian, res.reducedDiffusion);

    // Symmetrize reduced covariance
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        for (std::size_t j = i + 1; j < sub.reducedDim; ++j) {
            const double avg = 0.5 * (res.reducedCovariance(i, j) + res.reducedCovariance(j, i));
            res.reducedCovariance(i, j) = res.reducedCovariance(j, i) = avg;
        }
    }

    // Residual ||A_I Sigma_I + Sigma_I A_I^T + D_I||_F
    const DenseMatrix AS = res.reducedJacobian.matmul(res.reducedCovariance);
    const DenseMatrix SAT = AS.transpose();
    double resSq = 0.0;
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        for (std::size_t j = 0; j < sub.reducedDim; ++j) {
            const double rVal = AS(i, j) + SAT(i, j) + res.reducedDiffusion(i, j);
            resSq += rVal * rVal;
        }
    }
    res.lyapunovResidual = std::sqrt(resSq);

    // Lift back: Sigma = L * Sigma_I * L^T (guarantees zero variance on $ fixed species and conserved pools)
    res.covarianceMatrix = sub.L.matmul(res.reducedCovariance).matmul(sub.L.transpose());
    for (std::size_t i = 0; i < nS; ++i) {
        for (std::size_t j = i + 1; j < nS; ++j) {
            const double avg = 0.5 * (res.covarianceMatrix(i, j) + res.covarianceMatrix(j, i));
            res.covarianceMatrix(i, j) = res.covarianceMatrix(j, i) = avg;
        }
    }

    // Check PSD via Jacobi eigensolver
    const auto covEig = DenseLinAlg::jacobiEigen(res.covarianceMatrix);
    res.minCovarianceEigenvalue = covEig.eigenvalues.empty() ? 0.0 : covEig.eigenvalues.back();
    res.isCovariancePsd = (res.minCovarianceEigenvalue >= -1e-9);

    for (std::size_t i = 0; i < nS; ++i) {
        const double var = std::max(0.0, res.covarianceMatrix(i, i));
        res.variances[i] = var;
        res.stdDevs[i] = std::sqrt(var);
        if (state[i] > 1e-12) {
            res.fanoFactors[i] = var / state[i];
            res.cv[i] = res.stdDevs[i] / state[i];
        }
    }
    for (std::size_t i = 0; i < nS; ++i) {
        for (std::size_t j = 0; j < nS; ++j) {
            if (i == j) {
                res.correlationMatrix(i, j) = 1.0;
            } else {
                const double denom = res.stdDevs[i] * res.stdDevs[j];
                res.correlationMatrix(i, j) = (denom > 1e-30)
                    ? std::clamp(res.covarianceMatrix(i, j) / denom, -1.0, 1.0)
                    : 0.0;
            }
        }
    }
    return res;
}

LnaResult LnaAnalyzer::analyzeSteadyState(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const LnaOptions& options) {
    engine::requireNoDelayedSemantics(model, network, "LnaAnalyzer");
    engine::GeneratedNetwork netCopy = network;
    netCopy.resetSimulationSession();
    engine::OdeIntegrator integrator(model, netCopy);
    engine::OdeOptions odeOpts;
    odeOpts.method = "cvode";
    odeOpts.tStart = 0.0;
    odeOpts.tEnd = options.steadyStateEnd;
    odeOpts.nSteps = options.steadyStateSteps;
    odeOpts.steadyState = true;
    odeOpts.steadyStateTol = 1e-9;
    const auto odeRes = integrator.integrate(odeOpts);
    if (odeRes.concentrations.empty()) {
        throw std::runtime_error("LnaAnalyzer: failed to reach steady state");
    }
    return analyzeAtState(model, network, odeRes.concentrations.back(), odeRes.timePoints.back(), options);
}

LnaTimeCourseResult LnaAnalyzer::analyzeTimeCourse(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const engine::OdeResult& odeResult,
    const LnaOptions& options) {
    const std::size_t nS = network.species.size();
    const std::size_t nT = odeResult.timePoints.size();
    if (nT != odeResult.concentrations.size()) {
        throw std::runtime_error("LnaAnalyzer: time and concentration lengths differ");
    }
    for (std::size_t i = 0; i < nT; ++i) {
        if (odeResult.concentrations[i].size() != nS ||
            !std::isfinite(odeResult.timePoints[i]) ||
            (i && odeResult.timePoints[i] < odeResult.timePoints[i - 1])) {
            throw std::runtime_error("LnaAnalyzer: invalid trajectory dimensions or times");
        }
    }

    engine::requireNoDelayedSemantics(model, network, "LnaAnalyzer");
    engine::OdeIntegrator integrator(model, network);
    const auto& compiledRxns = integrator.getCompiledReactions();
    const auto& fixedSpecies = integrator.getFixedSpecies();
    const DenseMatrix N = buildStoichMatrix(network, compiledRxns);
    const ConservedSubspaceResult sub =
        DenseLinAlg::conservedSubspace(N, fixedSpecies, options.conservationTol);
    const std::size_t r = sub.reducedDim;

    LnaTimeCourseResult out;
    out.timePoints = odeResult.timePoints;
    out.means = odeResult.concentrations;
    out.reducedDim = r;
    out.fullDim = nS;
    out.variances.assign(nT, std::vector<double>(nS, 0.0));
    out.fano.assign(nT, std::vector<double>(nS, 0.0));

    if (nT == 0 || r == 0) return out;

    DenseMatrix SigmaI(r, r, 0.0); // Initial deterministic state has zero covariance
    const auto recordStep = [&](std::size_t k) {
        const DenseMatrix SigmaFull = sub.L.matmul(SigmaI).matmul(sub.L.transpose());
        for (std::size_t i = 0; i < nS; ++i) {
            const double var = std::max(0.0, SigmaFull(i, i));
            out.variances[k][i] = var;
            out.fano[k][i] = (odeResult.concentrations[k][i] > 1e-12)
                ? (var / odeResult.concentrations[k][i])
                : 0.0;
        }
    };
    recordStep(0);

    const auto rhsLyap = [&](const DenseMatrix& A, const DenseMatrix& D, const DenseMatrix& S) -> DenseMatrix {
        DenseMatrix AS = A.matmul(S);
        DenseMatrix res(r, r, 0.0);
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < r; ++j) {
                res(i, j) = AS(i, j) + AS(j, i) + D(i, j);
            }
        }
        return res;
    };

    for (std::size_t k = 1; k < nT; ++k) {
        const double t0 = odeResult.timePoints[k - 1];
        const double t1 = odeResult.timePoints[k];
        const double dtTotal = t1 - t0;
        if (dtTotal <= 0.0) {
            recordStep(k);
            continue;
        }
        const auto& y0 = odeResult.concentrations[k - 1];
        const auto& y1 = odeResult.concentrations[k];
        // Interpolate the supplied mean trajectory at each RK stage, including
        // internal substeps. Replaying the whole interval per step changes D(t).
        const auto coefficients = [&](double fraction) {
            const double t = t0 + fraction * dtTotal;
            std::vector<double> y(nS);
            for (std::size_t i = 0; i < nS; ++i) {
                y[i] = (1.0 - fraction) * y0[i] + fraction * y1[i];
            }
            return std::make_pair(
                buildReducedJacobian(computeFullJacobian(integrator, nS, t, y, options.jacobianStep), sub),
                buildReducedDiffusion(N, computeReactionFluxes(integrator, t, y), sub, options.volume));
        };
        const auto mid = coefficients(0.5);
        double maxNorm = 0.0;
        for (const double v : mid.first.data) maxNorm += std::abs(v);
        const double steps = std::ceil(dtTotal * maxNorm * 2.0);
        if (!std::isfinite(steps) || steps >= static_cast<double>(std::numeric_limits<std::size_t>::max())) {
            throw std::runtime_error("LnaAnalyzer: invalid covariance integration step count");
        }
        const std::size_t nSub = std::max<std::size_t>(1, static_cast<std::size_t>(steps));
        const double dt = dtTotal / static_cast<double>(nSub);
        auto start = coefficients(0.0);
        for (std::size_t step = 0; step < nSub; ++step) {
            const auto middle = nSub == 1 ? mid : coefficients((step + 0.5) / nSub);
            auto end = coefficients(static_cast<double>(step + 1) / nSub);
            const DenseMatrix k1 = rhsLyap(start.first, start.second, SigmaI);
            DenseMatrix S2(r, r), S3(r, r), S4(r, r);
            for (std::size_t m = 0; m < r * r; ++m) S2.data[m] = SigmaI.data[m] + 0.5 * dt * k1.data[m];
            const DenseMatrix k2 = rhsLyap(middle.first, middle.second, S2);
            for (std::size_t m = 0; m < r * r; ++m) S3.data[m] = SigmaI.data[m] + 0.5 * dt * k2.data[m];
            const DenseMatrix k3 = rhsLyap(middle.first, middle.second, S3);
            for (std::size_t m = 0; m < r * r; ++m) S4.data[m] = SigmaI.data[m] + dt * k3.data[m];
            const DenseMatrix k4 = rhsLyap(end.first, end.second, S4);
            start = std::move(end);
            for (std::size_t m = 0; m < r * r; ++m) {
                SigmaI.data[m] += (dt / 6.0) * (k1.data[m] + 2.0 * k2.data[m] + 2.0 * k3.data[m] + k4.data[m]);
            }
        }
        recordStep(k);
    }

    return out;
}

SelectedLnaResult LnaAnalyzer::analyzeSelectedEndpoint(
    const ast::Model& model, const engine::GeneratedNetwork& net,
    const engine::OdeResult& path, const std::vector<std::string>& names,
    const SelectedLnaOptions& opts) {
    const std::size_t n = net.species.size(), k = names.size();
    if (!k || !n || !std::isfinite(opts.volume) || opts.volume <= 0 ||
        !std::isfinite(opts.rtol) || opts.rtol <= 0 || !std::isfinite(opts.atol) ||
        opts.atol <= 0 || !opts.maxAttempts)
        throw std::invalid_argument("Selected LNA: invalid dimensions, volume or tolerances");
    const auto limit = std::vector<double>().max_size();
    if (k > limit || n > limit-k || n+k > limit/k)
        throw std::length_error("Selected LNA: workspace size overflow");
    if (!net.generationConverged || net.generationPrunedSpecies)
        throw std::invalid_argument("Selected LNA requires a complete, unpruned generated network");
    if (!model.getEvents().empty() || !model.getSimulationProtocol().empty() ||
        !model.getCompartments().empty())
        throw std::invalid_argument("Selected LNA does not support events, protocols or explicit compartments");
    engine::requireNoDelayedSemantics(model, net, "selected LNA");
    if (path.truncated || path.stoppedByCondition || path.batchSize || path.eventCount ||
        !path.firingLog.empty() || path.timePoints.empty() || path.timePoints.size() != path.concentrations.size())
        throw std::invalid_argument("Selected LNA requires a complete deterministic mean path");
    for (std::size_t i = 0; i < path.timePoints.size(); ++i) {
        if (!std::isfinite(path.timePoints[i]) || (i && !(path.timePoints[i] > path.timePoints[i-1])) ||
            path.concentrations[i].size() != n)
            throw std::invalid_argument("Selected LNA: invalid mean trajectory dimensions or times");
        for (double x : path.concentrations[i]) if (!std::isfinite(x) || x < 0)
            throw std::invalid_argument("Selected LNA: nonfinite or negative mean");
    }
    const engine::OdeIntegrator integ(model, net);
    const auto& fixed = integ.getFixedSpecies();
    for (std::size_t i = 0; i < n; ++i) if (fixed[i])
        for (const auto& row : path.concentrations) if (row[i] != path.concentrations.front()[i])
            throw std::invalid_argument("Selected LNA: fixed species varies along mean path");
    const auto& rxns = integ.getCompiledReactions();
    for (const auto& r : rxns) {
        if (r.isFunctional || r.isTimeDependent || r.isAbsoluteFlux || r.isRateRuleChannel ||
            r.reactantIndices.size() > 2 || !std::isfinite(r.rateConstant) || r.rateConstant < 0)
            throw std::invalid_argument("Selected LNA requires nonnegative constant mass-action coefficients and at most two reactants");
    }
    const std::size_t cov = n*k, dim = cov+k*k;
    std::vector<double> z(dim); // [species x observables adjoint | k x k covariance]
    SelectedLnaResult out{path.timePoints.back(), names, std::vector<double>(k), DenseMatrix(k,k)};
    const auto& groups = integ.getCompiledGroups();
    for (std::size_t a = 0; a < k; ++a) {
        if (std::find(names.begin(), names.begin()+a, names[a]) != names.begin()+a)
            throw std::invalid_argument("Selected LNA: duplicate observable " + names[a]);
        const auto g = std::find_if(groups.begin(), groups.end(), [&](const auto& group) {
            return group.name == names[a];
        });
        if (g == groups.end()) throw std::invalid_argument("Selected LNA: unknown observable " + names[a]);
        for (const auto& [i,w] : g->entries) {
            if (!fixed[i]) z[i*k+a] += w;
            out.means[a] += w * path.concentrations.back()[i];
        }
        if (!std::isfinite(out.means[a])) throw std::runtime_error("Selected LNA: nonfinite observable mean");
    }
    std::vector<double> d1(dim), d2(dim), d3(dim), d4(dim), trial(dim), jump(k), y(n);
    std::size_t attempts = 0;
    for (std::size_t hi = path.timePoints.size()-1; hi > 0; --hi) {
        const double span = path.timePoints[hi] - path.timePoints[hi-1];
        if (!std::isfinite(span)) throw std::invalid_argument("Selected LNA: nonfinite time interval");
        // Reverse elapsed time: U'=J^T U, K'=U^T D U. Form only nu^T U for each channel.
        const auto rhs = [&](double s, const std::vector<double>& v, std::vector<double>& d) {
            const double f = s/span;
            for (std::size_t i = 0; i < n; ++i)
                y[i] = (1-f)*path.concentrations[hi][i] + f*path.concentrations[hi-1][i];
            std::fill(d.begin(), d.end(), 0.0);
            for (const auto& r : rxns) {
                std::fill(jump.begin(), jump.end(), 0.0);
                for (auto i : r.productIndices) if (!fixed[i])
                    for (std::size_t a = 0; a < k; ++a) jump[a] += v[i*k+a];
                for (auto i : r.reactantIndices) if (!fixed[i])
                    for (std::size_t a = 0; a < k; ++a) jump[a] -= v[i*k+a];
                double flux = r.rateConstant;
                const auto& reactants = r.reactantIndices;
                for (std::size_t j = 0; j < reactants.size(); ++j) {
                    const auto i = reactants[j];
                    flux *= y[i];
                    if (fixed[i]) continue;
                    // Product rule without division: valid at zero and for repeated reactants.
                    const double grad = reactants.size() == 2 ? r.rateConstant*y[reactants[1-j]] : r.rateConstant;
                    for (std::size_t a = 0; a < k; ++a) d[i*k+a] += grad*jump[a];
                }
                for (std::size_t a = 0; a < k; ++a)
                    for (std::size_t b = a; b < k; ++b)
                        d[cov+a*k+b] += (flux/opts.volume)*jump[a]*jump[b];
            }
        };
        // Embedded Bogacki-Shampine 3(2). The accepted quadrature has positive weights.
        double s = 0, h = span;
        while (s < span) {
            if (++attempts > opts.maxAttempts || s+h == s || h <= 0)
                throw std::runtime_error("Selected LNA: adjoint step budget or precision exhausted");
            rhs(s,z,d1);
            for (std::size_t j = 0; j < dim; ++j) trial[j] = z[j]+(h/2)*d1[j];
            rhs(s+h/2,trial,d2);
            for (std::size_t j = 0; j < dim; ++j) trial[j] = z[j]+(3*h/4)*d2[j];
            rhs(s+3*h/4,trial,d3);
            for (std::size_t j = 0; j < dim; ++j) trial[j] = z[j]+h*(2*d1[j]/9+d2[j]/3+4*d3[j]/9);
            rhs(std::min(span,s+h),trial,d4);
            double error = 0;
            for (std::size_t j = 0; j < dim; ++j) {
                const double e = h*(-5*d1[j]+6*d2[j]+8*d3[j]-9*d4[j])/72;
                const double scale = opts.atol + opts.rtol*std::max(std::abs(z[j]),std::abs(trial[j]));
                if (!std::isfinite(e) || !std::isfinite(trial[j]) || !std::isfinite(scale)) {
                    error = std::numeric_limits<double>::infinity();
                    break;
                }
                error = std::max(error,std::abs(e)/scale);
            }
            if (error <= 1) {
                s = h >= span-s ? span : s+h;
                z.swap(trial);
            }
            h = std::min(span-s,h*std::clamp(0.9/std::cbrt(std::max(error,1e-12)),0.2,5.0));
        }
    }
    for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = a; b < k; ++b)
            out.covariance(a,b) = out.covariance(b,a) = z[cov+a*k+b];
    return out;
}

std::string LnaResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"fullDim\": " << fullDim << ",\n";
    oss << "  \"reducedDim\": " << reducedDim << ",\n";
    oss << "  \"isStable\": " << (isStable ? "true" : "false") << ",\n";
    oss << "  \"isCovariancePsd\": " << (isCovariancePsd ? "true" : "false") << ",\n";
    oss << "  \"minCovarianceEigenvalue\": " << io::formatJsonDouble(minCovarianceEigenvalue) << ",\n";
    oss << "  \"lyapunovResidual\": " << io::formatJsonDouble(lyapunovResidual) << ",\n";
    oss << "  \"variances\": [";
    for (std::size_t i = 0; i < variances.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(variances[i]);
    }
    oss << "],\n";
    oss << "  \"fanoFactors\": [";
    for (std::size_t i = 0; i < fanoFactors.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << io::formatJsonDouble(fanoFactors[i]);
    }
    oss << "]\n";
    oss << "}\n";
    return oss.str();
}

} // namespace bng::analysis
