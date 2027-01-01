#include "analysis/QssaReducer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "analysis/DenseLinAlg.hpp"
#include "engine/DelayedSemanticsGuard.hpp"
#include "engine/OdeIntegrator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

DenseMatrix computeFdJacobian(
    const engine::OdeIntegrator& integ,
    double t,
    const std::vector<double>& y,
    double step) {
    const std::size_t n = y.size();
    DenseMatrix J(n, n, 0.0);
    std::vector<double> yp = y, ym = y;
    std::vector<double> fp(n, 0.0), fm(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const double h = step * std::max(1.0, std::abs(y[j]));
        yp[j] = y[j] + h;
        ym[j] = std::max(0.0, y[j] - h);
        const double denom = yp[j] - ym[j];
        integ.derivs(t, yp.data(), fp.data());
        integ.derivs(t, ym.data(), fm.data());
        for (std::size_t i = 0; i < n; ++i) {
            J(i, j) = (fp[i] - fm[i]) / denom;
        }
        yp[j] = y[j];
        ym[j] = y[j];
    }
    return J;
}

} // namespace

QssaResult QssaReducer::reduce(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const QssaOptions& options) {
    engine::requireNoDelayedSemantics(model, network, "QssaReducer");
    if (!model.getEvents().empty()) {
        throw std::runtime_error("QssaReducer: native events are not supported");
    }
    QssaResult res;
    const std::size_t nS = network.species.size();
    res.fullDim = nS;
    if (nS < 2) {
        res.rejectionReason = "Model has fewer than 2 species; QSSA reduction is not applicable.";
        return res;
    }

    engine::OdeIntegrator integ(model, network);
    const auto& compiledRxns = integ.getCompiledReactions();
    const auto& fixedSpecies = integ.getFixedSpecies();
    const std::size_t nR = compiledRxns.size();

    // Build stoichiometry matrix N and independent dynamic subspace (respecting conservation laws)
    DenseMatrix N(nS, nR, 0.0);
    for (std::size_t r = 0; r < nR; ++r) {
        for (const std::size_t ri : compiledRxns[r].reactantIndices) {
            if (ri < nS) N(ri, r) -= 1.0;
        }
        for (const std::size_t pi : compiledRxns[r].productIndices) {
            if (pi < nS) N(pi, r) += 1.0;
        }
    }
    const ConservedSubspaceResult sub =
        DenseLinAlg::conservedSubspace(N, fixedSpecies, options.conservationTol);
    res.reducedDim = sub.reducedDim;
    if (sub.reducedDim < 2) {
        res.rejectionReason = "Reduced independent dynamic dimension is < 2; no fast/slow split exists.";
        return res;
    }

    // 1. Run full reference ODE trajectory (CVODE for stiff systems)
    engine::OdeOptions odeOpts;
    odeOpts.method = "cvode";
    odeOpts.tStart = 0.0;
    odeOpts.tEnd = options.tEnd;
    odeOpts.nSteps = std::max<std::size_t>(options.nSteps, 10);
    odeOpts.atol = 1e-10;
    odeOpts.rtol = 1e-8;
    const auto fullRes = integ.integrate(odeOpts);
    if (fullRes.concentrations.size() < 3) {
        res.rejectionReason = "Reference ODE integration did not produce enough trajectory points.";
        return res;
    }

    // Evaluate reduced Jacobian at midpoint of trajectory (post-transient)
    const std::size_t evalIdx = fullRes.concentrations.size() / 2;
    const double tEval = fullRes.timePoints[evalIdx];
    const std::vector<double>& yEval = fullRes.concentrations[evalIdx];
    const DenseMatrix Jfull = computeFdJacobian(integ, tEval, yEval, options.jacobianStep);

    DenseMatrix J_I(sub.reducedDim, sub.reducedDim, 0.0);
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        const std::size_t rowFull = sub.independentIndices[i];
        for (std::size_t j = 0; j < sub.reducedDim; ++j) {
            double s = 0.0;
            for (std::size_t c = 0; c < nS; ++c) {
                s += Jfull(rowFull, c) * sub.L(c, j);
            }
            J_I(i, j) = s;
        }
    }

    res.eigenvalues = DenseLinAlg::francisQrEigen(J_I);
    std::vector<double> negDecays;
    for (const auto& lam : res.eigenvalues) {
        if (std::isfinite(lam.real()) && std::abs(lam.real()) > 1e-12) {
            negDecays.push_back(lam.real());
        }
    }
    if (negDecays.size() < 2) {
        res.rejectionReason = "Fewer than 2 nonzero dynamic eigenvalues; cannot separate timescales.";
        return res;
    }

    // Sort by |Re(lambda)| descending
    std::sort(negDecays.begin(), negDecays.end(), [](double a, double b) {
        return std::abs(a) > std::abs(b);
    });

    // Find best spectral gap where all faster modes are strictly decaying (Re < 0)
    double bestGap = 1.0;
    std::size_t bestFastCount = 0;
    for (std::size_t k = 1; k < negDecays.size(); ++k) {
        bool allFastDecaying = true;
        for (std::size_t m = 0; m < k; ++m) {
            if (negDecays[m] >= 0.0) { allFastDecaying = false; break; }
        }
        if (!allFastDecaying) continue;
        const double gap = std::abs(negDecays[k - 1]) / std::abs(negDecays[k]);
        if (gap > bestGap) {
            bestGap = gap;
            bestFastCount = k;
        }
    }
    res.timescaleGapRatio = bestGap;

    if (bestFastCount == 0 || bestGap < options.minTimescaleGap) {
        std::ostringstream msg;
        msg << "Insufficient timescale separation: max spectral gap ratio "
            << bestGap << " < threshold " << options.minTimescaleGap << ".";
        res.rejectionReason = msg.str();
        return res;
    }

    // Identify fast independent species by largest negative diagonal decay rate |J_I(i, i)|
    std::vector<std::pair<double, std::size_t>> indDecay;
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        if (J_I(i, i) < 0.0) {
            indDecay.emplace_back(-J_I(i, i), i);
        }
    }
    std::sort(indDecay.begin(), indDecay.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    if (indDecay.size() < bestFastCount) {
        res.rejectionReason = "Could not map fast eigenmodes to decaying independent species.";
        return res;
    }

    std::unordered_set<std::size_t> fastIndSet;
    for (std::size_t k = 0; k < bestFastCount; ++k) {
        fastIndSet.insert(indDecay[k].second);
        const std::size_t fullIdx = sub.independentIndices[indDecay[k].second];
        res.fastSpeciesIndices.push_back(fullIdx);
        res.fastSpeciesNames.push_back(network.species.get(fullIdx).canonicalName());
    }
    std::vector<std::size_t> slowIndList;
    std::vector<std::size_t> fastIndList;
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        if (fastIndSet.count(i)) {
            fastIndList.push_back(i);
        } else {
            slowIndList.push_back(i);
            const std::size_t fullIdx = sub.independentIndices[i];
            res.slowSpeciesIndices.push_back(fullIdx);
            res.slowSpeciesNames.push_back(network.species.get(fullIdx).canonicalName());
        }
    }

    // Reconstruct full state from independent vector x_I via conservation:
    // y = y0 + L * (x_I - x_I0)
    const std::vector<double>& y0 = fullRes.concentrations.front();
    std::vector<double> xI0(sub.reducedDim, 0.0);
    for (std::size_t i = 0; i < sub.reducedDim; ++i) {
        xI0[i] = y0[sub.independentIndices[i]];
    }

    auto reconstructFull = [&](const std::vector<double>& xI) -> std::vector<double> {
        std::vector<double> y = y0;
        for (std::size_t c = 0; c < nS; ++c) {
            double delta = 0.0;
            for (std::size_t j = 0; j < sub.reducedDim; ++j) {
                delta += sub.L(c, j) * (xI[j] - xI0[j]);
            }
            y[c] = std::max(0.0, y0[c] + delta);
        }
        return y;
    };

    // Solve algebraic QSSA manifold f_fast(t, x_slow, x_fast) = 0 via damped Newton
    const std::size_t nFast = fastIndList.size();
    auto solveFastQssa = [&](double t, std::vector<double>& xI) {
        std::vector<double> dydt(nS, 0.0);
        for (int iter = 0; iter < 25; ++iter) {
            const auto y = reconstructFull(xI);
            integ.derivs(t, y.data(), dydt.data());
            std::vector<double> fFast(nFast, 0.0);
            double norm = 0.0;
            for (std::size_t a = 0; a < nFast; ++a) {
                fFast[a] = dydt[sub.independentIndices[fastIndList[a]]];
                norm += fFast[a] * fFast[a];
            }
            if (std::sqrt(norm) < 1e-10) break;

            // Small nFast x nFast finite-difference Jacobian
            DenseMatrix Jf(nFast, nFast, 0.0);
            for (std::size_t b = 0; b < nFast; ++b) {
                const std::size_t ib = fastIndList[b];
                const double h = 1e-7 * std::max(1.0, std::abs(xI[ib]));
                const double orig = xI[ib];
                xI[ib] = orig + h;
                auto yp = reconstructFull(xI);
                std::vector<double> fp(nS, 0.0);
                integ.derivs(t, yp.data(), fp.data());
                xI[ib] = orig;
                for (std::size_t a = 0; a < nFast; ++a) {
                    Jf(a, b) = (fp[sub.independentIndices[fastIndList[a]]] - fFast[a]) / h;
                }
            }
            std::vector<double> rhs(nFast, 0.0);
            for (std::size_t a = 0; a < nFast; ++a) rhs[a] = -fFast[a];
            std::vector<double> step;
            if (!DenseLinAlg::trySolveLU(Jf, rhs, step)) break;

            double alpha = 1.0;
            for (int ls = 0; ls < 8; ++ls) {
                std::vector<double> cand = xI;
                for (std::size_t a = 0; a < nFast; ++a) {
                    cand[fastIndList[a]] = std::max(0.0, xI[fastIndList[a]] + alpha * step[a]);
                }
                auto yc = reconstructFull(cand);
                integ.derivs(t, yc.data(), dydt.data());
                double cNorm = 0.0;
                for (std::size_t a = 0; a < nFast; ++a) {
                    const double v = dydt[sub.independentIndices[fastIndList[a]]];
                    cNorm += v * v;
                }
                if (cNorm <= norm || ls == 7) {
                    xI = std::move(cand);
                    break;
                }
                alpha *= 0.5;
            }
        }
    };

    // Integrate reduced slow ODE with RK4 on the same time grid as fullRes
    std::vector<double> xI = xI0;
    solveFastQssa(fullRes.timePoints.front(), xI);

    auto slowDerivs = [&](double t, const std::vector<double>& xSlow, std::vector<double>& xFastGuess,
                          std::vector<double>& dxSlow) {
        std::vector<double> xFull = xFastGuess;
        for (std::size_t s = 0; s < slowIndList.size(); ++s) {
            xFull[slowIndList[s]] = xSlow[s];
        }
        solveFastQssa(t, xFull);
        xFastGuess = xFull;
        const auto y = reconstructFull(xFull);
        std::vector<double> dydt(nS, 0.0);
        integ.derivs(t, y.data(), dydt.data());
        dxSlow.resize(slowIndList.size());
        for (std::size_t s = 0; s < slowIndList.size(); ++s) {
            dxSlow[s] = dydt[sub.independentIndices[slowIndList[s]]];
        }
    };

    std::vector<double> xSlow(slowIndList.size(), 0.0);
    for (std::size_t s = 0; s < slowIndList.size(); ++s) {
        xSlow[s] = xI[slowIndList[s]];
    }

    const double tSkip = options.transientSkipFraction * options.tEnd;
    const double maxSlowRate = (bestFastCount < negDecays.size())
        ? std::abs(negDecays[bestFastCount])
        : 1.0;
    std::vector<double> peakSlow(slowIndList.size(), 0.0);
    for (const auto& row : fullRes.concentrations) {
        for (std::size_t s = 0; s < slowIndList.size(); ++s) {
            const std::size_t fullIdx = sub.independentIndices[slowIndList[s]];
            peakSlow[s] = std::max(peakSlow[s], std::abs(row[fullIdx]));
        }
    }

    double maxRelErr = 0.0;
    double maxAbsErr = 0.0;
    const std::size_t nPts = fullRes.timePoints.size();

    for (std::size_t k = 1; k < nPts; ++k) {
        const double dtTotal = fullRes.timePoints[k] - fullRes.timePoints[k - 1];
        const int subSteps = std::clamp(
            static_cast<int>(std::ceil(dtTotal * maxSlowRate * 4.0)), 4, 200);
        const double dt = dtTotal / static_cast<double>(subSteps);
        for (int ss = 0; ss < subSteps; ++ss) {
            const double tStage = fullRes.timePoints[k - 1] + static_cast<double>(ss) * dt;
            std::vector<double> k1, k2, k3, k4, tmp(xSlow.size());
            slowDerivs(tStage, xSlow, xI, k1);
            for (std::size_t s = 0; s < xSlow.size(); ++s) tmp[s] = xSlow[s] + 0.5 * dt * k1[s];
            slowDerivs(tStage + 0.5 * dt, tmp, xI, k2);
            for (std::size_t s = 0; s < xSlow.size(); ++s) tmp[s] = xSlow[s] + 0.5 * dt * k2[s];
            slowDerivs(tStage + 0.5 * dt, tmp, xI, k3);
            for (std::size_t s = 0; s < xSlow.size(); ++s) tmp[s] = xSlow[s] + dt * k3[s];
            slowDerivs(tStage + dt, tmp, xI, k4);
            for (std::size_t s = 0; s < xSlow.size(); ++s) {
                const double nextVal = xSlow[s] + (dt / 6.0) * (k1[s] + 2.0 * k2[s] + 2.0 * k3[s] + k4[s]);
                if (!std::isfinite(nextVal)) {
                    res.rejectionReason = "QSSA reduced slow ODE integration produced non-finite values.";
                    res.maxRelativeError = std::numeric_limits<double>::infinity();
                    res.maxAbsoluteError = std::numeric_limits<double>::infinity();
                    res.accepted = false;
                    return res;
                }
                xSlow[s] = std::max(0.0, nextVal);
            }
        }
        if (fullRes.timePoints[k] >= tSkip) {
            for (std::size_t s = 0; s < slowIndList.size(); ++s) {
                const std::size_t fullIdx = sub.independentIndices[slowIndList[s]];
                const double refVal = fullRes.concentrations[k][fullIdx];
                const double absErr = std::abs(xSlow[s] - refVal);
                const double scale = std::max(1e-9, peakSlow[s]);
                maxAbsErr = std::max(maxAbsErr, absErr);
                maxRelErr = std::max(maxRelErr, absErr / scale);
            }
        }
    }

    res.maxAbsoluteError = maxAbsErr;
    res.maxRelativeError = maxRelErr;
    if (maxRelErr > options.maxAllowedRelativeError) {
        std::ostringstream msg;
        msg << "QSSA reduced trajectory relative error " << maxRelErr
            << " exceeds allowed tolerance " << options.maxAllowedRelativeError << ".";
        res.rejectionReason = msg.str();
        res.accepted = false;
        return res;
    }

    res.accepted = true;
    return res;
}

std::string QssaResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"accepted\": " << (accepted ? "true" : "false") << ",\n"
        << "  \"rejectionReason\": \"" << io::escapeJsonString(rejectionReason) << "\",\n"
        << "  \"fullDim\": " << fullDim << ",\n"
        << "  \"reducedDim\": " << reducedDim << ",\n"
        << "  \"timescaleGapRatio\": " << io::formatJsonDouble(timescaleGapRatio) << ",\n"
        << "  \"maxRelativeError\": " << io::formatJsonDouble(maxRelativeError) << ",\n"
        << "  \"maxAbsoluteError\": " << io::formatJsonDouble(maxAbsoluteError) << ",\n"
        << "  \"fastSpeciesNames\": [";
    for (std::size_t i = 0; i < fastSpeciesNames.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(fastSpeciesNames[i]) << "\"";
    }
    oss << "],\n  \"slowSpeciesNames\": [";
    for (std::size_t i = 0; i < slowSpeciesNames.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(slowSpeciesNames[i]) << "\"";
    }
    oss << "]\n}\n";
    return oss.str();
}

} // namespace bng::analysis
