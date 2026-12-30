#include "analysis/FimAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "analysis/ParameterPerturbation.hpp"
#include "io/JsonUtils.hpp"

// SUNDIALS CVODE v7 headers (native + WASM compatible)
#include "cvode/cvode.h"
#include "nvector/nvector_serial.h"
#include "sundials/sundials_context.h"
#include "sundials/sundials_dense.h"
#include "sunlinsol/sunlinsol_dense.h"
#include "sunmatrix/sunmatrix_dense.h"

namespace bng::analysis {

namespace {

std::vector<double> evaluateObservableVector(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const engine::OdeOptions& odeOpts,
    const std::vector<std::size_t>& obsIndices,
    bool fallbackToSpecies) {
    engine::GeneratedNetwork netCopy = network;
    netCopy.resetSimulationSession();
    engine::OdeIntegrator integrator(model, netCopy);
    const auto res = integrator.integrate(odeOpts);
    std::vector<double> out;
    if (fallbackToSpecies) {
        const std::size_t nS = network.species.size();
        out.reserve(res.concentrations.size() * nS);
        for (const auto& row : res.concentrations) {
            for (std::size_t j = 0; j < nS; ++j) {
                out.push_back(j < row.size() ? row[j] : 0.0);
            }
        }
    } else {
        out.reserve(res.observables.size() * obsIndices.size());
        for (const auto& row : res.observables) {
            for (const std::size_t idx : obsIndices) {
                out.push_back(idx < row.size() ? row[idx] : 0.0);
            }
        }
    }
    return out;
}

struct ExactForwardSensData {
    std::size_t nS = 0;
    std::size_t nR = 0;
    std::size_t P = 0;
    std::vector<bool> fixedSpecies;
    std::vector<double> rateConstants;
    std::vector<std::vector<double>> dRateDp;
    std::vector<std::vector<std::size_t>> reactants;
    std::vector<std::vector<std::size_t>> products;
};

// Apply a reaction flux (or a directional derivative) to unfixed rows.
void addFlux(const ExactForwardSensData& d, std::size_t r, double flux, double* out) {
    for (auto i : d.reactants[r]) if (!d.fixedSpecies[i]) out[i] -= flux;
    for (auto i : d.products[r]) if (!d.fixedSpecies[i]) out[i] += flux;
}

int exactSensRhs(sunrealtype, N_Vector yVec, N_Vector ydotVec, void* userData) {
    const auto& d = *static_cast<const ExactForwardSensData*>(userData);
    const double* y = N_VGetArrayPointer(yVec);
    double* f = N_VGetArrayPointer(ydotVec);
    std::fill_n(f, d.nS * (1 + d.P), 0.0);
    for (std::size_t r = 0; r < d.nR; ++r) {
        const auto& indices = d.reactants[r];
        double m = 1.0;
        for (auto i : indices) m *= y[i];
        const double k = d.rateConstants[r];
        addFlux(d, r, k * m, f);
        for (std::size_t j = 0; j < d.P; ++j) {
            const auto offset = (1 + j) * d.nS;
            // Product rule, not division by a concentration: valid at zero
            // and for repeated reactant indices.
            double prefix = 1.0, ds = 0.0;
            for (auto i : indices) {
                ds = ds * y[i] + prefix * y[offset + i];
                prefix *= y[i];
            }
            addFlux(d, r, k * ds + d.dRateDp[j][r] * m, f + offset);
        }
    }
    return 0;
}

struct BlockNewton {
    void* cvode = nullptr;
    std::vector<double> lu;
    std::vector<double*> columns;
    std::vector<sunindextype> pivots;
    bool affine;
    double lastGamma = std::numeric_limits<double>::quiet_NaN();

    BlockNewton(std::size_t n, bool constantJacobian)
        : lu(n * n), columns(n), pivots(n), affine(constantJacobian) {
        for (std::size_t i = 0; i < n; ++i) columns[i] = &lu[i * n];
    }
};

// For f(y,p) and tangent s_j, the augmented Jacobian has identical diagonal
// blocks J=f_y and only one other block per tangent row, H_j = D_y(J s_j+f_pj).
// Solve (I-gamma*J)x0=b0, then (I-gamma*J)xj=bj+gamma*H_j*x0.
// Only the state-sized matrix is factored. No frozen-J approximation.
int solveBlockSystem(BlockNewton& work, const ExactForwardSensData& d, double gamma,
                     const double* y, const double* b, double* x) {
    const auto n = static_cast<sunindextype>(d.nS);
    auto** cols = work.columns.data();
    if (!work.affine || gamma != work.lastGamma) {
        std::fill(work.lu.begin(), work.lu.end(), 0.0);
        for (sunindextype i = 0; i < n; ++i) cols[i][i] = 1.0;
        for (std::size_t r = 0; r < d.nR; ++r) {
            const auto& indices = d.reactants[r];
            for (std::size_t a = 0; a < indices.size(); ++a) {
                double partial = -gamma * d.rateConstants[r];
                for (std::size_t h = 0; h < indices.size(); ++h) {
                    if (h != a) partial *= y[indices[h]];
                }
                addFlux(d, r, partial, cols[indices[a]]);
            }
        }
        if (SUNDlsMat_denseGETRF(cols, n, n, work.pivots.data()) != 0) {
            work.lastGamma = std::numeric_limits<double>::quiet_NaN();
            return SUNLS_LUFACT_FAIL;
        }
        work.lastGamma = gamma;
    }
    std::copy_n(b, d.nS * (1 + d.P), x);
    SUNDlsMat_denseGETRS(cols, n, work.pivots.data(), x);
    for (std::size_t j = 0; j < d.P; ++j) {
        const auto offset = (1 + j) * d.nS;
        for (std::size_t r = 0; r < d.nR; ++r) {
            // For monomial m, differentiate Dm[s_j] in direction x0,
            // holding s_j fixed. Mixed product rule includes both orders.
            double m = 1.0, dx = 0.0, ds = 0.0, dxs = 0.0;
            for (auto i : d.reactants[r]) {
                dxs = dxs * y[i] + dx * y[offset + i] + ds * x[i];
                ds = ds * y[i] + m * y[offset + i];
                dx = dx * y[i] + m * x[i];
                m *= y[i];
            }
            addFlux(d, r, gamma * (d.rateConstants[r] * dxs + d.dRateDp[j][r] * dx), x + offset);
        }
        SUNDlsMat_denseGETRS(cols, n, work.pivots.data(), x + offset);
    }
    return SUN_SUCCESS;
}

int solveBlockNewton(SUNLinearSolver solver, SUNMatrix, N_Vector xVec, N_Vector bVec, sunrealtype) {
    auto& work = *static_cast<BlockNewton*>(solver->content);
    N_Vector pred, yVec, fy, zn1;
    double t, gamma, rl1;
    void* userData = nullptr;
    if (CVodeGetNonlinearSystemData(work.cvode, &t, &pred, &yVec, &fy, &gamma,
                                    &rl1, &zn1, &userData) != CV_SUCCESS) return SUN_ERR_EXT_FAIL;
    return solveBlockSystem(work, *static_cast<const ExactForwardSensData*>(userData), gamma,
                            N_VGetArrayPointer(yVec), N_VGetArrayPointer(bVec), N_VGetArrayPointer(xVec));
}


bool tryExactForwardSensitivities(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<std::string>& paramNames,
    const std::vector<ast::Parameter>& origParams,
    const std::vector<double>& origValues,
    const engine::OdeOptions& simOpts,
    const std::vector<std::size_t>& obsIndices,
    bool fallbackToSpecies,
    const std::vector<double>& yBase,
    const FimOptions& options,
    DenseMatrix& Jout, std::string& mode) {
    if (!model.getEvents().empty()) return false;
    engine::OdeIntegrator baseInteg(model, network);
    if (!baseInteg.canUseAnalyticalMassActionJacobian()) return false;
    const auto& compiledRxns = baseInteg.getCompiledReactions();
    for (const auto& cr : compiledRxns) {
        if (cr.isFunctional || cr.isTimeDependent || cr.isRateRuleChannel ||
            cr.isAbsoluteFlux || cr.delay > 0.0) {
            return false;
        }
    }

    const std::size_t nS = network.species.size();
    const std::size_t nR = compiledRxns.size();
    const std::size_t P = paramNames.size();
    // Keep the original dense factor footprint ceiling (512 squared). It
    // now applies to state species, not to the product of species and columns.
    constexpr std::size_t denseLimit = 512;
    // Cap individual new tangent vectors / coefficient tables at one
    // million doubles, including on 32-bit hosts. Larger jobs retain FD.
    constexpr std::size_t maxEntries = 1024 * 1024;
    if (nS == 0 || nS > denseLimit || P == 0 || P >= maxEntries / nS) return false;
    const bool block = nS * (1 + P) > denseLimit;
    if (block && nR > maxEntries / P) return false;
    // Do not replace stopped or non-CVODE trajectories with a smooth,
    // deterministic, fixed-grid variational solve above the former cutoff.
    if (block && (simOpts.method != "cvode" || simOpts.steadyState ||
                  !simOpts.stopCondition.empty() || !simOpts.stopIf.empty() ||
                  simOpts.continueSimulation || simOpts.enforceNonnegative || simOpts.outputStepInterval)) return false;
    if (block) {
        for (const auto& rxn : network.reactions.all()) {
            // A nominally zero delay can depend on the perturbed parameter.
            if (rxn.getDelayExpression()) return false;
        }
    }

    ExactForwardSensData data;
    data.nS = nS;
    data.nR = nR;
    data.P = P;
    data.fixedSpecies = baseInteg.getFixedSpecies();
    data.reactants.resize(nR);
    data.products.resize(nR);
    for (std::size_t r = 0; r < nR; ++r) {
        data.reactants[r] = compiledRxns[r].reactantIndices;
        data.products[r] = compiledRxns[r].productIndices;
    }

    std::vector<double> y0(nS, 0.0);
    for (std::size_t i = 0; i < nS; ++i) y0[i] = network.species.get(i).getAmount();
    data.rateConstants = baseInteg.evaluateRateCoefficients(0.0, y0.data());

    data.dRateDp.assign(P, std::vector<double>(nR, 0.0));
    std::vector<std::vector<double>> dy0Dp(P, std::vector<double>(nS, 0.0));
    for (std::size_t j = 0; j < P; ++j) {
        const double theta0 = origValues[j];
        const double h = std::max(1e-8, 1e-6 * std::abs(theta0));

        setTrialParameter(model, paramNames[j], theta0 + h);
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();
        const auto netP = cloneNetworkWithRefreshedSeeds(model, network);
        engine::OdeIntegrator integP(model, netP);
        const auto kP = integP.evaluateRateCoefficients(0.0, y0.data());

        setTrialParameter(model, paramNames[j], theta0 - h);
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();
        const auto netM = cloneNetworkWithRefreshedSeeds(model, network);
        engine::OdeIntegrator integM(model, netM);
        const auto kM = integM.evaluateRateCoefficients(0.0, y0.data());

        model.getParameters().add(origParams[j]);
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();

        for (std::size_t r = 0; r < nR; ++r) {
            data.dRateDp[j][r] = (kP[r] - kM[r]) / (2.0 * h);
        }
        for (std::size_t i = 0; i < nS; ++i) {
            dy0Dp[j][i] = (netP.species.get(i).getAmount() - netM.species.get(i).getAmount()) / (2.0 * h);
        }
    }

    std::vector<double> outTimes;
    if (!simOpts.sampleTimes.empty()) {
        outTimes = simOpts.sampleTimes;
    } else {
        const std::size_t nSteps = std::max<std::size_t>(simOpts.nSteps, 1);
        outTimes.resize(nSteps + 1);
        for (std::size_t k = 0; k <= nSteps; ++k) {
            outTimes[k] = simOpts.tStart +
                          (simOpts.tEnd - simOpts.tStart) * static_cast<double>(k) / static_cast<double>(nSteps);
        }
    }
    if (outTimes.empty() || outTimes.front() < simOpts.tStart) return false;
    const std::size_t nPerTime = fallbackToSpecies ? nS : obsIndices.size();
    if (outTimes.size() * nPerTime != yBase.size()) return false;

    const sunindextype N = static_cast<sunindextype>(nS * (1 + P));
    BlockNewton work(block ? nS : 0,
                     std::all_of(data.reactants.begin(), data.reactants.end(),
                                 [](const auto& r) { return r.size() <= 1; }));
    SUNContext sunctx = nullptr;
    if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != 0) return false;

    N_Vector yVec = N_VNew_Serial(N, sunctx);
    if (!yVec) {
        SUNContext_Free(&sunctx);
        return false;
    }
    sunrealtype* yPtr = N_VGetArrayPointer(yVec);
    for (std::size_t i = 0; i < nS; ++i) yPtr[i] = y0[i];
    for (std::size_t j = 0; j < P; ++j) {
        for (std::size_t i = 0; i < nS; ++i) {
            yPtr[(1 + j) * nS + i] = dy0Dp[j][i];
        }
    }

    void* cvodeMem = CVodeCreate(CV_BDF, sunctx);
    if (!cvodeMem) {
        N_VDestroy(yVec);
        SUNContext_Free(&sunctx);
        return false;
    }

    bool ok = true;
    SUNMatrix A = block ? nullptr : SUNDenseMatrix(N, N, sunctx);
    SUNLinearSolver LS = block ? SUNLinSolNewEmpty(sunctx)
                               : (A ? SUNLinSol_Dense(yVec, A, sunctx) : nullptr);
    if (block && LS) {
        work.cvode = cvodeMem;
        LS->content = &work;
        LS->ops->gettype = [](SUNLinearSolver) { return SUNLINEARSOLVER_MATRIX_EMBEDDED; };
        LS->ops->solve = solveBlockNewton;
        LS->ops->free = [](SUNLinearSolver l) -> SUNErrCode {
            l->content = nullptr; // borrowed stack workspace
            SUNLinSolFreeEmpty(l);
            return SUN_SUCCESS;
        };
    }
    if (!LS || CVodeInit(cvodeMem, exactSensRhs, simOpts.tStart, yVec) != CV_SUCCESS ||
        CVodeSStolerances(cvodeMem, std::min(simOpts.rtol, 1e-10), std::min(simOpts.atol, 1e-12)) != CV_SUCCESS ||
        CVodeSetUserData(cvodeMem, &data) != CV_SUCCESS ||
        CVodeSetMaxNumSteps(cvodeMem, block && simOpts.maxNumSteps ? simOpts.maxNumSteps : 100000) != CV_SUCCESS ||
        (block && simOpts.maxStep > 0.0 && CVodeSetMaxStep(cvodeMem, simOpts.maxStep) != CV_SUCCESS) ||
        CVodeSetLinearSolver(cvodeMem, LS, A) != CV_SUCCESS) {
        ok = false;
    }

    const auto& groups = baseInteg.getCompiledGroups();

    auto recordSlice = [&](std::size_t tIdx) {
        const sunrealtype* cur = N_VGetArrayPointer(yVec);
        for (std::size_t j = 0; j < P; ++j) {
            const sunrealtype* sj = cur + (1 + j) * nS;
            const double scaleParam = options.logParameters ? origValues[j] : 1.0;
            if (fallbackToSpecies) {
                for (std::size_t i = 0; i < nS; ++i) {
                    const std::size_t row = tIdx * nPerTime + i;
                    double dVal = sj[i] * scaleParam;
                    if (options.scaleByObservableValues && std::abs(yBase[row]) > 1e-12) {
                        dVal /= std::abs(yBase[row]);
                    }
                    if (!std::isfinite(dVal)) ok = false;
                    Jout(row, j) = dVal;
                }
            } else {
                for (std::size_t o = 0; o < obsIndices.size(); ++o) {
                    const std::size_t gIdx = obsIndices[o];
                    double dObs = 0.0;
                    if (gIdx < groups.size()) {
                        for (const auto& [sIdx, w] : groups[gIdx].entries) {
                            dObs += w * sj[sIdx];
                        }
                    }
                    const std::size_t row = tIdx * nPerTime + o;
                    double dVal = dObs * scaleParam;
                    if (options.scaleByObservableValues && std::abs(yBase[row]) > 1e-12) {
                        dVal /= std::abs(yBase[row]);
                    }
                    if (!std::isfinite(dVal)) ok = false;
                    Jout(row, j) = dVal;
                }
            }
        }
    };

    if (ok) {
        sunrealtype tReached = simOpts.tStart;
        for (std::size_t k = 0; ok && k < outTimes.size(); ++k) {
            if (outTimes[k] > tReached) {
                if (CVode(cvodeMem, outTimes[k], yVec, &tReached, CV_NORMAL) < 0) {
                    ok = false;
                    break;
                }
            }
            recordSlice(k);
        }
    }

    CVodeFree(&cvodeMem);
    SUNLinSolFree(LS);
    if (A) SUNMatDestroy(A);
    N_VDestroy(yVec);
    SUNContext_Free(&sunctx);
    if (ok) mode = block ? "block_forward" : "exact_forward";
    return ok;
}

} // namespace

FimResult FimAnalyzer::analyze(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const FimOptions& options) {
    std::vector<std::string> paramNames = options.parameterNames;
    if (paramNames.empty()) {
        for (const auto& p : model.getParameters().all()) {
            if (!model.getParameters().isTimeDependent(p.getName())) {
                paramNames.push_back(p.getName());
            }
        }
    }
    if (paramNames.empty()) {
        throw std::runtime_error("FimAnalyzer: no parameters available for sensitivity analysis");
    }

    const auto& modelObs = model.getObservables();
    bool fallbackToSpecies = modelObs.empty() && options.observableNames.empty();
    std::vector<std::string> obsNames;
    std::vector<std::size_t> obsIndices;
    if (!fallbackToSpecies) {
        if (options.observableNames.empty()) {
            for (std::size_t i = 0; i < modelObs.size(); ++i) {
                obsNames.push_back(modelObs[i].getName());
                obsIndices.push_back(i);
            }
        } else {
            for (const auto& name : options.observableNames) {
                bool found = false;
                for (std::size_t i = 0; i < modelObs.size(); ++i) {
                    if (modelObs[i].getName() == name) {
                        obsNames.push_back(name);
                        obsIndices.push_back(i);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    throw std::runtime_error("FimAnalyzer: unknown observable '" + name + "'");
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < network.species.size(); ++i) {
            obsNames.push_back(network.species.get(i).canonicalName());
        }
    }

    // Save original baseline parameters so model expression/unit is always restored
    std::vector<double> origValues(paramNames.size(), 0.0);
    std::vector<ast::Parameter> origParams;
    origParams.reserve(paramNames.size());
    for (std::size_t j = 0; j < paramNames.size(); ++j) {
        if (!model.getParameters().contains(paramNames[j])) {
            throw std::runtime_error("FimAnalyzer: unknown parameter '" + paramNames[j] + "'");
        }
        origParams.push_back(model.getParameters().get(paramNames[j]));
        origValues[j] = model.getParameters().evaluate(paramNames[j]);
    }

    struct ParamGuard {
        ast::Model& m;
        const std::vector<ast::Parameter>& params;
        ~ParamGuard() {
            for (const auto& p : params) {
                m.getParameters().add(p);
            }
            m.getParameters().evaluateAll();
            m.refreshParameterDependentCompartments();
        }
    } guard{model, origParams};

    engine::OdeOptions simOpts = options.odeOptions;
    if (simOpts.method == "euler") simOpts.method = "cvode";
    simOpts.isolatedTrajectory = false;

    const std::vector<double> yBase = evaluateObservableVector(
        model, network, simOpts, obsIndices, fallbackToSpecies);
    const std::size_t nObs = yBase.size();
    const std::size_t P = paramNames.size();

    DenseMatrix J(nObs, P, 0.0);
    std::string usedMode = "finite_difference";
    bool exactOk = false;
    if (options.useExactSensitivities) {
        exactOk = tryExactForwardSensitivities(
            model, network, paramNames, origParams, origValues, simOpts, obsIndices,
            fallbackToSpecies, yBase, options, J, usedMode);
    }
    if (!exactOk) {
        for (std::size_t j = 0; j < P; ++j) {
            const double theta0 = origValues[j];
            const double h = std::max(options.absStep, options.relStep * std::abs(theta0));

            setTrialParameter(model, paramNames[j], theta0 + h);
            model.getParameters().evaluateAll();
            model.refreshParameterDependentCompartments();
            const auto netPlus = cloneNetworkWithRefreshedSeeds(model, network);
            const auto yPlus = evaluateObservableVector(
                model, netPlus, simOpts, obsIndices, fallbackToSpecies);

            setTrialParameter(model, paramNames[j], theta0 - h);
            model.getParameters().evaluateAll();
            model.refreshParameterDependentCompartments();
            const auto netMinus = cloneNetworkWithRefreshedSeeds(model, network);
            const auto yMinus = evaluateObservableVector(
                model, netMinus, simOpts, obsIndices, fallbackToSpecies);

            model.getParameters().add(origParams[j]);
            model.getParameters().evaluateAll();
            model.refreshParameterDependentCompartments();

            if (yPlus.size() != nObs || yMinus.size() != nObs) {
                throw std::runtime_error("FimAnalyzer: perturbations changed the observation grid");
            }
            for (std::size_t i = 0; i < nObs; ++i) {
                double deriv = (yPlus[i] - yMinus[i]) / (2.0 * h);
                if (options.logParameters) {
                    deriv *= theta0;
                }
                if (options.scaleByObservableValues && std::abs(yBase[i]) > 1e-12) {
                    deriv /= std::abs(yBase[i]);
                }
                if (!std::isfinite(deriv)) throw std::runtime_error("FimAnalyzer: non-finite sensitivity");
                J(i, j) = deriv;
            }
        }
    }

    std::vector<std::string> labels;
    labels.reserve(nObs);
    const std::size_t nT = (obsNames.empty()) ? 0 : (nObs / obsNames.size());
    for (std::size_t t = 0; t < nT; ++t) {
        for (const auto& oname : obsNames) {
            labels.push_back(oname + "@step" + std::to_string(t));
        }
    }

    auto res = analyzeJacobian(J, paramNames, labels, options);
    res.sensitivityMode = usedMode;
    res.parameterDerivativeMethod = exactOk ? "central_difference_coefficients_and_seeds"
                                            : "central_difference_trajectories";
    return res;
}

FimResult FimAnalyzer::analyzeJacobian(
    const DenseMatrix& jacobian,
    const std::vector<std::string>& parameterNames,
    const std::vector<std::string>& observationLabels,
    const FimOptions& options) {
    if (!std::isfinite(options.regularization) || options.regularization < 0.0 ||
        !std::isfinite(options.rankTol) || options.rankTol < 0.0) {
        throw std::invalid_argument("FimAnalyzer: regularization and rank tolerance must be finite and nonnegative");
    }
    FimResult res;
    res.parameterNames = parameterNames;
    res.observationLabels = observationLabels;
    res.jacobian = jacobian;

    const std::size_t nObs = jacobian.rows;
    const std::size_t P = jacobian.cols;
    res.fisherMatrix = DenseMatrix(P, P, 0.0);
    res.covarianceMatrix = DenseMatrix(P, P, 0.0);
    res.correlationMatrix = DenseMatrix::identity(P);
    res.paramStdErrors.assign(P, std::numeric_limits<double>::infinity());
    res.vif.assign(P, std::numeric_limits<double>::infinity());

    if (P == 0) return res;

    // FIM = J^T * J
    res.fisherMatrix = jacobian.transpose().matmul(jacobian);
    // Symmetrize cleanly
    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = i + 1; j < P; ++j) {
            const double avg = 0.5 * (res.fisherMatrix(i, j) + res.fisherMatrix(j, i));
            res.fisherMatrix(i, j) = res.fisherMatrix(j, i) = avg;
        }
    }

    const auto eig = DenseLinAlg::jacobiEigen(res.fisherMatrix);
    res.eigenvalues = eig.eigenvalues;
    res.eigenvectors = eig.eigenvectors;

    const double maxEig = res.eigenvalues.empty() ? 0.0 : std::max(0.0, res.eigenvalues.front());
    const double minEig = res.eigenvalues.empty() ? 0.0 : std::max(0.0, res.eigenvalues.back());
    const double eigThreshold = options.rankTol * maxEig;

    res.rank = 0;
    double det = 1.0;
    for (const double lam : res.eigenvalues) {
        if (lam > eigThreshold) ++res.rank;
        det *= std::max(0.0, lam);
    }
    res.determinant = det;

    if (maxEig == 0.0 || res.rank == 0) {
        res.conditionNumber = std::numeric_limits<double>::infinity();
        res.regularizedConditionNumber = options.regularization > 0.0
            ? 1.0 : std::numeric_limits<double>::infinity();
    } else {
        res.conditionNumber = (res.rank == P)
            ? (maxEig / minEig)
            : std::numeric_limits<double>::infinity();
        res.regularizedConditionNumber = options.regularization > 0.0
            ? (maxEig + options.regularization) / (minEig + options.regularization)
            : res.conditionNumber;
    }

    // Covariance via spectral pseudoinverse / regularized inverse when zero-rank or near-singular
    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = 0; j < P; ++j) {
            double cov = 0.0;
            for (std::size_t k = 0; k < P; ++k) {
                const double lam = std::max(0.0, res.eigenvalues[k]);
                // Moore-Penrose inverse drops null directions without a ridge.
                if (lam <= eigThreshold && options.regularization == 0.0) continue;
                const double invLam = (lam > eigThreshold)
                    ? (1.0 / lam)
                    : (1.0 / (lam + options.regularization));
                cov += res.eigenvectors(i, k) * invLam * res.eigenvectors(j, k);
            }
            res.covarianceMatrix(i, j) = cov;
        }
    }

    for (std::size_t i = 0; i < P; ++i) {
        const double v = res.covarianceMatrix(i, i);
        res.paramStdErrors[i] = (std::isfinite(v) && v >= 0.0) ? std::sqrt(v) : 0.0;
    }
    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = 0; j < P; ++j) {
            if (i == j) {
                res.correlationMatrix(i, j) = 1.0;
            } else {
                const double denom = res.paramStdErrors[i] * res.paramStdErrors[j];
                res.correlationMatrix(i, j) = (denom > 0.0)
                    ? std::clamp(res.covarianceMatrix(i, j) / denom, -1.0, 1.0)
                    : 0.0;
            }
        }
    }

    // VIF = diagonal of inverse correlation matrix
    DenseMatrix corrReg = res.correlationMatrix;
    for (std::size_t i = 0; i < P; ++i) {
        corrReg(i, i) += 1e-12;
    }
    DenseMatrix corrInv;
    if (DenseLinAlg::invertMatrix(corrReg, corrInv)) {
        for (std::size_t i = 0; i < P; ++i) {
            res.vif[i] = std::max(1.0, corrInv(i, i));
        }
    }

    // Scale-invariant normalized Gram matrix G_norm = J_norm^T * J_norm
    std::vector<double> colNorms(P, 0.0);
    DenseMatrix Jnorm(nObs, P, 0.0);
    for (std::size_t j = 0; j < P; ++j) {
        double ss = 0.0;
        for (std::size_t i = 0; i < nObs; ++i) {
            ss += jacobian(i, j) * jacobian(i, j);
        }
        colNorms[j] = std::sqrt(ss);
        if (colNorms[j] > 0.0) {
            for (std::size_t i = 0; i < nObs; ++i) {
                Jnorm(i, j) = jacobian(i, j) / colNorms[j];
            }
        } else if (j < parameterNames.size()) {
            res.unidentifiableParameters.push_back(parameterNames[j]);
        }
    }

    DenseMatrix Gnorm = Jnorm.transpose().matmul(Jnorm);
    for (std::size_t i = 0; i < P; ++i) {
        for (std::size_t j = i + 1; j < P; ++j) {
            const double avg = 0.5 * (Gnorm(i, j) + Gnorm(j, i));
            Gnorm(i, j) = Gnorm(j, i) = avg;
        }
    }
    const auto normEig = DenseLinAlg::jacobiEigen(Gnorm);
    res.normalizedEigenvalues = normEig.eigenvalues;

    for (std::size_t k = 0; k < P; ++k) {
        if (normEig.eigenvalues[k] < options.nullspaceTol) {
            std::vector<double> vec(P, 0.0);
            for (std::size_t i = 0; i < P; ++i) {
                vec[i] = normEig.eigenvectors(i, k);
            }
            res.nullspaceVectors.push_back(std::move(vec));
        }
    }

    return res;
}

std::string FimResult::toJSON() const {
    const auto writeDoubleArray = [](std::ostringstream& oss, const std::vector<double>& values) {
        oss << "[";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << io::formatJsonDouble(values[i]);
        }
        oss << "]";
    };
    const auto writeDenseMatrix = [](std::ostringstream& oss, const DenseMatrix& mat) {
        oss << "[";
        for (std::size_t r = 0; r < mat.rows; ++r) {
            if (r > 0) oss << ", ";
            oss << "[";
            for (std::size_t c = 0; c < mat.cols; ++c) {
                if (c > 0) oss << ", ";
                oss << io::formatJsonDouble(mat(r, c));
            }
            oss << "]";
        }
        oss << "]";
    };

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"sensitivityMode\": \"" << io::escapeJsonString(sensitivityMode) << "\",\n";
    oss << "  \"parameterDerivativeMethod\": \"" << io::escapeJsonString(parameterDerivativeMethod) << "\",\n";
    oss << "  \"parameterNames\": [";
    for (std::size_t i = 0; i < parameterNames.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(parameterNames[i]) << "\"";
    }
    oss << "],\n";
    oss << "  \"rank\": " << rank << ",\n";
    oss << "  \"conditionNumber\": " << io::formatJsonDouble(conditionNumber) << ",\n";
    oss << "  \"regularizedConditionNumber\": " << io::formatJsonDouble(regularizedConditionNumber) << ",\n";
    oss << "  \"determinant\": " << io::formatJsonDouble(determinant) << ",\n";
    oss << "  \"eigenvalues\": ";
    writeDoubleArray(oss, eigenvalues);
    oss << ",\n";
    oss << "  \"paramStdErrors\": ";
    writeDoubleArray(oss, paramStdErrors);
    oss << ",\n";
    oss << "  \"vif\": ";
    writeDoubleArray(oss, vif);
    oss << ",\n";
    oss << "  \"normalizedEigenvalues\": ";
    writeDoubleArray(oss, normalizedEigenvalues);
    oss << ",\n";
    oss << "  \"fisherMatrix\": ";
    writeDenseMatrix(oss, fisherMatrix);
    oss << ",\n";
    oss << "  \"correlationMatrix\": ";
    writeDenseMatrix(oss, correlationMatrix);
    oss << ",\n";
    oss << "  \"covarianceMatrix\": ";
    writeDenseMatrix(oss, covarianceMatrix);
    oss << ",\n";
    oss << "  \"eigenvectors\": ";
    writeDenseMatrix(oss, eigenvectors);
    oss << ",\n";
    oss << "  \"nullspaceVectors\": [";
    for (std::size_t i = 0; i < nullspaceVectors.size(); ++i) {
        if (i > 0) oss << ", ";
        writeDoubleArray(oss, nullspaceVectors[i]);
    }
    oss << "],\n";
    oss << "  \"unidentifiableParameters\": [";
    for (std::size_t i = 0; i < unidentifiableParameters.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(unidentifiableParameters[i]) << "\"";
    }
    oss << "],\n";
    oss << "  \"nullspaceDim\": " << nullspaceVectors.size() << "\n";
    oss << "}\n";
    return oss.str();
}

} // namespace bng::analysis
