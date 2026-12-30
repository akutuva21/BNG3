#include "analysis/BifurcationAnalyzer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "analysis/DenseLinAlg.hpp"
#include "analysis/ArcContinuation.hpp"
#include "analysis/ParameterPerturbation.hpp"
#include "engine/OdeIntegrator.hpp"
#include "io/JsonUtils.hpp"

namespace bng::analysis {

namespace {

DenseMatrix finiteDiffJacobian(
    const std::function<void(const std::vector<double>&, std::vector<double>&)>& fn,
    const std::vector<double>& x,
    double step) {
    const std::size_t n = x.size();
    DenseMatrix J(n, n, 0.0);
    std::vector<double> xPert = x;
    std::vector<double> fPlus(n, 0.0), fMinus(n, 0.0);
    for (std::size_t c = 0; c < n; ++c) {
        const double h = std::max(1e-8, step * std::max(1.0, std::abs(x[c])));
        const double orig = xPert[c];
        xPert[c] = orig + h;
        fn(xPert, fPlus);
        xPert[c] = orig - h;
        fn(xPert, fMinus);
        xPert[c] = orig;
        for (std::size_t r = 0; r < n; ++r) {
            J(r, c) = (fPlus[r] - fMinus[r]) / (2.0 * h);
        }
    }
    return J;
}

bool dampedNewtonSolve(
    const std::function<void(const std::vector<double>&, std::vector<double>&)>& fn,
    std::vector<double>& x,
    double tol,
    int maxIter,
    double jacStep,
    double& outNorm,
    DenseMatrix& outJac) {
    const std::size_t n = x.size();
    std::vector<double> f(n, 0.0), trial(n, 0.0), fTrial(n, 0.0);

    const auto infNorm = [](const std::vector<double>& v) {
        double m = 0.0;
        for (const double val : v) m = std::max(m, std::abs(val));
        return m;
    };

    fn(x, f);
    outNorm = infNorm(f);

    for (int iter = 0; iter < maxIter; ++iter) {
        outJac = finiteDiffJacobian(fn, x, jacStep);
        if (outNorm < tol) {
            return true;
        }
        std::vector<double> negF(n);
        for (std::size_t i = 0; i < n; ++i) negF[i] = -f[i];
        std::vector<double> dx;
        if (!DenseLinAlg::trySolveLU(outJac, negF, dx)) {
            return false;
        }

        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (std::size_t i = 0; i < n; ++i) {
                trial[i] = x[i] + alpha * dx[i];
            }
            fn(trial, fTrial);
            const double trialNorm = infNorm(fTrial);
            if (trialNorm < outNorm || trialNorm < tol) {
                x = trial;
                f = fTrial;
                outNorm = trialNorm;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            return outNorm < tol * 1e2;
        }
    }
    outJac = finiteDiffJacobian(fn, x, jacStep);
    return outNorm < tol * 10.0;
}

using SteadyStateSolverFn = std::function<bool(
    double paramVal,
    const std::vector<double>& seedFullState,
    std::vector<double>& outFullState)>;

double stateDistance(const std::vector<double>& a, const std::vector<double>& b) {
    double sq = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const double d = b[i] - a[i];
        sq += d * d;
    }
    return std::sqrt(sq);
}

double relativeStateJump(const std::vector<double>& a, const std::vector<double>& b) {
    double refSq = 0.0;
    for (const double v : a) {
        refSq += v * v;
    }
    return stateDistance(a, b) / std::max(1.0, std::sqrt(refSq));
}

bool verifyFoldDiscontinuity(
    double pPrev,
    const std::vector<double>& yPrev,
    double pCurr,
    const std::vector<double>& yCurr,
    const BifurcationOptions& opts,
    const SteadyStateSolverFn& solver,
    double& outFoldParam) {
    const double initialDist = stateDistance(yPrev, yCurr);
    if (initialDist <= opts.hysteresisJumpTol) {
        return false;
    }
    if (!solver) {
        outFoldParam = 0.5 * (pPrev + pCurr);
        return true;
    }

    double pL = pPrev;
    double pR = pCurr;
    std::vector<double> yL = yPrev;
    std::vector<double> yR = yCurr;
    const double sameStateTol = std::max(1e-4 * initialDist, opts.hysteresisJumpTol);
    constexpr int kMaxBisect = 10;

    for (int iter = 0; iter < kMaxBisect; ++iter) {
        const double pMid = 0.5 * (pL + pR);
        std::vector<double> yMidL;
        std::vector<double> yMidR;
        const bool okL = solver(pMid, yL, yMidL);
        const bool okR = solver(pMid, yR, yMidR);

        if (okL && okR) {
            const double midGap = stateDistance(yMidL, yMidR);
            if (midGap > sameStateTol) {
                // Two distinct equilibria coexist at pMid: yL's branch still exists here,
                // so advance pL toward the fold where that branch terminates.
                pL = pMid;
                yL = std::move(yMidL);
            } else {
                // Both endpoints converged to the same equilibrium at pMid; refine the
                // sub-interval carrying the larger state change.
                const double dLeft = stateDistance(yL, yMidL);
                const double dRight = stateDistance(yMidL, yR);
                if (dLeft >= dRight) {
                    pR = pMid;
                    yR = std::move(yMidL);
                } else {
                    pL = pMid;
                    yL = std::move(yMidL);
                }
            }
        } else if (okL) {
            pL = pMid;
            yL = std::move(yMidL);
        } else if (okR) {
            pR = pMid;
            yR = std::move(yMidR);
        } else {
            break;
        }

        if (relativeStateJump(yL, yR) < 0.15) {
            return false;
        }
    }

    const double finalDist = stateDistance(yL, yR);
    const double finalRel = relativeStateJump(yL, yR);
    if (finalRel >= 0.15 && finalDist >= 0.25 * initialDist) {
        outFoldParam = 0.5 * (pL + pR);
        return true;
    }
    return false;
}

void detectBranchBifurcations(
    const std::vector<ContinuationPoint>& branch,
    const std::string& branchName,
    const BifurcationOptions& opts,
    const SteadyStateSolverFn& solver,
    std::vector<BifurcationEvent>& outEvents,
    bool& outHasHopf,
    bool& outHasSaddleNode) {
    if (branch.size() < 2) return;

    const auto dominantRealPair = [&](const ContinuationPoint& pt) -> std::pair<double, double> {
        // Returns (maxReal, imagOfMaxReal)
        if (pt.eigenvalues.empty()) return {0.0, 0.0};
        std::size_t best = 0;
        for (std::size_t i = 1; i < pt.eigenvalues.size(); ++i) {
            if (pt.eigenvalues[i].real() > pt.eigenvalues[best].real()) {
                best = i;
            }
        }
        return {pt.eigenvalues[best].real(), std::abs(pt.eigenvalues[best].imag())};
    };

    std::size_t lastDefiniteIdx = branch.size();
    double lastDefiniteReal = 0.0;
    double lastDefiniteImag = 0.0;

    for (std::size_t i = 0; i < branch.size(); ++i) {
        const auto& curr = branch[i];
        if (!curr.converged || curr.eigenvalues.empty()) {
            continue;
        }
        const auto [rCurr, imCurr] = dominantRealPair(curr);

        bool emittedEigenCrossing = false;
        if (std::abs(rCurr) > opts.stabilityTol) {
            if (lastDefiniteIdx < branch.size() &&
                ((lastDefiniteReal < -opts.stabilityTol && rCurr > opts.stabilityTol) ||
                 (lastDefiniteReal > opts.stabilityTol && rCurr < -opts.stabilityTol))) {
                const auto& prevDef = branch[lastDefiniteIdx];
                const double t = std::abs(lastDefiniteReal) /
                    (std::abs(lastDefiniteReal) + std::abs(rCurr) + 1e-30);
                const double pCrit = prevDef.paramValue + t * (curr.paramValue - prevDef.paramValue);
                const double imCrit = 0.5 * (lastDefiniteImag + imCurr);
                BifurcationEvent ev;
                ev.branch = branchName;
                ev.paramValue = pCrit;
                ev.pointIndex = i;
                if (imCrit > opts.hopfImagTol) {
                    ev.type = "HOPF";
                    ev.frequency = imCrit;
                    outHasHopf = true;
                } else {
                    ev.type = "SADDLE_NODE";
                    outHasSaddleNode = true;
                }
                outEvents.push_back(std::move(ev));
                emittedEigenCrossing = true;
            }
            lastDefiniteIdx = i;
            lastDefiniteReal = rCurr;
            lastDefiniteImag = imCurr;
        }

        if (emittedEigenCrossing || i == 0) {
            continue;
        }

        const auto& prev = branch[i - 1];
        if (!prev.converged || prev.eigenvalues.empty()) {
            continue;
        }

        // Detect genuine fold-jump discontinuity along continuation branch,
        // verified by bisection so steep smooth transitions are not misclassified.
        const double relJump = relativeStateJump(prev.state, curr.state);
        if (relJump > 0.25 && branch.size() >= 10) {
            double foldParam = 0.5 * (prev.paramValue + curr.paramValue);
            if (verifyFoldDiscontinuity(
                    prev.paramValue, prev.state, curr.paramValue, curr.state,
                    opts, solver, foldParam)) {
                BifurcationEvent ev;
                ev.type = "SADDLE_NODE";
                ev.branch = branchName;
                ev.paramValue = foldParam;
                ev.pointIndex = i;
                outHasSaddleNode = true;
                outEvents.push_back(std::move(ev));
            }
        }
    }
}

void detectHysteresis(
    const std::vector<ContinuationPoint>& fwd,
    const std::vector<ContinuationPoint>& bwd,
    const BifurcationOptions& opts,
    BifurcationResult& res) {
    if (fwd.empty() || bwd.empty()) return;
    // bwd runs max->min, reverse index pairs match fwd[i].paramValue
    for (std::size_t i = 0; i < fwd.size() && i < bwd.size(); ++i) {
        const auto& f = fwd[i];
        const auto& b = bwd[bwd.size() - 1 - i];
        if (!f.converged || !b.converged || !f.isStable || !b.isStable ||
            f.state.size() != b.state.size()) {
            continue;
        }
        double maxDiff = 0.0;
        for (std::size_t s = 0; s < f.state.size(); ++s) {
            maxDiff = std::max(maxDiff, std::abs(f.state[s] - b.state[s]));
        }
        if (maxDiff > opts.hysteresisJumpTol) {
            res.hasBistability = true;
            res.hasSaddleNode = true;
            BifurcationEvent ev;
            ev.type = "HYSTERESIS";
            ev.branch = "bidirectional";
            ev.paramValue = f.paramValue;
            ev.pointIndex = i;
            res.bifurcations.push_back(std::move(ev));
            break;
        }
    }
}

ConservedSubspaceResult stoichiometricSubspace(const engine::OdeIntegrator& baseInteg,
                                              std::size_t nS, double tol) {
    const auto& compiledRxns = baseInteg.getCompiledReactions();
    const auto& fixedSpecies = baseInteg.getFixedSpecies();
    DenseMatrix N(nS, compiledRxns.size(), 0.0);
    for (std::size_t r = 0; r < compiledRxns.size(); ++r) {
        for (const std::size_t ri : compiledRxns[r].reactantIndices) {
            if (ri < nS) N(ri, r) -= 1.0;
        }
        for (const std::size_t pi : compiledRxns[r].productIndices) {
            if (pi < nS) N(pi, r) += 1.0;
        }
    }
    return DenseLinAlg::conservedSubspace(N, fixedSpecies, tol);
}

} // namespace

ArcResult BifurcationAnalyzer::traceBranch(ast::Model& model, const engine::GeneratedNetwork& network,
                                          const std::string& parameter, const ArcOptions& o) {
    using Vector = std::vector<double>;
    if (!model.getParameters().contains(parameter)) throw std::invalid_argument("Unknown parameter: " + parameter);
    const auto n = network.species.size();
    if (n == 0 || n > 128 || network.reactions.size() > 4096)
        throw std::invalid_argument("Dense continuation requires 1..128 species and at most 4096 reactions");
    // A fixed generated topology, fixed stoichiometric class, elementary autonomous RHS.
    if (!model.getEvents().empty() || !model.getCompartments().empty())
        throw std::invalid_argument("Continuation requires an event-free, uncompartmented network");
    for (const auto& rule : model.getReactionRules())
        if (rule.getDelayExpression()) throw std::invalid_argument("Continuation does not support delays");
    for (const auto& seed : model.getSeedSpecies())
        if (seed.getAmount().kind() != ast::ExpressionKind::Number)
            throw std::invalid_argument("Continuation requires literal seed amounts (fixed compatibility class)");

    auto net = network;
    net.resetSimulationSession();
    const auto sub = stoichiometricSubspace(engine::OdeIntegrator(model, net), n, 1e-10);
    if (!sub.reducedDim) throw std::invalid_argument("No independent dynamical coordinates");
    Vector ref(n), seed;
    for (std::size_t j = 0; j < n; ++j) ref[j] = net.species.get(j).getAmount();
    for (auto i : sub.independentIndices) seed.push_back(ref[i]);
    auto lift = [&](const Vector& x) {
        Vector d = x;
        for (std::size_t i = 0; i < d.size(); ++i) d[i] -= seed[i];
        Vector y = sub.L.matvec(d);
        for (std::size_t j = 0; j < n; ++j) y[j] += ref[j];
        return y;
    };

    // Restore original expressions, units and caches even on exceptions. There
    // are no compartments to refresh, and the simulation session is a copy.
    struct Restore {
        ast::ParameterList& target;
        ast::ParameterList saved;
        ~Restore() { target = std::move(saved); }
    } restore{model.getParameters(), model.getParameters()};
    double cached = std::numeric_limits<double>::quiet_NaN();
    std::unique_ptr<engine::OdeIntegrator> integ;
    bool valid = false;
    Vector derivative(n);
    auto fullRhs = [&](double p, const Vector& y) {
        if (p != cached) {
            setTrialParameter(model, parameter, p);
            model.getParameters().evaluateAll();
            integ = std::make_unique<engine::OdeIntegrator>(model, net);
            valid = true;
            for (const auto& r : integ->getCompiledReactions()) {
                if (r.isFunctional || r.isTimeDependent || r.isAbsoluteFlux || r.isRateRuleChannel || r.delay != 0)
                    throw std::invalid_argument("Continuation requires autonomous, elementary mass-action rates");
                if (!std::isfinite(r.rateConstant) || r.rateConstant < 0) valid = false;
            }
            cached = p;
        }
        if (valid) integ->derivs(0.0, y.data(), derivative.data());
        else std::fill(derivative.begin(), derivative.end(), std::numeric_limits<double>::quiet_NaN());
    };
    auto rhs = [&](double p, const Vector& x, Vector& f) {
        fullRhs(p, lift(x));
        for (std::size_t i = 0; i < x.size(); ++i) f[i] = derivative[sub.independentIndices[i]];
    };
    auto physicalResidual = [&](double p, const Vector& x) {
        const Vector y = lift(x);
        for (double v : y) if (!std::isfinite(v) || v < 0) return std::numeric_limits<double>::infinity();
        fullRhs(p,y);
        double norm = 0;
        for (double v : derivative) {
            if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
            norm = std::max(norm, std::abs(v));
        }
        return norm;
    };
    auto result = detail::runArcBranch(rhs, seed, o, physicalResidual);
    for (auto& pt : result.points) pt.state = lift(pt.state);
    result.parameterName = parameter;
    for (std::size_t i = 0; i < n; ++i) result.speciesNames.push_back(net.species.get(i).canonicalName());
    return result;
}

BifurcationResult BifurcationAnalyzer::analyze(
    ast::Model& model,
    const engine::GeneratedNetwork& network,
    const BifurcationOptions& options) {
    if (options.parameterName.empty() || !model.getParameters().contains(options.parameterName)) {
        throw std::runtime_error("BifurcationAnalyzer: unknown parameter '" + options.parameterName + "'");
    }
    const std::size_t nS = network.species.size();
    const std::size_t nSteps = std::max<std::size_t>(2, options.numSteps);

    const ast::Parameter origParam = model.getParameters().get(options.parameterName);
    struct ParamGuard {
        ast::Model& m;
        const ast::Parameter& param;
        ~ParamGuard() {
            m.getParameters().add(param);
            m.getParameters().evaluateAll();
            m.refreshParameterDependentCompartments();
        }
    } guard{model, origParam};

    // Determine stoichiometric conserved subspace
    engine::OdeIntegrator baseInteg(model, network);
    const auto sub = stoichiometricSubspace(baseInteg, nS, options.conservationTol);
    const std::size_t rDim = sub.reducedDim;

    std::vector<double> yRef(nS, 0.0);
    for (std::size_t i = 0; i < nS; ++i) {
        yRef[i] = network.species.get(i).getAmount();
    }
    std::vector<double> yIRef(rDim, 0.0);
    for (std::size_t i = 0; i < rDim; ++i) {
        yIRef[i] = yRef[sub.independentIndices[i]];
    }

    const auto liftFromReduced = [&](const std::vector<double>& yI) -> std::vector<double> {
        std::vector<double> dI(rDim, 0.0);
        for (std::size_t i = 0; i < rDim; ++i) dI[i] = yI[i] - yIRef[i];
        const auto dFull = sub.L.matvec(dI);
        std::vector<double> yFull = yRef;
        for (std::size_t s = 0; s < nS; ++s) {
            yFull[s] += dFull[s];
        }
        return yFull;
    };

    BifurcationResult res;
    res.parameterName = options.parameterName;
    res.speciesNames.resize(nS);
    for (std::size_t s = 0; s < nS; ++s) {
        res.speciesNames[s] = network.species.get(s).canonicalName();
    }

    const auto runSweep = [&](bool forward) -> std::vector<ContinuationPoint> {
        std::vector<ContinuationPoint> pts;
        pts.reserve(nSteps);

        std::vector<double> yICurrent;
        bool hasWarmStart = false;

        for (std::size_t step = 0; step < nSteps; ++step) {
            const double frac = static_cast<double>(step) / static_cast<double>(nSteps - 1);
            const double pVal = forward
                ? (options.paramMin + frac * (options.paramMax - options.paramMin))
                : (options.paramMax - frac * (options.paramMax - options.paramMin));

            model.getParameters().add(ast::Parameter(options.parameterName, ast::Expression::number(pVal)));
            model.getParameters().evaluateAll();
            model.refreshParameterDependentCompartments();

            engine::GeneratedNetwork netCopy = network;
            netCopy.resetSimulationSession();
            engine::OdeIntegrator integ(model, netCopy);

            // First point or fallback: integrate ODE from initial / warm-started network
            if (!hasWarmStart) {
                engine::OdeOptions odeOpts;
                odeOpts.method = "cvode";
                odeOpts.tStart = 0.0;
                odeOpts.tEnd = options.steadyStateEnd;
                odeOpts.nSteps = 100;
                odeOpts.steadyState = true;
                odeOpts.steadyStateTol = 1e-8;
                const auto odeRes = integ.integrate(odeOpts);
                yICurrent.resize(rDim);
                if (!odeRes.concentrations.empty()) {
                    const auto& lastY = odeRes.concentrations.back();
                    for (std::size_t i = 0; i < rDim; ++i) {
                        yICurrent[i] = lastY[sub.independentIndices[i]];
                    }
                } else {
                    yICurrent = yIRef;
                }
                hasWarmStart = true;
            }

            ContinuationPoint pt;
            pt.paramValue = pVal;

            if (rDim == 0) {
                pt.state = yRef;
                pt.converged = true;
                pt.isStable = true;
                pts.push_back(std::move(pt));
                continue;
            }

            std::vector<double> dydtFull(nS, 0.0);
            const auto reducedRhs = [&](const std::vector<double>& yI, std::vector<double>& fI) {
                const auto yFull = liftFromReduced(yI);
                integ.derivs(0.0, yFull.data(), dydtFull.data());
                fI.resize(rDim);
                for (std::size_t i = 0; i < rDim; ++i) {
                    fI[i] = dydtFull[sub.independentIndices[i]];
                }
            };

            DenseMatrix J_I(rDim, rDim, 0.0);
            bool ok = dampedNewtonSolve(
                reducedRhs, yICurrent, options.newtonTol, options.maxNewtonIter,
                options.jacobianStep, pt.residualNorm, J_I);

            // Check nonnegativity of lifted state; if Newton jumped negative, re-seed from ODE
            auto lifted = liftFromReduced(yICurrent);
            bool negative = std::any_of(lifted.begin(), lifted.end(), [](double v) { return v < -1e-6; });
            if (!ok || negative) {
                engine::GeneratedNetwork netSeed = network;
                netSeed.resetSimulationSession();
                engine::OdeIntegrator integSeed(model, netSeed);
                engine::OdeOptions odeOpts;
                odeOpts.method = "cvode";
                odeOpts.tStart = 0.0;
                odeOpts.tEnd = options.steadyStateEnd;
                odeOpts.nSteps = 100;
                odeOpts.steadyState = true;
                const auto odeRes = integSeed.integrate(odeOpts);
                if (!odeRes.concentrations.empty()) {
                    const auto& lastY = odeRes.concentrations.back();
                    for (std::size_t i = 0; i < rDim; ++i) {
                        yICurrent[i] = lastY[sub.independentIndices[i]];
                    }
                    ok = dampedNewtonSolve(
                        reducedRhs, yICurrent, options.newtonTol, options.maxNewtonIter,
                        options.jacobianStep, pt.residualNorm, J_I);
                    lifted = liftFromReduced(yICurrent);
                }
            }

            pt.converged = ok;
            pt.state = std::move(lifted);
            pt.eigenvalues = DenseLinAlg::francisQrEigen(J_I);
            double maxReal = -std::numeric_limits<double>::infinity();
            for (const auto& lam : pt.eigenvalues) {
                maxReal = std::max(maxReal, lam.real());
            }
            pt.maxRealEigenvalue = pt.eigenvalues.empty() ? 0.0 : maxReal;
            pt.isStable = pt.converged && (pt.maxRealEigenvalue < -options.stabilityTol);
            pts.push_back(std::move(pt));
        }
        return pts;
    };

    const SteadyStateSolverFn solveAtParam = [&](
        double pVal,
        const std::vector<double>& seedFullState,
        std::vector<double>& outFullState) -> bool {
        if (rDim == 0) {
            outFullState = yRef;
            return true;
        }
        model.getParameters().add(ast::Parameter(options.parameterName, ast::Expression::number(pVal)));
        model.getParameters().evaluateAll();
        model.refreshParameterDependentCompartments();

        engine::GeneratedNetwork netCopy = network;
        netCopy.resetSimulationSession();
        engine::OdeIntegrator integ(model, netCopy);

        std::vector<double> yI(rDim, 0.0);
        for (std::size_t i = 0; i < rDim; ++i) {
            const std::size_t idx = sub.independentIndices[i];
            yI[i] = (idx < seedFullState.size()) ? seedFullState[idx] : yIRef[i];
        }

        std::vector<double> dydtFull(nS, 0.0);
        const auto reducedRhs = [&](const std::vector<double>& yInd, std::vector<double>& fI) {
            const auto yFull = liftFromReduced(yInd);
            integ.derivs(0.0, yFull.data(), dydtFull.data());
            fI.resize(rDim);
            for (std::size_t i = 0; i < rDim; ++i) {
                fI[i] = dydtFull[sub.independentIndices[i]];
            }
        };

        double residualNorm = 0.0;
        DenseMatrix J_I(rDim, rDim, 0.0);
        const bool ok = dampedNewtonSolve(
            reducedRhs, yI, options.newtonTol, options.maxNewtonIter,
            options.jacobianStep, residualNorm, J_I);
        if (!ok) {
            return false;
        }
        auto lifted = liftFromReduced(yI);
        if (std::any_of(lifted.begin(), lifted.end(), [](double v) { return v < -1e-6; })) {
            return false;
        }
        outFullState = std::move(lifted);
        return true;
    };

    res.forwardBranch = runSweep(true);
    detectBranchBifurcations(
        res.forwardBranch, "forward", options, solveAtParam,
        res.bifurcations, res.hasHopf, res.hasSaddleNode);

    if (options.bidirectional) {
        res.backwardBranch = runSweep(false);
        detectBranchBifurcations(
            res.backwardBranch, "backward", options, solveAtParam,
            res.bifurcations, res.hasHopf, res.hasSaddleNode);
        detectHysteresis(res.forwardBranch, res.backwardBranch, options, res);
    }

    return res;
}

BifurcationResult BifurcationAnalyzer::analyzeCustomRhs(
    const RhsFn& rhs,
    const std::vector<double>& initialState,
    const std::vector<std::string>& stateNames,
    const BifurcationOptions& options) {
    const std::size_t n = initialState.size();
    const std::size_t nSteps = std::max<std::size_t>(2, options.numSteps);
    BifurcationResult res;
    res.parameterName = options.parameterName;
    res.speciesNames = stateNames;

    const auto runSweep = [&](bool forward) -> std::vector<ContinuationPoint> {
        std::vector<ContinuationPoint> pts;
        pts.reserve(nSteps);
        std::vector<double> x = initialState;
        for (std::size_t step = 0; step < nSteps; ++step) {
            const double frac = static_cast<double>(step) / static_cast<double>(nSteps - 1);
            const double pVal = forward
                ? (options.paramMin + frac * (options.paramMax - options.paramMin))
                : (options.paramMax - frac * (options.paramMax - options.paramMin));

            const auto fn = [&](const std::vector<double>& state, std::vector<double>& f) {
                f.assign(n, 0.0);
                rhs(pVal, state, f);
            };
            ContinuationPoint pt;
            pt.paramValue = pVal;
            DenseMatrix J(n, n, 0.0);
            pt.converged = dampedNewtonSolve(
                fn, x, options.newtonTol, options.maxNewtonIter,
                options.jacobianStep, pt.residualNorm, J);
            pt.state = x;
            pt.eigenvalues = DenseLinAlg::francisQrEigen(J);
            double maxReal = -std::numeric_limits<double>::infinity();
            for (const auto& lam : pt.eigenvalues) maxReal = std::max(maxReal, lam.real());
            pt.maxRealEigenvalue = pt.eigenvalues.empty() ? 0.0 : maxReal;
            pt.isStable = pt.converged && (pt.maxRealEigenvalue < -options.stabilityTol);
            pts.push_back(std::move(pt));
        }
        return pts;
    };

    const SteadyStateSolverFn solveAtParam = [&](
        double pVal,
        const std::vector<double>& seedState,
        std::vector<double>& outState) -> bool {
        std::vector<double> x = seedState;
        const auto fn = [&](const std::vector<double>& state, std::vector<double>& f) {
            f.assign(n, 0.0);
            rhs(pVal, state, f);
        };
        double residualNorm = 0.0;
        DenseMatrix J(n, n, 0.0);
        const bool ok = dampedNewtonSolve(
            fn, x, options.newtonTol, options.maxNewtonIter,
            options.jacobianStep, residualNorm, J);
        if (!ok) {
            return false;
        }
        outState = std::move(x);
        return true;
    };

    res.forwardBranch = runSweep(true);
    detectBranchBifurcations(
        res.forwardBranch, "forward", options, solveAtParam,
        res.bifurcations, res.hasHopf, res.hasSaddleNode);
    if (options.bidirectional) {
        res.backwardBranch = runSweep(false);
        detectBranchBifurcations(
            res.backwardBranch, "backward", options, solveAtParam,
            res.bifurcations, res.hasHopf, res.hasSaddleNode);
        detectHysteresis(res.forwardBranch, res.backwardBranch, options, res);
    }
    return res;
}

std::string BifurcationResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"parameterName\": \"" << io::escapeJsonString(parameterName) << "\",\n";
    oss << "  \"hasBistability\": " << (hasBistability ? "true" : "false") << ",\n";
    oss << "  \"hasHopf\": " << (hasHopf ? "true" : "false") << ",\n";
    oss << "  \"hasSaddleNode\": " << (hasSaddleNode ? "true" : "false") << ",\n";
    oss << "  \"forwardCount\": " << forwardBranch.size() << ",\n";
    oss << "  \"backwardCount\": " << backwardBranch.size() << ",\n";
    oss << "  \"bifurcations\": [\n";
    for (std::size_t i = 0; i < bifurcations.size(); ++i) {
        const auto& b = bifurcations[i];
        oss << "    {\"type\": \"" << io::escapeJsonString(b.type) << "\""
            << ", \"branch\": \"" << io::escapeJsonString(b.branch) << "\""
            << ", \"paramValue\": " << io::formatJsonDouble(b.paramValue)
            << ", \"frequency\": " << io::formatJsonDouble(b.frequency) << "}";
        if (i + 1 < bifurcations.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

StiffnessResult BifurcationAnalyzer::analyzeStiffness(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const StiffnessOptions& options) {
    StiffnessResult res;
    const std::size_t nS = network.species.size();
    res.fullDim = nS;

    std::vector<double> yEval(nS, 0.0);
    if (!options.state.empty()) {
        if (options.state.size() != nS) {
            throw std::runtime_error("analyzeStiffness: state length does not match species count");
        }
        yEval = options.state;
    } else {
        for (std::size_t i = 0; i < nS; ++i) {
            yEval[i] = network.species.get(i).getAmount();
        }
        if (options.evaluateAtSteadyState && nS > 0) {
            engine::GeneratedNetwork netCopy = network;
            netCopy.resetSimulationSession();
            engine::OdeIntegrator ssInteg(model, netCopy);
            engine::OdeOptions odeOpts;
            odeOpts.method = "cvode";
            odeOpts.tStart = 0.0;
            odeOpts.tEnd = options.steadyStateEnd;
            odeOpts.nSteps = 100;
            odeOpts.steadyState = true;
            odeOpts.steadyStateTol = 1e-8;
            const auto odeRes = ssInteg.integrate(odeOpts);
            if (!odeRes.concentrations.empty() && odeRes.concentrations.back().size() == nS) {
                yEval = odeRes.concentrations.back();
            }
        }
    }
    res.evaluatedState = yEval;

    engine::OdeIntegrator integ(model, network);
    const auto& compiledRxns = integ.getCompiledReactions();
    const auto& fixedSpecies = integ.getFixedSpecies();
    const std::size_t nR = compiledRxns.size();

    // Rate-constant dynamic range and functional-rate check
    const auto coeffs = integ.evaluateRateCoefficients(0.0, yEval.data());
    std::vector<double> nonzeroRates;
    nonzeroRates.reserve(coeffs.size());
    for (std::size_t r = 0; r < nR; ++r) {
        if (compiledRxns[r].isFunctional || compiledRxns[r].isTimeDependent ||
            compiledRxns[r].isRateRuleChannel) {
            res.hasFunctionalRates = true;
        }
        const double v = (r < coeffs.size()) ? std::abs(coeffs[r]) : 0.0;
        if (v > 0.0 && std::isfinite(v)) {
            nonzeroRates.push_back(v);
        }
    }
    if (!nonzeroRates.empty()) {
        const auto [minIt, maxIt] = std::minmax_element(nonzeroRates.begin(), nonzeroRates.end());
        res.minNonzeroRateConstant = *minIt;
        res.maxRateConstant = *maxIt;
        if (nonzeroRates.size() >= 2 && *minIt > 0.0) {
            res.rateDynamicRange = *maxIt / *minIt;
        }
    }

    // Build reduced Jacobian J_I = P_I * J_full * L on independent dynamic subspace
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

    if (sub.reducedDim > 0) {
        const auto fullFn = [&](const std::vector<double>& y, std::vector<double>& f) {
            f.assign(nS, 0.0);
            integ.derivs(0.0, y.data(), f.data());
        };
        const DenseMatrix Jfull = finiteDiffJacobian(fullFn, yEval, options.jacobianStep);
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

        double maxAbsReal = 0.0;
        double minNzAbsReal = std::numeric_limits<double>::infinity();
        std::size_t nzCount = 0;
        for (const auto& lam : res.eigenvalues) {
            const double ar = std::abs(lam.real());
            if (!std::isfinite(ar)) continue;
            maxAbsReal = std::max(maxAbsReal, ar);
            if (ar > options.nonzeroEigenTol) {
                minNzAbsReal = std::min(minNzAbsReal, ar);
                ++nzCount;
            }
        }
        res.maxAbsRealEigenvalue = maxAbsReal;
        if (nzCount > 0 && std::isfinite(minNzAbsReal)) {
            res.minNonzeroAbsRealEigenvalue = minNzAbsReal;
            res.stiffnessRatio = (nzCount >= 2 && minNzAbsReal > 0.0)
                ? (maxAbsReal / minNzAbsReal)
                : 1.0;
        }
    }

    const double effectiveRatio = std::max(res.stiffnessRatio, res.rateDynamicRange);
    if (effectiveRatio < 1e3) {
        res.category = "mild";
    } else if (effectiveRatio < 1e6) {
        res.category = "moderate";
        res.features.push_back("moderate_stiffness");
    } else if (effectiveRatio < 1e9) {
        res.category = "severe";
        res.features.push_back("severe_stiffness");
    } else {
        res.category = "extreme";
        res.features.push_back("extreme_stiffness");
    }
    res.isStiff = (res.category != "mild");
    if (nonzeroRates.size() < 2 && res.reducedDim < 2) {
        res.features.push_back("single_mode");
    }
    if (res.hasFunctionalRates) {
        res.features.push_back("functional_rates");
    }
    if (nS > 100) {
        res.features.push_back("large_system");
    }
    res.recommendedSolver = "cvode";
    return res;
}

std::string StiffnessResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"fullDim\": " << fullDim << ",\n";
    oss << "  \"reducedDim\": " << reducedDim << ",\n";
    oss << "  \"stiffnessRatio\": " << io::formatJsonDouble(stiffnessRatio) << ",\n";
    oss << "  \"maxAbsRealEigenvalue\": " << io::formatJsonDouble(maxAbsRealEigenvalue) << ",\n";
    oss << "  \"minNonzeroAbsRealEigenvalue\": " << io::formatJsonDouble(minNonzeroAbsRealEigenvalue) << ",\n";
    oss << "  \"rateDynamicRange\": " << io::formatJsonDouble(rateDynamicRange) << ",\n";
    oss << "  \"maxRateConstant\": " << io::formatJsonDouble(maxRateConstant) << ",\n";
    oss << "  \"minNonzeroRateConstant\": " << io::formatJsonDouble(minNonzeroRateConstant) << ",\n";
    oss << "  \"category\": \"" << io::escapeJsonString(category) << "\",\n";
    oss << "  \"recommendedSolver\": \"" << io::escapeJsonString(recommendedSolver) << "\",\n";
    oss << "  \"isStiff\": " << (isStiff ? "true" : "false") << ",\n";
    oss << "  \"hasFunctionalRates\": " << (hasFunctionalRates ? "true" : "false") << ",\n";
    oss << "  \"features\": [";
    for (std::size_t i = 0; i < features.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "\"" << io::escapeJsonString(features[i]) << "\"";
    }
    oss << "],\n";
    oss << "  \"eigenvalues\": [";
    for (std::size_t i = 0; i < eigenvalues.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "{\"real\": " << io::formatJsonDouble(eigenvalues[i].real())
            << ", \"imag\": " << io::formatJsonDouble(eigenvalues[i].imag()) << "}";
    }
    oss << "]\n";
    oss << "}\n";
    return oss.str();
}

HysteresisSummary BifurcationAnalyzer::quantifyHysteresis(
    const BifurcationResult& result,
    double separationTol) {
    HysteresisSummary hs;
    if (result.forwardBranch.empty() || result.backwardBranch.empty()) {
        return hs;
    }

    // Match each forward point to the closest backward point in parameter space
    struct PairDiff {
        double param;
        double dist;
    };
    std::vector<PairDiff> diffs;
    diffs.reserve(result.forwardBranch.size());

    for (const auto& fp : result.forwardBranch) {
        if (!fp.converged || !fp.isStable || fp.state.empty()) continue;
        const ContinuationPoint* bestBp = nullptr;
        double bestParamGap = std::numeric_limits<double>::infinity();
        for (const auto& bp : result.backwardBranch) {
            if (!bp.converged || !bp.isStable || bp.state.size() != fp.state.size()) continue;
            const double gap = std::abs(bp.paramValue - fp.paramValue);
            if (gap < bestParamGap) {
                bestParamGap = gap;
                bestBp = &bp;
            }
        }
        if (!bestBp) continue;
        double sq = 0.0;
        for (std::size_t i = 0; i < fp.state.size(); ++i) {
            const double d = fp.state[i] - bestBp->state[i];
            sq += d * d;
        }
        const double dist = std::sqrt(sq);
        diffs.push_back({fp.paramValue, dist});
        if (dist > hs.maxBranchSeparation) {
            hs.maxBranchSeparation = dist;
        }
    }

    std::sort(diffs.begin(), diffs.end(), [](const PairDiff& a, const PairDiff& b) {
        return a.param < b.param;
    });

    bool found = false;
    for (std::size_t i = 0; i < diffs.size(); ++i) {
        if (diffs[i].dist > separationTol) {
            if (!found) {
                hs.paramLow = diffs[i].param;
                found = true;
            }
            hs.paramHigh = diffs[i].param;
        }
        if (i > 0) {
            const double dp = diffs[i].param - diffs[i - 1].param;
            if (diffs[i].dist > separationTol || diffs[i - 1].dist > separationTol) {
                hs.loopArea += 0.5 * (diffs[i].dist + diffs[i - 1].dist) * dp;
            }
        }
    }
    if (found) {
        hs.hasHysteresis = true;
        hs.windowWidth = hs.paramHigh - hs.paramLow;
    }
    return hs;
}

std::string HysteresisSummary::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"hasHysteresis\": " << (hasHysteresis ? "true" : "false") << ",\n"
        << "  \"paramLow\": " << io::formatJsonDouble(paramLow) << ",\n"
        << "  \"paramHigh\": " << io::formatJsonDouble(paramHigh) << ",\n"
        << "  \"windowWidth\": " << io::formatJsonDouble(windowWidth) << ",\n"
        << "  \"maxBranchSeparation\": " << io::formatJsonDouble(maxBranchSeparation) << ",\n"
        << "  \"loopArea\": " << io::formatJsonDouble(loopArea) << "\n"
        << "}\n";
    return oss.str();
}

NullclineResult BifurcationAnalyzer::computeNullclinesCustom(
    const Rhs2DFn& rhs,
    const NullclineOptions& options,
    const std::string& xName,
    const std::string& yName) {
    NullclineResult res;
    res.xName = xName;
    res.yName = yName;
    const std::size_t G = std::max<std::size_t>(options.gridSize, 4);
    const double dx = (options.xMax - options.xMin) / static_cast<double>(G);
    const double dy = (options.yMax - options.yMin) / static_cast<double>(G);

    std::vector<double> fx((G + 1) * (G + 1), 0.0);
    std::vector<double> fy((G + 1) * (G + 1), 0.0);
    auto idx = [&](std::size_t ix, std::size_t iy) { return iy * (G + 1) + ix; };

    for (std::size_t iy = 0; iy <= G; ++iy) {
        const double y = options.yMin + static_cast<double>(iy) * dy;
        for (std::size_t ix = 0; ix <= G; ++ix) {
            const double x = options.xMin + static_cast<double>(ix) * dx;
            const auto [vx, vy] = rhs(x, y);
            fx[idx(ix, iy)] = vx;
            fy[idx(ix, iy)] = vy;
        }
    }

    auto extractSegments = [&](const std::vector<double>& field, std::vector<NullclineSegment>& out) {
        for (std::size_t iy = 0; iy < G; ++iy) {
            const double y0 = options.yMin + static_cast<double>(iy) * dy;
            const double y1 = y0 + dy;
            for (std::size_t ix = 0; ix < G; ++ix) {
                const double x0 = options.xMin + static_cast<double>(ix) * dx;
                const double x1 = x0 + dx;
                const double v00 = field[idx(ix, iy)];
                const double v10 = field[idx(ix + 1, iy)];
                const double v11 = field[idx(ix + 1, iy + 1)];
                const double v01 = field[idx(ix, iy + 1)];

                std::vector<std::pair<double, double>> crossings;
                auto checkEdge = [&](double xa, double ya, double va, double xb, double yb, double vb) {
                    if ((va <= 0.0 && vb > 0.0) || (va >= 0.0 && vb < 0.0)) {
                        const double t = va / (va - vb);
                        crossings.emplace_back(xa + t * (xb - xa), ya + t * (yb - ya));
                    }
                };
                checkEdge(x0, y0, v00, x1, y0, v10);
                checkEdge(x1, y0, v10, x1, y1, v11);
                checkEdge(x1, y1, v11, x0, y1, v01);
                checkEdge(x0, y1, v01, x0, y0, v00);
                if (crossings.size() >= 2) {
                    out.push_back({crossings[0].first, crossings[0].second,
                                   crossings[1].first, crossings[1].second});
                }
            }
        }
    };

    extractSegments(fx, res.xNullcline);
    extractSegments(fy, res.yNullcline);

    // Find fixed points via 2D Newton refinement from grid cells where both fx and fy change sign
    const double h = 1e-6;
    for (std::size_t iy = 0; iy < G; ++iy) {
        for (std::size_t ix = 0; ix < G; ++ix) {
            const double a0 = fx[idx(ix, iy)], a1 = fx[idx(ix + 1, iy)],
                         a2 = fx[idx(ix, iy + 1)], a3 = fx[idx(ix + 1, iy + 1)];
            const double b0 = fy[idx(ix, iy)], b1 = fy[idx(ix + 1, iy)],
                         b2 = fy[idx(ix, iy + 1)], b3 = fy[idx(ix + 1, iy + 1)];
            const bool xSign = (std::min({a0, a1, a2, a3}) <= 0.0 && std::max({a0, a1, a2, a3}) >= 0.0);
            const bool ySign = (std::min({b0, b1, b2, b3}) <= 0.0 && std::max({b0, b1, b2, b3}) >= 0.0);
            if (!xSign || !ySign) continue;

            double x = options.xMin + (static_cast<double>(ix) + 0.5) * dx;
            double y = options.yMin + (static_cast<double>(iy) + 0.5) * dy;
            double resid = std::numeric_limits<double>::infinity();
            for (int iter = 0; iter < 30; ++iter) {
                const auto [f0, g0] = rhs(x, y);
                resid = std::hypot(f0, g0);
                if (resid < options.newtonTol) break;
                const auto [fxp, gxp] = rhs(x + h, y);
                const auto [fxm, gxm] = rhs(x - h, y);
                const auto [fyp, gyp] = rhs(x, y + h);
                const auto [fym, gym] = rhs(x, y - h);
                const double j00 = (fxp - fxm) / (2.0 * h);
                const double j01 = (fyp - fym) / (2.0 * h);
                const double j10 = (gxp - gxm) / (2.0 * h);
                const double j11 = (gyp - gym) / (2.0 * h);
                const double det = j00 * j11 - j01 * j10;
                if (std::abs(det) < 1e-14) break;
                const double stepX = -(j11 * f0 - j01 * g0) / det;
                const double stepY = -(-j10 * f0 + j00 * g0) / det;
                x += stepX;
                y += stepY;
                if (x < options.xMin - dx || x > options.xMax + dx ||
                    y < options.yMin - dy || y > options.yMax + dy) {
                    resid = std::numeric_limits<double>::infinity();
                    break;
                }
            }
            if (resid >= options.newtonTol * 100.0) continue;
            if (x < options.xMin - 1e-6 || x > options.xMax + 1e-6 ||
                y < options.yMin - 1e-6 || y > options.yMax + 1e-6) continue;

            bool duplicate = false;
            for (const auto& existing : res.fixedPoints) {
                if (std::hypot(existing.x - x, existing.y - y) < options.mergeTol) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;

            const auto [fxp, gxp] = rhs(x + h, y);
            const auto [fxm, gxm] = rhs(x - h, y);
            const auto [fyp, gyp] = rhs(x, y + h);
            const auto [fym, gym] = rhs(x, y - h);
            const double j00 = (fxp - fxm) / (2.0 * h);
            const double j01 = (fyp - fym) / (2.0 * h);
            const double j10 = (gxp - gxm) / (2.0 * h);
            const double j11 = (gyp - gym) / (2.0 * h);
            const double tr = j00 + j11;
            const double det = j00 * j11 - j01 * j10;
            const double disc = tr * tr - 4.0 * det;

            FixedPoint2D fp;
            fp.x = x;
            fp.y = y;
            fp.residual = resid;
            fp.trace = tr;
            fp.det = det;
            if (det < 0.0) {
                fp.stability = "saddle";
            } else if (disc < 0.0) {
                if (std::abs(tr) < 1e-7) fp.stability = "center";
                else fp.stability = (tr < 0.0) ? "stable_spiral" : "unstable_spiral";
            } else {
                fp.stability = (tr < 0.0) ? "stable_node" : "unstable_node";
            }
            res.fixedPoints.push_back(std::move(fp));
        }
    }

    return res;
}

std::string NullclineResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"xName\": \"" << io::escapeJsonString(xName) << "\",\n"
        << "  \"yName\": \"" << io::escapeJsonString(yName) << "\",\n"
        << "  \"xNullclineSegments\": " << xNullcline.size() << ",\n"
        << "  \"yNullclineSegments\": " << yNullcline.size() << ",\n"
        << "  \"fixedPoints\": [\n";
    for (std::size_t i = 0; i < fixedPoints.size(); ++i) {
        const auto& fp = fixedPoints[i];
        oss << "    {\"x\": " << io::formatJsonDouble(fp.x)
            << ", \"y\": " << io::formatJsonDouble(fp.y)
            << ", \"stability\": \"" << io::escapeJsonString(fp.stability) << "\""
            << ", \"trace\": " << io::formatJsonDouble(fp.trace)
            << ", \"det\": " << io::formatJsonDouble(fp.det) << "}";
        if (i + 1 < fixedPoints.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n}\n";
    return oss.str();
}

BifurcationAttributionResult BifurcationAnalyzer::attributeBifurcation(
    const ast::Model& model,
    const engine::GeneratedNetwork& network,
    const std::vector<double>& state,
    double perturbation,
    double jacobianStep) {
    BifurcationAttributionResult res;
    const std::size_t nS = network.species.size();
    const std::size_t nR = network.reactions.size();
    if (nS == 0 || nR == 0 || state.size() != nS) return res;

    engine::OdeIntegrator integ(model, network);
    const auto& compiledRxns = integ.getCompiledReactions();
    const auto& rxnAll = network.reactions.all();

    // Group reaction indices by origin rule name
    std::map<std::string, std::vector<std::size_t>> ruleToRxns;
    for (std::size_t r = 0; r < nR; ++r) {
        const std::string rname = !rxnAll[r].getOriginRuleName().empty()
            ? rxnAll[r].getOriginRuleName()
            : ("rule_" + std::to_string(r));
        ruleToRxns[rname].push_back(r);
    }

    auto evalMaxRealEig = [&](const std::vector<double>& rxnScales) -> double {
        auto rhsFn = [&](const std::vector<double>& y, std::vector<double>& dydt) {
            dydt.assign(nS, 0.0);
            std::vector<double> baseDydt(nS, 0.0);
            integ.derivs(0.0, y.data(), baseDydt.data());
            // Apply per-reaction scaling delta using mass-action rates when scales != 1
            bool allOnes = true;
            for (double s : rxnScales) {
                if (s != 1.0) { allOnes = false; break; }
            }
            if (allOnes) {
                dydt = std::move(baseDydt);
                return;
            }
            dydt = baseDydt;
            const auto coeffs = integ.evaluateRateCoefficients(0.0, y.data());
            for (std::size_t r = 0; r < nR; ++r) {
                if (rxnScales[r] == 1.0) continue;
                const auto& cr = compiledRxns[r];
                double rate = (r < coeffs.size()) ? coeffs[r] : 0.0;
                for (const std::size_t ri : cr.reactantIndices) {
                    if (ri < nS) rate *= y[ri];
                }
                const double delta = (rxnScales[r] - 1.0) * rate;
                for (const std::size_t ri : cr.reactantIndices) {
                    if (ri < nS) dydt[ri] -= delta;
                }
                for (const std::size_t pi : cr.productIndices) {
                    if (pi < nS) dydt[pi] += delta;
                }
            }
        };
        const DenseMatrix J = finiteDiffJacobian(rhsFn, state, jacobianStep);
        const auto eigs = DenseLinAlg::francisQrEigen(J);
        double maxRe = -std::numeric_limits<double>::infinity();
        for (const auto& lam : eigs) {
            if (std::isfinite(lam.real())) maxRe = std::max(maxRe, lam.real());
        }
        return std::isfinite(maxRe) ? maxRe : 0.0;
    };

    std::vector<double> ones(nR, 1.0);
    res.baselineMaxRealEigenvalue = evalMaxRealEig(ones);

    double totalAbsSens = 0.0;
    for (const auto& [rname, rxnIdxs] : ruleToRxns) {
        std::vector<double> plus = ones;
        std::vector<double> minus = ones;
        for (const std::size_t r : rxnIdxs) {
            plus[r] = 1.0 + perturbation;
            minus[r] = 1.0 - perturbation;
        }
        const double sens = (evalMaxRealEig(plus) - evalMaxRealEig(minus)) / (2.0 * perturbation);
        RuleAttributionEntry entry;
        entry.ruleName = rname;
        entry.reactionCount = rxnIdxs.size();
        entry.eigenvalueSensitivity = sens;
        totalAbsSens += std::abs(sens);
        res.ruleContributions.push_back(std::move(entry));
    }

    if (totalAbsSens > 0.0) {
        for (auto& e : res.ruleContributions) {
            e.normalizedContribution = std::abs(e.eigenvalueSensitivity) / totalAbsSens;
        }
    }
    std::sort(res.ruleContributions.begin(), res.ruleContributions.end(),
              [](const RuleAttributionEntry& a, const RuleAttributionEntry& b) {
                  return std::abs(a.eigenvalueSensitivity) > std::abs(b.eigenvalueSensitivity);
              });
    return res;
}

std::string BifurcationAttributionResult::toJSON() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"baselineMaxRealEigenvalue\": " << io::formatJsonDouble(baselineMaxRealEigenvalue) << ",\n"
        << "  \"ruleContributions\": [\n";
    for (std::size_t i = 0; i < ruleContributions.size(); ++i) {
        const auto& e = ruleContributions[i];
        oss << "    {\"ruleName\": \"" << io::escapeJsonString(e.ruleName) << "\""
            << ", \"reactionCount\": " << e.reactionCount
            << ", \"eigenvalueSensitivity\": " << io::formatJsonDouble(e.eigenvalueSensitivity)
            << ", \"normalizedContribution\": " << io::formatJsonDouble(e.normalizedContribution) << "}";
        if (i + 1 < ruleContributions.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n}\n";
    return oss.str();
}

} // namespace bng::analysis
