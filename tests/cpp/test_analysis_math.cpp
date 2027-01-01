#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <stdexcept>

#include "analysis/FimAnalyzer.hpp"
#include "analysis/FirstPassageTime.hpp"
#include "analysis/FluxAnalyzer.hpp"
#include "analysis/LnaAnalyzer.hpp"
#include "analysis/NcaAnalyzer.hpp"
#include "parser/BNGAstVisitor.hpp"

using Catch::Approx;
using namespace bng::analysis;

TEST_CASE("Schur vectors reconstruct a dense drift and its stationary covariance",
          "[analysis][math][linalg]") {
    DenseMatrix a(3, 3);
    a.data = {-5, 1, 2, 1, -4, 1, 2, 1, -6};
    const auto schur = DenseLinAlg::francisQrSchur(a);
    const auto reconstructed = schur.U.matmul(schur.T).matmul(schur.U.transpose());
    const auto gram = schur.U.transpose().matmul(schur.U);
    // A is symmetric negative definite. Q = -2 A gives Sigma = I exactly.
    DenseMatrix q = a;
    for (double& v : q.data) v *= -2;
    const auto covariance = DenseLinAlg::solveLyapunov(a, q);
    const auto identity = DenseMatrix::identity(3);
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        CHECK(reconstructed.data[i] == Approx(a.data[i]).margin(1e-12));
        CHECK(gram.data[i] == Approx(identity.data[i]).margin(1e-12));
        CHECK(covariance.data[i] == Approx(identity.data[i]).margin(1e-12));
    }
    CHECK_THROWS_AS(DenseLinAlg::francisQrSchur(a, 0), std::runtime_error);
    CHECK_THROWS_AS(DenseLinAlg::jacobiEigen(a, 0), std::runtime_error);
}

TEST_CASE("Uniform rescaling preserves linear solves, singular vectors and information rank",
          "[analysis][math][linalg][fim]") {
    for (const double scale : {1e-18, 1.0, 1e90}) {
        CAPTURE(scale);
        DenseMatrix a(2, 2);
        a.data = {2 * scale, scale, scale, 2 * scale};
        const auto svd = DenseLinAlg::svd(a);
        CHECK(svd.rank == 2);
        CHECK(svd.singularValues[0] / scale == Approx(3));
        CHECK(svd.singularValues[1] / scale == Approx(1));
        const auto eig = DenseLinAlg::jacobiEigen(a);
        CHECK(eig.eigenvalues[0] / scale == Approx(3));
        CHECK(eig.eigenvalues[1] / scale == Approx(1));
        const auto fim = FimAnalyzer::analyzeJacobian(a, {"a", "b"});
        CHECK(fim.rank == 2);
        CHECK(fim.conditionNumber == Approx(9));
        CHECK(fim.nullspaceVectors.empty());
        DenseMatrix q, r, inv;
        DenseLinAlg::qrDecomposition(a, q, r);
        CHECK(r(1, 0) / scale == Approx(0).margin(1e-14));
        CHECK(DenseLinAlg::invertMatrix(a, inv));
        CHECK(inv(0, 0) * scale == Approx(2.0 / 3));
        std::vector<double> x;
        if (DenseLinAlg::trySolveLU(a, {scale, -scale}, x)) {
            CHECK(x[0] == Approx(1));
            CHECK(x[1] == Approx(-1));
        } else {
            FAIL_CHECK("Nonsingular linear system rejected");
        }
    }
}

TEST_CASE("Log-down concentration moments integrate exponential decay even near a plateau",
          "[analysis][math][nca]") {
    NcaOptions opts;
    opts.linearUpLogDown = true;
    opts.intervalTau = 1e-14;
    const auto res = NcaAnalyzer::analyze({0, 1, 3}, {1, std::exp(-1.), std::exp(-3.)}, opts);
    CHECK(res.auc0Inf == Approx(1));
    CHECK(res.aumc0Last == Approx(1 - 4 * std::exp(-3.)));
    CHECK(res.aumc0Inf == Approx(1));
    CHECK(res.mrt == Approx(1));
    CHECK(res.accumulationRatio == Approx(1e14));
    const auto flat = NcaAnalyzer::analyze({0, 1}, {1, std::nextafter(1., 0.)}, opts);
    CHECK(flat.auc0Last == Approx(1));
    CHECK(flat.aumc0Last == Approx(0.5));
    const auto rebound = NcaAnalyzer::analyze({0, 1, 2}, {2, 1, 3}, opts);
    CHECK(rebound.auc0Last == Approx(1 / std::log(2.) + 2));
    CHECK_THROWS_AS(NcaAnalyzer::analyze({0, 1}, {-2, -1}), std::runtime_error);
    CHECK_THROWS_AS(NcaAnalyzer::analyze({0, 1}, {1, std::numeric_limits<double>::quiet_NaN()}), std::runtime_error);
}

TEST_CASE("Time-course LNA follows a linear immigration ramp through every RK stage",
          "[analysis][math][lna]") {
    auto model = bng::parser::parseModel(R"(
begin model
begin parameters
  k 1
  birth time + 1
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 0
end seed species
begin reaction rules
  0 -> A() birth
  A() -> 0 k
end reaction rules
end model
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    // m' = 1+t-m, V' = 1+t+m-2V with deterministic zero start: m = V = t.
    bng::engine::OdeResult path;
    path.timePoints = {0, 4};
    path.concentrations = {{0}, {4}};
    const auto res = LnaAnalyzer::analyzeTimeCourse(*model, net, path);
    CHECK(res.variances.back()[0] == Approx(4).margin(1e-7));
    path.timePoints.push_back(5);
    CHECK_THROWS_AS(LnaAnalyzer::analyzeTimeCourse(*model, net, path), std::runtime_error);
    CHECK_THROWS_AS(FluxAnalyzer::analyzeTrajectory(*model, net, path), std::runtime_error);
}

TEST_CASE("Sensitivity and fitting preserve merged initial amounts", "[analysis][math][fim]") {
    auto model = bng::parser::parseModel(R"(
begin model
begin parameters
  p 3
  k 1
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() p
  A() 2
end seed species
begin observables
  Molecules X A()
end observables
begin reaction rules
  A() -> 0 k
end reaction rules
end model
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    REQUIRE(net.species.get(0).getAmount() == Approx(5));
    FimOptions opts;
    opts.parameterNames = {"p"};
    opts.odeOptions.nSteps = 1;
    for (bool forward : {true, false}) {
        opts.useExactSensitivities = forward;
        const auto fim = FimAnalyzer::analyze(*model, net, opts);
        CHECK(fim.jacobian(0, 0) == Approx(1));
        CHECK(fim.jacobian(1, 0) == Approx(std::exp(-1.)).margin(1e-6));
    }
    DenseMatrix obs(2, 1);
    obs.data = {6, 6 * std::exp(-1.)};
    auto objective = ParameterEstimation::makeBnglSseObjective(*model, net, {"p"}, {"X"}, {0, 1}, obs);
    CHECK(objective({4}) < 1e-10);
    CHECK(model->getParameters().evaluate("p") == Approx(3));
    CHECK(net.species.get(0).getAmount() == Approx(5));
    SobolOptions sobol;
    sobol.baseSamples = 8;
    CHECK_THROWS_AS(ParameterEstimation::sobolAnalyzeBngl(
        *model, net, {"p"}, {2}, {4}, "typo", 1, sobol), std::runtime_error);
}

TEST_CASE("Absolute flux through a fixed zero source is independent of its population",
          "[analysis][math][fpt][fim]") {
    auto model = bng::parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","r1")
begin parameters
  k 2
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  $A() 0
  B() 0
end seed species
begin observables
  Molecules Product B()
end observables
begin reaction rules
  r1: A() -> B() k TotalRate
end reaction rules
end model
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    REQUIRE(net.reactions.size() == 1);
    FimOptions opts;
    opts.parameterNames = {"k"};
    opts.odeOptions.nSteps = 1;
    const auto fim = FimAnalyzer::analyze(*model, net, opts);
    CHECK(fim.jacobian(1, 0) == Approx(1));
    FirstPassageTimeOptions fpt;
    fpt.observableName = "Product";
    fpt.numTrajectories = 1;
    fpt.tMax = 10;
    fpt.seed = 123;
    ReactionInfoOptions ri;
    ri.seed = fpt.seed;
    ri.tEnd = fpt.tMax;
    // The first wait is Exp(2). At t = log(2)/2 the CDF is 1/2.
    // Hoeffding: P(|fraction - 0.5| >= 0.05) <= 2 exp(-20.48).
    auto exponential = fpt;
    exponential.tMax = std::log(2.) / 2;
    exponential.numTrajectories = 4096;
    const auto law = FirstPassageTime::analyze(*model, net, exponential);
    CHECK(std::abs(law.absorbedFraction - 0.5) < 0.05);
    CHECK(FirstPassageTime::analyzeReactionInformation(*model, net, ri).totalEvents > 0);
    fpt.comparison = "!=";
    CHECK_THROWS_AS(FirstPassageTime::analyze(*model, net, fpt), std::runtime_error);
    fpt.comparison = "<";
    fpt.threshold = 0;
    const auto never = FirstPassageTime::analyze(*model, net, fpt);
    CHECK(never.survivalProbabilities == std::vector<double>(fpt.survivalCurvePoints, 1.));
    fpt.maxEventsPerTrajectory = 1;
    ri.maxEvents = 1;
    CHECK_THROWS_AS(FirstPassageTime::analyze(*model, net, fpt), std::runtime_error);
    CHECK_THROWS_AS(FirstPassageTime::analyzeReactionInformation(*model, net, ri), std::runtime_error);
}

TEST_CASE("Unit-bearing seeds stay in molecule counts during parameter perturbations",
          "[analysis][math][fim]") {
    auto model = bng::parser::parseModel(R"(
setOption("NumberPerQuantityUnit",1000.0)
begin model
begin units
  substanceUnits = molecule
  volumeUnits = L
  timeUnits = s
end units
begin parameters
  p 3 [M]
  k 1 [1/s]
end parameters
begin compartments
  cell 3 2 [L]
end compartments
begin molecule types
  A()
end molecule types
begin seed species
  A()@cell p [M]
end seed species
begin observables
  Molecules X A()
end observables
begin reaction rules
  A()@cell -> 0 k
end reaction rules
end model
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    REQUIRE(net.species.get(0).getAmount() == Approx(6000));
    FimOptions opts;
    opts.parameterNames = {"p"};
    opts.odeOptions.nSteps = 1;
    const auto fim = FimAnalyzer::analyze(*model, net, opts);
    CHECK(fim.jacobian(0, 0) == Approx(2000));
}

TEST_CASE("Direct SSA analyses cannot freeze a clock or ignore a completion delay",
          "[analysis][math][fpt]") {
    for (const std::string rate : {"k delay=100", "clockRate"}) {
        CAPTURE(rate);
        auto model = bng::parser::parseModel(R"(
begin model
begin parameters
  k 1
  clockRate time + 1
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
begin observables
  Molecules X A()
end observables
begin reaction rules
  0 -> A() )" + rate + R"(
end reaction rules
end model
)");
        REQUIRE(model);
        const auto net = bng::engine::NetworkGenerator(*model).generateNative();
        FirstPassageTimeOptions opts;
        opts.threshold = 2;
        opts.numTrajectories = 1;
        CHECK_THROWS_AS(FirstPassageTime::analyze(*model, net, opts), std::runtime_error);
        CHECK_THROWS_AS(FirstPassageTime::analyzeReactionInformation(*model, net), std::runtime_error);
    }
}

TEST_CASE("Sobol indices are invariant to offset and output units", "[analysis][math][sobol]") {
    SobolOptions opts;
    opts.baseSamples = 64;
    opts.numBootstrap = 0;
    auto run = [&](double shift, double scale) {
        return ParameterEstimation::sobolAnalyze(
            [=](const std::vector<double>& x) { return shift + scale * x[0]; },
            {0}, {1}, {"x"}, opts);
    };
    const auto base = run(0, 1);
    const auto shifted = run(1e10, 1);
    const auto scaled = run(0, 1e-18);
    CHECK(shifted.outputVariance == Approx(base.outputVariance).epsilon(1e-5));
    CHECK(shifted.sT[0] == Approx(base.sT[0]).epsilon(1e-5));
    CHECK(scaled.s1[0] == Approx(1));
    CHECK(scaled.sT[0] == Approx(base.sT[0]));
}

TEST_CASE("A delayed source cannot be scored as an instantaneous zero flux",
          "[analysis][math][flux][lna]") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
begin reaction rules
  0 -> A() 1 delay=0.1
  A() -> 0 1
end reaction rules
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    bng::engine::OdeResult path;
    path.timePoints = {0, 1};
    path.concentrations = {{1}, {1}};
    CHECK_THROWS_AS(FluxAnalyzer::analyzeAtState(*model, net, 1, {1}), std::runtime_error);
    CHECK_THROWS_AS(FluxAnalyzer::analyzeTrajectory(*model, net, path), std::runtime_error);
    CHECK_THROWS_AS(LnaAnalyzer::analyzeAtState(*model, net, {1}), std::runtime_error);
    CHECK_THROWS_AS(LnaAnalyzer::analyzeTimeCourse(*model, net, path), std::runtime_error);
}

TEST_CASE("Zero regularization gives a finite Moore-Penrose inverse of singular information",
          "[analysis][math][fim]") {
    DenseMatrix j(1, 2);
    j.data = {1, 1};
    FimOptions opts;
    opts.regularization = 0;
    const auto fim = FimAnalyzer::analyzeJacobian(j, {"a", "b"}, {}, opts);
    CHECK(fim.rank == 1);
    for (double x : fim.covarianceMatrix.data) CHECK(x == Approx(0.25));
    CHECK(std::isinf(fim.regularizedConditionNumber));
    opts.regularization = -1;
    CHECK_THROWS_AS(FimAnalyzer::analyzeJacobian(j, {"a", "b"}, {}, opts), std::invalid_argument);
}

TEST_CASE("Direct SSA analyses reject unmodeled reset events", "[analysis][math][fpt]") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
begin observables
  Species X A()
end observables
begin reaction rules
  0 -> A() 1
end reaction rules
begin bng3_events version 1
    event "reset"
        trigger: X > 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: X = 0
    end event
end bng3_events
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    FirstPassageTimeOptions opts;
    opts.threshold = 2;
    CHECK_THROWS_AS(FirstPassageTime::analyze(*model, net, opts), std::runtime_error);
    CHECK_THROWS_AS(FirstPassageTime::analyzeReactionInformation(*model, net), std::runtime_error);
}

TEST_CASE("A slow birth-death process remains stable after a change of time units",
          "[analysis][math][lna]") {
    auto model = bng::parser::parseModel(R"(
begin parameters
  k 1e-13
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
begin reaction rules
  0 -> A() k
  A() -> 0 k
end reaction rules
)");
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    const auto result = LnaAnalyzer::analyzeAtState(*model, net, {1});
    CHECK(result.isStable);
    CHECK(result.variances[0] == Approx(1));
    LnaOptions opts;
    opts.volume = 0;
    CHECK_THROWS_AS(LnaAnalyzer::analyzeAtState(*model, net, {1}, 0, opts), std::invalid_argument);
}

TEST_CASE("Row units do not turn independent equations into a singular system",
          "[analysis][math][linalg]") {
    DenseMatrix a(2, 2);
    a.data = {1e18, 0, 0, 1};
    std::vector<double> x;
    CHECK(DenseLinAlg::trySolveLU(a, {1e18, 2}, x));
    CHECK(x == std::vector<double>{1, 2});
    DenseMatrix inv;
    CHECK(DenseLinAlg::invertMatrix(a, inv));
    CHECK(inv(1, 1) == Approx(1));
}

TEST_CASE("Blocked GEMM, LU, WY QR, Golub-Kahan SVD, tridiagonal eigen, Schur, Lyapunov and sparse RREF preserve algebraic invariants",
          "[analysis][math][linalg]") {
    auto nextRand = [](std::uint64_t& state) -> double {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        return -1.0 + 2.0 * (static_cast<double>(z >> 11) / 9007199254740992.0);
    };
    auto frobDiff = [](const DenseMatrix& x, const DenseMatrix& y) -> double {
        double s = 0.0;
        for (std::size_t i = 0; i < x.data.size(); ++i) {
            const double d = x.data[i] - y.data[i];
            s += d * d;
        }
        return std::sqrt(s);
    };
    auto frobNorm = [](const DenseMatrix& x) -> double {
        double s = 0.0;
        for (double v : x.data) s += v * v;
        return std::sqrt(s);
    };

    std::uint64_t rng = 424242ULL;

    // 1. Non-multiple-of-8 blocked matmul + tiled transpose
    {
        DenseMatrix A(37, 45), B(45, 53);
        for (double& v : A.data) v = nextRand(rng);
        for (double& v : B.data) v = nextRand(rng);
        const DenseMatrix C = A.matmul(B);
        DenseMatrix ref(37, 53, 0.0);
        for (std::size_t i = 0; i < 37; ++i)
            for (std::size_t k = 0; k < 45; ++k)
                for (std::size_t j = 0; j < 53; ++j)
                    ref(i, j) += A(i, k) * B(k, j);
        CHECK(frobDiff(C, ref) / frobNorm(ref) < 1e-13);
        CHECK(frobDiff(A.transpose().transpose(), A) == 0.0);
    }

    // 2. Blocked LU solve and inverse (n = 52 > kNB)
    {
        const std::size_t n = 52;
        DenseMatrix A(n, n, 0.0);
        std::vector<double> b(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double rowScale = (i % 2 == 0) ? 1e3 : 1e-3;
            for (std::size_t j = 0; j < n; ++j) A(i, j) = rowScale * nextRand(rng);
            A(i, i) += rowScale * 10.0;
            b[i] = rowScale * nextRand(rng);
        }
        std::vector<double> x;
        REQUIRE(DenseLinAlg::trySolveLU(A, b, x));
        const auto ax = A.matvec(x);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(ax[i] == Approx(b[i]).margin(1e-8 * std::max(1.0, std::abs(b[i]))));
        }
        DenseMatrix inv;
        REQUIRE(DenseLinAlg::invertMatrix(A, inv));
        const auto I = DenseMatrix::identity(n);
        const double condScale = frobNorm(A) * frobNorm(inv);
        CHECK(frobDiff(A.matmul(inv), I) / condScale < 1e-14);
        CHECK(frobDiff(inv.matmul(A), I) / condScale < 1e-14);
        // Also check absolute residual on well-scaled 52x52 matrix
        DenseMatrix Awell(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) Awell(i, j) = nextRand(rng);
            Awell(i, i) += 10.0;
        }
        DenseMatrix invWell;
        REQUIRE(DenseLinAlg::invertMatrix(Awell, invWell));
        CHECK(frobDiff(Awell.matmul(invWell), I) < 1e-12);
        CHECK(frobDiff(invWell.matmul(Awell), I) < 1e-12);
    }

    // 3. Compact WY Block Householder QR (m = 68, n = 35)
    {
        DenseMatrix A(68, 35);
        for (double& v : A.data) v = nextRand(rng);
        DenseMatrix Q, R;
        DenseLinAlg::qrDecomposition(A, Q, R);
        CHECK(frobDiff(Q.matmul(R), A) / frobNorm(A) < 1e-12);
        CHECK(frobDiff(Q.transpose().matmul(Q), DenseMatrix::identity(68)) < 1e-12);
        for (std::size_t i = 0; i < 68; ++i)
            for (std::size_t j = 0; j < std::min(i, std::size_t(35)); ++j)
                CHECK(std::abs(R(i, j)) < 1e-12);
    }

    // 4. Chan R-SVD (tall 72x20, wide 18x54) and Golub-Kahan rank-deficient square SVD (40x40, rank 28)
    {
        for (const auto [m, n] : std::vector<std::pair<std::size_t, std::size_t>>{{72, 20}, {18, 54}}) {
            DenseMatrix A(m, n);
            for (double& v : A.data) v = nextRand(rng);
            const auto sv = DenseLinAlg::svd(A);
            DenseMatrix S(m, n, 0.0);
            for (std::size_t i = 0; i < std::min(m, n); ++i) S(i, i) = sv.singularValues[i];
            CHECK(frobDiff(sv.U.matmul(S).matmul(sv.V.transpose()), A) / frobNorm(A) < 1e-11);
            CHECK(frobDiff(sv.U.transpose().matmul(sv.U), DenseMatrix::identity(m)) < 1e-11);
            CHECK(frobDiff(sv.V.transpose().matmul(sv.V), DenseMatrix::identity(n)) < 1e-11);
        }
        DenseMatrix L(40, 28), R(28, 40);
        for (double& v : L.data) v = nextRand(rng);
        for (double& v : R.data) v = nextRand(rng);
        const DenseMatrix A = L.matmul(R);
        const auto sv = DenseLinAlg::svd(A);
        CHECK(sv.rank == 28);
        DenseMatrix S(40, 40, 0.0);
        for (std::size_t i = 0; i < 40; ++i) S(i, i) = sv.singularValues[i];
        CHECK(frobDiff(sv.U.matmul(S).matmul(sv.V.transpose()), A) / frobNorm(A) < 1e-11);
        CHECK(frobDiff(sv.U.transpose().matmul(sv.U), DenseMatrix::identity(40)) < 1e-11);
    }

    // 5. Tridiagonal Householder + Implicit QL symmetric eigensolver (n = 48)
    {
        const std::size_t n = 48;
        DenseMatrix B(n, n);
        for (double& v : B.data) v = nextRand(rng);
        const DenseMatrix Sym = B.transpose().matmul(B);
        const auto eg = DenseLinAlg::jacobiEigen(Sym);
        REQUIRE(eg.eigenvalues.size() == n);
        for (std::size_t i = 0; i + 1 < n; ++i) {
            CHECK(eg.eigenvalues[i] >= eg.eigenvalues[i + 1] - 1e-10);
        }
        DenseMatrix VL(n, n, 0.0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                VL(i, j) = eg.eigenvectors(i, j) * eg.eigenvalues[j];
        CHECK(frobDiff(Sym.matmul(eg.eigenvectors), VL) / frobNorm(Sym) < 1e-11);
        CHECK(frobDiff(eg.eigenvectors.transpose().matmul(eg.eigenvectors), DenseMatrix::identity(n)) < 1e-11);
    }

    // 6. Francis QR Schur, eigenvalue-only path, and inline Bartels-Stewart Lyapunov (n = 36)
    {
        const std::size_t n = 36;
        DenseMatrix A(n, n, 0.0);
        for (std::size_t i = 0; i < n;) {
            if (i + 1 < n && (i % 3 != 2)) {
                A(i, i) = -1.5 - 0.1 * static_cast<double>(i);
                A(i, i + 1) = 2.0 + 0.05 * static_cast<double>(i);
                A(i + 1, i) = -(2.0 + 0.05 * static_cast<double>(i));
                A(i + 1, i + 1) = -1.8 - 0.1 * static_cast<double>(i);
                i += 2;
            } else {
                A(i, i) = -2.0 - 0.15 * static_cast<double>(i);
                ++i;
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = i + 2; j < n; ++j)
                A(i, j) = 0.2 * nextRand(rng);
        // Similarity transform via orthogonal Q
        DenseMatrix Rnd(n, n), Qorth, Rtmp;
        for (double& v : Rnd.data) v = nextRand(rng);
        DenseLinAlg::qrDecomposition(Rnd, Qorth, Rtmp);
        const DenseMatrix Adrift = Qorth.matmul(A).matmul(Qorth.transpose());

        const auto sc = DenseLinAlg::francisQrSchur(Adrift);
        CHECK(frobDiff(sc.U.matmul(sc.T).matmul(sc.U.transpose()), Adrift) / frobNorm(Adrift) < 1e-11);
        CHECK(frobDiff(sc.U.transpose().matmul(sc.U), DenseMatrix::identity(n)) < 1e-11);

        const auto eigsOnly = DenseLinAlg::francisQrEigen(Adrift);
        REQUIRE(eigsOnly.size() == n);
        auto sortEv = [](std::vector<std::complex<double>> v) {
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                if (std::abs(a.real() - b.real()) > 1e-7) return a.real() > b.real();
                return a.imag() > b.imag();
            });
            return v;
        };
        const auto s1 = sortEv(sc.eigenvalues);
        const auto s2 = sortEv(eigsOnly);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(std::abs(s1[i] - s2[i]) < 1e-10);
        }

        const DenseMatrix Qdiff = Rnd.transpose().matmul(Rnd);
        const DenseMatrix Sigma = DenseLinAlg::solveLyapunov(Adrift, Qdiff);
        const DenseMatrix AX = Adrift.matmul(Sigma);
        const DenseMatrix XAT = Sigma.matmul(Adrift.transpose());
        double resSq = 0.0;
        for (std::size_t i = 0; i < n * n; ++i) {
            const double d = AX.data[i] + XAT.data[i] + Qdiff.data[i];
            resSq += d * d;
        }
        const double denom = 2.0 * frobNorm(Adrift) * frobNorm(Sigma) + frobNorm(Qdiff);
        CHECK(std::sqrt(resSq) / denom < 1e-11);
        CHECK(frobDiff(Sigma, Sigma.transpose()) == 0.0);
    }

    // 7. Two-phase sparse RREF, leftNullspace, and conservedSubspace on moiety-conserving stoichiometry
    {
        const std::size_t nPools = 8, nSpecies = 48, nRxns = 96;
        DenseMatrix N(nSpecies, nRxns, 0.0);
        std::vector<std::vector<int>> comp(nSpecies, std::vector<int>(nPools, 0));
        for (std::size_t p = 0; p < nPools; ++p) comp[p][p] = 1;
        for (std::size_t s = nPools; s < nSpecies; ++s) {
            comp[s][s % nPools] += 1;
            comp[s][(s * 3 + 1) % nPools] += 1;
        }
        for (std::size_t r = 0; r < nRxns; ++r) {
            const std::size_t s = nPools + (r % (nSpecies - nPools));
            for (std::size_t p = 0; p < nPools; ++p) {
                if (comp[s][p] > 0) N(p, r) -= static_cast<double>(comp[s][p]);
            }
            N(s, r) += 1.0;
        }
        const auto W = DenseLinAlg::leftNullspace(N);
        CHECK(W.rows == nPools);
        CHECK(DenseLinAlg::matrixRank(W) == nPools);
        CHECK(frobNorm(W.matmul(N)) < 1e-11);

        std::vector<bool> fixed(nSpecies, false);
        fixed[0] = true;
        fixed[10] = true;
        const auto cs = DenseLinAlg::conservedSubspace(N, fixed);
        CHECK(cs.fixedIndices.size() == 2);
        CHECK(cs.reducedDim + cs.dependentIndices.size() + cs.fixedIndices.size() == nSpecies);
        DenseMatrix Ndyn = N;
        for (std::size_t i = 0; i < nSpecies; ++i) {
            if (fixed[i]) {
                for (std::size_t r = 0; r < nRxns; ++r) Ndyn(i, r) = 0.0;
            }
        }
        CHECK(frobNorm(cs.conservationLaws.matmul(Ndyn)) < 1e-11);
    }
}
