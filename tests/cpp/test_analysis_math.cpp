#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <sstream>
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

TEST_CASE("Block forward propagates nonlinear and zero-rate gradients beyond the dense limit",
          "[analysis][math][fim][block_forward]") {
    // 16 disjoint A_i+B_i -> 0 pairs. With equal starts each A_i(t) is
    // A_i(t) = C/(1+k_i*c*t), C=c * V * Npq, k_i in M^-1*s^-1.
    // 32 species * (1+17 parameters) = 576.
    constexpr int pairs = 16;
    constexpr double volumeL = 2.0;
    constexpr double numberPerMol = 1000.0;
    constexpr double concentration = 0.003;
    constexpr double conversion = volumeL * numberPerMol;
    constexpr double initialCount = conversion * concentration;
    std::ostringstream params, types, seeds, obs, rules;
    FimOptions opts;
    opts.parameterNames = {"c"};
    std::vector<double> rates;
    for (int i = 0; i < pairs; ++i) {
        auto id = std::to_string(i);
        rates.push_back(conversion * (i == pairs-1 ? 1000.0 : i * 0.02));
        params << "k" << i << " " << rates.back() << " [M^-1*s^-1]\n";
        types << "A" << i << "()\nB" << i << "()\n";
        seeds << "A" << i << "()@cell c [M]\nB" << i << "()@cell c [M]\n";
        obs << "Molecules X" << i << " A" << i << "()\n";
        // Ordinary compartmental mass action converts k_i to count-space
        // k_i/(Npq*V), so the concentration derivative includes that factor.
        rules << "A" << i << "()@cell + B" << i << "()@cell -> 0 k" << i << "\n";
        opts.parameterNames.push_back("k" + id);
    }
    const auto source = std::string(R"(setOption("NumberPerQuantityUnit",1000.0)
begin model
begin units
  substanceUnits = molecule
  volumeUnits = L
  timeUnits = s
end units
begin parameters
  c 0.003 [M]
)") + params.str() + "end parameters\nbegin compartments\ncell 3 2 [L]\nend compartments\n"
        "begin molecule types\n" + types.str() + "end molecule types\nbegin seed species\n" +
        seeds.str() + "end seed species\nbegin observables\n" + obs.str() +
        "end observables\nbegin reaction rules\n" + rules.str() + "end reaction rules\nend model\n";
    auto model = bng::parser::parseModel(source);
    REQUIRE(model);
    const auto net = bng::engine::NetworkGenerator(*model).generateNative();
    REQUIRE(net.species.size() == 2*pairs);
    REQUIRE(net.species.get(0).getAmount() == Approx(initialCount));
    REQUIRE(net.reactions.size() == pairs);
    opts.odeOptions.sampleTimes = {0.0, 0.003, 0.2, 1.0};
    opts.odeOptions.rtol = 1e-11;
    opts.odeOptions.atol = 1e-13;
    const auto fim = FimAnalyzer::analyze(*model, net, opts);
    REQUIRE(fim.sensitivityMode == "block_forward");
    CHECK(fim.parameterDerivativeMethod == "central_difference_coefficients_and_seeds");
    REQUIRE(fim.jacobian.rows == opts.odeOptions.sampleTimes.size() * pairs);
    REQUIRE(fim.jacobian.cols == pairs + 1);
    for (std::size_t q = 0; q < opts.odeOptions.sampleTimes.size(); ++q) {
        const auto t = opts.odeOptions.sampleTimes[q];
        for (int i = 0; i < pairs; ++i) {
            const auto row = q * pairs + i;
            const double denom = 1.0 + concentration * rates[i] * t;
            CAPTURE(t, i);
            CHECK(fim.jacobian(row, 0) == Approx(conversion / (denom*denom)).epsilon(2e-6).margin(1e-9));
            for (int j = 0; j < pairs; ++j) {
                // Sensitivity with respect to physical k_j, not the
                // count-space coefficient. Scale the test margin with 1/(Npq*V).
                const double expected = i == j ? -conversion * concentration * concentration * t / (denom*denom) : 0.0;
                CHECK(fim.jacobian(row, 1+j) == Approx(expected).epsilon(2e-6).margin(2e-9 / conversion));
            }
        }
    }
    CHECK(model->getParameters().evaluate("c") == Approx(concentration));
    CHECK(model->getParameters().get("k0").getUnitName() == "M^-1*s^-1");
    CHECK(net.species.get(0).getAmount() == Approx(initialCount));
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
