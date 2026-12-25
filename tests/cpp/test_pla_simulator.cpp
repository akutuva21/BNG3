#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdint>
#include "../../cpp/engine/PlaSimulator.hpp"
#include "../../cpp/ast/Model.hpp"
#include "../../cpp/engine/NetworkGenerator.hpp"
#include "../../cpp/parser/ParseBngl.hpp"
// Include implementation to exercise evaluateRateString in anonymous namespace.
#include "../../cpp/engine/PlaSimulator.cpp"

using namespace bng::engine;
using namespace bng::ast;

TEST_CASE("PlaConfig parsing", "[PlaSimulator]") {
    SECTION("Default configuration") {
        PlaConfig config;
        REQUIRE(config.method == PlaConfig::Method::fEuler);
        REQUIRE(config.checkType == PlaConfig::CheckType::PreNeg);
        REQUIRE(config.basis == PlaConfig::Basis::SpeciesBased);
        REQUIRE_THAT(config.eps, Catch::Matchers::WithinAbs(0.03, 1e-6));
        REQUIRE_THAT(config.p, Catch::Matchers::WithinAbs(0.5, 1e-6));
        REQUIRE_THAT(config.q, Catch::Matchers::WithinAbs(1.5, 1e-6));
        REQUIRE_THAT(config.w, Catch::Matchers::WithinAbs(0.75, 1e-6));
        REQUIRE_THAT(config.fixedTau, Catch::Matchers::WithinAbs(0.0, 1e-6));
    }

    SECTION("Parsing simple format") {
        PlaConfig config = PlaConfig::parse("fEuler|pre-neg:sb|eps=0.05");
        REQUIRE(config.method == PlaConfig::Method::fEuler);
        REQUIRE(config.checkType == PlaConfig::CheckType::PreNeg);
        REQUIRE(config.basis == PlaConfig::Basis::SpeciesBased);
        REQUIRE_THAT(config.eps, Catch::Matchers::WithinAbs(0.05, 1e-6));
    }

    SECTION("Parsing all methods") {
        REQUIRE(PlaConfig::parse("fEuler||").method == PlaConfig::Method::fEuler);
        REQUIRE(PlaConfig::parse("midpt||").method == PlaConfig::Method::Midpoint);
        REQUIRE(PlaConfig::parse("rk4||").method == PlaConfig::Method::RK4);
    }

    SECTION("Parsing check types and basis") {
        auto c1 = PlaConfig::parse("|pre-neg:sb|");
        REQUIRE(c1.checkType == PlaConfig::CheckType::PreNeg);
        REQUIRE(c1.basis == PlaConfig::Basis::SpeciesBased);

        auto c2 = PlaConfig::parse("|post-eps:rb|");
        REQUIRE(c2.checkType == PlaConfig::CheckType::PostEps);
        REQUIRE(c2.basis == PlaConfig::Basis::ReactionBased);
    }

    SECTION("Parsing multiple parameters") {
        PlaConfig config = PlaConfig::parse("||eps=0.1,tau=1.5,p=0.8,q=2.0,w=0.5");
        REQUIRE_THAT(config.eps, Catch::Matchers::WithinAbs(0.1, 1e-6));
        REQUIRE_THAT(config.fixedTau, Catch::Matchers::WithinAbs(1.5, 1e-6));
        REQUIRE_THAT(config.p, Catch::Matchers::WithinAbs(0.8, 1e-6));
        REQUIRE_THAT(config.q, Catch::Matchers::WithinAbs(2.0, 1e-6));
        REQUIRE_THAT(config.w, Catch::Matchers::WithinAbs(0.5, 1e-6));
    }

    SECTION("Handling malformed inputs fails closed") {
        REQUIRE_THROWS(PlaConfig::parse("invalidMethod|pre-neg:sb|eps=0.05"));
        REQUIRE_THROWS(PlaConfig::parse("||eps=invalid,tau=malformed,p=2"));
    }
}

TEST_CASE("PlaSimulator initialization and simulation", "[PlaSimulator]") {
    Model model;
    GeneratedNetwork network;

    // Test that empty simulation completes successfully
    PlaSimulator simulator(model, network);

    OdeOptions opts;
    opts.tEnd = 1.0;
    opts.nSteps = 10;

    PlaConfig config;

    OdeResult result = simulator.simulate(opts, config);

    REQUIRE(result.timePoints.size() > 0);
    REQUIRE_THAT(result.timePoints.back(), Catch::Matchers::WithinAbs(1.0, 1e-6));
    REQUIRE(result.concentrations.size() == result.timePoints.size());
    REQUIRE(result.observables.size() == result.timePoints.size());
}

TEST_CASE("PlaSimulator rejects BNG3 events until event execution is implemented",
          "[PlaSimulator][Events]") {
    const auto model = bng::parser::parseModel(R"(
begin bng3_events version 1
  event "later"
    trigger: time >= 1
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
    assignment: A = 0
  end event
end bng3_events
)");
    REQUIRE(model != nullptr);
    bng::engine::GeneratedNetwork network;

    REQUIRE_THROWS_WITH(
        bng::engine::PlaSimulator(*model, network),
        Catch::Matchers::ContainsSubstring("BNG3 native event execution is not implemented"));
}

TEST_CASE("PLA fails closed on unsupported TotalRate source laws",
          "[PlaSimulator][TotalRate]") {
    const std::vector<std::string> sources = {
        R"(begin parameters
    k 1
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 2
    B() 0
end seed species
begin reaction rules
    r: A() + A() -> B() k TotalRate
end reaction rules
)",
        R"(setOption("BNG3AbsoluteFluxRules","r")
begin parameters
    k 1
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 2
    B() 0
end seed species
begin reaction rules
    r: A() + A() -> B() k TotalRate
end reaction rules
)",
    };

    for (const auto& source : sources) {
        const auto model = bng::parser::parseModel(source);
        REQUIRE(model != nullptr);
        NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        REQUIRE_THROWS_WITH(
            PlaSimulator(*model, network),
            Catch::Matchers::ContainsSubstring(
                "PLA does not support TotalRate or absolute-flux"));
    }
}

TEST_CASE("evaluateRateString error path", "[PlaSimulator]") {
    auto resolve = [](const std::string& s) {
        if (s == "valid_var") return 42.0;
        return 0.0;
    };

    REQUIRE_THAT(evaluateRateString("1.23", resolve), Catch::Matchers::WithinRel(1.23));
    REQUIRE_THAT(evaluateRateString("invalid_float", resolve), Catch::Matchers::WithinRel(0.0));
    REQUIRE_THAT(evaluateRateString("valid_var", resolve), Catch::Matchers::WithinRel(42.0));
    REQUIRE_THAT(evaluateRateString("1.23abc", resolve), Catch::Matchers::WithinRel(0.0));
}

TEST_CASE("PLA counts three identical reactants as distinct triples",
          "[PlaSimulator][RepeatedReactants]") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k 1
end parameters
begin molecule types
    A()
    D()
end molecule types
begin seed species
    A() 10
    D() 0
end seed species
begin observables
    Molecules Dtot D()
end observables
begin reaction rules
    A() + A() + A() -> D() k
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    PlaSimulator simulator(*model, network);

    OdeOptions options;
    options.method = "pla";
    options.tEnd = 0.01;
    options.nSteps = 1;
    const PlaConfig config = PlaConfig::parse(
        "||tau=0.0001,apx1=1000000,gg1=1000001");

    constexpr std::size_t trajectories = 2000;
    std::vector<double> eventCounts;
    eventCounts.reserve(trajectories);
    for (std::uint64_t seed = 1; seed <= trajectories; ++seed) {
        options.seed = static_cast<unsigned int>(seed);
        const auto result = simulator.simulate(options, config);
        REQUIRE(result.observables.size() == 2);
        REQUIRE(result.observables.back().size() == 1);
        eventCounts.push_back(result.observables.back()[0]);
    }

    double mean = 0.0;
    for (const double count : eventCounts) mean += count;
    mean /= static_cast<double>(eventCounts.size());
    double sumSquares = 0.0;
    for (const double count : eventCounts) {
        const double difference = count - mean;
        sumSquares += difference * difference;
    }
    const double standardError = std::sqrt(
        sumSquares / static_cast<double>(eventCounts.size() - 1) /
        static_cast<double>(eventCounts.size()));

    // Independent pure-death master equation for rates k * choose(n, 3),
    // with states 10, 7, 4, 1 and t=0.01. RK4 at 20,000 steps gives
    // E[D]=0.829896932543434. Multiplying by n^3/6 instead gives 1.060199,
    // outside this four-standard-error band.
    constexpr double discreteExpected = 0.829896932543434;
    constexpr double continuousExpected = 1.060199043093818;
    CHECK(std::abs(mean - discreteExpected) <= 4.0 * standardError);
    CHECK(std::abs(mean - continuousExpected) > 4.0 * standardError);
}

TEST_CASE("PLA computeTau avoids bound*bound overflow for huge populations", "[pla][math-audit-round6]") {
    // Reversible pair with equal huge populations (1e200) and rate k = 1e-100:
    //   a = {1e100, 1e100}, mu = 0, sigma2 = 2e100, bound = 0.1 * 1e200 = 1e199.
    // Previously (bound * bound) / sigma2 overflowed bound*bound to +inf, so
    // computeTau fell back to 1 / a0 = 5e-101 (forcing ExactStochastic on 1e200
    // molecules and crashing). With (bound / sqrt(sigma2))^2, tau = 5e297 is
    // finite, capped to tEnd = 1e100 (a*tau = 1e200 -> Deterministic), and
    // completes cleanly in one leap.
    auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1e-100
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 1e200
  B() 1e200
end seed species
begin observables
  Molecules A_obs A()
  Molecules B_obs B()
end observables
begin reaction rules
  A() <-> B() k, k
end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    PlaSimulator simulator(*model, network);

    OdeOptions options;
    options.method = "pla";
    options.tEnd = 1e100;
    options.nSteps = 1;
    options.seed = 42;
    const PlaConfig config = PlaConfig::parse("||eps=0.1");
    const auto result = simulator.simulate(options, config);
    REQUIRE(result.observables.size() == 2);
    const double finalA = result.observables.back()[0];
    const double finalB = result.observables.back()[1];
    CHECK(std::isfinite(finalA));
    CHECK(std::isfinite(finalB));
    CHECK(std::abs((finalA + finalB) - 2e200) <= 1e188);
}

TEST_CASE("PLA fails closed on drift/variance overflow and classifies overflowing a*tau as Deterministic", "[pla][math-audit-round6]") {
    SECTION("computeTau throws when c*c*a[r] overflows instead of returning tau=0 and marking inactive") {
        auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1e308
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules A_obs A()
end observables
begin reaction rules
  0 -> A() + A() k
end reaction rules
end model
)BNGL");
        REQUIRE(model != nullptr);
        NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        PlaSimulator simulator(*model, network);

        OdeOptions options;
        options.method = "pla";
        options.tEnd = 1.0;
        options.nSteps = 1;
        options.seed = 1;
        const PlaConfig config = PlaConfig::parse("||eps=0.1");
        CHECK_THROWS_AS(simulator.simulate(options, config), std::runtime_error);
    }

    SECTION("Fixed tau with overflowing a*tau fails closed in Euler firing instead of classifying as ExactStochastic") {
        auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1e200
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules A_obs A()
end observables
begin reaction rules
  0 -> A() k
end reaction rules
end model
)BNGL");
        REQUIRE(model != nullptr);
        NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        PlaSimulator simulator(*model, network);

        OdeOptions options;
        options.method = "pla";
        options.tEnd = 1e200;
        options.nSteps = 1;
        options.seed = 1;
        PlaConfig config = PlaConfig::parse("||eps=0.1");
        config.fixedTau = 1e200;
        CHECK_THROWS_AS(simulator.simulate(options, config), std::runtime_error);
    }
}

TEST_CASE("PLA fast exact samplers preserve distribution moments across regimes", "[PlaSimulator][Samplers]") {
    std::mt19937_64 rng(20261224ULL);
    PlaFastNormal norm;

    SECTION("Standard normal mean and variance") {
        constexpr int N = 40000;
        double sum = 0.0;
        double sumSq = 0.0;
        for (int i = 0; i < N; ++i) {
            const double z = norm(rng);
            REQUIRE(std::isfinite(z));
            sum += z;
            sumSq += z * z;
        }
        const double mean = sum / N;
        const double var = (sumSq - N * mean * mean) / (N - 1);
        CHECK(std::abs(mean) < 0.025);
        CHECK(std::abs(var - 1.0) < 0.035);
    }

    SECTION("Poisson inverse-CDF and Hormann PTRS mean and variance") {
        const double lambdas[] = {0.5, 4.0, 9.9, 10.0, 25.0, 250.0};
        constexpr int N = 30000;
        for (const double lam : lambdas) {
            double sum = 0.0;
            double sumSq = 0.0;
            for (int i = 0; i < N; ++i) {
                const double k = plaFastPoisson(lam, rng, norm);
                REQUIRE(k >= 0.0);
                REQUIRE(k == std::floor(k));
                sum += k;
                sumSq += k * k;
            }
            const double mean = sum / N;
            const double var = (sumSq - N * mean * mean) / (N - 1);
            const double seMean = std::sqrt(lam / N);
            CHECK(std::abs(mean - lam) <= 4.5 * seMean);
            CHECK(std::abs(var - lam) <= 0.06 * lam + 0.05);
        }
    }

    SECTION("Binomial small-mean inverse-CDF symmetry and moments") {
        const std::pair<double, double> cases[] = {{20.0, 0.25}, {20.0, 0.75}, {50.0, 0.1}, {50.0, 0.9}};
        constexpr int N = 25000;
        for (const auto& [n, p] : cases) {
            double sum = 0.0;
            double sumSq = 0.0;
            for (int i = 0; i < N; ++i) {
                const double k = plaFastBinomial(n, p, rng, norm);
                REQUIRE(k >= 0.0);
                REQUIRE(k <= n);
                REQUIRE(k == std::floor(k));
                sum += k;
                sumSq += k * k;
            }
            const double expMean = n * p;
            const double expVar = n * p * (1.0 - p);
            const double mean = sum / N;
            const double var = (sumSq - N * mean * mean) / (N - 1);
            CHECK(std::abs(mean - expMean) <= 4.5 * std::sqrt(expVar / N));
            CHECK(std::abs(var - expVar) <= 0.08 * expVar + 0.05);
        }
    }
}

TEST_CASE("PLA large-network lazy Anderson heap and incremental mu/sigma preserve mass and accuracy",
          "[PlaSimulator][LazyHeap]") {
    // 140-reaction reversible chain (>128 reactions -> activates useEsHeap) with
    // multiscale populations spanning ExactStochastic, Poisson, and Langevin.
    std::ostringstream ss;
    ss << "begin model\nbegin parameters\n  kf 2.0\n  kr 1.0\n  ks 0.02\nend parameters\n"
       << "begin molecule types\n";
    for (int i = 0; i < 71; ++i) ss << "  M" << i << "()\n";
    ss << "end molecule types\nbegin seed species\n";
    for (int i = 0; i < 20; ++i) ss << "  M" << i << "() 1000\n";
    for (int i = 20; i < 71; ++i) ss << "  M" << i << "() 5\n";
    ss << "end seed species\nbegin observables\n"
       << "  Molecules Fast0 M0()\n  Molecules Slow70 M70()\nend observables\n"
       << "begin reaction rules\n";
    for (int i = 0; i < 19; ++i) {
        ss << "  M" << i << "() <-> M" << (i + 1) << "() kf, kr\n";
    }
    for (int i = 20; i < 70; ++i) {
        ss << "  M" << i << "() <-> M" << (i + 1) << "() ks, ks\n";
    }
    ss << "end reaction rules\nend model\n";

    auto model = bng::parser::parseModel(ss.str());
    REQUIRE(model != nullptr);
    NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    REQUIRE(network.reactions.size() == 138);

    PlaSimulator simulator(*model, network);
    OdeOptions opts;
    opts.method = "pla";
    opts.tEnd = 1.0;
    opts.nSteps = 10;
    opts.seed = 42;
    const PlaConfig cfg = PlaConfig::parse("fEuler|post-eps:sb|eps=0.03");
    const auto res = simulator.simulate(opts, cfg);
    REQUIRE(res.concentrations.size() == 11);

    // Exact mass conservation in both fast and slow closed subnetworks.
    for (const auto& conc : res.concentrations) {
        double fastSum = 0.0;
        double slowSum = 0.0;
        for (int i = 0; i < 20; ++i) {
            REQUIRE(conc[i] >= 0.0);
            fastSum += conc[i];
        }
        for (int i = 20; i < 71; ++i) {
            REQUIRE(conc[i] >= 0.0);
            slowSum += conc[i];
        }
        CHECK_THAT(fastSum, Catch::Matchers::WithinAbs(20000.0, 1e-6));
        CHECK_THAT(slowSum, Catch::Matchers::WithinAbs(255.0, 1e-6));
    }

    // Reproducibility with same seed
    const auto res2 = simulator.simulate(opts, cfg);
    CHECK(res.concentrations == res2.concentrations);
}

TEST_CASE("PLA compiled functional VM matches analytical nonlinear steady state",
          "[PlaSimulator][FunctionalVm]") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  vmax 200.0
  Km 50.0
  kdeg 1.0
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 50
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  prod_rate() = vmax * Atot / (Km + Atot)
end functions
begin reaction rules
  0 -> A() prod_rate()
  A() -> 0 kdeg
end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    PlaSimulator simulator(*model, network);

    // Steady state: vmax * A / (Km + A) = kdeg * A => A* = vmax/kdeg - Km = 150.
    OdeOptions opts;
    opts.method = "pla";
    opts.tEnd = 15.0;
    opts.nSteps = 10;
    const PlaConfig cfg = PlaConfig::parse("fEuler|pre-neg:sb|eps=0.03");
    double sum = 0.0;
    constexpr int nRuns = 30;
    for (int s = 1; s <= nRuns; ++s) {
        opts.seed = static_cast<unsigned int>(700 + s);
        const auto res = simulator.simulate(opts, cfg);
        sum += res.observables.back()[0];
    }
    const double meanA = sum / nRuns;
    CHECK(meanA > 135.0);
    CHECK(meanA < 165.0);
}
