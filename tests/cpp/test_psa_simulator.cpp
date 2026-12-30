#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstddef>
#include <cstdint>
#include <cmath>

#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "engine/PsaSimulator.hpp"
#include "engine/SsaSimulator.hpp"
#include "parser/ParseBngl.hpp"

TEST_CASE("PSA reaction selection samples competing channels by propensity",
          "[PsaSimulator][issue-265]") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k1 1
    k2 1
end parameters
begin molecule types
    A()
    B()
    C()
end molecule types
begin seed species
    A() 1
    B() 0
    C() 0
end seed species
begin reaction rules
    A() -> B() k1
    A() -> C() k2
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);

    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    bng::engine::PsaSimulator simulator(*model, network);

    bng::engine::OdeOptions options;
    options.method = "psa";
    options.tEnd = 2.0;
    options.nSteps = 1;

    std::size_t toB = 0;
    std::size_t toC = 0;
    for (std::uint64_t seed = 1; seed <= 600; ++seed) {
        options.seed = seed;
        const auto result = simulator.simulate(options, 0.0);
        REQUIRE_FALSE(result.concentrations.empty());
        const auto& finalState = result.concentrations.back();
        REQUIRE(finalState.size() == 3);
        toB += finalState[1] == 1.0;
        toC += finalState[2] == 1.0;
    }

    const auto fired = toB + toC;
    REQUIRE(fired > 450);
    CHECK(static_cast<double>(toB) > 0.42 * static_cast<double>(fired));
    CHECK(static_cast<double>(toB) < 0.58 * static_cast<double>(fired));
}

TEST_CASE("PsaSimulator rejects BNG3 events until event execution is implemented",
          "[PsaSimulator][Events]") {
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
        bng::engine::PsaSimulator(*model, network),
        Catch::Matchers::ContainsSubstring("BNG3 native event execution is not implemented"));
}

TEST_CASE("PSA applies the shared TotalRate modifier semantics",
          "[PsaSimulator][TotalRate]") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k 1000
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 0
    B() 100
end seed species
begin reaction rules
    B() -> A() k TotalRate
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);

    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    bng::engine::PsaSimulator simulator(*model, network);
    bng::engine::OdeOptions options;
    options.method = "psa";
    options.tEnd = 0.001;
    options.nSteps = 1;

    std::size_t consumed = 0;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
        options.seed = seed;
        const auto result = simulator.simulate(options, 0.0);
        REQUIRE_FALSE(result.concentrations.empty());
        consumed += static_cast<std::size_t>(100.0 - result.concentrations.back()[1]);
    }

    // BNG2 finite-network TotalRate multiplies by each available B count and
    // omits only the symmetry factor.  Here the expected consumed population
    // is 100 * (1 - exp(-1000 * 0.001)) per trajectory.
    CHECK(consumed == Catch::Approx(
        100.0 * (1.0 - std::exp(-1.0)) * 64.0).margin(500.0));
}

TEST_CASE("PSA preserves repeated-reactant TotalRate factors by source law",
          "[PsaSimulator][TotalRate][AbsoluteFlux]") {
    const auto eventFraction = [](const std::string& source) {
        const auto model = bng::parser::parseModel(source);
        REQUIRE(model != nullptr);
        bng::engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        bng::engine::PsaSimulator simulator(*model, network);
        bng::engine::OdeOptions options;
        options.method = "psa";
        options.tEnd = 0.1;
        options.nSteps = 1;

        constexpr std::size_t trajectories = 4096;
        std::size_t fired = 0;
        for (std::uint64_t seed = 1; seed <= trajectories; ++seed) {
            options.seed = seed;
            const auto result = simulator.simulate(options, 0.0);
            REQUIRE(result.observables.size() == 2);
            REQUIRE(result.observables.back().size() == 1);
            fired += static_cast<std::size_t>(result.observables.back()[0]);
        }
        return static_cast<double>(fired) / trajectories;
    };

    const std::string authored = R"BNGL(
begin parameters
    k 1
end parameters
begin molecule types
    A()
    D()
end molecule types
begin seed species
    A() 2
    D() 0
end seed species
begin observables
    Molecules Dtot D()
end observables
begin reaction rules
    A() + A() -> D() k TotalRate
end reaction rules
)BNGL";
    const std::string absolute = R"BNGL(
setOption("BNG3AbsoluteFluxRules","r")
begin parameters
    k 1
end parameters
begin molecule types
    A()
    D()
end molecule types
begin seed species
    A() 2
    D() 0
end seed species
begin observables
    Molecules Dtot D()
end observables
begin reaction rules
    r: A() + A() -> D() k TotalRate
end reaction rules
)BNGL";

    CHECK(eventFraction(authored) == Catch::Approx(1.0 - std::exp(-0.2)).margin(0.025));
    CHECK(eventFraction(absolute) == Catch::Approx(1.0 - std::exp(-0.1)).margin(0.018));
}

TEST_CASE("PSA rejects dynamic absolute-flux rate laws",
          "[PsaSimulator][AbsoluteFlux]") {
    for (const auto* dynamicRate : {"k*time", "k*Atot"}) {
    const auto model = bng::parser::parseModel(std::string(R"BNGL(
setOption("BNG3AbsoluteFluxRules","r")
begin parameters
    k 1
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 0
end seed species
begin observables
    Molecules Atot A()
end observables
begin reaction rules
    r: A() -> B() )BNGL") + dynamicRate + R"BNGL( TotalRate
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();

    REQUIRE_THROWS_WITH(
        bng::engine::PsaSimulator(*model, network),
        Catch::Matchers::ContainsSubstring(
            "PSA does not support state/time-dependent absolute-flux rate laws"));
    }
}

TEST_CASE("PSA does not resolve an exact reverse-shaped rule as a marker",
          "[PsaSimulator][TotalRate]") {
    auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k 1000
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 0
    B() 100
end seed species
begin reaction rules
    foo: A() -> B() k TotalRate
    _reverse__foo: B() -> A() k
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 2);
    model->getReactionRules()[0].setRuleName("foo");
    model->getReactionRules()[1].setRuleName("_reverse__foo");

    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    REQUIRE(network.reactions.size() == 2);
    CHECK(network.reactions.all()[1].getOriginRuleName() == "_reverse__foo");

    bng::engine::PsaSimulator simulator(*model, network);
    bng::engine::OdeOptions options;
    options.method = "psa";
    options.tEnd = 0.001;
    options.nSteps = 1;

    std::size_t consumed = 0;
    for (std::uint64_t seed = 1; seed <= 64; ++seed) {
        options.seed = seed;
        const auto result = simulator.simulate(options, 0.0);
        REQUIRE_FALSE(result.concentrations.empty());
        consumed += static_cast<std::size_t>(
            100.0 - result.concentrations.back()[1]);
    }

    // The exact rule named ``_reverse__foo`` is ordinary, so PSA must use
    // mass action (about 100 firings per trajectory), not inherit foo's
    // TotalRate capability from the marker-shaped prefix.
    CHECK(consumed > 4 * 64);
}

TEST_CASE("PSA absolute flux from a constant zero-count source fires",
          "[PsaSimulator][AbsoluteFlux]") {
    // SBML zero-order immigration lowered by the Atomizer: the constant
    // source is never consumed, so its count of 0 must not block the flux.
    const auto model = bng::parser::parseModel(R"BNGL(
setOption("BNG3AbsoluteFluxRules","Immigration")
begin parameters
    Alpha 10
end parameters
begin molecule types
    X()
    Source()
end molecule types
begin seed species
    X() 0
    $Source() 0
end seed species
begin observables
    Molecules Xtot X()
end observables
begin reaction rules
    Immigration: Source() -> X() Alpha TotalRate
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    bng::engine::PsaSimulator simulator(*model, network);
    bng::engine::OdeOptions options;
    options.method = "psa";
    options.tEnd = 1.0;
    options.nSteps = 1;

    constexpr std::size_t trajectories = 1024;
    double total = 0.0;
    for (std::uint64_t seed = 1; seed <= trajectories; ++seed) {
        options.seed = seed;
        const auto result = simulator.simulate(options, 0.0);
        REQUIRE(result.observables.size() == 2);
        total += result.observables.back()[0];
    }
    // X(1) is Poisson with mean Alpha * 1 = 10; the ensemble mean has
    // standard error sqrt(10 / 1024) ~ 0.1.
    CHECK(total / trajectories == Catch::Approx(10.0).margin(0.5));
}

TEST_CASE("PsaSimulator scales zeroth-order reactions by their product populations",
          "[PsaSimulator][issue-358]") {
    // Regression for RuleWorld/bionetgen #358: 0 -> A with k_syn = 1e5 and
    // A -> 0 with k_deg = 1 has exact mean A(2) = 1e5 * (1 - exp(-2)) = 86466.47.
    // With poplevel = 100 and check_product_scale = false, 0 -> A must still
    // scale by its product A (so it finishes rapidly and matches the exact mean).
    auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k_syn 100000
    k_deg 1
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 0
end seed species
begin observables
    Molecules Atot A()
end observables
begin reaction rules
    0 -> A() k_syn
    A() -> 0 k_deg
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    bng::engine::PsaSimulator simulator(*model, network);

    bng::engine::OdeOptions options;
    options.method = "psa";
    options.tEnd = 2.0;
    options.nSteps = 2;

    constexpr std::size_t trajectories = 40;
    double total = 0.0;
    for (std::uint64_t seed = 1; seed <= trajectories; ++seed) {
        options.seed = seed;
        const auto result = simulator.simulate(options, 100.0, false);
        REQUIRE(result.observables.size() == 3);
        total += result.observables.back()[0];
    }
    const double mean = total / static_cast<double>(trajectories);
    const double exact = 100000.0 * (1.0 - std::exp(-2.0));
    CHECK(mean == Catch::Approx(exact).margin(5000.0));
}

TEST_CASE("PsaSimulator treats explicit-substrate MM and Hill on bimolecular rules as complete fluxes",
          "[PsaSimulator][MM][Hill]") {
    const auto runMean = [](const std::string& rateLaw, double eInit = 50.0) {
        auto model = bng::parser::parseModel(
            "begin model\n"
            "begin parameters\n"
            "  kcat 1.0\n"
            "  Km 10.0\n"
            "end parameters\n"
            "begin molecule types\n"
            "  S()\n"
            "  E()\n"
            "  P()\n"
            "end molecule types\n"
            "begin seed species\n"
            "  S() 100\n"
            "  E() " + std::to_string(eInit) + "\n"
            "  P() 0\n"
            "end seed species\n"
            "begin observables\n"
            "  Molecules S_obs S()\n"
            "  Molecules E_obs E()\n"
            "  Molecules P_obs P()\n"
            "end observables\n"
            "begin reaction rules\n"
            "  S() + E() -> P() + E() " + rateLaw + "\n"
            "end reaction rules\n"
            "end model\n");
        REQUIRE(model != nullptr);
        bng::engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        bng::engine::PsaSimulator psa(*model, network);
        bng::engine::OdeOptions psaOpts;
        psaOpts.method = "psa";
        psaOpts.tEnd = 1.0;
        psaOpts.nSteps = 4;

        double psaTotal = 0.0;
        constexpr std::size_t runs = 40;
        for (std::size_t s = 1; s <= runs; ++s) {
            psaOpts.seed = static_cast<unsigned int>(s);
            psaTotal += psa.simulate(psaOpts, 0.0).observables.back()[2];
        }
        bng::engine::OdeIntegrator ode(*model, network);
        bng::engine::OdeOptions odeOpts;
        odeOpts.method = (eInit == 0.0) ? "ssa" : "cvode";
        odeOpts.tEnd = 1.0;
        odeOpts.nSteps = 4;
        odeOpts.seed = 1;
        const double refP = ode.integrate(odeOpts).observables.back()[2];
        return std::pair<double, double>{psaTotal / runs, refP};
    };

    const auto [mm4Psa, mm4Ode] = runMean("MM(kcat, Km, S_obs, E_obs)");
    CHECK(mm4Ode < 45.0);
    CHECK(mm4Psa == Catch::Approx(mm4Ode).margin(4.0));

    const auto [mm3Psa, mm3Ode] = runMean("MM(50.0, Km, S_obs)");
    CHECK(mm3Ode < 50.0);
    CHECK(mm3Psa == Catch::Approx(mm3Ode).margin(4.0));

    const auto [hill4Psa, hill4Ode] = runMean("Hill(50.0, Km, 2, S_obs)");
    CHECK(hill4Ode < 55.0);
    CHECK(hill4Psa == Catch::Approx(hill4Ode).margin(4.0));

    // When catalyst E is absent, discrete availability gating keeps SSA and PSA propensity at 0.
    const auto [zeroEPsa, zeroESsa] = runMean("Hill(50.0, Km, 2, S_obs)", 0.0);
    CHECK(zeroESsa == 0.0);
    CHECK(zeroEPsa == 0.0);
}

TEST_CASE("PsaSimulator expands user-defined functions wrapping Sat, MM, or Hill",
          "[PsaSimulator][Functions]") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  kcat 1.0
  Km 10.0
end parameters
begin molecule types
  S()
  P()
end molecule types
begin seed species
  S() 100
  P() 0
end seed species
begin observables
  Molecules P_obs P()
end observables
begin functions
  my_sat() = Sat(kcat, Km)
end functions
begin reaction rules
  S() -> P() my_sat()
end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    bng::engine::OdeIntegrator ode(*model, network);
    bng::engine::OdeOptions odeOpts;
    odeOpts.method = "cvode";
    odeOpts.tEnd = 10.0;
    odeOpts.nSteps = 4;
    const double odeP = ode.integrate(odeOpts).observables.back()[0];

    bng::engine::PsaSimulator psa(*model, network);
    bng::engine::OdeOptions psaOpts;
    psaOpts.method = "psa";
    psaOpts.tEnd = 10.0;
    psaOpts.nSteps = 4;
    double psaSum = 0.0;
    constexpr std::size_t runs = 40;
    for (std::size_t s = 1; s <= runs; ++s) {
        psaOpts.seed = static_cast<unsigned int>(s);
        psaSum += psa.simulate(psaOpts, 0.0).observables.back()[0];
    }
    CHECK((psaSum / runs) == Catch::Approx(odeP).margin(2.0));
}

TEST_CASE("PSA rejects zero-order scaling overflow and non-finite total propensity", "[psa][math-audit-round6]") {
    SECTION("Zero-order synthesis scaling overflow fails closed") {
        auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1e10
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
        bng::engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        bng::engine::PsaSimulator psa(*model, network);
        bng::engine::OdeOptions opts;
        opts.method = "psa";
        opts.tEnd = 1.0;
        opts.nSteps = 1;
        opts.seed = 1;
        // tempPop / poplevel = 1e10 / 1e-300 = 1e310 overflows double -> must throw, not freeze.
        CHECK_THROWS_AS(psa.simulate(opts, 1e-300), std::runtime_error);
    }

    SECTION("Total propensity sum overflow fails closed immediately") {
        auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1e307
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 10
  B() 10
  C() 0
end seed species
begin observables
  Molecules C_obs C()
end observables
begin reaction rules
  A() -> C() k
  B() -> C() k
end reaction rules
end model
)BNGL");
        REQUIRE(model != nullptr);
        bng::engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        bng::engine::PsaSimulator psa(*model, network);
        bng::engine::OdeOptions opts;
        opts.method = "psa";
        opts.tEnd = 1.0;
        opts.nSteps = 1;
        opts.seed = 1;
        // Each propensity is 1e308 (finite), but aTot = 2e308 overflows to +inf -> must throw immediately.
        CHECK_THROWS_AS(psa.simulate(opts, 0.0), std::runtime_error);
    }

    SECTION("Zero-rate and small-rate trimolecular reactions avoid premature scaling*scaling overflow") {
        auto runTrimolecular = [](const char* kStr, double tEnd) {
            std::string bngl = R"BNGL(
begin model
begin parameters
  k )BNGL";
            bngl += kStr;
            bngl += R"BNGL(
end parameters
begin molecule types
  A()
  B()
  C()
  D()
end molecule types
begin seed species
  A() 1e200
  B() 1e200
  C() 1e200
  D() 1e200
end seed species
begin observables
  Molecules A_obs A()
end observables
begin reaction rules
  A() + B() + C() -> D() k
end reaction rules
end model
)BNGL";
            auto model = bng::parser::parseModel(bngl);
            REQUIRE(model != nullptr);
            bng::engine::NetworkGenerator generator(*model);
            const auto network = generator.generateNative();
            bng::engine::PsaSimulator psa(*model, network);
            bng::engine::OdeOptions opts;
            opts.method = "psa";
            opts.tEnd = tEnd;
            opts.nSteps = 1;
            opts.seed = 1;
            return psa.simulate(opts, 1e-100);
        };

        // Zero-rate trimolecular reaction with scaling = 1e200 must not produce 0 * (+inf) = NaN.
        const auto zeroRes = runTrimolecular("0.0", 1.0);
        REQUIRE(zeroRes.observables.size() == 2);
        CHECK(zeroRes.observables.back()[0] == Catch::Approx(1e200));

        // Finite scaled propensity (1e-250 * 1 * 1 * 1 * 1e200 * 1e200 = 1e150) must not throw.
        const auto smallRes = runTrimolecular("1e-250", 1e-150);
        REQUIRE(smallRes.observables.size() == 2);
        CHECK(std::isfinite(smallRes.observables.back()[0]));
    }
}

TEST_CASE("PsaSimulator adaptive block propensity tree scales across all size regimes",
          "[PsaSimulator][PropensityTree]") {
    // 6-site combinatorial network -> 64 species, 384 reactions (exercises 3-level M > 128 tree),
    // and 4-site network -> 16 species, 64 reactions (exercises 2-level 32 < M <= 128 tree).
    const auto makeSitesModel = [](int nSites, int initCount) {
        std::string bngl = "begin model\nbegin parameters\n  kp 0.6\n  kd 0.4\nend parameters\n"
                           "begin molecule types\n  S(";
        for (int i = 0; i < nSites; ++i) {
            if (i > 0) bngl += ",";
            bngl += "s" + std::to_string(i) + "~u~p";
        }
        bngl += ")\nend molecule types\nbegin seed species\n  S(";
        for (int i = 0; i < nSites; ++i) {
            if (i > 0) bngl += ",";
            bngl += "s" + std::to_string(i) + "~u";
        }
        bngl += ") " + std::to_string(initCount) +
                "\nend seed species\nbegin observables\n"
                "  Molecules S0p S(s0~p)\n"
                "  Molecules Stot S()\n"
                "end observables\nbegin reaction rules\n";
        for (int i = 0; i < nSites; ++i) {
            bngl += "  S(s" + std::to_string(i) + "~u) <-> S(s" + std::to_string(i) + "~p) kp, kd\n";
        }
        bngl += "end reaction rules\nend model\n";
        return bngl;
    };

    for (const int nSites : {4, 6}) {
        auto model = bng::parser::parseModel(makeSitesModel(nSites, 500));
        REQUIRE(model != nullptr);
        bng::engine::NetworkGenerator gen(*model);
        const auto net = gen.generateNative();
        if (nSites == 4) REQUIRE(net.reactions.size() == 64);
        if (nSites == 6) REQUIRE(net.reactions.size() == 384);

        bng::engine::PsaSimulator psa(*model, net);
        bng::engine::OdeOptions opts;
        opts.method = "psa";
        opts.tEnd = 5.0;
        opts.nSteps = 4;

        // Exact equilibrium fraction p* = kp / (kp + kd) = 0.6, so E[S0p] = 300.
        double s0pSum = 0.0;
        constexpr int nRuns = 24;
        for (int seed = 1; seed <= nRuns; ++seed) {
            opts.seed = static_cast<unsigned int>(seed);
            const auto res = psa.simulate(opts, 0.0);
            REQUIRE(res.observables.size() == 5);
            CHECK(res.observables.back()[1] == Catch::Approx(500.0));
            s0pSum += res.observables.back()[0];
        }
        const double meanS0p = s0pSum / static_cast<double>(nRuns);
        const double expected = 500.0 * 0.6 * (1.0 - std::exp(-5.0));
        CHECK(meanS0p == Catch::Approx(expected).margin(20.0));

        // Deterministic replay invariance
        opts.seed = 42;
        const auto r1 = psa.simulate(opts, 10.0, true);
        const auto r2 = psa.simulate(opts, 10.0, true);
        CHECK(r1.concentrations == r2.concentrations);
        CHECK(r1.observables == r2.observables);
    }
}

TEST_CASE("PsaSimulator compiled functional VM and incremental observables match exact SSA",
          "[PsaSimulator][FunctionalVM]") {
    // Exercises closed-form LinearObs, InvLinearObs, Hill1Obs, and general bytecode (if/min/max/exp)
    // plus catalyst/fixed-species dependency pruning and incremental observable tracking.
    auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k_base 0.2
  k_act 1.5
  K_half 40.0
  k_deg 0.5
end parameters
begin molecule types
  Src()
  Cat()
  A()
  B()
  C()
end molecule types
begin seed species
  $Src() 10
  Cat() 15
  A() 120
  B() 20
  C() 0
end seed species
begin observables
  Molecules Aobs A()
  Molecules Bobs B()
  Molecules Cobs C()
  Molecules CatObs Cat()
  Molecules SrcObs Src()
end observables
begin functions
  f_lin() = 0.05 * Aobs
  f_inv() = k_act / (K_half + Bobs)
  f_hill1() = k_base + k_act * Aobs / (K_half + Aobs)
  f_branch() = if(Bobs > 30, min(0.8, 0.2 + 0.01 * Bobs), 0.1)
end functions
begin reaction rules
  Src() -> Src() + A() f_lin()
  A() + Cat() -> B() + Cat() f_inv()
  B() -> C() f_hill1()
  C() -> B() f_branch()
  B() -> 0 k_deg
end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator gen(*model);
    const auto net = gen.generateNative();

    bng::engine::PsaSimulator psa(*model, net);
    bng::engine::OdeIntegrator ode(*model, net);
    bng::engine::OdeOptions opts;
    opts.tEnd = 3.0;
    opts.nSteps = 3;

    double psaB = 0.0, psaC = 0.0;
    double ssaB = 0.0, ssaC = 0.0;
    constexpr int nRuns = 48;
    for (int seed = 1; seed <= nRuns; ++seed) {
        opts.seed = static_cast<unsigned int>(100 + seed);
        opts.method = "psa";
        const auto rp = psa.simulate(opts, 0.0);
        // Catalyst and fixed source must remain invariant
        CHECK(rp.observables.back()[3] == 15.0);
        CHECK(rp.observables.back()[4] == 10.0);
        psaB += rp.observables.back()[1];
        psaC += rp.observables.back()[2];

        opts.method = "ssa";
        const auto rs = ode.integrate(opts);
        ssaB += rs.observables.back()[1];
        ssaC += rs.observables.back()[2];
    }
    CHECK((psaB / nRuns) == Catch::Approx(ssaB / nRuns).margin(12.0));
    CHECK((psaC / nRuns) == Catch::Approx(ssaC / nRuns).margin(12.0));
}

TEST_CASE("PsaSimulator fast typed Sat/MM/Hill kernels handle normal and extreme ranges",
          "[PsaSimulator][FastTyped]") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k1 2.5
  K1 25.0
  vmax 80.0
  kh 30.0
end parameters
begin molecule types
  S()
  E()
  P()
  Q()
end molecule types
begin seed species
  S() 200
  E() 40
  P() 10
  Q() 0
end seed species
begin observables
  Molecules S_obs S()
  Molecules E_obs E()
  Molecules P_obs P()
  Molecules Q_obs Q()
end observables
begin reaction rules
  S() + E() -> P() + E() Sat(k1, K1)
  P() -> Q() Hill(vmax, kh, 2, P_obs)
  Q() -> S() MM(k1, K1)
end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator gen(*model);
    const auto net = gen.generateNative();

    bng::engine::OdeIntegrator ode(*model, net);
    bng::engine::OdeOptions odeOpts;
    odeOpts.method = "cvode";
    odeOpts.tEnd = 4.0;
    odeOpts.nSteps = 4;
    const auto ref = ode.integrate(odeOpts);

    bng::engine::PsaSimulator psa(*model, net);
    bng::engine::OdeOptions psaOpts;
    psaOpts.method = "psa";
    psaOpts.tEnd = 4.0;
    psaOpts.nSteps = 4;

    double meanS = 0.0, meanP = 0.0, meanQ = 0.0;
    constexpr int nRuns = 48;
    for (int seed = 1; seed <= nRuns; ++seed) {
        psaOpts.seed = static_cast<unsigned int>(200 + seed);
        const auto res = psa.simulate(psaOpts, 5.0, true);
        // Mass conservation: S + P + Q == 210, E == 40
        const auto& last = res.observables.back();
        CHECK(last[0] + last[2] + last[3] == Catch::Approx(210.0));
        CHECK(last[1] == 40.0);
        meanS += last[0];
        meanP += last[2];
        meanQ += last[3];
    }
    CHECK((meanS / nRuns) == Catch::Approx(ref.observables.back()[0]).margin(15.0));
    CHECK((meanP / nRuns) == Catch::Approx(ref.observables.back()[2]).margin(15.0));
    CHECK((meanQ / nRuns) == Catch::Approx(ref.observables.back()[3]).margin(15.0));
}

TEST_CASE("SsaSimulator functional VM and PsaSimulator(poplevel=0) delegation are bit-exact",
          "[SsaSimulator][PsaSimulator][issue-17]") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k_prod  2.5
    k_deg   0.002
    k_hill  1.5
    Kh      20.0
    h       2
    k_cat   0.01
    k_fix   0.5
end parameters
begin molecule types
    A()
    B()
    E()
    Src()
end molecule types
begin seed species
    A()   35
    B()   15
    E()   10
    $Src() 5
end seed species
begin observables
    Molecules A_tot A()
    Molecules B_tot B()
    Molecules E_tot E()
end observables
begin functions
    hill_act() (k_hill * A_tot^h) / (Kh^h + A_tot^h)
    quad_deg() k_deg * B_tot^2
end functions
begin reaction rules
    0 -> A()               k_prod * hill_act()
    A() -> 0               quad_deg()
    A() + E() -> B() + E() k_cat
    B() -> A()             k_fix / (5.0 + A_tot)
    Src() -> B()           k_fix
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator gen(*model);
    const auto net = gen.generateNative();

    bng::engine::OdeOptions opts;
    opts.method = "ssa";
    opts.tEnd = 20.0;
    opts.nSteps = 10;
    opts.seed = 20261223;

    bng::engine::SsaSimulator ssa(*model, net);
    const auto ssaRes = ssa.simulate(opts);

    bng::engine::OdeIntegrator ode(*model, net);
    const auto odeSsaRes = ode.integrate(opts);

    bng::engine::PsaSimulator psa(*model, net);
    const auto psaZeroRes = psa.simulate(opts, 0.0, true);

    REQUIRE(ssaRes.eventCount > 100);
    REQUIRE(ssaRes.timePoints == odeSsaRes.timePoints);
    REQUIRE(ssaRes.concentrations == odeSsaRes.concentrations);
    REQUIRE(ssaRes.observables == odeSsaRes.observables);
    REQUIRE(ssaRes.eventCount == odeSsaRes.eventCount);

    REQUIRE(psaZeroRes.timePoints == ssaRes.timePoints);
    REQUIRE(psaZeroRes.concentrations == ssaRes.concentrations);
    REQUIRE(psaZeroRes.observables == ssaRes.observables);
    REQUIRE(psaZeroRes.eventCount == ssaRes.eventCount);

    // Catalyst E() must remain strictly conserved at 10.
    for (const auto& obsRow : ssaRes.observables) {
        CHECK(obsRow[2] == 10.0);
    }

    // Repeated poplevel=0 calls reuse the cached SsaSimulator delegate cleanly.
    const auto psaZeroRes2 = psa.simulate(opts, 0.0, true);
    REQUIRE(psaZeroRes2.observables == ssaRes.observables);
    REQUIRE(psaZeroRes2.eventCount == ssaRes.eventCount);
}

TEST_CASE("SsaSimulator fast path preserves SBML event parameter mutations",
          "[SsaSimulator][Events][issue-17]") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
    k_switch 0.0
    k_deg    0.05
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 20
    B() 0
end seed species
begin observables
    Molecules A_tot A()
    Molecules B_tot B()
end observables
begin reaction rules
    0 -> B()   k_switch * (1.0 + A_tot)
    A() -> 0   k_deg * (1.0 + 0.01 * B_tot)
end reaction rules
begin bng3_events version 1
  event "turn_on"
    trigger: time >= 1.0
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
    assignment: k_switch = 5.0
  end event
end bng3_events
)BNGL");
    REQUIRE(model != nullptr);
    bng::engine::NetworkGenerator gen(*model);
    const auto net = gen.generateNative();

    bng::engine::OdeOptions opts;
    opts.method = "ssa";
    opts.tEnd = 3.0;
    opts.nSteps = 6;
    opts.seed = 777;

    bng::engine::SsaSimulator ssa(*model, net);
    const auto res = ssa.simulate(opts);
    REQUIRE(res.observables.size() == 7);
    // Before t=1.0, k_switch == 0 so B must stay strictly 0.
    CHECK(res.observables[0][1] == 0.0);
    CHECK(res.observables[1][1] == 0.0);
    CHECK(res.observables[2][1] == 0.0);
    // After t=1.0, k_switch jumps to 5.0 so B must accumulate significantly.
    CHECK(res.observables.back()[1] > 50.0);
}
