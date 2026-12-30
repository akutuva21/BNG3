#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>

#include "engine/BatchSsa.hpp"
#include "engine/NetworkGenerator.hpp"
#include "engine/OdeIntegrator.hpp"
#include "io/MatlabWriter.hpp"
#include "io/NetWriter.hpp"
#include "parser/ParseBngl.hpp"

using namespace bng;

namespace {

std::unique_ptr<ast::Model> parseDecayModel() {
    return parser::parseModel(R"(
begin parameters
    k 0.1
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 100
end seed species
begin observables
    Molecules Xtot X()
end observables
begin reaction rules
    X() -> 0 k
end reaction rules
)");
}

} // namespace

TEST_CASE("CVODE randomizes equal-priority native event execution with its seed",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
    X()
end molecule types
begin seed species
    A() 1
    X() 0
end seed species
begin observables
    Molecules b B()
    Molecules x X()
end observables
begin reaction rules
    fire: A() -> B() 10
end reaction rules
begin bng3_events version 1
    event "first"
        trigger: b > 0.25
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 5
        assignment: x = 1
    end event
    event "second"
        trigger: b >= 0.25
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 5
        assignment: x = 2
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 10;
    std::vector<double> finalValues;
    for (std::uint64_t seed = 0; seed < 24; ++seed) {
        options.seed = seed;
        const auto result = integrator.integrate(options);
        finalValues.push_back(result.observables.back()[1]);
    }
    CHECK(std::all_of(finalValues.begin(), finalValues.end(), [](double value) {
        return value == 1.0 || value == 2.0;
    }));
    CHECK(std::find(finalValues.begin(), finalValues.end(), 1.0) != finalValues.end());
    CHECK(std::find(finalValues.begin(), finalValues.end(), 2.0) != finalValues.end());
}


TEST_CASE("OdeIntegrator honors explicit nonuniform sample times", "[OdeOptions]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();

    engine::OdeOptions options;
    options.method = "cvode";
    options.tStart = 0.0;
    options.tEnd = 10.0;
    options.nSteps = 1;
    options.sampleTimes = {0.0, 0.25, 1.5, 10.0};

    const auto result = engine::OdeIntegrator(*model, network).integrate(options);

    REQUIRE(result.timePoints == options.sampleTimes);
    REQUIRE(result.concentrations.size() == options.sampleTimes.size());
    REQUIRE(result.observables.size() == options.sampleTimes.size());
}

TEST_CASE("constant rate branches are folded for network and writer outputs",
          "[Expression][PartialEvaluation][NetWriter][MatlabWriter]") {
    auto model = parser::parseModel(R"(
begin parameters
    k1 2
    k2 3
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 10
end seed species
begin functions
    choose() = if(2*3==6,k1+0,k2)
    wrapper() = choose()
end functions
begin reaction rules
    X() -> 0 wrapper()
end reaction rules
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();

    REQUIRE(network.reactions.size() == 1);
    const auto& rateExpression = network.reactions.all().front().getRateExpression();
    REQUIRE(rateExpression.has_value());
    CHECK(rateExpression->toString() == "k1");
    CHECK(io::NetWriter::buildDerivedRateParams(*model, network).empty());

    const auto netPath = std::filesystem::temp_directory_path() /
        ("bng3_partial_eval_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".net");
    io::NetWriter::write(netPath, *model, network);
    std::ifstream netFile(netPath);
    REQUIRE(netFile.good());
    const std::string netText((std::istreambuf_iterator<char>(netFile)),
                              std::istreambuf_iterator<char>());
    netFile.close();
    std::filesystem::remove(netPath);
    CHECK(netText.find("if(") == std::string::npos);
    CHECK(netText.find("choose() k1") != std::string::npos);
    CHECK(netText.find("wrapper() k1") != std::string::npos);

    // Keep the source rate AST unsimplified here so this assertion exercises
    // the MATLAB writer's shared simplification path, independently of the
    // simplification already performed during network compilation.
    engine::GeneratedNetwork matlabNetwork;
    const auto& sourceSpecies = network.species.get(0);
    matlabNetwork.species.add(ast::Species(
        sourceSpecies.getSpeciesGraph(), sourceSpecies.getAmount(),
        sourceSpecies.isConstant(), sourceSpecies.getCompartment()));
    REQUIRE(matlabNetwork.reactions.add(ast::Rxn(
        "matlab_fold", {0}, {}, "if(2*3==6,k1+0,k2)", 1.0,
        "matlab_fold", parser::parseExpression("if(2*3==6,k1+0,k2)"))));
    const auto matlab = io::MatlabWriter::write(*model, matlabNetwork);
    CHECK(matlab.find("expressions(1)*species(1)") != std::string::npos);
    CHECK(matlab.find("if(") == std::string::npos);
}

TEST_CASE("OdeIntegrator default tolerances preserve an analytic decay trajectory",
          "[OdeOptions][issue-208]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();

    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 10.0;
    options.nSteps = 10;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);

    REQUIRE_FALSE(result.concentrations.empty());
    const double expected = 100.0 * std::exp(-0.1 * options.tEnd);
    CHECK_THAT(result.concentrations.back().front(),
               Catch::Matchers::WithinAbs(expected, 2e-6));
}

TEST_CASE("OdeIntegrator rejects malformed stop conditions", "[OdeOptions]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();

    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 2;
    options.stopIf = "Xtot <";

    REQUIRE_THROWS_WITH(
        engine::OdeIntegrator(*model, network).integrate(options),
        Catch::Matchers::ContainsSubstring("stop_if"));
}

TEST_CASE("SSA evaluates native event triggers after reaction firings",
          "[OdeOptions][Events][SSA]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
    C()
    D()
end molecule types
begin seed species
    A() 1
    C() 1
end seed species
begin observables
    Species a A()
    Species b B()
    Species c C()
    Species d D()
end observables
begin reaction rules
    fire: A() -> B() 1000000
    consume_c: C() -> D() 1
end reaction rules
begin bng3_events version 1
    event "reset"
        trigger: b > 0
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: c = 0
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 17;
    options.tEnd = 0.1;
    options.nSteps = 1;

    const auto result = integrator.integrate(options);

    REQUIRE(result.eventCount == 1);
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(1.0, 1e-12));
    CHECK_THAT(result.observables.back()[2], Catch::Matchers::WithinAbs(0.0, 1e-12));
    CHECK_THAT(result.observables.back()[3], Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("SSA checks native event triggers after delayed reaction completions",
          "[OdeOptions][Events][SSA]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Species a A()
    Species b B()
end observables
begin reaction rules
    fire: A() -> B() 100 delay=0.01
end reaction rules
begin bng3_events version 1
    event "reset"
        trigger: b > 0
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        delay: 0.05
        assignment: b = 0
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 17;
    options.tEnd = 0.2;
    options.nSteps = 2;

    const auto result = integrator.integrate(options);

    REQUIRE(result.eventCount == 1);
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("SSA keeps absolute-flux reaction channels stochastic with native events",
          "[OdeOptions][Events][SSA]") {
    auto model = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules", "birth")
begin molecule types
    X()
    Marker()
end molecule types
begin seed species
    X() 0
    Marker() 0
end seed species
begin observables
    Molecules x X()
    Molecules marker Marker()
end observables
begin reaction rules
    birth: 0 -> X() 2 TotalRate
end reaction rules
begin bng3_events version 1
    event "mark_first_birth"
        trigger: x > 0.5
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: marker = 1
    end event
end bng3_events
end model
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 17;
    options.tEnd = 1.0;
    options.nSteps = 4;

    const auto result = integrator.integrate(options);

    REQUIRE(result.eventCount > 0);
    for (const auto& row : result.observables) {
        CHECK(row[0] == std::round(row[0]));
        CHECK(row[1] == (row[0] > 0 ? 1.0 : 0.0));
    }
}

TEST_CASE("SSA keeps event-only absolute-flux states continuous",
          "[OdeOptions][Events][SSA]") {
    auto model = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules", "__rate_rule_x")
begin molecule types
    X()
end molecule types
begin seed species
    X() 0
end seed species
begin observables
    Molecules x_amt X()
end observables
begin functions
    __rate_rule__x() = 1
end functions
begin reaction rules
    __rate_rule_x: 0 -> X() __rate_rule__x() TotalRate
end reaction rules
begin bng3_events version 1
    event "reset"
        trigger: x_amt >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: x_amt = 0
    end event
end bng3_events
end model
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 29;
    options.tEnd = 2.0;
    options.nSteps = 2;

    const auto result = integrator.integrate(options);

    CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinAbs(0.0, 1e-8));
}

TEST_CASE("native event distribution draws use the simulation seed",
          "[OdeOptions][Events][Distribution]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
    X()
end molecule types
begin seed species
    A() 1
    X() 0
end seed species
begin observables
    Molecules x X()
    Molecules b B()
end observables
begin reaction rules
    fire: A() -> B() 1000000
end reaction rules
begin bng3_events version 1
    event "draw"
        trigger: b > 0
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: x = distrib_normal(-1, 0.01)
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 173;
    options.tEnd = 1.0;
    options.nSteps = 1;

    const auto first = integrator.integrate(options);
    const auto repeated = integrator.integrate(options);

    REQUIRE(first.eventCount == 1);
    REQUIRE(repeated.eventCount == 1);
    CHECK(first.observables.back()[0] == repeated.observables.back()[0]);
    CHECK(first.observables.back()[0] < 0.0);
}


TEST_CASE("native event distribution parameters evaluate square roots",
          "[OdeOptions][Events][Distribution]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
    X()
end molecule types
begin seed species
    A() 1
    X() 0
end seed species
begin observables
    Molecules x X()
    Molecules b B()
end observables
begin reaction rules
    fire: A() -> B() 1000000
end reaction rules
begin bng3_events version 1
    event "draw"
        trigger: b > 0
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: x = distrib_normal(-1, sqrt(0.0001))
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 173;
    options.tEnd = 1.0;
    options.nSteps = 1;

    const auto first = integrator.integrate(options);
    const auto repeated = integrator.integrate(options);

    REQUIRE(first.eventCount == 1);
    REQUIRE(repeated.eventCount == 1);
    CHECK(first.observables.back()[0] == repeated.observables.back()[0]);
    CHECK(first.observables.back()[0] < 0.0);
}

TEST_CASE("Hybrid SSA integrates continuous affine rateRule clocks exactly alongside discrete reactions and distrib draws",
          "[OdeOptions][Events][SSA][Hybrid]") {
    auto model = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","__rate_rule_clock")
begin parameters
    k 0.5
end parameters
begin molecule types
    A()
    B()
    X()
    Clock()
end molecule types
begin seed species
    A() 30
    B() 0
    X() 0
    Clock() 0
end seed species
begin observables
    Species A_amt A()
    Species B_amt B()
    Species X_amt X()
    Species clock_amt Clock()
end observables
begin functions
    __rate_rule__clock() = 1
end functions
begin reaction rules
    decay: A() -> B() k
    __rate_rule_clock: 0 -> Clock() __rate_rule__clock() TotalRate
end reaction rules
begin bng3_events version 1
    event "tick"
        trigger: clock_amt >= 0.5
        initial_value: true
        persistent: true
        use_values_from_trigger_time: true
        assignment: X_amt = distrib_uniform(2, 6)
        assignment: clock_amt = -0.5
    end event
end bng3_events
end model
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);

    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 42;
    options.tStart = 0.0;
    options.tEnd = 5.0;
    options.nSteps = 10; // output at 0.0, 0.5, 1.0, ..., 5.0

    const auto run1 = integrator.integrate(options);
    const auto run2 = integrator.integrate(options);
    REQUIRE(run1.timePoints.size() == 11);
    for (std::size_t step = 0; step < run1.timePoints.size(); ++step) {
        // Exact deterministic seed reproducibility.
        CHECK(run1.observables[step] == run2.observables[step]);
        // Discrete conservation law A + B == 30 with exact integer counts.
        const double aVal = run1.observables[step][0];
        const double bVal = run1.observables[step][1];
        CHECK(aVal == std::round(aVal));
        CHECK(bVal == std::round(bVal));
        CHECK_THAT(aVal + bVal, Catch::Matchers::WithinAbs(30.0, 1e-12));
        // Clock evolves deterministically: 0 at t=0, -0.5 at half-integers, 0 at integers.
        const double expectedClock = (step == 0 || step % 2 == 0) ? 0.0 : -0.5;
        CHECK_THAT(run1.observables[step][3],
                   Catch::Matchers::WithinAbs(expectedClock, 1e-12));
        // X is 0 at t=0 and in [2, 6) afterwards.
        const double xVal = run1.observables[step][2];
        if (step == 0) {
            CHECK_THAT(xVal, Catch::Matchers::WithinAbs(0.0, 1e-12));
        } else {
            CHECK(xVal >= 2.0);
            CHECK(xVal < 6.0);
        }
    }

    // Batch CPU ensemble across 1 and 4 threads must match identically and
    // reproduce both the analytical Uniform(2,6) moments (mean=4, sd=4/sqrt(12))
    // and the analytical pure-death mean A(t) = 30 * exp(-0.5 * t).
    engine::BatchSsaOptions batchOpts;
    batchOpts.batchSize = 2000;
    batchOpts.tStart = 0.0;
    batchOpts.tEnd = 5.0;
    batchOpts.nSteps = 5;
    batchOpts.baseSeed = 777;
    engine::CpuBatchSsaSimulator batchSim(*model, network);
    const auto singleThread = batchSim.simulateSingleWorker(batchOpts);
    const auto multiThread = batchSim.simulateMultiCore(batchOpts, 4);

    REQUIRE(singleThread.observableMeans.size() == 6);
    REQUIRE(multiThread.observableMeans.size() == 6);
    const double expectedUniformMean = 4.0;
    const double expectedUniformSd = 4.0 / std::sqrt(12.0);
    for (std::size_t step = 0; step < 6; ++step) {
        for (std::size_t g = 0; g < 4; ++g) {
            CHECK_THAT(multiThread.observableMeans[step][g],
                       Catch::Matchers::WithinAbs(
                           static_cast<double>(singleThread.observableMeans[step][g]), 1e-5));
            CHECK_THAT(multiThread.observableStdDevs[step][g],
                       Catch::Matchers::WithinAbs(
                           static_cast<double>(singleThread.observableStdDevs[step][g]), 1e-5));
        }
        const double tVal = static_cast<double>(step);
        const double expectedAMean = 30.0 * std::exp(-0.5 * tVal);
        const double p = std::exp(-0.5 * tVal);
        const double expectedASd = std::sqrt(30.0 * p * (1.0 - p));
        const double seA = std::max(expectedASd / std::sqrt(2000.0), 1e-6);
        CHECK_THAT(multiThread.observableMeans[step][0],
                   Catch::Matchers::WithinAbs(expectedAMean, 4.5 * seA));
        if (step == 0) {
            CHECK_THAT(multiThread.observableMeans[step][2], Catch::Matchers::WithinAbs(0.0, 1e-12));
            CHECK_THAT(multiThread.observableStdDevs[step][2], Catch::Matchers::WithinAbs(0.0, 1e-12));
        } else {
            CHECK_THAT(multiThread.observableMeans[step][2],
                       Catch::Matchers::WithinAbs(expectedUniformMean, 0.12));
            CHECK_THAT(multiThread.observableStdDevs[step][2],
                       Catch::Matchers::WithinAbs(expectedUniformSd, 0.08));
        }
        CHECK_THAT(multiThread.observableMeans[step][3], Catch::Matchers::WithinAbs(0.0, 1e-6));
    }
}

TEST_CASE("Hybrid SSA handles non-dyadic periodic rateRule clocks without drift or missed ticks",
          "[OdeOptions][Events][SSA][Hybrid]") {
    auto model = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","__rate_rule_clock")
begin molecule types
    Clock()
    Ticks()
end molecule types
begin seed species
    Clock() 0
    Ticks() 0
end seed species
begin observables
    Species clock_amt Clock()
    Species ticks_amt Ticks()
end observables
begin functions
    __rate_rule__clock() = 1
end functions
begin reaction rules
    __rate_rule_clock: 0 -> Clock() __rate_rule__clock() TotalRate
end reaction rules
begin bng3_events version 1
    event "tick"
        trigger: clock_amt >= 0.1
        initial_value: true
        persistent: true
        use_values_from_trigger_time: true
        assignment: ticks_amt = ticks_amt + 1
        assignment: clock_amt = 0
    end event
end bng3_events
end model
)");
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "ssa";
    options.seed = 11;
    options.tStart = 0.0;
    options.tEnd = 1.0;
    options.nSteps = 10;

    const auto result = integrator.integrate(options);
    REQUIRE(result.observables.size() == 11);
    for (std::size_t step = 0; step <= 10; ++step) {
        CHECK_THAT(result.observables[step][1],
                   Catch::Matchers::WithinAbs(static_cast<double>(step), 1e-12));
    }
}

TEST_CASE("Hybrid SSA fails closed on nonlinear rateRules or continuous-coupled SSA propensities",
          "[OdeOptions][Events][SSA][Hybrid]") {
    // 1. Nonlinear continuous rateRule dx/dt = -x coupled with discrete reaction.
    auto nonlinearModel = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","__rate_rule_x")
begin molecule types
    A()
    B()
    X()
end molecule types
begin seed species
    A() 10
    B() 0
    X() 2
end seed species
begin observables
    Species x_amt X()
end observables
begin functions
    __rate_rule__x() = -x_amt
end functions
begin reaction rules
    decay: A() -> B() 1
    __rate_rule_x: 0 -> X() __rate_rule__x() TotalRate
end reaction rules
begin bng3_events version 1
    event "stop"
        trigger: x_amt <= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: x_amt = 2
    end event
end bng3_events
end model
)");
    {
        engine::NetworkGenerator generator(*nonlinearModel);
        auto network = generator.generateNative();
        engine::OdeIntegrator integrator(*nonlinearModel, network);
        engine::OdeOptions options;
        options.method = "ssa";
        options.seed = 5;
        options.tEnd = 2.0;
        options.nSteps = 4;
        REQUIRE_THROWS_WITH(
            integrator.integrate(options),
            Catch::Matchers::ContainsSubstring("hybrid continuous rateRule dynamics"));
    }

    // 2. Discrete SSA propensity depending on continuously drifting rateRule state.
    auto coupledPropensityModel = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","__rate_rule_clock")
begin molecule types
    A()
    B()
    Clock()
end molecule types
begin seed species
    A() 10
    B() 0
    Clock() 1
end seed species
begin observables
    Species clock_amt Clock()
end observables
begin functions
    __rate_rule__clock() = 1
    rate_a() = clock_amt
end functions
begin reaction rules
    decay: A() -> B() rate_a()
    __rate_rule_clock: 0 -> Clock() __rate_rule__clock() TotalRate
end reaction rules
begin bng3_events version 1
    event "tick"
        trigger: clock_amt >= 2
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: clock_amt = 1
    end event
end bng3_events
end model
)");
    auto eventlessRateRuleModel = parser::parseModel(R"(
begin model
setOption("BNG3AbsoluteFluxRules","__rate_rule_clock")
begin molecule types
    A()
    B()
    Clock()
end molecule types
begin seed species
    A() 10
    B() 0
    Clock() 1
end seed species
begin observables
    Species clock_amt Clock()
end observables
begin functions
    __rate_rule__clock() = 1
    rate_a() = clock_amt
end functions
begin reaction rules
    decay: A() -> B() rate_a()
    __rate_rule_clock: 0 -> Clock() __rate_rule__clock() TotalRate
end reaction rules
end model
)");
    {
        engine::NetworkGenerator generator(*coupledPropensityModel);
        auto network = generator.generateNative();
        engine::OdeIntegrator integrator(*coupledPropensityModel, network);
        engine::OdeOptions options;
        options.method = "ssa";
        options.seed = 5;
        options.tEnd = 2.0;
        options.nSteps = 4;
        REQUIRE_THROWS_WITH(
            integrator.integrate(options),
            Catch::Matchers::ContainsSubstring("continuously varying rateRule state"));
        // GPU/JAX flattening must also fail closed on continuous rateRule channels.
        engine::NetworkGenerator eventlessGen(*eventlessRateRuleModel);
        auto eventlessNet = eventlessGen.generateNative();
        REQUIRE_THROWS_WITH(
            engine::FlattenedReactionNetwork::fromModelAndNetwork(
                *eventlessRateRuleModel, eventlessNet),
            Catch::Matchers::ContainsSubstring("continuous SBML rateRule channels"));
    }
}


TEST_CASE("OdeIntegrator evaluates user-defined function rates", "[OdeOptions]") {
    // Source-derived from akutuva21/bionetgen PR #508 head e67850cf and
    // PR #509 head 5cf5cd47: function-name matching is an allocation-sensitive
    // compile path, but must retain the user-defined rate contract.
    auto model = parser::parseModel(R"(
begin molecule types
    X()
end molecule types
begin seed species
    X() 1
end seed species
begin functions
    rate() = 2
end functions
begin reaction rules
    X() -> 0 rate
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);

    double state[] = {1.0};
    double derivatives[] = {0.0};
    integrator.derivs(0.0, state, derivatives);

    REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-2.0, 1e-12));
}

TEST_CASE("OdeIntegrator reevaluates functional rates after time and state changes",
          "[OdeOptions][RateDependencies]") {
    auto model = parser::parseModel(R"(
begin molecule types
    X()
end molecule types
begin seed species
    X() 1
end seed species
begin observables
    Molecules Xtotal X()
end observables
begin functions
    rate() = Xtotal + time
end functions
begin reaction rules
    X() -> 0 rate
end reaction rules
)");
    REQUIRE(model != nullptr);

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const engine::OdeIntegrator integrator(*model, network);
    std::vector<double> state(network.species.size(), 0.0);
    REQUIRE(network.species.size() == 1);

    state[0] = 1.0;
    CHECK_THAT(integrator.evaluateRateCoefficients(0.0, state.data()).front(),
               Catch::Matchers::WithinAbs(1.0, 1e-12));
    CHECK_THAT(integrator.evaluateRateCoefficients(1.0, state.data()).front(),
               Catch::Matchers::WithinAbs(2.0, 1e-12));

    state[0] = 3.0;
    CHECK_THAT(integrator.evaluateRateCoefficients(0.0, state.data()).front(),
               Catch::Matchers::WithinAbs(3.0, 1e-12));
}

TEST_CASE("OdeIntegrator reevaluates a rate through a time-dependent parameter",
          "[OdeOptions][RateDependencies]") {
    auto model = parser::parseModel(R"(
begin parameters
    k time + 1
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 1
end seed species
begin reaction rules
    X() -> 0 k
end reaction rules
)");
    REQUIRE(model != nullptr);

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const engine::OdeIntegrator integrator(*model, network);
    const double state[] = {1.0};

    CHECK_THAT(integrator.evaluateRateCoefficients(0.0, state).front(),
               Catch::Matchers::WithinAbs(1.0, 1e-12));
    CHECK_THAT(integrator.evaluateRateCoefficients(1.0, state).front(),
               Catch::Matchers::WithinAbs(2.0, 1e-12));
}

TEST_CASE("OdeIntegrator preserves case-insensitive rate classification", "[OdeOptions]") {
    // Source-derived from akutuva21/bionetgen commit
    // 5fab87788a4d6253ea83fd2cb35312be0c99c725: caching the lowercased raw
    // rate law and suppressing a duplicate function scan must not change the
    // existing classification contract.
    auto makeNetwork = [](const std::string& rateLaw) {
        engine::GeneratedNetwork network;
        network.species.setCheckIso(false);

        ast::SpeciesGraph reactantGraph;
        network.species.add(ast::Species(reactantGraph, 1.0));

        ast::SpeciesGraph productGraph;
        network.species.add(ast::Species(productGraph, 0.0));

        network.reactions.add(ast::Rxn(
            "R1", {0}, {1}, rateLaw, 1.0, "dummy_rule",
            ast::Expression::number(2.0)));
        return network;
    };

    SECTION("time keyword casing remains functional") {
        for (const auto& rateLaw : {std::string("time"), std::string("TIME"),
                                    std::string("Time")}) {
            ast::Model model;
            auto network = makeNetwork(rateLaw);
            engine::OdeIntegrator integrator(model, network);

            double state[] = {1.0, 0.0};
            double derivatives[] = {0.0, 0.0};
            integrator.derivs(0.0, state, derivatives);

            REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-2.0, 1e-12));
            REQUIRE_THAT(derivatives[1], Catch::Matchers::WithinAbs(2.0, 1e-12));
        }
    }

    SECTION("mixed-case function names are matched without lowercasing") {
        ast::Model model;
        model.addFunction(ast::Function(
            "rateFn", {}, ast::Expression::number(1.0)));
        auto network = makeNetwork("RATEFN");
        engine::OdeIntegrator integrator(model, network);

        double state[] = {1.0, 0.0};
        double derivatives[] = {0.0, 0.0};
        integrator.derivs(0.0, state, derivatives);

        REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-2.0, 1e-12));
        REQUIRE_THAT(derivatives[1], Catch::Matchers::WithinAbs(2.0, 1e-12));
    }
}

TEST_CASE("OdeIntegrator keeps function-name matching bounded", "[OdeOptions]") {
    auto model = parser::parseModel(R"(
begin parameters
    rateFnExtra 3
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 1
end seed species
begin functions
    rateFn() = 2
end functions
begin reaction rules
    X() -> 0 rateFnExtra
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);

    double state[] = {1.0};
    double derivatives[] = {0.0};
    integrator.derivs(0.0, state, derivatives);

    REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-3.0, 1e-12));
}

TEST_CASE("Observable pattern compilation preserves multi-pattern weights", "[OdeOptions]") {
    // Source-derived from akutuva21/bionetgen commit 60ac7e5f: moving
    // observable parsing outside the species loop must preserve every pattern
    // contribution when a functional ODE rate reads the group.
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 2
    B() 1
end seed species
begin observables
    Molecules total A() B()
end observables
begin reaction rules
    A() -> B() total
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);

    double state[] = {2.0, 1.0};
    double derivatives[] = {0.0, 0.0};
    integrator.derivs(0.0, state, derivatives);

    REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-6.0, 1e-12));
    REQUIRE_THAT(derivatives[1], Catch::Matchers::WithinAbs(6.0, 1e-12));
}

TEST_CASE("NetWriter preserves repeated observable group patterns", "[NetWriter]") {
    // Source-derived from akutuva21/bionetgen commit 60ac7e5f: pre-parsing
    // each observable pattern must leave the emitted group entries unchanged.
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 2
    B() 1
end seed species
begin observables
    Molecules total A() B()
    Species present A()
end observables
begin reaction rules
    A() -> B() 1
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto outputPath = std::filesystem::temp_directory_path() /
                            ("bng3-net-writer-groups-" + std::to_string(suffix) + ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::string output;
    {
        std::ifstream input(outputPath);
        REQUIRE(input.good());
        output.assign((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    }
    std::filesystem::remove(outputPath);

    REQUIRE(output.find("begin groups\n") != std::string::npos);
    REQUIRE(output.find("    1 total 1,2\n") != std::string::npos);
    REQUIRE(output.find("    2 present 1\n") != std::string::npos);
}

TEST_CASE("NetWriter associates seed amounts with compartmented species",
          "[NetWriter][issue-142]") {
    auto model = parser::parseModel(R"(
begin compartments
    cyto 3 1.0
    nuc 3 1.0
end compartments
begin molecule types
    A(x)
end molecule types
begin seed species
    A(x)@cyto 2
    A(x)@nuc 7
end seed species
)");

    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    REQUIRE(network.species.size() == 2);

    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-compartment-seeds-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::ifstream input(outputPath);
    REQUIRE(input.good());
    const std::string output((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(outputPath);

    CHECK(output.find("@cyto::A(x) 2") != std::string::npos);
    CHECK(output.find("@nuc::A(x) 7") != std::string::npos);
}

TEST_CASE("NetWriter emits the live amount after seed species mutation",
          "[NetWriter][issue-272]") {
    auto model = parser::parseModel(R"(
begin parameters
    S0 100
end parameters
begin molecule types
    S(c~R)
end molecule types
begin seed species
    S(c~R) S0
end seed species
)");

    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    REQUIRE(network.species.size() == 1);
    network.species.get(0).setAmount(200.0);

    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-live-seed-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::ifstream input(outputPath);
    REQUIRE(input.good());
    const std::string output((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(outputPath);

    CHECK(output.find("S(c~R) 200\n") != std::string::npos);
    CHECK(output.find("S(c~R) S0\n") == std::string::npos);
}

TEST_CASE("NetWriter does not reuse a seed expression after a sub-tolerance mutation",
          "[NetWriter][issue-272]") {
    auto model = parser::parseModel(R"(
begin parameters
    S0 1
end parameters
begin molecule types
    S(c~R)
end molecule types
begin seed species
    S(c~R) S0
end seed species
)");

    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    REQUIRE(network.species.size() == 1);
    network.species.get(0).setAmount(1.0 + 5e-13);

    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-sub-tolerance-seed-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::ifstream input(outputPath);
    REQUIRE(input.good());
    const std::string output((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(outputPath);

    const auto speciesStart = output.find("begin species\n");
    REQUIRE(speciesStart != std::string::npos);
    const auto speciesEnd = output.find("end species", speciesStart);
    REQUIRE(speciesEnd != std::string::npos);
    std::istringstream speciesLines(
        output.substr(speciesStart, speciesEnd - speciesStart));
    std::string line;
    double exportedAmount = -1.0;
    while (std::getline(speciesLines, line)) {
        std::istringstream row(line);
        std::size_t index = 0;
        std::string pattern;
        double amount = 0.0;
        if (row >> index >> pattern >> amount && pattern == "S(c~R)") {
            exportedAmount = amount;
            break;
        }
    }
    REQUIRE(exportedAmount > 0.0);
    CHECK(exportedAmount == network.species.get(0).getAmount());
    CHECK(exportedAmount != 1.0);
    CHECK(output.find("S(c~R) S0\n") == std::string::npos);
}

TEST_CASE("NetWriter matches seed amount expressions by constant identity",
          "[NetWriter][issue-272]") {
    auto model = parser::parseModel(R"(
begin parameters
    dynamicAmount 1
    constantAmount 1
end parameters
begin molecule types
    S(c~R)
end molecule types
begin seed species
    S(c~R) dynamicAmount
    $S(c~R) constantAmount
end seed species
)");

    auto seedModel = parser::parseModel(R"(
begin parameters
    dynamicAmount 1
end parameters
begin molecule types
    S(c~R)
end molecule types
begin seed species
    S(c~R) dynamicAmount
end seed species
)");
    engine::NetworkGenerator generator(*seedModel);
    auto network = generator.generateNative();
    REQUIRE(network.species.size() == 1);
    auto constantGraph = network.species.get(0).getSpeciesGraph();
    network.species.setCheckIso(false);
    network.species.add(ast::Species(std::move(constantGraph), 1.0, true));

    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-constant-seed-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::ifstream input(outputPath);
    REQUIRE(input.good());
    const std::string output((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(outputPath);

    CHECK(output.find("S(c~R) dynamicAmount\n") != std::string::npos);
    CHECK(output.find("$S(c~R) constantAmount\n") != std::string::npos);
}

TEST_CASE("NetWriter preserves indexed and empty NET observable groups",
          "[NetWriter][issue-273]") {
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 2
    A().B() 7
end seed species
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    REQUIRE(network.species.size() == 2);
    const auto exactASpecies = std::find_if(
        network.species.all().begin(), network.species.all().end(),
        [](const ast::Species& species) {
            return species.getSpeciesGraph().toString() == "A()";
        });
    REQUIRE(exactASpecies != network.species.all().end());
    const auto exactAIndex = static_cast<std::size_t>(
        std::distance(network.species.all().begin(), exactASpecies));
    const auto otherSpeciesIndex = 1 - exactAIndex;

    ast::Observable indexed("selected", "Species", {});
    indexed.setIndexedSpeciesWeights(
        {{exactAIndex, 2.0}, {otherSpeciesIndex, 3.0}});
    model->addObservable(std::move(indexed));
    ast::Observable empty("absent", "Species", {});
    empty.setIndexedSpeciesWeights({});
    model->addObservable(std::move(empty));

    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-indexed-groups-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::ifstream input(outputPath);
    REQUIRE(input.good());
    const std::string output((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(outputPath);

    std::ostringstream expectedGroup;
    expectedGroup << "    1 selected ";
    for (std::size_t speciesIndex = 0; speciesIndex < network.species.size();
         ++speciesIndex) {
        if (speciesIndex != 0) expectedGroup << ',';
        expectedGroup << (speciesIndex == exactAIndex ? 2 : 3) << '*'
                      << speciesIndex + 1;
    }
    CHECK(output.find(expectedGroup.str()) != std::string::npos);
    CHECK(output.find("    2 absent \n") != std::string::npos);
}

TEST_CASE("NetWriter does not apply pattern symmetry factor to TotalRate", "[NetWriter]") {
    auto model = parser::parseModel(R"(
begin parameters
    k 0.75
end parameters
begin molecule types
    A()
    B()
    C()
end molecule types
begin seed species
    A() 1
    B() 2
end seed species
begin reaction rules
    A() + B() + B() -> C() k TotalRate
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-total-rate-" + std::to_string(suffix) + ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::string output;
    {
        std::ifstream input(outputPath);
        REQUIRE(input.good());
        output.assign(std::istreambuf_iterator<char>(input),
                      std::istreambuf_iterator<char>());
    }
    std::filesystem::remove(outputPath);

    CHECK(output.find("0.5*k") == std::string::npos);
    CHECK(output.find(" k #") != std::string::npos);
}

TEST_CASE("NetWriter preserves inline parameter comments from BNGL", "[NetWriter][issue-216]") {
    auto model = parser::parseModel(R"(
begin parameters
    k 2  # units=s-1
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 1
end seed species
begin reaction rules
    A() -> 0 k
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-writer-parameter-comment-" + std::to_string(suffix) + ".net");
    io::NetWriter::write(outputPath, *model, network);

    std::string output;
    {
        std::ifstream input(outputPath);
        REQUIRE(input.good());
        output.assign(std::istreambuf_iterator<char>(input),
                      std::istreambuf_iterator<char>());
    }
    std::filesystem::remove(outputPath);

    CHECK(output.find("    1 k 2  # units=s-1\n") != std::string::npos);
}

TEST_CASE("NetWriter keeps nested model-function rates dynamic", "[NetWriter]") {
    auto model = parser::parseModel(R"BNG(
begin parameters
    k 0.5
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules A_total A()
end observables
begin functions
    f() = A_total
end functions
begin reaction rules
    A() -> B() k * f()
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    const auto derived = io::NetWriter::buildDerivedRateParams(*model, network);
    REQUIRE(derived.size() == 1);
    const auto found = derived.find(model->getReactionRules().front().getRuleName());
    REQUIRE(found != derived.end());
    CHECK(found->second.asFunction);
}

TEST_CASE(
    "finite-network FunctionProduct rates use each reaction's local scopes",
    "[NetWriter][issue-162]") {
  auto model = parser::parseModel(R"BNG(
begin molecule types
    A(s~u~p)
    B()
end molecule types
begin seed species
    A(s~u) 1
    B() 1
end seed species
begin observables
    Molecules A_unphosphorylated A(s~u)
    Molecules A_phosphorylated A(s~p)
    Molecules B_total B()
end observables
begin functions
    fA(x) = A_unphosphorylated(x) + _pi - _pi
    fB(y) = B_total(y) + _e - _e
end functions
begin reaction rules
    %x::A(s~u) + %y::B() -> %x::A(s~p) + %y::B() FunctionProduct("fA(x)", "fB(y)")
end reaction rules
)BNG");

  REQUIRE(model != nullptr);
  engine::NetworkGenerator generator(*model);
  const auto network = generator.generateNative();
  REQUIRE(network.reactions.all().size() == 1);
  INFO(network.reactions.all().front().getRateLaw());

  const auto derived = io::NetWriter::buildDerivedRateParams(*model, network);
  REQUIRE(derived.size() == 1);
  const auto found =
      derived.find(model->getReactionRules().front().getRuleName());
  REQUIRE(found != derived.end());
  REQUIRE(found->second.perReactionRates.size() == 1);
  CHECK(found->second.perReactionRates.begin()->second.second == 1.0);

  engine::OdeIntegrator integrator(*model, network);
  std::vector<double> concentrations(network.species.size(), 0.0);
  std::vector<double> derivatives(network.species.size(), 0.0);
  for (const auto reactant : network.reactions.all().front().getReactants()) {
    concentrations[reactant] = 1.0;
  }
  integrator.derivs(0.0, concentrations.data(), derivatives.data());
  CHECK_THAT(
      derivatives[network.reactions.all().front().getReactants().front()],
      Catch::Matchers::WithinAbs(-1.0, 1e-12));

  const auto outputPath =
      std::filesystem::temp_directory_path() /
      ("bng3-function-product-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".net");
  io::NetWriter::write(outputPath, *model, network);
  std::ifstream input(outputPath);
  REQUIRE(input.good());
  const std::string output((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
  input.close();
  std::filesystem::remove(outputPath);
  CHECK(output.find("R1_local1 1") != std::string::npos);
  CHECK(output.find("R1_local1 #R1") != std::string::npos);
}

TEST_CASE("finite-network local functions can inspect product scopes",
          "[NetWriter][issue-132]") {
  auto model = parser::parseModel(R"BNG(
begin parameters
    k 1
    threshold 0.5
    p 0.1
end parameters
begin molecule types
    L(s)
    R(s)
end molecule types
begin seed species
    L(s!1).R(s!1) 1
end seed species
begin observables
    Molecules Rtot R()
end observables
begin functions
    large(x) = if(Rtot(x) > threshold, 1, 0)
    both_large(x,y) = FunctionProduct("large(x)", "large(y)")
end functions
begin reaction rules
    L(s!1).R(s!1) -> L(s!+)%x + R(s)%y k*if(both_large(x,y) > 0.5, p, 1.0)
end reaction rules
)BNG");

  REQUIRE(model != nullptr);
  engine::NetworkGenerator generator(*model);
  const auto network = generator.generateNative();
  REQUIRE(network.reactions.all().size() == 1);
  INFO(model->getReactionRules().front().getRates().front().toString());
  INFO(network.reactions.all().front().getRateLaw());
  INFO(model->getFunctions()[1].getExpression().toString());
  CHECK(network.reactions.all().front().getRateLaw().find("x::Rtot=0") !=
        std::string::npos);
  CHECK(network.reactions.all().front().getRateLaw().find("y::Rtot=1") !=
        std::string::npos);
  const auto derived = io::NetWriter::buildDerivedRateParams(*model, network);
  const auto found =
      derived.find(model->getReactionRules().front().getRuleName());
  REQUIRE(found != derived.end());
  REQUIRE(found->second.perReactionRates.size() == 1);
  CHECK(found->second.perReactionRates.begin()->second.second == 1.0);

  engine::OdeIntegrator integrator(*model, network);
  std::vector<double> concentrations(network.species.size(), 0.0);
  std::vector<double> derivatives(network.species.size(), 0.0);
  const auto &reaction = network.reactions.all().front();
  for (const auto reactant : reaction.getReactants())
    concentrations[reactant] = 1.0;
  integrator.derivs(0.0, concentrations.data(), derivatives.data());
  CHECK_THAT(derivatives[reaction.getReactants().front()],
             Catch::Matchers::WithinAbs(-1.0, 1e-12));

  const auto outputPath =
      std::filesystem::temp_directory_path() /
      ("bng3-product-local-function-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()) +
       ".net");
  io::NetWriter::write(outputPath, *model, network);
  std::ifstream input(outputPath);
  REQUIRE(input.good());
  const std::string output((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
  input.close();
  std::filesystem::remove(outputPath);
  CHECK(output.find("R1_local1 1") != std::string::npos);
  CHECK(output.find("R1_local1 #R1") != std::string::npos);
}

TEST_CASE("CVODE honors steady-state stopping", "[OdeOptions]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();

    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 10.0;
    options.nSteps = 10;
    options.steadyState = true;
    options.steadyStateTol = 100.0;

    const auto result = engine::OdeIntegrator(*model, network).integrate(options);

    REQUIRE(result.timePoints.size() < options.nSteps + 1);
    REQUIRE(result.timePoints.back() < options.tEnd);
}

TEST_CASE("SSA honors explicit sample times", "[OdeOptions]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();

    engine::OdeOptions options;
    options.method = "ssa";
    options.tStart = 0.0;
    options.tEnd = 10.0;
    options.nSteps = 1;
    options.seed = 42;
    options.sampleTimes = {0.0, 0.25, 1.5, 10.0};

    const auto result = engine::OdeIntegrator(*model, network).integrate(options);

    REQUIRE(result.timePoints == options.sampleTimes);
    REQUIRE(result.concentrations.size() == options.sampleTimes.size());
    REQUIRE(result.observables.size() == options.sampleTimes.size());
}

TEST_CASE("OdeIntegrator preserves multi-species derivative updates", "[OdeOptions]") {
    // Source-derived from akutuva21/bionetgen commit dd665873: compacting
    // large constant-reaction updates must preserve the complete stoichiometric
    // derivative, including multiple reactants and products.
    ast::Model model;
    engine::GeneratedNetwork network;
    network.species.setCheckIso(false);

    for (double amount : {3.0, 4.0, 0.0, 0.0}) {
        ast::SpeciesGraph graph;
        network.species.add(ast::Species(graph, amount));
    }

    // Cross the source port's compact-reaction threshold while retaining a
    // two-reactant, two-product update shape representative of generated
    // networks.
    for (std::size_t i = 0; i < 512; ++i) {
        network.reactions.add(ast::Rxn(
            "R" + std::to_string(i), {0, 1}, {2, 3}, "2.0", 1.0,
            "rule" + std::to_string(i)));
    }

    engine::OdeIntegrator integrator(model, network);
    double state[] = {3.0, 4.0, 0.0, 0.0};
    double derivatives[] = {0.0, 0.0, 0.0, 0.0};
    integrator.derivs(0.0, state, derivatives);

    constexpr double expectedRate = 2.0 * 3.0 * 4.0 * 512.0;
    REQUIRE_THAT(derivatives[0], Catch::Matchers::WithinAbs(-expectedRate, 1e-12));
    REQUIRE_THAT(derivatives[1], Catch::Matchers::WithinAbs(-expectedRate, 1e-12));
    REQUIRE_THAT(derivatives[2], Catch::Matchers::WithinAbs(expectedRate, 1e-12));
    REQUIRE_THAT(derivatives[3], Catch::Matchers::WithinAbs(expectedRate, 1e-12));
}

TEST_CASE("Batch SSA returns one species row per output time on every backend",
          "[OdeOptions][BatchSSA]") {
    // OdeResult::concentrations and batchStdDevs are documented as
    // [timeIndex][speciesIndex] and are walked in lockstep with timePoints by
    // every consumer: writeOutputFiles indexes concentrations[step] for step up
    // to timePoints.size() (the .cdat row count), save_progress does the same,
    // and the Python binding shapes them as an (n_steps, n_species) array.
    // integrateBatchSSA's GPU branch used to fill them from
    // BatchSsaMetrics::meanSpecies, which detail::fillDoubleFields collapses to
    // a single final-state row, so crossing the GPU threshold silently changed
    // the result's shape and overran the .cdat writer.  A GPU backend can only
    // be selected on a machine with a compiled-in device, so this pins the
    // contract for both selections: "none" must reach the CPU pool directly,
    // and "auto" must produce the same grid whether it takes the GPU branch or
    // rejects it -- never a one-row grid.
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();

    constexpr std::size_t kBatch = 8;
    constexpr std::size_t kSteps = 4;

    auto runBatch = [&](const std::string& gpuBackend) {
        engine::OdeOptions options;
        options.method = "ssa";
        options.tStart = 0.0;
        options.tEnd = 4.0;
        options.nSteps = kSteps;
        options.seed = 7;
        options.batchSize = kBatch;
        options.batchGpuPreferred = true;
        options.batchGpuBackend = gpuBackend;
        return engine::OdeIntegrator(*model, network).integrate(options);
    };

    const engine::OdeResult cpuResult = runBatch("none");
    const engine::OdeResult autoResult = runBatch("auto");

    REQUIRE(cpuResult.batchSize == kBatch);
    REQUIRE(autoResult.batchSize == kBatch);

    // Both backend selections must agree on shape with each other.
    REQUIRE(autoResult.concentrations.size() == cpuResult.concentrations.size());
    REQUIRE(autoResult.batchStdDevs.size() == cpuResult.batchStdDevs.size());
    REQUIRE(autoResult.observables.size() == cpuResult.observables.size());
    REQUIRE(autoResult.batchObsStdDevs.size() == cpuResult.batchObsStdDevs.size());

    const std::size_t nSpecies = network.species.size();
    for (const engine::OdeResult* result : {&cpuResult, &autoResult}) {
        const std::size_t expectedRows = kSteps + 1;
        REQUIRE(result->timePoints.size() == expectedRows);
        REQUIRE(result->concentrations.size() == expectedRows);
        REQUIRE(result->batchStdDevs.size() == expectedRows);
        REQUIRE(result->observables.size() == expectedRows);
        REQUIRE(result->batchObsStdDevs.size() == expectedRows);
        for (std::size_t t = 0; t < expectedRows; ++t) {
            REQUIRE(result->concentrations[t].size() == nSpecies);
            REQUIRE(result->batchStdDevs[t].size() == nSpecies);
        }
    }
}

TEST_CASE("ParameterList re-evaluates a time-dependent parameter at each t",
          "[OdeOptions][Parameters]") {
    // A parameter whose expression reads `time` is a function of t, so it must
    // not be memoized.  Caching it froze the value at whatever t was evaluated
    // first -- t=0 during model construction -- and left a time-dependent
    // decay rate stuck at zero for the whole run.
    auto model = parser::parseModel(R"(
begin parameters
    kbase 1.0
    k time*kbase
    kDerived k+1
    kConst 2.0
end parameters
)");
    REQUIRE(model != nullptr);
    auto& parameters = model->getParameters();
    parameters.evaluateAll(0.0);

    CHECK_THAT(parameters.evaluate("k", 0.0), Catch::Matchers::WithinAbs(0.0, 1e-12));
    CHECK_THAT(parameters.evaluate("k", 2.0), Catch::Matchers::WithinAbs(2.0, 1e-12));
    CHECK_THAT(parameters.evaluate("k", 5.0), Catch::Matchers::WithinAbs(5.0, 1e-12));

    // Time-dependence is transitive: kDerived reads k, so it tracks t as well.
    CHECK_THAT(parameters.evaluate("kDerived", 2.0), Catch::Matchers::WithinAbs(3.0, 1e-12));
    CHECK_THAT(parameters.evaluate("kDerived", 5.0), Catch::Matchers::WithinAbs(6.0, 1e-12));

    // A time-independent parameter must still return the same value at any t;
    // that is the memo the rate-evaluation hot path depends on.
    CHECK_THAT(parameters.evaluate("kConst", 0.0), Catch::Matchers::WithinAbs(2.0, 1e-12));
    CHECK_THAT(parameters.evaluate("kConst", 100.0), Catch::Matchers::WithinAbs(2.0, 1e-12));
}

TEST_CASE("finite-network rates distinguish species and molecule local scopes",
          "[NetWriter][LocalScope]") {
    const auto localRateFor = [](const std::string& reactant,
                                 const std::string& product) {
        auto model = parser::parseModel(R"BNG(
begin molecule types
    A(s~u~p)
    I(i)
end molecule types
begin seed species
    A(s~u!1).I(i!1) 1
end seed species
begin observables
    Molecules I_total I()
end observables
begin functions
    f(x) = I_total(x)
end functions
begin reaction rules
)BNG" + reactant + " -> " + product + R"BNG( f(x)
end reaction rules
)BNG");
        REQUIRE(model != nullptr);

        engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        REQUIRE(network.reactions.all().size() == 1);
        const auto derived = io::NetWriter::buildDerivedRateParams(*model, network);
        REQUIRE(derived.size() == 1);
        const auto found = derived.find(model->getReactionRules().front().getRuleName());
        REQUIRE(found != derived.end());
        REQUIRE(found->second.perReactionRates.size() == 1);
        return found->second.perReactionRates.begin()->second.second;
    };

    CHECK(localRateFor("    %x:A(s~u!1).I(i!1)",
                       "A(s~p!1).I(i!1)") == 1.0);
    CHECK(localRateFor("    A%x(s~u!1).I(i!1)",
                       "A%x(s~p!1).I(i!1)") == 0.0);
}

TEST_CASE("NetWriter evaluated parameters round trip binary64 values",
          "[NetWriter][Precision]") {
    auto model = parseDecayModel();
    const double expected = -9.221848749616356;
    model->getParameters().add(ast::Parameter("precise", ast::Expression::number(expected)));
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    const auto outputPath = std::filesystem::temp_directory_path() /
        ("bng3-net-parameter-precision-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".net");
    io::NetWriter::write(outputPath, *model, network);
    std::ifstream input(outputPath);
    REQUIRE(input.good());
    std::string line;
    bool found = false;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::size_t index;
        std::string name;
        double value;
        if (fields >> index >> name >> value && name == "precise") {
            found = true;
            CHECK(value == expected);
        }
    }
    input.close();
    std::filesystem::remove(outputPath);
    CHECK(found);
}

TEST_CASE("CVODE executes recurring native events between output times", "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "reset";
    event.trigger = ast::Expression::binary("<=", ast::Expression::identifier("Xtot"),
                                           ast::Expression::number(50));
    event.assignments.push_back({"Xtot", ast::Expression::number(100)});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 20;
    options.nSteps = 1;
    const auto result = integrator.integrate(options);
    REQUIRE(result.timePoints.size() == 2);
    REQUIRE(result.observables.back().size() == 1);
    CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinRel(400 * std::exp(-2.0), 2e-6));
    const auto repeated = integrator.integrate(options);
    CHECK(repeated.observables == result.observables);
}

TEST_CASE("CVODE defers a native event until its delay elapses", "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "reset";
    // A strict trigger needs no monotone proof: the root function is positive
    // exactly where the trigger holds.
    event.trigger = ast::Expression::binary("<", ast::Expression::identifier("Xtot"),
                                           ast::Expression::number(50));
    event.delay = ast::Expression::number(10.0);
    event.assignments.push_back({"Xtot", ast::Expression::number(100)});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 20.0;
    options.nSteps = 1;
    const auto result = integrator.integrate(options);
    REQUIRE(result.timePoints.size() == 2);
    // X decays as 100 * exp(-0.1 t) and crosses 50 at t = log(2) / 0.1.  The
    // assignment runs ten seconds later, so the reported value at t = 20 is
    // the reset value decayed for the remaining time.
    const double crossing = std::log(2.0) / 0.1;
    const double expected = 100 * std::exp(-0.1 * (20.0 - (crossing + 10.0)));
    CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinRel(expected, 1e-6));
}

TEST_CASE("CVODE evaluates a dynamic native event delay at trigger time",
          "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "dynamic_delay";
    event.trigger = ast::Expression::binary(
        ">", ast::Expression::identifier("time"), ast::Expression::number(1.0));
    event.delay = ast::Expression::binary(
        "/",
        ast::Expression::binary("-", ast::Expression::number(100.0),
                                ast::Expression::identifier("Xtot")),
        ast::Expression::number(100.0));
    event.assignments.push_back({"Xtot", ast::Expression::number(100.0)});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 2.0;
    options.nSteps = 40;
    const auto result = integrator.integrate(options);

    REQUIRE(result.timePoints.size() == 41);
    REQUIRE(result.observables.size() == result.timePoints.size());
    CHECK(result.observables[21][0] < 95.0); // before trigger-time delay expires
    CHECK(result.observables[23][0] > 95.0);  // after execution at about t=1.1
}

TEST_CASE("CVODE keeps a delayed native event on its trigger-time values",
          "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "snapshot";
    event.trigger = ast::Expression::binary("<", ast::Expression::identifier("Xtot"),
                                           ast::Expression::number(50));
    event.delay = ast::Expression::number(1.0);
    event.useValuesFromTriggerTime = true;
    // The assignment records the value the trigger saw, not the value at the
    // execution instant.
    event.assignments.push_back({"Xtot", ast::Expression::number(0)});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 20.0;
    options.nSteps = 1;
    const auto result = integrator.integrate(options);
    REQUIRE(result.observables.back().size() == 1);
    // The reset to zero happens one second after the crossing, so the value
    // reported at t = 20 is the zero that was written at the execution time.
    CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("CVODE reevaluates pending native event priorities at execution time",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(R"(
begin molecule types
    S()
    O()
end molecule types
begin seed species
    S() 0
    O() 0
end seed species
begin observables
    Molecules Signal S()
    Molecules Result O()
end observables
begin bng3_events version 1
    event "raise_signal"
        trigger: time >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: false
        delay: 1
        priority: 100
        assignment: Signal = 10
    end event
    event "set_first"
        trigger: time >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: false
        delay: 1
        priority: 10 - Signal + time
        assignment: Result = 1
    end event
    event "set_last"
        trigger: time >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: false
        delay: 1
        priority: 5 + Signal - time
        assignment: Result = 2
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 3.0;
    options.nSteps = 3;

    const auto result = integrator.integrate(options);

    REQUIRE(result.observables.back().size() == 2);
    // All three events are due at t=2.  raise_signal executes first and
    // changes the remaining priorities to 2 and 13, so set_last precedes
    // set_first.  Evaluating priorities at trigger time or only once before
    // the first assignment would instead leave set_first ahead of set_last.
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(1.0, 1e-12));
}

TEST_CASE("CVODE executes a delayed event for a conjunction of state roots",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(R"(
begin molecule types
    K()
end molecule types
begin seed species
    K() 1
end seed species
begin observables
    Molecules k1_amt K()
end observables
begin functions
    __rate_rule__k1() = 1
end functions
begin reaction rules
    __rate_rule_k1: 0 -> K() __rate_rule__k1() TotalRate
end reaction rules
begin bng3_events version 1
    event "reset"
        trigger: (k1_amt > 3.5) && (k1_amt < 4)
        initial_value: true
        persistent: true
        use_values_from_trigger_time: true
        delay: 1.1
        assignment: k1_amt = 1
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 10.0;
    options.nSteps = 10;

    const auto result = integrator.integrate(options);

    REQUIRE(result.observables.size() == 11);
    CHECK_THAT(result.observables[4][0], Catch::Matchers::WithinAbs(1.4, 1e-8));
}

TEST_CASE("CVODE rejects a nonfinite dynamic native event priority",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(R"(
begin molecule types
    S()
    O()
end molecule types
begin seed species
    S() 1e200
    O() 0
end seed species
begin observables
    Molecules Signal S()
    Molecules Result O()
end observables
begin bng3_events version 1
    event "overflowing_priority"
        trigger: time > 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: false
        delay: 1
        priority: Signal * Signal
        assignment: Result = 1
    end event
    event "finite_priority"
        trigger: time > 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: false
        delay: 1
        priority: 1
        assignment: Result = 2
    end event
end bng3_events
)");
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 3.0;
    options.nSteps = 3;

    REQUIRE_THROWS_WITH(
        integrator.integrate(options),
        Catch::Matchers::ContainsSubstring("bng3_events expression is nonfinite"));
}

TEST_CASE("CVODE executes a native trigger that rises from the initial root",
          "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "rising";
    // The strict surface is exactly zero at tStart and rises immediately.
    event.trigger = ast::Expression::binary(">", ast::Expression::identifier("time"),
                                            ast::Expression::number(0));
    event.assignments.push_back({"Xtot", ast::Expression::number(1)});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 1;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    REQUIRE_FALSE(result.concentrations.empty());
    CHECK_THAT(result.concentrations.back().front(),
               Catch::Matchers::WithinAbs(std::exp(-0.1), 2e-6));
}

TEST_CASE("CVODE carries a non-finite native event assignment to output",
          "[OdeOptions][Events]") {
    auto model = parseDecayModel();
    ast::Event event;
    event.id = "assign_nan";
    event.trigger = ast::Expression::binary(
        ">=", ast::Expression::identifier("time"), ast::Expression::number(1.0));
    event.useValuesFromTriggerTime = false;
    event.assignments.push_back(
        {"Xtot", ast::Expression::number(std::numeric_limits<double>::quiet_NaN())});
    model->setEventFormatVersion(1);
    model->addEvent(std::move(event));
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 2;

    const auto result = engine::OdeIntegrator(*model, network).integrate(options);

    REQUIRE(result.observables.size() == 3);
    CHECK(std::isnan(result.observables.back().front()));
}

TEST_CASE("OdeIntegrator recovers after late stop condition failure", "[OdeOptions][Lifecycle]") {
    auto model = parseDecayModel();
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 2;
    // Lazy if succeeds at t=0, then throws after CVODE allocated its state.
    options.stopIf = "if(time > 0, missing_name, 0)";
    REQUIRE_THROWS_WITH(
        engine::OdeIntegrator(*model, network).integrate(options),
        Catch::Matchers::ContainsSubstring("Unknown parameter 'missing_name'"));
    options.stopIf.clear();
    const auto recovered = engine::OdeIntegrator(*model, network).integrate(options);
    auto freshModel = parseDecayModel();
    engine::NetworkGenerator freshGenerator(*freshModel);
    auto freshNetwork = freshGenerator.generateNative();
    const auto fresh = engine::OdeIntegrator(*freshModel, freshNetwork).integrate(options);
    CHECK(recovered.timePoints == fresh.timePoints);
    CHECK(recovered.concentrations == fresh.concentrations);
    // The existing ASan job runs this test alone with leak detection enabled.
    // Functional recovery does not itself demonstrate native resource cleanup.
}

namespace {

const char* kDiscreteTriggerModel = R"(
begin molecule types
    Reset()
    Tick()
    Complete()
end molecule types
begin seed species
    Reset() 0
    Tick() 0
    Complete() 0
end seed species
begin observables
    Molecules reset Reset()
    Molecules ticks Tick()
    Molecules complete Complete()
end observables
begin bng3_events version 1
    event "tick"
        trigger: time >= reset + 0.01
        initial_value: false
        persistent: false
        use_values_from_trigger_time: true
        priority: 10
        assignment: reset = time
        assignment: ticks = ticks + 1
    end event
    event "complete_after_sixteen_ticks"
        trigger: floor(ticks / 16) >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 5
        assignment: complete = 1
    end event
end bng3_events
)";

} // namespace

TEST_CASE("CVODE re-tests a trigger over species that only events change",
          "[OdeOptions][Events]") {
    // Issue #157 (semantic/00966 reduced): no reaction changes `ticks`, so
    // floor(ticks / 16) >= 1 is piecewise constant and has no continuous
    // root.  It becomes true when the sixteenth tick at t = 0.16 assigns
    // ticks = 16, and the re-test after that execution fires it at once.
    // libRoadRunner on the SBML source: complete = 0 at t = 0.085 and 1 at
    // t = 0.165.
    auto model = parser::parseModel(kDiscreteTriggerModel);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.165;
    options.nSteps = 33;
    const auto result = integrator.integrate(options);
    REQUIRE(result.timePoints.size() == result.observables.size());
    std::size_t middleRow = result.timePoints.size();
    for (std::size_t row = 0; row < result.timePoints.size(); ++row) {
        if (std::abs(result.timePoints[row] - 0.085) < 1e-9) middleRow = row;
    }
    REQUIRE(middleRow < result.timePoints.size());
    const auto& middle = result.observables[middleRow];  // t = 0.085
    const auto& last = result.observables.back();        // t = 0.165
    CHECK_THAT(middle[1], Catch::Matchers::WithinAbs(8.0, 1e-9));
    CHECK_THAT(middle[2], Catch::Matchers::WithinAbs(0.0, 1e-9));
    CHECK_THAT(last[0], Catch::Matchers::WithinAbs(0.16, 1e-9));
    CHECK_THAT(last[1], Catch::Matchers::WithinAbs(16.0, 1e-9));
    CHECK_THAT(last[2], Catch::Matchers::WithinAbs(1.0, 1e-9));
}

TEST_CASE("CVODE re-tests discrete triggers with an identically zero reaction rate",
          "[OdeOptions][Events]") {
    std::string source(kDiscreteTriggerModel);
    const auto events = source.find("begin bng3_events");
    REQUIRE(events != std::string::npos);
    source.insert(events, R"(
begin functions
    zero_rate() = 0
end functions
begin reaction rules
    0 -> Tick() zero_rate() TotalRate
end reaction rules
)");
    auto model = parser::parseModel(source);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.165;
    options.nSteps = 33;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    REQUIRE_FALSE(result.observables.empty());
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(16.0, 1e-9));
    CHECK_THAT(result.observables.back()[2], Catch::Matchers::WithinAbs(1.0, 1e-9));
}

TEST_CASE("CVODE does not classify a mutable zero rate as discrete",
          "[OdeOptions][Events]") {
    std::string source(kDiscreteTriggerModel);
    source.insert(0, "begin parameters\n  k 0\nend parameters\n");
    const auto tickAssignment = source.find("assignment: ticks = ticks + 1");
    REQUIRE(tickAssignment != std::string::npos);
    source.insert(tickAssignment, "assignment: k = 1\n        ");
    const auto events = source.find("begin bng3_events");
    REQUIRE(events != std::string::npos);
    source.insert(events, R"(
begin functions
    variable_rate() = k
end functions
begin reaction rules
    0 -> Tick() variable_rate() TotalRate
end reaction rules
)");
    auto model = parser::parseModel(source);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.165;
    options.nSteps = 33;
    REQUIRE_THROWS_WITH(engine::OdeIntegrator(*model, network).integrate(options),
                        Catch::Matchers::ContainsSubstring("trigger requires"));
}

TEST_CASE("CVODE executes recurring event at the final sample time",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(kDiscreteTriggerModel);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 100;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    REQUIRE_FALSE(result.observables.empty());
    CAPTURE(result.observables.back()[0]);
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(100.0, 1e-9));
}

TEST_CASE("CVODE recurring clocks retain their phase across output grids",
          "[OdeOptions][Events]") {
    const auto steps = GENERATE(1, 7, 100);
    auto model = parser::parseModel(kDiscreteTriggerModel);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 10.0;
    options.nSteps = steps;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(result.observables.back()[0] == 10.0);
    CHECK(result.observables.back()[1] == 1000.0);
}

TEST_CASE("CVODE never advances a genuinely later recurring clock",
          "[OdeOptions][Events]") {
    const auto laterPeriod = GENERATE("0.010000000000001", "0.010000000000000002");
    std::string source(kDiscreteTriggerModel);
    const auto period = source.find("reset + 0.01");
    REQUIRE(period != std::string::npos);
    source.replace(period, std::string("reset + 0.01").size(),
                   std::string("reset + ") + laterPeriod);
    auto model = parser::parseModel(source);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 100;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(result.observables.back()[1] == 99.0);
}

TEST_CASE("CVODE recurring clocks preserve phase in a new continuing integrator",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(kDiscreteTriggerModel);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.333;
    options.nSteps = 7;
    const auto first = engine::OdeIntegrator(*model, network).integrate(options);
    REQUIRE(first.observables.back()[1] == 33.0);
    options.tStart = 0.333;
    options.tEnd = 1.0;
    options.continueSimulation = true;
    const auto second = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(second.observables.back()[0] == 1.0);
    CHECK(second.observables.back()[1] == 100.0);
}

TEST_CASE("CVODE recurring clocks cancel competing nonpersistent events",
          "[OdeOptions][Events]") {
    std::string source(kDiscreteTriggerModel);
    const auto begin = source.find("    event \"tick\"");
    const auto end = source.find("    end event", begin) +
        std::string("    end event").size();
    std::string other = source.substr(begin, end - begin);
    other.replace(other.find("\"tick\""), 6, "\"other\"");
    source.insert(end, "\n" + other);
    auto model = parser::parseModel(source);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 1.0;
    options.nSteps = 7;
    options.seed = 73;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(result.observables.back()[0] == 1.0);
    CHECK(result.observables.back()[1] == 100.0);
}

TEST_CASE("CVODE recurring clocks respect initialValue at a late start",
          "[OdeOptions][Events]") {
    const bool initiallyTrue = GENERATE(false, true);
    std::string source(kDiscreteTriggerModel);
    if (initiallyTrue) {
        const auto initial = source.find("initial_value: false");
        source.replace(initial, std::string("initial_value: false").size(),
                       "initial_value: true");
    }
    auto model = parser::parseModel(source);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tStart = 0.1;
    options.tEnd = 0.2;
    options.nSteps = 3;
    const auto result = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(result.observables.back()[1] == (initiallyTrue ? 0.0 : 11.0));
}

TEST_CASE("CVODE reports an unrepresentable periodic event instant",
          "[OdeOptions][Events]") {
    std::string source(kDiscreteTriggerModel);
    source.replace(source.find("Reset() 0"), std::string("Reset() 0").size(),
                   "Reset() 1e16");
    auto model = parser::parseModel(source);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tStart = 1e16;
    options.tEnd = 1e16 + 4;
    options.nSteps = 1;
    CHECK_THROWS_WITH(engine::OdeIntegrator(*model, network).integrate(options),
                      Catch::Matchers::ContainsSubstring("below time precision"));
}

TEST_CASE("CVODE recurring clock re-tests an external reset intervention",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(kDiscreteTriggerModel);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.5;
    options.nSteps = 1;
    const auto first = engine::OdeIntegrator(*model, network).integrate(options);
    REQUIRE(first.observables.back()[1] == 50.0);
    // Preserve the completed counter while moving only the clock reset.
    for (std::size_t i = 0; i < network.species.size(); ++i) {
        network.species.get(i).setAmount(first.concentrations.back()[i]);
    }
    network.species.get(0).setAmount(0.0);
    options.tStart = 0.5;
    options.tEnd = 1.0;
    options.continueSimulation = true;
    const auto second = engine::OdeIntegrator(*model, network).integrate(options);
    CHECK(second.observables.front()[1] == 51.0);
    CHECK(second.observables.back()[1] == 101.0);
}

TEST_CASE("CVODE re-tests arithmetic triggers over species that only events change",
          "[OdeOptions][Events]") {
    auto model = parser::parseModel(R"(
begin model
begin molecule types
    Reset()
    Tick()
    Complete()
end molecule types
begin seed species
    Reset() 0
    Tick() 0
    Complete() 0
end seed species
begin observables
    Molecules reset Reset()
    Molecules ticks Tick()
    Molecules complete Complete()
end observables
begin bng3_events version 1
    event "tick"
        trigger: time >= reset + 0.01
        initial_value: false
        persistent: false
        use_values_from_trigger_time: true
        priority: 10
        assignment: reset = time
        assignment: ticks = ticks + 1
    end event
    event "complete_after_sixteen_ticks"
        trigger: ticks / 16 >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 5
        assignment: complete = 1
    end event
end bng3_events
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions options;
    options.method = "cvode";
    options.tEnd = 0.165;
    options.nSteps = 33;

    const auto result = integrator.integrate(options);
    REQUIRE_FALSE(result.observables.empty());
    const auto& last = result.observables.back();
    CHECK_THAT(last[1], Catch::Matchers::WithinAbs(16.0, 1e-9));
    CHECK_THAT(last[2], Catch::Matchers::WithinAbs(1.0, 1e-9));
}

TEST_CASE("a composite trigger over continuously changing species stays refused",
          "[OdeOptions][Events]") {
    // floor(b * 2) jumps while B is produced by a reaction; it has neither a
    // continuous root nor the event-only dependency that lets the runtime
    // re-test it at event executions, so the runtime refuses it.
    auto model = parser::parseModel(R"(
begin molecule types
    A()
    B()
    X()
end molecule types
begin seed species
    A() 1
    X() 0
end seed species
begin observables
    Molecules b B()
    Molecules x X()
end observables
begin reaction rules
    fire: A() -> B() 1
end reaction rules
begin bng3_events version 1
    event "jump"
        trigger: floor(b * 2) >= 1
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        assignment: x = 1
    end event
end bng3_events
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    CHECK_THROWS_AS(engine::OdeIntegrator(*model, network), std::runtime_error);
}

TEST_CASE("SSA executes affine time triggers and cancels non-persistent delayed events",
          "[ssa][events]") {
    const std::string source = R"(
begin molecule types
    X()
    Y()
end molecule types
begin seed species
    X() 0
    Y() 0
end seed species
begin observables
    Molecules x X()
    Molecules y Y()
end observables
begin bng3_events version 1
    event "window_persistent"
        trigger: (time >= 1) && (time <= 2)
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        delay: 2
        assignment: x = 5
    end event
    event "window_nonpersistent"
        trigger: (time >= 1) && (time <= 2)
        initial_value: false
        persistent: false
        use_values_from_trigger_time: true
        delay: 2
        assignment: y = 7
    end event
end bng3_events
)";
    auto model = parser::parseModel(source);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions opts;
    opts.method = "ssa";
    opts.tStart = 0.0;
    opts.tEnd = 4.0;
    opts.nSteps = 8;
    opts.seed = 42;
    const auto result = integrator.integrate(opts);
    REQUIRE(result.observables.size() == 9);
    // Persistent event executes at t = 3 (delay 2 after t = 1).
    CHECK_THAT(result.observables[4][0], Catch::Matchers::WithinAbs(0.0, 1e-12));  // t = 2.0
    CHECK_THAT(result.observables[6][0], Catch::Matchers::WithinAbs(5.0, 1e-12));  // t = 3.0
    CHECK_THAT(result.observables[8][0], Catch::Matchers::WithinAbs(5.0, 1e-12));  // t = 4.0
    // Non-persistent event was cancelled when the window closed at t = 2+.
    CHECK_THAT(result.observables[8][1], Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("SSA breaks equal-priority simultaneous event ties randomly using the run seed",
          "[ssa][events]") {
    const std::string source = R"(
begin molecule types
    W()
end molecule types
begin seed species
    W() 0
end seed species
begin observables
    Molecules w W()
end observables
begin bng3_events version 1
    event "first"
        trigger: time >= 0.5
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 3
        assignment: w = 1
    end event
    event "second"
        trigger: time >= 0.5
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        priority: 3
        assignment: w = 2
    end event
end bng3_events
)";
    auto model = parser::parseModel(source);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);

    auto runSeed = [&](unsigned int seed) {
        engine::OdeOptions opts;
        opts.method = "ssa";
        opts.tStart = 0.0;
        opts.tEnd = 1.0;
        opts.nSteps = 2;
        opts.seed = seed;
        return integrator.integrate(opts).observables.back()[0];
    };

    // Fixed seed is deterministic.
    CHECK_THAT(runSeed(99), Catch::Matchers::WithinAbs(runSeed(99), 1e-12));
    int countOne = 0;
    int countTwo = 0;
    for (unsigned int s = 1; s <= 40; ++s) {
        const double val = runSeed(s);
        if (val == 1.0) ++countOne;
        else if (val == 2.0) ++countTwo;
    }
    CHECK(countOne + countTwo == 40);
    CHECK(countOne >= 10);
    CHECK(countTwo >= 10);
}

TEST_CASE("SSA evaluates state triggers on jumps and cancels non-persistent events on intermediate jumps",
          "[ssa][events]") {
    const std::string source = R"(
begin parameters
    k 5
end parameters
begin molecule types
    A()
    P()
    NP()
end molecule types
begin seed species
    A() 20
    P() 0
    NP() 0
end seed species
begin observables
    Molecules a A()
    Molecules p P()
    Molecules np NP()
end observables
begin reaction rules
    decay: A() -> 0 k
end reaction rules
begin bng3_events version 1
    event "persist_delay"
        trigger: (a <= 15) && (a >= 14)
        initial_value: false
        persistent: true
        use_values_from_trigger_time: true
        delay: 0.5
        assignment: p = a
    end event
    event "nonpersist_delay"
        trigger: (a <= 15) && (a >= 14)
        initial_value: false
        persistent: false
        use_values_from_trigger_time: true
        delay: 0.5
        assignment: np = a
    end event
end bng3_events
)";
    auto model = parser::parseModel(source);
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    engine::OdeOptions opts;
    opts.method = "ssa";
    opts.tStart = 0.0;
    opts.tEnd = 2.0;
    opts.nSteps = 4;
    opts.seed = 17;
    const auto result = integrator.integrate(opts);
    // By t = 2 with k = 5, A decays rapidly through [14, 15] to near 0 well
    // before the 0.5 delay elapses.  The persistent event snapshots A = 15 and
    // fires; the non-persistent event is cancelled when A drops below 14.
    CHECK_THAT(result.observables.back()[1], Catch::Matchers::WithinAbs(15.0, 1e-12));
    CHECK_THAT(result.observables.back()[2], Catch::Matchers::WithinAbs(0.0, 1e-12));
}

TEST_CASE("OdeIntegrator compound MM rejects duplicate substrate beyond second reactant",
          "[OdeOptions][rate-law]") {
    auto model = parser::parseModel(R"(
begin parameters
  kcat 1.0
  Km 10.0
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 10
  B() 5
  C() 0
end seed species
begin functions
  r_mm() = 0.01 + MM(kcat, Km)
end functions
begin reaction rules
  A() + B() + A() -> C() r_mm()
end reaction rules
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    CHECK_THROWS_WITH(engine::OdeIntegrator(*model, network),
                      Catch::Matchers::ContainsSubstring("identical substrate and enzyme"));
}

TEST_CASE("timeUnits = minute scales SSA triggers, PeriodicEventClock, and TFUN step knots",
          "[OdeOptions][Events][Units]") {
    {
        auto model = parser::parseModel(R"(
begin model
  setOption("units", "permissive")
  begin units
    timeUnits = minute
  end units
  begin molecule types
    Reset()
    Tick()
  end molecule types
  begin seed species
    Reset() 0
    Tick() 0
  end seed species
  begin observables
    Molecules reset Reset()
    Molecules ticks Tick()
  end observables
  begin bng3_events version 1
    event "tick"
      trigger: time >= reset + 0.5
      initial_value: false
      persistent: false
      use_values_from_trigger_time: true
      assignment: reset = time
      assignment: ticks = ticks + 1
    end event
  end bng3_events
end model
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        auto network = generator.generateNative();
        for (const std::string& method : {"cvode", "ssa"}) {
            CAPTURE(method);
            engine::OdeIntegrator integrator(*model, network);
            engine::OdeOptions opts;
            opts.method = method;
            opts.tEnd = 120.0;
            opts.nSteps = 4;
            opts.seed = 1;
            const auto result = integrator.integrate(opts);
            REQUIRE(result.observables.size() == 5);
            for (std::size_t step = 0; step <= 4; ++step) {
                CHECK_THAT(result.observables[step][0],
                           Catch::Matchers::WithinAbs(0.5 * static_cast<double>(step), 1e-12));
                CHECK_THAT(result.observables[step][1],
                           Catch::Matchers::WithinAbs(static_cast<double>(step), 1e-12));
            }
        }
    }

    {
        auto model = parser::parseModel(R"(
begin model
  setOption("units", "permissive")
  begin units
    timeUnits = minute
  end units
  begin molecule types
    A()
  end molecule types
  begin seed species
    A() 0
  end seed species
  begin observables
    Molecules A_obs A()
  end observables
  begin functions
    pulse() = tfun([0, 1, 1.01, 2], [0, 100, 0, 0], time, method=>"step")
    f_out() = pulse()
  end functions
  begin reaction rules
    0 -> A() pulse()
  end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        engine::OdeIntegrator integrator(*model, network);
        engine::OdeOptions opts;
        opts.method = "cvode";
        opts.tEnd = 120.0;
        opts.nSteps = 2;
        const auto result = integrator.integrate(opts);
        REQUIRE(result.observables.size() == 3);
        REQUIRE(result.functions.size() == 3);
        // Active for 0.01 min = 0.6 s at rate 100 => A(120 s) = 60.0.
        CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinAbs(60.0, 1e-4));
        CHECK_THAT(result.functions[0][0], Catch::Matchers::WithinAbs(0.0, 1e-12));
        CHECK_THAT(result.functions[1][0], Catch::Matchers::WithinAbs(100.0, 1e-12));
        CHECK_THAT(result.functions[2][0], Catch::Matchers::WithinAbs(0.0, 1e-12));
    }
}

TEST_CASE("CVODE isolates clock-expression TFUN step knots and reciprocal pole discontinuities",
          "[OdeOptions][Events][Knots]") {
    {
        auto model = parser::parseModel(R"(
begin model
begin molecule types
  A()
end molecule types
begin seed species
  A() 0
end seed species
begin observables
  Molecules A_obs A()
end observables
begin functions
  pulse() = tfun([0, 1, 1.00001, 100], [0, 1e5, 0, 0], time - 49, method=>"step")
end functions
begin reaction rules
  0 -> A() pulse()
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        engine::OdeOptions opts;
        opts.method = "cvode";
        opts.tEnd = 100.0;
        opts.nSteps = 1;
        const auto result = engine::OdeIntegrator(*model, network).integrate(opts);
        CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinAbs(1.0, 1e-5));
    }

    for (const std::string& expr : {"1 / (time - 1) > 1000", "(time - 1)^(-1) > 1000"}) {
        CAPTURE(expr);
        auto model = parser::parseModel(
            "begin model\n"
            "begin molecule types\n  A()\n  B()\nend molecule types\n"
            "begin seed species\n  A() 100\n  B() 0\nend seed species\n"
            "begin observables\n  Molecules B_obs B()\nend observables\n"
            "begin functions\n  pulse() = if(" + expr + ", 1000, 0)\nend functions\n"
            "begin reaction rules\n  A() -> B() pulse()\nend reaction rules\n"
            "end model\n");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        const auto network = generator.generateNative();
        engine::OdeOptions opts;
        opts.method = "cvode";
        opts.tEnd = 2.0;
        opts.nSteps = 2;
        const auto result = engine::OdeIntegrator(*model, network).integrate(opts);
        const double expected = 100.0 * (1.0 - std::exp(-1.0));
        CHECK_THAT(result.observables.back()[0], Catch::Matchers::WithinRel(expected, 1e-4));
    }
}

TEST_CASE("Issue 1128: analytical Jacobian, JacTimes, and ILU(0) preconditioner match finite differences",
          "[OdeOptions][CVODE][Jacobian]") {
    auto model = parser::parseModel(R"(
begin model
begin parameters
  k_syn 0.25
  k_dim 1.7
  k_undim 0.4
  k_het 2.3
  k_tri 0.05
end parameters
begin molecule types
  S()
  A(b)
  B(a)
  C()
end molecule types
begin seed species
  $S() 4.0
  A(b) 3.5
  B(a) 2.2
  C() 1.1
end seed species
begin observables
  Molecules Atot A()
end observables
begin reaction rules
  S() -> S() + A(b) k_syn
  A(b) + A(b) <-> A(b!1).A(b!1) k_dim, k_undim
  A(b) + B(a) -> A(b!1).B(a!1) k_het
  A(b) + A(b) + B(a) -> C() k_tri
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    REQUIRE(integrator.canUseAnalyticalMassActionJacobian());

    const std::size_t n = network.species.size();
    REQUIRE(n >= 5);
    std::vector<double> state(n);
    std::vector<double> vec(n);
    for (std::size_t i = 0; i < n; ++i) {
        state[i] = 1.0 + 0.37 * static_cast<double>(i + 1);
        vec[i] = (i % 2 == 0 ? 1.0 : -0.75) * (0.5 + 0.2 * static_cast<double>(i));
    }

    // Compare analytical dense Jacobian against central finite differences.
    std::vector<double> jac(n * n, 0.0);
    integrator.cvodeDenseJacobian(0.0, state.data(), jac.data());

    std::vector<double> fPlus(n), fMinus(n), perturbed(state);
    constexpr double eps = 1e-7;
    for (std::size_t j = 0; j < n; ++j) {
        perturbed[j] = state[j] + eps;
        integrator.cvodeDerivs(0.0, perturbed.data(), fPlus.data());
        perturbed[j] = state[j] - eps;
        integrator.cvodeDerivs(0.0, perturbed.data(), fMinus.data());
        perturbed[j] = state[j];
        for (std::size_t i = 0; i < n; ++i) {
            const double fd = (fPlus[i] - fMinus[i]) / (2.0 * eps);
            CHECK_THAT(jac[j * n + i], Catch::Matchers::WithinAbs(fd, 1e-6));
        }
    }

    // Compare analytical JacTimes against explicit J * v.
    std::vector<double> jv(n, 0.0);
    integrator.cvodeJacTimesVec(vec.data(), jv.data(), 0.0, state.data());
    for (std::size_t i = 0; i < n; ++i) {
        double expected = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            expected += jac[j * n + i] * vec[j];
        }
        CHECK_THAT(jv[i], Catch::Matchers::WithinAbs(expected, 1e-10));
    }

    // Verify ILU(0) preconditioner setup & solve runs cleanly and reduces residual on M = I - gamma*J.
    const double gamma = 0.05;
    integrator.cvodePrepareIluPreconditioner();
    CHECK(integrator.cvodeSetupIluPreconditioner(0.0, state.data(), false, gamma));
    CHECK_FALSE(integrator.cvodeSetupIluPreconditioner(0.0, state.data(), true, gamma));

    // Form r = (I - gamma*J) * vec, solve P * z = r, check z closely approximates vec.
    std::vector<double> rhs(n), z(n);
    for (std::size_t i = 0; i < n; ++i) {
        rhs[i] = vec[i] - gamma * jv[i];
    }
    integrator.cvodeSolveIluPreconditioner(rhs.data(), z.data());
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(std::isfinite(z[i]));
        CHECK_THAT(z[i], Catch::Matchers::WithinAbs(vec[i], 0.15));
    }
}

TEST_CASE("SSA supports constant positive delay(expr, tau) with exact piecewise-constant CTMC semantics",
          "[OdeOptions][SSA][Delay]") {
    // A(t) decays at rate k1 = 1.0 from A(0) = 100.
    // B(t) is produced at rate k2 * delay(A_obs, tau) with k2 = 1.0, tau = 0.5.
    // Because the system is linear, E[B(t)] equals the exact delayed ODE solution B_ode(t).
    auto model = parser::parseModel(R"(
begin model
begin parameters
  k1 1.0
  k2 1.0
  tau 0.5
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 100
  B() 0
end seed species
begin observables
  Molecules A_obs A()
  Molecules B_obs B()
end observables
begin functions
  delayed_prod() = k2 * delay(A_obs, tau)
end functions
begin reaction rules
  A() -> 0 k1
  0 -> B() delayed_prod()
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto odeNetwork = generator.generateNative();
    engine::OdeIntegrator odeIntegrator(*model, odeNetwork);
    engine::OdeOptions odeOpts;
    odeOpts.method = "cvode";
    odeOpts.tEnd = 2.0;
    odeOpts.nSteps = 4;
    odeOpts.rtol = 1e-9;
    odeOpts.atol = 1e-12;
    const auto odeRes = odeIntegrator.integrate(odeOpts);

    // Run 400 independent seeded SSA trajectories and verify ensemble mean E[B(t)]
    // matches the exact delayed ODE mean across all output times.
    constexpr int kRuns = 400;
    std::vector<double> meanA(odeRes.observables.size(), 0.0);
    std::vector<double> meanB(odeRes.observables.size(), 0.0);
    for (int run = 0; run < kRuns; ++run) {
        auto ssaNetwork = generator.generateNative();
        engine::OdeIntegrator ssaIntegrator(*model, ssaNetwork);
        engine::OdeOptions ssaOpts;
        ssaOpts.method = "ssa";
        ssaOpts.tEnd = 2.0;
        ssaOpts.nSteps = 4;
        ssaOpts.seed = static_cast<unsigned int>(1000 + run);
        const auto ssaRes = ssaIntegrator.integrate(ssaOpts);
        REQUIRE(ssaRes.observables.size() == odeRes.observables.size());
        for (std::size_t k = 0; k < ssaRes.observables.size(); ++k) {
            meanA[k] += ssaRes.observables[k][0];
            meanB[k] += ssaRes.observables[k][1];
        }
    }
    for (std::size_t k = 0; k < odeRes.observables.size(); ++k) {
        meanA[k] /= kRuns;
        meanB[k] /= kRuns;
        CHECK_THAT(meanA[k], Catch::Matchers::WithinAbs(odeRes.observables[k][0], 2.5));
        CHECK_THAT(meanB[k], Catch::Matchers::WithinAbs(odeRes.observables[k][1], 3.5));
    }
    // Verify deterministic reproducibility with equal seed.
    auto net1 = generator.generateNative();
    auto net2 = generator.generateNative();
    engine::OdeOptions repOpts;
    repOpts.method = "ssa";
    repOpts.tEnd = 2.0;
    repOpts.nSteps = 4;
    repOpts.seed = 4242;
    const auto r1 = engine::OdeIntegrator(*model, net1).integrate(repOpts);
    const auto r2 = engine::OdeIntegrator(*model, net2).integrate(repOpts);
    CHECK(r1.observables == r2.observables);
}

TEST_CASE("Issue 1128: analytical Jacobian, JacTimes, and ILU(0) match finite differences on smooth functional rate laws",
          "[OdeOptions][CVODE][Jacobian][Functional]") {
    auto model = parser::parseModel(R"(
begin model
begin parameters
  vmax_sat 3.2
  km_sat 1.5
  kcat_mm 2.4
  km_mm 0.8
  vmax_hill 4.0
  kh_hill 2.0
  n_hill 2
  k_fb 0.7
  k_t 0.35
  k_syn 0.5
end parameters
begin molecule types
  S()
  A()
  E()
  P()
  Q()
end molecule types
begin seed species
  $S() 3.0
  A() 2.5
  E() 1.8
  P() 1.2
  Q() 0.9
end seed species
begin observables
  Molecules A_obs A()
  Molecules E_obs E()
  Molecules P_obs P()
  Molecules Q_obs Q()
end observables
begin functions
  f_fb() = k_fb * exp(-0.15 * P_obs) / (1.0 + 0.25 * Q_obs^2)
  f_syn() = k_syn * (1.0 + 0.4 * A_obs / (1.0 + A_obs))
  f_time() = k_t * (1.0 + 0.5 * sin(2.0 * time))
end functions
begin reaction rules
  0 -> A() f_syn()
  A() -> P() Sat(vmax_sat, km_sat)
  A() + E() -> P() + E() MM(kcat_mm, km_mm)
  P() -> Q() Hill(vmax_hill, kh_hill, n_hill)
  Q() -> A() f_fb()
  S() + P() -> S() + Q() f_time()
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    REQUIRE_FALSE(integrator.canUseAnalyticalMassActionJacobian());
    REQUIRE(integrator.canUseAnalyticalOdeJacobian());
    REQUIRE(integrator.canUseSparseIluPreconditioner());

    const std::size_t n = network.species.size();
    REQUIRE(n == 5);
    std::vector<double> state = {3.0, 2.5, 1.8, 1.2, 0.9};
    std::vector<double> vec = {0.4, -1.1, 0.7, -0.5, 1.3};
    const double tEval = 1.25;

    std::vector<double> jac(n * n, 0.0);
    integrator.cvodeDenseJacobian(tEval, state.data(), jac.data());

    std::vector<double> fPlus(n), fMinus(n), perturbed(state);
    constexpr double eps = 1e-7;
    for (std::size_t j = 0; j < n; ++j) {
        perturbed[j] = state[j] + eps;
        integrator.cvodeDerivs(tEval, perturbed.data(), fPlus.data());
        perturbed[j] = state[j] - eps;
        integrator.cvodeDerivs(tEval, perturbed.data(), fMinus.data());
        perturbed[j] = state[j];
        for (std::size_t i = 0; i < n; ++i) {
            const double fd = (fPlus[i] - fMinus[i]) / (2.0 * eps);
            CHECK_THAT(jac[j * n + i], Catch::Matchers::WithinAbs(fd, 1e-6));
        }
    }

    std::vector<double> jv(n, 0.0);
    integrator.cvodeJacTimesVec(vec.data(), jv.data(), tEval, state.data());
    for (std::size_t i = 0; i < n; ++i) {
        double expected = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            expected += jac[j * n + i] * vec[j];
        }
        CHECK_THAT(jv[i], Catch::Matchers::WithinAbs(expected, 1e-10));
    }

    // Verify ILU(0) preconditioner includes exact functional Jacobian terms.
    const double gamma = 0.05;
    integrator.cvodePrepareIluPreconditioner();
    CHECK(integrator.cvodeSetupIluPreconditioner(tEval, state.data(), false, gamma));
    std::vector<double> rhs(n), z(n);
    for (std::size_t i = 0; i < n; ++i) {
        rhs[i] = vec[i] - gamma * jv[i];
    }
    integrator.cvodeSolveIluPreconditioner(rhs.data(), z.data());
    for (std::size_t i = 0; i < n; ++i) {
        CHECK(std::isfinite(z[i]));
        CHECK_THAT(z[i], Catch::Matchers::WithinAbs(vec[i], 0.15));
    }
}

TEST_CASE("Issue 1128: non-smooth functional rate laws cleanly fall back from analytical Jacobian",
          "[OdeOptions][CVODE][Jacobian][Fallback]") {
    auto model = parser::parseModel(R"(
begin model
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 5.0
  B() 0.0
end seed species
begin observables
  Molecules A_obs A()
end observables
begin functions
  f_step() = if(A_obs > 2.0, 1.0, 0.1)
end functions
begin reaction rules
  A() -> B() f_step()
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    CHECK_FALSE(integrator.canUseAnalyticalOdeJacobian());
}

TEST_CASE("Issue 1128: analytical IDA DAE Jacobian and JacTimes match finite differences and integrate accurately",
          "[OdeOptions][IDA][Jacobian]") {
    auto model = parser::parseModel(R"(
begin model
begin parameters
  k_decay 0.6
  k_prod 0.4
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 4.0
  B() 2.0
  C() 1.3333333333333333
end seed species
begin observables
  Molecules A_obs A()
  Molecules B_obs B()
  Molecules C_obs C()
end observables
begin functions
  f_conv() = k_prod * C_obs / (1.0 + C_obs)
end functions
begin reaction rules
  A() -> B() k_decay
  B() -> A() f_conv()
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    integrator.setAlgebraicRules({
        {"C_obs", "C_obs - (A_obs * B_obs) / (2.0 + A_obs)"},
    });
    REQUIRE(integrator.canUseAnalyticalIdaJacobian());

    const std::size_t n = network.species.size();
    REQUIRE(n == 3);
    const std::vector<double> state = {3.2, 2.8, 1.6};
    const std::vector<double> deriv = {-0.7, 0.5, 0.2};
    const std::vector<double> vec = {0.9, -0.6, 1.4};
    const double tEval = 0.75;
    const double cj = 3.5;

    std::vector<double> jac(n * n, 0.0);
    integrator.idaDenseJacobian(tEval, cj, state.data(), jac.data());

    std::vector<double> rPlus(n), rMinus(n);
    std::vector<double> yPert(state), ydPert(deriv);
    constexpr double eps = 1e-7;
    for (std::size_t j = 0; j < n; ++j) {
        yPert[j] = state[j] + eps;
        REQUIRE(integrator.idaResidual(tEval, yPert.data(), deriv.data(), rPlus.data()) == 0);
        yPert[j] = state[j] - eps;
        REQUIRE(integrator.idaResidual(tEval, yPert.data(), deriv.data(), rMinus.data()) == 0);
        yPert[j] = state[j];

        std::vector<double> rDotPlus(n), rDotMinus(n);
        ydPert[j] = deriv[j] + eps;
        REQUIRE(integrator.idaResidual(tEval, state.data(), ydPert.data(), rDotPlus.data()) == 0);
        ydPert[j] = deriv[j] - eps;
        REQUIRE(integrator.idaResidual(tEval, state.data(), ydPert.data(), rDotMinus.data()) == 0);
        ydPert[j] = deriv[j];

        for (std::size_t i = 0; i < n; ++i) {
            const double dFdy = (rPlus[i] - rMinus[i]) / (2.0 * eps);
            const double dFdydot = (rDotPlus[i] - rDotMinus[i]) / (2.0 * eps);
            const double fd = dFdy + cj * dFdydot;
            CHECK_THAT(jac[j * n + i], Catch::Matchers::WithinAbs(fd, 1e-6));
        }
    }

    std::vector<double> jv(n, 0.0);
    integrator.idaJacTimesVec(vec.data(), jv.data(), tEval, cj, state.data());
    for (std::size_t i = 0; i < n; ++i) {
        double expected = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            expected += jac[j * n + i] * vec[j];
        }
        CHECK_THAT(jv[i], Catch::Matchers::WithinAbs(expected, 1e-10));
    }

    // End-to-end IDA integration: dense (IDASetJacFn) and sparse (IDASetJacTimes)
    // must both preserve the algebraic manifold and agree closely.
    engine::OdeOptions denseOpts;
    denseOpts.method = "cvode";
    denseOpts.tEnd = 5.0;
    denseOpts.nSteps = 25;
    denseOpts.rtol = 1e-9;
    denseOpts.atol = 1e-12;
    denseOpts.sparse = false;
    const auto denseRes = integrator.integrate(denseOpts);

    engine::OdeOptions sparseOpts = denseOpts;
    sparseOpts.sparse = true;
    const auto sparseRes = integrator.integrate(sparseOpts);

    REQUIRE(denseRes.observables.size() == sparseRes.observables.size());
    for (std::size_t k = 0; k < denseRes.observables.size(); ++k) {
        const double aD = denseRes.observables[k][0];
        const double bD = denseRes.observables[k][1];
        const double cD = denseRes.observables[k][2];
        const double expectedC = (aD * bD) / (2.0 + aD);
        CHECK_THAT(cD, Catch::Matchers::WithinAbs(expectedC, 1e-6));
        for (std::size_t obs = 0; obs < 3; ++obs) {
            CHECK_THAT(sparseRes.observables[k][obs],
                       Catch::Matchers::WithinAbs(denseRes.observables[k][obs], 1e-5));
        }
    }
}

TEST_CASE("Euler and RK4 support index-1 DAEs via manifold projection matching IDA",
          "[OdeOptions][DAE][Euler][RK4]") {
    auto model = parser::parseModel(R"(
begin model
begin parameters
  k_decay 0.6
  k_prod 0.4
end parameters
begin molecule types
  A()
  B()
  C()
end molecule types
begin seed species
  A() 4.0
  B() 2.0
  C() 0.0
end seed species
begin observables
  Molecules A_obs A()
  Molecules B_obs B()
  Molecules C_obs C()
end observables
begin functions
  f_conv() = k_prod * C_obs / (1.0 + C_obs)
end functions
begin reaction rules
  A() -> B() k_decay
  B() -> A() f_conv()
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative();
    engine::OdeIntegrator integrator(*model, network);
    integrator.setAlgebraicRules({
        {"C_obs", "C_obs - (A_obs * B_obs) / (2.0 + A_obs)"},
    });

    engine::OdeOptions idaOpts;
    idaOpts.method = "cvode";
    idaOpts.tEnd = 4.0;
    idaOpts.nSteps = 20;
    idaOpts.rtol = 1e-9;
    idaOpts.atol = 1e-12;
    const auto idaRes = integrator.integrate(idaOpts);

    engine::OdeOptions rk4Opts = idaOpts;
    rk4Opts.method = "rk4";
    const auto rk4Res = integrator.integrate(rk4Opts);

    engine::OdeOptions eulerOpts = idaOpts;
    eulerOpts.method = "euler";
    eulerOpts.maxStep = 1e-3;
    const auto eulerRes = integrator.integrate(eulerOpts);

    REQUIRE(rk4Res.observables.size() == idaRes.observables.size());
    REQUIRE(eulerRes.observables.size() == idaRes.observables.size());
    for (std::size_t k = 0; k < idaRes.observables.size(); ++k) {
        const double expectedC_rk4 =
            (rk4Res.observables[k][0] * rk4Res.observables[k][1]) /
            (2.0 + rk4Res.observables[k][0]);
        CHECK_THAT(rk4Res.observables[k][2], Catch::Matchers::WithinAbs(expectedC_rk4, 1e-9));

        const double expectedC_euler =
            (eulerRes.observables[k][0] * eulerRes.observables[k][1]) /
            (2.0 + eulerRes.observables[k][0]);
        CHECK_THAT(eulerRes.observables[k][2], Catch::Matchers::WithinAbs(expectedC_euler, 1e-9));

        for (std::size_t obs = 0; obs < 3; ++obs) {
            CHECK_THAT(rk4Res.observables[k][obs],
                       Catch::Matchers::WithinAbs(idaRes.observables[k][obs], 1e-6));
            CHECK_THAT(eulerRes.observables[k][obs],
                       Catch::Matchers::WithinAbs(idaRes.observables[k][obs], 5e-3));
        }
    }
}
