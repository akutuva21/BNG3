#ifdef NDEBUG
#undef NDEBUG
#endif

#include "compile/CompiledModel.hpp"
#include "nfnext/cache.hpp"
#include "nfnext/canonical.hpp"
#include "nfnext/from_bng.hpp"
#include "nfnext/function_vm.hpp"
#include "nfnext/generic_matcher.hpp"
#include "nfnext/transformation.hpp"
#include "parser/ParseBngl.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

nfnext::TypeId moleculeTypeId(const nfnext::ModelIR& model, const std::string& name) {
    const auto found = std::find_if(model.molecule_types.begin(), model.molecule_types.end(),
        [&](const auto& type) { return type.name == name; });
    if (found == model.molecule_types.end())
        throw std::runtime_error("test molecule type is missing: " + name);
    return found->id;
}

std::uint32_t siteIndex(const nfnext::ModelIR& model, nfnext::TypeId type,
                        const std::string& name) {
    const auto molecule = std::find_if(model.molecule_types.begin(), model.molecule_types.end(),
        [&](const auto& candidate) { return candidate.id == type; });
    if (molecule == model.molecule_types.end())
        throw std::runtime_error("test molecule type ID is missing");
    const auto found = std::find_if(molecule->sites.begin(), molecule->sites.end(),
        [&](const auto& site) { return site.name == name; });
    if (found == molecule->sites.end())
        throw std::runtime_error("test molecule site is missing: " + name);
    return static_cast<std::uint32_t>(std::distance(molecule->sites.begin(), found));
}

void executeLoweredDeletionActions(const std::vector<nfnext::ActionIR>& actions,
                                   const nfnext::MatchEmbedding& embedding,
                                   nfnext::GenericGraphState& state) {
    nfnext::TransformationIR transformation;
    for (const auto& action : actions) {
        switch (action.kind) {
        case nfnext::ActionKind::SetSiteState:
            transformation.setState(action.target_node, action.site, action.value);
            break;
        case nfnext::ActionKind::Unbind:
            transformation.deleteBond(action.target_node, action.site,
                                       action.partner_node, action.partner_site);
            break;
        case nfnext::ActionKind::Destroy:
            transformation.destroyMolecule(action.target_node);
            break;
        case nfnext::ActionKind::DestroyComplex:
            transformation.destroyComplexContaining(action.target_node);
            break;
        default:
            throw std::runtime_error("unexpected action in deletion runtime regression");
        }
    }
    nfnext::applyTransformation(transformation, embedding, state);
}

nfnext::MatchEmbedding transformationEmbedding(const nfnext::Embedding& embedding) {
    nfnext::MatchEmbedding result;
    for (std::size_t node = 0; node < embedding.particles().size(); ++node)
        result.bindNode(node, embedding.particle(node));
    return result;
}

void executesCanonicalUnaryModel() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 100
end seed species
begin observables
  Molecules U A(x~u)
  Molecules P A(x~p)
end observables
begin reaction rules
  A(x~u) -> A(x~p) k
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semantic(*ast);
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 2.0};
    request.seed = 17;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "U", "P"}));
    assert(result.rows.size() == 3);
    assert(result.rows[0] == std::vector<double>({0, 100, 0}));
    for (const auto& row : result.rows) assert(row[1] + row[2] == 100);
    assert(result.rows[1][1] < 100 && result.rows[1][1] > 0);
    assert(result.rows[2][1] <= result.rows[1][1]);
    assert(nfnext::executeFromBioNetGen(semantic, request).rows == result.rows);
    double mean = 0;
    for (std::uint64_t seed = 0; seed < 256; ++seed) {
        request.seed = seed;
        mean += nfnext::executeFromBioNetGen(semantic, request).rows.back()[1];
    }
    mean /= 256;
    // Independent pure-death expectation: E[U(2)] = 100 exp(-0.5 * 2).
    assert(std::abs(mean - 100 * std::exp(-1.0)) < 1.5);
    // Adding output times must not resample a pending event or change the path.
    request.seed = 17;
    request.sample_times = {0.0, 0.25, 0.5, 1.0, 2.0};
    const auto finer = nfnext::executeFromBioNetGen(semantic, request);
    assert(finer.rows[3] == result.rows[1]);
    assert(finer.rows[4] == result.rows[2]);
    request.max_events = 0;
    bool budgetRefused = false;
    try { nfnext::executeFromBioNetGen(semantic, request); }
    catch (const std::runtime_error&) { budgetRefused = true; }
    assert(budgetRefused);
    request.max_events = 1'000'000;
    request.sample_times = {0.0, 2.0, 1.0};
    bool refused = false;
    try { nfnext::executeFromBioNetGen(semantic, request); }
    catch (const std::runtime_error&) { refused = true; }
    assert(refused);
}

void refusesClockDependentParameterRates() {
    for (const std::string rate : {"clock_rate", "k"}) {
        const auto ast = bng::parser::parseModel(
            "begin parameters\n clock_rate time()+1\n k 2*clock_rate\nend parameters\n"
            "begin molecule types\n A(x~u~p)\nend molecule types\n"
            "begin seed species\n A(x~u) 10\nend seed species\n"
            "begin reaction rules\n A(x~u) -> A(x~p) " + rate + "\nend reaction rules\n");
        const bng::compile::CompiledModel semantic(*ast);
        assert(semantic.valid());
        assert(semantic.parameters()[0].timeDependent);
        assert(semantic.parameters()[1].timeDependent);
        assert(semantic.parameters()[0].constantValue == 1.0);
        assert(semantic.parameters()[1].constantValue == 2.0);
        const auto lowered = nfnext::lowerFromBioNetGen(semantic);
        assert(!lowered.ok());
        nfnext::BngExecutionRequest request;
        request.sample_times = {0, 1};
        bool refused = false;
        try { nfnext::executeFromBioNetGen(semantic, request); }
        catch (const std::runtime_error&) { refused = true; }
        assert(refused);
    }
}

void lowersStaticallyResolvableUserFunctionRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  base_rate 2
end parameters
begin molecule types
  A(site~u~p)
end molecule types
begin seed species
  A(site~u) 10
end seed species
begin observables
  Molecules P A(site~p)
end observables
begin reaction rules
  activate: A(site~u) -> A(site~p) scale(0.75)
end reaction rules
begin functions
  scale(x) = base_rate * x
end functions
)BNGL");
    assert(ast);

    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    assert(std::abs(lowered.model.expanded_rules.front().rate - 1.5) < 1e-12);

    const auto referenceAst = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(site~u~p)
end molecule types
begin seed species
  A(site~u) 10
end seed species
begin observables
  Molecules P A(site~p)
end observables
begin reaction rules
  activate: A(site~u) -> A(site~p) 1.5
end reaction rules
)BNGL");
    assert(referenceAst);
    const bng::compile::CompiledModel reference(*referenceAst);
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 2.0};
    request.seed = 0x147;
    const auto functionRun = nfnext::executeFromBioNetGen(semantic, request);
    const auto literalRun = nfnext::executeFromBioNetGen(reference, request);
    assert(functionRun.columns == literalRun.columns);
    assert(functionRun.rows == literalRun.rows);
    assert(functionRun.event_count == literalRun.event_count);
}

void representsNestedObservableDependentFunctionRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.2
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 6
end seed species
begin observables
  Molecules A_count A(x~u)
  Molecules P_count A(x~p)
end observables
begin functions
  current_a() = A_count
  per_embedding_rate() = k * current_a()
end functions
begin reaction rules
  convert: A(x~u) -> A(x~p) per_embedding_rate()
end reaction rules
)BNGL");
    assert(ast);

    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    assert(semantic.observables().size() == 2);
    assert(semantic.functions().size() == 2);
    const auto& sourceRate = semantic.rules().front().forward().rateLaw;
    assert(sourceRate.has_value());
    assert(sourceRate->dependencies().function);
    assert(semantic.functions()[1].expression.kind ==
           bng::compile::ResolvedExpressionKind::Binary);
    assert(semantic.functions()[1].expression.arguments[1].kind ==
           bng::compile::ResolvedExpressionKind::FunctionRef);
    assert(semantic.functions()[1].expression.arguments[1].symbol->index ==
           semantic.functions()[0].id.value());
    assert(semantic.functions()[0].expression.kind ==
           bng::compile::ResolvedExpressionKind::ObservableRef);
    assert(semantic.functions()[0].expression.symbol->index ==
           semantic.observables()[0].id.value());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& issue : lowered.issues)
            std::cerr << issue.entity << ": " << issue.message << '\n';
    }
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    const auto& rate = lowered.model.expanded_rules.front().rate_law;
    assert(rate.kind == nfnext::RateLawKind::Function);
    assert(rate.expression.find("observable_0") != std::string::npos);

    nfnext::FunctionEnvironment environment;
    const auto observableId = static_cast<nfnext::ObservableId>(
        semantic.observables()[0].id.value());
    environment.addObservable("observable_0", 6.0, observableId);
    const auto compiled = nfnext::FunctionCompiler().compile(rate.expression, environment);
    assert((compiled.observableDependencies() ==
            std::vector<nfnext::ObservableId>{observableId}));
    assert(std::abs(compiled.evaluate(environment) - 1.2) < 1e-12);
}

void executesLiveObservableDependentFunctionRate() {
    auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 4
end seed species
begin observables
  Molecules A_count A(x~u)
  Molecules P_count A(x~p)
end observables
begin functions
  current_a() = A_count
  per_embedding_rate() = k * current_a()
end functions
begin reaction rules
  convert: A(x~u) -> A(x~p) per_embedding_rate()
end reaction rules
)BNGL");
    assert(ast);

    // Verify AST lifetime independence: compile model, then destroy source AST.
    const bng::compile::CompiledModel semantic(*ast);
    ast.reset();
    assert(semantic.valid());
    assert(semantic.observables().size() == 2);
    assert(semantic.functions().size() == 2);

    // Independent analytical CTMC solution for pure death process q(n, n-1) = k * n^2.
    // Initial condition: n0 = 4, k = 0.05, t_end = 2.0.
    // Transition rates: lambda_4 = 0.8, lambda_3 = 0.45, lambda_2 = 0.20, lambda_1 = 0.05, lambda_0 = 0.
    // Predeclared theoretical cumulative distribution function F(n) = P(A(t=2.0) <= n) for n in {0, 1, 2, 3, 4}:
    const std::array<double, 5> expectedCdf{
        0.0013544362389112,
        0.0481464800572286,
        0.3302791648703271,
        0.7981034820053446,
        1.0,
    };

    constexpr std::size_t runCount = 200;
    std::array<std::size_t, 5> observedCounts{};
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 2.0};

    for (std::size_t run = 0; run < runCount; ++run) {
        request.seed = 20261102 + run;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        assert((result.columns == std::vector<std::string>{"time", "A_count", "P_count"}));
        assert(result.rows.size() == 3);
        // Conservation check at every sample time: A_count + P_count == 4.
        for (const auto& row : result.rows) {
            assert(row[1] + row[2] == 4.0);
        }
        // Monotonic non-increasing trajectory for pure-death reactant.
        assert(result.rows[0][1] >= result.rows[1][1]);
        assert(result.rows[1][1] >= result.rows[2][1]);

        const auto finalA = static_cast<int>(result.rows[2][1]);
        assert(finalA >= 0 && finalA <= 4);
        ++observedCounts[static_cast<std::size_t>(finalA)];
    }

    // Dvoretzky-Kiefer-Wolfowitz bound for alpha = 0.01 error allocation.
    const double epsilon = std::sqrt(std::log(2.0 / 0.01) / (2.0 * runCount)); // ~0.1151
    double observedCdf = 0.0;
    double maxDistance = 0.0;
    for (std::size_t n = 0; n < observedCounts.size(); ++n) {
        observedCdf += static_cast<double>(observedCounts[n]) / runCount;
        maxDistance = std::max(maxDistance, std::abs(observedCdf - expectedCdf[n]));
    }
    assert(maxDistance <= epsilon);

    // Negative control 1: Zeroed dynamic rates mutant.
    // If rate were frozen at zero, all runs remain in state 4 (0 transitions),
    // producing an empirical CDF of [0, 0, 0, 0, 1], whose KS distance against expectedCdf
    // is ~0.7981 >> epsilon.
    {
        std::array<std::size_t, 5> zeroedCounts{0, 0, 0, 0, runCount};
        double zeroedCdf = 0.0;
        double zeroedMaxDistance = 0.0;
        for (std::size_t n = 0; n < zeroedCounts.size(); ++n) {
            zeroedCdf += static_cast<double>(zeroedCounts[n]) / runCount;
            zeroedMaxDistance = std::max(zeroedMaxDistance, std::abs(zeroedCdf - expectedCdf[n]));
        }
        assert(zeroedMaxDistance > epsilon);
    }

    // Negative control 2: Frozen observable mutant.
    // If rate were frozen at initial observable value (k * 4 = 0.20 per embedding),
    // the death process has rates lambda_n = n * 0.20 instead of n * (0.05 * n).
    // The theoretical frozen CDF at t=2.0 is [0.0118, 0.1079, 0.4009, 0.7981, 1.0].
    {
        const std::array<double, 5> frozenTheoreticalCdf{
            0.01181327, 0.10789036, 0.40091271, 0.79810348, 1.0
        };
        double frozenVsLiveDist = 0.0;
        for (std::size_t n = 0; n < 5; ++n) {
            frozenVsLiveDist = std::max(frozenVsLiveDist, std::abs(frozenTheoreticalCdf[n] - expectedCdf[n]));
        }
        // Frozen observable law differs measurably from the live process.
        assert(frozenVsLiveDist >= 0.07);
    }

    // Negative control 3: Wrong multiplicity mutant.
    // If rate omitted reactant embedding count (propensity = k * A_count rather than A_count * k * A_count),
    // lambda_4 would be 0.2 rather than 0.8, leading to P(A=4)=exp(-0.4) ~ 0.67 instead of 0.2019.
    {
        const double wrongMultiplicityP4 = std::exp(-0.05 * 4.0 * 2.0); // exp(-0.4) ~ 0.6703
        assert(std::abs(wrongMultiplicityP4 - (1.0 - expectedCdf[3])) > epsilon);
    }

    // Deterministic reproducibility check: identical seed yields identical trajectories and event counts.
    request.seed = 20261102;
    const auto runA = nfnext::executeFromBioNetGen(semantic, request);
    const auto runB = nfnext::executeFromBioNetGen(semantic, request);
    assert(runA.rows == runB.rows);
    assert(runA.event_count == runB.event_count);

    // Absorption check: long horizon reaches absorbing state 0.
    nfnext::BngExecutionRequest absorbRequest;
    absorbRequest.sample_times = {0.0, 100.0};
    absorbRequest.seed = 20261102;
    const auto absorbRun = nfnext::executeFromBioNetGen(semantic, absorbRequest);
    assert(absorbRun.rows.back()[1] == 0.0);
    assert(absorbRun.rows.back()[2] == 4.0);
    assert(absorbRun.event_count == 4);
}

void acceptsDirectObservableRateWithoutGlobalFunction() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.2
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 6
end seed species
begin observables
  Molecules A_count A(x~u)
end observables
begin reaction rules
  convert: A(x~u) -> A(x~p) k*A_count
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    // Direct observable-dependent rates are now representable in NFIR v6
    // as dynamic Function rate laws.
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    assert(lowered.model.expanded_rules[0].rate_law.kind == nfnext::RateLawKind::Function);

    // Dynamic execution qualification: executes exact state-updated jumps to absorption
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 50.0};
    req.seed = 20261113;
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    assert(res.event_count == 6);
    assert(res.rows.back()[1] == 0.0); // A_count drops to 0
}

void acceptsMultipleObservableArithmeticRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 4
end seed species
begin observables
  Molecules A_u A(x~u)
  Molecules A_p A(x~p)
end observables
begin reaction rules
  convert: A(x~u) -> A(x~p) (A_u + A_p) * k
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    assert(lowered.model.expanded_rules[0].rate_law.kind == nfnext::RateLawKind::Function);

    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 50.0};
    req.seed = 20261113;
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    assert(res.event_count == 4);
    assert(res.rows.back()[1] == 0.0);
    assert(res.rows.back()[2] == 4.0);
}

void refusesTimeDependentNestedGlobalFunctionRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  clock_rate time()+1
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 6
end seed species
begin functions
  inner_rate() = clock_rate
  outer_rate() = inner_rate()
end functions
begin reaction rules
  convert: A(x~u) -> A(x~p) outer_rate()
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    assert(semantic.parameters().front().timeDependent);
    const auto& sourceRate = semantic.rules().front().forward().rateLaw;
    assert(sourceRate.has_value());
    assert(sourceRate->dependencies().function);
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(!lowered.ok());
}

void identicalReactantsHaveUnorderedEmbeddings() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules A_count A()
end observables
begin reaction rules
  dimerize: A() + A() -> 0 k
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    const auto& rule = lowered.model.expanded_rules.front();
    assert(rule.pattern.nodes.size() == 2);
    assert(rule.pattern.interchangeable.size() == 1);
    assert((rule.pattern.interchangeable.front() == std::vector<std::size_t>{0, 1}));

    const auto aType = moleculeTypeId(lowered.model, "A");
    nfnext::GenericGraphState state(lowered.model);
    for (int i = 0; i < 10; ++i) state.create(aType);
    nfnext::GenericMatcher matcher(lowered.model);
    assert(matcher.enumerate(rule.pattern, state).size() == 45);

    const std::array<double, 6> expectedCdf{
        0.105399224561865,
        0.479157946449416,
        0.8597259134242512,
        0.9878457563640342,
        0.9998601285932023,
        1.0,
    };
    constexpr std::size_t runCount = 200;
    std::array<std::size_t, 6> observedCounts{};
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    for (std::size_t run = 0; run < runCount; ++run) {
        request.seed = 20261101 + run;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        assert((result.columns == std::vector<std::string>{"time", "A_count"}));
        const auto remaining = static_cast<int>(result.rows.back()[1]);
        assert(remaining >= 0 && remaining <= 10 && remaining % 2 == 0);
        ++observedCounts[static_cast<std::size_t>((10 - remaining) / 2)];
    }
    const double epsilon = std::sqrt(std::log(2.0 / 0.01) /
                                     (2.0 * runCount));
    double observedCdf = 0.0;
    double maxDistance = 0.0;
    for (std::size_t stateIndex = 0; stateIndex < observedCounts.size(); ++stateIndex) {
        observedCdf += static_cast<double>(observedCounts[stateIndex]) / runCount;
        maxDistance = std::max(maxDistance,
                               std::abs(observedCdf - expectedCdf[stateIndex]));
    }
    assert(maxDistance <= epsilon);

    const auto distinctAst = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 1
  A(x~p) 1
end seed species
begin reaction rules
  consume_distinct_states: A(x~u) + A(x~p) -> 0 0.05
end reaction rules
)BNGL");
    assert(distinctAst);
    const bng::compile::CompiledModel distinctSemantic(*distinctAst);
    assert(distinctSemantic.valid());
    const auto distinctLowered = nfnext::lowerFromBioNetGen(distinctSemantic);
    assert(distinctLowered.ok());
    const auto& distinctRule = distinctLowered.model.expanded_rules.front();
    assert(distinctRule.pattern.interchangeable.empty());
    const auto distinctA = moleculeTypeId(distinctLowered.model, "A");
    const auto xSite = siteIndex(distinctLowered.model, distinctA, "x");
    nfnext::GenericGraphState distinctState(distinctLowered.model);
    const auto unphosphorylated = distinctState.create(distinctA);
    const auto phosphorylated = distinctState.create(distinctA);
    distinctState.setSiteState(unphosphorylated, static_cast<std::uint16_t>(xSite), 0);
    distinctState.setSiteState(phosphorylated, static_cast<std::uint16_t>(xSite), 1);
    nfnext::GenericMatcher distinctMatcher(distinctLowered.model);
    assert(distinctMatcher.enumerate(distinctRule.pattern, distinctState).size() == 1);
}

void symmetricBindingUsesUnorderedEmbeddings() {
    // A symmetric product is invariant under exchanging the two A reactants,
    // so BNG2's 0.5*k factor must collapse ordered embeddings to C(n,2).
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 10
end seed species
begin observables
  Molecules A_count A(b)
end observables
begin reaction rules
  dimerize: A(b) + A(b) -> A(b!1).A(b!1) k
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    const auto& rule = lowered.model.expanded_rules.front();
    assert(rule.pattern.nodes.size() == 2);
    assert(rule.pattern.interchangeable.size() == 1);
    assert((rule.pattern.interchangeable.front() == std::vector<std::size_t>{0, 1}));
    const auto aType = moleculeTypeId(lowered.model, "A");
    nfnext::GenericGraphState state(lowered.model);
    for (int i = 0; i < 10; ++i) state.create(aType);
    nfnext::GenericMatcher matcher(lowered.model);
    assert(matcher.enumerate(rule.pattern, state).size() == 45);

    // An asymmetric product distinguishes the two reactants, so ordered
    // embeddings (two product channels) must be retained: BNG2's net rate is
    // k, not 0.5*k.
    const auto asymAst = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 10
end seed species
begin observables
  Molecules U A(x~u)
end observables
begin reaction rules
  convert: A(x~u) + A(x~u) -> A(x~p) + A(x~u) k
end reaction rules
)BNGL");
    assert(asymAst);
    const bng::compile::CompiledModel asymSemantic(*asymAst);
    assert(asymSemantic.valid());
    const auto asymLowered = nfnext::lowerFromBioNetGen(asymSemantic);
    assert(asymLowered.ok());
    const auto& asymRule = asymLowered.model.expanded_rules.front();
    assert(asymRule.pattern.interchangeable.empty());
    const auto asymA = moleculeTypeId(asymLowered.model, "A");
    nfnext::GenericGraphState asymState(asymLowered.model);
    for (int i = 0; i < 10; ++i) asymState.create(asymA);
    nfnext::GenericMatcher asymMatcher(asymLowered.model);
    assert(asymMatcher.enumerate(asymRule.pattern, asymState).size() == 90);
}

void identicalComplexReactantsHaveUnorderedEmbeddings() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.05
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b!1).B(a!1) 4
end seed species
begin observables
  Molecules A_count A()
  Molecules B_count B()
end observables
begin reaction rules
  consume_complex_pairs: A(b!1).B(a!1) + B(a!1).A(b!1) -> 0 k
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    const auto& rule = lowered.model.expanded_rules.front();
    assert(rule.pattern.nodes.size() == 4);

    nfnext::GenericGraphState state(lowered.model);
    const auto aType = moleculeTypeId(lowered.model, "A");
    const auto bType = moleculeTypeId(lowered.model, "B");
    const auto aBondSite = siteIndex(lowered.model, aType, "b");
    const auto bBondSite = siteIndex(lowered.model, bType, "a");
    for (int i = 0; i < 4; ++i) {
        const auto a = state.create(aType);
        const auto b = state.create(bType);
        state.bind(a, static_cast<std::uint16_t>(aBondSite),
                   b, static_cast<std::uint16_t>(bBondSite));
    }
    nfnext::GenericMatcher matcher(lowered.model);
    // Four complexes yield choose(4, 2) distinct unordered pair embeddings.
    assert(matcher.enumerate(rule.pattern, state).size() == 6);
    assert(rule.pattern.interchangeable.size() == 2);
    assert((rule.pattern.interchangeable[0] ==
            std::vector<std::size_t>{0, 3}));
    assert((rule.pattern.interchangeable[1] ==
            std::vector<std::size_t>{1, 2}));

    const auto distinctAst = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p,b)
  B(a)
end molecule types
begin seed species
  A(x~u,b!1).B(a!1) 1
  A(x~p,b!1).B(a!1) 1
end seed species
begin reaction rules
  consume_distinct_complexes: A(x~u,b!1).B(a!1) + A(x~p,b!1).B(a!1) -> 0 0.05
end reaction rules
)BNGL");
    assert(distinctAst);
    const bng::compile::CompiledModel distinctSemantic(*distinctAst);
    assert(distinctSemantic.valid());
    const auto distinctLowered = nfnext::lowerFromBioNetGen(distinctSemantic);
    assert(distinctLowered.ok());
    const auto& distinctRule = distinctLowered.model.expanded_rules.front();
    assert(distinctRule.pattern.interchangeable.empty());

    // The source law is a pure-death CTMC: from four complexes the first
    // event hazard is 0.05*choose(4,2)=0.3, then 0.05 with two complexes.
    const std::array<double, 3> expectedCdf{
        std::exp(-0.3),
        1.2 * std::exp(-0.05) - 0.2 * std::exp(-0.3),
        1.0,
    };
    constexpr std::size_t runCount = 200;
    std::array<std::size_t, 3> observedCounts{};
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    for (std::size_t run = 0; run < runCount; ++run) {
        request.seed = 20261102 + run;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        assert((result.columns ==
                std::vector<std::string>{"time", "A_count", "B_count"}));
        const auto& final = result.rows.back();
        assert(final[1] == final[2]);
        const auto completed = static_cast<int>((4.0 - final[1]) / 2.0);
        assert(completed >= 0 && completed <= 2);
        ++observedCounts[static_cast<std::size_t>(completed)];
    }
    const double epsilon = std::sqrt(std::log(2.0 / 0.01) /
                                     (2.0 * runCount));
    double observedCdf = 0.0;
    double maxDistance = 0.0;
    for (std::size_t stateIndex = 0; stateIndex < observedCounts.size(); ++stateIndex) {
        observedCdf += static_cast<double>(observedCounts[stateIndex]) / runCount;
        maxDistance = std::max(maxDistance,
                               std::abs(observedCdf - expectedCdf[stateIndex]));
    }
    assert(maxDistance <= epsilon);
}

void executesBimolecularBindingUnbinding() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  kon 0.05
  koff 0.1
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 40
  B(a) 40
end seed species
begin observables
  Molecules TotalA A()
  Molecules TotalB B()
  Molecules BoundAB A(b!1).B(a!1)
  Species Dimers A(b!1).B(a!1)
end observables
begin reaction rules
  bind: A(b) + B(a) <-> A(b!1).B(a!1) kon, koff
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 5.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "TotalA", "TotalB", "BoundAB", "Dimers"}));
    assert(result.rows.size() == 3);
    assert(result.rows[0] == std::vector<double>({0.0, 40.0, 40.0, 0.0, 0.0}));
    for (const auto& row : result.rows) {
        assert(row[1] == 40.0);
        assert(row[2] == 40.0);
        assert(row[3] == row[4]);
    }
    assert(result.rows[2][3] > 0.0);
    assert(nfnext::executeFromBioNetGen(semantic, request).rows == result.rows);
}

void executesSynthesisAndComplexDegradation() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  ks 10.0
  kd 0.5
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 0
end seed species
begin observables
  Molecules TotalA A()
  Molecules PhosA A(x~p)
end observables
begin reaction rules
  synth: 0 -> A(x~u) ks
  phos: A(x~u) -> A(x~p) 2.0
  deg: A(x~p) -> 0 kd
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 0.5, 1.0};
    request.seed = 99;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "TotalA", "PhosA"}));
    assert(result.rows.size() == 3);
    assert(result.rows[0] == std::vector<double>({0.0, 0.0, 0.0}));
    assert(result.rows[1][1] > 0.0);
    assert(result.rows[2][1] > 0.0);
    assert(result.event_count > 0);
    assert(nfnext::executeFromBioNetGen(semantic, request).rows == result.rows);
}

void executesComplexSeedModel() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  koff 0.8
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b!1).B(a!1) 30
end seed species
begin observables
  Molecules Bound A(b!1).B(a!1)
  Molecules TotalA A()
  Molecules TotalB B()
  Species TotalSpecies A()
end observables
begin reaction rules
  unbind: A(b!1).B(a!1) -> A(b) + B(a) koff
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 2.0};
    request.seed = 123;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "Bound", "TotalA", "TotalB", "TotalSpecies"}));
    assert(result.rows.size() == 3);
    assert(result.rows[0] == std::vector<double>({0.0, 30.0, 30.0, 30.0, 30.0}));
    for (const auto& row : result.rows) {
        assert(row[2] == 30.0);
        assert(row[3] == 30.0);
        assert(row[4] == 30.0);
    }
    assert(result.rows[1][1] < 30.0);
    assert(nfnext::executeFromBioNetGen(semantic, request).rows == result.rows);
}

void refusesUnsupportedExecution() {
    const std::vector<std::string> models = {
        // Native events
        "begin parameters\n k 1\nend parameters\n"
        "begin bng3_events version 1\n event \"later\"\n"
        " trigger: time >= 1\n initial_value: false\n persistent: true\n"
        " use_values_from_trigger_time: true\n assignment: k = 0\n"
        " end event\nend bng3_events\n",
        // Time-dependent rate
        "begin seed species\n A(x~u) 2\nend seed species\n"
        "begin reaction rules\n A(x~u) -> A(x~p) time()\nend reaction rules\n",
        // Seed bond wildcard !?
        "begin seed species\n A(x~u!?) 2\nend seed species\n",
        // Seed bond wildcard !+
        "begin seed species\n A(x~u!+) 2\nend seed species\n",
        // Negative seed amount
        "begin seed species\n A(x~u) -1.5\nend seed species\n",
        // Seed amount outside the native population-count range
        "begin seed species\n A(x~u) 1e300\nend seed species\n",
        // Uninitialized stateful site in seed
        "begin seed species\n A(x) 2\nend seed species\n",
        // Compartments with invalid volume
        "begin compartments\n c 3 0\nend compartments\n"
        "begin seed species\n @c:A(x~u) 2\nend seed species\n",
    };
    for (std::size_t i = 0; i < models.size(); ++i) {
        const auto& body = models[i];
        const auto ast = bng::parser::parseModel(
            "begin molecule types\n A(x~u~p)\nend molecule types\n" + body);
        const bng::compile::CompiledModel semantic(*ast);
        nfnext::BngExecutionRequest request;
        request.sample_times = {0, 1};
        bool refused = false;
        try { nfnext::executeFromBioNetGen(semantic, request); }
        catch (const std::runtime_error&) { refused = true; }
        if (!refused) {
            std::cerr << "NOT REFUSED index=" << i << " body=" << body << "\n";
        }
        assert(refused);
    }
}

void weightsSymmetricObservableCountsByAutomorphisms() {
    // BNG2/native NFsim weight an observable pattern by the number of
    // permutations of identically specified sites: A(b,b,b) has 3! = 6
    // match automorphisms, while the unconstrained A() pattern has 1.
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
 A(b,b,b)
end molecule types
begin seed species
 A(b,b,b) 2
end seed species
begin observables
 Molecules Atot A()
 Molecules Bfree A(b,b,b)
end observables
begin reaction rules
 R: A(b,b,b) -> A(b,b,b) 0.1
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "Atot", "Bfree"}));
    assert(result.rows[0][1] == 2.0);
    assert(result.rows[0][2] == 12.0);
}

void lowersBuiltinFunctionDynamicRate() {
    // A dynamic rate containing a builtin (the flagellar motor uses exp(...))
    // must lower to a Function rate law, not be refused or frozen.
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
 k 0.1
end parameters
begin molecule types
 A(x~u~p)
 B()
end molecule types
begin observables
 Molecules NB B()
 Molecules P_count A(x~p)
end observables
begin seed species
 A(x~u) 1
 B() 10
end seed species
begin reaction rules
 R: A(x~u) -> A(x~p) exp(-k*NB())
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    const auto& rule = lowered.model.expanded_rules.front();
    assert(rule.rate_law.kind == nfnext::RateLawKind::Function);
    assert(rule.rate_law.expression.find("exp(") != std::string::npos);
    assert(rule.rate_law.expression.find("observable_") != std::string::npos);

    // Independent first-event law: the only rule fires at rate exp(-1), so
    // P(P at T) = 1 - exp(-exp(-1) * T) over fixed seeds.
    const double rate = std::exp(-1.0);
    const double T = 2.0;
    const double expected = 1.0 - std::exp(-rate * T);
    constexpr std::size_t runs = 200;
    std::size_t converted = 0;
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, T};
    for (std::size_t i = 0; i < runs; ++i) {
        request.seed = 60613 + i;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        assert(result.rows.back()[2] == 0.0 || result.rows.back()[2] == 1.0);
        if (result.rows.back()[2] > 0.5) ++converted;
    }
    const double empirical = static_cast<double>(converted) / runs;
    const double epsilon = std::sqrt(std::log(2.0 / 0.01) / (2.0 * runs));
    assert(std::abs(empirical - expected) <= epsilon);
}

void executesConstantSeedSpecies() {
    // A constant seed is immutable for setConcentration actions, not a
    // different initialization rule. A zero-count constant sink seed must
    // therefore behave exactly like an absent seed (the localfunc corpus).
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
 A(x~u~p)
 Trash()
end molecule types
begin seed species
 $A(x~u) 2
 $Trash() 0
end seed species
begin observables
 Molecules U A(x~u)
 Molecules T Trash()
end observables
begin reaction rules
 R: A(x~u) -> A(x~p) 0.5
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "U", "T"}));
    assert(result.rows[0][1] == 2.0 && result.rows[0][2] == 0.0);
    assert(result.rows[1][2] == 0.0);
}

void rejectsUnrepresentablePackedSiteIndex() {
    // NFnext ActionIR and PredicateIR store packed site IDs as uint16_t.
    // A 65,537th component therefore cannot be represented: its zero-based
    // index is 65,536 and must be rejected instead of wrapping to site zero.
    std::ostringstream source;
    source << "begin molecule types\n  A(";
    constexpr std::size_t componentCount = 65'537;
    for (std::size_t index = 0; index < componentCount; ++index) {
        if (index != 0) source << ',';
        source << 'c' << index;
        if (index + 1 == componentCount) source << "~u";
    }
    source << ")\nend molecule types\n"
           << "begin reaction rules\n"
           << "  high_site: A(c65536~u) -> A(c65536~u) 1\n"
           << "end reaction rules\n";

    auto parsed = bng::parser::parseModel(source.str());
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (lowered.ok()) {
        std::cerr << "unrepresentable component index 65536 was accepted\n";
    }
    assert(!lowered.ok());
    assert(lowered.issues.size() == 1);
    assert(lowered.issues.front().message.find("uint16 site capacity") != std::string::npos);
    assert(lowered.model.expanded_rules.empty());
}

void rejectsMolecularityNodeIndexOverflow() {
    const auto maxNodeIndex = static_cast<std::size_t>(
        std::numeric_limits<std::uint16_t>::max());
    const auto maxNodeCount = maxNodeIndex + 1;
    nfnext::PatternIR boundary;
    for (std::size_t index = 0; index < maxNodeCount; ++index)
        boundary.addNode(0);
    boundary.requireSameComplex(0, maxNodeIndex);
    assert(boundary.nodes.size() == 65536);
    assert(boundary.molecularity.size() == 1);
    assert(boundary.molecularity.front().left == 0);
    assert(boundary.molecularity.front().right == 65535);

    std::ostringstream source;
    source << "begin parameters\n  k 1\nend parameters\n"
           << "begin molecule types\n  A(x)\n  B(y)\nend molecule types\n"
           << "begin reaction rules\n  overflow: ";
    // The first complex reaches node index 65,536; the '+' reactant adds
    // another node. Lowering must reject before either molecularity cast.
    for (std::size_t index = 0; index < maxNodeCount + 1; ++index) {
        if (index != 0) source << '.';
        source << "A()";
    }
    source << " + B() -> 0 k\nend reaction rules\n";
    const auto parsed = bng::parser::parseModel(source.str());
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(!lowered.ok());
    assert(lowered.model.expanded_rules.empty());
    assert(std::any_of(lowered.issues.begin(), lowered.issues.end(), [](const auto& item) {
        return item.message.find("uint16 molecularity capacity") != std::string::npos;
    }));
}

void lowersWholeSpeciesDeletionWithHiddenConnectedContext() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x)
  B(y~u~p)
  C(z)
end molecule types
begin reaction rules
  delete_A_and_transform_B: A(x!+) + B(y~u) -> B(y~p) k
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);
    assert(semantic.rules().front().forward().wholeSpeciesDeletions ==
           std::vector<std::size_t>{0});
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& item : lowered.issues)
            std::cerr << item.entity << ": " << item.message << '\n';
    }
    assert(lowered.ok());
    const auto& actions = lowered.model.expanded_rules.front().actions;

    // Exercise the lowered action through NFnext's existing graph transformation
    // runtime. A is matched, while C is omitted from the rule but is connected
    // to A in the runtime state; default deletion must remove the whole complex.
    const auto& model = lowered.model;
    const auto aType = moleculeTypeId(model, "A");
    const auto bType = moleculeTypeId(model, "B");
    const auto cType = moleculeTypeId(model, "C");
    const auto aSite = siteIndex(model, aType, "x");
    const auto bSite = siteIndex(model, bType, "y");
    const auto cSite = siteIndex(model, cType, "z");
    nfnext::GenericGraphState state(model);
    const auto a = state.create(aType);
    const auto b = state.create(bType);
    const auto c = state.create(cType);
    state.setSiteState(b, static_cast<std::uint16_t>(bSite), 0);
    state.bind(a, static_cast<std::uint16_t>(aSite), c, static_cast<std::uint16_t>(cSite));
    nfnext::MatchEmbedding embedding;
    embedding.bindNode(0, a);
    embedding.bindNode(1, b);
    executeLoweredDeletionActions(actions, embedding, state);
    assert(state.liveCount() == 1);
    assert(!state.alive(a));
    assert(!state.alive(c));
    assert(state.alive(b));
    assert(state.siteState(b, static_cast<std::uint16_t>(bSite)) == 1);
    assert(actions.size() == 2);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::DestroyComplex;
    }) == 1);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::Destroy;
    }) == 0);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::SetSiteState;
    }) == 1);
    const auto wholeSpeciesAction = std::find_if(
        actions.begin(), actions.end(), [](const auto& action) {
            return action.kind == nfnext::ActionKind::DestroyComplex;
        });
    assert(wholeSpeciesAction != actions.end());
    assert(wholeSpeciesAction->target_node == 0);
    assert(wholeSpeciesAction->molecule_type == 0);
}

void lowersExplicitBondAndHiddenContextAsOneSpeciesDeletion() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x)
  D(y,z)
  B(s~u~p)
  C(q)
end molecule types
begin reaction rules
  delete_AD_and_transform_B: A(x!1).D(y!1,z!+) + B(s~u) -> B(s~p) k
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);
    assert(semantic.rules().front().forward().wholeSpeciesDeletions ==
           std::vector<std::size_t>{0});
    assert(std::any_of(
        semantic.rules().front().forward().mutations.begin(),
        semantic.rules().front().forward().mutations.end(), [](const auto& mutation) {
            return mutation.kind == bng::compile::MutationKind::DeleteBond &&
                   mutation.source.patternIndex == 0 && mutation.partner.patternIndex == 0;
        }));

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& item : lowered.issues)
            std::cerr << item.entity << ": " << item.message << '\n';
    }
    assert(lowered.ok());
    const auto& actions = lowered.model.expanded_rules.front().actions;

    const auto& model = lowered.model;
    const auto aType = moleculeTypeId(model, "A");
    const auto dType = moleculeTypeId(model, "D");
    const auto bType = moleculeTypeId(model, "B");
    const auto cType = moleculeTypeId(model, "C");
    const auto aSite = siteIndex(model, aType, "x");
    const auto dY = siteIndex(model, dType, "y");
    const auto dZ = siteIndex(model, dType, "z");
    const auto bSite = siteIndex(model, bType, "s");
    const auto cSite = siteIndex(model, cType, "q");
    nfnext::GenericGraphState state(model);
    const auto a = state.create(aType);
    const auto d = state.create(dType);
    const auto b = state.create(bType);
    const auto c = state.create(cType);
    state.setSiteState(b, static_cast<std::uint16_t>(bSite), 0);
    state.bind(a, static_cast<std::uint16_t>(aSite), d, static_cast<std::uint16_t>(dY));
    state.bind(d, static_cast<std::uint16_t>(dZ), c, static_cast<std::uint16_t>(cSite));
    nfnext::MatchEmbedding embedding;
    embedding.bindNode(0, a);
    embedding.bindNode(1, d);
    embedding.bindNode(2, b);
    executeLoweredDeletionActions(actions, embedding, state);
    assert(state.liveCount() == 1);
    assert(!state.alive(a));
    assert(!state.alive(d));
    assert(!state.alive(c));
    assert(state.alive(b));
    assert(state.siteState(b, static_cast<std::uint16_t>(bSite)) == 1);

    assert(actions.size() == 2);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::DestroyComplex;
    }) == 1);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::Destroy;
    }) == 0);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::Unbind;
    }) == 0);
    const auto wholeSpeciesAction = std::find_if(
        actions.begin(), actions.end(), [](const auto& action) {
            return action.kind == nfnext::ActionKind::DestroyComplex;
        });
    assert(wholeSpeciesAction != actions.end());
    assert(wholeSpeciesAction->target_node == 0);
    assert(wholeSpeciesAction->molecule_type == 0);
}

void loweredReactantPatternRequiresOneSharedComplex() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x)
  D(y,z)
  B(s~u~p,t)
  C(q,w)
end molecule types
begin reaction rules
  delete_AD_and_transform_B: A().D() + B(s~u) -> B(s~p) k
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);
    assert(semantic.rules().front().forward().wholeSpeciesDeletions ==
           std::vector<std::size_t>{0});

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& item : lowered.issues)
            std::cerr << item.entity << ": " << item.message << '\n';
    }
    assert(lowered.ok());
    const auto& model = lowered.model;
    const auto& rule = model.expanded_rules.front();
    const auto aType = moleculeTypeId(model, "A");
    const auto dType = moleculeTypeId(model, "D");
    const auto bType = moleculeTypeId(model, "B");
    const auto cType = moleculeTypeId(model, "C");
    const auto aSite = siteIndex(model, aType, "x");
    const auto dY = siteIndex(model, dType, "y");
    const auto dZ = siteIndex(model, dType, "z");
    const auto bSite = siteIndex(model, bType, "s");
    const auto bT = siteIndex(model, bType, "t");
    const auto cSite = siteIndex(model, cType, "q");
    const auto cW = siteIndex(model, cType, "w");
    nfnext::GenericMatcher matcher(model);

    nfnext::GenericGraphState disconnected(model);
    disconnected.create(aType);
    disconnected.create(dType);
    const auto disconnectedB = disconnected.create(bType);
    disconnected.setSiteState(disconnectedB, static_cast<std::uint16_t>(bSite), 0);
    const auto disconnectedMatches = matcher.enumerate(rule.pattern, disconnected);
    if (!disconnectedMatches.empty())
        std::cerr << "disconnected A and D unexpectedly matched as one BNGL pattern ("
                  << disconnectedMatches.size() << " embedding(s))\n";
    assert(disconnectedMatches.empty());

    nfnext::GenericGraphState sameComplexAcrossPlus(model);
    const auto sharedA = sameComplexAcrossPlus.create(aType);
    const auto sharedD = sameComplexAcrossPlus.create(dType);
    const auto sharedB = sameComplexAcrossPlus.create(bType);
    const auto sharedC = sameComplexAcrossPlus.create(cType);
    sameComplexAcrossPlus.setSiteState(sharedB, static_cast<std::uint16_t>(bSite), 0);
    sameComplexAcrossPlus.bind(sharedA, static_cast<std::uint16_t>(aSite),
                               sharedD, static_cast<std::uint16_t>(dY));
    sameComplexAcrossPlus.bind(sharedD, static_cast<std::uint16_t>(dZ),
                               sharedC, static_cast<std::uint16_t>(cSite));
    sameComplexAcrossPlus.bind(sharedC, static_cast<std::uint16_t>(cW),
                               sharedB, static_cast<std::uint16_t>(bT));
    assert(matcher.enumerate(rule.pattern, sameComplexAcrossPlus).empty());

    nfnext::GenericGraphState connected(model);
    const auto a = connected.create(aType);
    const auto d = connected.create(dType);
    const auto b = connected.create(bType);
    const auto c = connected.create(cType);
    connected.setSiteState(b, static_cast<std::uint16_t>(bSite), 0);
    connected.bind(a, static_cast<std::uint16_t>(aSite),
                   d, static_cast<std::uint16_t>(dY));
    connected.bind(d, static_cast<std::uint16_t>(dZ),
                   c, static_cast<std::uint16_t>(cSite));
    const auto connectedMatches = matcher.enumerate(rule.pattern, connected);
    assert(connectedMatches.size() == 1);
    executeLoweredDeletionActions(
        rule.actions, transformationEmbedding(connectedMatches.front()), connected);
    assert(connected.liveCount() == 1);
    assert(!connected.alive(a));
    assert(!connected.alive(d));
    assert(!connected.alive(c));
    assert(connected.alive(b));
    assert(connected.siteState(b, static_cast<std::uint16_t>(bSite)) == 1);
}

void deleteMoleculesRemainsMoleculeScoped() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x)
  D(y,z)
  B(s~u~p)
  C(q)
end molecule types
begin reaction rules
  delete_AD_and_transform_B: A(x!1).D(y!1,z!+) + B(s~u) -> B(s~p) k DeleteMolecules
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);
    assert(semantic.rules().front().forward().wholeSpeciesDeletions.empty());

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& item : lowered.issues)
            std::cerr << item.entity << ": " << item.message << '\n';
    }
    assert(lowered.ok());
    const auto& actions = lowered.model.expanded_rules.front().actions;
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::DestroyComplex;
    }) == 0);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::Destroy;
    }) == 2);
    assert(std::count_if(actions.begin(), actions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::SetSiteState;
    }) == 1);

    const auto& model = lowered.model;
    const auto aType = moleculeTypeId(model, "A");
    const auto dType = moleculeTypeId(model, "D");
    const auto bType = moleculeTypeId(model, "B");
    const auto cType = moleculeTypeId(model, "C");
    const auto aSite = siteIndex(model, aType, "x");
    const auto dY = siteIndex(model, dType, "y");
    const auto dZ = siteIndex(model, dType, "z");
    const auto bSite = siteIndex(model, bType, "s");
    const auto cSite = siteIndex(model, cType, "q");
    nfnext::GenericGraphState state(model);
    const auto a = state.create(aType);
    const auto d = state.create(dType);
    const auto b = state.create(bType);
    const auto c = state.create(cType);
    state.setSiteState(b, static_cast<std::uint16_t>(bSite), 0);
    state.bind(a, static_cast<std::uint16_t>(aSite), d, static_cast<std::uint16_t>(dY));
    state.bind(d, static_cast<std::uint16_t>(dZ), c, static_cast<std::uint16_t>(cSite));
    nfnext::MatchEmbedding embedding;
    embedding.bindNode(0, a);
    embedding.bindNode(1, d);
    embedding.bindNode(2, b);
    executeLoweredDeletionActions(actions, embedding, state);
    assert(state.liveCount() == 2);
    assert(!state.alive(a));
    assert(!state.alive(d));
    assert(state.alive(b));
    assert(state.siteState(b, static_cast<std::uint16_t>(bSite)) == 1);
    assert(state.alive(c));
    assert(!state.bound(c, static_cast<std::uint16_t>(cSite)));
}

void rejectsSimultaneousMoleculeReplacement() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x)
  B(y)
  C(z)
end molecule types
begin reaction rules
  replace_B_with_C: A(x!1).B(y!1) -> A(x) + C(z) k
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(!lowered.ok());
    assert(lowered.model.expanded_rules.empty());
    assert(std::any_of(lowered.issues.begin(), lowered.issues.end(), [](const auto& item) {
        return item.message.find("simultaneous molecule replacement requires orphan-context semantics") !=
               std::string::npos;
    }));
}

void reverseDirectionRetainsWholeSpeciesDeletionScope() {
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  kf 1
  kr 1
end parameters
begin molecule types
  A(x~u~p)
  B()
end molecule types
begin reaction rules
  reversible_add_B: A(x~u) <-> A(x~p) + B() kf, kr
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    assert(semantic.rules().size() == 1);
    assert(semantic.rules().front().reverse().has_value());
    assert(semantic.rules().front().reverse()->wholeSpeciesDeletions ==
           std::vector<std::size_t>{1});

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    if (!lowered.ok()) {
        for (const auto& item : lowered.issues)
            std::cerr << item.entity << ": " << item.message << '\n';
    }
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 2);
    const auto& reverseActions = lowered.model.expanded_rules.back().actions;
    assert(reverseActions.size() == 2);
    assert(std::count_if(reverseActions.begin(), reverseActions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::DestroyComplex;
    }) == 1);
    assert(std::count_if(reverseActions.begin(), reverseActions.end(), [](const auto& action) {
        return action.kind == nfnext::ActionKind::Destroy;
    }) == 0);
    const auto wholeSpeciesAction = std::find_if(
        reverseActions.begin(), reverseActions.end(), [](const auto& action) {
            return action.kind == nfnext::ActionKind::DestroyComplex;
        });
    assert(wholeSpeciesAction != reverseActions.end());
    assert(wholeSpeciesAction->target_node == 1);
    assert(wholeSpeciesAction->molecule_type == 1);
}

void lowersCompartmentDeclarations() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin compartments
  EC 3 100.0
  PM 2 10.0 EC
  CP 3 50.0 PM
end compartments
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  R1: A() -> 0 0.1
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.compartments.size() == 3);

    const auto& c0 = lowered.model.compartments[0];
    assert(c0.name == "EC");
    assert(c0.dimensions == 3);
    assert(c0.volume == 100.0);
    assert(!c0.parent.has_value());

    const auto& c1 = lowered.model.compartments[1];
    assert(c1.name == "PM");
    assert(c1.dimensions == 2);
    assert(c1.volume == 10.0);
    assert(c1.parent.has_value());
    assert(*c1.parent == c0.id);

    const auto& c2 = lowered.model.compartments[2];
    assert(c2.name == "CP");
    assert(c2.dimensions == 3);
    assert(c2.volume == 50.0);
    assert(c2.parent.has_value());
    assert(*c2.parent == c1.id);

    // Positive control: execution with compartments is now supported
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    const auto execResult = nfnext::executeFromBioNetGen(semantic, req);
    assert(!execResult.rows.empty());

    // Negative control: compartment with zero volume is refused fail-closed
    const auto astBadComp = bng::parser::parseModel(R"BNGL(
begin compartments
  EC 3 0.0
end compartments
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
)BNGL");
    const bng::compile::CompiledModel semanticBadComp(*astBadComp);
    bool refused = false;
    try {
        nfnext::executeFromBioNetGen(semanticBadComp, req);
    } catch (const std::exception& e) {
        refused = true;
        assert(std::string(e.what()).find("compartment") != std::string::npos);
    }
    assert(refused);

    // Semantic differentiation: model with different volume has different fingerprint and canonical bytes
    const auto ast2 = bng::parser::parseModel(R"BNGL(
begin compartments
  EC 3 200.0
  PM 2 10.0 EC
  CP 3 50.0 PM
end compartments
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  R1: A() -> 0 0.1
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semantic2(*ast2);
    const auto lowered2 = nfnext::lowerFromBioNetGen(semantic2);
    assert(lowered2.ok());
    assert(lowered.model.fingerprint() != lowered2.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(lowered2.model).canonicalBytes());
}

void lowersEnergyPatterns() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  G0 -3.5
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 10
end seed species
begin energy patterns
  ep1: A(x~p) G0
end energy patterns
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.energy_patterns.size() == 1);
    const auto& ep = lowered.model.energy_patterns[0];
    assert(ep.label == "ep1");
    assert(ep.energy == -3.5);
    assert(ep.expression == "G0");
    assert(ep.pattern.nodes.size() == 1);
    assert(ep.pattern.nodes[0].constraints.size() == 2);
    assert(ep.pattern.nodes[0].constraints[0].kind == nfnext::PatternIR::SiteConstraintKind::State);
    assert(ep.pattern.nodes[0].constraints[1].kind == nfnext::PatternIR::SiteConstraintKind::Free);

    // Energy patterns on an elementary-rate rule do not require energy
    // modulation; execution is supported when otherwise valid.
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    const auto exec = nfnext::executeFromBioNetGen(semantic, req);
    assert(exec.columns.size() == 1);
    assert(exec.rows.size() == 2);

    // Semantic differentiation: differing energy value yields different fingerprint
    const auto ast2 = bng::parser::parseModel(R"BNGL(
begin parameters
  G0 -1.0
end parameters
begin molecule types
  A(x~u~p)
end molecule types
begin seed species
  A(x~u) 10
end seed species
begin energy patterns
  ep1: A(x~p) G0
end energy patterns
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semantic2(*ast2);
    const auto lowered2 = nfnext::lowerFromBioNetGen(semantic2);
    assert(lowered2.ok());
    assert(lowered.model.fingerprint() != lowered2.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(lowered2.model).canonicalBytes());
}

void lowersPopulationMaps() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
end molecule types
begin population maps
  A(x~p) -> PopA() 0.5
end population maps
begin seed species
  A(x~u) 10
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.population_maps.size() == 1);
    const auto& pop = lowered.model.population_maps[0];
    assert(pop.population_name == "PopA");
    assert(pop.rate == 0.5);
    assert(pop.pattern.nodes.size() == 1);
    assert(pop.pattern.nodes[0].constraints.size() == 1);
    assert(pop.pattern.nodes[0].constraints[0].kind == nfnext::PatternIR::SiteConstraintKind::State);

    // This model does not declare `begin population types PopA()`, so the
    // product is not a declared population type: the map is outside the
    // executable shape and no rule is synthesized for it.
    for (const auto& rule : lowered.model.expanded_rules)
        assert(rule.annotations.count("bng.population_map_index") == 0);
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    bool refused = false;
    try {
        nfnext::executeFromBioNetGen(semantic, req);
    } catch (const std::exception& e) {
        refused = true;
        assert(std::string(e.what()).find("population map") != std::string::npos);
    }
    assert(refused);

    // Semantic differentiation: differing population name yields different fingerprint
    const auto ast2 = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
end molecule types
begin population maps
  A(x~p) -> PopB() 0.5
end population maps
begin seed species
  A(x~u) 10
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semantic2(*ast2);
    const auto lowered2 = nfnext::lowerFromBioNetGen(semantic2);
    assert(lowered2.ok());
    assert(lowered.model.fingerprint() != lowered2.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(lowered2.model).canonicalBytes());
}

void lowersDynamicPopulationMapRates() {
    // A dynamic population-map rate is preserved for representation consumers
    // and, for the supported shape, lowered to an executable runtime Function
    // rate law. The product type is declared so the map is within that shape.
    const auto parseDynamic = [](const std::string& rate) {
        return bng::parser::parseModel(
            "begin parameters\n k 0.5\nend parameters\n"
            "begin molecule types\n A(x~p)\nend molecule types\n"
            "begin population types\n PopA()\nend population types\n"
            "begin observables\n Molecules U A(x~p)\nend observables\n"
            "begin seed species\n A(x~p) 10\nend seed species\n"
            "begin reaction rules\n R1: A(x~p) -> A(x~p) k\nend reaction rules\n"
            "begin population maps\n A(x~p) -> PopA() " + rate + "\nend population maps\n");
    };
    const auto ast = parseDynamic("k * U()");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.population_maps.size() == 1);
    const auto& pop = lowered.model.population_maps[0];
    assert(pop.rate == 0.0);
    assert(pop.rate_expression.find("U()") != std::string::npos);
    bool warned = false;
    for (const auto& entry : lowered.issues) {
        assert(entry.severity != nfnext::BngLoweringSeverity::Error);
        if (entry.severity == nfnext::BngLoweringSeverity::Warning &&
            entry.message.find("dynamic population map rate") != std::string::npos) {
            warned = true;
        }
    }
    assert(warned);
    // The supported dynamic map also produces an executable Function rule.
    assert(lowered.model.expanded_rules.size() == 2);
    const auto& mapRule = lowered.model.expanded_rules.back();
    assert(mapRule.annotations.count("bng.population_map_index") == 1);
    assert(mapRule.rate_law.kind == nfnext::RateLawKind::Function);
    assert(mapRule.rate_law.expression.find("observable_") != std::string::npos);

    // Execution now runs the supported map instead of refusing it.
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    req.seed = 11;
    const auto result = nfnext::executeFromBioNetGen(semantic, req);
    assert(result.rows.size() == 2);
    assert(result.rows[0][1] == 10.0);
    assert(result.rows[1][1] < 10.0);

    // The dynamic expression participates in canonical identity: a different
    // rate law is a different represented model, not the same static zero.
    const auto ast2 = parseDynamic("k * U() + 1");
    const bng::compile::CompiledModel semantic2(*ast2);
    const auto lowered2 = nfnext::lowerFromBioNetGen(semantic2);
    assert(lowered2.ok());
    assert(lowered.model.fingerprint() != lowered2.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(lowered2.model).canonicalBytes());
}

// Exact mean of a pure death process X(0)=n0 with death rate lambda_n from
// n -> n-1 at time T. P(X(T)=m|X(0)=n0) for distinct lambda_n is
//   (prod_{k=m+1}^{n0} lambda_k) *
//     sum_{i=m}^{n0} exp(-lambda_i T) / prod_{j=m,j!=i}^{n0} (lambda_j - lambda_i)
// (lambda_0 = 0). Written independently of the NFnext product so it is a
// genuine oracle, not a restatement of the implementation.
double pureDeathMean(double T, std::size_t n0,
                     const std::function<double(std::size_t)>& deathRate) {
    const auto lambda = [&](std::size_t n) { return n == 0 ? 0.0 : deathRate(n); };
    double mean = 0.0;
    for (std::size_t m = 0; m <= n0; ++m) {
        double product = 1.0;
        for (std::size_t k = m + 1; k <= n0; ++k) product *= lambda(k);
        double sum = 0.0;
        for (std::size_t i = m; i <= n0; ++i) {
            double denominator = 1.0;
            for (std::size_t j = m; j <= n0; ++j) {
                if (j == i) continue;
                denominator *= (lambda(j) - lambda(i));
            }
            sum += std::exp(-lambda(i) * T) / denominator;
        }
        mean += static_cast<double>(m) * product * sum;
    }
    return mean;
}

void executesDynamicPopulationMapRate() {
    // Reference fixture (release case issue-147): BNG2 lowers
    //   A(x~u) -> A_pop()  k_gather*U()
    // to an observable-dependent map rule. The supported shape now executes.
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k_gather 0.01
end parameters
begin molecule types
  A(x~u)
end molecule types
begin population types
  A_pop()
end population types
begin seed species
  A(x~u) 100
end seed species
begin observables
  Molecules U A(x~u)
  Molecules P A_pop()
end observables
begin reaction rules
  R1: A(x~u) -> A(x~u) k_gather
end reaction rules
begin population maps
  A(x~u) -> A_pop() k_gather * U()
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    // The identity rule plus one synthesized executable map rule.
    assert(lowered.model.expanded_rules.size() == 2);
    bool saw_function_map = false;
    for (const auto& rule : lowered.model.expanded_rules) {
        if (rule.annotations.count("bng.population_map_index")) {
            assert(rule.rate_law.kind == nfnext::RateLawKind::Function);
            assert(rule.rate_law.expression.find("observable_") != std::string::npos);
            assert(rule.pattern.nodes.size() == 1);
            assert(rule.actions.size() == 2);
            saw_function_map = true;
        }
    }
    assert(saw_function_map);

    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    req.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, req);
    assert((result.columns == std::vector<std::string>{"time", "U", "P"}));
    assert(result.rows.size() == 2);
    assert(result.rows[0][1] == 100.0 && result.rows[0][2] == 0.0);
    assert(result.rows[1][1] < 100.0);
    assert(std::abs(result.rows[1][1] + result.rows[1][2] - 100.0) < 1e-9);
}

void populationMapConvertsOnlyWholeComplexes() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x)
  B(y)
end molecule types
begin population types
  Pool()
end population types
begin seed species
  A(x) 3
  A(x!1).B(y!1) 2
end seed species
begin observables
  Molecules Particles A()
  Species Bound A(x!1).B(y!1)
  Molecules Population Pool()
end observables
begin population maps
  A(x) -> Pool() 100
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.rows.front() == std::vector<double>{0.0, 5.0, 2.0, 0.0}));
    assert((result.rows.back() == std::vector<double>{1.0, 2.0, 2.0, 3.0}));
    assert(result.event_count == 3);
}

void compartmentPopulationMapsPreserveLocation() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin compartments
  first 3 1
  second 3 2
end compartments
begin molecule types
  A(x)
end molecule types
begin population types
  Pool()
end population types
begin seed species
  @first:A(x) 3
  @second:A(x) 2
end seed species
begin observables
  Molecules First @first:Pool()
  Molecules Second @second:Pool()
  Molecules All Pool()
end observables
begin population maps
  first_map: @first:A(x) -> Pool() 100
  second_map: @second:A(x) -> Pool() 100
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.rows.back() == std::vector<double>{1.0, 3.0, 2.0, 5.0}));
    assert(result.event_count == 5);
}

void populationMapStopsAtObservableThreshold() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A()
end molecule types
begin population types
  Pool()
end population types
begin seed species
  A() 4
end seed species
begin observables
  Molecules Left A()
  Molecules Pooled Pool()
end observables
begin population maps
  A() -> Pool() if(Left() > 1, 4 / (Left() - 1), 0)
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0, 5.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.rows.front() == std::vector<double>{0.0, 4.0, 0.0}));
    assert((result.rows.back() == std::vector<double>{5.0, 1.0, 3.0}));
    assert(result.event_count == 3);
}

void populationMapExecutesNamedSpeciesRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x)
end molecule types
begin population types
  Pool()
end population types
begin seed species
  A(x) 4
end seed species
begin observables
  Species Free A(x)
  Molecules Pooled Pool()
end observables
begin functions
  Gate() = if(Free > 1, 4, 0)
end functions
begin population maps
  A(x) -> Pool() Gate()
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 5.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.rows.back() == std::vector<double>{5.0, 1.0, 3.0}));
    assert(result.event_count == 3);
}

void dynamicPopulationMapRateMatchesExactSSA() {
    // Map propensity = rate * (# A(x~u) matches) = (k*U) * U with U = n.
    // Starting from n0=4 that is a pure death process with lambda_n = k*n^2,
    // k=0.5. A wrong implementation that ignores the observable dependence
    // would use lambda_n = k*n; the two means differ by >1 at T=1.
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u)
end molecule types
begin population types
  A_pop()
end population types
begin seed species
  A(x~u) 4
end seed species
begin observables
  Molecules U A(x~u)
  Molecules P A_pop()
end observables
begin reaction rules
  R: A(x~u) -> A(x~u) k
end reaction rules
begin population maps
  A(x~u) -> A_pop() k * U()
end population maps
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());

    constexpr double T = 1.0;
    constexpr std::size_t runCount = 400;
    const double expected = pureDeathMean(T, 4, [](std::size_t n) { return 0.5 * n * n; });
    const double wrong = pureDeathMean(T, 4, [](std::size_t n) { return 0.5 * n; });
    double empirical = 0.0;
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, T};
    for (std::size_t run = 0; run < runCount; ++run) {
        request.seed = 771337 + run;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        const double u = result.rows.back()[1];
        const double p = result.rows.back()[2];
        assert(std::abs(u + p - 4.0) < 1e-9);
        empirical += u;
    }
    empirical /= static_cast<double>(runCount);
    // ~7 standard errors at this sample count; far below the wrong-law gap.
    assert(std::abs(empirical - expected) < 0.25);
    assert(std::abs(empirical - wrong) > 0.5);
}

void refusesUnsupportedPopulationMapRateShapes() {
    const auto expectRefusal = [](const std::string& rate,
                                  const std::string& extraBlock = std::string()) {
        const auto ast = bng::parser::parseModel(
            "begin parameters\n k 0.5\nend parameters\n"
            "begin molecule types\n A(x~u)\nend molecule types\n"
            "begin population types\n A_pop()\nend population types\n"
            + extraBlock +
            "begin seed species\n A(x~u) 4\nend seed species\n"
            "begin reaction rules\n R: A(x~u) -> A(x~u) k\nend reaction rules\n"
            "begin population maps\n A(x~u) -> A_pop() " + rate + "\nend population maps\n");
        assert(ast);
        const bng::compile::CompiledModel semantic(*ast);
        assert(semantic.valid());
        nfnext::BngExecutionRequest request;
        request.sample_times = {0.0, 1.0};
        bool refused = false;
        try { nfnext::executeFromBioNetGen(semantic, request); }
        catch (const std::exception& e) {
            refused = true;
            assert(std::string(e.what()).find("population map") != std::string::npos);
        }
        assert(refused);
    };
    // Time-dependent rate is not representable as a runtime observable rate.
    expectRefusal("k * time()");
}

void lowersDynamicEnergyPatterns() {
    // A dynamic energy expression is representable as source text even though
    // it has no static energy value. NFIR lowering must preserve it for
    // representation consumers; rate expansion still governs execution.
    const auto parseDynamic = [](const std::string& energy) {
        return bng::parser::parseModel(
            "begin parameters\n G0 1.0\nend parameters\n"
            "begin molecule types\n A(x~u~p)\nend molecule types\n"
            "begin observables\n Molecules U A(x~u)\nend observables\n"
            "begin seed species\n A(x~u) 10\nend seed species\n"
            "begin reaction rules\n R1: A(x~u) -> A(x~p) 0.1\nend reaction rules\n"
            "begin energy patterns\n ep1: A(x~p) " + energy + "\nend energy patterns\n");
    };
    const auto ast = parseDynamic("G0 * U()");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.energy_patterns.size() == 1);
    const auto& ep = lowered.model.energy_patterns[0];
    assert(ep.energy == 0.0);
    assert(ep.expression.find("U()") != std::string::npos);
    bool warned = false;
    for (const auto& entry : lowered.issues) {
        assert(entry.severity != nfnext::BngLoweringSeverity::Error);
        if (entry.severity == nfnext::BngLoweringSeverity::Warning &&
            entry.message.find("dynamic energy pattern") != std::string::npos) {
            warned = true;
        }
    }
    assert(warned);

    // The dynamic expression participates in canonical identity.
    const auto ast2 = parseDynamic("G0 * U() + 1");
    const bng::compile::CompiledModel semantic2(*ast2);
    const auto lowered2 = nfnext::lowerFromBioNetGen(semantic2);
    assert(lowered2.ok());
    assert(lowered.model.fingerprint() != lowered2.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(lowered2.model).canonicalBytes());
}

void executesDynamicEnergyPatternRate() {
    // A dynamic energy expression must change the Arrhenius propensity at
    // runtime. Here the energy pattern gives state u an energy of
    // G0 * NB() = 0.1 * 10 = 1, so the two-state chain has
    //   kf = exp(-(Ea + phi*(-1))) = exp(-0.5)
    //   kr = exp(-(Ea + (1-phi)*(+1))) = exp(-1.5)
    // A silently zeroed dynamic energy would give kf = kr = exp(-1) instead.
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  G0 0.1
  phi 0.5
  Ea 1
end parameters
begin molecule types
  A(x~u~p)
  B()
end molecule types
begin observables
  Molecules NB B()
  Molecules P_count A(x~p)
end observables
begin seed species
  A(x~u) 1
  B() 10
end seed species
begin energy patterns
  ep1: A(x~u) G0 * NB()
end energy patterns
begin reaction rules
  fwd: A(x~u) -> A(x~p) Arrhenius(phi, Ea)
  rev: A(x~p) -> A(x~u) Arrhenius(phi, Ea)
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 2);

    // Lowering invariant: a dynamic energy contribution is a runtime function,
    // not a constant folded as if the energy were zero.
    bool saw_dynamic = false;
    for (const auto& rule : lowered.model.expanded_rules) {
        if (rule.rate_law.kind == nfnext::RateLawKind::Function) {
            saw_dynamic = true;
            assert(rule.rate_law.expression.find("observable_") != std::string::npos);
        }
    }
    assert(saw_dynamic);

    // Evaluate the compiled rates against the seeded observable value.
    const auto obsId = static_cast<nfnext::ObservableId>(semantic.observables().front().id.value());
    nfnext::FunctionEnvironment environment;
    environment.addObservable("observable_" + std::to_string(obsId), 10.0, obsId);
    bool saw_forward_rate = false;
    bool saw_reverse_rate = false;
    for (const auto& rule : lowered.model.expanded_rules) {
        if (rule.rate_law.kind != nfnext::RateLawKind::Function) continue;
        const auto compiled = nfnext::FunctionCompiler().compile(rule.rate_law.expression, environment);
        const double rate = compiled.evaluate(environment);
        if (std::abs(rate - std::exp(-0.5)) < 1e-9) saw_forward_rate = true;
        if (std::abs(rate - std::exp(-1.5)) < 1e-9) saw_reverse_rate = true;
    }
    assert(saw_forward_rate);
    assert(saw_reverse_rate);

    // Independent analytic law: a two-state CTMC with constant rates
    // kf, kr has P_p(T) = kf/(kf+kr) * (1 - exp(-(kf+kr) T)).
    const double kf = std::exp(-0.5);
    const double kr = std::exp(-1.5);
    const double T = 2.0;
    const double expected = kf / (kf + kr) * (1.0 - std::exp(-(kf + kr) * T));

    constexpr std::size_t runCount = 200;
    std::size_t in_p = 0;
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, T};
    for (std::size_t run = 0; run < runCount; ++run) {
        request.seed = 20261119 + run;
        const auto result = nfnext::executeFromBioNetGen(semantic, request);
        assert(result.columns.size() == 3);
        const double p = result.rows.back()[2];
        assert(std::abs(p - 0.0) < 1e-9 || std::abs(p - 1.0) < 1e-9);
        if (p > 0.5) ++in_p;
    }
    const double empirical = static_cast<double>(in_p) / runCount;
    const double epsilon = std::sqrt(std::log(2.0 / 0.01) / (2.0 * runCount));
    assert(std::abs(empirical - expected) <= epsilon);
}

void lowersModifierFlags() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
  B(y)
end molecule types
begin seed species
  A(x~u) 10
  B(y) 5
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1 MatchOnce
  R2: A(x~p) -> A(x~u) 0.2 TotalRate
  R3: A(x~p) + B(y) -> A(x~p!1).B(y!1) 0.3 MoveConnected
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 3);

    // Check expanded rules
    assert(lowered.model.expanded_rules[0].match_once);
    assert(!lowered.model.expanded_rules[0].total_rate);
    assert(!lowered.model.expanded_rules[0].move_connected);

    assert(!lowered.model.expanded_rules[1].match_once);
    assert(lowered.model.expanded_rules[1].total_rate);
    assert(!lowered.model.expanded_rules[1].move_connected);

    assert(!lowered.model.expanded_rules[2].match_once);
    assert(!lowered.model.expanded_rules[2].total_rate);
    assert(lowered.model.expanded_rules[2].move_connected);

    // Check rule families preserve these modifiers through compilation
    assert(lowered.model.rule_families.size() == 3);
    assert(lowered.model.rule_families[0].match_once);
    assert(lowered.model.rule_families[1].total_rate);
    assert(lowered.model.rule_families[2].move_connected);

    // Execution of rule modifiers (MatchOnce, TotalRate, MoveConnected) is now supported
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    assert(!res.rows.empty());

    // Semantic differentiation: paired model differing only in modifier flag
    const auto astNoMod = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
  B(y)
end molecule types
begin seed species
  A(x~u) 10
  B(y) 5
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
  R2: A(x~p) -> A(x~u) 0.2
  R3: A(x~p) + B(y) -> A(x~p!1).B(y!1) 0.3
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semanticNoMod(*astNoMod);
    const auto loweredNoMod = nfnext::lowerFromBioNetGen(semanticNoMod);
    assert(loweredNoMod.ok());
    assert(lowered.model.fingerprint() != loweredNoMod.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(loweredNoMod.model).canonicalBytes());
}

void lowersFilterPatterns() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
  B(y)
end molecule types
begin seed species
  A(x~u) 10
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1 include_reactants(1, A(x~u))
  R2: A(x~p) -> A(x~u) 0.2 exclude_reactants(1, B(y))
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 2);

    const auto& f0 = lowered.model.expanded_rules[0].filters;
    assert(f0.size() == 1);
    assert(f0[0].include);
    assert(!f0[0].products);
    assert(f0[0].pattern_index == 0);
    assert(f0[0].patterns.size() == 1);
    assert(f0[0].patterns[0].nodes.size() == 1);

    const auto& f1 = lowered.model.expanded_rules[1].filters;
    assert(f1.size() == 1);
    assert(!f1[0].include);
    assert(!f1[0].products);
    assert(f1[0].pattern_index == 0);
    assert(f1[0].patterns.size() == 1);
    assert(f1[0].patterns[0].nodes.size() == 1);

    // Rule families preserve filters through compilation
    assert(lowered.model.rule_families.size() == 2);
    assert(lowered.model.rule_families[0].filters.size() == 1);
    assert(lowered.model.rule_families[0].filters[0].include);
    assert(lowered.model.rule_families[1].filters.size() == 1);
    assert(!lowered.model.rule_families[1].filters[0].include);

    // Execution of rule filters is now supported
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    assert(!res.rows.empty());

    // Semantic differentiation: model without filters has distinct fingerprint
    const auto astNoFilter = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x~u~p)
  B(y)
end molecule types
begin seed species
  A(x~u) 10
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1
  R2: A(x~p) -> A(x~u) 0.2
end reaction rules
)BNGL");
    const bng::compile::CompiledModel semanticNoFilter(*astNoFilter);
    const auto loweredNoFilter = nfnext::lowerFromBioNetGen(semanticNoFilter);
    assert(loweredNoFilter.ok());
    assert(lowered.model.fingerprint() != loweredNoFilter.model.fingerprint());
    assert(nfnext::canonicalizeModel(lowered.model).canonicalBytes() !=
           nfnext::canonicalizeModel(loweredNoFilter.model).canonicalBytes());
}

void cacheRoundTripsNewModelFields() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin compartments
  EC 3 100.0
  PM 2 10.0 EC
end compartments
begin parameters
  G0 -2.0
end parameters
begin molecule types
  A(x~u~p)
  B(y)
end molecule types
begin energy patterns
  ep1: A(x~p) G0
end energy patterns
begin population maps
  A(x~p) -> PopA() 0.5
end population maps
begin seed species
  A(x~u) 10
end seed species
begin reaction rules
  R1: A(x~u) -> A(x~p) 0.1 MatchOnce include_reactants(1, A(x~u))
  R2: A(x~p) -> A(x~u) 0.2 TotalRate
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());

    const std::string cachePath = (std::filesystem::temp_directory_path() / "test_nfir_v6_cache.bin").string();
    nfnext::ModelCache::save(lowered.model, cachePath);
    const auto loaded = nfnext::ModelCache::load(cachePath);

    // Fingerprint preserved exactly across save/load
    assert(loaded.fingerprint() == lowered.model.fingerprint());

    // Compartments round-tripped
    assert(loaded.compartments.size() == lowered.model.compartments.size());
    assert(loaded.compartments.size() == 2);
    assert(loaded.compartments[0].name == "EC");
    assert(loaded.compartments[0].volume == 100.0);
    assert(loaded.compartments[1].name == "PM");
    assert(loaded.compartments[1].volume == 10.0);
    assert(loaded.compartments[1].parent == loaded.compartments[0].id);

    // Energy patterns round-tripped
    assert(loaded.energy_patterns.size() == lowered.model.energy_patterns.size());
    assert(loaded.energy_patterns.size() == 1);
    assert(loaded.energy_patterns[0].label == "ep1");
    assert(loaded.energy_patterns[0].energy == -2.0);
    assert(loaded.energy_patterns[0].expression == "G0");

    // Population maps round-tripped
    assert(loaded.population_maps.size() == lowered.model.population_maps.size());
    assert(loaded.population_maps.size() == 1);
    assert(loaded.population_maps[0].population_name == "PopA");
    assert(loaded.population_maps[0].rate == 0.5);

    // Rule families with modifiers and filters round-tripped
    assert(loaded.rule_families.size() == lowered.model.rule_families.size());
    assert(loaded.rule_families.size() == 2);
    assert(loaded.rule_families[0].match_once);
    assert(!loaded.rule_families[0].total_rate);
    assert(loaded.rule_families[0].filters.size() == 1);
    assert(loaded.rule_families[0].filters[0].include);
    assert(loaded.rule_families[0].filters[0].pattern_index == 0);

    assert(!loaded.rule_families[1].match_once);
    assert(loaded.rule_families[1].total_rate);
    assert(loaded.rule_families[1].filters.empty());

    std::error_code ec;
    std::filesystem::remove(cachePath, ec);

    // Delayed reactions and expression delay slots round-trip through ModelCache (v7+)
    const auto delayedAst = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
  tau_expr 2.0
  tau_rxn 1.5
  tau_nc 0.5
end parameters
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules ObsA A()
end observables
begin functions
  f_delay() = k * delay(ObsA, tau_expr)
end functions
begin reaction rules
  R_expr: 0 -> B() f_delay()
  R_rxn: A() -> B() k delay=tau_rxn
  R_nc: A() -> A() + B() k NonConsuming delay=tau_nc
end reaction rules
)BNGL");
    assert(delayedAst);
    const bng::compile::CompiledModel delayedSemantic(*delayedAst);
    assert(delayedSemantic.valid());
    const auto delayedLowered = nfnext::lowerFromBioNetGen(delayedSemantic);
    assert(delayedLowered.ok());
    assert(delayedLowered.model.delay_slots.size() == 1);
    assert(delayedLowered.model.rule_families.size() == 3);
    assert(delayedLowered.model.rule_families[0].delay_duration == 0.0);
    assert(delayedLowered.model.rule_families[1].delay_duration == 1.5);
    assert(!delayedLowered.model.rule_families[1].non_consuming_delay);
    assert(delayedLowered.model.rule_families[2].delay_duration == 0.5);
    assert(delayedLowered.model.rule_families[2].non_consuming_delay);

    const std::string delayedCachePath =
        (std::filesystem::temp_directory_path() / "test_nfir_v7_delay_cache.bin").string();
    nfnext::ModelCache::save(delayedLowered.model, delayedCachePath);
    const auto delayedLoaded = nfnext::ModelCache::load(delayedCachePath);
    assert(delayedLoaded.fingerprint() == delayedLowered.model.fingerprint());
    assert(delayedLoaded.delay_slots.size() == 1);
    assert(delayedLoaded.delay_slots[0].lag == 2.0);
    assert(delayedLoaded.delay_slots[0].observable_ids == delayedLowered.model.delay_slots[0].observable_ids);
    assert(delayedLoaded.rule_families.size() == 3);
    assert(delayedLoaded.rule_families[1].delay_duration == 1.5);
    assert(!delayedLoaded.rule_families[1].non_consuming_delay);
    assert(delayedLoaded.rule_families[2].delay_duration == 0.5);
    assert(delayedLoaded.rule_families[2].non_consuming_delay);

    auto mutatedDelay = delayedLoaded;
    mutatedDelay.rule_families[1].delay_duration = 3.0;
    assert(mutatedDelay.fingerprint() != delayedLoaded.fingerprint());
    auto mutatedSlot = delayedLoaded;
    mutatedSlot.delay_slots[0].lag = 4.0;
    assert(mutatedSlot.fingerprint() != delayedLoaded.fingerprint());

    std::filesystem::remove(delayedCachePath, ec);
}

void lowersStateChangeWithContextualSiteAndObservable() {
    // Issue #166: Lowering correspondence for a bounded state-change rule
    // with a non-unit rate, an unchanged contextual site, and state-sensitive observables.
    const auto parsed = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u~p,c~off~on)
end molecule types
begin seed species
  A(x~u,c~off) 1
end seed species
begin observables
  Molecules U A(x~u,c~off)
  Molecules P A(x~p,c~off)
end observables
begin reaction rules
  state_change_context: A(x~u,c~off) -> A(x~p,c~off) k
end reaction rules
)BNGL");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());

    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.molecule_types.size() == 1);
    assert(lowered.model.molecule_types[0].name == "A");
    assert(lowered.model.molecule_types[0].sites.size() == 2);
    assert(lowered.model.molecule_types[0].sites[0].name == "x");
    assert(lowered.model.molecule_types[0].sites[1].name == "c");

    assert(lowered.model.expanded_rules.size() == 1);
    const auto& rule = lowered.model.expanded_rules.front();
    assert(!rule.name.empty());
    assert(std::abs(rule.rate - 0.5) < 1e-12); // non-unit rate preserved

    // Pattern: 1 node of type 0
    assert(rule.pattern.nodes.size() == 1);
    assert(rule.pattern.nodes[0].molecule_type == 0);

    // Predicates: 4 predicates (both target site x and contextual site c constrained and free)
    assert(rule.predicates.size() == 4);
    // Site 0 (x~u)
    assert(rule.predicates[0].kind == nfnext::PredicateKind::SiteStateEq);
    assert(rule.predicates[0].molecule_type == 0);
    assert(rule.predicates[0].site == 0);
    assert(rule.predicates[0].value == 0); // x~u
    assert(rule.predicates[1].kind == nfnext::PredicateKind::SiteFree);
    assert(rule.predicates[1].site == 0);
    // Site 1 (c~off) - unchanged contextual site
    assert(rule.predicates[2].kind == nfnext::PredicateKind::SiteStateEq);
    assert(rule.predicates[2].molecule_type == 0);
    assert(rule.predicates[2].site == 1);
    assert(rule.predicates[2].value == 0); // c~off
    assert(rule.predicates[3].kind == nfnext::PredicateKind::SiteFree);
    assert(rule.predicates[3].site == 1);

    // Actions: exactly 1 action editing target site x; NO action on contextual site c!
    assert(rule.actions.size() == 1);
    assert(rule.actions[0].kind == nfnext::ActionKind::SetSiteState);
    assert(rule.actions[0].molecule_type == 0);
    assert(rule.actions[0].site == 0); // target site x
    assert(rule.actions[0].value == 1); // x~p

    // Execution check: evaluate observables before and after firing
    nfnext::BngExecutionRequest request;
    request.sample_times = {0.0, 1.0};
    request.seed = 42;
    const auto result = nfnext::executeFromBioNetGen(semantic, request);
    assert((result.columns == std::vector<std::string>{"time", "U", "P"}));
    assert(result.rows.size() == 2);
    // Initial state: U = 1, P = 0
    assert(result.rows[0][1] == 1.0);
    assert(result.rows[0][2] == 0.0);
    // After firing: U + P == 1 (conservation)
    assert(result.rows[1][1] + result.rows[1][2] == 1.0);

    // Negative case 1: Mutated target state (rule sets x to u instead of p)
    const auto badTargetParsed = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u~p,c~off~on)
end molecule types
begin seed species
  A(x~u,c~off) 1
end seed species
begin observables
  Molecules U A(x~u,c~off)
  Molecules P A(x~p,c~off)
end observables
begin reaction rules
  bad_target: A(x~u,c~off) -> A(x~u,c~off) k
end reaction rules
)BNGL");
    const bng::compile::CompiledModel badTargetSemantic(*badTargetParsed);
    const auto badTargetLowered = nfnext::lowerFromBioNetGen(badTargetSemantic);
    assert(badTargetLowered.ok());
    assert(badTargetLowered.model.expanded_rules.size() == 1);
    // Actions are empty because product is identical to reactant
    assert(badTargetLowered.model.expanded_rules[0].actions.empty());

    // Negative case 2: Wrong site unchanged (rule edits c to on, leaves x unchanged)
    const auto wrongSiteParsed = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.5
end parameters
begin molecule types
  A(x~u~p,c~off~on)
end molecule types
begin seed species
  A(x~u,c~off) 1
end seed species
begin observables
  Molecules U A(x~u,c~off)
  Molecules P A(x~p,c~off)
end observables
begin reaction rules
  wrong_site: A(x~u,c~off) -> A(x~u,c~on) k
end reaction rules
)BNGL");
    const bng::compile::CompiledModel wrongSiteSemantic(*wrongSiteParsed);
    const auto wrongSiteLowered = nfnext::lowerFromBioNetGen(wrongSiteSemantic);
    assert(wrongSiteLowered.ok());
    assert(wrongSiteLowered.model.expanded_rules.size() == 1);
    const auto& wsRule = wrongSiteLowered.model.expanded_rules[0];
    assert(wsRule.actions.size() == 1);
    // Discriminator: Action is on site 1 (c), NOT site 0 (x)!
    assert(wsRule.actions[0].site == 1); // Divergence detected!
}

void executesEnergyModulatedArrheniusBindingAndDynamicFunctionEnergy() {
    // 1. Bidirectional Arrhenius binding/unbinding with static bond energy G_bind = -1.0:
    //    k_fwd = exp(-(Ea + phi * G_bind)) = exp(-(1 - 0.5)) = exp(-0.5)
    //    k_rev = exp(-(Ea + (phi - 1) * G_bind)) = exp(-(1 + 0.5)) = exp(-1.5)
    //    For 1 A and 1 B, two-state CTMC with detailed balance k_fwd/k_rev = exp(-G_bind) = exp(1).
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  phi 0.5
  Ea 1.0
  G_bind -1.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 1
  B(a) 1
end seed species
begin energy patterns
  ep_bond: A(b!1).B(a!1) G_bind
end energy patterns
begin observables
  Molecules FreeA A(b)
  Molecules BoundAB A(b!1).B(a!1)
end observables
begin reaction rules
  bind: A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi, Ea), Arrhenius(phi, Ea)
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 2);
    const double kf = std::exp(-0.5);
    const double kr = std::exp(-1.5);
    assert(std::abs(lowered.model.expanded_rules[0].rate - kf) < 1e-12);
    assert(std::abs(lowered.model.expanded_rules[1].rate - kr) < 1e-12);

    const double T = 2.0;
    const double expectedBound = kf / (kf + kr) * (1.0 - std::exp(-(kf + kr) * T));
    constexpr std::size_t runCount = 256;
    std::size_t boundCount = 0;
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, T};
    for (std::size_t run = 0; run < runCount; ++run) {
        req.seed = 9001 + run;
        const auto res = nfnext::executeFromBioNetGen(semantic, req);
        assert(res.rows.back()[1] + res.rows.back()[2] == 1.0);
        if (res.rows.back()[2] > 0.5) ++boundCount;
    }
    const double empirical = static_cast<double>(boundCount) / runCount;
    const double se = std::sqrt(expectedBound * (1.0 - expectedBound) / runCount);
    assert(std::abs(empirical - expectedBound) <= 4.5 * se);

    // 2. Dynamic zero-argument user function inside an energy pattern expression
    //    and allosteric state-conditioned energy pattern A(x~p, y~on) G_coop.
    const auto allosteric = bng::parser::parseModel(R"BNGL(
begin parameters
  phi 0.5
  Ea 1.0
  G0 -0.2
end parameters
begin molecule types
  A(x~u~p,y~off~on)
  B()
end molecule types
begin seed species
  A(x~u,y~on) 1
  A(x~u,y~off) 1
  B() 10
end seed species
begin observables
  Molecules NB B()
  Molecules P_on A(x~p,y~on)
  Molecules P_off A(x~p,y~off)
end observables
begin functions
  coop_energy() = G0 * NB()
end functions
begin energy patterns
  ep_coop: A(x~p,y~on) coop_energy()
end energy patterns
begin reaction rules
  phos: A(x~u) -> A(x~p) Arrhenius(phi, Ea)
end reaction rules
)BNGL");
    assert(allosteric);
    const bng::compile::CompiledModel semanticAllo(*allosteric);
    assert(semanticAllo.valid());
    const auto loweredAllo = nfnext::lowerFromBioNetGen(semanticAllo);
    assert(loweredAllo.ok());
    // Must expand into 2 state-conditioned variants (y~off and y~on):
    //   y~off: deltaG = 0 -> rate = exp(-1.0)
    //   y~on:  deltaG = -0.2*10 = -2.0 -> rate = exp(-(1.0 + 0.5*(-2.0))) = exp(0) = 1.0
    assert(loweredAllo.model.expanded_rules.size() == 2);
    bool sawStaticOff = false, sawDynamicOn = false;
    for (const auto& er : loweredAllo.model.expanded_rules) {
        if (er.rate_law.kind == nfnext::RateLawKind::Elementary &&
            std::abs(er.rate - std::exp(-1.0)) < 1e-12) sawStaticOff = true;
        if (er.rate_law.kind == nfnext::RateLawKind::Function &&
            er.rate_law.expression.find("observable_") != std::string::npos) sawDynamicOn = true;
    }
    assert(sawStaticOff && sawDynamicOn);

    // Execute ensemble and confirm y~on phosphorylates faster than y~off.
    std::size_t onPhos = 0, offPhos = 0;
    req.sample_times = {0.0, 1.0};
    for (std::size_t run = 0; run < 200; ++run) {
        req.seed = 12000 + run;
        const auto res = nfnext::executeFromBioNetGen(semanticAllo, req);
        if (res.rows.back()[2] > 0.5) ++onPhos;
        if (res.rows.back()[3] > 0.5) ++offPhos;
    }
    const double pOnExpected = 1.0 - std::exp(-1.0);
    const double pOffExpected = 1.0 - std::exp(-std::exp(-1.0));
    assert(std::abs(static_cast<double>(onPhos) / 200.0 - pOnExpected) < 0.15);
    assert(std::abs(static_cast<double>(offPhos) / 200.0 - pOffExpected) < 0.15);
    assert(onPhos > offPhos);
}

void moleculeCompartmentPopulationMapAndTotalRate() {
    const auto ast = bng::parser::parseModel(R"BNGL(
begin compartments
  cell 3 1
end compartments
begin molecule types
  A(x)
end molecule types
begin population types
  Pool()
end population types
begin seed species
  A(x)@cell 5
end seed species
begin observables
  Molecules CellPool @cell:Pool()
  Molecules CellA A(x)@cell
end observables
begin population maps
  cell_map: A(x)@cell -> Pool() 100
end population maps
begin reaction rules
  decay_pop: @cell:Pool() -> 0 0.5 TotalRate
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 0.2, 5.0};
    req.seed = 42;
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    // At t=0: CellPool=0, CellA=5; particles quickly map into @cell:Pool() and then decay.
    assert(res.rows[0][1] == 0.0 && res.rows[0][2] == 5.0);
    assert(res.rows[1][2] == 0.0);
    assert(res.rows[1][1] >= 1.0);
    assert(res.rows[2][1] < 5.0);
}

void executesPhysicalUnitsTimeBasisHigherOrderAndConcentrationSeeds() {
    // Minute time basis + concentration seed + trimolecular (order 3) rate:
    // V = 1 fL, N_A = 6.02214076e23 => N_A * V = 6.02214076e8 items/M.
    // A, B, C seeded via concentration = 1/N_A/V = 1.660538863127e-9 M => 1 item each!
    // k3 = 60 * (N_A * V)^2 [M^-2/minute] => k3_count = 1.0 [item^-2/second].
    // With 1 A, 1 B, 1 C, first-event survival at t=1 s is exp(-1).
    const auto ast = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin units
    timeunits minute
  end units
  begin parameters
    k3 = 2.175970761152e19 [M^-2/minute]
    Vc = 1 [fL]
  end parameters
  begin compartments
    cell 3 Vc [fL]
  end compartments
  begin molecule types
    A()
    B()
    C()
    D()
  end molecule types
  begin seed species
    A()@cell 1.660538863127e-9 [M]
    B()@cell 1.660538863127e-9 [M]
    C()@cell 1 [molecule]
    D()@cell 0
  end seed species
  begin observables
    Molecules A_obs A()@cell
    Molecules D_obs D()@cell
  end observables
  begin reaction rules
    tri: A()@cell + B()@cell + C()@cell -> D()@cell k3
  end reaction rules
end model
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    const auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.model.expanded_rules.size() == 1);
    assert(std::abs(lowered.model.expanded_rules.front().rate - 1.0) < 1e-6);

    constexpr std::size_t n = 256;
    std::size_t survived = 0;
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 1.0};
    for (std::size_t seed = 0; seed < n; ++seed) {
        req.seed = 31415 + seed;
        const auto res = nfnext::executeFromBioNetGen(semantic, req);
        assert(res.rows[0][1] == 1.0 && res.rows[0][2] == 0.0);
        assert(res.rows[1][1] + res.rows[1][2] == 1.0);
        if (res.rows[1][1] > 0.5) ++survived;
    }
    const double p = std::exp(-1.0);
    const double se = std::sqrt(p * (1.0 - p) / n);
    assert(std::abs(static_cast<double>(survived) / n - p) <= 4.5 * se);
}

} // namespace

void executesConnectedLocalFunctionAndCyclicSameComplexUnbind() {
    // Exercises ConnectedPatternList-backed zero-alloc local-function rules (including
    // species-scoped observables sharing an anchor) and cyclic SameComplex/DifferentComplex
    // ring closure + ring opening.
    const auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  kp 0.5
  km 0.2
  kc 1.0
  ko 0.3
  kcat 2.0
end parameters
begin molecule types
  R(r,r,s~0~1)
  L(l,l)
end molecule types
begin seed species
  R(r,r,s~0) 20
  L(l,l) 20
end seed species
begin observables
  Molecules R0 R(s~0)
  Molecules R1 R(s~1)
  Molecules Bonds R(r!1).L(l!1)
end observables
begin functions
  fRate(x) = kcat * (1 + R0(x) + 2*R1(x))
end functions
begin reaction rules
  R(r) + L(l,l) <-> R(r!1).L(l!1,l) kp, km
  R(r) + L(l,l!+) <-> R(r!1).L(l!1,l!+) kp, km
  R(r).L(l) <-> R(r!1).L(l!1) kc, ko
  %x::R(r!1,s~0).L(l!1) -> %x::R(r!1,s~1).L(l!1) fRate(x)
end reaction rules
)BNG");
    assert(parsed);
    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 0.5, 1.0};
    req.seed = 42;
    req.max_events = 100000;
    const auto out1 = nfnext::executeFromBioNetGen(semantic, req);
    const auto out2 = nfnext::executeFromBioNetGen(semantic, req);
    assert(out1.event_count > 10);
    assert(out1.event_count == out2.event_count);
    assert(out1.rows == out2.rows);
    // Conservation: R0 + R1 == 20 at every sample time, and some R(s~0) converted to R(s~1).
    assert(out1.rows.size() == 3);
    for (const auto& row : out1.rows) {
        assert(row[1] + row[2] == 20.0);
    }
    assert(out1.rows.back()[2] > 0.0);
}

void executesMultiNodeSingleUnbindProductMolecularityFastPaths() {
    // 1. Acyclic 3-node complex dissociation where product_molecularity pairs A(0) with C(2)
    // while the Unbind action is on B(1)-C(2) across surviving bond A(0)-B(1).
    {
        auto parsed = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k_off 10.0
end parameters
begin molecule types
  A(b)
  B(a,c)
  C(b)
end molecule types
begin seed species
  A(b!1).B(a!1,c!2).C(b!2) 40
end seed species
begin observables
  Molecules Trimer A(b!1).B(a!1,c!2).C(b!2)
  Molecules Dimer  A(b!1).B(a!1,c)
  Molecules FreeC  C(b)
end observables
begin reaction rules
  R_dissoc: A(b!1).B(a!1,c!2).C(b!2) -> A(b!1).B(a!1,c) + C(b) k_off
end reaction rules
end model
)BNGL");
        assert(parsed);
        const bng::compile::CompiledModel semantic(*parsed);
        assert(semantic.valid());
        nfnext::BngExecutionRequest req;
        req.sample_times = {0.0, 2.0};
        req.seed = 404;
        const auto res = nfnext::executeFromBioNetGen(semantic, req);
        assert(res.rows.size() == 2);
        assert(res.rows[0][1] == 40.0);
        assert(res.rows[1][1] == 0.0);
        assert(res.rows[1][2] == 40.0);
        assert(res.rows[1][3] == 40.0);
    }

    // 2. Cyclic 3-ring vs acyclic 3-chain: DifferentComplex ('+') unbind of B-C must only
    // fire on the acyclic chain (not the ring), while SameComplex ('.') unbind of B-C must
    // only fire on the ring (not the chain).
    {
        auto parsed = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k_off 50.0
end parameters
begin molecule types
  A(b,c)
  B(a,c)
  C(b,a,tag~chain~ring)
end molecule types
begin seed species
  A(b!1,c).B(a!1,c!2).C(b!2,a,tag~chain) 25
  A(b!1,c!3).B(a!1,c!2).C(b!2,a!3,tag~ring) 25
end seed species
begin observables
  Molecules ChainFreeC C(b,a,tag~chain)
  Molecules RingBroken C(b,a!+,tag~ring)
  Molecules RingClosed A(b!1,c!3).B(a!1,c!2).C(b!2,a!3,tag~ring)
end observables
begin reaction rules
  R_diff: A(b!1).B(a!1,c!2).C(b!2,tag~chain) -> A(b!1).B(a!1,c) + C(b,tag~chain) k_off
  R_diff_ring: A(b!1).B(a!1,c!2).C(b!2,tag~ring) -> A(b!1).B(a!1,c) + C(b,tag~ring) k_off
  R_same_chain: A(b!1).B(a!1,c!2).C(b!2,tag~chain) -> A(b!1).B(a!1,c).C(b,tag~chain) k_off
  R_same_ring: A(b!1).B(a!1,c!2).C(b!2,tag~ring) -> A(b!1).B(a!1,c).C(b,tag~ring) k_off
end reaction rules
end model
)BNGL");
        assert(parsed);
        const bng::compile::CompiledModel semantic(*parsed);
        assert(semantic.valid());
        nfnext::BngExecutionRequest req;
        req.sample_times = {0.0, 1.0};
        req.seed = 405;
        const auto res = nfnext::executeFromBioNetGen(semantic, req);
        assert(res.rows.size() == 2);
        // All 25 chains dissociate via R_diff (never R_same_chain), and all 25 rings open
        // via R_same_ring (never R_diff_ring).
        assert(res.rows[1][1] == 25.0);
        assert(res.rows[1][2] == 25.0);
        assert(res.rows[1][3] == 0.0);
    }
}

void executesCompiledSimpleEnergyPatternArrheniusParity() {
    // Exercises compiled local 1-node + asymmetric 2-node + symmetric (aut=2) 2-node
    // static energy-pattern ΔG evaluation and per-rule Arrhenius exp-rate caching.
    // Exact Boltzmann weights for a single dimer M(b!1,sp).M(b!1,sp):
    //   (dn,dn): G = 0
    //   (dn,up) and (up,dn): G = Gf_up + Gf_mis = 1.1  (2 microstates)
    //   (up,up): G = 2*Gf_up + Gf_pair = 2.0            (1 microstate, aut=2 divides 2 embeddings -> 1)
    const auto ast = bng::parser::parseModel(R"BNGL(
begin parameters
  Gf_up   0.4
  Gf_mis  0.7
  Gf_pair 1.2
  Ea      0.5
  phi     0.5
end parameters
begin molecule types
  M(b,sp~dn~up)
end molecule types
begin seed species
  M(b!1,sp~dn).M(b!1,sp~dn) 1
end seed species
begin observables
  Molecules M_up M(sp~up)
  Molecules PairUp M(b!1,sp~up).M(b!1,sp~up)
end observables
begin energy patterns
  M(sp~up)                   Gf_up
  M(b!1,sp~dn).M(b!1,sp~up)  Gf_mis
  M(b!1,sp~up).M(b!1,sp~up)  Gf_pair
end energy patterns
begin reaction rules
  M(sp~dn) <-> M(sp~up) Arrhenius(phi, Ea)
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());

    const double w0 = 1.0;
    const double w1 = 2.0 * std::exp(-1.1);
    const double w2 = std::exp(-2.0);
    const double Z = w0 + w1 + w2;
    const double expectedMeanUp = (1.0 * w1 + 2.0 * w2) / Z;
    const double expectedPairUp = (2.0 * w2) / Z; // Molecules observable counts aut=2 embeddings

    constexpr std::size_t nRuns = 200;
    double sumUp = 0.0;
    double sumPairUp = 0.0;
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 40.0};
    for (std::size_t i = 0; i < nRuns; ++i) {
        req.seed = 900100 + i;
        const auto res = nfnext::executeFromBioNetGen(semantic, req);
        assert(res.rows.size() == 2);
        sumUp += res.rows.back()[1];
        sumPairUp += res.rows.back()[2];
    }
    const double meanUp = sumUp / static_cast<double>(nRuns);
    const double meanPairUp = sumPairUp / static_cast<double>(nRuns);
    assert(std::abs(meanUp - expectedMeanUp) < 0.15);
    assert(std::abs(meanPairUp - expectedPairUp) < 0.15);

    // Deterministic reproducibility for fixed seed.
    req.seed = 900100;
    const auto rA = nfnext::executeFromBioNetGen(semantic, req);
    const auto rB = nfnext::executeFromBioNetGen(semantic, req);
    assert(rA.event_count == rB.event_count && rA.rows == rB.rows);
}

void executesSingleNodePerMatchLocalFunctionCaches() {
    // Mode 1: molecule-scoped radius-1 local function on a 2-node dimer.
    // Flipping one node's state changes its bound partner's rate via neighborUp(x),
    // verifying neighbor radius invalidation and tuple cache accuracy.
    const auto molAst = bng::parser::parseModel(R"BNGL(
begin parameters
  k_base 0.2
  k_boost 5.0
end parameters
begin molecule types
  M(b,sp~dn~up)
end molecule types
begin seed species
  M(b!1,sp~dn).M(b!1,sp~dn) 20
end seed species
begin observables
  Molecules M_up M(sp~up)
  Molecules nbUp M(b!1).M(b!1,sp~up)
end observables
begin functions
  flipRate(z) = k_base + k_boost * nbUp(z)
end functions
begin reaction rules
  flip: M%x(sp~dn) -> M%x(sp~up) flipRate(x)
end reaction rules
)BNGL");
    assert(molAst);
    const bng::compile::CompiledModel molSemantic(*molAst);
    assert(molSemantic.valid());
    // Exact survival probability of a dimer (dn,dn) -> (dn,up)/(up,dn) -> (up,up):
    // First flip rate per dimer = 2*k_base = 0.4; second flip rate = k_base + k_boost = 5.2.
    const double r1 = 0.4;
    const double r2 = 5.2;
    const double T = 1.5;
    const double p0 = std::exp(-r1 * T);
    const double p1 = (r1 / (r2 - r1)) * (std::exp(-r1 * T) - std::exp(-r2 * T));
    const double p2 = 1.0 - p0 - p1;
    const double expectedUp = 20.0 * (p1 + 2.0 * p2);
    double sumMolUp = 0.0;
    constexpr std::size_t nRuns = 80;
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, T};
    for (std::size_t i = 0; i < nRuns; ++i) {
        req.seed = 910100 + i;
        const auto res = nfnext::executeFromBioNetGen(molSemantic, req);
        assert(res.rows.size() == 2);
        sumMolUp += res.rows.back()[1];
    }
    const double meanMolUp = sumMolUp / static_cast<double>(nRuns);
    assert(std::abs(meanMolUp - expectedUp) < 1.5);

    // Mode 2: complex-scoped local function with dynamic binding/unbinding (complex epoch invalidation).
    const auto compAst = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(b,x~u~p)
  B(a)
end molecule types
begin seed species
  A(b,x~u) 10
  A(b!1,x~u).B(a!1) 10
end seed species
begin observables
  Molecules Ap A(x~p)
  Molecules B_in_c B()
end observables
begin functions
  phosRate(c) = 0.05 + 3.0 * B_in_c(c)
end functions
begin reaction rules
  phos: %c:A(x~u) -> %c:A(x~p) phosRate(c)
end reaction rules
)BNGL");
    assert(compAst);
    const bng::compile::CompiledModel compSemantic(*compAst);
    assert(compSemantic.valid());
    // Free A converts at 0.05; bound A.B converts at 3.05.
    const double expCompAp =
        10.0 * (1.0 - std::exp(-0.05 * 1.0)) + 10.0 * (1.0 - std::exp(-3.05 * 1.0));
    double sumCompAp = 0.0;
    req.sample_times = {0.0, 1.0};
    for (std::size_t i = 0; i < nRuns; ++i) {
        req.seed = 920100 + i;
        const auto res = nfnext::executeFromBioNetGen(compSemantic, req);
        assert(res.rows.size() == 2);
        sumCompAp += res.rows.back()[1];
    }
    const double meanCompAp = sumCompAp / static_cast<double>(nRuns);
    assert(std::abs(meanCompAp - expCompAp) < 1.0);
}

void executesTwoCompIndepDisjointAndOverlappingTopology() {
    // Exercises both closed-complex disjoint TwoCompIndep (O(1), skipped from topoSensitiveRules)
    // and non-disjoint TwoCompIndep where a connected pattern and single-node pattern can share
    // a complex (requiring exact DifferentComplex exclusion across topology changes).
    const auto ast = bng::parser::parseModel(R"BNGL(
begin molecule types
  E(a,b)
  G(s,t)
  S(d)
end molecule types
begin seed species
  E(a!1,b).G(s!1,t!2).S(d!2) 1
  E(a!1,b).G(s!1,t) 1
  G(s,t!1).S(d!1) 1
end seed species
begin observables
  Molecules BoundES E(b!1).G(s!1,t!2).S(d!2)
  Molecules BoundEE E(b!1).E(b!1)
end observables
begin reaction rules
  # Disjoint closed-complex TwoCompIndep: G(s,t!1).S(d!1) is closed and has no E.
  bind_closed: E(a!1,b).G(s!1,t) + G(s,t!2).S(d!2) -> E(a!1,b!3).G(s!1,t).G(s!3,t!2).S(d!2) 10.0
  # Overlapping non-closed TwoCompIndep: E(a!+,b) and E(a!1,b).G(s!1,t!+) can be in the same complex.
  bind_overlap: E(a!1,b).G(s!1,t!+) + E(a!+,b) -> E(a!1,b!2).G(s!1,t!+).E(a!+,b!2) 10.0
end reaction rules
)BNGL");
    assert(ast);
    const bng::compile::CompiledModel semantic(*ast);
    assert(semantic.valid());
    nfnext::BngExecutionRequest req;
    req.sample_times = {0.0, 5.0};
    req.seed = 930101;
    const auto res = nfnext::executeFromBioNetGen(semantic, req);
    assert(res.rows.size() == 2);
    assert(res.event_count >= 1);
    const auto res2 = nfnext::executeFromBioNetGen(semantic, req);
    assert(res.event_count == res2.event_count && res.rows == res2.rows);
}

void executesDisjointSameTypeAndDynamicGlobalIncFastPaths() {
    // 1. Same-type statically disjoint TwoNodeIndep (Free vs Bound, like poly, plus State~0 vs State~1).
    auto parsedPoly = bng::parser::parseModel(R"BNG(
begin parameters
  kf 2.0
  kr 0.5
end parameters
begin molecule types
  A(b,p)
end molecule types
begin seed species
  A(b,p) 20
  A(b,p!1).A(b!1,p) 2
end seed species
begin observables
  Molecules Afree A(b,p)
  Molecules Asub A(b!+,p!+)
end observables
begin reaction rules
  A(b,p!+) + A(b,p) <-> A(b!1,p!+).A(b,p!1) kf, kr
end reaction rules
)BNG");
    assert(parsedPoly);
    const bng::compile::CompiledModel cmPoly(*parsedPoly);
    nfnext::BngExecutionRequest reqPoly;
    reqPoly.sample_times = {0.0, 0.2, 0.5};
    reqPoly.seed = 42;
    const auto resPoly1 = nfnext::executeFromBioNetGen(cmPoly, reqPoly);
    const auto resPoly2 = nfnext::executeFromBioNetGen(cmPoly, reqPoly);
    assert(resPoly1.event_count == resPoly2.event_count && resPoly1.event_count > 0);
    assert(resPoly1.rows == resPoly2.rows);
    // Total A molecules conserved (20 + 4 = 24), and Afree + bound >= 0.
    assert(resPoly1.rows.back()[1] <= 24.0 && resPoly1.rows.back()[2] >= 0.0);

    // 2. Global functional rate fast loop with Create, DestroyComplex, and lazy 0/0 guard when X hits 0.
    auto parsedDyn = bng::parser::parseModel(R"BNG(
begin parameters
  ksyn 5.0
  kdeg 10.0
end parameters
begin molecule types
  Src()
  X()
end molecule types
begin seed species
  Src() 1
  X() 5
end seed species
begin observables
  Molecules Xobs X()
end observables
begin functions
  deg_rate() = kdeg / Xobs
end functions
begin reaction rules
  Src() -> Src() + X() ksyn
  X() + Src() -> Src() deg_rate()
end reaction rules
)BNG");
    assert(parsedDyn);
    const bng::compile::CompiledModel cmDyn(*parsedDyn);
    nfnext::BngExecutionRequest reqDyn;
    reqDyn.sample_times = {0.0, 1.0, 2.0, 5.0};
    reqDyn.seed = 123;
    const auto resDyn = nfnext::executeFromBioNetGen(cmDyn, reqDyn);
    assert(resDyn.event_count > 10);
    // Xobs must remain finite and non-negative even if X hits 0 (lazy 0/0 guard).
    for (const auto& row : resDyn.rows) {
        assert(std::isfinite(row[1]) && row[1] >= 0.0);
    }
}

void executesSingleNodePerMatchFastLoopParity() {
    // 1. 2-node bonded Ising pair with 1-node + 2-node bond energy patterns (exercises
    //    allRulesSingleNodePerMatch + fastBondPair + 1-hop direct invalidation).
    auto parsedArr = bng::parser::parseModel(R"BNG(
begin parameters
  Gf_up 0.3
  Gf_mis 0.8
  Ea0 0.5
  phi 0.5
end parameters
begin molecule types
  M(n,s,sp~dn~up)
end molecule types
begin seed species
  M(n!1,s!2,sp~dn).M(n!2,s!1,sp~dn) 4
end seed species
begin energy patterns
  M(sp~up) Gf_up
  M(n!1,sp~dn).M(s!1,sp~up) Gf_mis
  M(n!1,sp~up).M(s!1,sp~dn) Gf_mis
end energy patterns
begin observables
  Molecules Up M(sp~up)
  Molecules Dn M(sp~dn)
end observables
begin reaction rules
  M%x(sp~dn) <-> M%x(sp~up) Arrhenius(phi,Ea0)
end reaction rules
)BNG");
    assert(parsedArr);
    const bng::compile::CompiledModel cmArr(*parsedArr);
    nfnext::BngExecutionRequest reqArr;
    reqArr.sample_times = {0.0, 2.0, 10.0, 50.0};
    reqArr.seed = 77;
    const auto rArr1 = nfnext::executeFromBioNetGen(cmArr, reqArr);
    const auto rArr2 = nfnext::executeFromBioNetGen(cmArr, reqArr);
    assert(rArr1.event_count == rArr2.event_count && rArr1.event_count > 50);
    assert(rArr1.rows == rArr2.rows);
    for (const auto& row : rArr1.rows) {
        assert(row[1] + row[2] == 8.0);
    }

    // 2. Radius-1 molecule-scoped local function model (exercises SingleNodePerMatch fast loop).
    auto parsedLoc = bng::parser::parseModel(R"BNG(
begin parameters
  k0 0.4
  k1 1.2
end parameters
begin molecule types
  S(l,r,st~0~1)
end molecule types
begin seed species
  S(l!1,r!2,st~0).S(l!2,r!1,st~1) 3
end seed species
begin observables
  Molecules S1 S(st~1)
  Molecules Nb1 S(r!1).S(l!1,st~1)
end observables
begin functions
  flip_up(x) = k0 + k1 * Nb1(x)
  flip_dn(x) = k0
end functions
begin reaction rules
  S%x(st~0) -> S%x(st~1) flip_up(x)
  S%x(st~1) -> S%x(st~0) flip_dn(x)
end reaction rules
)BNG");
    assert(parsedLoc);
    const bng::compile::CompiledModel cmLoc(*parsedLoc);
    nfnext::BngExecutionRequest reqLoc;
    reqLoc.sample_times = {0.0, 1.0, 5.0};
    reqLoc.seed = 99;
    const auto rLoc1 = nfnext::executeFromBioNetGen(cmLoc, reqLoc);
    const auto rLoc2 = nfnext::executeFromBioNetGen(cmLoc, reqLoc);
    assert(rLoc1.event_count == rLoc2.event_count && rLoc1.event_count > 5);
    assert(rLoc1.rows == rLoc2.rows);
}

int main() {
    // Mirror the worked typed-semantic fixture in formal/lean/BNG/Examples.lean.
    // The production side deliberately starts from BNGL so this test crosses
    // parser -> canonical CompiledModel -> NFIR rather than constructing NFIR
    // directly and merely testing its containers.
    auto parsed = bng::parser::parseModel(R"BNG(
begin parameters
  k 1
end parameters
begin molecule types
  A(x~u~p,y~off~on)
  B(y)
end molecule types
begin seed species
  A(x~u) 1
  B(y) 1
end seed species
begin reaction rules
  bind_and_phosphorylate: A(x~u) + B(y) -> A(x~p!1).B(y!1) k
  nonzero_site_state: A(y~off) -> A(y~on) 1
end reaction rules
)BNG");
    assert(parsed);

    const bng::compile::CompiledModel semantic(*parsed);
    assert(semantic.valid());

    auto lowered = nfnext::lowerFromBioNetGen(semantic);
    assert(lowered.ok());
    assert(lowered.issues.empty());
    assert(lowered.model.molecule_types.size() == 2);
    assert(lowered.model.molecule_types[0].id == 0);
    assert(lowered.model.molecule_types[1].id == 1);
    assert(lowered.model.molecule_types[0].sites.size() == 2);
    assert(lowered.model.molecule_types[0].sites[1].states.size() == 2);
    assert(lowered.model.expanded_rules.size() == 2);

    const auto& rule = lowered.model.expanded_rules.front();
    assert(rule.pattern.nodes.size() == 2);
    assert(rule.pattern.nodes[0].molecule_type == 0);
    assert(rule.pattern.nodes[1].molecule_type == 1);
    assert(rule.pattern.molecularity.size() == 1);
    assert(rule.pattern.molecularity.front().kind ==
           nfnext::MolecularityKind::DifferentComplex);
    assert(rule.pattern.molecularity.front().left == 0);
    assert(rule.pattern.molecularity.front().right == 1);

    // This first rule mirrors the worked typed-semantic Lean fixture. An
    // omitted bond marker is lowered as the native free-site constraint.
    assert(rule.predicates.size() == 3);
    assert(rule.predicates.front().kind == nfnext::PredicateKind::SiteStateEq);
    assert(rule.predicates.front().node == 0);
    assert(rule.predicates.front().molecule_type == 0);
    assert(rule.predicates.front().site == 0);
    assert(rule.predicates.front().value == 0); // A.x~u
    assert(rule.predicates[1].kind == nfnext::PredicateKind::SiteFree);
    assert(rule.predicates[1].node == 0);
    assert(rule.predicates[1].site == 0);
    assert(rule.predicates[2].kind == nfnext::PredicateKind::SiteFree);
    assert(rule.predicates[2].node == 1);
    assert(rule.predicates[2].molecule_type == 1);
    assert(rule.predicates[2].site == 0);

    assert(rule.actions.size() == 2);
    assert(rule.actions[0].kind == nfnext::ActionKind::SetSiteState);
    assert(rule.actions[0].target_node == 0);
    assert(rule.actions[0].molecule_type == 0);
    assert(rule.actions[0].site == 0);
    assert(rule.actions[0].value == 1); // A.x~p

    assert(rule.actions[1].kind == nfnext::ActionKind::Bind);
    assert(rule.actions[1].target_node == 0);
    assert(rule.actions[1].partner_node == 1);
    assert(rule.actions[1].molecule_type == 0);
    assert(rule.actions[1].site == 0);
    assert(rule.actions[1].partner_site == 0);
    assert(rule.rate == 1.0);

    // The second rule exercises nonzero molecule-local site and state IDs.
    const auto& nonzeroSiteRule = lowered.model.expanded_rules[1];
    assert(nonzeroSiteRule.predicates.size() == 2);
    assert(nonzeroSiteRule.predicates[0].kind == nfnext::PredicateKind::SiteStateEq);
    assert(nonzeroSiteRule.predicates[0].molecule_type == 0);
    assert(nonzeroSiteRule.predicates[0].site == 1);
    assert(nonzeroSiteRule.predicates[0].value == 0); // A.y~off
    assert(nonzeroSiteRule.predicates[1].kind == nfnext::PredicateKind::SiteFree);
    assert(nonzeroSiteRule.predicates[1].site == 1);
    assert(nonzeroSiteRule.actions.size() == 1);
    assert(nonzeroSiteRule.actions[0].kind == nfnext::ActionKind::SetSiteState);
    assert(nonzeroSiteRule.actions[0].molecule_type == 0);
    assert(nonzeroSiteRule.actions[0].site == 1);
    assert(nonzeroSiteRule.actions[0].value == 1); // A.y~on

    executesCanonicalUnaryModel();
    executesBimolecularBindingUnbinding();
    executesSynthesisAndComplexDegradation();
    executesComplexSeedModel();
    refusesUnsupportedExecution();
    executesConstantSeedSpecies();
    lowersBuiltinFunctionDynamicRate();
    weightsSymmetricObservableCountsByAutomorphisms();
    refusesClockDependentParameterRates();
    lowersStaticallyResolvableUserFunctionRate();
    representsNestedObservableDependentFunctionRate();
    executesLiveObservableDependentFunctionRate();
    acceptsDirectObservableRateWithoutGlobalFunction();
    acceptsMultipleObservableArithmeticRate();
    refusesTimeDependentNestedGlobalFunctionRate();
    identicalReactantsHaveUnorderedEmbeddings();
    symmetricBindingUsesUnorderedEmbeddings();
    identicalComplexReactantsHaveUnorderedEmbeddings();
    rejectsUnrepresentablePackedSiteIndex();
    rejectsMolecularityNodeIndexOverflow();
    lowersWholeSpeciesDeletionWithHiddenConnectedContext();
    lowersExplicitBondAndHiddenContextAsOneSpeciesDeletion();
    loweredReactantPatternRequiresOneSharedComplex();
    deleteMoleculesRemainsMoleculeScoped();
    reverseDirectionRetainsWholeSpeciesDeletionScope();
    rejectsSimultaneousMoleculeReplacement();
    lowersCompartmentDeclarations();
    lowersEnergyPatterns();
    lowersPopulationMaps();
    lowersDynamicPopulationMapRates();
    executesDynamicPopulationMapRate();
    populationMapConvertsOnlyWholeComplexes();
    compartmentPopulationMapsPreserveLocation();
    populationMapStopsAtObservableThreshold();
    populationMapExecutesNamedSpeciesRate();
    dynamicPopulationMapRateMatchesExactSSA();
    refusesUnsupportedPopulationMapRateShapes();
    lowersDynamicEnergyPatterns();
    executesDynamicEnergyPatternRate();
    lowersModifierFlags();
    lowersFilterPatterns();
    cacheRoundTripsNewModelFields();
    lowersStateChangeWithContextualSiteAndObservable();
    executesEnergyModulatedArrheniusBindingAndDynamicFunctionEnergy();
    moleculeCompartmentPopulationMapAndTotalRate();
    executesPhysicalUnitsTimeBasisHigherOrderAndConcentrationSeeds();
    executesConnectedLocalFunctionAndCyclicSameComplexUnbind();
    executesMultiNodeSingleUnbindProductMolecularityFastPaths();
    executesCompiledSimpleEnergyPatternArrheniusParity();
    executesSingleNodePerMatchLocalFunctionCaches();
    executesTwoCompIndepDisjointAndOverlappingTopology();
    executesDisjointSameTypeAndDynamicGlobalIncFastPaths();
    executesSingleNodePerMatchFastLoopParity();

    std::cout << "BNG -> NFnext lowering bridge: PASS\n";
    return 0;
}
