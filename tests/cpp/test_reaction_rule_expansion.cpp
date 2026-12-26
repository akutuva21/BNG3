#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "compile/CompiledModel.hpp"
#include "compile/Document.hpp"
#include "compile/LegacyAstLowering.hpp"
#include "compile/PatternLowering.hpp"
#include "engine/NetworkRulePlan.hpp"
#include "engine/ObservableProjection.hpp"
#include "ast/RefineRule.hpp"
#include "parser/ParseBngl.hpp"
#include "engine/NetworkGenerator.hpp"
#include "io/NetWriter.hpp"
#include "core/PatternMatching.hpp"

using namespace bng;

static std::unique_ptr<ast::Model> parseModel(const std::string& bngl) {
    return parser::parseModel(bngl);
}

static std::unique_ptr<ast::Model> modelWithMaxIter(const std::string& option) {
    return parseModel(R"(
begin molecule types
    A(s~0~1~2)
end molecule types
begin seed species
    A(s~0) 1
end seed species
begin reaction rules
    r01: A(s~0) -> A(s~1) 1
    r12: A(s~1) -> A(s~2) 1
end reaction rules
begin actions
    generate_network({max_iter=>)" + option + R"(,overwrite=>1})
end actions
)");
}

static std::unique_ptr<ast::Model> modelWithSimulationAction(
    const std::string& action, bool protocol = false) {
    std::string source = R"(
begin model
begin parameters
    N 3
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 10
    B() 0
end seed species
begin reaction rules
    convert: A() -> B() 0.4
end reaction rules
)";
    if (protocol) {
        source += "begin protocol\n" + action + "\nend protocol\n";
    }
    source += "end model\n";
    if (!protocol) {
        source += action + "\n";
    }
    return parseModel(source);
}

TEST_CASE("Rule expansion: execution caches are independent", "[ReactionRule]") {
    auto model = parseModel(R"(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin reaction rules
    A() -> B() 1
end reaction rules
)"
    );

    const auto& rule = model->getReactionRules().front();
    ast::SpeciesList species;
    species.add(ast::Species(
        ast::SpeciesGraph(model->getSeedSpecies().front().getGraph()), 1.0));

    auto firstState = rule.createExecutionState();
    auto secondState = rule.createExecutionState();
    ast::RxnList firstReactions;
    ast::RxnList secondReactions;
    const auto first = rule.expandRule(species, firstReactions, 0, *firstState, {}, 1, model.get());
    const auto independent = rule.expandRule(species, secondReactions, 0, *secondState, {}, 1, model.get());

    REQUIRE(first == 1);
    REQUIRE(independent == 1);
}

TEST_CASE("NetworkRulePlan executes compiled zero-order creation after source AST destruction",
          "[NetworkRulePlan][compiled]") {
    auto source = parseModel(R"(
begin parameters
    k 3
end parameters
begin molecule types
    A()
end molecule types
begin reaction rules
    birth: 0 -> A() k
end reaction rules
generate_network({max_iter=>2})
)");
    REQUIRE(source != nullptr);
    auto document = std::make_unique<compile::Document>(*source);
    REQUIRE(document->valid());
    source.reset();

    engine::NetworkGenerator generator(*document);
    const auto network = generator.generateNative(2);
    REQUIRE(network.species.size() == 1);
    REQUIRE(network.reactions.size() == 1);
    const auto& reaction = network.reactions.all().front();
    CHECK(reaction.getReactants().empty());
    REQUIRE(reaction.getProducts().size() == 1);
    CHECK(reaction.getProducts().front() == 0);
    CHECK(reaction.getRateLaw() == "k");
}

TEST_CASE("NetworkRulePlan executes a unary state change from compiled data after AST destruction",
          "[NetworkRulePlan][compiled][unary]") {
    auto source = parseModel(R"(
begin parameters
    k 0.4
end parameters
begin molecule types
    A(s~U~P,c~x~y)
end molecule types
begin seed species
    A(s~U,c~x) 3
    A(s~U,c~y) 2
end seed species
begin observables
    Molecules U A(s~U)
    Molecules P A(s~P)
end observables
begin reaction rules
    activate: A(s~U,c~x) -> A(s~P,c~x) k
end reaction rules
generate_network({max_iter=>2})
)");
    REQUIRE(source != nullptr);
    auto document = std::make_unique<compile::Document>(*source);
    REQUIRE(document->valid());
    source.reset();

    const auto& compiled = document->model();
    REQUIRE(compiled.rules().size() == 1);
    compile::BNGcoreLoweringContext context(compiled);
    engine::NetworkRulePlan plan(compiled.rules().front(),
                                 compiled.rules().front().forward(),
                                 compiled, context);
    CHECK_FALSE(plan.usesLegacyKernel());
    const auto seedPattern = compile::lowerPatternToSpeciesGraph(
        compiled.seeds().front().pattern, context);
    const auto reactantPattern = compile::lowerPatternToSpeciesGraph(
        compiled.rules().front().forward().reactantPatterns.front(), context);
    CHECK(core::patternMatchesSpecies(reactantPattern, seedPattern));

    engine::NetworkGenerator generator(*document);
    const auto network = generator.generateNative(2);
    REQUIRE(network.species.size() == 3);
    REQUIRE(network.reactions.size() == 1);
    const auto& reaction = network.reactions.all().front();
    CHECK(reaction.getReactants().size() == 1);
    CHECK(reaction.getProducts().size() == 1);
    CHECK(reaction.getRateLaw() == "k");
    CHECK(reaction.getFactor() == 1.0);
    CHECK(network.species.get(reaction.getReactants().front()).getAmount() == 3.0);
    CHECK(network.species.get(reaction.getProducts().front()).getAmount() == 0.0);
    CHECK(network.species.get(reaction.getReactants().front())
              .getSpeciesGraph().toString() == "A(c~x,s~U)");
    CHECK(network.species.get(reaction.getProducts().front())
              .getSpeciesGraph().toString() == "A(c~x,s~P)");
    CHECK(network.species.get(1).getSpeciesGraph().toString() == "A(c~y,s~U)");
    CHECK(network.species.get(1).getAmount() == 2.0);

    compile::BNGcoreLoweringContext filterContext(compiled);
    engine::NetworkRulePlan filteredPlan(
        compiled.rules().front(), compiled.rules().front().forward(),
        compiled, filterContext);
    ast::SpeciesList filteredSpecies;
    for (const auto& seed : compiled.seeds()) {
        filteredSpecies.add(ast::Species(
            compile::lowerPatternToSpeciesGraph(seed.pattern, filterContext),
            *seed.evaluatedAmount, seed.constant, seed.compartment));
    }
    ast::RxnList filteredReactions;
    filteredPlan.expand(filteredSpecies, filteredReactions, 0,
                        [](const ast::SpeciesGraph&) { return false; },
                        filteredSpecies.size());
    CHECK(filteredSpecies.size() == 2);
    CHECK(filteredReactions.size() == 0);
}

TEST_CASE("NetworkRulePlan executes both reversible unary directions from compiled data",
          "[NetworkRulePlan][compiled][unary][reversible]") {
    auto source = parseModel(R"(
begin parameters
    kf 0.4
    kr 0.2
end parameters
begin molecule types
    A(s~U~P,c~x~y)
end molecule types
begin seed species
    A(s~U,c~x) 3
    A(s~P,c~x) 1
    A(s~U,c~y) 2
end seed species
begin reaction rules
    switch: A(s~U,c~x) <-> A(s~P,c~x) kf, kr
end reaction rules
generate_network({max_iter=>3})
)");
    REQUIRE(source != nullptr);
    auto document = std::make_unique<compile::Document>(*source);
    REQUIRE(document->valid());
    source.reset();

    const auto& compiled = document->model();
    REQUIRE(compiled.rules().size() == 1);
    compile::BNGcoreLoweringContext context(compiled);
    auto plans = engine::lowerNetworkRules(compiled, context);
    REQUIRE(plans.size() == 2);
    CHECK_FALSE(plans[0].usesLegacyKernel());
    CHECK_FALSE(plans[1].usesLegacyKernel());

    engine::NetworkGenerator generator(*document);
    const auto network = generator.generateNative(3);
    REQUIRE(network.species.size() == 3);
    REQUIRE(network.reactions.size() == 2);
    CHECK(network.species.get(0).getSpeciesGraph().toString() == "A(c~x,s~U)");
    CHECK(network.species.get(1).getSpeciesGraph().toString() == "A(c~x,s~P)");
    CHECK(network.species.get(2).getSpeciesGraph().toString() == "A(c~y,s~U)");

    bool sawForward = false;
    bool sawReverse = false;
    for (const auto& reaction : network.reactions.all()) {
        REQUIRE(reaction.getReactants().size() == 1);
        REQUIRE(reaction.getProducts().size() == 1);
        const auto reactant = reaction.getReactants().front();
        const auto product = reaction.getProducts().front();
        if (reactant == 0 && product == 1) {
            CHECK(reaction.getRateLaw() == "kf");
            sawForward = true;
        } else if (reactant == 1 && product == 0) {
            CHECK(reaction.getRateLaw() == "kr");
            sawReverse = true;
        } else {
            FAIL("unexpected directed reaction " << reactant << " -> " << product);
        }
    }
    CHECK(sawForward);
    CHECK(sawReverse);
    CHECK(network.species.get(2).getAmount() == 2.0);
}

TEST_CASE("NetworkRulePlan executes direct monomer deletion and reversible creation/deletion without legacy kernel",
          "[NetworkRulePlan][compiled][deletion]") {
    SECTION("Direct monomer deletion after AST destruction") {
        auto source = parseModel(R"(
begin parameters
    kd 0.25
end parameters
begin molecule types
    A(s~U~P)
end molecule types
begin seed species
    A(s~U) 5
    A(s~P) 3
end seed species
begin reaction rules
    degrade: A(s~U) -> 0 kd
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        // Seeds are A(s~U) and A(s~P). Deletion does not produce new species.
        REQUIRE(network.species.size() == 2);
        REQUIRE(network.reactions.size() == 1);
        const auto& reaction = network.reactions.all().front();
        REQUIRE(reaction.getReactants().size() == 1);
        CHECK(reaction.getProducts().empty());
        CHECK(reaction.getRateLaw() == "kd");
        CHECK(reaction.getFactor() == 1.0);
        CHECK(network.species.get(reaction.getReactants().front()).getSpeciesGraph().toString() == "A(s~U)");
    }

    SECTION("Reversible creation and deletion executes without legacy kernel") {
        auto source = parseModel(R"(
begin parameters
    ks 1.5
    kd 0.3
end parameters
begin molecule types
    A(s~U)
end molecule types
begin seed species
    A(s~U) 2
end seed species
begin reaction rules
    turnover: 0 <-> A(s~U) ks, kd
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 2);
        CHECK_FALSE(plans[0].usesLegacyKernel());
        CHECK_FALSE(plans[1].usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        REQUIRE(network.species.size() == 1);
        REQUIRE(network.reactions.size() == 2);

        // One reaction is synthesis (0 -> A), one is deletion (A -> 0)
        const auto& rxn0 = network.reactions.all()[0];
        const auto& rxn1 = network.reactions.all()[1];
        const bool synthFirst = rxn0.getReactants().empty();
        const auto& synthRxn = synthFirst ? rxn0 : rxn1;
        const auto& delRxn = synthFirst ? rxn1 : rxn0;

        CHECK(synthRxn.getReactants().empty());
        REQUIRE(synthRxn.getProducts().size() == 1);
        CHECK(synthRxn.getProducts().front() == 0);
        CHECK(synthRxn.getRateLaw() == "ks");

        REQUIRE(delRxn.getReactants().size() == 1);
        CHECK(delRxn.getReactants().front() == 0);
        CHECK(delRxn.getProducts().empty());
        CHECK(delRxn.getRateLaw() == "kd");
        CHECK(delRxn.getFactor() == 1.0);
    }

    SECTION("Pruning zero rate with pruneZeroRates = true") {
        auto source = parseModel(R"(
begin parameters
    kd 0
end parameters
begin molecule types
    A(s~U)
end molecule types
begin seed species
    A(s~U) 4
end seed species
begin reaction rules
    degrade: A(s~U) -> 0 kd
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context, /*pruneZeroRates=*/true);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        ast::SpeciesList species;
        species.add(ast::Species(
            compile::lowerPatternToSpeciesGraph(compiled.seeds().front().pattern, context),
            4.0));
        ast::RxnList reactions;
        plans.front().expand(species, reactions, 0, {}, species.size());
        CHECK(reactions.size() == 0);
    }

    SECTION("Negative control: wrong reactant state / wrong multiplicity is rejected") {
        auto source = parseModel(R"(
begin parameters
    kd 0.5
end parameters
begin molecule types
    A(s~U~P)
end molecule types
begin seed species
    A(s~P) 10
end seed species
begin reaction rules
    degrade: A(s~U) -> 0 kd
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        ast::SpeciesList species;
        species.add(ast::Species(
            compile::lowerPatternToSpeciesGraph(compiled.seeds().front().pattern, context),
            10.0));
        ast::RxnList reactions;
        plans.front().expand(species, reactions, 0, {}, species.size());
        // Wrong state A(s~P) vs rule pattern A(s~U): no reaction should be created
        CHECK(reactions.size() == 0);
    }
}

TEST_CASE("NetworkRulePlan executes direct binary binding and unbinding without legacy kernel",
          "[NetworkRulePlan][compiled][binding]") {
    SECTION("Direct binary binding after AST destruction") {
        auto source = parseModel(R"(
begin parameters
    kon 0.1
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 10
    B(a) 10
end seed species
begin reaction rules
    bind: A(b) + B(a) -> A(b!1).B(a!1) kon
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        REQUIRE(network.species.size() == 3);
        REQUIRE(network.reactions.size() == 1);
        const auto& reaction = network.reactions.all().front();
        REQUIRE(reaction.getReactants().size() == 2);
        REQUIRE(reaction.getProducts().size() == 1);
        CHECK(reaction.getRateLaw() == "kon");
        CHECK(reaction.getFactor() == 1.0);
        CHECK(network.species.get(reaction.getProducts().front()).getSpeciesGraph().toString() == "A(b!1).B(a!1)");
    }

    SECTION("Direct binary unbinding after AST destruction") {
        auto source = parseModel(R"(
begin parameters
    koff 0.05
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 5
end seed species
begin reaction rules
    unbind: A(b!1).B(a!1) -> A(b) + B(a) koff
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        REQUIRE(network.species.size() == 3);
        REQUIRE(network.reactions.size() == 1);
        const auto& reaction = network.reactions.all().front();
        REQUIRE(reaction.getReactants().size() == 1);
        REQUIRE(reaction.getProducts().size() == 2);
        CHECK(reaction.getRateLaw() == "koff");
        CHECK(reaction.getFactor() == 1.0);
        CHECK(network.species.get(reaction.getReactants().front()).getSpeciesGraph().toString() == "A(b!1).B(a!1)");
    }

    SECTION("Reversible binary binding and unbinding executes without legacy kernel") {
        auto source = parseModel(R"(
begin parameters
    kon 0.2
    koff 0.01
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 10
    B(a) 10
end seed species
begin reaction rules
    bind_rev: A(b) + B(a) <-> A(b!1).B(a!1) kon, koff
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 2);
        CHECK_FALSE(plans[0].usesLegacyKernel());
        CHECK_FALSE(plans[1].usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        REQUIRE(network.species.size() == 3);
        REQUIRE(network.reactions.size() == 2);
    }

    SECTION("Homodimer binding with symmetry factor 0.5 without legacy kernel") {
        auto source = parseModel(R"(
begin parameters
    kon 0.1
end parameters
begin molecule types
    A(b)
end molecule types
begin seed species
    A(b) 10
end seed species
begin reaction rules
    dimer: A(b) + A(b) -> A(b!1).A(b!1) kon
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        REQUIRE(compiled.rules().size() == 1);
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        engine::NetworkGenerator generator(*document);
        const auto network = generator.generateNative(2);
        REQUIRE(network.species.size() == 2);
        REQUIRE(network.reactions.size() == 1);
        const auto& reaction = network.reactions.all().front();
        REQUIRE(reaction.getReactants().size() == 2);
        CHECK(reaction.getReactants()[0] == reaction.getReactants()[1]);
        CHECK(reaction.getFactor() == 0.5);
    }

    SECTION("Pruning zero rate on binary binding") {
        auto source = parseModel(R"(
begin parameters
    kon 0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 10
    B(a) 10
end seed species
begin reaction rules
    bind: A(b) + B(a) -> A(b!1).B(a!1) kon
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context, /*pruneZeroRates=*/true);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        ast::SpeciesList species;
        for (const auto& seed : compiled.seeds()) {
            species.add(ast::Species(
                compile::lowerPatternToSpeciesGraph(seed.pattern, context),
                10.0));
        }
        ast::RxnList reactions;
        plans.front().expand(species, reactions, 0, {}, species.size());
        CHECK(reactions.size() == 0);
    }

    SECTION("Negative control: non-matching site rejected") {
        auto source = parseModel(R"(
begin parameters
    kon 0.1
end parameters
begin molecule types
    A(b)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b) 10
    C(x) 10
end seed species
begin reaction rules
    bind: A(b) + B(a) -> A(b!1).B(a!1) kon
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        auto document = std::make_unique<compile::Document>(*source);
        REQUIRE(document->valid());
        source.reset();

        const auto& compiled = document->model();
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());

        ast::SpeciesList species;
        for (const auto& seed : compiled.seeds()) {
            species.add(ast::Species(
                compile::lowerPatternToSpeciesGraph(seed.pattern, context),
                10.0));
        }
        ast::RxnList reactions;
        plans.front().expand(species, reactions, 0, {}, species.size());
        CHECK(reactions.size() == 0);
    }

    SECTION("Negative control: omitted-site binding rule retains legacy kernel") {
        auto source = parseModel(R"(
begin parameters
    kp 1.0
end parameters
begin molecule types
    R(r,r)
    L(l,l)
end molecule types
begin seed species
    R(r,r) 10
    L(l,l) 10
end seed species
begin reaction rules
    R(r) + L(l,l) -> R(r!1).L(l!1,l) kp
end reaction rules
)");
        REQUIRE(source != nullptr);
        compile::Document document(*source);
        REQUIRE(document.valid());
        const auto& compiled = document.model();
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK(plans.front().usesLegacyKernel());
    }

    SECTION("Negative control: omitted-site deletion rule retains legacy kernel") {
        auto source = parseModel(R"(
begin parameters
    kdel 1.0
end parameters
begin molecule types
    R(r,r)
end molecule types
begin seed species
    R(r,r) 10
end seed species
begin reaction rules
    R(r) -> 0 kdel DeleteMolecules
end reaction rules
)");
        REQUIRE(source != nullptr);
        compile::Document document(*source);
        REQUIRE(document.valid());
        const auto& compiled = document.model();
        compile::BNGcoreLoweringContext context(compiled);
        auto plans = engine::lowerNetworkRules(compiled, context);
        REQUIRE(plans.size() == 1);
        CHECK(plans.front().usesLegacyKernel());
    }
}

TEST_CASE("compiled unary state-change pruning keeps zero-rate networks atomic",
          "[NetworkRulePlan][compiled][unary][zero-rate]") {
    auto source = parseModel(R"(
begin parameters
    k 0
end parameters
begin molecule types
    A(s~U~P)
end molecule types
begin seed species
    A(s~U) 3
end seed species
begin reaction rules
    activate: A(s~U) -> A(s~P) k
end reaction rules
)");
    REQUIRE(source != nullptr);
    const compile::CompiledModel compiled(*source);
    compile::BNGcoreLoweringContext context(compiled);
    engine::NetworkRulePlan plan(compiled.rules().front(),
                                 compiled.rules().front().forward(),
                                 compiled, context, false, true);
    CHECK_FALSE(plan.usesLegacyKernel());

    ast::SpeciesList species;
    species.add(ast::Species(
        compile::lowerPatternToSpeciesGraph(compiled.seeds().front().pattern, context),
        *compiled.seeds().front().evaluatedAmount));
    ast::RxnList reactions;
    plan.expand(species, reactions, 0, {}, species.size());
    CHECK(species.size() == 1);
    CHECK(reactions.size() == 0);
}

TEST_CASE("compiled zero-order creation filters do not leave partial species",
          "[NetworkRulePlan][compiled][filters]") {
    for (const auto* modifier : {"exclude_products(1,A(x~u))",
                                 "include_products(1,A(x~p))"}) {
        INFO("modifier: " << modifier);
        auto source = parseModel(std::string(R"(
begin parameters
    k 3
end parameters
begin molecule types
    A(x~u~p)
end molecule types
begin reaction rules
    birth: 0 -> A(x~u) k )") + modifier + R"(
end reaction rules
generate_network({max_iter=>2})
)");
        REQUIRE(source != nullptr);
        engine::NetworkGenerator generator(*source);
        const auto network = generator.generateNative(2);
        CHECK(network.species.size() == 0);
        CHECK(network.reactions.size() == 0);
    }
}

TEST_CASE("generate_network max_iter is compiled as a qualified typed option") {
    const auto compiledValue = [](const std::string& expression) {
        auto model = modelWithMaxIter(expression);
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        const auto& action = generator.document().protocol().actions.front();
        REQUIRE(action.generateNetworkOptions.has_value());
        CHECK(action.arguments.at("max_iter") == expression);
        CHECK_FALSE(action.generateNetworkOptions->maxIterationsDiagnostic.has_value());
        REQUIRE(action.generateNetworkOptions->maxIterations.has_value());
        return *action.generateNetworkOptions->maxIterations;
    };

    CHECK(compiledValue("1+1") == 2);
    CHECK(compiledValue("2.5") == 2);
    CHECK(compiledValue("(1+1)*2") == 4);
    CHECK(compiledValue("1e2") == 100);
    CHECK(compiledValue("2**3") == 8);

    for (const auto& expression : {"0", "-1", "0.5", "2^3", "2**3**2",
                                   "(1/0)**0", "(1e308*1e308)**0",
                                   "-2**2", "(-2)**2", "iters", "exp(2)", "e",
                                   "9223372036854775808", "1e309"}) {
        INFO("max_iter expression: " << expression);
        auto model = modelWithMaxIter(expression);
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        const auto& action = generator.document().protocol().actions.front();
        REQUIRE(action.generateNetworkOptions.has_value());
        CHECK_FALSE(action.generateNetworkOptions->maxIterations.has_value());
        REQUIRE(action.generateNetworkOptions->maxIterationsDiagnostic.has_value());
        CHECK(action.generateNetworkOptions->maxIterationsDiagnostic->message.find("max_iter") !=
              std::string::npos);
    }
}

TEST_CASE("ODE and SSA n_steps compile Safe-Perl exponentiation for finite actions") {
    struct Case {
        const char* action;
        bool protocol;
    };
    const Case cases[] = {
        {"simulate_ode({t_end=>1,n_steps=>2**3})", false},
        {"simulate_ssa({t_end=>1,n_steps=>2**3,seed=>1})", false},
        {"simulate({method=>\"ode\",t_end=>1,n_steps=>2**3})", true},
        {"simulate({method=>\"ssa\",t_end=>1,n_steps=>2**3,seed=>1})", true},
    };

    for (const auto& testCase : cases) {
        INFO("action: " << testCase.action);
        auto model = modelWithSimulationAction(testCase.action, testCase.protocol);
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.simulationOptions.has_value());
        CHECK(action.arguments.at("n_steps") == "2**3");
        CHECK_FALSE(action.simulationOptions->nStepsDiagnostic.has_value());
        REQUIRE(action.simulationOptions->nSteps.has_value());
        CHECK(*action.simulationOptions->nSteps == 8);
    }
}

TEST_CASE("simulation n_steps diagnostics preserve raw source and defer failure") {
    for (const auto& expression : {"2^3", "2.5", "-1", "0", "1e309",
                                   "1e30", "2**3**2"}) {
        INFO("n_steps: " << expression);
        auto model = modelWithSimulationAction(
            std::string("simulate_ode({t_end=>1,n_steps=>") + expression + "})");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        CHECK(document.valid());
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.simulationOptions.has_value());
        CHECK(action.arguments.at("n_steps") == expression);
        CHECK_FALSE(action.simulationOptions->nSteps.has_value());
        REQUIRE(action.simulationOptions->nStepsDiagnostic.has_value());
        CHECK(action.simulationOptions->nStepsDiagnostic->message.find("n_steps") !=
              std::string::npos);
        CHECK(action.simulationOptions->nStepsDiagnostic->message.find(expression) !=
              std::string::npos);
    }
}

TEST_CASE("absent n_steps stays unset and network-free NFsim backend is not finite-typed") {
    auto model = modelWithSimulationAction("simulate_ode({t_end=>1})");
    REQUIRE(model != nullptr);
    const compile::Document document(*model);
    REQUIRE(document.protocol().actions.size() == 1);
    REQUIRE(document.protocol().actions.front().simulationOptions.has_value());
    CHECK_FALSE(document.protocol().actions.front().simulationOptions->nSteps.has_value());
    CHECK_FALSE(document.protocol().actions.front().simulationOptions->nStepsDiagnostic.has_value());

    auto nfModel = modelWithSimulationAction("simulate({method=>\"nf\",t_end=>1,n_steps=>2**3})");
    REQUIRE(nfModel != nullptr);
    const compile::Document nfDocument(*nfModel);
    REQUIRE(nfDocument.protocol().actions.size() == 1);
    CHECK_FALSE(nfDocument.protocol().actions.front().simulationOptions.has_value());
}

TEST_CASE("finite simulation protocol actions type pla and psa options") {
    auto plaModel = modelWithSimulationAction("simulate_pla({t_end=>1,n_steps=>2**3,pla_config=>\"fEuler|pre-neg:sb|eps=0.03\"})");
    REQUIRE(plaModel != nullptr);
    const compile::Document plaDocument(*plaModel);
    REQUIRE(plaDocument.protocol().actions.size() == 1);
    const auto& plaAction = plaDocument.protocol().actions.front();
    REQUIRE(plaAction.simulationOptions.has_value());
    CHECK(plaAction.simulationOptions->method == "pla");
    REQUIRE(plaAction.simulationOptions->nSteps.has_value());
    CHECK(*plaAction.simulationOptions->nSteps == 8);
    REQUIRE(plaAction.simulationOptions->plaConfig.has_value());
    CHECK(*plaAction.simulationOptions->plaConfig == "fEuler|pre-neg:sb|eps=0.03");

    auto psaModel = modelWithSimulationAction("simulate({method=>\"psa\",t_end=>1,n_steps=>2**3,poplevel=>100})");
    REQUIRE(psaModel != nullptr);
    const compile::Document psaDocument(*psaModel);
    REQUIRE(psaDocument.protocol().actions.size() == 1);
    const auto& psaAction = psaDocument.protocol().actions.front();
    REQUIRE(psaAction.simulationOptions.has_value());
    CHECK(psaAction.simulationOptions->method == "psa");
    REQUIRE(psaAction.simulationOptions->nSteps.has_value());
    CHECK(*psaAction.simulationOptions->nSteps == 8);
    REQUIRE(psaAction.simulationOptions->poplevel.has_value());
    CHECK(*psaAction.simulationOptions->poplevel == 100.0);
}

TEST_CASE("simulation options compile typed values for shared options") {
    auto model = modelWithSimulationAction("simulate({method=>\"ode\",t_end=>1,sparse=>1,max_sim_steps=>500,check_product_scale=>1e4,verbose=>1,save_progress=>1,print_end=>1,suffix=>\"run1\"})");
    REQUIRE(model != nullptr);
    const compile::Document document(*model);
    REQUIRE(document.protocol().actions.size() == 1);
    const auto& action = document.protocol().actions.front();
    REQUIRE(action.simulationOptions.has_value());
    CHECK(action.simulationOptions->sparse == true);
    REQUIRE(action.simulationOptions->maxSimSteps.has_value());
    CHECK(*action.simulationOptions->maxSimSteps == 500);
    REQUIRE(action.simulationOptions->checkProductScale.has_value());
    CHECK(*action.simulationOptions->checkProductScale == 1e4);
    CHECK(action.simulationOptions->verbose == true);
    CHECK(action.simulationOptions->saveProgress == true);
    CHECK(action.simulationOptions->printEnd == true);
    REQUIRE(action.simulationOptions->suffix.has_value());
    CHECK(*action.simulationOptions->suffix == "run1");
}

TEST_CASE("simulation options report diagnostics for invalid option values") {
    auto invalidStepsModel = modelWithSimulationAction("simulate_ode({t_end=>1,max_sim_steps=>-5})");
    REQUIRE(invalidStepsModel != nullptr);
    const compile::Document invalidStepsDoc(*invalidStepsModel);
    REQUIRE(invalidStepsDoc.protocol().actions.front().simulationOptions.has_value());
    CHECK(invalidStepsDoc.protocol().actions.front().simulationOptions->maxSimStepsDiagnostic.has_value());

    auto invalidScaleModel = modelWithSimulationAction("simulate_ode({t_end=>1,check_product_scale=>-1.5})");
    REQUIRE(invalidScaleModel != nullptr);
    const compile::Document invalidScaleDoc(*invalidScaleModel);
    REQUIRE(invalidScaleDoc.protocol().actions.front().simulationOptions.has_value());
    CHECK(invalidScaleDoc.protocol().actions.front().simulationOptions->checkProductScaleDiagnostic.has_value());

    auto invalidPoplevelModel = modelWithSimulationAction("simulate({method=>\"psa\",t_end=>1,poplevel=>-10})");
    REQUIRE(invalidPoplevelModel != nullptr);
    const compile::Document invalidPoplevelDoc(*invalidPoplevelModel);
    REQUIRE(invalidPoplevelDoc.protocol().actions.front().simulationOptions.has_value());
    CHECK(invalidPoplevelDoc.protocol().actions.front().simulationOptions->poplevelDiagnostic.has_value());
}

TEST_CASE("parameter-backed simulation n_steps remain execution-time values") {
    auto model = modelWithSimulationAction(
        "simulate({method=>\"ode\",t_end=>1,n_steps=>N})", true);
    REQUIRE(model != nullptr);
    const compile::Document document(*model);
    REQUIRE(document.protocol().actions.size() == 1);
    const auto& action = document.protocol().actions.front();
    REQUIRE(action.simulationOptions.has_value());
    CHECK(action.arguments.at("n_steps") == "N");
    CHECK_FALSE(action.simulationOptions->nSteps.has_value());
    CHECK_FALSE(action.simulationOptions->nStepsDiagnostic.has_value());
}

TEST_CASE("simulation time options compile finite static arithmetic") {
    const auto model = modelWithSimulationAction(
        "simulate_ode({t_start=>2**3,t_end=>1e1,n_steps=>2})");
    REQUIRE(model != nullptr);
    const compile::Document document(*model);
    REQUIRE(document.protocol().actions.size() == 1);
    const auto& action = document.protocol().actions.front();
    REQUIRE(action.simulationOptions.has_value());
    REQUIRE(action.simulationOptions->tStart.has_value());
    CHECK(*action.simulationOptions->tStart == 8.0);
    REQUIRE(action.simulationOptions->tEnd.has_value());
    CHECK(*action.simulationOptions->tEnd == 10.0);
    CHECK_FALSE(action.simulationOptions->tStartDiagnostic.has_value());
    CHECK_FALSE(action.simulationOptions->tEndDiagnostic.has_value());

    const auto defaultStart = modelWithSimulationAction(
        "simulate_ode({t_end=>1,n_steps=>2})");
    REQUIRE(defaultStart != nullptr);
    const compile::Document defaultDocument(*defaultStart);
    REQUIRE(defaultDocument.protocol().actions.front().simulationOptions.has_value());
    CHECK_FALSE(defaultDocument.protocol().actions.front().simulationOptions->tStart.has_value());
}

TEST_CASE("simulation time options defer dynamic values and invalid diagnostics") {
    const auto dynamic = modelWithSimulationAction(
        "simulate({method=>\"ode\",t_start=>N,t_end=>N+1,n_steps=>2})", true);
    REQUIRE(dynamic != nullptr);
    const compile::Document dynamicDocument(*dynamic);
    const auto& dynamicOptions =
        *dynamicDocument.protocol().actions.front().simulationOptions;
    CHECK_FALSE(dynamicOptions.tStart.has_value());
    CHECK_FALSE(dynamicOptions.tEnd.has_value());
    CHECK_FALSE(dynamicOptions.tStartDiagnostic.has_value());
    CHECK_FALSE(dynamicOptions.tEndDiagnostic.has_value());

    for (const auto& [field, expression] : {
             std::pair{"t_start", "2^3"}, std::pair{"t_start", "1e309"},
             std::pair{"t_start", "1/0"}, std::pair{"t_end", "1/0"},
             std::pair{"t_end", "1e309"}}) {
        INFO(field << " expression: " << expression);
        const auto timeArguments = std::string(field) == "t_start"
            ? std::string("t_start=>") + expression + ",t_end=>1"
            : std::string("t_start=>0,t_end=>") + expression;
        auto model = modelWithSimulationAction(
            "simulate_ode({" + timeArguments + ",n_steps=>2})");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        CHECK(document.valid());
        const auto& options = *document.protocol().actions.front().simulationOptions;
        const auto& diagnostic = std::string(field) == "t_start"
            ? options.tStartDiagnostic
            : options.tEndDiagnostic;
        REQUIRE(diagnostic.has_value());
        CHECK(diagnostic->message.find(field) != std::string::npos);
        CHECK(diagnostic->message.find(expression) != std::string::npos);
    }
}

TEST_CASE("setParameter compiles static arithmetic while retaining dynamic values") {
    struct StaticCase {
        const char* expression;
        double expected;
        bool protocol;
    };
    const StaticCase staticCases[] = {
        {"2**3", 8.0, false},
        {"0", 0.0, false},
        {"-2", -2.0, true},
    };

    for (const auto& testCase : staticCases) {
        INFO("setParameter value: " << testCase.expression);
        auto model = modelWithSimulationAction(
            std::string("setParameter(\"N\",") + testCase.expression + ")",
            testCase.protocol);
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        REQUIRE(document.valid());
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        CHECK(action.scope == (testCase.protocol ? compile::ActionScope::SimulationProtocol
                                                : compile::ActionScope::Model));
        REQUIRE(action.setParameterOptions.has_value());
        CHECK(action.arguments.at("value") == testCase.expression);
        REQUIRE(action.setParameterOptions->staticValue.has_value());
        CHECK(*action.setParameterOptions->staticValue == testCase.expected);
        CHECK_FALSE(action.setParameterOptions->valueDiagnostic.has_value());
    }

    auto dynamicModel = modelWithSimulationAction("setParameter(\"N\",N)");
    REQUIRE(dynamicModel != nullptr);
    const compile::Document dynamicDocument(*dynamicModel);
    REQUIRE(dynamicDocument.protocol().actions.size() == 1);
    const auto& dynamicAction = dynamicDocument.protocol().actions.front();
    REQUIRE(dynamicAction.setParameterOptions.has_value());
    CHECK_FALSE(dynamicAction.setParameterOptions->staticValue.has_value());
    CHECK_FALSE(dynamicAction.setParameterOptions->valueDiagnostic.has_value());

    auto dynamicPowerModel = modelWithSimulationAction("setParameter(\"N\",2**N)");
    REQUIRE(dynamicPowerModel != nullptr);
    const compile::Document dynamicPowerDocument(*dynamicPowerModel);
    REQUIRE(dynamicPowerDocument.protocol().actions.size() == 1);
    const auto& dynamicPowerAction = dynamicPowerDocument.protocol().actions.front();
    REQUIRE(dynamicPowerAction.setParameterOptions.has_value());
    CHECK_FALSE(dynamicPowerAction.setParameterOptions->staticValue.has_value());
    REQUIRE(dynamicPowerAction.setParameterOptions->valueDiagnostic.has_value());
    CHECK(dynamicPowerAction.setParameterOptions->valueDiagnostic->message.find(
              "unquoted named arithmetic") != std::string::npos);
}

TEST_CASE("setParameter preserves quoted BNGL arithmetic and refuses unquoted named arithmetic") {
    auto quotedStaticModel = modelWithSimulationAction(
        "setParameter(\"N\",\"2^3\")");
    REQUIRE(quotedStaticModel != nullptr);
    const compile::Document quotedStaticDocument(*quotedStaticModel);
    REQUIRE(quotedStaticDocument.protocol().actions.size() == 1);
    const auto& quotedStaticAction = quotedStaticDocument.protocol().actions.front();
    REQUIRE(quotedStaticAction.setParameterOptions.has_value());
    CHECK(quotedStaticAction.arguments.at("value") == "\"2^3\"");
    REQUIRE(quotedStaticAction.setParameterOptions->staticValue.has_value());
    CHECK(*quotedStaticAction.setParameterOptions->staticValue == 8.0);
    CHECK_FALSE(quotedStaticAction.setParameterOptions->valueDiagnostic.has_value());

    auto quotedDynamicModel = modelWithSimulationAction(
        "setParameter(\"N\",\"2^N\")");
    REQUIRE(quotedDynamicModel != nullptr);
    const compile::Document quotedDynamicDocument(*quotedDynamicModel);
    REQUIRE(quotedDynamicDocument.protocol().actions.size() == 1);
    const auto& quotedDynamicAction = quotedDynamicDocument.protocol().actions.front();
    REQUIRE(quotedDynamicAction.setParameterOptions.has_value());
    CHECK(quotedDynamicAction.arguments.at("value") == "\"2^N\"");
    CHECK_FALSE(quotedDynamicAction.setParameterOptions->staticValue.has_value());
    CHECK_FALSE(quotedDynamicAction.setParameterOptions->valueDiagnostic.has_value());

    auto quotedChainedCaretModel = modelWithSimulationAction(
        "setParameter(\"N\",\"2^N^2\")");
    REQUIRE(quotedChainedCaretModel != nullptr);
    const compile::Document quotedChainedCaretDocument(*quotedChainedCaretModel);
    REQUIRE(quotedChainedCaretDocument.protocol().actions.size() == 1);
    const auto& quotedChainedCaretAction =
        quotedChainedCaretDocument.protocol().actions.front();
    REQUIRE(quotedChainedCaretAction.setParameterOptions.has_value());
    CHECK(quotedChainedCaretAction.arguments.at("value") == "\"2^N^2\"");
    CHECK_FALSE(quotedChainedCaretAction.setParameterOptions->staticValue.has_value());
    CHECK_FALSE(quotedChainedCaretAction.setParameterOptions->valueDiagnostic.has_value());

    auto quotedDynamicParameterBaseModel = modelWithSimulationAction(
        "setParameter(\"N\",\"-N^2\")");
    REQUIRE(quotedDynamicParameterBaseModel != nullptr);
    const compile::Document quotedDynamicParameterBaseDocument(
        *quotedDynamicParameterBaseModel);
    REQUIRE(quotedDynamicParameterBaseDocument.protocol().actions.size() == 1);
    const auto& quotedDynamicParameterBaseAction =
        quotedDynamicParameterBaseDocument.protocol().actions.front();
    REQUIRE(quotedDynamicParameterBaseAction.setParameterOptions.has_value());
    CHECK_FALSE(quotedDynamicParameterBaseAction.setParameterOptions->staticValue.has_value());
    CHECK_FALSE(
        quotedDynamicParameterBaseAction.setParameterOptions->valueDiagnostic.has_value());

    auto bareIdentifierModel = modelWithSimulationAction("setParameter(\"N\",N)");
    REQUIRE(bareIdentifierModel != nullptr);
    const compile::Document bareIdentifierDocument(*bareIdentifierModel);
    REQUIRE(bareIdentifierDocument.protocol().actions.size() == 1);
    const auto& bareIdentifierAction = bareIdentifierDocument.protocol().actions.front();
    REQUIRE(bareIdentifierAction.setParameterOptions.has_value());
    CHECK_FALSE(bareIdentifierAction.setParameterOptions->staticValue.has_value());
    CHECK_FALSE(bareIdentifierAction.setParameterOptions->valueDiagnostic.has_value());

    for (const auto& expression : {"2*N", "N+1", "2**N"}) {
        INFO("unquoted setParameter expression: " << expression);
        auto model = modelWithSimulationAction(
            std::string("setParameter(\"N\",") + expression + ")");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        CHECK(document.valid());
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.setParameterOptions.has_value());
        CHECK_FALSE(action.setParameterOptions->staticValue.has_value());
        REQUIRE(action.setParameterOptions->valueDiagnostic.has_value());
        CHECK(action.setParameterOptions->valueDiagnostic->message.find(
                  "unquoted named arithmetic") != std::string::npos);
    }
}

TEST_CASE("setParameter refuses quoted negative power bases and mixed power spellings") {
    for (const auto& testCase : {
             std::pair{"-2^N", "statically negative base"},
             std::pair{"(-2)^N", "statically negative base"},
             std::pair{"2**N^2", "mixing '^' and '**' power operators"}}) {
        INFO("quoted setParameter value: " << testCase.first);
        auto model = modelWithSimulationAction(
            std::string("setParameter(\"N\",\"") + testCase.first + "\")");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.setParameterOptions.has_value());
        REQUIRE(action.setParameterOptions->valueDiagnostic.has_value());
        CHECK(action.setParameterOptions->valueDiagnostic->message.find(
                  testCase.second) != std::string::npos);
    }
}

TEST_CASE("setParameter refuses quoted double-star expressions unsupported at runtime") {
    for (const auto& expression : {"2**N", "2**3"}) {
        INFO("quoted setParameter value: " << expression);
        auto model = modelWithSimulationAction(
            std::string("setParameter(\"N\",\"") + expression + "\")");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.setParameterOptions.has_value());
        REQUIRE(action.setParameterOptions->valueDiagnostic.has_value());
        CHECK(action.setParameterOptions->valueDiagnostic->message.find(
                  "quoted '**' power expressions") != std::string::npos);
    }
}

TEST_CASE("setParameter refuses quoted caret expressions outside parameter arithmetic") {
    for (const auto& expression : {
             "time^2", "t^2", "time()^2", "sqrt(N)^2",
             "TFUN([0,1],[2,4],N)^2", "N % 2^2"}) {
        INFO("quoted setParameter value: " << expression);
        auto model = modelWithSimulationAction(
            std::string("setParameter(\"N\",\"") + expression + "\")");
        REQUIRE(model != nullptr);
        const compile::Document document(*model);
        CHECK(document.valid());
        REQUIRE(document.protocol().actions.size() == 1);
        const auto& action = document.protocol().actions.front();
        REQUIRE(action.setParameterOptions.has_value());
        CHECK_FALSE(action.setParameterOptions->staticValue.has_value());
        REQUIRE(action.setParameterOptions->valueDiagnostic.has_value());
        CHECK(action.setParameterOptions->valueDiagnostic->message.find(
                  "quoted caret expressions require simple parameter arithmetic") !=
              std::string::npos);
    }
}

TEST_CASE("unused invalid setParameter values remain deferred in compiled metadata") {
    auto model = modelWithSimulationAction("setParameter(\"N\",2^N)", true);
    REQUIRE(model != nullptr);
    const compile::Document document(*model);
    CHECK(document.valid());
    REQUIRE(document.protocol().actions.size() == 1);
    const auto& action = document.protocol().actions.front();
    REQUIRE(action.setParameterOptions.has_value());
    CHECK_FALSE(action.setParameterOptions->staticValue.has_value());
    REQUIRE(action.setParameterOptions->valueDiagnostic.has_value());
    CHECK(action.arguments.at("value") == "2^N");
    CHECK(action.setParameterOptions->valueDiagnostic->message.find(
              "Safe-Perl '^' is bitwise XOR") != std::string::npos);
}

TEST_CASE("BNGL network generation uses typed max_iter and explicit native overrides") {
    auto defaultModel = parseModel(R"(
begin molecule types
    A(s~0~1~2)
end molecule types
begin seed species
    A(s~0) 1
end seed species
begin reaction rules
    r01: A(s~0) -> A(s~1) 1
    r12: A(s~1) -> A(s~2) 1
end reaction rules
)");
    REQUIRE(defaultModel != nullptr);
    engine::NetworkGenerator defaultGenerator(*defaultModel);
    const auto defaultNetwork = defaultGenerator.generate({});
    REQUIRE(defaultNetwork.species.size() == 3);
    REQUIRE(defaultNetwork.reactions.size() == 2);

    auto twoPassModel = modelWithMaxIter("1+1");
    REQUIRE(twoPassModel != nullptr);
    engine::NetworkGenerator twoPassGenerator(*twoPassModel);
    const auto twoPassNetwork = twoPassGenerator.generate({});
    REQUIRE(twoPassNetwork.species.size() == 3);
    REQUIRE(twoPassNetwork.reactions.size() == 2);

    auto onePassModel = modelWithMaxIter("1");
    REQUIRE(onePassModel != nullptr);
    engine::NetworkGenerator onePassGenerator(*onePassModel);
    const auto onePassNetwork = onePassGenerator.generate({});
    REQUIRE(onePassNetwork.species.size() == 2);
    REQUIRE(onePassNetwork.reactions.size() == 1);

    auto invalidProtocolModel = modelWithMaxIter("iters");
    REQUIRE(invalidProtocolModel != nullptr);
    engine::NetworkGenerator invalidGenerator(*invalidProtocolModel);
    try {
        (void)invalidGenerator.generate({});
        FAIL("invalid BNGL max_iter must fail before network generation");
    } catch (const std::runtime_error& error) {
        CHECK(std::string(error.what()).find("max_iter") != std::string::npos);
    }

    // This is the same native entry point used by the direct Python binding:
    // an explicit numeric override must not decode the BNGL protocol value.
    const auto overriddenNetwork = invalidGenerator.generateNative(2);
    REQUIRE(overriddenNetwork.species.size() == 3);
    REQUIRE(overriddenNetwork.reactions.size() == 2);
}

TEST_CASE("Rule expansion: pattern metadata survives reinitialization and move", "[ReactionRule]") {
    // Source-derived from akutuva21/bionetgen commit 7ee2db11: immutable
    // pattern metadata is rebuilt on initialize() and must survive moving a
    // fully initialized rule into the owning model before expansion.
    auto model = parseModel(R"(
begin parameters
    kf 1.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 100
end seed species
begin reaction rules
    A() -> B() kf
end reaction rules
)");

    auto rule = std::move(model->getReactionRules().front());
    model->getReactionRules().clear();
    rule.initialize();
    model->addReactionRule(std::move(rule));

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative(5);

    REQUIRE(network.species.size() == 2);
    REQUIRE(network.reactions.size() == 1);
}

TEST_CASE("Rule expansion: simple binding A + B -> AB", "[ReactionRule]") {
    auto model = parseModel(R"(
begin parameters
    kf 1.0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 100
    B(a) 100
end seed species
begin observables
    Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) kf
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.species.size() == 3);
    REQUIRE(network.reactions.size() == 1);
}

TEST_CASE("Rule expansion: unmatched product molecules cannot discard connected context",
          "[ReactionRule][issue139]") {
    const auto generate = [](const std::string& moleculeTypes,
                             const std::string& seedSpecies,
                             const std::string& reactionRule) {
        auto model = parseModel(R"(
begin parameters
    k 1
end parameters
begin molecule types
)" + moleculeTypes + R"(
end molecule types
begin seed species
)" + seedSpecies + R"(
end seed species
begin reaction rules
)" + reactionRule + R"(
end reaction rules
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        return generator.generateNative(5);
    };

    const auto wholePatternReplacement = generate(
        "    A(x,y)\n    C(x)",
        "    A(x!1,y).C(x!1) 1",
        "    r: A(x!+) -> A(x,y) k");
    REQUIRE(wholePatternReplacement.reactions.size() == 1);
    REQUIRE(wholePatternReplacement.species.size() == 2);
    CHECK(wholePatternReplacement.species.get(1).getSpeciesGraph().toString() == "A(x,y)");

    const auto partialDifferentTypeReplacement = generate(
        "    A(x,c)\n    B(x)\n    C(c)\n    D(x)",
        "    A(x!1,c!2).B(x!1).C(c!2) 1",
        "    r: A(x!1,c!+).B(x!1) -> D(x!1).B(x!1) k");
    CHECK(partialDifferentTypeReplacement.reactions.size() == 0);
    CHECK(partialDifferentTypeReplacement.species.size() == 1);

    const auto wholeAndPartialPatterns = generate(
        "    A(x,y)\n    C(x)\n    B(z,c)\n    D(z)\n    E(c)\n    F(z)",
        "    A(x!1,y).C(x!1) 1\n"
        "    B(z!1,c!2).D(z!1).E(c!2) 1",
        "    whole: A(x!+) -> A(x,y) k\n"
        "    partial: B(z!1,c!+).D(z!1) -> F(z!1).D(z!1) k");
    REQUIRE(wholeAndPartialPatterns.reactions.size() == 1);
    CHECK(wholeAndPartialPatterns.species.size() == 3);
    bool sawWholeProduct = false;
    bool sawPartialReplacement = false;
    for (std::size_t i = 0; i < wholeAndPartialPatterns.species.size(); ++i) {
        const auto graph = wholeAndPartialPatterns.species.get(i).getSpeciesGraph().toString();
        sawWholeProduct = sawWholeProduct || graph == "A(x,y)";
        sawPartialReplacement = sawPartialReplacement || graph.find("F(") != std::string::npos;
    }
    CHECK(sawWholeProduct);
    CHECK_FALSE(sawPartialReplacement);

    const auto explicitDeleteMoleculesWholePattern = generate(
        "    A(x)\n    B(x)\n    C(x)",
        "    A(x!1).C(x!1) 1",
        "    r: A(x!+) -> B(x) k DeleteMolecules");
    REQUIRE(explicitDeleteMoleculesWholePattern.reactions.size() == 1);
    REQUIRE(explicitDeleteMoleculesWholePattern.reactions.all().front().getProducts().size() == 2);
    bool sawReplacementProduct = false;
    bool sawWholePatternReleasedPartner = false;
    for (const auto productIndex :
         explicitDeleteMoleculesWholePattern.reactions.all().front().getProducts()) {
        const auto graph = explicitDeleteMoleculesWholePattern.species.get(productIndex)
                               .getSpeciesGraph().toString();
        sawReplacementProduct = sawReplacementProduct || graph == "B(x)";
        sawWholePatternReleasedPartner = sawWholePatternReleasedPartner || graph == "C(x)";
    }
    CHECK(sawReplacementProduct);
    CHECK(sawWholePatternReleasedPartner);

    const auto externalPartner = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)",
        "    A(x!1,y!2,s~u).B(x!1).C(y!2) 1",
        "    r: A(x!1,s~u).B(x!1) -> A(x!1,y,s~p).B(x!1) k");
    CHECK(externalPartner.reactions.size() == 0);
    CHECK(externalPartner.species.size() == 1);

    const auto twoExternalPartners = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)\n    D(y)",
        "    A(x!1,y!2!3,s~u).B(x!1).C(y!2).D(y!3) 1",
        "    r: A(x!1,s~u).B(x!1) -> A(x!1,y,s~p).B(x!1) k");
    CHECK(twoExternalPartners.reactions.size() == 0);
    CHECK(twoExternalPartners.species.size() == 1);

    const auto mixedFreeAndBoundSites = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)\n    D(y)",
        "    A(x!1,y,s~u).B(x!1) 1\n"
        "    A(x!1,y!2,s~u).B(x!1).C(y!2) 1\n"
        "    A(x!1,y!2!3,s~u).B(x!1).C(y!2).D(y!3) 1",
        "    r: A(x!1,s~u).B(x!1) -> A(x!1,y,s~p).B(x!1) k");
    CHECK(mixedFreeAndBoundSites.reactions.size() == 1);

    const auto freeProductSite = generate(
        "    A(x,y,s~u~p)\n    B(x)",
        "    A(x!1,y,s~u).B(x!1) 1",
        "    r: A(x!1,s~u).B(x!1) -> A(x!1,y,s~p).B(x!1) k");
    CHECK(freeProductSite.reactions.size() == 1);

    const auto explicitBondBreak = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)",
        "    A(x!1,y!2,s~u).B(x!1).C(y!2) 1",
        "    r: A(x!1,y!2,s~u).B(x!1).C(y!2) -> "
        "A(x!1,y,s~p).B(x!1) + C(y) k");
    CHECK(explicitBondBreak.reactions.size() == 1);

    const auto retainedBoundSite = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)",
        "    A(x!1,y!2,s~u).B(x!1).C(y!2) 1",
        "    r: A(x!1,y!2,s~u).B(x!1).C(y!2) -> "
        "A(x!1,y!2,s~p).B(x!1).C(y!2) k");
    CHECK(retainedBoundSite.reactions.size() == 1);

    const auto explicitDeleteMolecules = generate(
        "    A(x,y,s~u~p)\n    B(x)\n    C(y)",
        "    A(x!1,y!2,s~u).B(x!1).C(y!2) 1",
        "    r: A(x!1,s~u).B(x!1) -> A(x!1,y,s~p).B(x!1) k DeleteMolecules");
    REQUIRE(explicitDeleteMolecules.reactions.size() == 1);
    const auto& products = explicitDeleteMolecules.reactions.all().front().getProducts();
    REQUIRE(products.size() == 2);
    bool sawRetainedPair = false;
    bool sawReleasedPartner = false;
    for (const auto productIndex : products) {
        const auto& graph = explicitDeleteMolecules.species.get(productIndex)
                                .getSpeciesGraph().toString();
        sawRetainedPair = sawRetainedPair ||
            (graph.find("A(") != std::string::npos &&
             graph.find("B(") != std::string::npos &&
             graph.find("s~p") != std::string::npos);
        sawReleasedPartner = sawReleasedPartner || graph == "C(y)";
    }
    CHECK(sawRetainedPair);
    CHECK(sawReleasedPartner);
}

TEST_CASE("Rule expansion: plain deletion splitting a complex yields no reaction", "[ReactionRule]") {
    // BNG2 build_reaction returns undef when a molecule deletion without the
    // DeleteMolecules modifier would leave more fragments than product
    // patterns. ComplexDegradation Rule04 (A(b!1).B(a!1) -> A(b)) fires on the
    // dimer but must not fire on the trimer, where deleting B would orphan C.
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b)
    B(a,c)
    C(b)
end molecule types
begin seed species
    A(b!1).B(a!1,c) 1
    A(b!1).B(a!1,c!2).C(b!2) 1
end seed species
begin reaction rules
    Rule04: A(b!1).B(a!1) -> A(b) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.reactions.size() == 1);
}

TEST_CASE("Rule expansion: null self-loop reactions are pruned like BNG2", "[ReactionRule]") {
    // BNG2 RxnList.pm drops reactions whose reactant and product multisets
    // are identical (Hawse_full: 88 reactions, not 176). A wildcard rule
    // matching a species already in the target state yields no reaction.
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(s~U~P)
end molecule types
begin seed species
    A(s~U) 1
end seed species
begin reaction rules
    R: A(s) -> A(s~U) k
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.reactions.size() == 0);
}

TEST_CASE("Rule expansion: multi-type reactant pattern requires every molecule type", "[ReactionRule]") {
    auto model = parseModel(R"(
begin molecule types
    A()
    B()
    C()
end molecule types
begin seed species
    A().B() 1
    A() 1
end seed species
begin reaction rules
    A().B() -> C() 1
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative(5);

    REQUIRE(network.species.size() == 3);
    REQUIRE(network.reactions.size() == 1);
}

TEST_CASE("Rule expansion: DeleteMolecules degradation", "[ReactionRule]") {
    auto model = parseModel(R"(
begin parameters
    kd 0.1
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 100
end seed species
begin reaction rules
    A(b!1).B(a!1) -> B(a) kd DeleteMolecules
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.species.size() >= 2);
    REQUIRE(network.reactions.size() >= 1);
}

TEST_CASE("compiled whole-species deletion metadata controls a non-symmetric embedding",
          "[NetworkRulePlan][deletion]") {
    auto model = parseModel(R"(
begin parameters
    k 1
end parameters
begin molecule types
    A(x)
    B(x)
end molecule types
begin seed species
    A(x!1).A(x!1) 1
end seed species
begin reaction rules
    convert_one: A(x!+) -> B(x) k
end reaction rules
)");
    REQUIRE(model != nullptr);

    const compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto& rule = compiled.rules().front();
    REQUIRE(rule.forward().wholeSpeciesDeletions == std::vector<std::size_t>{0});

    const auto factorFor = [&](const compile::CompiledRuleDirection& direction) {
        compile::BNGcoreLoweringContext loweringContext(compiled);
        engine::NetworkRulePlan plan(rule, direction, compiled, loweringContext);
        ast::SpeciesList species;
        species.add(ast::Species(
            ast::SpeciesGraph(model->getSeedSpecies().front().getGraph()), 1.0));
        ast::RxnList reactions;
        plan.expand(species, reactions, 0, {}, species.size());
        if (reactions.size() != 1 || species.size() != 2) return -1.0;
        CHECK(species.get(1).getSpeciesGraph().toString() == "B(x)");
        const auto& reaction = reactions.all().front();
        CHECK(reaction.getReactants() == std::vector<std::size_t>{0});
        CHECK(reaction.getProducts() == std::vector<std::size_t>{1});
        CHECK(reaction.getRateLaw() == "k");
        return reaction.getFactor();
    };

    // The pinned BNG2 2.9.3 network has one reaction for this dimer seed.
    CHECK(factorFor(rule.forward()) == 1.0);

    // The compatibility AST can independently reconstruct the same deletion
    // from graph edits, so clearing the compiler-owned decision distinguishes
    // whether the network runtime actually consumes the compiled metadata.
    auto forwardWithoutWholeDeletion = rule.forward();
    forwardWithoutWholeDeletion.wholeSpeciesDeletions.clear();
    CHECK(factorFor(forwardWithoutWholeDeletion) == 2.0);
}

TEST_CASE("compiled reverse whole-species deletion remains compatible",
          "[NetworkRulePlan][deletion]") {
    auto model = parseModel(R"(
begin parameters
    k 1
end parameters
begin molecule types
    A(x)
    B(x)
end molecule types
begin seed species
    A(x!1).A(x!1) 1
    B(x!1).B(x!1) 1
end seed species
begin reaction rules
    convert: A(x!1).A(x!1) <-> B(x!1).B(x!1) k,k
end reaction rules
)");
    REQUIRE(model != nullptr);

    const compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto& rule = compiled.rules().front();
    REQUIRE(rule.reverse().has_value());
    REQUIRE(rule.forward().wholeSpeciesDeletions == std::vector<std::size_t>{0});
    REQUIRE(rule.reverse()->wholeSpeciesDeletions == std::vector<std::size_t>{0});

    compile::BNGcoreLoweringContext loweringContext(compiled);
    engine::NetworkRulePlan plan(rule, *rule.reverse(), compiled, loweringContext, true);
    CHECK(plan.usesLegacyKernel());
    ast::SpeciesList species;
    species.add(ast::Species(
        ast::SpeciesGraph(model->getSeedSpecies().at(1).getGraph()), 1.0));
    ast::RxnList reactions;
    plan.expand(species, reactions, 0, {}, species.size());

    REQUIRE(reactions.size() == 1);
    REQUIRE(species.size() == 2);
    CHECK(reactions.all().front().getFactor() == 1.0);
    CHECK(species.get(1).getSpeciesGraph().toString() == "A(x!1).A(x!1)");
}

TEST_CASE("compiled DeleteMolecules semantics preserve unmatched connected context",
          "[NetworkRulePlan][deletion]") {
    auto model = parseModel(R"(
begin parameters
    k 1
end parameters
begin molecule types
    A(b)
    B(a,c)
    C(c)
    D()
end molecule types
begin seed species
    A(b!1).B(a!1,c!2).C(c!2) 1
end seed species
begin reaction rules
    replace_A: A(b!+) -> D() k DeleteMolecules
end reaction rules
)");
    REQUIRE(model != nullptr);

    const compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto& rule = compiled.rules().front();
    CHECK(rule.forward().wholeSpeciesDeletions.empty());
    REQUIRE(rule.modifiers().size() == 1);
    CHECK(rule.modifiers().front().kind == compile::ModifierKind::DeleteMolecules);

    compile::BNGcoreLoweringContext loweringContext(compiled);
    engine::NetworkRulePlan plan(
        rule, rule.forward(), compiled, loweringContext, false);
    ast::SpeciesList species;
    species.add(ast::Species(
        ast::SpeciesGraph(model->getSeedSpecies().front().getGraph()), 1.0));
    ast::RxnList reactions;
    plan.expand(species, reactions, 0, {}, species.size());

    REQUIRE(reactions.size() == 1);
    REQUIRE(species.size() == 3);
    CHECK(species.get(1).getSpeciesGraph().toString() == "D()");
    CHECK(species.get(2).getSpeciesGraph().toString() == "B(a,c!1).C(c!1)");
    const auto& reaction = reactions.all().front();
    CHECK(reaction.getReactants() == std::vector<std::size_t>{0});
    CHECK(reaction.getProducts() == std::vector<std::size_t>{1, 2});
    CHECK(reaction.getRateLaw() == "k");
    CHECK(reaction.getFactor() == 1.0);
}

TEST_CASE("Rule expansion: deleting a bound molecule preserves a free site", "[ReactionRule]") {
    // BNG2 serializes an unbound component without an edge marker.  A
    // DeleteMolecules product must therefore remain the same species as the
    // independently seeded BNG2-equivalent graph, even when the deleted bond
    // was the component's only explicit internal unbound marker.
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    DNA(p1,p2)
    P1(dna)
    TF(d,dna)
    Sink()
end molecule types
begin seed species
    DNA(p1!1!2,p2).TF(d!3,dna!2).TF(d!3,dna!1) 1
    DNA(p1!1!2,p2!4).P1(dna!4).TF(d!3,dna!1).TF(d!3,dna!2) 1
end seed species
begin reaction rules
    P1 -> Sink() k DeleteMolecules
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative(4);

    std::size_t targetCount = 0;
    for (std::size_t index = 0; index < network.species.size(); ++index) {
        const auto text = network.species.get(index).getSpeciesGraph().toString();
        REQUIRE_FALSE(text.empty());
        if (text.find("DNA(p1!1!2,p2)") == 0 && text.find("TF(") != std::string::npos &&
            text.find("P1(") == std::string::npos) {
            ++targetCount;
        }
    }
    REQUIRE(targetCount == 1);
    REQUIRE(network.reactions.size() == 1);
}

TEST_CASE("Rule expansion: bidirectional rule decomposition", "[ReactionRule]") {
    auto model = parseModel(R"(
begin parameters
    kf 1.0
    kr 0.5
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 100
    B(a) 100
end seed species
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) kf, kr
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.species.size() == 3);
    REQUIRE(network.reactions.size() == 2);
}

TEST_CASE("Rule expansion: reverse local-rate scope remains bound", "[ReactionRule]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(s~up~dn)
end molecule types
begin seed species
    A(s~dn) 1
    A(s~up) 1
end seed species
begin observables
    Molecules up A(s~up)
end observables
begin functions
    rate(z) = k + up(z)
end functions
begin reaction rules
    A%x(s~dn) <-> A%x(s~up) rate(x), rate(x)
end reaction rules
)");

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generateNative(4);

    REQUIRE(network.species.size() == 2);
    REQUIRE(network.reactions.size() == 2);

    bool sawDownContext = false;
    bool sawUpContext = false;
    for (const auto& reaction : network.reactions.all()) {
        const auto& rate = reaction.getRateLaw();
        sawDownContext = sawDownContext || rate.find("|local:up=0;") != std::string::npos;
        sawUpContext = sawUpContext || rate.find("|local:up=1;") != std::string::npos;
    }
    REQUIRE(sawDownContext);
    REQUIRE(sawUpContext);
}

TEST_CASE("Rule expansion: MatchOnce modifier", "[ReactionRule]") {
    auto model = parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b,b)
    B(a)
end molecule types
begin seed species
    A(b,b) 100
    B(a) 200
end seed species
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) k MatchOnce
end reaction rules
begin actions
    generate_network({overwrite=>1})
end actions
)");

    engine::NetworkGenerator gen(*model);
    auto network = gen.generate(std::filesystem::path("test.bngl"));

    REQUIRE(network.reactions.size() >= 1);
}

TEST_CASE("generate_network max_agg is numeric and filters generated products only") {
    const auto generateWithMaxAgg = [](const std::string& maxAgg) {
        auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) + A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>3,max_agg=>)" + maxAgg + R"(})
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        return generator.generate({});
    };

    const auto expressionBound = generateWithMaxAgg("1+1");
    CHECK(expressionBound.species.size() == 2);
    CHECK(expressionBound.reactions.size() == 1);

    const auto fractionalBelowProductSize = generateWithMaxAgg("1.5");
    CHECK(fractionalBelowProductSize.species.size() == 1);
    CHECK(fractionalBelowProductSize.reactions.size() == 0);

    const auto fractionalAboveProductSize = generateWithMaxAgg("2.5");
    CHECK(fractionalAboveProductSize.species.size() == 2);
    CHECK(fractionalAboveProductSize.reactions.size() == 1);

    const auto negativeBound = generateWithMaxAgg("-1");
    CHECK(negativeBound.species.size() == 1);
    CHECK(negativeBound.reactions.size() == 0);

    auto boundaryModel = parseModel(R"(
begin model
begin molecule types
  A(b)
  X(b)
  Y(b)
  Z(b)
end molecule types
begin seed species
  A(b!1!2).A(b!1).A(b!2) 1
  X(b) 1
  Y(b) 1
end seed species
begin reaction rules
  trimer: X(b) + X(b) + X(b) -> X(b!1).X(b!1!2).X(b!2) 1
  convert: Y(b) -> Z(b) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>3,max_agg=>2})
)");
    REQUIRE(boundaryModel != nullptr);
    engine::NetworkGenerator boundaryGenerator(*boundaryModel);
    const auto boundary = boundaryGenerator.generate({});
    REQUIRE(boundary.species.size() == 4);
    REQUIRE(boundary.reactions.size() == 1);

    bool retainedOverLimitSeed = false;
    bool rejectedOverLimitProduct = true;
    bool allowedOtherProduct = false;
    for (const auto& species : boundary.species.all()) {
        const auto& graph = species.getSpeciesGraph().toString();
        retainedOverLimitSeed = retainedOverLimitSeed ||
            graph == "A(b!1!2).A(b!1).A(b!2)";
        rejectedOverLimitProduct = rejectedOverLimitProduct &&
            graph != "X(b!1).X(b!1!2).X(b!2)";
        allowedOtherProduct = allowedOtherProduct || graph == "Z(b)";
    }
    CHECK(retainedOverLimitSeed);
    CHECK(rejectedOverLimitProduct);
    CHECK(allowedOtherProduct);
}

TEST_CASE("generate_network max_stoich accepts unlimited as an unbounded molecule type") {
    const auto generateWithSentinel = [](const std::string& sentinel) {
        auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>)" + sentinel + R"(}})
)");
        REQUIRE(model != nullptr);

        engine::NetworkGenerator generator(*model);
        return generator.generate({});
    };

    for (const auto& sentinel : {"unlimited", "'unlimited'", "\"unlimited\""}) {
        INFO("max_stoich sentinel: " << sentinel);
        const auto network = generateWithSentinel(sentinel);
        CHECK(network.species.size() == 2);
        REQUIRE(network.reactions.size() == 1);
        const auto& reaction = network.reactions.all().front();
        REQUIRE(reaction.getReactants().size() == 1);
        REQUIRE(reaction.getProducts().size() == 1);
        CHECK(network.species.get(reaction.getReactants().front()).getSpeciesGraph().toString() == "A(b)");
        CHECK(network.species.get(reaction.getProducts().front()).getSpeciesGraph().toString() ==
              "A(b!1).A(b!1)");
    }
}

TEST_CASE("generate_network max_stoich does not trim whitespace inside quoted values") {
    const auto parseWithValue = [](const std::string& value) {
        return parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>)" + value + R"(}})
)");
    };

    for (const auto& quote : {"'", "\""}) {
        for (const auto& contents : {"un limited", " unlimited", "unlimited "}) {
            const std::string value = std::string(quote) + contents + quote;
            INFO("quoted max_stoich value: " << value);
            auto model = parseWithValue(value);
            REQUIRE(model != nullptr);
            engine::NetworkGenerator generator(*model);
            CHECK_THROWS(generator.generate({}));
        }
    }
}

TEST_CASE("generate_network max_stoich combines finite limits with unlimited and retains seeds") {
    auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
  B(b)
end molecule types
begin seed species
  A(b) 1
  A(b!1).A(b!1) 1
  B(b) 1
end seed species
begin reaction rules
  A_dimerize: A(b) -> A(b!1).A(b!1) 1
  B_dimerize: B(b) -> B(b!1).B(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>1,B=>unlimited}})
)");
    REQUIRE(model != nullptr);

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generate({});

    REQUIRE(network.species.size() == 4);
    REQUIRE(network.reactions.size() == 1);
    const auto& reaction = network.reactions.all().front();
    REQUIRE(reaction.getReactants().size() == 1);
    REQUIRE(reaction.getProducts().size() == 1);
    CHECK(network.species.get(reaction.getReactants().front()).getSpeciesGraph().toString() == "B(b)");
    CHECK(network.species.get(reaction.getProducts().front()).getSpeciesGraph().toString() ==
          "B(b!1).B(b!1)");

    bool retainedOverLimitASeed = false;
    bool generatedUnlimitedBProduct = false;
    for (const auto& species : network.species.all()) {
        const auto& graph = species.getSpeciesGraph().toString();
        retainedOverLimitASeed = retainedOverLimitASeed || graph == "A(b!1).A(b!1)";
        generatedUnlimitedBProduct = generatedUnlimitedBProduct || graph == "B(b!1).B(b!1)";
    }
    CHECK(retainedOverLimitASeed);
    CHECK(generatedUnlimitedBProduct);
}

TEST_CASE("generate_network max_stoich evaluates static numeric expressions and last duplicate") {
    const auto generateDimer = [](const std::string& limits) {
        auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>)" + limits + R"(})
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        return generator.generate({});
    };

    const auto sumLimit = generateDimer("{A=>1+1}");
    CHECK(sumLimit.reactions.size() == 1);

    const auto fractionalLimit = generateDimer("{A=>2.5}");
    CHECK(fractionalLimit.reactions.size() == 1);

    const auto negativeLimit = generateDimer("{A=>-1}");
    CHECK(negativeLimit.reactions.size() == 0);

    const auto lastDuplicateWins = generateDimer("{A=>1,A=>2}");
    CHECK(lastDuplicateWins.reactions.size() == 1);

    const auto reversedDuplicateWins = generateDimer("{A=>2,A=>1}");
    CHECK(reversedDuplicateWins.reactions.size() == 0);

    auto trimerModel = parseModel(R"(
begin model
begin molecule types
  A(b,c)
  C(x)
end molecule types
begin seed species
  C(x) 1
end seed species
begin reaction rules
  synthesize: C(x) -> A(b!1,c!2).A(b!1,c).A(b,c!2) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>2**3}})
)");
    REQUIRE(trimerModel != nullptr);
    engine::NetworkGenerator trimerGenerator(*trimerModel);
    const auto trimer = trimerGenerator.generate({});
    CHECK(trimer.reactions.size() == 1);
}

TEST_CASE("nested action-map parser preserves ordered entries and rejects trailing tokens") {
    const auto entries = parser::parseNestedHashEntries(
        "{A=>2.5,'B'=>unlimited,A=>1+1}");

    REQUIRE(entries.size() == 3);
    CHECK(entries[0].first == "A");
    CHECK(entries[0].second == "2.5");
    CHECK(entries[1].first == "'B'");
    CHECK(entries[1].second == "unlimited");
    CHECK(entries[2].first == "A");
    CHECK(entries[2].second == "1+1");
    const auto quotedKeys = parser::parseNestedHashEntries("{'A B'=>1,\"A-B\"=>2}");
    REQUIRE(quotedKeys.size() == 2);
    CHECK(quotedKeys[0].first == "'A B'");
    CHECK(quotedKeys[1].first == "\"A-B\"");
    CHECK(parser::parseNestedHashEntries("{}").empty());
    CHECK_THROWS(parser::parseNestedHashEntries("{A=>1} trailing"));
    CHECK_THROWS(parser::parseNestedHashEntries("{A=>1`+1}"));
}

TEST_CASE("max_stoich compiler handles programmatically constructed actions") {
    ast::Model model;
    ast::Action action;
    action.name = "generate_network";
    action.arguments.emplace("max_stoich", "{A=>2.5,A=>1+1}");
    model.addAction(action);

    const compile::Document document(model);
    REQUIRE(document.protocol().actions.size() == 1);
    const auto& compiledAction = document.protocol().actions.front();
    REQUIRE(compiledAction.generateNetworkOptions.has_value());
    const auto& options = *compiledAction.generateNetworkOptions;
    REQUIRE(options.maxStoich.has_value());
    REQUIRE(options.maxStoich->size() == 1);
    CHECK(options.maxStoich->at("A") == 2.0);
    CHECK(compiledAction.arguments.at("max_stoich") == "{A=>2.5,A=>1+1}");
}

TEST_CASE("generate_network max_stoich rejects quoted non-identifier keys without aliasing") {
    const auto diagnosticForKey = [](const std::string& key) {
        auto model = parseModel(R"(
begin model
begin molecule types
  AB(b)
end molecule types
begin seed species
  AB(b) 1
end seed species
begin reaction rules
  bind: AB(b) -> AB(b!1).AB(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{)" + key + R"(=>1}})
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        std::string errorMessage;
        try {
            (void)generator.generate({});
        } catch (const std::runtime_error& error) {
            errorMessage = error.what();
        }
        return errorMessage;
    };

    for (const auto& key : {"'A B'", "\"A B\"", "'A-B'", "\"A-B\""}) {
        const auto errorMessage = diagnosticForKey(key);
        CHECK(errorMessage.find("max_stoich") != std::string::npos);
        CHECK(errorMessage.find(key) != std::string::npos);
    }

    auto validQuotedKey = parseModel(R"(
begin model
begin molecule types
  AB(b)
end molecule types
begin seed species
  AB(b) 1
end seed species
begin reaction rules
  bind: AB(b) -> AB(b!1).AB(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{'AB'=>2}})
)");
    REQUIRE(validQuotedKey != nullptr);
    engine::NetworkGenerator validGenerator(*validQuotedKey);
    CHECK(validGenerator.generate({}).reactions.size() == 1);
}

TEST_CASE("generate_network max_stoich applies negative limits to absent product types only") {
    const auto generateWithALimit = [](const std::string& limit) {
        auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
  B(b)
  C(b)
end molecule types
begin seed species
  A(b) 1
  B(b) 1
end seed species
begin reaction rules
  B_to_C: B(b) -> C(b) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>)" + limit + R"(}})
)");
        REQUIRE(model != nullptr);

        engine::NetworkGenerator generator(*model);
        return generator.generate({});
    };

    const auto negative = generateWithALimit("-1");

    CHECK(negative.species.size() == 2);
    CHECK(negative.reactions.size() == 0);

    bool retainedASeed = false;
    bool retainedBSeed = false;
    for (const auto& species : negative.species.all()) {
        const auto& graph = species.getSpeciesGraph().toString();
        retainedASeed = retainedASeed || graph == "A(b)";
        retainedBSeed = retainedBSeed || graph == "B(b)";
    }
    CHECK(retainedASeed);
    CHECK(retainedBSeed);

    const auto zero = generateWithALimit("0");
    CHECK(zero.reactions.size() == 1);
}

TEST_CASE("generate_network max_stoich defers unsupported numeric diagnostics") {
    auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>1/0}})
)");
    REQUIRE(model != nullptr);

    engine::NetworkGenerator generator(*model);
    CHECK(generator.document().valid());
    std::string errorMessage;
    try {
        (void)generator.generateNative(3);
    } catch (const std::runtime_error& error) {
        errorMessage = error.what();
    }
    CHECK(errorMessage.find("max_stoich") != std::string::npos);
    CHECK(errorMessage.find("1/0") != std::string::npos);
}

TEST_CASE("generate_network max_stoich uses the first action that supplies the option") {
    auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

begin actions
  generate_network({overwrite=>1,max_iter=>1,max_stoich=>{}})
  generate_network({overwrite=>1,max_iter=>1,max_stoich=>{A=>1}})
end actions
)");
    REQUIRE(model != nullptr);

    engine::NetworkGenerator generator(*model);
    const auto network = generator.generate({});
    CHECK(network.reactions.size() == 1);
}

TEST_CASE("generate_network max_agg compiles finite numeric expressions and defers diagnostics") {
    const auto compileMaxAgg = [](const std::string& source) {
        auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
end model

generate_network({max_agg=>)" + source + R"(})
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator generator(*model);
        REQUIRE(generator.document().valid());
        const auto& action = generator.document().protocol().actions.front();
        REQUIRE(action.generateNetworkOptions.has_value());
        CHECK(action.arguments.at("max_agg") == source);
        return *action.generateNetworkOptions;
    };

    for (const auto& [source, expected] : std::vector<std::pair<std::string, double>>{
             {"1+1", 2.0}, {"2.5", 2.5}, {"1e2", 100.0}, {"-1", -1.0}}) {
        INFO("max_agg expression: " << source);
        const auto options = compileMaxAgg(source);
        CHECK_FALSE(options.maxAggregateDiagnostic.has_value());
        REQUIRE(options.maxAggregate.has_value());
        CHECK(*options.maxAggregate == expected);
    }

    for (const auto& source : {"unknown", "exp(2)", "1e309", "1/0", "\"2junk\""}) {
        INFO("max_agg expression: " << source);
        const auto options = compileMaxAgg(source);
        CHECK_FALSE(options.maxAggregate.has_value());
        REQUIRE(options.maxAggregateDiagnostic.has_value());
        CHECK(options.maxAggregateDiagnostic->message.find("max_agg") != std::string::npos);
        CHECK(options.maxAggregateDiagnostic->message.find(source) != std::string::npos);

        const std::string invalidBnglPrefix = R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
end model

generate_network({max_agg=>)";
        auto invalidModel = parseModel(invalidBnglPrefix + source + "})\n");
        REQUIRE(invalidModel != nullptr);
        engine::NetworkGenerator invalidGenerator(*invalidModel);
        CHECK(invalidGenerator.document().valid());
        try {
            (void)invalidGenerator.generateNative(3);
            FAIL("invalid max_agg must fail when generation begins");
        } catch (const std::runtime_error& error) {
            CHECK(std::string(error.what()).find(source) != std::string::npos);
        }
    }
}

TEST_CASE("generate_network max_agg uses the first action that supplies the option") {
    auto model = parseModel(R"(
begin model
begin molecule types
  A(b)
end molecule types
begin seed species
  A(b) 1
end seed species
begin reaction rules
  bind: A(b) + A(b) -> A(b!1).A(b!1) 1
end reaction rules
end model

begin actions
  generate_network({max_iter=>1})
  generate_network({max_agg=>1})
end actions
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generate({});
    CHECK(network.species.size() == 1);
    CHECK(network.reactions.size() == 0);
}

TEST_CASE("RxnList folds byte-identical reactions across rules with summed statistical factor") {
    auto model = parseModel(R"(
begin model
begin parameters
  k 0.1
end parameters
begin molecule types
  Mol(state~U~P)
end molecule types
begin seed species
  Mol(state~U) 1000
end seed species
begin reaction rules
  Mol(state~U) -> Mol(state~P) k
  Mol(state)   -> Mol(state~P) k
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    engine::NetworkGenerator generator(*model);
    const auto network = generator.generate({});
    REQUIRE(network.reactions.size() == 1);
    const auto& rxn = network.reactions.all().front();
    CHECK(rxn.getFactor() == 2.0);
    CHECK(rxn.getOriginRuleComment() == "R1,R2");
}

TEST_CASE("ReactionRule direct expandRule honors disjunctive and comma-list include_reactants filters and reverse metadata",
          "[ReactionRule]") {
    auto model = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kr 2.0
  w  3.0
end parameters
begin molecule types
  A(b)
  B(a)
  C(a)
  D(a)
  P()
end molecule types
begin seed species
  A(b!1).B(a!1) 10
  A(b!1).C(a!1) 10
  A(b!1).D(a!1) 10
end seed species
begin reaction rules
  multi_inc: A(b!+) -> A(b!+) + P() kf include_reactants(1, B()) include_reactants(1, C())
  comma_inc: A(b!+) -> A(b!+) + P() kf include_reactants(1, B(), C())
  bidir_meta: A(b!1).B(a!1) <-> A(b) + B(a) kf, kr TotalRate
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 3);

    ast::SpeciesList species;
    for (const auto& seed : model->getSeedSpecies()) {
        species.add(ast::Species(ast::SpeciesGraph(seed.getGraph()), 10.0));
    }

    // 1. Disjunctive separate include_reactants(1, B()) include_reactants(1, C()) without hooks
    {
        const auto& rule = model->getReactionRules()[0];
        auto state = rule.createExecutionState();
        ast::RxnList rxns;
        const auto count = rule.expandRule(species, rxns, 0, *state, {}, species.size(), model.get());
        CHECK(count == 2);
        CHECK(rxns.size() == 2);
    }

    // 2. Comma-separated include_reactants(1, B(), C()) without hooks
    {
        const auto& rule = model->getReactionRules()[1];
        auto state = rule.createExecutionState();
        ast::RxnList rxns;
        const auto count = rule.expandRule(species, rxns, 0, *state, {}, species.size(), model.get());
        CHECK(count == 2);
        CHECK(rxns.size() == 2);
    }

    // 3. Bidirectional expandRule and RefineRule::expandRule propagate absoluteFlux and drivingWork to reverse rule
    {
        ast::ReactionRule ruleCopy(
            model->getReactionRules()[2].getRuleName(),
            model->getReactionRules()[2].getLabel(),
            model->getReactionRules()[2].getReactants(),
            model->getReactionRules()[2].getProducts(),
            model->getReactionRules()[2].getRates(),
            model->getReactionRules()[2].getModifiers(),
            model->getReactionRules()[2].isBidirectional(),
            model->getReactionRules()[2].getReactantPatterns(),
            model->getReactionRules()[2].getProductPatterns());
        ruleCopy.setAbsoluteFlux(true);
        ruleCopy.setDrivingWorkExpression(ast::Expression::identifier("w"));

        ast::SpeciesList bidirSpecies;
        bidirSpecies.add(ast::Species(ast::SpeciesGraph(model->getSeedSpecies()[0].getGraph()), 10.0));
        // Forward creates A(b) and B(a) in iteration 0; reverse matches them in iteration 1.
        auto state = ruleCopy.createExecutionState();
        ast::RxnList bidirRxns;
        ruleCopy.expandRule(
            bidirSpecies, bidirRxns, 0, *state, {},
            std::numeric_limits<std::size_t>::max(), model.get());
        ruleCopy.expandRule(
            bidirSpecies, bidirRxns, 1, *state, {},
            std::numeric_limits<std::size_t>::max(), model.get());
        REQUIRE(bidirRxns.size() == 2);
        CHECK(bidirRxns.all()[0].isAbsoluteFlux());
        CHECK(bidirRxns.all()[1].isAbsoluteFlux());

        ast::Model hybridOut;
        const auto refined = ast::expandRule(ruleCopy, {}, *model, hybridOut, {});
        REQUIRE(refined.error.empty());
        REQUIRE(refined.childRules.size() == 2);
        CHECK(refined.childRules[0].isAbsoluteFlux());
        CHECK(refined.childRules[1].isAbsoluteFlux());
        CHECK(refined.childRules[0].hasDrivingWork());
        CHECK(refined.childRules[1].hasDrivingWork());
        CHECK(refined.childRules[0].drivingWorkExpression().toString() == "w");
        CHECK(refined.childRules[1].drivingWorkExpression().toString() == "-w");
    }
}

TEST_CASE("BNG2 upstream sync (#344, #365, #366, #368, #369)", "[ReactionRule][BNG2Sync]") {
    SECTION("#365 function without '=' preserves '==' operator") {
        auto model = parser::parseModel(R"(
begin model
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  eq_fn() Atot == 10
end functions
begin reaction rules
  A() -> 0 eq_fn()
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        REQUIRE(model->getFunctions().size() == 1);
        CHECK(model->getFunctions()[0].getExpression().toString().find("==") != std::string::npos);
    }

    SECTION("#366 NetWriter emits function used as tfun index before reader") {
        auto model = parser::parseModel(R"(
begin model
begin molecule types
  A()
end molecule types
begin seed species
  A() 100
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  F() = tfun([0,50.5,100],[0,1e3,1e3], c, method=>"step")
  c() = Atot
end functions
begin reaction rules
  A() -> 0 F()
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        engine::NetworkGenerator gen(*model);
        const auto net = gen.generateNative();
        const auto netPath = std::filesystem::temp_directory_path() / "bng3_test_issue_366.net";
        io::NetWriter::write(netPath, *model, net);
        std::ifstream netFile(netPath);
        std::ostringstream buf;
        buf << netFile.rdbuf();
        const std::string netText = buf.str();
        std::error_code ec;
        std::filesystem::remove(netPath, ec);
        const auto posC = netText.find(" c()");
        const auto posF = netText.find(" F()");
        REQUIRE(posC != std::string::npos);
        REQUIRE(posF != std::string::npos);
        CHECK(posC < posF);
    }

    SECTION("#368 rejects product state wildcard '~?' without matching reactant '~?'") {
        for (const std::string& rule : {
                 "A(s~0) -> A(s~?) 1",
                 "A(s) -> A(s~?) 1",
             }) {
            const std::string bngl = R"(
begin model
begin molecule types
  A(s~0~1)
end molecule types
begin seed species
  A(s~0) 100
end seed species
begin reaction rules
  )" + rule + R"(
end reaction rules
end model
)";
            CHECK_THROWS_AS(
                ([&]() {
                    auto model = parser::parseModel(bngl);
                    engine::NetworkGenerator gen(*model);
                    (void)gen.generateNative();
                })(),
                std::runtime_error);
        }

        // Valid companion: matching '~?' on both sides succeeds
        auto validModel = parser::parseModel(R"(
begin model
begin molecule types
  A(s~0~1,b)
  B(a)
end molecule types
begin seed species
  A(s~0,b) 100
  B(a) 100
end seed species
begin reaction rules
  A(s~?,b) + B(a) -> A(s~?,b!1).B(a!1) 0.01
end reaction rules
end model
)");
        REQUIRE(validModel != nullptr);
        engine::NetworkGenerator gen(*validModel);
        const auto net = gen.generateNative();
        CHECK(net.species.size() == 3);
        CHECK(net.reactions.size() == 1);
    }

    SECTION("#369 rejects unmapped bound components on mapped product molecules") {
        const std::string dupBngl = R"(
begin model
begin molecule types
  P(b,b)
  B(a)
end molecule types
begin seed species
  P(b,b) 100
  B(a) 100
end seed species
begin reaction rules
  P%1(b) + B(a) -> P%1(b,b!1).B(a!1) 0.01
end reaction rules
end model
)";
        CHECK_THROWS_AS(
            ([&]() {
                auto m = parser::parseModel(dupBngl);
                (void)engine::NetworkGenerator(*m).generateNative();
            })(),
            std::runtime_error);

        const std::string omittedBngl = R"(
begin model
begin molecule types
  A(x,y)
  B(a)
end molecule types
begin seed species
  A(x,y) 100
  B(a) 100
end seed species
begin reaction rules
  A%1(x) + B(a) -> A%1(x,y!1).B(a!1) 0.01
end reaction rules
end model
)";
        CHECK_THROWS_AS(
            ([&]() {
                auto m = parser::parseModel(omittedBngl);
                (void)engine::NetworkGenerator(*m).generateNative();
            })(),
            std::runtime_error);

        // Valid companion
        auto validModel = parser::parseModel(R"(
begin model
begin molecule types
  A(x,y)
  B(a)
end molecule types
begin seed species
  A(x,y) 100
  B(a) 100
end seed species
begin reaction rules
  A%1(x,y) + B(a) -> A%1(x,y!1).B(a!1) 0.01
end reaction rules
end model
)");
        REQUIRE(validModel != nullptr);
        const auto net = engine::NetworkGenerator(*validModel).generateNative();
        CHECK(net.species.size() == 3);
        CHECK(net.reactions.size() == 1);
    }

    SECTION("#344 forward-referenced constant parameter evaluates cleanly") {
        auto model = parser::parseModel(R"(
begin model
begin parameters
  k1 k2 * 3
  k2 2
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  A() + A() -> A() k1
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        CHECK(model->getParameters().evaluate("k1") == 6.0);
    }
}

TEST_CASE("CompiledComplexRule and CompiledSpeciesIndex preserve exact complex Netgen semantics",
          "[NetworkRulePlan][compiled][complex]") {
    SECTION("Homodimer half-loop, catalytic unbind+state, and exact symmetry factors") {
        auto model = parseModel(R"(
begin model
begin parameters
  kon 0.5
  koff 0.2
  kcat 1.0
  kdim 0.3
end parameters
begin molecule types
  E(s)
  S(p1~U~P,p2~U~P)
  R(r)
end molecule types
begin seed species
  E(s) 10
  S(p1~U,p2~U) 10
  R(r) 10
end seed species
begin observables
  Molecules S_P1 S(p1~P)
  Molecules S_P2 S(p2~P)
  Molecules Dimers R(r!1).R(r!1)
end observables
begin reaction rules
  E(s) + S(p1~U) <-> E(s!1).S(p1~U!1) kon, koff
  E(s!1).S(p1~U!1) -> E(s) + S(p1~P) kcat
  E(s) + S(p2~U) <-> E(s!1).S(p2~U!1) kon, koff
  E(s!1).S(p2~U!1) -> E(s) + S(p2~P) kcat
  R(r) + R(r) <-> R(r!1).R(r!1) kdim, koff
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        compile::Document doc(*model);
        REQUIRE(doc.valid());
        compile::BNGcoreLoweringContext ctx(doc.model());
        auto plans = engine::lowerNetworkRules(doc.model(), ctx);
        REQUIRE(plans.size() == 8);
        for (const auto& plan : plans) {
            CHECK_FALSE(plan.usesLegacyKernel());
        }

        const auto net = engine::NetworkGenerator(doc).generateNative(50);
        // E(1) + S states (4 free + 2*2=4 single-bound + 1 double-bound = 9) + R(1) + R.R(1) = 12
        CHECK(net.species.size() == 12);
        // Verify homodimer binding and unbinding carry exact 0.5 symmetry factor
        bool sawDimBind = false;
        bool sawDimUnbind = false;
        for (const auto& rxn : net.reactions.all()) {
            if (rxn.getReactants().size() == 2 &&
                rxn.getReactants()[0] == rxn.getReactants()[1] &&
                rxn.getRateLaw() == "kdim") {
                CHECK(rxn.getFactor() == Catch::Approx(0.5));
                sawDimBind = true;
            }
            if (rxn.getReactants().size() == 1 && rxn.getProducts().size() == 2 &&
                rxn.getProducts()[0] == rxn.getProducts()[1] &&
                rxn.getRateLaw() == "koff") {
                // 2 automorphic embeddings x 0.5 symmetry factor = 1.0 (1 bond breaking)
                CHECK(rxn.getFactor() == Catch::Approx(1.0));
                sawDimUnbind = true;
            }
        }
        CHECK(sawDimBind);
        CHECK(sawDimUnbind);

        // Verify ObservableProjection::project() agrees identically with weight()
        engine::ObservableProjection proj(doc.model());
        const auto groups = proj.project(net);
        REQUIRE(groups.size() == proj.size());
        for (std::size_t oi = 0; oi < groups.size(); ++oi) {
            std::map<std::size_t, std::size_t> fromProject(
                groups[oi].entries.begin(), groups[oi].entries.end());
            std::map<std::size_t, std::size_t> fromWeight;
            for (std::size_t si = 0; si < net.species.size(); ++si) {
                const auto& sp = net.species.get(si);
                const int w = proj.weight(oi, sp.getSpeciesGraph().getGraph(), sp.getCompartment());
                if (w > 0) fromWeight[si] = static_cast<std::size_t>(w);
            }
            CHECK(fromProject == fromWeight);
        }
    }

    SECTION("Ring-breaking molecularity guard distinguishes 1-product vs 2-product unbinding") {
        auto model = parseModel(R"(
begin model
begin parameters
  kopen 1.0
  kdissoc 2.0
end parameters
begin molecule types
  A(x,y)
  B(x,y)
end molecule types
begin seed species
  A(x!1,y!2).B(x!1,y!2) 1
end seed species
begin reaction rules
  ring_open: A(x!1).B(x!1) -> A(x).B(x) kopen
  dissoc: A(x!1).B(x!1) -> A(x) + B(x) kdissoc
  dissoc_y: A(y!1).B(y!1) -> A(y) + B(y) kdissoc
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        // Seed ring -> ring_open breaks x (stays 1 complex A(x,y!1).B(x,y!1)),
        // dissoc does NOT fire on ring because breaking x leaves y intact;
        // then dissoc_y breaks y into monomers A(x,y) + B(x,y).
        CHECK(net.species.size() == 4);
        CHECK(net.reactions.size() == 2);
    }

    SECTION("Compartmental interacting-set and topology constraints enforced natively") {
        auto model = parseModel(R"(
begin model
begin parameters
  kb 1.0
  ku 0.5
end parameters
begin compartments
  EC 3 1.0
  PM 2 1.0 EC
  CP 3 1.0 PM
end compartments
begin molecule types
  L(r)
  R(l,c)
  T(r)
end molecule types
begin seed species
  L(r)@EC 10
  R(l,c)@PM 10
  T(r)@CP 10
  L(r)@CP 10
end seed species
begin reaction rules
  L(r) + R(l) <-> L(r!1).R(l!1) kb, ku
  R(c) + T(r) <-> R(c!1).T(r!1) kb, ku
  L(r) + T(r) <-> L(r!1).T(r!1) kb, ku
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        // L@EC cannot directly bind T@CP (non-adjacent volumes), while L@CP can bind T@CP,
        // and R@PM can bind both L@EC/L@CP and T@CP to form surface complexes at @PM.
        bool sawIllegalCrossVolume = false;
        for (const auto& sp : net.species.all()) {
            const std::string s = sp.getSpeciesGraph().toStringForDedup();
            // L@EC.T@CP without R@PM is impossible
            if (s.find("L(r!1)@EC.T(r!1)@CP") != std::string::npos ||
                s.find("T(r!1)@CP.L(r!1)@EC") != std::string::npos) {
                sawIllegalCrossVolume = true;
            }
        }
        CHECK_FALSE(sawIllegalCrossVolume);
        CHECK(net.species.size() >= 8);
    }

    SECTION("Reactant local-function observable counting and Arrhenius rules execute natively") {
        auto model = parseModel(R"(
begin model
begin parameters
  k0 1.0
  phi 0.5
  ea 1.0
end parameters
begin molecule types
  M(n,s,sp~dn~up)
end molecule types
begin seed species
  M(n!1,s!2,sp~dn).M(n!2,s!1,sp~dn) 1
end seed species
begin observables
  Molecules nUp M(n!1).M(s!1,sp~up)
end observables
begin functions
  flipRate(z) = k0 * (1 + nUp(z))
end functions
begin reaction rules
  flip: M%x(sp~dn) -> M%x(sp~up) flipRate(x)
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        compile::Document doc(*model);
        REQUIRE(doc.valid());
        compile::BNGcoreLoweringContext ctx(doc.model());
        auto plans = engine::lowerNetworkRules(doc.model(), ctx);
        REQUIRE(plans.size() == 1);
        CHECK_FALSE(plans.front().usesLegacyKernel());
        const auto net = engine::NetworkGenerator(doc).generateNative(10);
        // dn-dn -> dn-up (factor 2, nUp=0) -> up-up (factor 1, nUp=1)
        CHECK(net.species.size() == 3);
        CHECK(net.reactions.size() == 2);
    }

    SECTION("Symmetric dimer dissociation deduplicates two identical newly-discovered products") {
        auto model = parseModel(R"(
begin model
begin parameters
  koff 1.0
end parameters
begin molecule types
  A(a)
end molecule types
begin seed species
  A(a!1).A(a!1) 10
end seed species
begin reaction rules
  A(a!1).A(a!1) -> A(a) + A(a) koff
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        REQUIRE(net.species.size() == 2);
        REQUIRE(net.reactions.size() == 1);
        REQUIRE(net.reactions.all()[0].getProducts().size() == 2);
        CHECK(net.reactions.all()[0].getProducts()[0] ==
              net.reactions.all()[0].getProducts()[1]);
    }

    SECTION("Symmetric cyclic complex canonicalization preserves exact deduplication") {
        // 4-molecule directed ring (l->r) with 2 states -> 6 distinct species under C4 symmetry
        // and 6 reactions: 0->1 (x4), 1->2adj (x2), 1->2opp (x1), 2adj->3 (x2), 2opp->3 (x2), 3->4 (x1).
        auto model = parseModel(R"(
begin model
begin parameters
  kf 1.0
end parameters
begin molecule types
  R(l,r,s~0~1)
end molecule types
begin seed species
  R(l!1,r!2,s~0).R(l!2,r!3,s~0).R(l!3,r!4,s~0).R(l!4,r!1,s~0) 1
end seed species
begin reaction rules
  R(s~0) -> R(s~1) kf
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        CHECK(net.species.size() == 6);
        CHECK(net.reactions.size() == 6);
        double totalFactor = 0.0;
        for (const auto& rxn : net.reactions.all()) totalFactor += rxn.getFactor();
        CHECK(totalFactor == Catch::Approx(12.0));
    }

    SECTION("All-distinct-type canonicalization and in-place pure ChangeState preserve exact network") {
        // Exercises all-distinct-typeId M>=3 fast path, wildcard no-op ChangeState
        // null-reaction dropping, and multi-site pure ChangeState in-place restore.
        auto model = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kb 2.0
end parameters
begin molecule types
  A(b,s~u~p)
  B(a,c,s~u~p)
  C(b,s~u~p)
end molecule types
begin seed species
  A(b!1,s~u).B(a!1,c!2,s~u).C(b!2,s~u) 10
  C(b!2,s~u).B(c!2,a!1,s~u).A(b!1,s~u) 5
end seed species
begin reaction rules
  # Wildcard state rule produces a null reaction on already-p sites (must be dropped)
  r_wild: A(s~?) -> A(s~p) kf
  # Multi-site simultaneous state change on distinct-type 3-molecule complex
  r_dual: B(c!1,s~u).C(b!1,s~u) -> B(c!1,s~p).C(b!1,s~p) kb
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        // Two isomorphic seed permutations merge into 1 seed (amount 15), and
        // 2 rules generate 4 reachable species (uu, pu, up_p, pp_p) and 4 reactions.
        REQUIRE(net.species.size() == 4);
        CHECK(net.species.get(0).getAmount() == Catch::Approx(15.0));
        REQUIRE(net.reactions.size() == 4);
    }

    SECTION("Fast 2-node anchored local observables and count-tuple cache preserve exact local rates") {
        // 3-molecule ring with 2 directional neighbor observables exercises evalFastAnchorTerm,
        // packed localCountsCache_ hits/misses, and origin-preserving fastTable_ dedup.
        auto model = parseModel(R"(
begin model
begin parameters
  k0 1.0
end parameters
begin molecule types
  M(l,r,sp~dn~up)
end molecule types
begin seed species
  M(l!1,r!2,sp~dn).M(l!2,r!3,sp~dn).M(l!3,r!1,sp~dn) 1
end seed species
begin observables
  Molecules leftUp  M(l!1).M(r!1,sp~up)
  Molecules rightUp M(r!1).M(l!1,sp~up)
end observables
begin functions
  flipRate(z) = k0 * (1 + leftUp(z) + 2 * rightUp(z))
end functions
begin reaction rules
  flip: M%x(sp~dn) -> M%x(sp~up) flipRate(x)
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        // 3-ring has 4 distinct species (0, 1, 2, 3 up) and 4 reactions:
        // 0->1 (left=0,right=0, factor=3), 1->2 (left=1,right=0, factor=1; left=0,right=1, factor=1),
        // 2->3 (left=1,right=1, factor=1).
        REQUIRE(net.species.size() == 4);
        REQUIRE(net.reactions.size() == 4);
        double factorSum = 0.0;
        for (const auto& rxn : net.reactions.all()) factorSum += rxn.getFactor();
        CHECK(factorSum == Catch::Approx(6.0));
    }

    SECTION("Singleton-anchored degree-1 leaf fast path and pruned symmetry canonicalization") {
        // Exercises the M>=3 singleton-anchored degree-1 leaf CanonKey fast path
        // (repeated single-site E/F leaves on unique hub S), duplicate-site hub
        // fallback (two E leaves on identical hub sites d,d), and singleton-skip
        // WL-1 + prefix-pruned symmetry search on a 6-molecule directed ring.
        auto starModel = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kr 0.5
end parameters
begin molecule types
  S(p1~u~p,p2~u~p,p3~u~p)
  E(s)
end molecule types
begin seed species
  S(p1~u!1,p2~u!2,p3~u).E(s!1).E(s!2) 10
  E(s!2).S(p3~u,p2~u!2,p1~u!1).E(s!1) 5
end seed species
begin reaction rules
  E(s) + S(p1~u) <-> E(s!1).S(p1~u!1) kf, kr
  E(s) + S(p2~u) <-> E(s!1).S(p2~u!1) kf, kr
  E(s) + S(p3~u) <-> E(s!1).S(p3~u!1) kf, kr
end reaction rules
end model
)");
        REQUIRE(starModel != nullptr);
        const auto starNet = engine::NetworkGenerator(*starModel).generateNative(10);
        // 2 isomorphic seed permutations merge (amount 15); 8 occupancy states of S + free E = 9 species.
        REQUIRE(starNet.species.size() == 9);
        CHECK(starNet.species.get(0).getAmount() == Catch::Approx(15.0));
        // 3 sites x 4 other-site configs x 2 directions = 24 reactions.
        REQUIRE(starNet.reactions.size() == 24);

        // Directed 6-spin ring: Burnside's lemma under C6 gives (64+2+4+8+4+2)/6 = 14 species.
        auto ringModel = parseModel(R"(
begin model
begin parameters
  kf 1.0
end parameters
begin molecule types
  R(l,r,s~0~1)
end molecule types
begin seed species
  R(l!1,r!2,s~0).R(l!2,r!3,s~0).R(l!3,r!4,s~0).R(l!4,r!5,s~0).R(l!5,r!6,s~0).R(l!6,r!1,s~0) 1
end seed species
begin reaction rules
  R(s~0) -> R(s~1) kf
end reaction rules
end model
)");
        REQUIRE(ringModel != nullptr);
        const auto ringNet = engine::NetworkGenerator(*ringModel).generateNative(10);
        CHECK(ringNet.species.size() == 14);
        CHECK(ringNet.reactions.size() == 26);
    }

    SECTION("Canonical-slot matching, direct detached-leaf catalysis, and single-BFS non-leaf split") {
        // Exercises:
        //  (1) O(1) canonical-slot match vs non-canonical seed site order fallback
        //  (2) Zero-copy splitDetachedLeafDeletingBond with ChangeState on both leaf and rest
        //  (3) Single-BFS splitComponentsReuse(outMolComp) for 2+2 non-leaf dissociation
        auto modelCanon = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kcat 2.0
  koff 0.5
end parameters
begin molecule types
  E(s~off~on)
  S(p1~u~p,p2~u~p)
  A(x,y)
  B(x)
end molecule types
begin seed species
  E(s~off!1).S(p1~u!1,p2~u!2).E(s~off!2) 10
  A(x!1,y!2).B(x!1).A(x!3,y!2).B(x!3) 5
end seed species
begin reaction rules
  # Leaf unbinding with simultaneous state change on BOTH detached leaf E and hub S
  cat: E(s~off!1).S(p1~u!1) -> E(s~on) + S(p1~p) kcat
  # Non-leaf 2-mol + 2-mol dissociation (tests single-BFS outMolComp ordering)
  split22: A(y!1).A(y!1) -> A(y) + A(y) koff
end reaction rules
end model
)");
        REQUIRE(modelCanon != nullptr);
        const auto netCanon = engine::NetworkGenerator(*modelCanon).generateNative(10);

        // Identical model with reversed seed site order (forces non-canonical fallback path)
        auto modelNonCanon = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kcat 2.0
  koff 0.5
end parameters
begin molecule types
  E(s~off~on)
  S(p1~u~p,p2~u~p)
  A(x,y)
  B(x)
end molecule types
begin seed species
  E(s~off!1).S(p2~u!2,p1~u!1).E(s~off!2) 10
  A(y!2,x!1).B(x!1).A(y!2,x!3).B(x!3) 5
end seed species
begin reaction rules
  cat: E(s~off!1).S(p1~u!1) -> E(s~on) + S(p1~p) kcat
  split22: A(y!1).A(y!1) -> A(y) + A(y) koff
end reaction rules
end model
)");
        REQUIRE(modelNonCanon != nullptr);
        const auto netNonCanon = engine::NetworkGenerator(*modelNonCanon).generateNative(10);

        // Expected species: 2 seeds + E(s~on) + E(s~off!2).S(p1~p,p2~u!2) + A(x!1,y).B(x!1) = 5
        REQUIRE(netCanon.species.size() == 5);
        REQUIRE(netCanon.reactions.size() == 2);
        CHECK(netNonCanon.species.size() == netCanon.species.size());
        CHECK(netNonCanon.reactions.size() == netCanon.reactions.size());
        // split22 has symmetric products A.B + A.B (same species index); cat has 2 distinct products.
        bool foundSplit22 = false;
        bool foundCat = false;
        for (const auto& rxn : netCanon.reactions.all()) {
            if (rxn.getRateLaw() == "koff") {
                REQUIRE(rxn.getProducts().size() == 2);
                CHECK(rxn.getProducts()[0] == rxn.getProducts()[1]);
                foundSplit22 = true;
            } else if (rxn.getRateLaw() == "kcat") {
                REQUIRE(rxn.getProducts().size() == 2);
                CHECK(rxn.getProducts()[0] != rxn.getProducts()[1]);
                foundCat = true;
            }
        }
        CHECK(foundSplit22);
        CHECK(foundCat);
    }

    SECTION("Pre-clone max_stoich and negative-limit pruning preserve exact legacy and compiled networks") {
        auto model = parseModel(R"(
begin model
begin parameters
  kf 1.0
  kr 0.5
end parameters
begin seed species
  R(r,r) 10
  L(l,l) 10
end seed species
begin reaction rules
  R(r) + L(l,l) <-> R(r!1).L(l!1,l) kf, kr
  R(r) + L(l,l!+) <-> R(r!1).L(l!1,l!+) kf, kr
end reaction rules
end model
generate_network({overwrite=>1,max_stoich=>{'R'=>2,'L'=>2}})
)");
        REQUIRE(model != nullptr);
        const auto net = engine::NetworkGenerator(*model).generateNative(10);
        CHECK(net.generationPrunedSpecies);
        CHECK(net.species.size() == 6);

        auto negModel = parseModel(R"(
begin model
begin parameters
  kf 1.0
end parameters
begin molecule types
  A(b)
  B(a)
end molecule types
begin seed species
  A(b) 10
  B(a) 10
end seed species
begin reaction rules
  A(b) + B(a) -> A(b!1).B(a!1) kf
end reaction rules
end model
generate_network({overwrite=>1,max_stoich=>{'A'=>-1}})
)");
        REQUIRE(negModel != nullptr);
        const auto negNet = engine::NetworkGenerator(*negModel).generateNative(5);
        CHECK(negNet.generationPrunedSpecies);
        CHECK(negNet.species.size() == 2);
        CHECK(negNet.reactions.size() == 0);
    }
}
