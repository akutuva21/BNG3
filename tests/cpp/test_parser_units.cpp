#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include "ast/Model.hpp"
#include "ast/RefineRule.hpp"
#include "compile/CompiledModel.hpp"
#include "compile/Document.hpp"
#include "io/BnglWriter.hpp"
#include "io/NetReader.hpp"
#include "io/XmlWriter.hpp"
#include "parser/ParseBngl.hpp"
#include <antlr4-runtime.h>
#include "BNGLexer.h"

TEST_CASE("BNGL observable species-count patterns allow empty parentheses") {
    const std::string source = R"BNGL(
begin molecule types
  R()
end molecule types
begin seed species
  R() 4
end seed species
begin observables
  Species R2 R()==2
end observables
)BNGL";
    const auto model = bng::parser::parseModel(source);

    REQUIRE(model != nullptr);
    REQUIRE(model->getObservables().size() == 1);
    CHECK(model->getObservables().front().getType() == "Species");
    CHECK(model->getObservables().front().getPatterns() == std::vector<std::string>{"R()==2"});

    auto malformed = source;
    const auto threshold = malformed.find("==2");
    REQUIRE(threshold != std::string::npos);
    malformed.replace(threshold, 3, "==two");
    CHECK_THROWS(bng::parser::parseModel(malformed));
}

TEST_CASE("BNGL unit annotations are preserved in the canonical AST") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin units
  timeunits second
  substanceUnits item
  volumeUnits litre
  unit per_s = second^-1
end units
begin parameters
  KD = 100 [nM]
  koff = 0.02 [per_s]
  kon = koff / KD
  Vcell = 1.0 [fL]
end parameters
begin compartments
  cyto 3 Vcell [fL]
end compartments
begin seed species
  A()@cyto 10 [molecule]
end seed species
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getParameters().contains("KD"));
    REQUIRE(model->getParameters().contains("koff"));
    REQUIRE(model->getParameters().contains("kon"));
    CHECK(model->getParameters().get("KD").hasUnit());
    CHECK(model->getParameters().get("KD").getUnitName() == "nM");
    CHECK(model->getParameters().get("koff").getUnitName() == "per_s");
    CHECK(model->getUnitDefaults().at("timeUnits") == "second");
    REQUIRE(model->getCompartments().size() == 1);
    CHECK(model->getCompartments().front().getUnitName() == "fL");
    REQUIRE(model->getSeedSpecies().size() == 1);
    CHECK(model->getSeedSpecies().front().getUnitName() == "molecule");
}

TEST_CASE("unit syntax does not reserve ordinary BNGL identifiers") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  s = 2 [s]
  M = 3 [M]
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    CHECK(model->getParameters().get("s").getValue() == 2.0);
    CHECK(model->getParameters().get("s").getUnitName() == "s");
    CHECK(model->getParameters().get("M").getUnitName() == "M");
}

TEST_CASE("legacy models remain unit-free without unit annotations") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  koff 0.02
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    CHECK_FALSE(model->getParameters().get("koff").hasUnit());
    CHECK(model->getParameters().get("koff").getValue() == 0.02);
}

TEST_CASE("BNG3 event extension accepts a versioned event block") {
    const auto source = R"BNGL(
begin bng3_events version 1
  event "reset_a"
    trigger: A > 1
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
    delay: 2
    priority: 10
    assignment: A = 0
  end event
  event "pulse_b"
    trigger: time >= 4
    initial_value: true
    persistent: false
    use_values_from_trigger_time: false
    assignment: A = 3
    assignment: B = A + 1
  end event
end bng3_events
)BNGL";

    const auto model = bng::parser::parseModel(source);
    REQUIRE(model != nullptr);
    REQUIRE(model->getEventFormatVersion().has_value());
    CHECK(*model->getEventFormatVersion() == 1);
    REQUIRE(model->getEvents().size() == 2);
    const auto& event = model->getEvents().front();
    CHECK(event.id == "reset_a");
    CHECK(event.trigger.toString() == "(A > 1)");
    CHECK_FALSE(event.initialValue);
    CHECK(event.persistent);
    CHECK(event.useValuesFromTriggerTime);
    REQUIRE(event.delay.has_value());
    CHECK(event.delay->toString() == "2");
    REQUIRE(event.priority.has_value());
    CHECK(event.priority->toString() == "10");
    REQUIRE(event.assignments.size() == 1);
    CHECK(event.assignments.front().target == "A");
    CHECK(event.assignments.front().value.toString() == "0");

    const auto& secondEvent = model->getEvents().at(1);
    CHECK(secondEvent.id == "pulse_b");
    CHECK(secondEvent.initialValue);
    CHECK_FALSE(secondEvent.persistent);
    CHECK_FALSE(secondEvent.useValuesFromTriggerTime);
    CHECK_FALSE(secondEvent.delay.has_value());
    CHECK_FALSE(secondEvent.priority.has_value());
    REQUIRE(secondEvent.assignments.size() == 2);
    CHECK(secondEvent.assignments.at(1).target == "B");
    CHECK(secondEvent.assignments.at(1).value.toString() == "(A + 1)");

    const bng::compile::Document document(*model);
    CHECK_FALSE(document.valid());
    CHECK(std::any_of(document.diagnostics().begin(), document.diagnostics().end(),
                      [](const auto& diagnostic) {
                          return diagnostic.code == bng::compile::DiagnosticCode::UnsupportedFeature &&
                                 diagnostic.category == bng::compile::ValidationCategory::BackendCapability &&
                                 diagnostic.message.find("event execution is not implemented") !=
                                     std::string::npos;
                      }));

    const auto serialized = bng::io::BnglWriter::write(*model);
    const auto reparsed = bng::parser::parseModel(serialized);
    REQUIRE(reparsed != nullptr);
    REQUIRE(reparsed->getEventFormatVersion().has_value());
    CHECK(*reparsed->getEventFormatVersion() == *model->getEventFormatVersion());
    REQUIRE(reparsed->getEvents().size() == model->getEvents().size());
    CHECK(reparsed->getEvents().at(0).trigger.toString() == event.trigger.toString());
    CHECK(reparsed->getEvents().at(1).assignments.at(1).value.toString() ==
          secondEvent.assignments.at(1).value.toString());
}

TEST_CASE("BNG3 event extension rejects unknown format versions") {
    const auto source = R"BNGL(
begin bng3_events version 2
end bng3_events
)BNGL";

    CHECK_THROWS_WITH(bng::parser::parseModel(source),
                      "Unsupported BNG3 event format version: 2");
}

TEST_CASE("BNG3 event extension rejects duplicate event ids") {
    const auto source = R"BNGL(
begin bng3_events version 1
  event "same"
    trigger: A > 0
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
  end event
  event "same"
    trigger: A > 1
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
  end event
end bng3_events
)BNGL";

    CHECK_THROWS_WITH(bng::parser::parseModel(source), "duplicate BNG3 event id 'same'");
}

TEST_CASE("BNG3 event keywords remain usable as legacy model identifiers") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  event = 1
  delay = event + 1
  bng3_events = delay
end parameters
begin molecule types
  trigger(delay)
end molecule types
)BNGL");

    REQUIRE(model != nullptr);
    CHECK(model->getParameters().get("event").getValue() == 1.0);
    CHECK(model->getParameters().get("delay").getValue() == 2.0);
    CHECK(model->getParameters().get("bng3_events").getValue() == 2.0);
    REQUIRE(model->getMoleculeTypes().size() == 1);
    CHECK(model->getMoleculeTypes().front().getName() == "trigger");
}

TEST_CASE("compiled unit metadata follows parameter dependencies") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  KD = 100 [nM]
  koff = 0.02 [s^-1]
  kon = koff / KD
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    const bng::compile::Document document(*model);
    REQUIRE(document.valid());
    const auto& parameters = document.model().parameters();
    REQUIRE(parameters.size() == 3);
    CHECK(parameters[0].unitName == "nM");
    REQUIRE(parameters[0].normalizedValue.has_value());
    CHECK(*parameters[0].normalizedValue == Catch::Approx(1e-4));
    CHECK(parameters[1].unitName == "s^-1");
    REQUIRE(parameters[1].normalizedValue.has_value());
    CHECK(*parameters[1].normalizedValue == Catch::Approx(0.02));
    REQUIRE(parameters[2].inferredUnit.has_value());
    CHECK(parameters[2].inferredUnit->dimension == bng::units::Dimension {-1, 3, -1});
    REQUIRE(parameters[2].normalizedValue.has_value());
    CHECK(*parameters[2].normalizedValue == Catch::Approx(200.0));
}

TEST_CASE("incompatible annotated arithmetic fails closed in the compiler") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  KD = 100 [nM]
  koff = 0.02 [s^-1]
  invalid = KD + koff
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    const bng::compile::Document document(*model);
    CHECK_FALSE(document.valid());
    CHECK(std::any_of(document.diagnostics().begin(), document.diagnostics().end(),
                      [](const auto& diagnostic) {
                          return diagnostic.category == bng::compile::ValidationCategory::Units &&
                                 diagnostic.message.find("cannot combine") != std::string::npos;
                      }));
}

TEST_CASE("strict unit mode rejects unsupported dynamic expressions") {
    const auto model = bng::parser::parseModel(R"BNGL(
setOption("units", "strict")
begin parameters
  KD = 100 [nM]
  k = sqrt(KD)
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    const bng::compile::Document document(*model);
    CHECK_FALSE(document.valid());
    CHECK(std::any_of(document.diagnostics().begin(), document.diagnostics().end(),
                      [](const auto& diagnostic) {
                          return diagnostic.category == bng::compile::ValidationCategory::Units &&
                                 diagnostic.message.find("complete unit expression") != std::string::npos;
                      }));
}

TEST_CASE("rule molecularity is checked against annotated rate dimensions") {
    const auto valid = bng::parser::parseModel(R"BNGL(
begin parameters
  kon = 1 [M^-1*s^-1]
end parameters
begin molecule types
  A(x)
  B(y)
  C(z)
end molecule types
begin reaction rules
  A(x) + B(y) -> C(z) kon
end reaction rules
)BNGL");
    REQUIRE(valid != nullptr);
    CHECK(bng::compile::Document(*valid).valid());
    CHECK(bng::compile::capabilitiesFor(*valid, bng::compile::BackendKind::Network)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);
    CHECK(bng::compile::capabilitiesFor(*valid, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::Unsupported);

    const auto invalid = bng::parser::parseModel(R"BNGL(
begin parameters
  kon = 1 [s^-1]
end parameters
begin molecule types
  A(x)
  B(y)
  C(z)
end molecule types
begin reaction rules
  A(x) + B(y) -> C(z) kon
end reaction rules
)BNGL");
    REQUIRE(invalid != nullptr);
    const bng::compile::Document document(*invalid);
    CHECK_FALSE(document.valid());
    CHECK(std::any_of(document.diagnostics().begin(), document.diagnostics().end(),
                      [](const auto& diagnostic) {
                          return diagnostic.category == bng::compile::ValidationCategory::Units &&
                                 diagnostic.message.find("molecularity") != std::string::npos;
                      }));
}

TEST_CASE("priority is preserved as molecule, molecule type, and parameter name") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  priority = 2
  rate = priority + 1
end parameters
begin molecule types
  priority(x)
end molecule types
begin seed species
  priority(x) 3
end seed species
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 1);
    CHECK(model->getMoleculeTypes().front().getName() == "priority");
    REQUIRE(model->getSeedSpecies().size() == 1);
    CHECK(model->getSeedSpecies().front().getPattern() == "priority(x)");
    CHECK(model->getParameters().get("priority").getValue() == 2.0);
    CHECK(model->getParameters().get("rate").getValue() == 3.0);
}

TEST_CASE("priority is retained as an observable name") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin molecule types
  A()
end molecule types
begin seed species
  A() 3
end seed species
begin observables
  Molecules priority A()
end observables
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getObservables().size() == 1);
    CHECK(model->getObservables().front().getName() == "priority");
    CHECK(model->getObservables().front().getType() == "Molecules");
}

TEST_CASE("priority observable references do not consume rule or event priority syntax") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  priority = 2
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1
end seed species
begin observables
  Molecules priority A()
end observables
begin reaction rules
  A() -> A() priority priority=5
  A() -> A() priority()
end reaction rules
begin bng3_events version 1
  event "uses_priority_identifier"
    trigger: time >= 1
    initial_value: false
    persistent: true
    use_values_from_trigger_time: true
    priority: priority + 1
    assignment: priority = 0
  end event
end bng3_events
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 2);
    const auto& modifiedRule = model->getReactionRules().at(0);
    REQUIRE(modifiedRule.getRates().size() == 1);
    CHECK(modifiedRule.getRates().front().kind() == bng::ast::ExpressionKind::Identifier);
    CHECK(modifiedRule.getRates().front().name() == "priority");
    CHECK(modifiedRule.getModifiers() == std::vector<std::string>{"priority=5"});

    const auto& observableRate = model->getReactionRules().at(1).getRates().front();
    CHECK(observableRate.kind() == bng::ast::ExpressionKind::ObservableRef);
    CHECK(observableRate.name() == "priority");

    REQUIRE(model->getEvents().size() == 1);
    const auto& event = model->getEvents().front();
    REQUIRE(event.priority.has_value());
    CHECK(event.priority->toString() == "(priority + 1)");
    REQUIRE(event.assignments.size() == 1);
    CHECK(event.assignments.front().target == "priority");
}

TEST_CASE("local-function tag at rule start needs no label") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  k 1.0
end parameters
begin molecule types
  A(x~0~P)
end molecule types
begin functions
  rate(a) = a
end functions
begin reaction rules
  %a:A(x~0)->A(x~P) k*rate(a)
end reaction rules
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 1);
    const auto& rule = model->getReactionRules().front();
    CHECK(rule.hasScopePrefix());
    REQUIRE(rule.getReactants().size() == 1);
    CHECK(rule.getReactants().front() == "%a:A(x~0)");
    REQUIRE(rule.getRates().size() == 1);
    CHECK(rule.getRates().front().toString() == "(k * rate(a))");
}

TEST_CASE("separator lines before the model are ignored") {
    for (const auto* separator : {"========================\n", "-------------------------\n"}) {
        const auto model = bng::parser::parseModel(
            std::string(separator) + "begin parameters\n  k 1.0\nend parameters\n");
        REQUIRE(model != nullptr);
        CHECK(model->getParameters().get("k").getValue() == 1.0);
    }
}

TEST_CASE("begin model without end model accepts trailing actions") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1.0
end parameters
generate_network({overwrite=>1})
)BNGL");

    REQUIRE(model != nullptr);
    CHECK(model->getParameters().get("k").getValue() == 1.0);
    REQUIRE(model->getActions().size() == 1);
    CHECK(model->getActions().front().name == "generate_network");
}

TEST_CASE("keywords work as function names and calls") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  t 10.0
  k 2.0
end parameters
begin functions
  t_start()=if(t<365,1,0)
end functions
begin molecule types
  A(x)
  B(x)
end molecule types
begin reaction rules
  A(x)->B(x) k*t_start()
end reaction rules
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getFunctions().size() == 1);
    CHECK(model->getFunctions().front().getName() == "t_start");
    CHECK(model->getFunctions().front().getExpression().toString() == "if((t < 365), 1, 0)");
    REQUIRE(model->getReactionRules().size() == 1);
    REQUIRE(model->getReactionRules().front().getRates().size() == 1);
    CHECK(model->getReactionRules().front().getRates().front().toString() == "(k * t_start())");
}

TEST_CASE("bare-decimal-point exponents parse as floats") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  a1 1.e-3
  a2 2.
end parameters
)BNGL");

    REQUIRE(model != nullptr);
    CHECK(model->getParameters().get("a1").getValue() == Catch::Approx(0.001));
    CHECK(model->getParameters().get("a2").getValue() == Catch::Approx(2.0));
}

TEST_CASE("line continuation allows a trailing comment") {
    const auto model = bng::parser::parseModel("begin parameters\nkf 1 \\ # /uM/s\n *2\nend parameters\n");

    REQUIRE(model != nullptr);
    CHECK(model->getParameters().get("kf").getValue() == Catch::Approx(2.0));
}

TEST_CASE("commented simulate continuation is ignored while live actions remain parsed") {
    const auto commented = bng::parser::parseModel(
        "#simulate({method=>\"nf\",\\\n"
        "          t_start=>0,t_end=>30,n_steps=>300})\n");
    REQUIRE(commented != nullptr);
    CHECK(commented->getActions().empty());

    const auto live = bng::parser::parseModel(
        "simulate({method=>\"ode\",\\\n"
        "          t_start=>0,t_end=>1,n_steps=>1})\n");
    REQUIRE(live != nullptr);
    REQUIRE(live->getActions().size() == 1);
    CHECK(live->getActions().front().name == "simulate");

    CHECK_THROWS(bng::parser::parseModel(
        "simulate({method=>\"ode\",\\\n"
        "          t_start=>0,t_end=>1,n_steps=>1\n"));

    CHECK_THROWS(bng::parser::parseModel(
        "#simulate({method=>\"nf\",\\\n"
        "          t_start=>0,t_end=>30,n_steps=>300})\n"
        "not_a_bngl_command\n"));

    for (const auto* commentedPrefix : {"#simulator", "#simulateX"}) {
        const std::string source = std::string(commentedPrefix) + "({method=>\"nf\",\\\n" +
                                   "          t_start=>0,t_end=>30,n_steps=>300})\n";
        CHECK_THROWS(bng::parser::parseModel(source));
    }
}

TEST_CASE("trailing annotation after a seed amount is ignored") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin molecule types
  A(x)
end molecule types
begin parameters
  NA 1.0
  V 2.0
end parameters
begin seed species
  A(x) 10*(NA*V) %(10, 30 50 or 100)*(NA*V)
end seed species
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getSeedSpecies().size() == 1);
    CHECK(model->getSeedSpecies().front().getPattern() == "A(x)");
    CHECK(model->getSeedSpecies().front().getAmount().toString() == "(10 * (NA * V))");
}

TEST_CASE("rule labels with keywords and quoted strings parse successfully") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin molecule types
  Actin(barbed,pointed)
end molecule types
begin parameters
  k 1.0
end parameters
begin reaction rules
  Barbed end elongation :\
  Actin(barbed,pointed) -> Actin(barbed,pointed) k
  Pointed end elongation :\
  Actin(barbed,pointed) -> Actin(barbed,pointed) k
  'Pointed end':\
  Actin(barbed,pointed) -> Actin(barbed,pointed) k
end reaction rules
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 3);
    CHECK(model->getReactionRules()[0].getLabel() == "Barbedendelongation:");
    CHECK(model->getReactionRules()[1].getLabel() == "Pointedendelongation:");
    CHECK(model->getReactionRules()[2].getLabel() == "'Pointed end':");
}

TEST_CASE("legacy simulate_ps action parses and maps to simulate_pla") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin molecule types
  A()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  A() -> 0 1.0
end reaction rules
simulate_ps({t_end=>10,n_steps=>100,max_prob=>0.05})
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getActions().size() == 1);
    CHECK(model->getActions().front().name == "simulate_pla");
    CHECK(model->getActions().front().arguments.at("t_end") == "10");
    CHECK(model->getActions().front().arguments.at("n_steps") == "100");
    CHECK(model->getActions().front().arguments.at("max_prob") == "0.05");
}

TEST_CASE("Model::merge detects conflicting sub-femto unit scale factors") {
    auto modelA = bng::parser::parseModel(R"BNGL(
begin units
  unit attoVol = 1e-18 * litre
end units
)BNGL");
    auto modelB = bng::parser::parseModel(R"BNGL(
begin units
  unit attoVol = 5e-18 * litre
end units
)BNGL");
    auto modelSame = bng::parser::parseModel(R"BNGL(
begin units
  unit attoVol = 1e-18 * litre
end units
)BNGL");
    REQUIRE(modelA != nullptr);
    REQUIRE(modelB != nullptr);
    REQUIRE(modelSame != nullptr);

    // 1e-18 vs 5e-18 differs by 5x; an absolute 1e-15 tolerance previously missed this.
    CHECK_THROWS_AS(modelA->merge(*modelB), std::runtime_error);
    // Identical sub-femto definitions must still merge cleanly.
    CHECK_NOTHROW(modelA->merge(*modelSame));
}

TEST_CASE("Reaction filter modifiers reject negative, zero, and trailing-junk indices") {
    const std::string baseSource = R"BNGL(
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  A() -> 0 1.0
end reaction rules
)BNGL";
    for (const std::string badMod : {
             "include_reactants(-1,B())",
             "include_reactants(0,B())",
             "include_reactants(1abc,B())",
             "include_reactants)junk(1,B",
         }) {
        const auto parsed = bng::parser::parseModel(baseSource);
        REQUIRE(parsed != nullptr);
        REQUIRE(parsed->getReactionRules().size() == 1);
        const auto& baseRule = parsed->getReactionRules()[0];
        bng::ast::ReactionRule badRule(
            baseRule.getRuleName(),
            baseRule.getLabel(),
            baseRule.getReactants(),
            baseRule.getProducts(),
            baseRule.getRates(),
            {badMod},
            baseRule.isBidirectional(),
            baseRule.getReactantPatterns(),
            baseRule.getProductPatterns());
        parsed->getReactionRules()[0] = std::move(badRule);

        const bng::compile::CompiledModel compiled(*parsed);
        CHECK_FALSE(compiled.valid());
        if (badMod.rfind("include_reactants(", 0) == 0) {
            CHECK_THROWS(bng::io::XmlWriter::write(*parsed));
        }

        // Verify ReactionRule::parseFilterModifiers did not install a filter at index 0
        // (for "1abc", std::stoul previously ignored trailing "abc" and installed index 0).
        bng::ast::SpeciesList speciesList;
        speciesList.add(bng::ast::Species(
            bng::ast::SpeciesGraph(parsed->getSeedSpecies()[0].getGraph()), 10.0, false));
        bng::ast::RxnList rxnList;
        auto state = parsed->getReactionRules()[0].createExecutionState();
        const auto generated =
            parsed->getReactionRules()[0].expandRule(speciesList, rxnList, 0, *state);
        CHECK(generated == 1);
    }
}

TEST_CASE("NetReader rejects negative BNG3AbsoluteFluxReactionIndices") {
    const auto tmpPath =
        std::filesystem::temp_directory_path() / "bng3_round14_neg_absflux.net";
    {
        std::ofstream out(tmpPath);
        out << "setOption(\"BNG3AbsoluteFluxReactionIndices\",\"-1\")\n"
            << "begin parameters\n  1 k 1.0\nend parameters\n"
            << "begin species\n  1 A() 10\nend species\n"
            << "begin reactions\n  1 1 0 k\nend reactions\n";
    }
    const auto result = bng::io::NetReader::parse(tmpPath);
    std::filesystem::remove(tmpPath);
    CHECK_FALSE(result.success);
}

TEST_CASE("BNGAstVisitor rejects negative synthetic option indices") {
    const std::string badSeedOpt = R"BNGL(
begin seed species
  A() 10
end seed species
setOption("__bng3_unit_seed:-1","item")
)BNGL";
    CHECK_THROWS_AS(bng::parser::parseModel(badSeedOpt), std::runtime_error);

    const std::string badObsMatchOnce = R"BNGL(
setOption("__bng3_matchonce_obs:0","-1")
begin molecule types
  A()
end molecule types
begin observables
  Molecules obsA A()
end observables
)BNGL";
    CHECK_THROWS_AS(bng::parser::parseModel(badObsMatchOnce), std::runtime_error);

    const std::string badRuleMatchOnce = R"BNGL(
setOption("__bng3_matchonce_rule:0","R-1")
begin molecule types
  A()
end molecule types
begin reaction rules
  A() -> 0 1.0
end reaction rules
)BNGL";
    CHECK_THROWS_AS(bng::parser::parseModel(badRuleMatchOnce), std::runtime_error);
}

TEST_CASE("RefineRule factorial computes iteratively and short-circuits overflow safely") {
    CHECK(bng::ast::factorial(-3) == 1.0);
    CHECK(bng::ast::factorial(0) == 1.0);
    CHECK(bng::ast::factorial(1) == 1.0);
    CHECK(bng::ast::factorial(5) == 120.0);
    CHECK(bng::ast::factorial(10) == 3628800.0);
    CHECK(std::isfinite(bng::ast::factorial(170)));
    CHECK(std::isinf(bng::ast::factorial(171)));
    CHECK(std::isinf(bng::ast::factorial(std::numeric_limits<int>::max())));
}

TEST_CASE("Issue 1121: keyword tokens parse as component names, state labels, and bond IDs") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  k 1.0
end parameters
begin molecule types
  EGFR(KD,Tyr~p~u,rtkf,ub~false~true)
  A(true~false~true,false~time~exp,if~sum~ode,species~end~2true)
end molecule types
begin seed species
  EGFR(KD,Tyr~u,rtkf,ub~false) 10
  A(true~false,false~time,if~sum,species~end) 20
end seed species
begin observables
  Molecules EGFR_ub EGFR(ub~true)
  Molecules A_kw A(true~false,false~exp,if~ode,species~2true)
end observables
begin reaction rules
  EGFR(ub~false) -> EGFR(ub~true) k
  A(true~false,false~time,if~sum,species~end) -> A(true~true,false~exp,if~ode,species~2true) k
end reaction rules
end model
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 2);
    const auto& egfr = model->getMoleculeTypes()[0];
    CHECK(egfr.getName() == "EGFR");
    REQUIRE(egfr.getComponents().size() == 4);
    CHECK(egfr.getComponents()[3].name == "ub");
    CHECK(egfr.getComponents()[3].allowedStates == std::vector<std::string>{"false", "true"});

    const auto& molA = model->getMoleculeTypes()[1];
    REQUIRE(molA.getComponents().size() == 4);
    CHECK(molA.getComponents()[0].name == "true");
    CHECK(molA.getComponents()[0].allowedStates == std::vector<std::string>{"false", "true"});
    CHECK(molA.getComponents()[1].name == "false");
    CHECK(molA.getComponents()[1].allowedStates == std::vector<std::string>{"time", "exp"});
    CHECK(molA.getComponents()[2].name == "if");
    CHECK(molA.getComponents()[2].allowedStates == std::vector<std::string>{"sum", "ode"});
    CHECK(molA.getComponents()[3].name == "species");
    CHECK(molA.getComponents()[3].allowedStates == std::vector<std::string>{"end", "2true"});
}

TEST_CASE("Issue 1121: double-colon compartment prefix and post-compartment constant marker parse in BNGL") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin model
begin compartments
  EC 3 100
  PM 2 10 EC
  CP 3 1 PM
end compartments
begin molecule types
  EGFR(KD,Tyr~p~u,rtkf,ub~false~true)
  RAFi(raf)
end molecule types
begin seed species
  @PM::EGFR(KD,Tyr~u,rtkf,ub~false) 5
  @CP::$RAFi(raf) 1
  $@CP::RAFi(raf) 2
end seed species
end model
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getSeedSpecies().size() == 3);
    CHECK(model->getSeedSpecies()[0].getCompartment() == "PM");
    CHECK_FALSE(model->getSeedSpecies()[0].isConstant());
    CHECK(model->getSeedSpecies()[1].getCompartment() == "CP");
    CHECK(model->getSeedSpecies()[1].isConstant());
    CHECK(model->getSeedSpecies()[2].getCompartment() == "CP");
    CHECK(model->getSeedSpecies()[2].isConstant());
}

TEST_CASE("action hashes allow repeated and trailing commas for Perl BNG2 parity") {
    const auto model = bng::parser::parseModel(R"BNGL(
begin model
begin molecule types
  A()
  B()
end molecule types
begin seed species
  A() 10
end seed species
begin reaction rules
  A() -> B() 1.0
end reaction rules
end model
begin actions
  generate_network({overwrite=>1,,max_stoich=>{A=>2,,B=>3,},})
  simulate({method=>"ode",t_start=>0,t_end=>10,n_steps=>5,,print_functions=>1,})
end actions
)BNGL");

    REQUIRE(model != nullptr);
    REQUIRE(model->getActions().size() == 2);
    CHECK(model->getActions()[0].name == "generate_network");
    CHECK(model->getActions()[0].arguments.at("overwrite") == "1");
    CHECK(model->getActions()[1].name == "simulate");
    CHECK(model->getActions()[1].arguments.at("n_steps") == "5");
    CHECK(model->getActions()[1].arguments.at("print_functions") == "1");
}

TEST_CASE("non-UTF-8 CP1252 comments and UTF-8 BOM parse cleanly") {
    std::string src = "\xEF\xBB\xBF"
        "# Legacy comment with CP1252 micro (\xB5M), en-dash (\x96), and smart quote (\x92)\n"
        "begin model\n"
        "begin parameters\n"
        "  k1 1.0 # 10 \xB5M^-1 s^-1\n"
        "end parameters\n"
        "begin molecule types\n"
        "  A()\n"
        "end molecule types\n"
        "begin seed species\n"
        "  A() 10\n"
        "end seed species\n"
        "begin reaction rules\n"
        "  A() -> 0 k1\n"
        "end reaction rules\n"
        "end model\n";

    const auto model = bng::parser::parseModel(src);
    REQUIRE(model != nullptr);
    REQUIRE(model->getParameters().contains("k1"));
    REQUIRE(model->getReactionRules().size() == 1);
    const auto* k1Comment = model->findParameterComment("k1");
    REQUIRE(k1Comment != nullptr);
    CHECK(*k1Comment == "# 10 \xC2\xB5M^-1 s^-1");
}

TEST_CASE("bidirectional reaction rules reject whitespace-separated rate laws without comma") {
    CHECK_THROWS(bng::parser::parseModel(R"BNGL(
begin model
begin parameters
  kon 100
  koff 10000
end parameters
begin molecule types
  a()
  o()
  oaa()
end molecule types
begin seed species
  a() 80
  o() 1
  oaa() 0
end seed species
begin reaction rules
  o() + a() + a() <-> oaa() kon koff
end reaction rules
end model
)BNGL"));
}

TEST_CASE("keyword identifier normalization matches BNGLexer vocabulary") {
    const auto isIdent = [](std::string_view s) {
        if (s.empty()) return false;
        const auto isStart = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        };
        const auto isCont = [&](char c) {
            return isStart(c) || (c >= '0' && c <= '9');
        };
        if (!isStart(s[0])) return false;
        for (std::size_t i = 1; i < s.size(); ++i) {
            if (!isCont(s[i])) return false;
        }
        return true;
    };

    const auto lexesAsPlainString = [](const std::string& ident) {
        antlr4::ANTLRInputStream input(ident);
        BNGLexer lexer(&input);
        lexer.removeErrorListeners();
        auto tok = lexer.nextToken();
        if (!tok || tok->getType() != BNGLexer::STRING) return false;
        auto eofTok = lexer.nextToken();
        return eofTok && eofTok->getType() == antlr4::Token::EOF;
    };

    antlr4::ANTLRInputStream dummyInput("");
    BNGLexer vocabLexer(&dummyInput);
    const auto& vocab = vocabLexer.getVocabulary();
    std::vector<std::string> candidates = {
        "molecule", "Molecule", "molecules", "Molecules",
        "species", "Species", "reaction", "reactions",
        "generate_network", "max_agg",
        "A", "B", "EGFR", "k_on", "Model", "Begin", "End", "Time", "Max", "Min",
        "_foo", "_pi", "_e", "S1", "X0",
    };
    const std::size_t maxType = vocab.getMaxTokenType();
    for (std::size_t t = 1; t <= maxType; ++t) {
        const std::string_view lit = vocab.getLiteralName(t);
        if (lit.size() >= 3 && lit.front() == '\'' && lit.back() == '\'') {
            const std::string_view unquoted = lit.substr(1, lit.size() - 2);
            if (isIdent(unquoted)) {
                candidates.emplace_back(unquoted);
            }
        }
    }

    for (const auto& ident : candidates) {
        const std::string normalized = bng::parser::normalizeSpeciesPatternForParser(ident + "()");
        const bool expectedPlain = lexesAsPlainString(ident);
        const bool actualPlain = (normalized == ident + "()");
        INFO("ident=" << ident << " normalized=" << normalized);
        CHECK(actualPlain == expectedPlain);
    }
}
