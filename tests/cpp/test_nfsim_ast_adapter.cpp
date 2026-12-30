#include <cmath>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "NFinput_fromAst.hh"
#include "NFinput_fromCompiled.hh"
#include "NFinput.hh"
#include "NFcore.hh"
#include "NFcore/energyPattern.hh"
#include "NFcore/reactionSelector/reactionSelector.hh"
#include "NFreactions/reactions/reaction.hh"
#include "compartment.hh"
#include "compile/CompiledModel.hpp"
#include "NFfunction/NFfunction.hh"
#include "ast/Function.hpp"
#include "ast/Model.hpp"
#include "ast/MoleculeType.hpp"
#include "ast/Observable.hpp"
#include "ast/Parameter.hpp"
#include "ast/SeedSpecies.hpp"
#include "compile/Capabilities.hpp"
#include "PatternGraphBuilder.hpp"
#include "BNGLexer.h"
#include "BNGParser.h"
#include <antlr4-runtime.h>
#include "io/XmlWriter.hpp"
#include "io/BnglWriter.hpp"
#include "parser/ParseBngl.hpp"

namespace {

BNGcore::PatternGraph parseSpeciesGraph(const std::string& text, bng::ast::Model& model) {
    antlr4::ANTLRInputStream input(text);
    BNGLexer lexer(&input);
    antlr4::CommonTokenStream tokens(&lexer);
    BNGParser parser(&tokens);
    auto* species = parser.species_def();
    REQUIRE(parser.getNumberOfSyntaxErrors() == 0);
    return bng::parser::buildPatternGraph(species, model, false);
}

} // namespace

TEST_CASE("NFsim compact reaction membership IDs stay sorted and unique") {
    // Source-derived from NFsim ad4b56a: reaction membership is commonly
    // empty or contains one mapping, so the compact representation must retain
    // ordered set semantics without duplicate IDs.
    NFcore::MappingIdSet mappingIds;
    CHECK(mappingIds.empty());
    CHECK(mappingIds.insert(9).second);
    CHECK(mappingIds.insert(3).second);
    CHECK_FALSE(mappingIds.insert(9).second);
    REQUIRE(mappingIds.size() == 2);
    auto mappingIdsIt = mappingIds.begin();
    CHECK(*mappingIdsIt == 3);
    ++mappingIdsIt;
    CHECK(*mappingIdsIt == 9);
    CHECK(mappingIds.erase(3) == 1);
    CHECK(mappingIds.erase(3) == 0);
    REQUIRE(mappingIds.size() == 1);
    CHECK(*mappingIds.begin() == 9);
    mappingIds.clear();
    CHECK(mappingIds.empty());

    NFcore::MappingIdSet overflowIds;
    for (int id : {7, 3, 11, 1, 9})
        CHECK(overflowIds.insert(id).second);
    CHECK_FALSE(overflowIds.insert(7).second);
    REQUIRE(overflowIds.size() == 5);
    std::vector<int> observed;
    for (auto it = overflowIds.begin(); it != overflowIds.end(); ++it)
        observed.push_back(*it);
    CHECK(observed == std::vector<int> {1, 3, 7, 9, 11});

    NFcore::MappingIdSet copiedIds(overflowIds);
    NFcore::MappingIdSet assignedIds;
    assignedIds = overflowIds;
    CHECK(copiedIds.size() == overflowIds.size());
    CHECK(assignedIds.size() == overflowIds.size());
    CHECK(copiedIds.erase(1) == 1);
    CHECK(copiedIds.erase(7) == 1);
    CHECK(copiedIds.erase(11) == 1);
    CHECK(copiedIds.erase(11) == 0);
    observed.clear();
    for (auto it = copiedIds.begin(); it != copiedIds.end(); ++it)
        observed.push_back(*it);
    CHECK(observed == std::vector<int> {3, 9});
    CHECK(assignedIds.size() == 5);
}

TEST_CASE("BNGL parser preserves inline and file TFUN metadata") {
    const auto linear = bng::parser::parseExpression(
        "TFUN([0, 1, 2], [0, 10, 20], time)");
    REQUIRE(linear.kind() == bng::ast::ExpressionKind::TableFunction);
    CHECK(linear.tableXValues() == std::vector<double> {0.0, 1.0, 2.0});
    CHECK(linear.tableYValues() == std::vector<double> {0.0, 10.0, 20.0});
    CHECK(linear.tableMethod() == "linear");
    CHECK(linear.evaluate([](const std::string&) { return 0.0; }, 0.5) ==
          Catch::Approx(5.0));

    const auto step = bng::parser::parseExpression(
        "tfun([0, 1, 2], [0, 10, 20], time, method=>\"step\")");
    REQUIRE(step.kind() == bng::ast::ExpressionKind::TableFunction);
    CHECK(step.tableMethod() == "step");
    CHECK(step.evaluate([](const std::string&) { return 0.0; }, 1.5) ==
          Catch::Approx(10.0));

    const auto file = bng::parser::parseExpression(
        "tfun('data file.tfun', time)");
    REQUIRE(file.kind() == bng::ast::ExpressionKind::TableFunction);
    CHECK(file.tableFilePath() == "data file.tfun");
    CHECK(file.tableFileKey() == "file_hex_646174612066696c652e7466756e");

    const auto product = bng::parser::parseExpression(
        R"BNG(FunctionProduct("left(x)", "right(y)"))BNG");
    REQUIRE(product.kind() == bng::ast::ExpressionKind::Function);
    REQUIRE(product.name() == "functionproduct");
    REQUIRE(product.args().size() == 2);
    CHECK(product.args()[0].kind() == bng::ast::ExpressionKind::ObservableRef);
    CHECK(product.args()[0].name() == "left");
    CHECK(product.args()[0].args().size() == 1);
    CHECK(product.args()[0].args()[0].name() == "x");
    CHECK(product.args()[1].kind() == bng::ast::ExpressionKind::ObservableRef);
    CHECK(product.args()[1].name() == "right");
    CHECK(product.args()[1].args().size() == 1);
    CHECK(product.args()[1].args()[0].name() == "y");
}

TEST_CASE("BNGL parser accepts singular molecule type blocks") {
    auto model = bng::parser::parseModel(R"(
begin molecule type
    A(site~0~1)
end molecule type
begin seed species
    A(site~0) 1
end seed species
)");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 1);
    CHECK(model->getMoleculeTypes().front().getName() == "A");
    REQUIRE(model->getSeedSpecies().size() == 1);
}

TEST_CASE("BNGL infers numeric molecule states from all patterns") {
    // Native BNG2/NFsim accepts models without a molecule-types block and
    // derives the complete integer range from every later pattern.  This is
    // distilled from nfsim/test/testSuite/t_dor2.bngl: the seed introduces
    // m~1, while observables and rules reference m~0, m~2, and m~3.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1
end parameters
begin seed species
    A(m~1) 1
end seed species
begin observables
    Molecules A0 A(m~0)
    Molecules A2 A(m~2)
    Molecules A3 A(m~3)
end observables
begin reaction rules
    A(m~1) -> A(m~3) k
end reaction rules
)");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 1);
    REQUIRE(model->getMoleculeTypes().front().getComponents().size() == 1);
    CHECK(model->getMoleculeTypes().front().getComponents().front().allowedStates ==
          std::vector<std::string> {"1", "0", "2", "3"});

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* moleculeType = system->getMoleculeTypeByName("A");
    REQUIRE(moleculeType != nullptr);
    CHECK(moleculeType->isIntegerComponent(0));
    CHECK(moleculeType->getStateValueFromName(0, "0") == 0);
    CHECK(moleculeType->getStateValueFromName(0, "3") == 3);
    delete system;
}

TEST_CASE("BNGL inferred integer states ignore wildcard and transition sentinels") {
    // Source-derived from nfsim/test/AN_chemotaxis/an2.bngl: an inferred
    // integer component is matched with m~?, then advanced with m~PLUS or
    // m~MINUS.  NFinput::initMoleculeTypes treats those three tokens as
    // pattern/transition syntax, not as string-valued molecule states.
    auto model = bng::parser::parseModel(R"(
begin seed species
    A(m~3) 1
end seed species
begin observables
    Molecules A0 A(m~0)
    Molecules A8 A(m~8)
end observables
begin reaction rules
    A(m~?) -> A(m~PLUS) 1
end reaction rules
)");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 1);
    REQUIRE(model->getMoleculeTypes().front().getComponents().size() == 1);
    const auto& component = model->getMoleculeTypes().front().getComponents().front();
    CHECK(component.allowedStates ==
          std::vector<std::string> {"3", "0", "8", "?", "PLUS"});

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* moleculeType = system->getMoleculeTypeByName("A");
    REQUIRE(moleculeType != nullptr);
    CHECK(moleculeType->isIntegerComponent(0));
    CHECK(moleculeType->getPossibleCompStates().at(0) ==
          std::vector<std::string> {"0", "1", "2", "3", "4", "5", "6", "7", "8"});
    CHECK(moleculeType->getStateValueFromName(0, "3") == 3);
    CHECK(moleculeType->getStateValueFromName(0, "8") == 8);
    delete system;

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<AllowedState id=\"?\"/>") == std::string::npos);

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    auto* xmlMoleculeType = xmlSystem->getMoleculeTypeByName("A");
    REQUIRE(xmlMoleculeType != nullptr);
    CHECK(xmlMoleculeType->isIntegerComponent(0));
    CHECK(xmlMoleculeType->getPossibleCompStates().at(0) ==
          std::vector<std::string> {"0", "1", "2", "3", "4", "5", "6", "7", "8"});
    delete xmlSystem;
}

TEST_CASE("BNGL inferred type ordering matches BNG2 canonical registration") {
    // Source-derived from BNG2 MoleculeTypesList.pm::toXML/writeBNGL and
    // SpeciesGraph.pm::labelQuasi: inferred molecule types are registered and
    // serialized by lexical molecule name, while their component definitions
    // follow the canonical component order rather than source spelling order.
    auto model = bng::parser::parseModel(R"(
begin seed species
    Z(b,a) 1
    A(y,x) 1
end seed species
)");

    REQUIRE(model != nullptr);
    REQUIRE(model->getMoleculeTypes().size() == 2);

    const auto xml = bng::io::XmlWriter::write(*model);
    const auto aType = xml.find("<MoleculeType id=\"A\">");
    const auto zType = xml.find("<MoleculeType id=\"Z\">");
    REQUIRE(aType != std::string::npos);
    REQUIRE(zType != std::string::npos);
    CHECK(aType < zType);
    CHECK(xml.find("<ComponentType id=\"x\"", aType) <
          xml.find("<ComponentType id=\"y\"", aType));
    CHECK(xml.find("<ComponentType id=\"a\"", zType) <
          xml.find("<ComponentType id=\"b\"", zType));

    const auto bngl = bng::io::BnglWriter::write(*model);
    const auto aBngl = bngl.find("  A(x,y)");
    const auto zBngl = bngl.find("  Z(a,b)");
    REQUIRE(aBngl != std::string::npos);
    REQUIRE(zBngl != std::string::npos);
    CHECK(aBngl < zBngl);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getNumOfMoleculeTypes() == 2);
    CHECK(system->getMoleculeType(0)->getName() == "A");
    CHECK(system->getMoleculeType(1)->getName() == "Z");
    CHECK(system->getMoleculeTypeByName("A")->getComponentName(0) == "x");
    CHECK(system->getMoleculeTypeByName("A")->getComponentName(1) == "y");
    CHECK(system->getMoleculeTypeByName("Z")->getComponentName(0) == "a");
    CHECK(system->getMoleculeTypeByName("Z")->getComponentName(1) == "b");
    delete system;
}

TEST_CASE("BNGL parser keeps the historical NFsim t4 gap explicit") {
    // Source-derived from nfsim/test/testSuite/t4.bngl.  The historical
    // preliminary fixture uses an observable state counter (sum(m)), dollar
    // molecule tags ($1), and tagged local-function calls.  These remain
    // outside BNG3's supported direct-parser contract until an active oracle,
    // canonical-AST representation, and runtime semantics are established.
    const auto source = R"(
begin parameters
    kr 7
    kb 20
    ReceptorDimerCount 4000
end parameters
begin seed species
    ReceptorDimer(m~3) ReceptorDimerCount
end seed species
begin observables
    Molecules R0 ReceptorDimer(m~0)
    Molecules MethSum ReceptorDimer(sum(m))
end observables
begin functions
    openSites($1) = kr*(8-MethSum($1))
    closedSites($1) = kb*MethSum($1)
end functions
begin reaction rules
    ReceptorDimer$1(m~^[8]) -> ReceptorDimer$1(m~++) openSites($1)
    ReceptorDimer$1(m~^[0]) -> ReceptorDimer$1(m~--) closedSites($1)
end reaction rules
)";

    REQUIRE_THROWS_WITH(bng::parser::parseModel(source),
                        "Cannot build model from source with syntax errors");
}

TEST_CASE("BNGL parser keeps the historical NFsim t5 gap explicit") {
    // Source-derived from nfsim/test/testSuite/t5.bngl.  The second legacy
    // fixture adds multi-argument local functions and mixed whole-species /
    // molecule scope ($1 and $2); this is not silently accepted as a partial
    // direct-NFsim implementation.
    const auto source = R"(
begin parameters
    kr 7
    ReceptorDimerCount 4000
end parameters
begin seed species
    Receptor(m~2,rec!1).Receptor(m~2,rec!1) ReceptorDimerCount
end seed species
begin observables
    Molecules MethSum Receptor(sum(m))
    Molecules Rtot Receptor()
end observables
begin functions
    methRate($1,$2) = kr*(4-MethSum($2))*(1-(MethSum($1)/Rtot($1)))
end functions
begin reaction rules
    $1::Receptor(rec!1).Receptor$2(m~^[4],rec!1) -> $1::Receptor(rec!1).Receptor$2(m~++,rec!1) methRate($1,$2)
end reaction rules
)";

    REQUIRE_THROWS_WITH(bng::parser::parseModel(source),
                        "Cannot build model from source with syntax errors");
}

TEST_CASE("XML writer preserves the first explicit bond") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 1
end seed species
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<ListOfBonds>") != std::string::npos);
    CHECK(xml.find("site1=") != std::string::npos);
    CHECK(xml.find("site2=") != std::string::npos);
}

TEST_CASE("NFsim XML bridge preserves energy patterns") {
    // Source-derived from BNG2 BNGOutput.pm::writeXML and
    // EnergyPattern.pm::toXML: energy patterns must retain the canonical
    // pattern string plus the nested molecule/component/bond graph consumed
    // by NFsim's XML energy parser.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gbind 1.0
    Gfree 0.0
    RT 1.0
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
    B(a!1).A(b!1) Gbind
    A(b) Gfree
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    REQUIRE(model->getEnergyPatterns().size() == 2);
    const auto& energyPattern = model->getEnergyPatterns().front();
    CHECK(energyPattern.getGraph().toString() == "A(b!1).B(a!1)");

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<ListOfEnergyPatterns>") != std::string::npos);
    CHECK(xml.find(
              "<EnergyPattern id=\"EP1\" pattern=\"A(b!1).B(a!1)\" expression=\"Gbind\">") !=
          std::string::npos);
    CHECK(xml.find("<Pattern id=\"EP1_P1\">") != std::string::npos);
    CHECK(xml.find("<Molecule id=\"EP1_P1_M1\" name=\"A\">") !=
          std::string::npos);
    CHECK(xml.find("<Component id=\"EP1_P1_M1_C1\" name=\"b\" numberOfBonds=\"1\"/>") !=
          std::string::npos);
    CHECK(xml.find("<Bond id=\"EP1_P1_B1\" site1=\"EP1_P1_M1_C1\" site2=\"EP1_P1_M2_C1\"/>") !=
          std::string::npos);
    CHECK(xml.find(
              "<EnergyPattern id=\"EP2\" pattern=\"A(b)\" expression=\"Gfree\">") !=
          std::string::npos);
    CHECK(xml.find("<Component id=\"EP2_P1_M1_C1\" name=\"b\" numberOfBonds=\"0\"/>") !=
          std::string::npos);

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-energy-pattern-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromXML(
        xmlPath.string(), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    CHECK(system->getEnergyFunction()->getNumPatterns() == 2);
    CHECK(system->getAllReactions().size() == 2);
    delete system;

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
}

TEST_CASE("NFsim XML bridge expands Arrhenius state changes") {
    // Source-derived from BNG2 RxnRule.pm::toXML: a reversible Arrhenius
    // state-change rule is emitted once because the same rate law supplies
    // both directions.  NFsim must then use the EnergyFunction expansion
    // rather than silently dropping the rule.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gup 1.0
    Gdn 0.0
    RT 1.0
end parameters
begin molecule types
    M(sp~up~dn)
end molecule types
begin seed species
    M(sp~dn) 1
end seed species
begin energy patterns
    M(sp~up) Gup
    M(sp~dn) Gdn
end energy patterns
begin reaction rules
    M(sp~dn) <-> M(sp~up) Arrhenius(phi,Ea)
    M(sp~up) -> M(sp~dn) 0.25
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<EnergyPattern id=\"EP1\" pattern=\"M(sp~up)\" expression=\"Gup\">") !=
          std::string::npos);
    CHECK(xml.find("energyIncludeReverse=\"1\"") != std::string::npos);
    CHECK(xml.find("<StateChange site=\"RR1_RP1_M1_C1\" finalState=\"up\"/>") !=
          std::string::npos);

    int directTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getEnergyFunction() != nullptr);
    CHECK(direct->getAllReactions().size() == 3);
    delete direct;

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-energy-state-change-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int xmlTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromXML(
        xmlPath.string(), false, 100, false, xmlTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getEnergyFunction() != nullptr);
    CHECK(xmlSystem->getEnergyFunction()->getNumPatterns() == 2);
    CHECK(xmlSystem->getAllReactions().size() == 3);
    delete xmlSystem;

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
}

TEST_CASE("NFsim XML bridge preserves one-way Arrhenius direction") {
    // Source-derived from BNG2's one-way reaction contract: a one-way
    // Arrhenius state change must not acquire an implicit reverse reaction.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.25
    Ea 0.0
    Gup 1.0
    Gdn 0.0
    RT 1.0
end parameters
begin molecule types
    M(sp~up~dn)
end molecule types
begin seed species
    M(sp~dn) 1
end seed species
begin energy patterns
    M(sp~up) Gup
    M(sp~dn) Gdn
end energy patterns
begin reaction rules
    M(sp~dn) -> M(sp~up) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("energyIncludeReverse=\"0\"") != std::string::npos);

    int directTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getEnergyFunction() != nullptr);
    CHECK(direct->getAllReactions().size() == 1);
    delete direct;

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-one-way-energy-state-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int xmlTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromXML(
        xmlPath.string(), false, 100, false, xmlTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getEnergyFunction() != nullptr);
    CHECK(xmlSystem->getEnergyFunction()->getNumPatterns() == 2);
    CHECK(xmlSystem->getAllReactions().size() == 1);
    delete xmlSystem;

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
}

TEST_CASE("XML writer canonicalizes seed species like BNG2") {
    // BNG2 parses and quasi-canonicalizes seed SpeciesGraphs before writeXML.
    // The graph serializer sorts molecules/components and renumbers bonds;
    // emitting the raw seed text changes NFsim mapping order for asymmetric
    // complexes and can change seeded trajectories.
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(b,a)
    B(x)
end molecule types
begin seed species
    A(b!1,a).B(x!1) 1
end seed species
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find(
              "name=\"A(a,b!1).B(x!1)\"") != std::string::npos);
    CHECK(xml.find(
              "<Component id=\"S1_M1_C1\" name=\"a\"") != std::string::npos);
    CHECK(xml.find(
              "<Component id=\"S1_M1_C2\" name=\"b\" numberOfBonds=\"1\"/>") !=
          std::string::npos);
}

TEST_CASE("NFsim AST adapter canonicalizes seed molecule order like BNG2") {
    // Source-derived from BNG2 SpeciesGraph.pm::labelQuasi/cmp_molecule:
    // seed molecules with the same type are ordered by their sorted
    // components, with a more-bound component preceding a free component.
    // This order is observable to NFsim's seeded mapping selectors.
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(a,b)
    B(x,y)
end molecule types
begin seed species
    A(a,b!1).B(x!1,y).A(a!2,b).B(x!2,y) 1
end seed species
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    auto* directA = direct->getMoleculeTypeByName("A");
    REQUIRE(directA != nullptr);
    REQUIRE(directA->getMoleculeCount() == 2);
    const auto directAIndex = directA->getCompIndexFromName("a");
    const auto directBIndex = directA->getCompIndexFromName("b");
    CHECK(directA->getMolecule(0)->isBindingSiteBonded(directAIndex));
    CHECK_FALSE(directA->getMolecule(0)->isBindingSiteBonded(directBIndex));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xml != nullptr);
    auto* xmlA = xml->getMoleculeTypeByName("A");
    REQUIRE(xmlA != nullptr);
    REQUIRE(xmlA->getMoleculeCount() == 2);
    const auto xmlAIndex = xmlA->getCompIndexFromName("a");
    const auto xmlBIndex = xmlA->getCompIndexFromName("b");
    CHECK(xmlA->getMolecule(0)->isBindingSiteBonded(xmlAIndex));
    CHECK_FALSE(xmlA->getMolecule(0)->isBindingSiteBonded(xmlBIndex));
    delete xml;
}

TEST_CASE("NFsim AST adapter allocates repeated seed molecules like XML") {
    // Source-derived from NFinput::initStartSpecies: XML creates all copies
    // of each molecule position before moving to the next position.  This is
    // observable when one seed species contains repeated molecules of one type.
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(b)
end molecule types
begin seed species
    A(b!1).A(b!1) 3
end seed species
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    auto* directA = direct->getMoleculeTypeByName("A");
    REQUIRE(directA != nullptr);
    REQUIRE(directA->getMoleculeCount() == 6);

    suggestedTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xml != nullptr);
    auto* xmlA = xml->getMoleculeTypeByName("A");
    REQUIRE(xmlA != nullptr);
    REQUIRE(xmlA->getMoleculeCount() == 6);

    const std::vector<int> expectedPartners {3, 4, 5, 0, 1, 2};
    for (int moleculeIndex = 0; moleculeIndex < 6; ++moleculeIndex) {
        CHECK(directA->getMolecule(moleculeIndex)->getBondedMolecule(0)->getMolListId() ==
              expectedPartners[moleculeIndex]);
        CHECK(xmlA->getMolecule(moleculeIndex)->getBondedMolecule(0)->getMolListId() ==
              expectedPartners[moleculeIndex]);
    }

    delete direct;
    delete xml;
}

TEST_CASE("NFsim AST adapter maps an inline time-backed TFUN directly") {
    auto model = bng::parser::parseModel(R"(
begin parameters
end parameters
begin molecule types
    X()
end molecule types
begin seed species
    X() 0
end seed species
begin observables
    Molecules X_total X()
end observables
begin functions
    rate() = tfun([0, 1, 2], [0, 10, 20], time)
end functions
begin reaction rules
    0 -> X() rate
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* function = system->getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    CHECK(function->fileFunc);
    CHECK(function->getCtrType() == "System");
    system->prepareForSimulation();
    function->fileUpdate(1.5);
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(15.0));
    delete system;
}

TEST_CASE("NFsim AST adapter resolves file-backed TFUN beside the BNGL source") {
    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tablePath = std::filesystem::temp_directory_path() /
                           ("bng3-direct-tfun-" + std::to_string(token) + ".dat");
    std::ofstream tableFile(tablePath);
    REQUIRE(tableFile.good());
    tableFile << "0 1\n"
              << "1 2\n"
              << "2 4\n";
    tableFile.close();

    auto model = bng::parser::parseModel(
        "begin molecule types\n"
        "    X()\n"
        "end molecule types\n"
        "begin seed species\n"
        "    X() 0\n"
        "end seed species\n"
        "begin observables\n"
        "    Molecules X_total X()\n"
        "end observables\n"
        "begin functions\n"
        "    rate() = tfun('" + tablePath.filename().string() + "', time)\n"
        "end functions\n"
        "begin reaction rules\n"
        "    0 -> X() rate\n"
        "end reaction rules\n");

    const auto sourcePath = tablePath.parent_path() / "model.bngl";
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit, sourcePath);
    REQUIRE(system != nullptr);
    REQUIRE(system->getHasTimeDependentFunctions());
    auto* function = system->getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    CHECK(function->fileFunc);
    CHECK(function->getCtrType() == "System");
    system->prepareForSimulation();
    function->fileUpdate(1.5);
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(3.0));
    delete system;

    std::error_code error;
    std::filesystem::remove(tablePath, error);
}

TEST_CASE("NFsim XML bridge preserves inline TFUN metadata") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    X()
end molecule types
begin seed species
    X() 0
end seed species
begin observables
    Molecules X_total X()
end observables
begin functions
    rate() = tfun([0, 1, 2], [0, 10, 20], time, method=>"step")
end functions
begin reaction rules
    0 -> X() rate
end reaction rules
)");

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"TFUN\"") != std::string::npos);
    CHECK(xml.find("mode=\"inline\"") != std::string::npos);
    CHECK(xml.find("method=\"step\"") != std::string::npos);
    CHECK(xml.find("<Expression>__TFUN_VAL__</Expression>") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* function = system->getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    system->prepareForSimulation();
    function->fileUpdate(1.5);
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(10.0));
    delete system;
}

TEST_CASE("NFsim AST adapter preserves molecule-type state and symmetry metadata") {
    bng::ast::Model model;
    model.addMoleculeType(bng::ast::MoleculeType(
        "A", {{"site", {"u", "p"}}, {"site", {"0", "2"}}}));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, int> allowedStates;
    REQUIRE(NFinput::addMoleculeTypesFromAst(model, &system, allowedStates, false));
    REQUIRE(system.getNumOfMoleculeTypes() == 1);

    auto* moleculeType = system.getMoleculeType(0);
    REQUIRE(moleculeType->getNumOfComponents() == 2);
    CHECK(moleculeType->getComponentName(0) == "site1");
    CHECK(moleculeType->getComponentName(1) == "site2");
    CHECK(moleculeType->getNumOfEquivalencyClasses() == 1);
    const auto possibleStates = moleculeType->getPossibleCompStates();
    CHECK(possibleStates.at(1).size() == 3);
    CHECK(moleculeType->isIntegerComponent(1));
    CHECK(allowedStates.at("A_site1_u") == 0);
    CHECK(allowedStates.at("A_site1_p") == 1);
    CHECK(allowedStates.at("A_site2_0") == 0);
    CHECK(allowedStates.at("A_site2_1") == 1);
    CHECK(allowedStates.at("A_site2_2") == 2);
}

TEST_CASE("NFsim AST adapter applies the concentration conversion option") {
    bng::ast::Model model;
    model.setOption("NumberPerQuantityUnit", "6.022e23");

    NFcore::System system("adapter", false, 100);
    REQUIRE(NFinput::addOptionsFromAst(model, &system, false));
    CHECK(system.getNumberPerQuantityUnit() == Catch::Approx(6.022e23));
    CHECK(bng::io::XmlWriter::write(model).find(
              "NumberPerQuantityUnit=\"6.022e23\"") != std::string::npos);
}

TEST_CASE("NFsim AST adapter rejects malformed concentration conversion options") {
    bng::ast::Model model;
    model.setOption("NumberPerQuantityUnit", "not-a-number");

    NFcore::System system("adapter", false, 100);
    CHECK_FALSE(NFinput::addOptionsFromAst(model, &system, false));
}

TEST_CASE("NFsim AST adapter installs compartment parents in a second pass") {
    bng::ast::Model model;
    model.addCompartment(bng::ast::Compartment("membrane", 1.0, 2, "cytosol"));
    model.addCompartment(bng::ast::Compartment("cytosol", 10.0, 3));

    NFcore::System system("adapter", false, 100);
    REQUIRE(NFinput::addCompartmentsFromAst(model, &system, false));
    REQUIRE(system.getNumCompartments() == 2);
    REQUIRE(system.getCompartment("membrane") != nullptr);
    REQUIRE(system.getCompartment("cytosol") != nullptr);
    CHECK(system.getCompartment("membrane")->getParent()->getId() == "cytosol");
    CHECK(system.getDefaultCompartment() == nullptr);
}

TEST_CASE("NFsim AST adapter rejects population molecule types with components") {
    bng::ast::Model model;
    model.addMoleculeType(
        bng::ast::MoleculeType("population", {{"site", {}}}, true));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, int> allowedStates;
    CHECK_FALSE(NFinput::addMoleculeTypesFromAst(model, &system, allowedStates, false));
}

TEST_CASE("NFsim AST adapter rejects population maps before runtime construction") {
    bng::ast::Model model;
    model.addPopulationMap({"pm", "A()", "lumped", {}});
    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        model, false, 100, false, traversalLimit, {});
    CHECK(system == nullptr);
    delete system;
}

TEST_CASE("NFsim AST adapter rejects a site with multiple explicit bonds") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
 A(b)
 B(a)
 C(a)
end molecule types
begin seed species
 A(b!1!2).B(a!1).C(a!2) 1
end seed species
begin reaction rules
 keep: A(b!1!2).B(a!1).C(a!2) -> A(b!1!2).B(a!1).C(a!2) 1
end reaction rules
)BNG");
    REQUIRE(model);
    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit, {});
    CHECK(system == nullptr);
    delete system;
}

TEST_CASE("NFsim AST adapter maps parameter-backed global functions") {
    bng::ast::Model model;
    model.addParameter(bng::ast::Parameter("k", bng::ast::Expression::number(3.0)));
    model.addFunction(bng::ast::Function(
        "rate", {},
        bng::ast::Expression::binary(
            "+", bng::ast::Expression::binary(
                     "*", bng::ast::Expression::identifier("k"),
                     bng::ast::Expression::number(2.0)),
            bng::ast::Expression::number(1.0))));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, double> parameters;
    REQUIRE(NFinput::addParametersFromAst(model, &system, parameters, false));
    REQUIRE(NFinput::addFunctionsFromAst(model, &system, parameters, false));

    auto* function = system.getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    CHECK(function->getNumOfVarRefs() == 0);
    function->prepareForSimulation(&system);
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(7.0));
}

TEST_CASE("NFsim AST adapter maps time-dependent global functions") {
    auto model = bng::parser::parseModel(R"(
begin parameters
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
    Molecules B_total B()
end observables
begin functions
    rate() = 1.0 + time()
end functions
begin reaction rules
    A() -> B() rate
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getHasTimeDependentFunctions());
    auto* function = system->getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    system->prepareForSimulation();
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(1.0));
    system->singleStep();
    CHECK(NFcore::FuncFactory::Eval(function->p) ==
          Catch::Approx(1.0 + system->getCurrentTime()));
    delete system;
}

TEST_CASE("NFsim XML bridge preserves time and parameter function references") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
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
    Molecules B_total B()
end observables
begin functions
    rate() = k + time()
end functions
begin reaction rules
    A() -> B() rate
end reaction rules
)");

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Reference name=\"k\" type=\"Constant\"/>") != std::string::npos);
    CHECK(xml.find("<Reference name=\"time\" type=\"Time\"/>") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getHasTimeDependentFunctions());
    auto* function = system->getGlobalFunctionByName("rate");
    REQUIRE(function != nullptr);
    system->prepareForSimulation();
    CHECK(NFcore::FuncFactory::Eval(function->p) == Catch::Approx(2.0));
    system->singleStep();
    CHECK(NFcore::FuncFactory::Eval(function->p) ==
          Catch::Approx(2.0 + system->getCurrentTime()));
    delete system;
}

TEST_CASE("NFsim AST adapter maps observable-backed global functions") {
    bng::ast::Model model;
    model.addObservable(bng::ast::Observable("A_total", "Molecules", {"A()"}));
    model.addFunction(bng::ast::Function(
        "scaled", {},
        bng::ast::Expression::binary(
            "*", bng::ast::Expression::observableRef("A_total", {}),
            bng::ast::Expression::number(2.0))));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, double> parameters;
    REQUIRE(NFinput::addFunctionsFromAst(model, &system, parameters, false));
    auto* function = system.getGlobalFunctionByName("scaled");
    REQUIRE(function != nullptr);
    REQUIRE(function->getNumOfVarRefs() == 1);
    CHECK(function->getVarRefName(0) == "A_total");
    CHECK(function->getVarRefType(0) == "Observable");
}

TEST_CASE("NFsim AST adapter rejects incomplete global-function references") {
    bng::ast::Model model;
    model.addFunction(bng::ast::Function(
        "bad", {}, bng::ast::Expression::observableRef("missing", {})));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, double> parameters;
    CHECK_FALSE(NFinput::addFunctionsFromAst(model, &system, parameters, false));
    CHECK(system.getGlobalFunctionByName("bad") == nullptr);
}

TEST_CASE("NFsim AST adapter keeps local functions on the compatibility path") {
    bng::ast::Model model;
    model.addFunction(bng::ast::Function(
        "local", {"x"}, bng::ast::Expression::identifier("x")));

    NFcore::System system("adapter", false, 100);
    std::map<std::string, double> parameters;
    CHECK_FALSE(NFinput::addFunctionsFromAst(model, &system, parameters, false));
    CHECK(system.getGlobalFunctionByName("local") == nullptr);
}

TEST_CASE("NFsim AST adapter builds a direct no-rule system") {
    bng::ast::Model model;
    model.setModelName("direct");
    model.addMoleculeType(bng::ast::MoleculeType("A", {{"conf", {"R", "T"}}}));
    model.addSeedSpecies(bng::ast::SeedSpecies(
        "A(conf~R)", bng::ast::Expression::number(2.0), false, {},
        parseSpeciesGraph("A(conf~R)", model)));
    model.addObservable(bng::ast::Observable("A_R", "Molecules", {"A(conf~R)"}));
    model.addObservable(bng::ast::Observable("A_total", "Molecules", {"A()"}));

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getNumOfMolecules() == 2);
    REQUIRE(system->getObservableByName("A_R") != nullptr);
    REQUIRE(system->getObservableByName("A_total") != nullptr);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("A_R")->getCount() == 2);
    CHECK(system->getObservableByName("A_total")->getCount() == 2);
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim AST adapter rejects BNG3 events until event execution is implemented") {
    auto model = bng::parser::parseModel(R"(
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

    int suggestedTraversalLimit = 0;
    std::string unavailableReason;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit, {}, &unavailableReason);

    CHECK(system == nullptr);
    CHECK_THAT(unavailableReason,
               Catch::Matchers::ContainsSubstring("BNG3 native event execution is not implemented"));
}

TEST_CASE("NFsim AST adapter accepts legacy single-ended seed bond metadata") {
    // BNG2's XML species reader preserves a numeric seed bond's
    // numberOfBonds="1" metadata even when the source bond label has no
    // second endpoint.  It creates the molecule without an actual runtime
    // bond; this is the compatibility behavior used by the RNA NFsim
    // fixture, so the direct AST path must not reject that seed.
    auto model = bng::parser::parseModel(R"(
begin molecule types
    DNA(three)
end molecule types
begin seed species
    DNA(three!1) 1
end seed species
begin observables
    Molecules DNA_total DNA()
end observables
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getNumOfMolecules() == 1);
    auto* moleculeType = system->getMoleculeTypeByName("DNA");
    REQUIRE(moleculeType != nullptr);
    const auto componentIndex = moleculeType->getCompIndexFromName("three");
    CHECK(moleculeType->getMolecule(0)->isBindingSiteOpen(componentIndex));
    delete system;
}

TEST_CASE("NFsim AST adapter consumes Null discard seeds") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A()
    Null()
end molecule types
begin seed species
    A() 1
    $Null() 0
end seed species
begin observables
    Molecules A_total A()
end observables
begin reaction rules
    A() -> Null() 1
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    CHECK(system->getNumOfMoleculeTypes() == 1);
    CHECK(system->getNumOfMolecules() == 1);
    CHECK(system->getAllReactions().size() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter creates products with symmetric components") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k_bind 2
    k_unbind 1
end parameters
begin molecule types
    D(x,x)
    C(n~0~1~2~3)
end molecule types
begin seed species
    D(x,x) 2
    C(n~3) 0
end seed species
begin observables
    Species D1 D(x,x)
    Species D2 D(x,x!0).D(x!0,x)
    Species D3 D(x,x!0).D(x!0,x!1).D(x!1,x)
    Species D3c D(x!2,x!0).D(x!0,x!1).D(x!1,x!2)
end observables
begin reaction rules
    C(n~3) -> D(x,x) 1
    D(x,x) + D(x,x) <-> D(x!0,x).D(x!0,x) k_bind, k_unbind
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() > 1);
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xml != nullptr);
    CHECK(xml->getAllReactions().size() == directReactionCount);
    delete xml;
}

TEST_CASE("NFsim AST adapter counts a connected observable pattern once") {
    bng::ast::Model model;
    model.setModelName("connected-observable");
    model.addMoleculeType(bng::ast::MoleculeType("A", {{"x", {}}}));
    model.addMoleculeType(bng::ast::MoleculeType("B", {{"y", {}}}));
    model.addSeedSpecies(bng::ast::SeedSpecies(
        "A(x!1).B(y!1)", bng::ast::Expression::number(1.0), false, {},
        parseSpeciesGraph("A(x!1).B(y!1)", model)));
    model.addObservable(
        bng::ast::Observable("AB", "Molecules", {"A(x!1).B(y!1)"}));

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getNumOfMolecules() == 2);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("AB")->getCount() == 1);
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim AST adapter counts a pure context homodimer once per complex") {
    // Source-derived from akutuva21/nfsim commit 9b2fff8: a reactant that the
    // rule never transforms contributes one reaction instance per matching
    // complex, not one per matching molecule in that complex.  The two C
    // molecules are two independent reaction choices; the A homodimer is one
    // context choice, so the propensity is 2*k rather than 4*k.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(x)
    C(s~0~1)
end molecule types
begin seed species
    A(x!1).A(x!1) 1
    C(s~0) 2
end seed species
begin reaction rules
    A(x!1).A(x!1) + C(s~0) -> A(x!1).A(x!1) + C(s~1) k
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete system;
}

TEST_CASE("NFsim AST adapter counts pure context trimer and scaffold once") {
    // Source-derived from akutuva21/nfsim commit 9b2fff8.  A single-molecule
    // context pattern must collapse all embeddings in one complex, independent
    // of pattern or species automorphisms: the trimer distinguishes a factor
    // of three, while the scaffold has two distinguishable copies.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    C(s~0~1)
    T(a,b)
    Vx(d,t)
    Vs(p,q)
end molecule types
begin seed species
    C(s~0) 1
    T(a!1,b!3).T(a!2,b!1).T(a!3,b!2) 1
    Vx(d,t!1).Vs(p!1,q!2).Vx(d,t!2) 1
end seed species
begin reaction rules
    C(s~0) + T(a!1,b!3).T(a!2,b!1).T(a!3,b!2) -> C(s~1) + T(a!1,b!3).T(a!2,b!1).T(a!3,b!2) k
    C(s~0) + Vx(d) -> C(s~1) + Vx(d) k
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    CHECK(system->getReaction(1)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter preserves transformed homodimer binding multiplicity") {
    // Source-derived from akutuva21/nfsim commit 9b2fff8 and its context
    // symmetry fixture.  The homodimer is a reaction center here: either half
    // can bind B, so the propensity remains 2*k.  In particular, the EMPTY
    // transform on the second binding partner must not make this pure context.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    B(b)
    H(d,c)
end molecule types
begin seed species
    B(b) 1
    H(d!1,c).H(d!1,c) 1
end seed species
begin reaction rules
    B(b) + H(d!1,c).H(d!1,c) -> B(b!2).H(d!1,c!2).H(d!1,c) k
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete system;
}

TEST_CASE("NFsim AST adapter counts pure DOR context once per complex") {
    // Source-derived from akutuva21/nfsim commit 9b2fff8 and its
    // context_symmetry.bngl R_dor_sym/R_dor_asym pair.  The locally scoped
    // homodimer is a pure context for the state-changing C molecule, so the
    // DOR tree must contribute one matching complex rather than two matching
    // embeddings.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    Src()
    C(s~0~1)
    W(d)
end molecule types
begin seed species
    Src() 1
    C(s~0) 1
    W(d!1).W(d!1) 1
end seed species
begin observables
    Molecules Obs_Src Src()
    Molecules Cnt_W W()
end observables
begin functions
    locs(x) = k + 0*Cnt_W(x)
end functions
begin reaction rules
    C(s~0) + W(d!1)%x.W(d!1) -> C(s~1) + W(d!1)%x.W(d!1) locs(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter maps bare molecule stoichiometric observables") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    R(site)
end molecule types
begin seed species
    R(site!1).R(site!1) 1
end seed species
begin observables
    Species R2 R==2
    Species R3 R>=3
end observables
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("R2")->getCount() == 1);
    CHECK(system->getObservableByName("R3")->getCount() == 0);
    delete system;
}

TEST_CASE("NFsim AST adapter maps direct state-change reaction rules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(conf~R~T)
end molecule types
begin seed species
    A(conf~R) 20
end seed species
begin observables
    Molecules A_R A(conf~R)
    Molecules A_T A(conf~T)
end observables
begin reaction rules
    A(conf~R) -> A(conf~T) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(1.0));
    system->prepareForSimulation();
    REQUIRE(system->getObservableByName("A_R") != nullptr);
    REQUIRE(system->getObservableByName("A_T") != nullptr);
    CHECK(system->getObservableByName("A_R")->getCount() == 20);
    CHECK(system->getObservableByName("A_T")->getCount() == 0);

    system->seedRNG(1);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("A_R")->getCount() == 0);
    CHECK(system->getObservableByName("A_T")->getCount() == 20);
    delete system;
}

TEST_CASE("NFsim AST adapter maps direct compartment transport") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin compartments
    c1 3 1.0
    c2 3 1.0
end compartments
begin molecule types
    A(site)
end molecule types
begin seed species
    @c1:A(site) 1
end seed species
begin observables
    Molecules in_c1 @c1:A(site)
    Molecules in_c2 @c2:A(site)
end observables
begin reaction rules
    @c1:A(site) -> @c2:A(site) k
    end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("in_c1")->getCount() == 1);
    CHECK(system->getObservableByName("in_c2")->getCount() == 0);
    system->seedRNG(5);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("in_c1")->getCount() == 0);
    CHECK(system->getObservableByName("in_c2")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter maps MoveConnected compartment transport") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin compartments
    c1 3 1.0
    c2 3 1.0
end compartments
begin molecule types
    A(site)
    B(site)
end molecule types
begin seed species
    A(site!1)@c1.B(site!1)@c1 1
end seed species
begin reaction rules
    A(site!1)@c1.B(site!1)@c1 -> A(site!1)@c2.B(site!1)@c1 k MoveConnected
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("moveConnected=\"1\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    direct->seedRNG(17);
    direct->stepTo(100.0);
    CHECK(direct->getMoleculeTypeByName("A")->getMolecule(0)->getCompartmentId() == "c2");
    CHECK(direct->getMoleculeTypeByName("B")->getMolecule(0)->getCompartmentId() == "c1");
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    REQUIRE(xmlSystem->getMoleculeTypeByName("A")->getMoleculeCount() == 1);
    REQUIRE(xmlSystem->getMoleculeTypeByName("B")->getMoleculeCount() == 1);
    CHECK(xmlSystem->getMoleculeTypeByName("A")->getMolecule(0)->getCompartmentId() == "c1");
    CHECK(xmlSystem->getMoleculeTypeByName("B")->getMolecule(0)->getCompartmentId() == "c1");
    xmlSystem->prepareForSimulation();
    xmlSystem->seedRNG(17);
    xmlSystem->stepTo(100.0);
    REQUIRE(xmlSystem->getMoleculeTypeByName("A")->getMoleculeCount() == 1);
    REQUIRE(xmlSystem->getMoleculeTypeByName("B")->getMoleculeCount() == 1);
    CHECK(xmlSystem->getMoleculeTypeByName("A")->getMolecule(0)->getCompartmentId() == "c2");
    CHECK(xmlSystem->getMoleculeTypeByName("B")->getMolecule(0)->getCompartmentId() == "c1");
    delete xmlSystem;
}

TEST_CASE("NFsim MoveConnected honors explicit placements of every product molecule") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin compartments
    c1 3 1.0
    c2 3 1.0
end compartments
begin molecule types
    A(site)
    B(site)
end molecule types
begin seed species
    A(site!1)@c1.B(site!1)@c1 1
end seed species
begin reaction rules
    A(site!1)@c1.B(site!1)@c1 -> A(site!1)@c2.B(site!1)@c2 k MoveConnected
end reaction rules
)");
    REQUIRE(model != nullptr);

    const auto runAndCheck = [](NFcore::System* system) {
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        system->seedRNG(17);
        system->stepTo(100.0);
        REQUIRE(system->getMoleculeTypeByName("A")->getMoleculeCount() == 1);
        REQUIRE(system->getMoleculeTypeByName("B")->getMoleculeCount() == 1);
        CHECK(system->getMoleculeTypeByName("A")->getMolecule(0)->getCompartmentId() == "c2");
        CHECK(system->getMoleculeTypeByName("B")->getMolecule(0)->getCompartmentId() == "c2");
    };

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    runAndCheck(direct);
    delete direct;

    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    runAndCheck(xml);
    delete xml;
}

TEST_CASE("NFsim preserves issue 109 created molecule compartment inheritance") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 10.0
end parameters
begin compartments
    EC 3 1.0
    PM 2 1.0 EC
    CP 3 1.0 PM
end compartments
begin molecule types
    A()
    C()
end molecule types
begin seed species
    A()@EC 10
    A()@PM 10
    A()@CP 10
end seed species
begin observables
    Molecules C_EC C()@EC
    Molecules C_PM C()@PM
    Molecules C_CP C()@CP
end observables
begin reaction rules
    synth: A() -> A() + C() k
end reaction rules
)");
    REQUIRE(model != nullptr);

    const auto runAndCheck = [](NFcore::System* system) {
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        system->seedRNG(123);
        system->stepTo(10.0);
        const int ec = system->getObservableByName("C_EC")->getCount();
        const int pm = system->getObservableByName("C_PM")->getCount();
        const int cp = system->getObservableByName("C_CP")->getCount();
        CHECK(ec > 0);
        CHECK(pm > 0);
        CHECK(cp > 0);
    };

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100000, false, traversalLimit);
    runAndCheck(direct);
    delete direct;

    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100000, false, traversalLimit);
    runAndCheck(xml);
    delete xml;
}

TEST_CASE("NFsim XML and AST seed molecule compartments override species compartment") {
    auto model = bng::parser::parseModel(R"(
begin compartments
    EC 3 1.0
    PM 2 1.0 EC
end compartments
begin molecule types
    L(r)
    R(l)
end molecule types
begin seed species
    L(r!1)@EC.R(l!1)@PM 4
end seed species
begin observables
    Molecules L_EC L()@EC
    Molecules R_PM R()@PM
end observables
begin reaction rules
    noop: L(r!1)@EC.R(l!1)@PM -> L(r!1)@EC.R(l!1)@PM 1
end reaction rules
)");
    REQUIRE(model != nullptr);

    const auto checkSeeds = [](NFcore::System* system) {
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        CHECK(system->getObservableByName("L_EC")->getCount() == 4);
        CHECK(system->getObservableByName("R_PM")->getCount() == 4);
    };
    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    checkSeeds(direct);
    delete direct;
    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    checkSeeds(xml);
    delete xml;
}

TEST_CASE("NFsim binds only compartment-compatible reactants") {
    const auto boundCount = [](const std::string& bCompartment, bool xmlPath) {
        auto model = bng::parser::parseModel("\n"
            "begin parameters\n k 1.0\nend parameters\n"
            "begin compartments\n EC 3 1.0\n PM 2 1.0 EC\n CP 3 1.0 PM\nend compartments\n"
            "begin molecule types\n A(b)\n B(a)\nend molecule types\n"
            "begin seed species\n A(b)@EC 10\n B(a)@" + bCompartment + " 10\nend seed species\n"
            "begin observables\n Molecules Bound A(b!1).B(a!1)\nend observables\n"
            "begin reaction rules\n bind: A(b) + B(a) -> A(b!1).B(a!1) k\nend reaction rules\n");
        REQUIRE(model != nullptr);
        int traversalLimit = 0;
        auto* system = xmlPath
            ? NFinput::initializeFromModel(
                  static_cast<void*>(model.get()), false, 100, false,
                  traversalLimit)
            : NFinput::buildSystemFromAst(
                  *model, false, 100, false, traversalLimit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        system->seedRNG(7);
        system->stepTo(1.0);
        const int bound = system->getObservableByName("Bound")->getCount();
        delete system;
        return bound;
    };
    for (const bool xmlPath : {false, true}) {
        // Directly adjacent surface/volume pair can bind.
        CHECK(boundCount("PM", xmlPath) > 0);
        // EC and CP are separated by PM, so no binding is permitted.
        CHECK(boundCount("CP", xmlPath) == 0);
    }
}

TEST_CASE("NFsim refuses mixed, non-adjacent, and unusual-dimension placements") {
    const auto boundCount = [](const std::string& compartments,
                               const std::string& seedA,
                               const std::string& seedB,
                               bool xmlPath) {
        auto model = bng::parser::parseModel(std::string(
            "begin parameters\n k 1.0\nend parameters\n") +
            "begin compartments\n" + compartments + "end compartments\n" +
            "begin molecule types\n A(b)\n B(a)\nend molecule types\n" +
            "begin seed species\n " + seedA + " 10\n " + seedB +
            " 10\nend seed species\n" +
            "begin observables\n Molecules Bound A(b!1).B(a!1)\nend observables\n" +
            "begin reaction rules\n bind: A(b) + B(a) -> A(b!1).B(a!1) k\nend reaction rules\n");
        REQUIRE(model != nullptr);
        int traversalLimit = 0;
        auto* system = xmlPath
            ? NFinput::initializeFromModel(
                  static_cast<void*>(model.get()), false, 100, false,
                  traversalLimit)
            : NFinput::buildSystemFromAst(
                  *model, false, 100, false, traversalLimit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        system->seedRNG(7);
        system->stepTo(1.0);
        const int bound = system->getObservableByName("Bound")->getCount();
        delete system;
        return bound;
    };
    // V1/PM1 is one adjacent volume/surface pair; V2 is a separate volume.
    const std::string pair = " V1 3 1.0\n PM1 2 1.0 V1\n V2 3 1.0\n";
    for (const bool xmlPath : {false, true}) {
        // A placed reactant must not bind an unplaced reactant.
        CHECK(boundCount(pair, "A(b)@V1", "B(a)", xmlPath) == 0);
        // An adjacent volume/surface pair still binds.
        CHECK(boundCount(pair, "A(b)@V1", "B(a)@PM1", xmlPath) > 0);
        // A surface and a volume that are not adjacent must not bind.
        CHECK(boundCount(pair, "A(b)@V2", "B(a)@PM1", xmlPath) == 0);
    }
    // Compartments whose dimension is neither 2-D nor 3-D cannot establish a
    // placement rule for a multi-reactant reaction.
    for (const bool xmlPath : {false, true}) {
        CHECK(boundCount(" L 1 1.0\n", "A(b)@L", "B(a)@L", xmlPath) == 0);
        CHECK(boundCount(" L 0 1.0\n", "A(b)@L", "B(a)@L", xmlPath) == 0);
    }
}

TEST_CASE("NFsim AST adapter maps direct binding reaction rules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 1
    B(a) 1
end seed species
begin observables
    Species AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("AB")->getCount() == 0);
    system->seedRNG(2);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("AB")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter preserves multi-rule propensities") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    kon 10.0
    koff 5.0
    kcat 0.7
    dephos 0.5
end parameters
begin molecule types
    X(y,p~0~1)
    Y(x)
end molecule types
begin seed species
    X(y,p~0) 5000
    X(y,p~1) 0
    Y(x) 500
end seed species
begin observables
    Molecules X_free X(p~0,y)
    Molecules X_p_total X(p~1)
    Molecules Xp_free X(p~1,y)
    Molecules XY X(y!1).Y(x!1)
    Molecules Ytotal Y()
    Molecules Xtotal X()
end observables
begin reaction rules
    X(y,p~0) + Y(x) -> X(y!1,p~0).Y(x!1) kon
    X(y!1,p~0).Y(x!1) -> X(y,p~0) + Y(x) koff
    X(y!1,p~0).Y(x!1) -> X(y,p~1) + Y(x) kcat
    X(p~1) -> X(p~0) dephos
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 10000, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 4);
    direct->prepareForSimulation();

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 10000, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == direct->getAllReactions().size());
    xmlSystem->prepareForSimulation();
    for (std::size_t index = 0; index < direct->getAllReactions().size(); ++index) {
        CHECK(direct->getAllReactions()[index]->getName() ==
              xmlSystem->getAllReactions()[index]->getName());
        CHECK(direct->getAllReactions()[index]->get_a() ==
              Catch::Approx(xmlSystem->getAllReactions()[index]->get_a()));
    }
    delete direct;
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands symmetric state-change reaction centers") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
end molecule types
begin seed species
    A(b~0) 1
end seed species
begin reaction rules
    A(b~0) -> A(b~1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    CHECK(direct->getAllReactions()[0]->getName() == "R1_sym1");
    CHECK(direct->getAllReactions()[1]->getName() == "R1_sym2");
    direct->prepareForSimulation();
    direct->seedRNG(7);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->getComponentState(directB1) == 1 ||
           directA->getComponentState(directB2) == 1));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter keeps dynamic symmetric state changes live") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
end molecule types
begin seed species
    A(b~0) 1
end seed species
begin observables
    Molecules A_total A()
end observables
begin reaction rules
    A(b~0) -> A(b~1) k + time()
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    REQUIRE(direct->getGlobalFunctionByName("__bng3_reaction_rate_1") != nullptr);
    CHECK(direct->getHasTimeDependentFunctions());
    CHECK(direct->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(2.0));
    *direct->getCurrentTimePtr() = 2.0;
    CHECK(direct->getReaction(0)->update_a() == Catch::Approx(4.0));
    direct->seedRNG(11);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->getComponentState(directB1) == 1 ||
           directA->getComponentState(directB2) == 1));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == directReactionCount);
    CHECK(xmlSystem->getHasTimeDependentFunctions());
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands multiple symmetric state centers") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
end molecule types
begin seed species
    A(b~0,b~0) 1
end seed species
begin reaction rules
    A(b~0,b~0) -> A(b~1,b~1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    direct->prepareForSimulation();
    direct->seedRNG(17);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK(directA->getComponentState(directB1) == 1);
    CHECK(directA->getComponentState(directB2) == 1);
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands symmetric state context with a center") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
end molecule types
begin seed species
    A(b~0,b~0) 1
end seed species
begin reaction rules
    A(b~0,b~0) -> A(b~1,b~0) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    direct->prepareForSimulation();
    direct->seedRNG(19);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->getComponentState(directB1) == 1) !=
          (directA->getComponentState(directB2) == 1));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands symmetric binding reaction centers") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
    B(a)
end molecule types
begin seed species
    A(b) 1
    B(a) 1
end seed species
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    CHECK(direct->getAllReactions()[0]->getName() == "R1_sym1");
    CHECK(direct->getAllReactions()[1]->getName() == "R1_sym2");
    direct->prepareForSimulation();
    direct->seedRNG(7);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->isBindingSiteBonded(directB1) ||
           directA->isBindingSiteBonded(directB2)));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter keeps dynamic symmetric binding live") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
    B(a)
end molecule types
begin seed species
    A(b) 1
    B(a) 1
end seed species
begin observables
    Species AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) k + time()
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    CHECK(direct->getHasTimeDependentFunctions());
    CHECK(direct->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(2.0));
    *direct->getCurrentTimePtr() = 2.0;
    CHECK(direct->getReaction(0)->update_a() == Catch::Approx(4.0));
    direct->seedRNG(13);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->isBindingSiteBonded(directB1) ||
           directA->isBindingSiteBonded(directB2)));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == directReactionCount);
    CHECK(xmlSystem->getHasTimeDependentFunctions());
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands symmetric bond context with a center") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
    B(a)
end molecule types
begin seed species
    A(b~0,b~0) 1
    B(a) 1
end seed species
begin reaction rules
    A(b~0,b~0) + B(a) -> A(b~0,b~0!1).B(a!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    direct->prepareForSimulation();
    direct->seedRNG(23);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK((directA->isBindingSiteBonded(directB1) !=
           directA->isBindingSiteBonded(directB2)));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands symmetric unbinding reaction centers") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b~0~1,b~0~1)
    B(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 1
end seed species
begin reaction rules
    A(b!1).B(a!1) -> A(b) + B(a) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    auto* initialA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto initialB1 = initialA->getMoleculeType()->getCompIndexFromName("b1");
    const auto initialB2 = initialA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK(initialA->isBindingSiteBonded(initialB1) !=
          initialA->isBindingSiteBonded(initialB2));
    CHECK(direct->getAllReactions()[0]->getName() == "R1_sym1");
    CHECK(direct->getAllReactions()[1]->getName() == "R1_sym2");
    direct->prepareForSimulation();
    direct->seedRNG(7);
    direct->stepTo(100.0);
    auto* directA = direct->getMoleculeTypeByName("A")->getMolecule(0);
    const auto directB1 = directA->getMoleculeType()->getCompIndexFromName("b1");
    const auto directB2 = directA->getMoleculeType()->getCompIndexFromName("b2");
    CHECK_FALSE(directA->isBindingSiteBonded(directB1));
    CHECK_FALSE(directA->isBindingSiteBonded(directB2));
    const auto directReactionCount = direct->getAllReactions().size();
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getAllReactions().size() == directReactionCount);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps a product molecule bound to a reactant") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b) 1
end seed species
begin observables
    Species AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(b) -> A(b!1).B(a!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("AB")->getCount() == 0);
    system->seedRNG(4);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("AB")->getCount() == 1);
    CHECK(system->getNumOfMolecules() == 2);
    delete system;
}

TEST_CASE("NFsim AST adapter maps direct unbinding reaction rules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(b)
    B(a)
end molecule types
begin seed species
    A(b!1).B(a!1) 1
end seed species
begin observables
    Species AB A(b!1).B(a!1)
    Species FreeA A(b)
    Species FreeB B(a)
end observables
begin reaction rules
    A(b!1).B(a!1) -> A(b) + B(a) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    auto* initialA = system->getMoleculeTypeByName("A")->getMolecule(0);
    const auto initialB = initialA->getMoleculeType()->getCompIndexFromName("b");
    CHECK(initialA->isBindingSiteBonded(initialB));
    system->prepareForSimulation();
    CHECK(system->getObservableByName("AB")->getCount() == 1);
    system->seedRNG(3);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("AB")->getCount() == 0);
    CHECK(system->getObservableByName("FreeA")->getCount() == 1);
    CHECK(system->getObservableByName("FreeB")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter permits multi-bond ring-opening dissociation") {
    // Source-derived from NFsim 4b4e514: product molecularity must evaluate
    // all bonds deleted by one firing together.  Removing either bond alone
    // leaves this two-bond homodimer connected, but removing both bonds splits
    // it into two products and must be allowed.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k_reverse 1.0
end parameters
begin molecule types
    M(h,f)
end molecule types
begin seed species
    M(h!1,f!2).M(h!2,f!1) 1
end seed species
begin observables
    Species Ring M(h!1,f!2).M(h!2,f!1)
    Molecules Monomer M(h,f)
end observables
begin reaction rules
    M(h!1,f!2).M(h!2,f!1) -> M(h,f) + M(h,f) k_reverse
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    REQUIRE(system->getObservableByName("Ring") != nullptr);
    REQUIRE(system->getObservableByName("Monomer") != nullptr);
    CHECK(system->getObservableByName("Ring")->getCount() == 1);
    CHECK(system->getObservableByName("Monomer")->getCount() == 0);

    NFcore::System::NULL_EVENT_COUNTER = 0;
    system->getReaction(0)->fire(0.0);

    CHECK(NFcore::System::NULL_EVENT_COUNTER == 0);
    CHECK(system->getObservableByName("Ring")->getCount() == 0);
    CHECK(system->getObservableByName("Monomer")->getCount() == 2);
    delete system;

    // The XML compatibility path exercises the same embedded NFsim
    // TransformationSet implementation and is retained as the migration
    // comparator for the direct adapter.
    int xmlSuggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), true, 100, false,
        xmlSuggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    xmlSystem->prepareForSimulation();
    REQUIRE(xmlSystem->getObservableByName("Ring") != nullptr);
    REQUIRE(xmlSystem->getObservableByName("Monomer") != nullptr);
    CHECK(xmlSystem->getObservableByName("Ring")->getCount() == 1);
    CHECK(xmlSystem->getObservableByName("Monomer")->getCount() == 0);
    NFcore::System::NULL_EVENT_COUNTER = 0;
    xmlSystem->getReaction(0)->fire(0.0);
    CHECK(NFcore::System::NULL_EVENT_COUNTER == 0);
    CHECK(xmlSystem->getObservableByName("Ring")->getCount() == 0);
    CHECK(xmlSystem->getObservableByName("Monomer")->getCount() == 2);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter blocks single-bond ring dissociation") {
    // The negative control from the same NFsim source fix: a single deleted
    // bond must remain blocked when an alternate path keeps the two products
    // in one connected complex.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k_reverse 1.0
end parameters
begin molecule types
    L(a,b)
    R(c,d)
end molecule types
begin seed species
    L(a!1,b!2).L(a!3,b!4).R(c!2,d!3).R(c!4,d!1) 1
end seed species
begin observables
    Species Ring L(a!1,b!2).L(a!3,b!4).R(c!2,d!3).R(c!4,d!1)
end observables
begin reaction rules
    L(a!1).R(c!1) -> L(a) + R(c) k_reverse
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    REQUIRE(system->getObservableByName("Ring") != nullptr);
    CHECK(system->getObservableByName("Ring")->getCount() == 1);

    NFcore::System::NULL_EVENT_COUNTER = 0;
    system->getReaction(0)->fire(0.0);

    CHECK(NFcore::System::NULL_EVENT_COUNTER == 1);
    CHECK(system->getObservableByName("Ring")->getCount() == 1);
    delete system;

    int xmlSuggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), true, 100, false,
        xmlSuggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    xmlSystem->prepareForSimulation();
    REQUIRE(xmlSystem->getObservableByName("Ring") != nullptr);
    CHECK(xmlSystem->getObservableByName("Ring")->getCount() == 1);
    NFcore::System::NULL_EVENT_COUNTER = 0;
    xmlSystem->getReaction(0)->fire(0.0);
    CHECK(NFcore::System::NULL_EVENT_COUNTER == 1);
    CHECK(xmlSystem->getObservableByName("Ring")->getCount() == 1);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter creates direct standalone product molecules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    Source()
    Product(site~U~P)
end molecule types
begin seed species
    Source() 1
end seed species
begin observables
    Molecules source_total Source()
    Molecules product_P Product(site~P)
end observables
begin reaction rules
    Source() -> Source() + Product(site~P) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    REQUIRE(system->getObservableByName("source_total") != nullptr);
    REQUIRE(system->getObservableByName("product_P") != nullptr);
    CHECK(system->getObservableByName("source_total")->getCount() == 1);
    CHECK(system->getObservableByName("product_P")->getCount() == 0);

    system->seedRNG(4);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("source_total")->getCount() == 1);
    CHECK(system->getObservableByName("product_P")->getCount() > 0);
    delete system;
}

TEST_CASE("NFsim AST adapter binds direct product molecules to each other") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    Source()
    B(site)
    C(site)
end molecule types
begin seed species
    Source() 1
end seed species
begin observables
    Species BC B(site!1).C(site!1)
end observables
begin reaction rules
    Source() -> B(site!1).C(site!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("BC")->getCount() == 0);
    system->seedRNG(6);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("BC")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter maps intramolecular product bonds") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    Source()
    A(x,x)
end molecule types
begin seed species
    Source() 1
end seed species
begin observables
    Species A_ring A(x!1,x!1)
end observables
begin reaction rules
    Source() -> Source() + A(x!1,x!1) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("A_ring")->getCount() == 0);
    system->seedRNG(8);
    system->stepTo(100.0);
    CHECK(system->getObservableByName("A_ring")->getCount() > 0);
    auto* moleculeType = system->getMoleculeTypeByName("A");
    REQUIRE(moleculeType != nullptr);
    REQUIRE(moleculeType->getMolecule(0) != nullptr);
    const auto x1 = moleculeType->getCompIndexFromName("x1");
    const auto x2 = moleculeType->getCompIndexFromName("x2");
    CHECK(moleculeType->getMolecule(0)->isBindingSiteBonded(x1));
    CHECK(moleculeType->getMolecule(0)->isBindingSiteBonded(x2));
    delete system;
}

TEST_CASE("NFsim AST adapter expands direct reversible reaction rules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k_forward 1.0
    k_reverse 1.0
end parameters
begin molecule types
    A(conf~R~T)
end molecule types
begin seed species
    A(conf~T) 1
end seed species
begin observables
    Molecules A_R A(conf~R)
    Molecules A_T A(conf~T)
end observables
begin reaction rules
    A(conf~R) <-> A(conf~T) k_forward, k_reverse
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(1.0));
    CHECK(system->getReaction(1)->getBaseRate() == Catch::Approx(1.0));
    system->prepareForSimulation();
    CHECK(system->getObservableByName("A_R")->getCount() == 0);
    CHECK(system->getObservableByName("A_T")->getCount() == 1);
    system->singleStep();
    CHECK(system->getObservableByName("A_R")->getCount() == 1);
    CHECK(system->getObservableByName("A_T")->getCount() == 0);
    delete system;
}

TEST_CASE("NFsim AST adapter maps static Michaelis-Menten rate constants") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    kcat 1.0
    Km 1.0
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 100
    E() 100
end seed species
begin observables
    Molecules S_total S()
    Molecules P_total P()
end observables
begin reaction rules
    S() + E() -> P() + E() MM(kcat,Km)
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    REQUIRE(system->getReaction(0)->get_a() > 0.0);
    CHECK(system->getObservableByName("S_total")->getCount() == 100);
    CHECK(system->getObservableByName("P_total")->getCount() == 0);
    system->singleStep();
    CHECK(system->getObservableByName("S_total")->getCount() == 99);
    CHECK(system->getObservableByName("P_total")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim Michaelis-Menten propensity remains stable for tiny Km") {
    // Regression distilled from NFsim/test/MM/mm_small_km.bngl. With enzyme
    // in excess and Km far below one, the naive quadratic-root expression
    // loses the small positive substrate root to floating-point cancellation.
    auto model = bng::parser::parseModel(R"(
begin parameters
    kcat 1.0
    Km 1e-15
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 100
    E() 200
    P() 0
end seed species
begin observables
    Molecules S_total S()
    Molecules P_total P()
end observables
begin reaction rules
    S() + E() -> P() + E() MM(kcat,Km)
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 1000, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(100.0));
    system->singleStep();
    CHECK(system->getObservableByName("S_total")->getCount() == 99);
    CHECK(system->getObservableByName("P_total")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter maps Sat rates directly and through XML") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    kcat 1.0
    Km 10.0
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 100
    E() 100
end seed species
begin observables
    Molecules S_total S()
    Molecules P_total P()
end observables
begin reaction rules
    S() + E() -> P() + E() Sat(kcat,Km)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"Sat\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(100.0 * 100.0 / 110.0));
    direct->singleStep();
    CHECK(direct->getObservableByName("S_total")->getCount() == 99);
    CHECK(direct->getObservableByName("P_total")->getCount() == 1);
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(100.0 * 100.0 / 110.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps Hill rates directly and through XML") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    Vmax 2.0
    Kh 10.0
    n 2.0
end parameters
begin molecule types
    S()
    P()
end molecule types
begin seed species
    S() 100
end seed species
begin observables
    Molecules S_total S()
    Molecules P_total P()
end observables
begin reaction rules
    S() -> P() Hill(Vmax,Kh,n)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"Hill\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    const double expected = 2.0 * 100.0 * 100.0 / (10.0 * 10.0 + 100.0 * 100.0);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    direct->singleStep();
    CHECK(direct->getObservableByName("S_total")->getCount() == 99);
    CHECK(direct->getObservableByName("P_total")->getCount() == 1);
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(expected));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps zero-order product synthesis") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    Product(site~U~P)
end molecule types
begin observables
    Molecules product_P Product(site~P)
end observables
begin reaction rules
    0 -> Product(site~P) k
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));
    CHECK(system->getObservableByName("product_P")->getCount() == 0);
    system->singleStep();
    CHECK(system->getObservableByName("product_P")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter applies zero-order compartment volume conversion") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin compartments
    cell 3 4
end compartments
begin molecule types
    Product(site~U~P)
end molecule types
begin observables
    Molecules product_P Product@cell(site~P)
end observables
begin reaction rules
    0 -> Product@cell(site~P) k
end reaction rules
)");
    REQUIRE(model != nullptr);
    model->setOption("NumberPerQuantityUnit", "10");

    int directTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    // BioNetGen Rxn.pm / RuleWorld/nfsim#185: zero-order synthesis scales by
    // product compartment size alone (k * V = 2 * 4 = 8), not by NumberPerQuantityUnit.
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(8.0));
    delete direct;

    int xmlTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, xmlTraversalLimit);
    REQUIRE(xml != nullptr);
    REQUIRE(xml->getAllReactions().size() == 1);
    xml->prepareForSimulation();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(8.0));
    delete xml;
}

TEST_CASE("NFsim XML preserves parameter-backed compartment sizes on update") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    kp 2
    Vc 1
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    A()
end molecule types
begin reaction rules
    0 -> A()@cell kp
end reaction rules
)");
    REQUIRE(model != nullptr);
    const auto xmlText = bng::io::XmlWriter::write(*model);
    CHECK(xmlText.find("sizeParameter=\"Vc\"") != std::string::npos);

    int traversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));
    system->setParameter("Vc", 4.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getCompartment("cell")->getSize() == Catch::Approx(4.0));
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(8.0));
    delete system;
}

TEST_CASE("NFsim zero-order complex synthesis uses its lowest-dimensional compartment") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1
end parameters
begin compartments
    PM 2 2
    CP 3 3 PM
end compartments
begin molecule types
    V(t)
    S(y)
end molecule types
begin reaction rules
    0 -> V(t!1)@CP.S(y!1)@PM k
end reaction rules
)");
    REQUIRE(model != nullptr);

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete direct;

    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    REQUIRE(xml != nullptr);
    REQUIRE(xml->getAllReactions().size() == 1);
    xml->prepareForSimulation();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete xml;
}
TEST_CASE("NFsim AST adapter applies reactant volume conversion for bare bimolecular rates") {
    // Source law: a dimerization extent k*A^2/V with species in items gives the
    // count hazard k*n*(n-1)/V (self-pair proposals are rejected as null
    // events). NFsim's default propensity omits the 1/V, so both the direct
    // embedded path and the in-memory XML path must apply the Perl-faithful
    // Rxn.pm factor. The proposal propensity is k*N^2/2*(1/V); after the fix the
    // embedded and XML legs agree exactly, and equal the volume-scaled
    // no-volume propensity (k*N^2/2 = 160 at V=1 -> 160/3 here).
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 0.8
    Vc 3
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    A()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + @cell:A() -> @cell:D() k
end reaction rules
)");
    REQUIRE(model != nullptr);
    const double expected = 0.8 * 20.0 * 20.0 / 2.0 / 3.0;

    int directTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    direct->setParameter("Vc", 6.0);
    direct->updateSystemWithNewParameters();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete direct;

    int xmlTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, xmlTraversalLimit);
    REQUIRE(xml != nullptr);
    REQUIRE(xml->getAllReactions().size() == 1);
    xml->prepareForSimulation();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected));
    xml->setParameter("Vc", 6.0);
    xml->updateSystemWithNewParameters();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete xml;
}

TEST_CASE("NFsim AST adapter leaves unit-volume reactant propensities unchanged") {
    // Volume 1 must reduce to the bare proposal law k*N^2/2 (=160 here); the
    // effective count hazard k*N*(N-1)/2 emerges from rejected self-pairs.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 0.8
end parameters
begin compartments
    cell 3 1
end compartments
begin molecule types
    A()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + @cell:A() -> @cell:D() k
end reaction rules
)");
    REQUIRE(model != nullptr);
    const double expected = 0.8 * 20.0 * 20.0 / 2.0;

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    delete direct;
}

TEST_CASE("NFsim refreshes numeric bare bimolecular rates after volume changes") {
    // A literal rate must still be rescaled exactly once when its
    // parameter-backed compartment changes; the conversion is not allowed to
    // compound across updates.
    auto model = bng::parser::parseModel(R"(
begin parameters
    Vc 3
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    A()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + @cell:A() -> @cell:D() 0.8
end reaction rules
)");
    REQUIRE(model != nullptr);
    const double expected = 0.8 * 20.0 * 20.0 / 2.0 / 3.0;

    int directTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    direct->setParameter("Vc", 6.0);
    direct->updateSystemWithNewParameters();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    direct->setParameter("Vc", 3.0);
    direct->updateSystemWithNewParameters();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    delete direct;

    int xmlTraversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, xmlTraversalLimit);
    REQUIRE(xml != nullptr);
    REQUIRE(xml->getAllReactions().size() == 1);
    xml->prepareForSimulation();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected));
    xml->setParameter("Vc", 6.0);
    xml->updateSystemWithNewParameters();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete xml;
}

TEST_CASE("NFsim converts wildcard reactant volumes a single compartment forces") {
    // A wildcard reactant `A()` (no compartment) may match in any compartment.
    // With a single compartment its placement is forced, so the Rxn.pm factor
    // 1/size^(n-1) is well defined even though the compartment size is
    // parameter-backed and refreshes. BNG2 resolves the same wildcard to the
    // one compartment (unit_conversion=1/Vc in the generated network).
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 0.8
    Vc 3
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    A()
    B()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:B() 10
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + B() -> @cell:D() k
end reaction rules
)");
    REQUIRE(model != nullptr);
    const double expected = 0.8 * 20.0 * 10.0 / 3.0;

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    direct->setParameter("Vc", 6.0);
    direct->updateSystemWithNewParameters();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete direct;

    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    REQUIRE(xml != nullptr);
    REQUIRE(xml->getAllReactions().size() == 1);
    xml->prepareForSimulation();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected));
    xml->setParameter("Vc", 6.0);
    xml->updateSystemWithNewParameters();
    CHECK(xml->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete xml;
}

TEST_CASE("NFsim refuses wildcard reactant volumes with unequal compartment sizes") {
    // Two compartments of different sizes: a wildcard reactant could match in
    // either, so the 1/product(sizes) factor depends on placement. NFsim has no
    // per-match placement information at rule-load time, so it must fail closed
    // rather than snapshot one compartment's size.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 0.8
    Vc 3
    Vn 5
end parameters
begin compartments
    cell 3 Vc
    nuc 3 Vn
end compartments
begin molecule types
    A()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + A() -> @cell:D() k
end reaction rules
)");
    REQUIRE(model != nullptr);

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    CHECK(direct == nullptr);
    delete direct;

    traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    CHECK(xml == nullptr);
    delete xml;
}

TEST_CASE("NFsim refreshes general compartment size expressions end to end") {
    // A non-identifier compartment size (V1*V2) must keep its provenance
    // through XML and re-evaluate when either parameter changes. Snapshotting
    // only the numeric size would silently freeze the volume conversion.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 0.8
    V1 2
    V2 3
end parameters
begin compartments
    cell 3 V1*V2
end compartments
begin molecule types
    A()
    B()
    D()
end molecule types
begin seed species
    @cell:A() 20
    @cell:B() 10
    @cell:D() 0
end seed species
begin reaction rules
    @cell:A() + @cell:B() -> @cell:D() k
end reaction rules
)");
    REQUIRE(model != nullptr);

    const std::string xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("sizeExpression=\"(V1 * V2)\"") != std::string::npos);
    CHECK(xml.find("sizeParameter=\"V1\"") == std::string::npos);

    const double expected = 0.8 * 20.0 * 10.0 / 6.0;

    int traversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected));
    direct->setParameter("V1", 4.0);
    direct->updateSystemWithNewParameters();
    CHECK(direct->getCompartment("cell")->getSize() == Catch::Approx(12.0));
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete direct;

    traversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(expected));
    xmlSystem->setParameter("V2", 6.0);
    xmlSystem->updateSystemWithNewParameters();
    CHECK(xmlSystem->getCompartment("cell")->getSize() == Catch::Approx(12.0));
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(expected / 2.0));
    delete xmlSystem;
}

namespace {
// Build a two-reactant model with a parameter-backed volume and the given rate
// law, then return the prepared propensity. Used to check that the Rxn.pm
// 1/product(sizes) conversion reaches every rate law type.
double nonElementaryPropensity(const std::string& rateLaw, double volume) {
    std::ostringstream source;
    source << R"(
begin parameters
    Vc )" << volume << R"(
    k 0.8
    kcat 1.0
    Km 5.0
    k0 1.0
    K1 5.0
    vmax 1.0
    Kh 5.0
    n 2.0
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    S(s)
    T(t)
    P()
end molecule types
begin seed species
    @cell:S(s) 20
    @cell:T(t) 10
    @cell:P() 0
end seed species
begin observables
    Molecules Sobs S(s)
end observables
begin reaction rules
    @cell:S(s) + @cell:T(t) -> @cell:P() )" << rateLaw << R"(
end reaction rules
)";
    auto model = bng::parser::parseModel(source.str());
    REQUIRE(model != nullptr);
    int traversalLimit = 0;
    std::string unsupportedReason;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit, {}, &unsupportedReason);
    INFO("unsupported: " << unsupportedReason);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    const double propensity = system->getReaction(0)->get_a();
    delete system;
    return propensity;
}
} // namespace

TEST_CASE("NFsim applies reactant volume conversion to non-elementary rate laws") {
    // BNG2 attaches unit_conversion=1/product(sizes) to functional, MM, Sat,
    // and Hill rate laws too, not only elementary ones. Each propensity must
    // therefore scale as 1/V when the single compartment grows from 1 to 3.
    for (const std::string rateLaw : {"MM(kcat,Km)", "Sat(k0,K1)",
                                      "Hill(vmax,Kh,n)", "k*Sobs"}) {
        CAPTURE(rateLaw);
        const double unitVolume = nonElementaryPropensity(rateLaw, 1.0);
        const double tripleVolume = nonElementaryPropensity(rateLaw, 3.0);
        CHECK(unitVolume > 0.0);
        CHECK(tripleVolume == Catch::Approx(unitVolume / 3.0));
    }
}

TEST_CASE("NFsim refreshes non-elementary volume conversion when the size changes") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    Vc 1.0
    kcat 1.0
    Km 5.0
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    S(s)
    E(e)
    P()
end molecule types
begin seed species
    @cell:S(s) 20
    @cell:E(e) 10
    @cell:P() 0
end seed species
begin reaction rules
    @cell:S(s) + @cell:E(e) -> @cell:E(e) + @cell:P() MM(kcat,Km)
end reaction rules
)");
    REQUIRE(model != nullptr);
    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    const double unitVolume = system->getReaction(0)->get_a();
    CHECK(unitVolume > 0.0);
    system->setParameter("Vc", 3.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(unitVolume / 3.0));
    delete system;
}

TEST_CASE("NFsim AST adapter converts static zero-order physical rates exactly once") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 2 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin seed species
    A()@cell 0
  end seed species
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    REQUIRE_FALSE(model->getCompartments().front().isVolumeTimeDependent());
    const bng::compile::CompiledModel compiledStaticVolume(*model);
    REQUIRE(compiledStaticVolume.valid());
    CHECK_FALSE(compiledStaticVolume.compartments().front().volumeTimeDependent);

    int traversalLimit = 0;
    std::string unavailableReason;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit, {}, &unavailableReason);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.204428152));
    system->setParameter("k", 2e-9);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.408856304));
    system->setParameter("k", 1e308);
    CHECK_THROWS_WITH(
        system->updateSystemWithNewParameters(),
        Catch::Matchers::ContainsSubstring(
            "updated NFsim physical parameter rate must be finite and non-negative"));
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.408856304));
    delete system;

    auto itemRateModel = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 0.75 [molecule/fL/second]
  end parameters
  begin compartments
    cell 3 2 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(itemRateModel != nullptr);
    traversalLimit = 0;
    system = NFinput::buildSystemFromAst(
        *itemRateModel, false, 100, false, traversalLimit, {}, &unavailableReason);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.5));
    system->setParameter("k", 1.5);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(3.0));
    delete system;

    auto directItemRateModel = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 0.75 [molecule/second]
  end parameters
  begin compartments
    cell 3 2 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(directItemRateModel != nullptr);
    const bng::compile::CompiledModel compiledDirectItemRate(*directItemRateModel);
    REQUIRE(compiledDirectItemRate.valid());
    CHECK(bng::compile::capabilitiesFor(*directItemRateModel,
                                        bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);
    traversalLimit = 0;
    system = NFinput::buildSystemFromAst(
        *directItemRateModel, false, 100, false, traversalLimit, {}, &unavailableReason);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(0.75));
    system->setParameter("k", 1.5);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.5));
    delete system;
}

TEST_CASE("NFsim maps static unimolecular physical rates to per-molecule hazards") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  begin units
    timeunits second
  end units
  begin parameters
    k = 0.5 [second^-1]
    Vc = 1 [fL]
  end parameters
  begin compartments
    cell 3 Vc [fL]
  end compartments
  begin molecule types
    A()
    B()
  end molecule types
  begin seed species
    A()@cell 100
    B()@cell 0
  end seed species
  begin observables
    Molecules A_count A()@cell
    Molecules B_count B()@cell
  end observables
  begin reaction rules
    convert: A()@cell -> B()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.valid());
    const auto capability = bng::compile::capabilitiesFor(
        *model, bng::compile::BackendKind::NFsim);
    CHECK(capability.state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);

    int traversalLimit = 0;
    std::string unavailableReason;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit, {}, &unavailableReason);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(50.0));
    system->setParameter("Vc", 3.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(50.0));
    system->setParameter("k", 0.75);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(75.0));
    system->singleStep();
    CHECK(system->getObservableByName("A_count")->getCount() == 99);
    CHECK(system->getObservableByName("B_count")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim maps static heterobimolecular physical rates to count hazards") {
    const auto modelForVolume = [](double volume, double rateMultiplier) {
        return bng::parser::parseModel(
            "begin model\n"
            "  setOption(\"units\", \"strict\")\n"
            "  setOption(\"NumberPerQuantityUnit\", 6.02214076e23)\n"
            "  begin units\n"
            "    timeunits second\n"
            "  end units\n"
            "  begin parameters\n"
            "    k = " + std::to_string(6.02214076e8 * rateMultiplier) +
            " [M^-1/second]\n"
            "    Vc = " + std::to_string(volume) + " [fL]\n"
            "  end parameters\n"
            "  begin compartments\n"
            "    cell 3 Vc [fL]\n"
            "  end compartments\n"
            "  begin molecule types\n"
            "    A()\n"
            "    B()\n"
            "    C()\n"
            "  end molecule types\n"
            "  begin seed species\n"
            "    A()@cell 10\n"
            "    B()@cell 10\n"
            "    C()@cell 0\n"
            "  end seed species\n"
            "  begin observables\n"
            "    Molecules A_count A()@cell\n"
            "    Molecules B_count B()@cell\n"
            "    Molecules C_count C()@cell\n"
            "  end observables\n"
            "  begin reaction rules\n"
            "    combine: A()@cell + B()@cell -> C()@cell k\n"
            "  end reaction rules\n"
            "end model\n");
    };

    const auto buildSystem = [](const bng::ast::Model& model) {
        int traversalLimit = 0;
        std::string unavailableReason;
        return std::unique_ptr<NFcore::System>(NFinput::buildSystemFromAst(
            model, false, 100, false, traversalLimit, {}, &unavailableReason));
    };

    auto model = modelForVolume(1.0, 1.0);
    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.valid());
    CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);

    auto system = buildSystem(*model);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    // k=6.02214076e8 M^-1 s^-1 and V=1 fL give
    // k/(N_A*V)=1 item^-1 s^-1. With 10 A and 10 B, the total propensity
    // is 1*10*10=100. The typed conversion includes V once.
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(100.0));
    system->setParameter("Vc", 2.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(50.0));
    system->setParameter("Vc", 1.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(100.0));
    CHECK(system->getReaction(0)->volumeConversionFactor == Catch::Approx(1.0));
    system->setParameter("k", 2.0 * 6.02214076e8);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(200.0));
    system->setParameter("Vc", 2.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(100.0));

    auto updatedFreshModel = modelForVolume(2.0, 2.0);
    REQUIRE(updatedFreshModel != nullptr);
    const bng::compile::CompiledModel compiledUpdatedFresh(*updatedFreshModel);
    REQUIRE(compiledUpdatedFresh.valid());
    auto updatedFreshSystem = buildSystem(*updatedFreshModel);
    REQUIRE(updatedFreshSystem != nullptr);
    REQUIRE(updatedFreshSystem->getAllReactions().size() == 1);
    updatedFreshSystem->prepareForSimulation();
    CHECK(updatedFreshSystem->getReaction(0)->get_a() == Catch::Approx(100.0));

    system->setParameter("k", 6.02214076e8);
    system->setParameter("Vc", 1.0);
    system->updateSystemWithNewParameters();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(100.0));
    system->singleStep();
    CHECK(system->getObservableByName("A_count")->getCount() == 9);
    CHECK(system->getObservableByName("B_count")->getCount() == 9);
    CHECK(system->getObservableByName("C_count")->getCount() == 1);

    auto doubledVolumeModel = modelForVolume(2.0, 1.0);
    REQUIRE(doubledVolumeModel != nullptr);
    const bng::compile::CompiledModel compiledDoubledVolume(*doubledVolumeModel);
    REQUIRE(compiledDoubledVolume.valid());
    auto doubledVolumeSystem = buildSystem(*doubledVolumeModel);
    REQUIRE(doubledVolumeSystem != nullptr);
    REQUIRE(doubledVolumeSystem->getAllReactions().size() == 1);
    doubledVolumeSystem->prepareForSimulation();
    CHECK(doubledVolumeSystem->getReaction(0)->get_a() == Catch::Approx(50.0));
}

TEST_CASE("NFsim physical bimolecular capability refuses unsupported contexts") {
    const auto modelFor = [](const std::string& timeUnits,
                             const std::string& parameters,
                             const std::string& compartments,
                             const std::string& reactants,
                             const std::string& products) {
        return bng::parser::parseModel(
            "begin model\n"
            "  setOption(\"units\", \"strict\")\n"
            "  setOption(\"NumberPerQuantityUnit\", 6.02214076e23)\n" +
            timeUnits +
            "  begin parameters\n" + parameters +
            "  end parameters\n" +
            compartments +
            "  begin molecule types\n"
            "    A()\n"
            "    B()\n"
            "    C()\n"
            "  end molecule types\n"
            "  begin reaction rules\n"
            "    combine: " + reactants + " -> " + products + " k\n"
            "  end reaction rules\n"
            "end model\n");
    };
    const std::string secondBasis =
        "  begin units\n    timeunits second\n  end units\n";
    const std::string rateAndVolume =
        "    k = 6.02214076e8 [M^-1/second]\n"
        "    Vc = 1 [fL]\n";
    const std::string commonVolume =
        "  begin compartments\n"
        "    cell 3 Vc [fL]\n"
        "    other 3 2 [fL]\n"
        "  end compartments\n";
    const std::vector<std::shared_ptr<bng::ast::Model>> unsupportedModels {
        // A concentration rate cannot infer a volume from unplaced patterns.
        modelFor(secondBasis, rateAndVolume, "",
                 "A() + B()", "C()"),
        // Reactants must share one explicitly declared volume.
        modelFor(secondBasis, rateAndVolume, commonVolume,
                 "A()@cell + B()@other", "C()@cell"),
    };

    for (std::size_t index = 0; index < unsupportedModels.size(); ++index) {
        CAPTURE(index);
        const auto& model = unsupportedModels[index];
        REQUIRE(model != nullptr);
        const bng::compile::CompiledModel compiled(*model);
        REQUIRE(compiled.valid());
        CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
                  .state(bng::compile::Feature::Units) ==
              bng::compile::CapabilityState::Unsupported);
        int traversalLimit = 0;
        std::string unavailableReason;
        auto* system = NFinput::buildSystemFromAst(
            *model, false, 100, false, traversalLimit, {}, &unavailableReason);
        CHECK(system == nullptr);
        CHECK(unavailableReason.find("physical-unit") != std::string::npos);
        delete system;
    }

    // Homobimolecular, compound-parameter, omitted-timeUnits, and non-second
    // time-basis bimolecular rules are now lowered with exact second-basis count hazards.
    const std::vector<std::pair<std::shared_ptr<bng::ast::Model>, double>> supportedModels {
        // Homobimolecular A+A->C with k=6.02214076e8 [M^-1/s], V=1 fL -> k_count=1, sym=0.5
        {modelFor(secondBasis, rateAndVolume, commonVolume,
                  "A()@cell + A()@cell", "C()@cell"), 0.5},
        // Compound parameter k=2*kbase -> k_count=1.0
        {modelFor(secondBasis,
                  "    kbase = 3.01107038e8 [M^-1/second]\n"
                  "    k = 2*kbase [M^-1/second]\n"
                  "    Vc = 1 [fL]\n",
                  commonVolume, "A()@cell + B()@cell", "C()@cell"), 1.0},
        // Omitted timeUnits with explicit [M^-1/second]
        {modelFor("", rateAndVolume, commonVolume,
                  "A()@cell + B()@cell", "C()@cell"), 1.0},
        // Minute time basis converted to seconds: 6.02214076e8 [M^-1/minute] -> 1/60 [item^-1/s]
        {modelFor("  begin units\n    timeunits minute\n  end units\n",
                  "    k = 6.02214076e8 [M^-1/minute]\n"
                  "    Vc = 1 [fL]\n",
                  commonVolume, "A()@cell + B()@cell", "C()@cell"), 1.0 / 60.0},
    };
    for (std::size_t index = 0; index < supportedModels.size(); ++index) {
        CAPTURE(index);
        const auto& [model, expectedBaseRate] = supportedModels[index];
        REQUIRE(model != nullptr);
        CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
                  .state(bng::compile::Feature::Units) ==
              bng::compile::CapabilityState::ExactLowering);
        int traversalLimit = 0;
        auto* system = NFinput::buildSystemFromAst(*model, false, 100, false, traversalLimit);
        REQUIRE(system != nullptr);
        REQUIRE(system->getAllReactions().size() == 1);
        system->prepareForSimulation();
        CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(expectedBaseRate).epsilon(1e-6));
        delete system;
    }
}

TEST_CASE("NFsim physical first-order capability scales time units and compound parameters") {
    const auto modelFor = [](const std::string& unitsBlock,
                             const std::string& parameters,
                             const std::string& reactants,
                             const std::string& products) {
        return bng::parser::parseModel(
            "begin model\n"
            "  setOption(\"units\", \"strict\")\n" + unitsBlock +
            "  setOption(\"NumberPerQuantityUnit\", 6.02214076e23)\n"
            "begin parameters\n" + parameters +
            "end parameters\n"
            "begin compartments\n"
            "  cell 3 1 [fL]\n"
            "end compartments\n"
            "begin molecule types\n"
            "  A()\n"
            "  B()\n"
            "  C()\n"
            "end molecule types\n"
            "begin seed species\n"
            "  A()@cell 10\n"
            "end seed species\n"
            "begin reaction rules\n"
            "  convert: " + reactants + " -> " + products + " k\n"
            "end reaction rules\n"
            "end model\n");
    };
    const std::string secondBasis = "begin units\n  timeunits second\nend units\n";
    const std::vector<std::pair<std::shared_ptr<bng::ast::Model>, double>> supportedModels {
        {modelFor("", "  k = 0.5 [second^-1]\n", "A()@cell", "B()@cell"), 0.5},
        {modelFor(secondBasis,
                  "  kbase = 0.5 [second^-1]\n  k = 2*kbase [second^-1]\n",
                  "A()@cell", "B()@cell"), 1.0},
        {modelFor("begin units\n  timeunits minute\nend units\n",
                  "  k = 30 [minute^-1]\n", "A()@cell", "B()@cell"), 0.5},
        {modelFor("begin units\n  unit ms = 1e-3*second\n  timeunits ms\nend units\n",
                  "  k = 0.002 [ms^-1]\n", "A()@cell", "B()@cell"), 2.0},
    };
    for (std::size_t index = 0; index < supportedModels.size(); ++index) {
        CAPTURE(index);
        const auto& [model, expectedRate] = supportedModels[index];
        REQUIRE(model != nullptr);
        const bng::compile::CompiledModel compiled(*model);
        REQUIRE(compiled.valid());
        const auto capability = bng::compile::capabilitiesFor(
            *model, bng::compile::BackendKind::NFsim);
        CHECK(capability.state(bng::compile::Feature::Units) ==
              bng::compile::CapabilityState::ExactLowering);
        int traversalLimit = 0;
        auto* system = NFinput::buildSystemFromAst(*model, false, 100, false, traversalLimit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        CHECK(system->getReaction(0)->get_a() == Catch::Approx(10.0 * expectedRate).epsilon(1e-6));
        delete system;
    }
}

TEST_CASE("NFsim XML initialization refuses unit-bearing models") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 2 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);

    int traversalLimit = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversalLimit);
    CHECK(xml == nullptr);
    delete xml;
}

TEST_CASE("NFsim rejects rates that reference time-dependent named parameters") {
    for (const std::string rateExpression : {"k", "rate()"}) {
        const std::string functions = rateExpression == "rate()"
            ? "begin functions\n    rate() = k\nend functions\n"
            : "";
        auto model = bng::parser::parseModel(
            "begin model\n"
            "begin parameters\n"
            "    clock_rate time()+1\n"
            "    k 2*clock_rate\n"
            "    static_k 0.5\n"
            "end parameters\n"
            "begin molecule types\n"
            "    A()\n    B()\n"
            "end molecule types\n"
            "begin seed species\n"
            "    A() 10\n"
            "end seed species\n" +
            functions +
            "begin reaction rules\n"
            "    R: A() -> B() " + rateExpression + "\n"
            "end reaction rules\n"
            "end model\n");
        REQUIRE(model != nullptr);

        const bng::compile::CompiledModel compiled(*model);
        REQUIRE(compiled.valid());
        REQUIRE(compiled.parameters().size() == 3);
        CHECK(compiled.parameters()[0].timeDependent);
        CHECK(compiled.parameters()[1].timeDependent);
        CHECK_FALSE(compiled.parameters()[2].timeDependent);
        const auto rejection =
            bng::compile::nfSimTimeDependentRateParameterRejection(compiled);
        REQUIRE(rejection.has_value());
        CHECK(rejection->find("time-dependent") != std::string::npos);
        CHECK(rejection->find("would be frozen at t=0") != std::string::npos);
        const auto capability = bng::compile::capabilitiesFor(
            *model, bng::compile::BackendKind::NFsim);
        CHECK_FALSE(capability.isSupported());
        REQUIRE_FALSE(capability.diagnostics().empty());
        CHECK(capability.diagnostics().back().message.find("time-dependent") !=
              std::string::npos);

        int traversalLimit = 0;
        std::string unavailableReason;
        bool semanticsUnsupported = false;
        auto* direct = NFinput::buildSystemFromAst(
            *model, false, 100, false, traversalLimit, {},
            &unavailableReason, &semanticsUnsupported);
        CHECK(direct == nullptr);
        CHECK(semanticsUnsupported);
        CHECK(unavailableReason.find("time-dependent") != std::string::npos);
        delete direct;

        NFcore::System rawSystem("timed-rate raw-lowering guard", false, 100);
        std::string rawReason;
        traversalLimit = 0;
        CHECK_FALSE(NFinput::addReactionRulesFromCompiled(
            compiled, &rawSystem, false, false, traversalLimit, {}, &rawReason));
        CHECK(rawReason.find("time-dependent") != std::string::npos);
    }
}

TEST_CASE("NFsim raw physical-rate lowering requires a 3D product volume for count rates") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 0.75 [molecule/second]
  end parameters
  begin compartments
    cell 2 1 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.valid());
    CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::Unsupported);

    NFcore::System system("compiled physical-unit 2D guard", false, 100);
    std::map<std::string, double> parameters;
    std::map<std::string, int> allowedStates;
    REQUIRE(NFinput::addOptionsFromCompiled(compiled, &system, false));
    REQUIRE(NFinput::addParametersFromCompiled(compiled, &system, parameters, false));
    REQUIRE(NFinput::addCompartmentsFromCompiled(compiled, &system, false));
    REQUIRE(NFinput::addMoleculeTypesFromCompiled(compiled, &system, allowedStates, false));
    int traversalLimit = 0;
    CHECK_FALSE(NFinput::addReactionRulesFromCompiled(
        compiled, &system, false, false, traversalLimit));
}

TEST_CASE("NFsim physical unit bridge refuses converted rate overflow") {
    auto model = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 1e308 [M/second]
  end parameters
  begin compartments
    cell 3 2 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.valid());
    CHECK(bng::compile::capabilitiesFor(*model, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::Unsupported);

    NFcore::System system("compiled physical-unit overflow guard", false, 100);
    std::map<std::string, double> parameters;
    std::map<std::string, int> allowedStates;
    REQUIRE(NFinput::addOptionsFromCompiled(compiled, &system, false));
    REQUIRE(NFinput::addParametersFromCompiled(compiled, &system, parameters, false));
    REQUIRE(NFinput::addCompartmentsFromCompiled(compiled, &system, false));
    REQUIRE(NFinput::addMoleculeTypesFromCompiled(compiled, &system, allowedStates, false));
    int traversalLimit = 0;
    CHECK_FALSE(NFinput::addReactionRulesFromCompiled(
        compiled, &system, false, false, traversalLimit));
}

TEST_CASE("NFsim AST adapter rejects unsupported physical zero-order contexts") {
    const auto compiledRulesAccepted = [](const bng::compile::CompiledModel& model) {
        NFcore::System system("compiled physical-unit guard", false, 100);
        std::map<std::string, double> parameters;
        std::map<std::string, int> allowedStates;
        if (!NFinput::addOptionsFromCompiled(model, &system, false) ||
            !NFinput::addParametersFromCompiled(model, &system, parameters, false) ||
            !NFinput::addCompartmentsFromCompiled(model, &system, false) ||
            !NFinput::addMoleculeTypesFromCompiled(model, &system, allowedStates, false))
            return std::optional<bool>{};
        int traversalLimit = 0;
        return std::optional<bool>(NFinput::addReactionRulesFromCompiled(
            model, &system, false, false, traversalLimit));
    };

    const auto checkTimeDependentCompartmentVolume = [&](const std::string& source) {
        auto model = bng::parser::parseModel(source);
        REQUIRE(model != nullptr);
        const bng::compile::CompiledModel compiled(*model);
        REQUIRE(compiled.valid());
        REQUIRE(compiled.compartments().size() == 1);
        CHECK(compiled.compartments().front().volume > 0.0);
        CHECK(model->getCompartments().front().isVolumeTimeDependent());
        CHECK(compiled.compartments().front().volumeTimeDependent);
        const auto compiledResult = compiledRulesAccepted(compiled);
        REQUIRE(compiledResult.has_value());
        CHECK_FALSE(*compiledResult);
        int traversalLimit = 0;
        std::string unavailableReason;
        auto* system = NFinput::buildSystemFromAst(
            *model, false, 100, false, traversalLimit, {}, &unavailableReason);
        CHECK(system == nullptr);
        CHECK(unavailableReason.find("physical-unit") != std::string::npos);
        delete system;
    };

    checkTimeDependentCompartmentVolume(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    Vbase = 1 [fL]
    Vrate = 0.1 [fL/second]
    Vdrift = Vrate * time() [fL]
    Vcell = Vbase + Vdrift [fL]
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 Vcell [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");

    checkTimeDependentCompartmentVolume(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    Vbase = 1 [fL]
    Vrate = 0.1 [fL/second]
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 Vbase + Vrate * time() [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");

    // Compound constant physical zero-order rate is now supported with exact conversion.
    auto compoundParameterRate = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    kbase = 0.5e-9 [M/second]
    k = 2 * kbase [M/second]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(compoundParameterRate != nullptr);
    const bng::compile::CompiledModel compiledCompoundParameterRate(*compoundParameterRate);
    REQUIRE(compiledCompoundParameterRate.valid());
    CHECK(bng::compile::capabilitiesFor(
              *compoundParameterRate, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::ExactLowering);
    int compoundTraversalLimit = 0;
    auto* compoundSystem = NFinput::buildSystemFromAst(
        *compoundParameterRate, false, 100, false, compoundTraversalLimit);
    REQUIRE(compoundSystem != nullptr);
    compoundSystem->prepareForSimulation();
    CHECK(compoundSystem->getReaction(0)->get_a() == Catch::Approx(0.602214076).epsilon(1e-6));
    delete compoundSystem;

    auto mixedTypedAndLegacyRates = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "permissive")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
    B()
  end molecule types
  begin seed species
    A()@cell 1
  end seed species
  begin observables
    Molecules countA A()
  end observables
  begin reaction rules
    source: 0 -> A()@cell k
    legacy: 0 -> B()@cell countA()
  end reaction rules
end model
)BNGL");
    REQUIRE(mixedTypedAndLegacyRates != nullptr);
    const bng::compile::CompiledModel compiledMixedRates(*mixedTypedAndLegacyRates);
    REQUIRE(compiledMixedRates.valid());
    CHECK(bng::compile::capabilitiesFor(
              *mixedTypedAndLegacyRates, bng::compile::BackendKind::NFsim)
              .state(bng::compile::Feature::Units) ==
          bng::compile::CapabilityState::Unsupported);
    const auto mixedCompiledResult = compiledRulesAccepted(compiledMixedRates);
    REQUIRE(mixedCompiledResult.has_value());
    CHECK_FALSE(*mixedCompiledResult);

    // Non-second time bases convert cleanly to NFsim's second clock.
    auto nonsecondTimeBasisModel = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin units
    timeunits minute
  end units
  begin parameters
    k = 60e-9 [M/minute]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(nonsecondTimeBasisModel != nullptr);
    int nonsecondTraversalLimit = 0;
    auto* nonsecondSystem = NFinput::buildSystemFromAst(
        *nonsecondTimeBasisModel, false, 100, false, nonsecondTraversalLimit);
    REQUIRE(nonsecondSystem != nullptr);
    nonsecondSystem->prepareForSimulation();
    CHECK(nonsecondSystem->getReaction(0)->get_a() == Catch::Approx(0.602214076).epsilon(1e-6));
    delete nonsecondSystem;

    // Unit-bearing concentration and molecule seeds convert cleanly to counts.
    auto unitSeedModel = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 0.5 [second^-1]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
    B()
  end molecule types
  begin seed species
    A()@cell 1.660538863127e-7 [M]
    B()@cell 12 [molecule]
  end seed species
  begin observables
    Molecules A_obs A()@cell
    Molecules B_obs B()@cell
  end observables
  begin reaction rules
    decay: A()@cell -> 0 k
  end reaction rules
end model
)BNGL");
    REQUIRE(unitSeedModel != nullptr);
    int unitSeedTraversal = 0;
    auto* unitSeedSystem = NFinput::buildSystemFromAst(
        *unitSeedModel, false, 1000, false, unitSeedTraversal);
    REQUIRE(unitSeedSystem != nullptr);
    unitSeedSystem->prepareForSimulation();
    CHECK(unitSeedSystem->getObservableByName("A_obs")->getCount() == 100);
    CHECK(unitSeedSystem->getObservableByName("B_obs")->getCount() == 12);
    CHECK(unitSeedSystem->getReaction(0)->get_a() == Catch::Approx(50.0).epsilon(1e-6));
    delete unitSeedSystem;

    auto timedParameterModel = bng::parser::parseModel(R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    kbase = 1e-9 [M/second]
    kslope = 1e-10 [M/second^2]
    k = kbase + kslope * time() [M/second]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k
  end reaction rules
end model
)BNGL");
    REQUIRE(timedParameterModel != nullptr);
    const bng::compile::CompiledModel typedTimedParameterModel(*timedParameterModel);
    REQUIRE(typedTimedParameterModel.valid());
    CHECK(timedParameterModel->getParameters().isTimeDependent("k"));
    const auto timedRateCompiledResult = compiledRulesAccepted(typedTimedParameterModel);
    REQUIRE(timedRateCompiledResult.has_value());
    CHECK_FALSE(*timedRateCompiledResult);

    int timedTraversalLimit = 0;
    std::string timedUnavailableReason;
    auto* timedSystem = NFinput::buildSystemFromAst(
        *timedParameterModel, false, 100, false, timedTraversalLimit, {},
        &timedUnavailableReason);
    CHECK(timedSystem == nullptr);
    CHECK(timedUnavailableReason.find("physical-unit") != std::string::npos);
    delete timedSystem;

    const std::string prefix = R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k = 1e-9 [M/second]
  end parameters
  begin compartments
    cell 3 1 [fL]
    other 3 2 [fL]
  end compartments
  begin molecule types
    A()
    B()
  end molecule types
)BNGL";
    auto missingVolume = prefix;
    const auto annotatedVolume = missingVolume.find("cell 3 1 [fL]");
    REQUIRE(annotatedVolume != std::string::npos);
    missingVolume.replace(annotatedVolume, std::string("cell 3 1 [fL]").size(),
                          "cell 3 1");
    auto missingBridge = prefix;
    const std::string bridgeOption =
        "  setOption(\"NumberPerQuantityUnit\", 6.02214076e23)\n";
    const auto bridgeOptionOffset = missingBridge.find(bridgeOption);
    REQUIRE(bridgeOptionOffset != std::string::npos);
    missingBridge.erase(bridgeOptionOffset, bridgeOption.size());
    auto twoDimensional = prefix;
    const auto volumeDimension = twoDimensional.find("cell 3 1 [fL]");
    REQUIRE(volumeDimension != std::string::npos);
    twoDimensional.replace(volumeDimension, std::string("cell 3 1 [fL]").size(),
                           "cell 2 1 [fL]");
    auto invalidRateDimension = prefix;
    const auto rateUnit = invalidRateDimension.find("k = 1e-9 [M/second]");
    REQUIRE(rateUnit != std::string::npos);
    invalidRateDimension.replace(rateUnit, std::string("k = 1e-9 [M/second]").size(),
                                 "k = 1e-9 [second]");

    const std::vector<std::string> unsupportedModels {
        // A concentration rate needs an explicit declared product volume.
        missingVolume + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell k
end reaction rules
end model
)BNGL",
        // Physical volume units do not make a two-dimensional surface a volume.
        twoDimensional + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell k
end reaction rules
end model
)BNGL",
        // Typed rate dimensions must match the zero-order rate contract.
        invalidRateDimension + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell k
end reaction rules
end model
)BNGL",
        // Molar rates need an explicit mole-to-item bridge.
        missingBridge + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell k
end reaction rules
end model
)BNGL",
        // Reverse direction has its own molecularity and is outside this slice.
        prefix + R"BNGL(
begin reaction rules
  source: 0 <-> A()@cell k, k
end reaction rules
end model
)BNGL",
        // Non-elementary saturating laws remain outside the direct bridge.
        prefix + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell Sat(k, k)
end reaction rules
end model
)BNGL",
        // Time-dependent rates are not static physical count-rate constants.
        R"BNGL(
begin model
  setOption("units", "strict")
  setOption("NumberPerQuantityUnit", 6.02214076e23)
  begin parameters
    k0 = 1e-9 [M/second^2]
  end parameters
  begin compartments
    cell 3 1 [fL]
  end compartments
  begin molecule types
    A()
  end molecule types
  begin reaction rules
    source: 0 -> A()@cell k0 * time
  end reaction rules
end model
)BNGL",
        // Molar concentration seed without NumberPerQuantityUnit bridge stays refused.
        missingBridge + R"BNGL(
begin seed species
  A()@cell 1 [nM]
end seed species
begin reaction rules
  source: 0 -> A()@cell k
end reaction rules
end model
)BNGL",
        // A single zero-order event cannot place products in two volumes.
        prefix + R"BNGL(
begin reaction rules
  source: 0 -> A()@cell + B()@other k
end reaction rules
end model
)BNGL",
    };

    for (const auto& source : unsupportedModels) {
        CAPTURE(source);
        auto model = bng::parser::parseModel(source);
        REQUIRE(model != nullptr);
        int traversalLimit = 0;
        std::string unavailableReason;
        auto* system = NFinput::buildSystemFromAst(
            *model, false, 100, false, traversalLimit, {}, &unavailableReason);
        CHECK(system == nullptr);
        CHECK(unavailableReason.find("physical-unit") != std::string::npos);
        delete system;
    }
}

TEST_CASE("NFsim AST adapter maps zero-argument functional reaction rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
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
    Molecules B_total B()
end observables
begin functions
    rate k
end functions
begin reaction rules
    A() -> B() rate
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    system->singleStep();
    CHECK(system->getObservableByName("A_total")->getCount() == 0);
    CHECK(system->getObservableByName("B_total")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter preserves source reactant-count rate references") {
    // Source-derived from NFsim's IfTest fixture: reactant_N() is a
    // per-reaction mapping-count value supplied by CompositeFunction, not a
    // model observable or a user-declared global function.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A(x)
    B(x)
end molecule types
begin seed species
    A(x) 3
end seed species
begin functions
    reactant_1()
    rateLaw k*reactant_1()
end functions
begin reaction rules
    A(x) -> B(x) rateLaw()
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    REQUIRE(direct->getCompositeFunctionByName("rateLaw") != nullptr);
    CHECK(direct->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(18.0));
    delete direct;

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Reference name=\"reactant_1\" type=\"Function\"/>") !=
          std::string::npos);
    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    REQUIRE(xmlSystem->getCompositeFunctionByName("rateLaw") != nullptr);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(18.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps the IfTest conditional function rates") {
    // Source-derived from nfsim/test/IfTest/ifTest.bngl and its generated XML:
    // conditional global functions reference a live molecule observable, while
    // the reaction laws multiply the per-reaction reactant-count placeholder.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
end parameters
begin molecule types
    Timer(t~OFF~ON)
    DelayedStartMolecule(p~U~P)
end molecule types
begin seed species
    Timer(t~OFF) 10000
    DelayedStartMolecule(p~U) 10000
end seed species
begin observables
    Molecules Toff Timer(t~OFF)
    Molecules Ton Timer(t~ON)
    Molecules Du DelayedStartMolecule(p~U)
    Molecules Dp DelayedStartMolecule(p~P)
end observables
begin functions
    kDelay() = if(Ton>5000&&Ton<7000,2,0)
    kDeplete() = if(Ton>7000,2,0)
    reactant_1()
end functions
begin reaction rules
    Timer(t~OFF) -> Timer(t~ON) 0.5
    DelayedStartMolecule(p~U) -> DelayedStartMolecule(p~P) reactant_1()*kDelay()
    DelayedStartMolecule(p~P) -> DelayedStartMolecule(p~U) reactant_1()*kDeplete()
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 10000, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 3);
    REQUIRE(direct->getGlobalFunctionByName("kDelay") != nullptr);
    REQUIRE(direct->getGlobalFunctionByName("kDeplete") != nullptr);
    CHECK(direct->getGlobalFunctionByName("kDelay")->getNumOfVarRefs() == 1);
    CHECK(direct->getGlobalFunctionByName("kDelay")->getVarRefName(0) == "Ton");
    CHECK(direct->getGlobalFunctionByName("kDeplete")->getNumOfVarRefs() == 1);
    CHECK(direct->getGlobalFunctionByName("kDeplete")->getVarRefName(0) == "Ton");
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(5000.0));
    CHECK(direct->getReaction(1)->get_a() == Catch::Approx(0.0));
    CHECK(direct->getReaction(2)->get_a() == Catch::Approx(0.0));

    // Exercise both sides of the live Ton thresholds, rather than only the
    // initial false branch, and verify exact seeded parity against native
    // NFsim (now also single-RNG per #124/#125).
    const auto checkIfTestTrajectory = [](NFcore::System* system) {
        // Independent native NFsim d45b7d99cf oracle (v2.0.1, unified RNG),
        // using nfsim/test/IfTest/ifTest.xml, seed 1, and output times
        // 0.5, 1, 2, 3, 5. These exact values are a parity contract, not a
        // tolerance or a replacement for the branch-semantic checks below.
        const std::vector<int> nativeTon{2217, 3969, 6343, 7795, 9194};
        std::size_t checkpoint = 0;
        const auto count = [system](const char* name) {
            return system->getObservableByName(name)->getCount();
        };
        const auto checkConservation = [&count]() {
            CHECK(count("Toff") + count("Ton") == 10000);
            CHECK(count("Du") + count("Dp") == 10000);
        };

        system->seedRNG(1);
        system->stepTo(0.5);
        checkConservation();
        CHECK(count("Ton") == nativeTon[checkpoint++]);
        CHECK(count("Ton") > 0);
        CHECK(count("Ton") < 5000);
        CHECK(count("Du") == 10000);
        CHECK(count("Dp") == 0);
        CHECK(NFcore::FuncFactory::Eval(
                  system->getGlobalFunctionByName("kDelay")->p) ==
              Catch::Approx(0.0));

        system->stepTo(1.0);
        checkConservation();
        CHECK(count("Ton") == nativeTon[checkpoint++]);
        CHECK(count("Ton") > 0);
        CHECK(count("Ton") < 5000);

        system->stepTo(2.0);
        checkConservation();
        CHECK(count("Ton") == nativeTon[checkpoint++]);
        CHECK(count("Ton") > 5000);
        CHECK(count("Ton") < 7000);
        CHECK(NFcore::FuncFactory::Eval(
                  system->getGlobalFunctionByName("kDelay")->p) ==
              Catch::Approx(2.0));
        CHECK(NFcore::FuncFactory::Eval(
                  system->getGlobalFunctionByName("kDeplete")->p) ==
              Catch::Approx(0.0));

        system->stepTo(3.0);
        checkConservation();
        CHECK(count("Ton") == nativeTon[checkpoint++]);
        CHECK(count("Ton") > 7000);
        CHECK(NFcore::FuncFactory::Eval(
                  system->getGlobalFunctionByName("kDelay")->p) ==
              Catch::Approx(0.0));
        CHECK(NFcore::FuncFactory::Eval(
                  system->getGlobalFunctionByName("kDeplete")->p) ==
              Catch::Approx(2.0));

        system->stepTo(5.0);
        checkConservation();
        CHECK(count("Ton") == nativeTon[checkpoint++]);
        CHECK(count("Ton") > 7000);
    };
    checkIfTestTrajectory(direct);
    delete direct;

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Function id=\"kDelay\">") != std::string::npos);
    CHECK(xml.find("if(") != std::string::npos);
    CHECK(xml.find("Ton") != std::string::npos);
    CHECK(xml.find("5000") != std::string::npos);
    CHECK(xml.find("!=0) and (") != std::string::npos);
    CHECK(xml.find("&amp;&amp;") == std::string::npos);
    CHECK(xml.find("&&") == std::string::npos);
    CHECK(xml.find("<Reference name=\"Ton\" type=\"Observable\"/>") !=
          std::string::npos);

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 10000, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 3);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(5000.0));
    CHECK(xmlSystem->getReaction(1)->get_a() == Catch::Approx(0.0));
    CHECK(xmlSystem->getReaction(2)->get_a() == Catch::Approx(0.0));

    checkIfTestTrajectory(xmlSystem);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps dynamic observable reaction rates directly and through XML") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    X()
    B()
end molecule types
begin seed species
    A() 1
    X() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin reaction rules
    X() -> X() + B() k*atotal()
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("__bng3_reaction_rate_RR1") != std::string::npos);
    CHECK(xml.find("<Reference name=\"atotal\" type=\"Observable\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    CHECK(direct->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(2.0));
    direct->addConcentration("A()", 1);
    CHECK(direct->getObservableByName("atotal")->getCount() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(4.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    CHECK(xmlSystem->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(2.0));
    xmlSystem->addConcentration("A()", 1);
    CHECK(xmlSystem->getObservableByName("atotal")->getCount() == 2);
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(4.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter keeps time-dependent reaction rates live") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    X()
end molecule types
begin seed species
    X() 0
end seed species
begin reaction rules
    0 -> X() 1 + time()
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    REQUIRE(direct->getHasTimeDependentFunctions());
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(1.0));
    *direct->getCurrentTimePtr() = 2.5;
    CHECK(direct->getReaction(0)->update_a() == Catch::Approx(3.5));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    REQUIRE(xmlSystem->getHasTimeDependentFunctions());
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(1.0));
    *xmlSystem->getCurrentTimePtr() = 2.5;
    CHECK(xmlSystem->getReaction(0)->update_a() == Catch::Approx(3.5));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps dynamic rates through base global functions") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    base k + atotal
end functions
begin reaction rules
    A() -> B() k * base()
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("__bng3_reaction_rate_RR1") != std::string::npos);
    CHECK(xml.find("<Reference name=\"base\" type=\"Function\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    auto* directRate = direct->getCompositeFunctionByName("__bng3_reaction_rate_1");
    REQUIRE(directRate != nullptr);
    REQUIRE(direct->getGlobalFunctionByName("base") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(6.0));
    direct->addConcentration("A()", 1);
    CHECK(direct->getObservableByName("atotal")->getCount() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(16.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    auto* xmlRate = xmlSystem->getCompositeFunctionByName("__bng3_reaction_rate_RR1");
    REQUIRE(xmlRate != nullptr);
    REQUIRE(xmlSystem->getGlobalFunctionByName("base") != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(6.0));
    xmlSystem->addConcentration("A()", 1);
    CHECK(xmlSystem->getObservableByName("atotal")->getCount() == 2);
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(16.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter expands composite functions in dynamic reaction rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    base k + atotal
    composite base() + 1
    top composite() + 1
end functions
begin reaction rules
    A() -> B() k * top()
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("__bng3_reaction_rate_RR1") != std::string::npos);
    CHECK(xml.find("<Reference name=\"atotal\" type=\"Observable\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getCompositeFunctionByName("top") != nullptr);
    REQUIRE(direct->getCompositeFunctionByName("__bng3_reaction_rate_1") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(10.0));
    direct->addConcentration("A()", 1);
    CHECK(direct->getObservableByName("atotal")->getCount() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(24.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getCompositeFunctionByName("top") != nullptr);
    REQUIRE(xmlSystem->getCompositeFunctionByName("__bng3_reaction_rate_RR1") != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(10.0));
    xmlSystem->addConcentration("A()", 1);
    CHECK(xmlSystem->getObservableByName("atotal")->getCount() == 2);
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(24.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter mixes direct observables with base global reaction rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    base k
end functions
begin reaction rules
    A() -> B() k * base() + atotal()
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("__bng3_reaction_observable_RR1_1") != std::string::npos);
    CHECK(xml.find("<Reference name=\"__bng3_reaction_observable_RR1_1\" type=\"Function\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getCompositeFunctionByName("__bng3_reaction_rate_1") != nullptr);
    REQUIRE(direct->getGlobalFunctionByName("__bng3_reaction_observable_1_1") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(5.0));
    direct->addConcentration("A()", 1);
    CHECK(direct->getObservableByName("atotal")->getCount() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(12.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getCompositeFunctionByName("__bng3_reaction_rate_RR1") != nullptr);
    REQUIRE(xmlSystem->getGlobalFunctionByName("__bng3_reaction_observable_RR1_1") != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(5.0));
    xmlSystem->addConcentration("A()", 1);
    CHECK(xmlSystem->getObservableByName("atotal")->getCount() == 2);
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(12.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps zero-argument composite function rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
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
    Molecules B_total B()
end observables
begin functions
    base k
    rate base() + 1
end functions
begin reaction rules
    A() -> B() rate
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Reference name=\"base\" type=\"Function\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getGlobalFunctionByName("base") != nullptr);
    REQUIRE(system->getCompositeFunctionByName("rate") != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() ==
          NFcore::ReactionClass::OBS_DEPENDENT_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(3.0));
    system->singleStep();
    CHECK(system->getObservableByName("A_total")->getCount() == 0);
    CHECK(system->getObservableByName("B_total")->getCount() == 1);
    delete system;
}

TEST_CASE("NFsim AST adapter maps a scoped local function rate") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    C()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules ctotal C()
end observables
begin functions
    f(x) = k*atotal(x)
end functions
begin reaction rules
    %x::A() -> %x::A() + C() f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getLocalFunctionByName("f") != nullptr);
    REQUIRE(system->getCompositeFunctionByName("f") != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));
    delete system;
}

TEST_CASE("NFsim XML writer wraps a scoped local function rate") {
    // Source-derived from nfsim/test/testSuite/t3.xml: legacy NFsim expects
    // a scoped local function to be called through a composite wrapper
    // (pOn -> _rateLaw1), rather than using the LocalFunction directly as the
    // reaction RateLaw name.  The wrapper keeps the XML interchange path
    // consumable by an independently built native NFsim binary.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = k*atotal(x)
end functions
begin reaction rules
    %x::A() -> %x::A() + B() f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find(
              "<RateLaw id=\"RR1_RateLaw\" type=\"Function\" "
              "totalrate=\"0\" name=\"__bng3_reaction_rate_RR1\"") !=
          std::string::npos);
    CHECK(xml.find(
              "<Function id=\"__bng3_reaction_rate_RR1\" args=\"x\">") !=
          std::string::npos);
    CHECK(xml.find(
              "<Reference name=\"f\" type=\"Function\"/>") !=
          std::string::npos);
    CHECK(xml.find("<Expression>f(x)</Expression>") != std::string::npos);
}

TEST_CASE("NFsim AST adapter maps arithmetic around a scoped local function rate") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = 1*atotal(x)
end functions
begin reaction rules
    %x::A() -> %x::A() + B() k + f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getCompositeFunctionByName("__bng3_reaction_rate_1") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    CHECK(direct->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(3.0));
    delete direct;
}

TEST_CASE("NFsim XML bridge maps arithmetic around a scoped local function rate") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = atotal(x)
end functions
begin reaction rules
    %x::A() -> %x::A() + B() k + f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Function id=\"__bng3_reaction_rate_RR1\"") !=
          std::string::npos);
    CHECK(xml.find("<Argument id=\"x\"/>") != std::string::npos);
    CHECK(xml.find("<Expression>(k + f(x))</Expression>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getCompositeFunctionByName("__bng3_reaction_rate_RR1") != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(3.0));
    delete system;
}

TEST_CASE("NFsim AST adapter maps a bounded nested local function rate") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 2.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    g(x) = k * atotal(x)
    f(x) = g(x) + 1
end functions
begin reaction rules
    %x::A() -> %x::A() + B() f(x)
end reaction rules
    )");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<Reference name=\"g\" type=\"Function\"/>") !=
          std::string::npos);
    CHECK(xml.find(
              "<RateLaw id=\"RR1_RateLaw\" type=\"Function\" "
              "totalrate=\"0\" name=\"f\"") != std::string::npos);
    CHECK(xml.find("__bng3_reaction_rate_RR1") == std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getLocalFunctionByName("g") != nullptr);
    CHECK(direct->getLocalFunctionByName("f") == nullptr);
    REQUIRE(direct->getCompositeFunctionByName("f") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(3.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getLocalFunctionByName("g") != nullptr);
    CHECK(xmlSystem->getLocalFunctionByName("f") == nullptr);
    REQUIRE(xmlSystem->getCompositeFunctionByName("f") != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(3.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter updates time-dependent local rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = k + atotal(x) + time()
end functions
begin reaction rules
    %x::A() -> %x::A() + B() f(x)
end reaction rules
)");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getLocalFunctionByName("f") != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    REQUIRE(system->getHasTimeDependentFunctions());
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0));

    *system->getCurrentTimePtr() = 2.5;
    CHECK(system->getReaction(0)->update_a() == Catch::Approx(4.5));
    delete system;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getLocalFunctionByName("f") != nullptr);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(2.0));
    *xmlSystem->getCurrentTimePtr() = 2.5;
    CHECK(xmlSystem->getReaction(0)->update_a() == Catch::Approx(4.5));
    delete xmlSystem;
}

TEST_CASE("NFsim Species observables refresh dependent reaction rates") {
    // Source-derived from nfsim/test/Issue86/issue86.bngl: Species and
    // Molecules observables feed separate synthesis rates, and degrading one
    // A species must refresh both functional propensities immediately.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k_deg 0.01
    k_prod 1.0
end parameters
begin molecule types
    A()
    Ps()
    Pm()
end molecule types
begin seed species
    A() 100
    Ps() 0
    Pm() 0
end seed species
begin observables
    Species Sobs A()
    Molecules Mobs A()
    Molecules Ps_n Ps()
    Molecules Pm_n Pm()
end observables
begin functions
    fs() = k_prod*Sobs
    fm() = k_prod*Mobs
end functions
begin reaction rules
    Rdeg: A() -> 0 k_deg
    Rps: 0 -> Ps() fs()
    Rpm: 0 -> Pm() fm()
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();

    auto* degradation = system->getReaction(0);
    auto* productionPs = system->getReaction(1);
    auto* productionPm = system->getReaction(2);
    REQUIRE(degradation != nullptr);
    REQUIRE(productionPs != nullptr);
    REQUIRE(productionPm != nullptr);
    CHECK(system->getObservableByName("Sobs")->getCount() == 100);
    CHECK(system->getObservableByName("Mobs")->getCount() == 100);
    CHECK(productionPs->get_a() == Catch::Approx(100.0));
    CHECK(productionPm->get_a() == Catch::Approx(100.0));

    degradation->fire(0.0);

    CHECK(system->getObservableByName("Sobs")->getCount() == 99);
    CHECK(system->getObservableByName("Mobs")->getCount() == 99);
    CHECK(productionPs->get_a() == Catch::Approx(99.0));
    CHECK(productionPm->get_a() == Catch::Approx(99.0));
    delete system;
}

TEST_CASE("NFsim equilibrate uses the absolute current time") {
    // Source-derived from NFsim afad408606ee3e8f579ff50269d266bc66dae0b2:
    // equilibrate receives a duration but must advance from the system's
    // current absolute clock before restoring that clock.
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 100.0
end parameters
begin molecule types
    B()
end molecule types
begin seed species
    B() 0
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    R: 0 -> B() k
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 1000, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->seedRNG(1);
    system->prepareForSimulation();

    system->stepTo(1.0);
    const auto before = system->getObservableByName("B_total")->getCount();
    system->equilibrate(0.25);

    CHECK(system->getCurrentTime() == Catch::Approx(1.0));
    CHECK(system->getObservableByName("B_total")->getCount() > before);
    delete system;
}

TEST_CASE("NFsim AST adapter maps time-backed local TFUN rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = TFUN([0, 1], [2, 4], time) + atotal(x)
end functions
begin reaction rules
    %x::A() -> %x::A() + B() f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"TFUN\"") != std::string::npos);
    CHECK(xml.find("__TFUN_VAL__") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getLocalFunctionByName("f") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    REQUIRE(direct->getHasTimeDependentFunctions());
    direct->prepareForSimulation();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(3.0));
    *direct->getCurrentTimePtr() = 0.5;
    CHECK(direct->getReaction(0)->update_a() == Catch::Approx(4.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getLocalFunctionByName("f") != nullptr);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(3.0));
    *xmlSystem->getCurrentTimePtr() = 0.5;
    CHECK(xmlSystem->getReaction(0)->update_a() == Catch::Approx(4.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps observable-backed local TFUN rates") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A()
    X()
    B()
end molecule types
begin seed species
    A() 1
    X() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = TFUN([0, 1, 2], [2, 4, 6], atotal)
end functions
begin reaction rules
    %x::X() -> %x::X() + B() f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"TFUN\"") != std::string::npos);
    CHECK(xml.find("ctrName=\"atotal\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    auto* directLocal = direct->getLocalFunctionByName("f");
    REQUIRE(directLocal != nullptr);
    direct->prepareForSimulation();
    CHECK(directLocal->getCounterValue() == Catch::Approx(1.0));
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(4.0));
    direct->addConcentration("A()", 1);
    CHECK(direct->getObservableByName("atotal")->getCount() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(6.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    auto* xmlLocal = xmlSystem->getLocalFunctionByName("f");
    REQUIRE(xmlLocal != nullptr);
    xmlSystem->prepareForSimulation();
    CHECK(xmlLocal->getCounterValue() == Catch::Approx(1.0));
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(4.0));
    xmlSystem->addConcentration("A()", 1);
    CHECK(xmlSystem->getObservableByName("atotal")->getCount() == 2);
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(6.0));
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps function-counter TFUN rates") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin functions
    base k
    f() = TFUN([0, 1, 2], [2, 4, 6], base)
end functions
begin reaction rules
    A() -> A() + B() f()
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"TFUN\"") != std::string::npos);
    CHECK(xml.find("ctrName=\"base\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    CHECK(direct->getLocalFunctionByName("f") == nullptr);
    auto* directComposite = direct->getCompositeFunctionByName("f");
    REQUIRE(directComposite != nullptr);
    REQUIRE(direct->getGlobalFunctionByName("base") != nullptr);
    REQUIRE(direct->getAllReactions().size() == 1);
    direct->prepareForSimulation();
    CHECK(directComposite->getCounterValue() == Catch::Approx(1.0));
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(4.0));
    direct->setParameter("k", 2.0);
    direct->updateSystemWithNewParameters();
    CHECK(directComposite->getCounterValue() == Catch::Approx(2.0));
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(6.0));
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    CHECK(xmlSystem->getLocalFunctionByName("f") == nullptr);
    auto* xmlComposite = xmlSystem->getCompositeFunctionByName("f");
    REQUIRE(xmlComposite != nullptr);
    REQUIRE(xmlSystem->getGlobalFunctionByName("base") != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 1);
    xmlSystem->prepareForSimulation();
    CHECK(xmlComposite->getCounterValue() == Catch::Approx(1.0));
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(4.0));
    xmlSystem->setParameter("k", 2.0);
    xmlSystem->updateSystemWithNewParameters();
    CHECK(xmlComposite->getCounterValue() == Catch::Approx(2.0));
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(6.0));
    delete xmlSystem;

    // A DOR rule whose composite rate takes a tagged molecule argument but
    // reads no local function is rejected by upstream NFsim so molecule rates
    // cannot go silently stale.
    auto taggedNoLocal = bng::parser::parseModel(R"(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin functions
    base k
    f(x) = TFUN([0, 1, 2], [2, 4, 6], base)
end functions
begin reaction rules
    %x::A() -> %x::A() + B() f(x)
end reaction rules
)");
    REQUIRE(taggedNoLocal != nullptr);
    suggestedTraversalLimit = 0;
    CHECK(NFinput::buildSystemFromAst(
              *taggedNoLocal, false, 100, false, suggestedTraversalLimit) == nullptr);
    suggestedTraversalLimit = 0;
    CHECK(NFinput::initializeFromModel(
              static_cast<void*>(taggedNoLocal.get()), false, 100, false,
              suggestedTraversalLimit) == nullptr);
}

TEST_CASE("NFsim AST adapter maps a legacy molecule-label local scope") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules atotal A()
end observables
begin functions
    f(x) = atotal(x)
end functions
begin reaction rules
    A()%x -> A()%x f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter maps species-scoped local rates") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(b~u~p)
    I(i)
end molecule types
begin seed species
    A(b~u!1).I(i!1) 1
end seed species
begin observables
    Molecules I_total I()
    Molecules A_phosphorylated A(b~p!?)
end observables
begin functions
    f(x) = I_total(x)
end functions
begin reaction rules
    %x::A(b~u!1).I(i!1) -> %x::A(b~p!1).I(i!1) f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<ReactantPattern id=\"RR1_RP1\" label=\"x\">") !=
          std::string::npos);
    CHECK(xml.find("<Argument id=\"x\" type=\"ObjectReference\" value=\"RR1_RP1\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* directSystem = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(directSystem != nullptr);
    REQUIRE(directSystem->getAllReactions().size() == 1);
    directSystem->prepareForSimulation();
    CHECK(directSystem->getReaction(0)->get_a() == Catch::Approx(1.0));
    directSystem->singleStep();
    CHECK(directSystem->getObservableByName("A_phosphorylated")->getCount() == 1);
    delete directSystem;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    xmlSystem->prepareForSimulation();
    CHECK(xmlSystem->getReaction(0)->get_a() == Catch::Approx(1.0));
    xmlSystem->singleStep();
    CHECK(xmlSystem->getObservableByName("A_phosphorylated")->getCount() == 1);
    delete xmlSystem;
}

TEST_CASE("NFsim compiled lowering treats a leading single-colon label as species scope") {
    auto model = bng::parser::parseModel(R"(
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
    %x:A(s~u!1).I(i!1) -> A(s~p!1).I(i!1) f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto* scope = compiled.rules().front().forward().findLocalScope("x");
    REQUIRE(scope != nullptr);
    CHECK(scope->kind == bng::compile::LocalScopeKind::Species);
    CHECK(scope->patternIndex == 0);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim compiled lowering keeps molecule suffix labels molecule-scoped") {
    auto model = bng::parser::parseModel(R"(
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
    A%x(s~u!1).I(i!1) -> A%x(s~p!1).I(i!1) f(x)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto* scope = compiled.rules().front().forward().findLocalScope("x");
    REQUIRE(scope != nullptr);
    CHECK(scope->kind == bng::compile::LocalScopeKind::Molecule);
    REQUIRE(scope->moleculeOccurrence.has_value());
    CHECK(*scope->moleculeOccurrence == 0);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(0.0));
    delete system;
}

TEST_CASE("NFsim compiled lowering binds a non-root molecule suffix scope by occurrence") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(x)
    B(y)
end molecule types
begin seed species
    A(x!1).B(y!1) 100
end seed species
begin observables
    Molecules BoundB B(y!+)
end observables
begin functions
    f(v) = BoundB(v)
end functions
begin reaction rules
    A(x!1).B%v(y!1) -> A(x) + B%v(y) f(v)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto* scope = compiled.rules().front().forward().findLocalScope("v");
    REQUIRE(scope != nullptr);
    CHECK(scope->kind == bng::compile::LocalScopeKind::Molecule);
    REQUIRE(scope->moleculeOccurrence.has_value());
    CHECK(*scope->moleculeOccurrence == 1);

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find(
              "<Argument id=\"v\" type=\"ObjectReference\" value=\"RR1_RP1_M2\"/>") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() > 0.0);
    delete system;
}

TEST_CASE("NFsim compiled lowering still refuses suffix scopes on population-rooted reactants") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    P() population
    B(y)
    C(x)
end molecule types
begin seed species
    P() 10
    B(y!1).C(x!1) 100
end seed species
begin observables
    Molecules BoundB B(y!+)
end observables
begin functions
    f(v) = BoundB(v)
end functions
begin reaction rules
    P().B%v(y!1).C(x!1) -> P() + B%v(y) + C(x) f(v)
end reaction rules
)");

    REQUIRE(model != nullptr);
    std::ostringstream diagnostics;
    auto* previousErrorBuffer = std::cerr.rdbuf(diagnostics.rdbuf());
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    std::cerr.rdbuf(previousErrorBuffer);

    CHECK(system == nullptr);
    CHECK(diagnostics.str().find(
              "local functions cannot scope population reactants") != std::string::npos);
    delete system;
}

TEST_CASE("NFsim compiled composite rates bind suffix scopes by molecule occurrence") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(x)
    B(y)
end molecule types
begin seed species
    A(x!1).B(y!1) 1
end seed species
begin observables
    Molecules BoundB B(y!+)
    Molecules FreeA A(x)
end observables
begin functions
    f(v) = BoundB(v)
end functions
begin reaction rules
    A(x!1).B%v(y!1) -> A(x) + B%v(y) f(v) + FreeA
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getCompositeFunctionByName("__bng3_reaction_rate_1") != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() > 0.0);
    delete system;
}

TEST_CASE("NFsim compiled lowering keeps species scopes anchored to the reactant root") {
    auto model = bng::parser::parseModel(R"(
begin molecule types
    A(x)
    B(y)
end molecule types
begin seed species
    A(x!1).B(y!1) 1
end seed species
begin observables
    Molecules BoundB B(y!+)
end observables
begin functions
    f(v) = BoundB(v)
end functions
begin reaction rules
    %v:A(x!1).B(y!1) -> A(x) + B(y) f(v)
end reaction rules
)");

    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto* scope = compiled.rules().front().forward().findLocalScope("v");
    REQUIRE(scope != nullptr);
    CHECK(scope->kind == bng::compile::LocalScopeKind::Species);
    CHECK_FALSE(scope->moleculeOccurrence.has_value());

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() > 0.0);
    delete system;
}

TEST_CASE("NFsim AST adapter enforces reactant include and exclude filters") {
    const auto makeModel = [](const std::string& modifier) {
        std::string source = R"BNG(
begin molecule types
    A(b)
    I(i)
    B()
end molecule types
begin seed species
    A(b!1).I(i!1) 1
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    A(b!+) -> A(b!+) + B() 1 __MODIFIER__
end reaction rules
)BNG";
        const auto marker = source.find("__MODIFIER__");
        source.replace(marker, std::string("__MODIFIER__").size(), modifier);
        return bng::parser::parseModel(source);
    };

    auto excludedModel = makeModel("exclude_reactants(1,I())");
    REQUIRE(excludedModel != nullptr);
    int suggestedTraversalLimit = 0;
    auto* excludedSystem = NFinput::buildSystemFromAst(
        *excludedModel, false, 100, false, suggestedTraversalLimit);
    REQUIRE(excludedSystem != nullptr);
    excludedSystem->prepareForSimulation();
    CHECK(excludedSystem->getObservableByName("B_total")->getCount() == 0);
    excludedSystem->singleStep();
    CHECK(excludedSystem->getObservableByName("B_total")->getCount() == 0);
    delete excludedSystem;

    auto includedModel = makeModel("include_reactants(1,I())");
    REQUIRE(includedModel != nullptr);
    suggestedTraversalLimit = 0;
    auto* includedSystem = NFinput::buildSystemFromAst(
        *includedModel, false, 100, false, suggestedTraversalLimit);
    REQUIRE(includedSystem != nullptr);
    includedSystem->prepareForSimulation();
    CHECK(includedSystem->getObservableByName("B_total")->getCount() == 0);
    includedSystem->singleStep();
    CHECK(includedSystem->getObservableByName("B_total")->getCount() == 1);
    delete includedSystem;
}

TEST_CASE("NFsim XML bridge preserves reactant filters") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A(b)
    I(i)
    B()
end molecule types
begin seed species
    A(b!1).I(i!1) 1
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    A(b!+) -> A(b!+) + B() 1 exclude_reactants(1,I())
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<ListOfExcludeReactants id=\"RR1_RP1\">") != std::string::npos);
    CHECK(xml.find("<Pattern id=\"RR1_RP1_P1\">") != std::string::npos);
    CHECK(xml.find("name=\"I\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("B_total")->getCount() == 0);
    system->singleStep();
    CHECK(system->getObservableByName("B_total")->getCount() == 0);
    delete system;
}

TEST_CASE("NFsim AST adapter enforces bounded product filters") {
    const auto makeModel = [](const std::string& modifier) {
        std::string source = R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    A() -> B() 1 __MODIFIER__
end reaction rules
)BNG";
        const auto marker = source.find("__MODIFIER__");
        source.replace(marker, std::string("__MODIFIER__").size(), modifier);
        return bng::parser::parseModel(source);
    };

    auto includedModel = makeModel("include_products(1,B())");
    REQUIRE(includedModel != nullptr);
    const auto includedXml = bng::io::XmlWriter::write(*includedModel);
    CHECK(includedXml.find("<ListOfIncludeProducts id=\"RR1_PP1\">") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* includedDirect = NFinput::buildSystemFromAst(
        *includedModel, false, 100, false, suggestedTraversalLimit);
    REQUIRE(includedDirect != nullptr);
    REQUIRE(includedDirect->getAllReactions().size() == 1);
    includedDirect->prepareForSimulation();
    includedDirect->singleStep();
    CHECK(includedDirect->getObservableByName("B_total")->getCount() == 1);
    delete includedDirect;

    suggestedTraversalLimit = 0;
    auto* includedXmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(includedModel.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(includedXmlSystem != nullptr);
    REQUIRE(includedXmlSystem->getAllReactions().size() == 1);
    includedXmlSystem->prepareForSimulation();
    includedXmlSystem->singleStep();
    CHECK(includedXmlSystem->getObservableByName("B_total")->getCount() == 1);
    delete includedXmlSystem;

    auto excludedModel = makeModel("exclude_products(1,B())");
    REQUIRE(excludedModel != nullptr);

    suggestedTraversalLimit = 0;
    auto* excludedDirect = NFinput::buildSystemFromAst(
        *excludedModel, false, 100, false, suggestedTraversalLimit);
    REQUIRE(excludedDirect != nullptr);
    CHECK(excludedDirect->getAllReactions().empty());
    delete excludedDirect;

    suggestedTraversalLimit = 0;
    auto* excludedXmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(excludedModel.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(excludedXmlSystem != nullptr);
    REQUIRE(excludedXmlSystem->getAllReactions().size() == 1);
    excludedXmlSystem->prepareForSimulation();
    excludedXmlSystem->singleStep();
    CHECK(excludedXmlSystem->getObservableByName("B_total")->getCount() == 0);
    delete excludedXmlSystem;
}

TEST_CASE("NFsim AST adapter swaps bounded filters for reversible rules") {
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k_forward 1.0
    k_reverse 1.0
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
    Molecules B_total B()
end observables
begin reaction rules
    A() <-> B() k_forward, k_reverse include_reactants(1,A())
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("<ListOfIncludeReactants id=\"RR1_RP1\">") !=
          std::string::npos);
    CHECK(xml.find("<ListOfIncludeProducts id=\"RR1r_PP1\">") !=
          std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit);
    REQUIRE(direct != nullptr);
    REQUIRE(direct->getAllReactions().size() == 2);
    direct->prepareForSimulation();
    direct->singleStep();
    CHECK(direct->getObservableByName("A_total")->getCount() == 0);
    CHECK(direct->getObservableByName("B_total")->getCount() == 1);
    direct->singleStep();
    CHECK(direct->getObservableByName("A_total")->getCount() == 1);
    CHECK(direct->getObservableByName("B_total")->getCount() == 0);
    delete direct;

    suggestedTraversalLimit = 0;
    auto* xmlSystem = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(xmlSystem != nullptr);
    REQUIRE(xmlSystem->getAllReactions().size() == 2);
    xmlSystem->prepareForSimulation();
    xmlSystem->singleStep();
    CHECK(xmlSystem->getObservableByName("A_total")->getCount() == 0);
    CHECK(xmlSystem->getObservableByName("B_total")->getCount() == 1);
    xmlSystem->singleStep();
    CHECK(xmlSystem->getObservableByName("A_total")->getCount() == 1);
    CHECK(xmlSystem->getObservableByName("B_total")->getCount() == 0);
    delete xmlSystem;
}

TEST_CASE("NFsim AST adapter maps a bounded FunctionProduct rate") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    %x::A() + %y::B() -> %x::A() + %y::B() FunctionProduct("fA(x)", "fB(y)")
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 1);
    const auto& rate = model->getReactionRules().front().getRates().front();
    REQUIRE(rate.name() == "functionproduct");
    REQUIRE(rate.args().size() == 2);
    CHECK(rate.args()[0].name() == "fA");
    CHECK(rate.args()[1].name() == "fB");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter rejects product-side FunctionProduct scopes") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    L(s)
    R(s)
end molecule types
begin seed species
    L(s!1).R(s!1) 1
end seed species
begin observables
    Molecules rtotal R()
end observables
begin functions
    count(x) = rtotal(x)
end functions
begin reaction rules
    L(s!1).R(s!1) -> L(s!+)%x + R(s)%y FunctionProduct("count(x)", "count(y)")
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    std::string unavailableReason;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, suggestedTraversalLimit, {},
        &unavailableReason);
    CHECK(system == nullptr);
    CHECK_FALSE(unavailableReason.empty());
    CHECK(unavailableReason.find("stage 'reaction rules'") !=
          std::string::npos);
    delete system;
}

TEST_CASE("NFsim AST adapter maps a raw local-function product rate") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    %x::A() + %y::B() -> %x::A() + %y::B() fA(x)*fB(y)
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 1);
    const auto& rate = model->getReactionRules().front().getRates().front();
    REQUIRE(rate.kind() == bng::ast::ExpressionKind::Binary);
    CHECK(rate.name() == "*");
    REQUIRE(rate.args().size() == 2);
    CHECK(rate.args()[0].name() == "fA");
    CHECK(rate.args()[1].name() == "fB");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter maps legacy-tagged raw local-function products") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    A%x() + B%y() -> A%x() + B%y() fA(x)*fB(y)
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    REQUIRE(model->getReactionRules().size() == 1);
    const auto& rule = model->getReactionRules().front();
    REQUIRE(rule.getReactants().size() == 2);
    CHECK(rule.getReactants()[0] == "A%x()");
    CHECK(rule.getReactants()[1] == "B%y()");

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim XML bridge preserves raw local-function products") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    A%x() + B%y() -> A%x() + B%y() fA(x)*fB(y)
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"FunctionProduct\"") != std::string::npos);
    CHECK(xml.find("name1=\"fA\"") != std::string::npos);
    CHECK(xml.find("name2=\"fB\"") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim XML bridge reads legacy composite DOR2 rate laws") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    A%x() + B%y() -> A%x() + B%y() fA(x)*fB(y)
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    auto xml = bng::io::XmlWriter::write(*model);
    const auto rateStart = xml.find("        <RateLaw id=\"RR1_RateLaw\"");
    REQUIRE(rateStart != std::string::npos);
    const std::string rateEndMarker = "        </RateLaw>\n";
    const auto rateEnd = xml.find(rateEndMarker, rateStart);
    REQUIRE(rateEnd != std::string::npos);
    const std::string legacyRate = R"XML(        <RateLaw id="RR1_RateLaw" type="Function" name="_rateLaw1" totalrate="0">
          <ListOfArguments>
            <Argument id="x" type="ObjectReference" value="RR1_RP1_M1"/>
            <Argument id="y" type="ObjectReference" value="RR1_RP2_M1"/>
          </ListOfArguments>
        </RateLaw>
)XML";
    xml.replace(rateStart, rateEnd + rateEndMarker.size() - rateStart, legacyRate);

    const auto functionsEnd = xml.find("    </ListOfFunctions>");
    REQUIRE(functionsEnd != std::string::npos);
    const std::string legacyComposite = R"XML(      <Function id="_rateLaw1">
        <ListOfArguments>
          <Argument id="x"/>
          <Argument id="y"/>
        </ListOfArguments>
        <ListOfReferences>
          <Reference name="fA" type="Function"/>
          <Reference name="fB" type="Function"/>
          <Reference name="x" type="Local"/>
          <Reference name="y" type="Local"/>
        </ListOfReferences>
        <Expression>fA(x)*fB(y)</Expression>
      </Function>
)XML";
    xml.insert(functionsEnd, legacyComposite);

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-legacy-dor2-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromXML(
        xmlPath.string(), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
}

TEST_CASE("NFsim XML bridge preserves bounded FunctionProduct rates") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
    B() 1
end seed species
begin observables
    Molecules atotal A()
    Molecules btotal B()
end observables
begin functions
    fA(x) = atotal(x)
    fB(y) = btotal(y)
end functions
begin reaction rules
    A()%x + B()%y -> A()%x + B()%y FunctionProduct("fA(x)", "fB(y)")
end reaction rules
)BNG");

    REQUIRE(model != nullptr);
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("type=\"FunctionProduct\"") != std::string::npos);
    CHECK(xml.find("name1=\"fA\"") != std::string::npos);
    CHECK(xml.find("name2=\"fB\"") != std::string::npos);
    CHECK(xml.find("<ListOfArguments1>") != std::string::npos);
    CHECK(xml.find("<ListOfArguments2>") != std::string::npos);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
    system->prepareForSimulation();
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    delete system;
}

TEST_CASE("NFsim AST adapter expands direct Arrhenius binding with energy patterns") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gbind 1.0
    RT 1.0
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
    A(b!1).B(a!1) Gbind
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    CHECK(system->getEnergyFunction()->getNumPatterns() == 1);
    REQUIRE(system->getAllReactions().size() == 2);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(std::exp(-0.5)));
    CHECK(system->getReaction(1)->getBaseRate() == Catch::Approx(std::exp(0.5)));
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim AST adapter preserves Arrhenius multiplicity on symmetric sites") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gbind 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,b)
    B(a)
end molecule types
begin seed species
    A(b,b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1).B(a!1) Gbind
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    // Both equivalent A sites are distinct reaction classes.  Collapsing them
    // changes the stochastic binding law for a symmetric molecule.
    REQUIRE(system->getAllReactions().size() == 4);
    for (std::size_t reactionIndex = 0;
         reactionIndex < system->getAllReactions().size(); reactionIndex += 2) {
        CHECK(system->getReaction(reactionIndex)->getBaseRate() ==
              Catch::Approx(std::exp(-0.5)));
        CHECK(system->getReaction(reactionIndex + 1)->getBaseRate() ==
              Catch::Approx(std::exp(0.5)));
    }
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim AST adapter expands direct Arrhenius state changes") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gup 1.0
    Gdn 0.0
    RT 1.0
end parameters
begin molecule types
    A(conf~dn~up)
end molecule types
begin seed species
    A(conf~dn) 1
end seed species
begin energy patterns
    A(conf~up) Gup
    A(conf~dn) Gdn
end energy patterns
begin reaction rules
    A(conf~dn) <-> A(conf~up) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    CHECK(system->getEnergyFunction()->getNumPatterns() == 2);
    REQUIRE(system->getAllReactions().size() == 2);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(std::exp(-0.5)));
    CHECK(system->getReaction(1)->getBaseRate() == Catch::Approx(std::exp(0.5)));
    CHECK(suggestedTraversalLimit >= 1);
    delete system;
}

TEST_CASE("NFsim AST adapter expands one-way direct Arrhenius binding") {
    // BNG2 2.9.3 expands this unidirectional rule to one forward network
    // reaction with exp(-(Ea + phi*Gbind)); it does not synthesize a reverse
    // reaction. Keep that source-derived directionality contract explicit.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.25
    Ea 0.0
    Gbind 1.0
    RT 1.0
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
    A(b!1).B(a!1) Gbind
end energy patterns
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(std::exp(-0.25)));
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim AST adapter expands one-way direct Arrhenius state changes") {
    // BNG2 2.9.3 emits one forward reaction for this rule with
    // exp(-(Ea + phi*(Gup-Gdn))); no reverse direction is implicit.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.25
    Ea 0.0
    Gup 1.0
    Gdn 0.0
    RT 1.0
end parameters
begin molecule types
    A(conf~dn~up)
end molecule types
begin seed species
    A(conf~dn) 1
end seed species
begin energy patterns
    A(conf~up) Gup
    A(conf~dn) Gdn
end energy patterns
begin reaction rules
    A(conf~dn) -> A(conf~up) Arrhenius(phi,Ea)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getEnergyFunction() != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(std::exp(-0.25)));
    CHECK(suggestedTraversalLimit >= 1);
    delete system;
}

TEST_CASE("NFsim AST adapter retains materialized expansion for non-factorized contexts") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Ea 0.0
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x,s~0~1)
end molecule types
begin seed species
    A(b,c!1).C(x!1,s~1) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2,s~1) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 4);
    CHECK(system->getReaction(0)->getBaseRate() == Catch::Approx(1.0));
    CHECK(system->getReaction(1)->getBaseRate() == Catch::Approx(1.0));
    CHECK(system->getReaction(2)->getBaseRate() == Catch::Approx(std::exp(-0.5)));
    CHECK(system->getReaction(3)->getBaseRate() == Catch::Approx(std::exp(0.5)));
    delete system;
}

TEST_CASE("NFsim energy function exposes compact binding context") {
    NFcore::EnergyFunction energy(0.5, 1.0);

    NFcore::EnergyPatternInfo pattern;
    pattern.id = "A_context_B";
    pattern.energyValue = 2.0;

    NFcore::EpMolecule moleculeA;
    moleculeA.typeName = "A";
    moleculeA.xmlId = "a";
    moleculeA.components.push_back({"b", "b", true, ""});
    moleculeA.components.push_back({"c", "c", true, ""});

    NFcore::EpMolecule moleculeB;
    moleculeB.typeName = "B";
    moleculeB.xmlId = "b";
    moleculeB.components.push_back({"a", "a", true, ""});

    NFcore::EpMolecule moleculeC;
    moleculeC.typeName = "C";
    moleculeC.xmlId = "c";
    moleculeC.components.push_back({"x", "x", true, ""});

    pattern.molecules = {moleculeA, moleculeB, moleculeC};
    pattern.bonds.push_back({0, 0, 1, 0});
    pattern.bonds.push_back({0, 1, 2, 0});
    energy.addEnergyPattern(pattern);

    NFcore::EnergyBindingContext context;
    REQUIRE(energy.getBindingContext("A", "b", "B", "a", context));
    CHECK(context.baseEnergy == Catch::Approx(0.0));
    REQUIRE(context.conditions.size() == 1);
    CHECK(context.conditions.front().reactantIdx == 0);
    CHECK(context.conditions.front().molType == "A");
    CHECK(context.conditions.front().compName == "c");
    CHECK(context.conditions.front().partnerType == "C");
    CHECK(context.conditions.front().partnerComp == "x");
    REQUIRE(context.conditionalTerms.size() == 1);
    CHECK(context.conditionalTerms.front().energyValue == Catch::Approx(2.0));
    CHECK(context.conditionalTerms.front().conditionMask == 1);
}

TEST_CASE("NFsim energy function rejects non-factorized compact contexts") {
    NFcore::EnergyFunction energy(0.5, 1.0);

    NFcore::EnergyPatternInfo pattern;
    pattern.id = "A_duplicate_context_B";
    pattern.energyValue = 1.0;

    NFcore::EpMolecule firstA;
    firstA.typeName = "A";
    firstA.xmlId = "a1";
    firstA.components.push_back({"b", "b", true, ""});

    NFcore::EpMolecule secondA;
    secondA.typeName = "A";
    secondA.xmlId = "a2";
    secondA.components.push_back({"c", "c", true, ""});

    NFcore::EpMolecule moleculeB;
    moleculeB.typeName = "B";
    moleculeB.xmlId = "b";
    moleculeB.components.push_back({"a", "a1", true, ""});

    NFcore::EpMolecule moleculeC;
    moleculeC.typeName = "C";
    moleculeC.xmlId = "c";
    moleculeC.components.push_back({"x", "x", true, ""});

    pattern.molecules = {firstA, secondA, moleculeB, moleculeC};
    pattern.bonds.push_back({0, 0, 2, 0});
    pattern.bonds.push_back({1, 0, 3, 0});
    energy.addEnergyPattern(pattern);

    NFcore::EnergyBindingContext context;
    CHECK_FALSE(energy.getBindingContext("A", "b", "B", "a", context));
    CHECK(context.conditionalTerms.empty());
}

TEST_CASE("NFsim EnergyFunction expands source-derived Arrhenius rules") {
    // Source-derived from NFsim f63d676 (test_energyPattern): the public
    // EnergyFunction contract must retain pattern storage and calculate the
    // forward/reverse Arrhenius rates for binding and state-change rules.
    NFcore::EnergyFunction energy(0.5, 1.0);
    CHECK(energy.getPhi() == Catch::Approx(0.5));
    CHECK(energy.getRT() == Catch::Approx(1.0));
    CHECK(energy.getNumPatterns() == 0);

    NFcore::EnergyPatternInfo bindingPattern;
    bindingPattern.id = "EP1";
    bindingPattern.energyValue = -5.0;

    NFcore::EpMolecule moleculeA;
    moleculeA.typeName = "A";
    moleculeA.xmlId = "m1";
    moleculeA.components.push_back({"b", "m2", true, ""});

    NFcore::EpMolecule moleculeB;
    moleculeB.typeName = "B";
    moleculeB.xmlId = "m2";
    moleculeB.components.push_back({"a", "m1", true, ""});

    bindingPattern.molecules = {moleculeA, moleculeB};
    bindingPattern.bonds.push_back({0, 0, 1, 0});
    energy.addEnergyPattern(bindingPattern);

    CHECK(energy.getNumPatterns() == 1);
    CHECK(energy.getPattern(0).id == "EP1");

    const auto bindingRules = energy.expandBindingRule(
        "Rxn1", 10.0, 0.5, "A", "b", "B", "a");
    REQUIRE(bindingRules.size() == 2);
    CHECK(bindingRules[0].name == "Rxn1_fwd");
    CHECK(bindingRules[0].isForward);
    CHECK(bindingRules[0].deltaG == Catch::Approx(-5.0));
    CHECK(bindingRules[0].rate == Catch::Approx(std::exp(-7.5)));
    CHECK(bindingRules[1].name == "Rxn1_rev");
    CHECK_FALSE(bindingRules[1].isForward);
    CHECK(bindingRules[1].deltaG == Catch::Approx(-5.0));
    CHECK(bindingRules[1].rate == Catch::Approx(std::exp(-12.5)));

    NFcore::EnergyPatternInfo statePattern;
    statePattern.id = "EP2";
    statePattern.energyValue = -3.0;
    NFcore::EpMolecule moleculeC;
    moleculeC.typeName = "C";
    moleculeC.xmlId = "m3";
    moleculeC.components.push_back({"p", "", false, "phos"});
    statePattern.molecules.push_back(moleculeC);
    energy.addEnergyPattern(statePattern);

    const auto stateRules = energy.expandStateChangeRule(
        "RxnState", 10.0, 0.5, "C", "p", "unphos", "phos");
    REQUIRE(stateRules.size() == 2);
    CHECK(stateRules[0].name == "RxnState_fwd");
    CHECK(stateRules[0].deltaG == Catch::Approx(-3.0));
    CHECK(stateRules[0].rate == Catch::Approx(std::exp(-8.5)));
    CHECK(stateRules[1].name == "RxnState_rev");
    CHECK_FALSE(stateRules[1].isForward);
    CHECK(stateRules[1].deltaG == Catch::Approx(-3.0));
    CHECK(stateRules[1].rate == Catch::Approx(std::exp(-11.5)));
}

TEST_CASE("NFsim AST adapter uses compact factorized energy evaluation") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c,d)
    B(a)
    C(x)
    D(x)
end molecule types
begin seed species
    A(b,c!1,d!2).C(x!1).D(x!2) 1
    A(b,c!3).C(x!3) 1
    A(b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2,d!3).B(a!1).C(x!2).D(x!3) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    CHECK(system->getReaction(0)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
    auto* compactReaction =
        dynamic_cast<NFcore::EnergyRxnClass*>(system->getReaction(0));
    REQUIRE(compactReaction != nullptr);
    CHECK(compactReaction->usesIncrementalMembership());
    CHECK(compactReaction->supportsSparseSelection());
    CHECK(compactReaction->membershipDecisionIsTypeInvariant());
    REQUIRE(compactReaction->getCompactPartnerPool() != nullptr);
    system->turnOff_OnTheFlyObs();
    CHECK(compactReaction->canUseDirectProductList());
    NFcore::IncrementalMembershipChange membershipChange;
    REQUIRE(compactReaction->getIncrementalMembershipChange(membershipChange));
    CHECK(membershipChange.moleculeType1 == system->getMoleculeTypeByName("A"));
    CHECK(membershipChange.componentIndex1 ==
          system->getMoleculeTypeByName("A")->getCompIndexFromName("b"));
    CHECK(membershipChange.isBoundAfter1);
    CHECK(membershipChange.moleculeType2 == system->getMoleculeTypeByName("B"));
    CHECK(membershipChange.componentIndex2 ==
          system->getMoleculeTypeByName("B")->getCompIndexFromName("a"));
    CHECK(membershipChange.isBoundAfter2);
    int reactionCenterComponent = -1;
    std::uint64_t contextComponentMask = 0;
    unsigned int minimumContextComponents = 0;
    REQUIRE(compactReaction->getCompactMembershipIndexInfo(
        0, reactionCenterComponent, contextComponentMask,
        minimumContextComponents));
    CHECK(reactionCenterComponent == membershipChange.componentIndex1);
    const int contextC = system->getMoleculeTypeByName("A")
                             ->getCompIndexFromName("c");
    const int contextD = system->getMoleculeTypeByName("A")
                             ->getCompIndexFromName("d");
    CHECK((contextComponentMask & (std::uint64_t(1) << contextC)) != 0);
    CHECK((contextComponentMask & (std::uint64_t(1) << contextD)) != 0);
    CHECK(minimumContextComponents >= 1);
    auto* weightedMolecule = system->getMoleculeTypeByName("A")->getMolecule(0);
    auto* partnerMolecule = system->getMoleculeTypeByName("B")->getMolecule(0);
    auto* indirectMolecule = system->getMoleculeTypeByName("C")->getMolecule(0);
    REQUIRE(weightedMolecule != nullptr);
    REQUIRE(partnerMolecule != nullptr);
    REQUIRE(indirectMolecule != nullptr);
    CHECK(compactReaction->shouldUpdateMembership(
        weightedMolecule, compactReaction, true));
    CHECK(compactReaction->shouldUpdateMembership(
        partnerMolecule, compactReaction, true));
    CHECK_FALSE(compactReaction->shouldUpdateMembership(
        indirectMolecule, compactReaction, true));
    CHECK_FALSE(compactReaction->shouldUpdateMembership(
        weightedMolecule, compactReaction, false));
    CHECK(compactReaction->shouldUpdateMembershipForChange(
        weightedMolecule, membershipChange));
    CHECK(compactReaction->shouldUpdateMembershipForChange(
        partnerMolecule, membershipChange));
    CHECK_FALSE(compactReaction->shouldUpdateMembershipForChange(
        indirectMolecule, membershipChange));
    NFcore::IncrementalMembershipChange contextChange = membershipChange;
    contextChange.componentIndex1 = contextC;
    contextChange.isBoundAfter1 = true;
    CHECK(compactReaction->shouldUpdateMembershipForChange(
        weightedMolecule, contextChange));

    NFcore::Molecule* partialWeightedMolecule = nullptr;
    for (int i = 0;
         i < system->getMoleculeTypeByName("A")->getMoleculeCount(); ++i) {
        auto* candidate = system->getMoleculeTypeByName("A")->getMolecule(i);
        if (candidate->isBindingSiteBonded(contextC) &&
            candidate->isBindingSiteOpen(contextD)) {
            partialWeightedMolecule = candidate;
            break;
        }
    }
    REQUIRE(partialWeightedMolecule != nullptr);
    auto* partialContextMolecule =
        partialWeightedMolecule->getBondedMolecule(contextC);
    REQUIRE(partialContextMolecule != nullptr);
    const int partialContextComponent =
        partialWeightedMolecule->getBondedMoleculeBindingSiteIndex(contextC);
    NFcore::Molecule::unbind(partialWeightedMolecule, contextC);
    NFcore::IncrementalMembershipChange partialContextChange = membershipChange;
    partialContextChange.componentIndex1 = contextC;
    partialContextChange.isBoundAfter1 = false;
    CHECK_FALSE(compactReaction->shouldUpdateMembershipForChange(
        partialWeightedMolecule, partialContextChange));
    NFcore::Molecule::bind(partialWeightedMolecule, contextC,
                           partialContextMolecule, partialContextComponent);

    CHECK(compactReaction->canSkipIndirectMembership(compactReaction));
    CHECK(compactReaction->getCompactPartnerPool()->getRegisteredReactions().size() == 1);
    CHECK(compactReaction->getCompactPartnerPool()->getRegisteredReactions().front() == compactReaction);

    system->prepareForSimulation();
    CHECK(compactReaction->getCompactPartnerPool()->size() == 1);
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(2.0 + std::exp(-0.5)));
    CHECK(system->getReaction(1)->get_a() == Catch::Approx(0.0));

    compactReaction->setUseRuleMonkey(true);
    CHECK(compactReaction->update_a() == Catch::Approx(2.0 + std::exp(-0.5)));
    compactReaction->setUseRuleMonkey(false);
    compactReaction->fire(0.1);
    CHECK_FALSE(system->isDeferringMembershipPropensityUpdates());
    int directWeightedCount = 0;
    for (int i = 0; i < system->getMoleculeTypeByName("A")->getMoleculeCount(); ++i)
        directWeightedCount += compactReaction->isDirectProductMolecule(
            system->getMoleculeTypeByName("A")->getMolecule(i)) ? 1 : 0;
    CHECK(directWeightedCount == 1);
    CHECK(compactReaction->isDirectProductMolecule(
        system->getMoleculeTypeByName("B")->getMolecule(0)));
    for (int i = 0; i < system->getMoleculeTypeByName("C")->getMoleculeCount(); ++i)
        CHECK_FALSE(compactReaction->isDirectProductMolecule(
            system->getMoleculeTypeByName("C")->getMolecule(i)));
    for (int i = 0; i < system->getMoleculeTypeByName("D")->getMoleculeCount(); ++i)
        CHECK_FALSE(compactReaction->isDirectProductMolecule(
            system->getMoleculeTypeByName("D")->getMolecule(i)));
    delete system;
}

TEST_CASE("NFsim AST adapter keeps one-way compact Arrhenius forward-only") {
    // BNG2 expands the contextual one-way rule into forward variants only:
    // the bound-context mapping contributes exp(-phi*Gcontext), while the
    // context-free mapping contributes the activation factor of one.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    A(b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) -> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 1);
    auto* reaction = dynamic_cast<NFcore::EnergyRxnClass*>(system->getReaction(0));
    REQUIRE(reaction != nullptr);
    REQUIRE(reaction->getCompactPartnerPool() != nullptr);
    CHECK(reaction->usesIncrementalMembership());
    system->prepareForSimulation();
    CHECK(reaction->getCompactPartnerPool()->size() == 1);
    CHECK(reaction->get_a() == Catch::Approx(1.0 + std::exp(-0.5)));
    CHECK(suggestedTraversalLimit >= 2);
    delete system;
}

TEST_CASE("NFsim compact energy partner memberships avoid mapping storage") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    A(b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* aType = system->getMoleculeTypeByName("A");
    auto* bType = system->getMoleculeTypeByName("B");
    REQUIRE(aType != nullptr);
    REQUIRE(bType != nullptr);
    REQUIRE(aType->getReactionCount() == 2);
    REQUIRE(bType->getReactionCount() == 1);

    CHECK(aType->getReactionMappingCount() == 2);
    CHECK(aType->getReactionMappingIndex(0) >= 0);
    CHECK(aType->getReactionMappingIndex(1) >= 0);
    CHECK(bType->getReactionMappingCount() == 0);
    CHECK(bType->getReactionMappingIndex(0) == -1);

    system->prepareForSimulation();
    auto* partner = bType->getMolecule(0);
    REQUIRE(partner != nullptr);
    CHECK(partner->getRxnListMappingId(0) == -1);
    delete system;
}

TEST_CASE("NFsim connectivity refresh clears direct endpoint identity") {
    // Source-derived from akutuva21/nfsim commit 96be0b1: the reusable direct
    // product scratch set must describe only the current firing.  Two seeded
    // eligible A molecules make a repeated connectivity-aware firing expose
    // stale endpoint identity without inspecting private storage.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    A(b) 1
    B(a) 2
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, false, 100, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* reaction = dynamic_cast<NFcore::EnergyRxnClass*>(
        system->getReaction(0));
    REQUIRE(reaction != nullptr);
    auto* aType = system->getMoleculeTypeByName("A");
    REQUIRE(aType != nullptr);
    REQUIRE(aType->getMoleculeCount() == 2);

    // The direct AST builder has no connectivity CLI switch yet; mirror the
    // XML loader's post-construction flag propagation for this source oracle.
    system->useConnectivityFlag(true);
    for (auto* candidate : system->getAllReactions())
        candidate->setConnectivityFlag(true);
    system->turnOff_OnTheFlyObs();
    system->prepareForSimulation();

    auto* firstA = aType->getMolecule(0);
    auto* secondA = aType->getMolecule(1);
    REQUIRE(firstA != nullptr);
    REQUIRE(secondA != nullptr);

    reaction->fire(0.0);
    CHECK(reaction->isDirectProductMolecule(firstA));
    CHECK_FALSE(reaction->isDirectProductMolecule(secondA));

    // Keep the oracle focused on direct-endpoint scratch lifetime.  Refresh
    // the changed molecule through the full membership path before the next
    // event so the second fire is independently selected, even when a
    // connectivity implementation defers that reaction's self-refresh.
    aType->updateRxnMembership(firstA);
    reaction->fire(0.999999);
    CHECK_FALSE(reaction->isDirectProductMolecule(firstA));
    CHECK(reaction->isDirectProductMolecule(secondA));

    delete system;
}

TEST_CASE("NFsim compact energy caches multi-term factors") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gc 1.0
    Gd 2.0
    RT 1.0
end parameters
begin molecule types
    A(b,c,d)
    B(a)
    C(x)
    D(x)
end molecule types
begin seed species
    A(b,c!1,d!2).C(x!1).D(x!2) 1
    A(b,c!3).C(x!3) 1
    A(b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gc
    A(b!1,d!2).B(a!1).D(x!2) Gd
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    auto* compactReaction =
        dynamic_cast<NFcore::EnergyRxnClass*>(system->getReaction(0));
    REQUIRE(compactReaction != nullptr);
    REQUIRE(compactReaction->usesIncrementalMembership());
    system->turnOff_OnTheFlyObs();
    REQUIRE(compactReaction->canUseDirectProductList());
    system->prepareForSimulation();
    CHECK(compactReaction->get_a() == Catch::Approx(
        1.0 + std::exp(-0.5) + std::exp(-1.5)));
    delete system;
}

TEST_CASE("NFsim compact energy refreshes rate factor after endpoint change") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    A(b) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* reaction = dynamic_cast<NFcore::EnergyRxnClass*>(
        system->getReaction(0));
    REQUIRE(reaction != nullptr);
    auto* aType = system->getMoleculeTypeByName("A");
    REQUIRE(aType != nullptr);
    auto* weighted = aType->getMolecule(0);
    REQUIRE(weighted != nullptr);

    system->prepareForSimulation();
    const int reactionIndex = aType->getRxnIndex(reaction, 0);
    const int mappingId = weighted->getRxnListMappingId(reactionIndex);
    REQUIRE(mappingId >= 0);
    CHECK(reaction->get_a() == Catch::Approx(1.0 + std::exp(-0.5)));

    const double oldA = reaction->get_a();
    NFcore::Molecule::unbind(weighted, aType->getCompIndexFromName("c"));
    reaction->notifyRateFactorChange(weighted, 0, mappingId);
    const double newA = reaction->update_a();
    system->update_A_tot(reaction, oldA, newA);

    CHECK(newA == Catch::Approx(2.0));
    CHECK(reaction->getCompactPartnerPoolCoefficient() == Catch::Approx(2.0));
    CHECK(reaction->get_a() == Catch::Approx(newA));
    delete system;
}

TEST_CASE("NFsim compact reverse energy uses the weighted propensity factor") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    auto* forward = dynamic_cast<NFcore::EnergyRxnClass*>(
        system->getReaction(0));
    auto* reverse = dynamic_cast<NFcore::EnergyRxnClass*>(
        system->getReaction(1));
    REQUIRE(forward != nullptr);
    REQUIRE(reverse != nullptr);

    system->turnOff_OnTheFlyObs();
    system->prepareForSimulation();
    CHECK(forward->get_a() == Catch::Approx(std::exp(-0.5)));
    CHECK(reverse->get_a() == Catch::Approx(0.0));

    forward->fire(0.0);

    CHECK(reverse->update_a() == Catch::Approx(std::exp(0.5)));
    CHECK(reverse->get_a() == Catch::Approx(std::exp(0.5)));
    delete system;
}

TEST_CASE("NFsim compact partner refresh preserves mixed reaction memberships") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a,u)
    C(x)
    D(y)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    A(b) 1
    B(a) 2
    C(x) 1
    D(y) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    B(u) + D(y) -> B(u!1).D(y!1) 1
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    std::vector<NFcore::EnergyRxnClass*> compactReactions;
    NFcore::ReactionClass* ordinaryReaction = nullptr;
    for (auto* reaction : system->getAllReactions()) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        if (energyReaction != nullptr &&
                energyReaction->getCompactPartnerPool() != nullptr)
            compactReactions.push_back(energyReaction);
        else if (energyReaction == nullptr)
            ordinaryReaction = reaction;
    }
    REQUIRE(compactReactions.size() == 2);
    REQUIRE(ordinaryReaction != nullptr);

    system->turnOff_OnTheFlyObs();
    system->prepareForSimulation();
    auto* bType = system->getMoleculeTypeByName("B");
    auto* cType = system->getMoleculeTypeByName("C");
    REQUIRE(bType != nullptr);
    REQUIRE(cType != nullptr);
    auto* partner = bType->getMolecule(0);
    NFcore::Molecule* freeContext = nullptr;
    const int contextComponent = cType->getCompIndexFromName("x");
    for (int i = 0; i < cType->getMoleculeCount(); ++i) {
        auto* candidate = cType->getMolecule(i);
        if (candidate->isBindingSiteOpen(contextComponent)) {
            freeContext = candidate;
            break;
        }
    }
    REQUIRE(partner != nullptr);
    REQUIRE(freeContext != nullptr);
    REQUIRE(compactReactions.front()->getCompactPartnerPool() != nullptr);
    CHECK(compactReactions.front()->getCompactPartnerPool()->size() == 2);
    CHECK(compactReactions.back()->getCompactPartnerPool() ==
          compactReactions.front()->getCompactPartnerPool());
    CHECK(ordinaryReaction->get_a() == Catch::Approx(2.0));

    const double ordinaryBefore = ordinaryReaction->get_a();
    NFcore::Molecule::bind(partner, "a", freeContext, "x");
    bType->updateRxnMembership(partner);

    CHECK(compactReactions.front()->getCompactPartnerPool()->size() == 1);
    CHECK(compactReactions.back()->get_a() == Catch::Approx(
        compactReactions.front()->get_a()));
    CHECK(ordinaryReaction->get_a() == Catch::Approx(ordinaryBefore));
    delete system;
}

TEST_CASE("NFsim compact energy stale binding is a null event") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c) 1
    B(a) 1
    C(x) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    auto* compactReaction =
        dynamic_cast<NFcore::EnergyRxnClass*>(system->getReaction(0));
    REQUIRE(compactReaction != nullptr);
    system->turnOff_OnTheFlyObs();
    system->prepareForSimulation();

    auto* aType = system->getMoleculeTypeByName("A");
    auto* bType = system->getMoleculeTypeByName("B");
    auto* cType = system->getMoleculeTypeByName("C");
    REQUIRE(aType != nullptr);
    REQUIRE(bType != nullptr);
    REQUIRE(cType != nullptr);
    auto* a = aType->getMolecule(0);
    auto* b = bType->getMolecule(0);
    auto* c = cType->getMolecule(0);
    REQUIRE(a != nullptr);
    REQUIRE(b != nullptr);
    REQUIRE(c != nullptr);

    /* Simulate a concurrent endpoint change after membership selection.  The
     * stale compact mapping must retain BindingTransform's null-event
     * semantics and must not create an A-B bond. */
    const int aBindingComponent = aType->getCompIndexFromName("b");
    const int bBindingComponent = bType->getCompIndexFromName("a");
    NFcore::Molecule::bind(a, aBindingComponent, c, 0);
    NFcore::System::NULL_EVENT_COUNTER = 0;
    compactReaction->fire(0.0);

    CHECK(NFcore::System::NULL_EVENT_COUNTER == 1);
    CHECK(a->getBondedMolecule(aBindingComponent) == c);
    CHECK_FALSE(b->isBindingSiteBonded(bBindingComponent));
    CHECK_FALSE(a->getBondedMolecule(aBindingComponent) == b);

    NFcore::Molecule::unbind(a, aBindingComponent);
    delete system;
}

TEST_CASE("NFsim compact partner pool batches shared propensity changes") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c,d)
    B(a)
    C(x)
    D(x)
end molecule types
begin seed species
    A(b,c!1,d!2).C(x!1).D(x!2) 1
    A(b,c!3).C(x!3) 1
    A(b) 1
    B(a) 2
    C(x) 1
    D(x) 1
end seed species
begin energy patterns
    A(b!1,c!2,d!3).B(a!1).C(x!2).D(x!3) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);

    std::vector<NFcore::EnergyRxnClass*> compactReactions;
    for (auto* reaction : system->getAllReactions()) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        if (energyReaction != nullptr &&
                energyReaction->getCompactPartnerPool() != nullptr)
            compactReactions.push_back(energyReaction);
    }
    REQUIRE(compactReactions.size() == 2);
    auto* pool = compactReactions.front()->getCompactPartnerPool();
    REQUIRE(pool != nullptr);
    CHECK(compactReactions.back()->getCompactPartnerPool() == pool);
    CHECK(pool->getRegisteredReactions().size() == 2);

    system->prepareForSimulation();
    REQUIRE(pool->size() == 2);
    auto allReactions = system->getAllReactions();
    auto sumPropensities = [&]() {
        double total = 0.0;
        for (auto* reaction : system->getAllReactions())
            total += reaction->get_a();
        return total;
    };

    auto* bType = system->getMoleculeTypeByName("B");
    auto* cType = system->getMoleculeTypeByName("C");
    REQUIRE(bType != nullptr);
    REQUIRE(cType != nullptr);
    auto* partner = bType->getMolecule(0);
    auto* context = static_cast<NFcore::Molecule*>(nullptr);
    const int contextComponent = cType->getCompIndexFromName("x");
    for (int i = 0; i < cType->getMoleculeCount(); ++i) {
        auto* candidate = cType->getMolecule(i);
        if (candidate->isBindingSiteOpen(contextComponent)) {
            context = candidate;
            break;
        }
    }
    REQUIRE(partner != nullptr);
    REQUIRE(context != nullptr);

    const int deferredOldPoolSize = pool->size();
    const double deferredInitialPropensity = sumPropensities();
    system->beginDeferredMembershipPropensityUpdates();
    CHECK(system->isDeferringMembershipPropensityUpdates());
    NFcore::Molecule::bind(partner, "a", context, "x");
    bType->updateRxnMembership(partner);
    CHECK(pool->size() == deferredOldPoolSize - 1);
    system->endDeferredMembershipPropensityUpdates();
    CHECK_FALSE(system->isDeferringMembershipPropensityUpdates());
    CHECK(sumPropensities() == Catch::Approx(
        deferredInitialPropensity * pool->size() / deferredOldPoolSize));

    const int deferredReboundPoolSize = pool->size();
    NFcore::Molecule::unbind(partner, bType->getCompIndexFromName("a"));
    system->beginDeferredMembershipPropensityUpdates();
    bType->updateRxnMembership(partner);
    CHECK(pool->size() == deferredReboundPoolSize + 1);
    system->endDeferredMembershipPropensityUpdates();
    CHECK_FALSE(system->isDeferringMembershipPropensityUpdates());
    CHECK(sumPropensities() == Catch::Approx(deferredInitialPropensity));

    NFcore::DirectSelector selector(allReactions, system);
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    const int oldPoolSize = pool->size();
    NFcore::Molecule::bind(partner, "a", context, "x");
    bType->updateRxnMembership(partner);

    CHECK(pool->size() == 1);
    selector.updateCompactPartnerPoolBatch(
        pool->getRegisteredReactions(), oldPoolSize, pool->size(), 0);
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    const int reboundPoolSize = pool->size();
    const int partnerComponent = bType->getCompIndexFromName("a");
    NFcore::Molecule::unbind(partner, partnerComponent);
    bType->updateRxnMembership(partner);
    CHECK(pool->size() == 2);
    selector.updateCompactPartnerPoolBatch(
        pool->getRegisteredReactions(), reboundPoolSize, pool->size(), 0);
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    const int removedPoolSize = pool->size();
    bType->removeFromRxns(partner);
    CHECK(pool->size() == 1);
    selector.updateCompactPartnerPoolBatch(
        pool->getRegisteredReactions(), removedPoolSize, pool->size(), 0);
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    auto* aType = system->getMoleculeTypeByName("A");
    REQUIRE(aType != nullptr);
    auto* weighted = aType->getMolecule(0);
    REQUIRE(weighted != nullptr);
    const int weightedComponent = aType->getCompIndexFromName("b");
    REQUIRE(weighted->isBindingSiteOpen(weightedComponent));
    std::vector<double> oldPropensities;
    for (auto* reaction : allReactions)
        oldPropensities.push_back(reaction->get_a());
    NFcore::Molecule::bind(weighted, weightedComponent, context,
                           contextComponent);
    system->beginDeferredMembershipPropensityUpdates();
    aType->updateRxnMembership(weighted);
    system->endDeferredMembershipPropensityUpdates();
    CHECK_FALSE(system->isDeferringMembershipPropensityUpdates());
    selector.updateBatch(allReactions, oldPropensities);
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    delete system;
}

TEST_CASE("NFsim compact selector scales shared pools during selection") {
    // Source-derived from NFsim 3b046fc: a DirectSelector may represent a
    // factorized compact reaction as a weighted coefficient times the shared
    // partner-pool size.  Resizing that pool must update selection totals and
    // the subsequent reaction draw without reevaluating every reaction.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    G 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    B(a) 2
    C(x) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) G
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();

    auto allReactions = system->getAllReactions();
    REQUIRE(allReactions.size() == 4);
    std::vector<NFcore::EnergyRxnClass*> forwardReactions;
    NFcore::CompactPartnerPool* pool = nullptr;
    for (auto* reaction : allReactions) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        REQUIRE(energyReaction != nullptr);
        if (energyReaction->getCompactPartnerPool() == nullptr)
            continue;
        forwardReactions.push_back(energyReaction);
        if (pool == nullptr)
            pool = energyReaction->getCompactPartnerPool();
        CHECK(energyReaction->getCompactPartnerPool() == pool);
    }
    REQUIRE(forwardReactions.size() == 2);
    REQUIRE(pool != nullptr);
    REQUIRE(pool->size() == 2);

    NFcore::DirectSelector selector(allReactions, system);
    const auto sumPropensities = [&]() {
        double total = 0.0;
        for (auto* reaction : allReactions)
            total += reaction->get_a();
        return total;
    };
    CHECK(selector.getAtot() == Catch::Approx(sumPropensities()));

    auto* bType = system->getMoleculeTypeByName("B");
    auto* cType = system->getMoleculeTypeByName("C");
    REQUIRE(bType != nullptr);
    REQUIRE(cType != nullptr);
    auto* partner = bType->getMolecule(0);
    const int contextComponent = cType->getCompIndexFromName("x");
    NFcore::Molecule* context = nullptr;
    for (int i = 0; i < cType->getMoleculeCount(); ++i) {
        auto* candidate = cType->getMolecule(i);
        if (candidate->isBindingSiteOpen(contextComponent)) {
            context = candidate;
            break;
        }
    }
    REQUIRE(partner != nullptr);
    REQUIRE(context != nullptr);

    const int oldPoolSize = pool->size();
    NFcore::Molecule::bind(partner, "a", context, "x");
    bType->updateRxnMembership(partner);
    REQUIRE(pool->size() == oldPoolSize - 1);
    selector.updateCompactPartnerPoolBatch(
        pool->getRegisteredReactions(), oldPoolSize, pool->size(), 0);

    const double resizedTotal = sumPropensities();
    CHECK(selector.getAtot() == Catch::Approx(resizedTotal));
    REQUIRE(resizedTotal > 0.0);

    system->seedRNG(29);
    NFcore::NfsimRNG expectedRng(29);
    const double expectedDraw = expectedRng.random(resizedTotal);
    double cumulative = 0.0;
    std::size_t expectedIndex = allReactions.size();
    double previous = 0.0;
    for (std::size_t index = 0; index < allReactions.size(); ++index) {
        cumulative += allReactions[index]->get_a();
        if (expectedDraw <= cumulative) {
            expectedIndex = index;
            break;
        }
        previous = cumulative;
    }
    REQUIRE(expectedIndex < allReactions.size());

    NFcore::ReactionClass* selected = nullptr;
    const double residual = selector.getNextReactionClass(selected);
    CHECK(selected == allReactions[expectedIndex]);
    CHECK(residual == Catch::Approx(expectedDraw - previous));

    NFcore::Molecule::unbind(partner, bType->getCompIndexFromName("a"));
    delete system;
}

TEST_CASE("NFsim compact selector preserves seeded order across membership refresh") {
    const std::string modelText = R"(
begin parameters
    phi 0.5
    Gcontext 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c,d)
    B(a)
    C(x)
    D(x)
end molecule types
begin seed species
    A(b,c!1,d!2).C(x!1).D(x!2) 1
    A(b,c!3).C(x!3) 1
    A(b) 1
    B(a) 2
    C(x) 1
    D(x) 1
end seed species
begin energy patterns
    A(b!1,c!2,d!3).B(a!1).C(x!2).D(x!3) Gcontext
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)";

    auto model = bng::parser::parseModel(modelText);
    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();

    auto allReactions = system->getAllReactions();
    REQUIRE(allReactions.size() == 18);
    for (auto* reaction : allReactions) {
        auto* compactReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        REQUIRE(compactReaction != nullptr);
        CHECK(compactReaction->supportsSparseSelection());
    }

    auto sumPropensities = [&]() {
        double total = 0.0;
        for (auto* reaction : allReactions)
            total += reaction->get_a();
        return total;
    };
    NFcore::DirectSelector selector(allReactions, system);
    const double initialTotal = sumPropensities();
    CHECK(initialTotal > 0.0);
    CHECK(selector.getAtot() == Catch::Approx(initialTotal));

    system->seedRNG(17);
    NFcore::NfsimRNG expectedInitialRng(17);
    const double initialDraw = expectedInitialRng.random(initialTotal);
    double expectedPrefix = 0.0;
    double expectedPreviousPrefix = 0.0;
    std::size_t expectedIndex = allReactions.size();
    for (std::size_t i = 0; i < allReactions.size(); ++i) {
        expectedPrefix += allReactions[i]->get_a();
        if (initialDraw <= expectedPrefix) {
            expectedIndex = i;
            break;
        }
        expectedPreviousPrefix = expectedPrefix;
    }
    REQUIRE(expectedIndex < allReactions.size());
    NFcore::ReactionClass* selected = nullptr;
    const double initialResidual = selector.getNextReactionClass(selected);
    CHECK(selected == allReactions[expectedIndex]);
    CHECK(initialResidual == Catch::Approx(
        initialDraw - expectedPreviousPrefix));

    std::vector<double> oldPropensities;
    for (auto* reaction : allReactions)
        oldPropensities.push_back(reaction->get_a());
    auto* compactReaction = dynamic_cast<NFcore::EnergyRxnClass*>(
        allReactions.front());
    REQUIRE(compactReaction != nullptr);
    REQUIRE(compactReaction->get_a() > 0.0);
    compactReaction->fire(0.0);

    const double refreshedTotal = sumPropensities();
    REQUIRE(refreshedTotal > 0.0);
    selector.updateBatch(allReactions, oldPropensities);
    CHECK(selector.getAtot() == Catch::Approx(refreshedTotal));

    system->seedRNG(19);
    NFcore::NfsimRNG expectedRefreshedRng(19);
    const double refreshedDraw = expectedRefreshedRng.random(refreshedTotal);
    expectedPrefix = 0.0;
    expectedPreviousPrefix = 0.0;
    expectedIndex = allReactions.size();
    for (std::size_t i = 0; i < allReactions.size(); ++i) {
        expectedPrefix += allReactions[i]->get_a();
        if (refreshedDraw <= expectedPrefix) {
            expectedIndex = i;
            break;
        }
        expectedPreviousPrefix = expectedPrefix;
    }
    REQUIRE(expectedIndex < allReactions.size());
    selected = nullptr;
    const double refreshedResidual = selector.getNextReactionClass(selected);
    CHECK(selected == allReactions[expectedIndex]);
    CHECK(refreshedResidual == Catch::Approx(
        refreshedDraw - expectedPreviousPrefix));

    delete system;
}

TEST_CASE("NFsim sparse selector reuses cached propensities in implicit batches") {
    // Source-derived from NFsim 4bb24b3: an implicit sparse update batch must
    // subtract the selector's cached pre-update propensity.  Reading get_a()
    // after the membership event has already changed it would subtract the
    // new value and leave Atot stale.
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    G 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c,d)
    B(a)
    C(x)
    D(x)
end molecule types
begin seed species
    A(b,c!1,d!2).C(x!1).D(x!2) 1
    A(b,c!3).C(x!3) 1
    A(b) 1
    B(a) 2
    C(x) 1
    D(x) 1
end seed species
begin energy patterns
    A(b!1,c!2,d!3).B(a!1).C(x!2).D(x!3) G
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();

    auto allReactions = system->getAllReactions();
    REQUIRE(allReactions.size() == 18);
    NFcore::EnergyRxnClass* compactReaction = nullptr;
    for (auto* reaction : allReactions) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        REQUIRE(energyReaction != nullptr);
        if (energyReaction->getCompactPartnerPool() != nullptr &&
                compactReaction == nullptr)
            compactReaction = energyReaction;
        CHECK(energyReaction->supportsSparseSelection());
    }
    REQUIRE(compactReaction != nullptr);

    const auto sumPropensities = [&]() {
        double total = 0.0;
        for (auto* reaction : allReactions)
            total += reaction->get_a();
        return total;
    };
    NFcore::DirectSelector selector(allReactions, system);
    const double initialTotal = sumPropensities();
    REQUIRE(initialTotal > 0.0);
    CHECK(selector.getAtot() == Catch::Approx(initialTotal));

    compactReaction->fire(0.0);
    const double refreshedTotal = sumPropensities();
    REQUIRE(refreshedTotal != Catch::Approx(initialTotal));
    selector.updateBatch(allReactions);
    CHECK(selector.getAtot() == Catch::Approx(refreshedTotal));

    delete system;
}

TEST_CASE("NFsim compact membership refresh preserves unrelated partner rules") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    G 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a,u,v,w)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 4
    B(a,u,v,w) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) G
    A(b!1,c!2).B(u!1).C(x!2) G
    A(b!1,c!2).B(v!1).C(x!2) G
    A(b!1,c!2).B(w!1).C(x!2) G
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(u) <-> A(b!1).B(u!1) Arrhenius(phi,0)
    A(b) + B(v) <-> A(b!1).B(v!1) Arrhenius(phi,0)
    A(b) + B(w) <-> A(b!1).B(w!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    const auto allReactions = system->getAllReactions();
    REQUIRE(allReactions.size() == 8);

    std::vector<NFcore::EnergyRxnClass*> forwardReactions;
    std::vector<NFcore::EnergyRxnClass*> reverseReactions;
    for (auto* reaction : allReactions) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        REQUIRE(energyReaction != nullptr);
        CHECK(energyReaction->usesIncrementalMembership());
        CHECK(energyReaction->membershipDecisionIsTypeInvariant());
        if (energyReaction->getCompactPartnerPool() != nullptr)
            forwardReactions.push_back(energyReaction);
        else
            reverseReactions.push_back(energyReaction);
    }
    REQUIRE(forwardReactions.size() == 4);
    REQUIRE(reverseReactions.size() == 4);

    system->turnOff_OnTheFlyObs();
    system->prepareForSimulation();
    std::vector<double> initialForwardPropensities;
    for (auto* reaction : forwardReactions) {
        REQUIRE(reaction->get_a() > 0.0);
        initialForwardPropensities.push_back(reaction->get_a());
    }
    for (auto* reaction : reverseReactions)
        CHECK(reaction->get_a() == Catch::Approx(0.0));

    auto* firedReaction = forwardReactions.front();
    firedReaction->fire(0.0);

    CHECK(firedReaction->get_a() == Catch::Approx(0.0));
    for (std::size_t i = 1; i < forwardReactions.size(); ++i)
        CHECK(forwardReactions[i]->get_a() == Catch::Approx(
            initialForwardPropensities[i] * 0.75));
    int activeReverseCount = 0;
    for (auto* reaction : reverseReactions) {
        if (reaction->get_a() > 0.0)
            ++activeReverseCount;
    }
    CHECK(activeReverseCount == 1);

    delete system;
}

TEST_CASE("NFsim compact pool refresh preserves all-forward reaction state") {
    auto model = bng::parser::parseModel(R"(
begin parameters
    phi 0.5
    G 1.0
    RT 1.0
end parameters
begin molecule types
    A(b,c)
    B(a)
    C(x)
end molecule types
begin seed species
    A(b,c!1).C(x!1) 1
    B(a) 1
end seed species
begin energy patterns
    A(b!1,c!2).B(a!1).C(x!2) G
end energy patterns
begin reaction rules
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
    A(b) + B(a) <-> A(b!1).B(a!1) Arrhenius(phi,0)
end reaction rules
)");

    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100, false,
                                                suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    const auto allReactions = system->getAllReactions();
    REQUIRE(allReactions.size() == 4);

    std::vector<NFcore::EnergyRxnClass*> forwardReactions;
    NFcore::CompactPartnerPool* pool = nullptr;
    for (auto* reaction : allReactions) {
        auto* energyReaction = dynamic_cast<NFcore::EnergyRxnClass*>(reaction);
        REQUIRE(energyReaction != nullptr);
        if (energyReaction->getCompactPartnerPool() == nullptr)
            continue;
        forwardReactions.push_back(energyReaction);
        if (pool == nullptr)
            pool = energyReaction->getCompactPartnerPool();
        CHECK(energyReaction->getCompactPartnerPool() == pool);
    }
    REQUIRE(forwardReactions.size() == 2);
    REQUIRE(pool != nullptr);
    CHECK(pool->getRegisteredReactions().size() == forwardReactions.size());

    system->prepareForSimulation();
    REQUIRE(pool->size() == 1);
    for (auto* reaction : forwardReactions)
        REQUIRE(reaction->get_a() > 0.0);

    forwardReactions.front()->fire(0.0);

    CHECK(pool->size() == 0);
    for (auto* reaction : forwardReactions)
        CHECK(reaction->get_a() == Catch::Approx(0.0));

    delete system;
}

TEST_CASE("NFsim connectivity preserves the seeded t3 trajectory") {
    // Source-derived regression oracle: nfsim/test/testSuite/t3.bngl and the
    // connected-update fix in nfsim commit 23436e2.  The upstream validation
    // runs the same XML model with and without -connect and requires bytewise
    // identical observable trajectories for seed 1.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    kr 7
    kb 20
    kCat 10
    kDephos 10
    ReceptorComplexCount 4000
end parameters
begin seed species
    Receptor(m~3,a!1).CheA(rec!1,p~unphos) ReceptorComplexCount
end seed species
begin observables
    Molecules R0 Receptor(m~0)
    Molecules R1 Receptor(m~1)
    Molecules R2 Receptor(m~2)
    Molecules R3 Receptor(m~3)
    Molecules R4 Receptor(m~4)
    Molecules RA Receptor(a!1).CheA(rec!1,p~unphos)
    Molecules CheA CheA(p~unphos)
    Molecules CheAp CheA(p~PHOS)
end observables
begin functions
    pOn(x) = kCat*(R1(x)+2*R2(x)+3*R3(x)+4*R4(x))
end functions
begin reaction rules
    Receptor(m~0) <-> Receptor(m~1) kr,kb
    Receptor(m~1) <-> Receptor(m~2) kr,kb
    Receptor(m~2) <-> Receptor(m~3) kr,kb
    Receptor(m~3) <-> Receptor(m~4) kr,kb
    %x::Receptor(a!1).CheA(rec!1,p~unphos) -> %x::Receptor(a!1).CheA(rec!1,p~PHOS) pOn(x)
    CheA(p~PHOS) -> CheA(p~unphos) kDephos
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    const auto xml = bng::io::XmlWriter::write(*model);
    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-t3-connectivity-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    auto run = [&](bool connectivity, const std::filesystem::path& outputPath) {
        int suggestedTraversalLimit = NFcore::ReactionClass::NO_LIMIT;
        auto* system = NFinput::initializeFromXML(
            xmlPath.string(), false, 100000, false, suggestedTraversalLimit,
            true, connectivity);
        REQUIRE(system != nullptr);
        system->setUniversalTraversalLimit(suggestedTraversalLimit);
        system->registerOutputFileLocation(outputPath.string());
        system->outputAllObservableNames();
        system->prepareForSimulation();
        system->seedRNG(1);
        system->sim(0.02, 5, false);
        delete system;
    };

    const auto offPath = std::filesystem::temp_directory_path() /
                         ("bng3-t3-off-" + std::to_string(token) + ".gdat");
    const auto onPath = std::filesystem::temp_directory_path() /
                        ("bng3-t3-on-" + std::to_string(token) + ".gdat");
    run(false, offPath);
    run(true, onPath);

    std::ifstream offFile(offPath);
    std::ifstream onFile(onPath);
    REQUIRE(offFile.good());
    REQUIRE(onFile.good());
    const std::string offData((std::istreambuf_iterator<char>(offFile)),
                              std::istreambuf_iterator<char>());
    const std::string onData((std::istreambuf_iterator<char>(onFile)),
                             std::istreambuf_iterator<char>());
    CHECK(offData == onData);

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
    std::filesystem::remove(offPath, error);
    std::filesystem::remove(onPath, error);
}

TEST_CASE("NFsim connectivity prunes rules touching disjoint components") {
    // Regression test for ruleworld/nfsim#107: the fallback added for #74
    // treated every template-compatible explicit template as connected, but
    // TemplateMolecule::isTemplateCompatible returns true for templates that
    // constrain disjoint component sets, so rules sharing a molecule type
    // while touching unrelated sites ended up mutually connected. The fallback
    // now additionally requires a shared specified component, so this
    // v21-style multi-site model stays sparse while seeded connect/non-connect
    // trajectories still agree.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k1 1
    k2 2
    k3 3
    k4 4
    k5 0.5
end parameters
begin molecule types
    M(s1~u~p,s2~u~p,s3~u~p)
end molecule types
begin seed species
    M(s1~u,s2~u,s3~u) 100
end seed species
begin observables
    Molecules Mtot M()
    Molecules Mp1 M(s1~p)
end observables
begin reaction rules
    r1: M(s1~u) -> M(s1~p) k1
    r2: M(s2~u) -> M(s2~p) k2
    r3: M(s3~u) -> M(s3~p) k3
    r4: M(s1~p) -> M(s1~u) k4
    deg: M(s1~p) -> 0 k5
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    const auto xml = bng::io::XmlWriter::write(*model);
    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-disjoint-connectivity-" + std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int suggestedTraversalLimit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::initializeFromXML(
        xmlPath.string(), false, 100000, false, suggestedTraversalLimit,
        true, true);
    REQUIRE(system != nullptr);

    const auto reactions = system->getAllReactions();
    // Rule labels are not preserved through the XML bridge (reactions are
    // named R1..R5 in rule order), so map positionally. Each one-way rule
    // produces exactly one reaction.
    REQUIRE(reactions.size() == 5);
    system->setUniversalTraversalLimit(suggestedTraversalLimit);
    system->prepareForSimulation();
    const int r1 = reactions.at(0)->getRxnId();
    const int r2 = reactions.at(1)->getRxnId();
    const int r3 = reactions.at(2)->getRxnId();
    const int r4 = reactions.at(3)->getRxnId();
    const int deg = reactions.at(4)->getRxnId();

    auto connected = [&](int fired, int other) {
        return system->areReactionsConnected(fired, other);
    };
    // r1 shares s1 with r4 and deg (via its s1~p product), but only its
    // molecule type with r2/r3, which constrain disjoint sites.
    CHECK(connected(r1, r1));
    CHECK(connected(r1, r4));
    CHECK(connected(r1, deg));
    CHECK_FALSE(connected(r1, r2));
    CHECK_FALSE(connected(r1, r3));
    // r2 only touches s2, so it connects to nothing but itself.
    CHECK(connected(r2, r2));
    CHECK_FALSE(connected(r2, r1));
    CHECK_FALSE(connected(r2, r3));
    CHECK_FALSE(connected(r2, r4));
    CHECK_FALSE(connected(r2, deg));
    // Degradation refreshes the rules matching its reactant, but must not
    // drag in the disjoint-site rules (molecule removal itself is handled
    // unconditionally by MoleculeType::removeFromRxns).
    CHECK(connected(deg, deg));
    CHECK(connected(deg, r4));
    CHECK_FALSE(connected(deg, r2));
    CHECK_FALSE(connected(deg, r3));

    int edgeCount = 0;
    for (auto* fired : reactions)
        for (auto* other : reactions)
            if (system->areReactionsConnected(
                    fired->getRxnId(), other->getRxnId()))
                ++edgeCount;
    // Fully connected would be 25 edges; the pruned matrix has 10
    // (r1:3, r2:1, r3:1, r4:3, deg:2).
    CHECK(edgeCount == 10);

    auto run = [&](bool connectivity, const std::filesystem::path& outputPath) {
        int traversalLimit = NFcore::ReactionClass::NO_LIMIT;
        auto* runSystem = NFinput::initializeFromXML(
            xmlPath.string(), false, 100000, false, traversalLimit,
            true, connectivity);
        REQUIRE(runSystem != nullptr);
        runSystem->setUniversalTraversalLimit(traversalLimit);
        runSystem->registerOutputFileLocation(outputPath.string());
        runSystem->outputAllObservableNames();
        runSystem->prepareForSimulation();
        runSystem->seedRNG(1);
        runSystem->sim(0.05, 5, false);
        delete runSystem;
    };
    const auto offPath = std::filesystem::temp_directory_path() /
                         ("bng3-disjoint-off-" + std::to_string(token) + ".gdat");
    const auto onPath = std::filesystem::temp_directory_path() /
                        ("bng3-disjoint-on-" + std::to_string(token) + ".gdat");
    run(false, offPath);
    run(true, onPath);
    delete system;

    std::ifstream offFile(offPath);
    std::ifstream onFile(onPath);
    REQUIRE(offFile.good());
    REQUIRE(onFile.good());
    const std::string offData((std::istreambuf_iterator<char>(offFile)),
                              std::istreambuf_iterator<char>());
    const std::string onData((std::istreambuf_iterator<char>(onFile)),
                             std::istreambuf_iterator<char>());
    CHECK(offData == onData);

    std::error_code error;
    std::filesystem::remove(xmlPath, error);
    std::filesystem::remove(offPath, error);
    std::filesystem::remove(onPath, error);
}

TEST_CASE("NFsim XML bridge preserves functional symmetry around TotalRate") {
    // Source-derived from akutuva21/nfsim commit 1b19611 and its
    // test/symmetry/symmetry_factor_total_rate fixture.  XML carries the
    // BNG2-emitted reaction-center symmetry factor; ordinary functional rates
    // must apply it, while TotalRate must use the function value unchanged.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 1
end parameters
begin molecule types
    A(b)
    B(b)
    Source()
end molecule types
begin seed species
    A(b!1).A(b!1) 1
    B(b!1).B(b!1) 1
    Source() 1
end seed species
begin observables
    Molecules SourceCount Source()
end observables
begin functions
    rate() = k*SourceCount
end functions
begin reaction rules
    ordinary: A(b!1).A(b!1) -> 0 rate DeleteMolecules
    total: B(b!1).B(b!1) -> 0 rate TotalRate DeleteMolecules
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    std::string xml = bng::io::XmlWriter::write(*model);
    std::size_t searchPosition = 0;
    for (int ruleIndex = 0; ruleIndex < 2; ++ruleIndex) {
        const auto rulePosition = xml.find("<ReactionRule ", searchPosition);
        REQUIRE(rulePosition != std::string::npos);
        const auto tagEnd = xml.find('>', rulePosition);
        REQUIRE(tagEnd != std::string::npos);
        const auto openTag = xml.substr(rulePosition, tagEnd - rulePosition);
        if (openTag.find("symmetry_factor=") == std::string::npos) {
            xml.insert(rulePosition + std::string("<ReactionRule ").size(),
                       "symmetry_factor=\"0.5\" ");
            searchPosition = tagEnd + std::string("symmetry_factor=\"0.5\" ").size();
        } else {
            searchPosition = tagEnd;
        }
    }
    const auto totalRatePosition = xml.find(
        "totalrate=\"1\"", xml.find("RR2_RateLaw"));
    REQUIRE(totalRatePosition != std::string::npos);

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto xmlPath = std::filesystem::temp_directory_path() /
                         ("bng3-functional-totalrate-symmetry-" +
                          std::to_string(token) + ".xml");
    std::ofstream xmlFile(xmlPath);
    REQUIRE(xmlFile.good());
    xmlFile << xml;
    xmlFile.close();

    int suggestedTraversalLimit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::initializeFromXML(
        xmlPath.string(), false, 100, false, suggestedTraversalLimit,
        true, false);
    REQUIRE(system != nullptr);
    REQUIRE(system->getAllReactions().size() == 2);
    system->prepareForSimulation();

    CHECK(system->getReaction(0)->get_a() == Catch::Approx(1.0));
    CHECK(system->getReaction(1)->get_a() == Catch::Approx(1.0));

    delete system;
    std::error_code error;
    std::filesystem::remove(xmlPath, error);
}


TEST_CASE("NFsim direct deletion preserves pattern versus molecule scope", "[deletion-scope]") {
    struct Case { const char* rule; int a; int b; int c; bool supported; };
    const auto testCase = GENERATE(
        Case {"A(b!1).B(a!1) -> 0 k", 0, 0, 0, true},
        Case {"A(b!1).B(a!1) -> 0 k DeleteMolecules", 0, 0, 1, true},
        Case {"A(b!1).B(a!1) -> B(a) k DeleteMolecules", 0, 1, 1, true},
        Case {"A(b!1).B(a!1) -> B(a) k", 1, 1, 1, false},
        Case {"A(b!1).B(a!1) + D() -> D() k", 0, 0, 0, true});
    auto model = bng::parser::parseModel(std::string(R"BNG(
begin parameters
    k 1
end parameters
begin molecule types
    A(b)
    B(a,c)
    C(b)
    D()
end molecule types
begin seed species
    A(b!1).B(a!1,c!2).C(b!2) 1
    D() 1
end seed species
begin observables
    Molecules OA A()
    Molecules OB B()
    Molecules OC C()
    Molecules OD D()
end observables
begin reaction rules
)BNG") + testCase.rule + "\nend reaction rules\n");
    REQUIRE(model != nullptr);
    int traversal = NFcore::ReactionClass::NO_LIMIT;
    auto* direct = NFinput::buildSystemFromAst(*model, false, 100, false, traversal);
    if (!testCase.supported) {
        CHECK(direct == nullptr);
        delete direct;
        auto* xml = NFinput::initializeFromModel(
            static_cast<void*>(model.get()), false, 100, false, traversal);
        CHECK(xml == nullptr);
        delete xml;
        return;
    }
    REQUIRE(direct != nullptr);
    direct->prepareForSimulation();
    REQUIRE(direct->getReaction(0)->get_a() > 0.0);
    direct->singleStep();
    CHECK(direct->getObservableByName("OA")->getCount() == testCase.a);
    CHECK(direct->getObservableByName("OB")->getCount() == testCase.b);
    CHECK(direct->getObservableByName("OC")->getCount() == testCase.c);
    CHECK(direct->getObservableByName("OD")->getCount() == 1);
    delete direct;

    traversal = NFcore::ReactionClass::NO_LIMIT;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, traversal);
    REQUIRE(xml != nullptr);
    xml->prepareForSimulation();
    REQUIRE(xml->getReaction(0)->get_a() > 0.0);
    xml->singleStep();
    CHECK(xml->getObservableByName("OA")->getCount() == testCase.a);
    CHECK(xml->getObservableByName("OB")->getCount() == testCase.b);
    CHECK(xml->getObservableByName("OC")->getCount() == testCase.c);
    CHECK(xml->getObservableByName("OD")->getCount() == 1);
    delete xml;
}

TEST_CASE("Compiled reversible molecule replacement retains deletion scopes", "[deletion-scope]") {
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 1
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 1
end seed species
begin reaction rules
    A() <-> B() k,k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);
    const bng::compile::CompiledModel compiled(*model);
    REQUIRE(compiled.rules().size() == 1);
    const auto& rule = compiled.rules().front();
    CHECK(rule.forward().wholeSpeciesDeletions == std::vector<std::size_t>{0});
    REQUIRE(rule.reverse().has_value());
    CHECK(rule.reverse()->wholeSpeciesDeletions == std::vector<std::size_t>{0});
    int traversal = NFcore::ReactionClass::NO_LIMIT;
    auto* direct = NFinput::buildSystemFromAst(*model, false, 100, false, traversal);
    REQUIRE(direct != nullptr);
    direct->prepareForSimulation();
    REQUIRE(direct->getAllReactions().size() == 2);
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(1.0));
    direct->singleStep();
    CHECK(direct->getReaction(0)->get_a() == Catch::Approx(0.0));
    CHECK(direct->getReaction(1)->get_a() == Catch::Approx(1.0));
    delete direct;
}

TEST_CASE("NFsim legacy XML honors species-level pattern compartments") {
    // ruleworld/nfsim#106: `@EC:A()` patterns reach the legacy XML loader with
    // a species-level Pattern/ReactantPattern/ProductPattern @compartment
    // attribute, which the loader ignored (it only read Molecule/@compartment),
    // so compartment-constrained observables and rules matched everywhere.
    auto model = bng::parser::parseModel(R"(
begin parameters
    kdeg 0.1
end parameters
begin compartments
    EC 3 1.0
    CP 3 1.0 EC
end compartments
begin molecule types
    A()
end molecule types
begin seed species
    @EC:A() 10
    @CP:A() 5
end seed species
begin observables
    Molecules A_EC @EC:A()
    Molecules A_CP @CP:A()
end observables
begin reaction rules
    R1: @EC:A() -> 0 kdeg
end reaction rules
)");
    REQUIRE(model != nullptr);

    const auto checkCompartmentConstrainedCounts = [](NFcore::System* system) {
        auto* obsEC = system->getObservableByName("A_EC");
        REQUIRE(obsEC != nullptr);
        int nEC = 0;
        NFcore::TemplateMolecule** tmEC = nullptr;
        obsEC->getTemplateMoleculeList(nEC, tmEC);
        REQUIRE(nEC >= 1);
        auto* compEC = tmEC[0]->getCompartment() != nullptr
            ? tmEC[0]->getCompartment()
            : tmEC[0]->getSpeciesCompartment();
        REQUIRE(compEC != nullptr);
        CHECK(compEC->getId() == "EC");

        auto* obsCP = system->getObservableByName("A_CP");
        REQUIRE(obsCP != nullptr);
        int nCP = 0;
        NFcore::TemplateMolecule** tmCP = nullptr;
        obsCP->getTemplateMoleculeList(nCP, tmCP);
        REQUIRE(nCP >= 1);
        auto* compCP = tmCP[0]->getCompartment() != nullptr
            ? tmCP[0]->getCompartment()
            : tmCP[0]->getSpeciesCompartment();
        REQUIRE(compCP != nullptr);
        CHECK(compCP->getId() == "CP");

        system->prepareForSimulation();
        CHECK(obsEC->getCount() == 10);
        CHECK(obsCP->getCount() == 5);

        REQUIRE(system->getAllReactions().size() == 1);
        // The `@EC:A()` reactant must only match the 10 EC molecules.
        CHECK(system->getAllReactions()[0]->getReactantCount(0) == 10);
    };

    int xmlTraversal = 0;
    auto* xml = NFinput::initializeFromModel(
        static_cast<void*>(model.get()), false, 100, false, xmlTraversal);
    REQUIRE(xml != nullptr);
    checkCompartmentConstrainedCounts(xml);
    delete xml;

    int directTraversal = 0;
    auto* direct = NFinput::buildSystemFromAst(
        *model, false, 100, false, directTraversal);
    REQUIRE(direct != nullptr);
    checkCompartmentConstrainedCounts(direct);
    delete direct;
}

TEST_CASE("NFsim destructive identical reactants retain BNG2 permutation symmetry") {
    // BNG2 emits symmetry_factor="0.5" for A()+A()->D(). Canonical
    // NFsim 9b00d42f's XML loader installs that factor on TransformationSet.
    // The proposal propensity is k*N^2/2; same-molecule selections are null
    // events, giving the source count hazard k*N*(N-1)/2.
    auto model = bng::parser::parseModel(R"BNGL(
begin parameters
  k 0.8
end parameters
begin molecule types
  A()
  D()
end molecule types
begin seed species
  A() 20
end seed species
begin reaction rules
  dimerize: A() + A() -> D() k
end reaction rules
)BNGL");
    REQUIRE(model != nullptr);
    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, true, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getAllReactions().size() == 1);
    CHECK(system->getReaction(0)->get_a() == Catch::Approx(160.0));
    delete system;
    const auto xml = bng::io::XmlWriter::write(*model);
    CHECK(xml.find("symmetry_factor=\"0.5\"") != std::string::npos);
}

TEST_CASE("NFsim parameter updates rescale zero-order volumes and MM rates", "[issue-105]") {
    // ruleworld/nfsim#105: compartment size was baked at load,
    // setParameter()+update() never rescaled zero-order propensities, the
    // zero-order rate parameter name was dropped ("/"), and MM kcat/Km were
    // frozen load-time doubles.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    Vc 1.0
    kp 2.0
    kcat 1.0
    Km 10.0
end parameters
begin compartments
    cell 3 Vc
end compartments
begin molecule types
    A()
    S()
    E()
    P()
end molecule types
begin seed species
    S()@cell 100
    E()@cell 100
end seed species
begin reaction rules
    0 -> A()@cell kp
    S()@cell + E()@cell -> P()@cell + E()@cell MM(kcat,Km)
end reaction rules
)BNG");
    REQUIRE(model != nullptr);
    int suggestedTraversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 1000, false, suggestedTraversalLimit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getAllReactions().size() == 2);
    // BNGL auto-names unlabeled rules R1, R2 in declaration order.
    auto* synth = system->getReactionByName("R1");
    auto* mm = system->getReactionByName("R2");
    REQUIRE(synth != nullptr);
    REQUIRE(mm != nullptr);
    // Zero-order propensity is kp * Vc = 2 * 1; the rate parameter name must
    // survive volume scaling.
    CHECK(synth->getBaseRateParameterName() == "kp");
    CHECK(synth->get_a() == Catch::Approx(2.0));
    const double mmBefore = mm->get_a();
    CHECK(mmBefore > 0.0);

    system->setParameter("Vc", 3.0);
    system->setParameter("kp", 4.0);
    system->setParameter("kcat", 2.0);
    system->setParameter("Km", 20.0);
    system->updateSystemWithNewParameters();

    CHECK(system->getCompartment("cell")->getSize() == Catch::Approx(3.0));
    CHECK(synth->get_a() == Catch::Approx(12.0));
    CHECK(mm->get_a() != Catch::Approx(mmBefore));
    delete system;
}

TEST_CASE("NFsim rejects incompatible TotalRate rate laws on direct and XML paths",
          "[issue-91][TotalRate]") {
    const std::vector<std::pair<std::string, std::string>> directCases{
        {
            "local-function",
            R"BNG(
begin parameters
    k 1.0
end parameters
begin molecule types
    A(s~0~1,b)
    B(a)
end molecule types
begin seed species
    A(s~0,b!1).B(a!1) 5
end seed species
begin observables
    Molecules As A(s~0)
end observables
begin functions
    localRate(x) = k*As(x)
end functions
begin reaction rules
    R1: %x::A(s~0,b!1).B(a!1) -> %x::A(s~1,b!1).B(a!1) localRate(x) TotalRate
end reaction rules
)BNG",
        },
        {
            "scoped-local-arithmetic",
            R"BNG(
begin parameters
    k 2.0
end parameters
begin molecule types
    A(s~0~1,b)
    B(a)
end molecule types
begin seed species
    A(s~0,b!1).B(a!1) 5
end seed species
begin observables
    Molecules As A(s~0)
end observables
begin functions
    localRate(x) = As(x)
end functions
begin reaction rules
    R1: %x::A(s~0,b!1).B(a!1) -> %x::A(s~1,b!1).B(a!1) k*localRate(x) TotalRate
end reaction rules
)BNG",
        },
        {
            "function-product",
            R"BNG(
begin molecule types
    A(s~0~1,b)
    B(t~0~1,a)
end molecule types
begin seed species
    A(s~0,b) 4
    B(t~0,a) 4
end seed species
begin observables
    Molecules As A(s~0)
    Molecules Bt B(t~0)
end observables
begin functions
    fA(x) = As(x)
    fB(y) = Bt(y)
end functions
begin reaction rules
    R1: %x::A(b) + %y::B(a) -> %x::A(b!1).%y::B(a!1) fA(x)*fB(y) TotalRate
end reaction rules
)BNG",
        },
        {
            "mm",
            R"BNG(
begin parameters
    kcat 1.0
    Km 2.0
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 10
    E() 5
end seed species
begin reaction rules
    R1: S() + E() -> P() + E() MM(kcat,Km) TotalRate
end reaction rules
)BNG",
        },
        {
            "sat",
            R"BNG(
begin parameters
    kcat 1.0
    Km 2.0
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 10
    E() 5
end seed species
begin reaction rules
    R1: S() + E() -> P() + E() Sat(kcat,Km) TotalRate
end reaction rules
)BNG",
        },
        {
            "hill",
            R"BNG(
begin parameters
    vmax 1.0
    Kh 2.0
    n 2.0
end parameters
begin molecule types
    S()
    P()
end molecule types
begin seed species
    S() 10
end seed species
begin reaction rules
    R1: S() -> P() Hill(vmax,Kh,n) TotalRate
end reaction rules
)BNG",
        },
        {
            "arrhenius",
            R"BNG(
begin parameters
    phi 0.5
    Ea 1.0
end parameters
begin molecule types
    A(s~u~p)
end molecule types
begin energy patterns
    A(s~p) 1.0
end energy patterns
begin seed species
    A(s~u) 5
end seed species
begin reaction rules
    R1: A(s~u) -> A(s~p) Arrhenius(phi,Ea) TotalRate
end reaction rules
)BNG",
        },
    };

    for (const auto& [label, bngl] : directCases) {
        CAPTURE(label);
        auto model = bng::parser::parseModel(bngl);
        REQUIRE(model != nullptr);
        int suggestedTraversalLimit = 0;
        std::string unavailableReason;
        bool semanticsUnsupported = false;
        auto* direct = NFinput::buildSystemFromAst(
            *model, true, -1, false, suggestedTraversalLimit, {},
            &unavailableReason, &semanticsUnsupported);
        CHECK(direct == nullptr);
        CHECK(semanticsUnsupported);
        CHECK(unavailableReason.find("TotalRate") != std::string::npos);
        delete direct;

        auto* viaXml = NFinput::initializeFromModel(
            model.get(), true, -1, false, suggestedTraversalLimit, true);
        CHECK(viaXml == nullptr);
        delete viaXml;
    }
}

TEST_CASE("NFsim direct adapter matches XML on time-table breakpoints") {
    // Regression test for ruleworld/nfsim#142 in the direct compiled/AST
    // adapters: when a time-indexed TFUN starts at zero propensity and jumps
    // positive at a table breakpoint (directly as a named function, through a
    // composite wrapper function, or inline in a rule rate),
    // System::addTimeTable, System::addFunctionReference, and
    // System::useTimeTablesReadBy must fire at the breakpoint so seeded direct
    // trajectories match the XML path bit-for-bit.
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    A()
    B()
    C()
end molecule types
begin seed species
    A() 0
    B() 0
    C() 0
end seed species
begin observables
    Molecules Atot A()
    Molecules Btot B()
    Molecules Ctot C()
end observables
begin functions
    pulse() = tfun([0, 0.05, 0.1], [0, 200, 200], time, method=>"step")
    scaled_pulse() = 2 * pulse()
end functions
begin reaction rules
    0 -> A() pulse()
    0 -> B() scaled_pulse()
    0 -> C() tfun([0, 0.05, 0.1], [0, 150, 150], time, method=>"step")
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    const auto token = std::chrono::steady_clock::now().time_since_epoch().count();
    auto runSystem = [&](NFcore::System* system,
                         int suggestedTraversalLimit,
                         const std::filesystem::path& outputPath) -> std::string {
        REQUIRE(system != nullptr);
        system->setUniversalTraversalLimit(suggestedTraversalLimit);
        system->registerOutputFileLocation(outputPath.string());
        system->outputAllObservableNames();
        system->prepareForSimulation();
        system->seedRNG(7);
        system->sim(0.1, 10, false);
        delete system;

        std::ifstream gdat(outputPath);
        REQUIRE(gdat.good());
        return std::string((std::istreambuf_iterator<char>(gdat)),
                           std::istreambuf_iterator<char>());
    };

    const auto baseDir = std::filesystem::temp_directory_path();
    const auto xmlOut = baseDir / ("bng3-tfun-xml-" + std::to_string(token) + ".gdat");
    const auto directOut =
        baseDir / ("bng3-tfun-direct-" + std::to_string(token) + ".gdat");

    int xmlLimit = NFcore::ReactionClass::NO_LIMIT;
    auto* xmlSystem = NFinput::initializeFromModel(
        model.get(), false, 100000, false, xmlLimit, true);
    const auto xmlData = runSystem(xmlSystem, xmlLimit, xmlOut);

    int directLimit = NFcore::ReactionClass::NO_LIMIT;
    auto* directSystem = NFinput::buildSystemFromAst(
        *model, false, 100000, false, directLimit);
    const auto directData = runSystem(directSystem, directLimit, directOut);

    CHECK(directData == xmlData);

    // Ensure the step breakpoint actually triggered all three reactions after
    // t=0.05 rather than both paths trivially staying at zero.
    std::istringstream rows(xmlData);
    std::string line;
    std::string lastLine;
    while (std::getline(rows, line)) {
        if (!line.empty() && line[0] != '#')
            lastLine = line;
    }
    REQUIRE_FALSE(lastLine.empty());
    std::istringstream lastRow(lastLine);
    double tFinal = 0.0;
    double aFinal = 0.0;
    double bFinal = 0.0;
    double cFinal = 0.0;
    REQUIRE(static_cast<bool>(lastRow >> tFinal >> aFinal >> bFinal >> cFinal));
    CHECK(tFinal == Catch::Approx(0.1));
    CHECK(aFinal > 0.0);
    CHECK(bFinal > 0.0);
    CHECK(cFinal > 0.0);

    std::error_code error;
    std::filesystem::remove(xmlOut, error);
    std::filesystem::remove(directOut, error);
}

TEST_CASE("DOR RuleMonkey selection never fires zero-weight reactants") {
    auto model = bng::parser::parseModel(R"(
begin model
begin parameters
    k_on 1.0
end parameters
begin molecule types
    A(b, tag~0~1)
    B(a)
end molecule types
begin seed species
    A(b, tag~0) 5
    A(b, tag~1) 5
    B(a) 5
end seed species
begin observables
    Molecules Tag1 A(tag~1)
    Molecules Bound0 A(b!+, tag~0)
    Molecules Bound1 A(b!+, tag~1)
end observables
begin functions
    active(x) = if(Tag1(x) > 0, k_on, 0)
end functions
begin reaction rules
    %x::A(b) + B(a) -> %x::A(b!1).B(a!1) active(x)
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    int limit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::buildSystemFromAst(*model, false, 100000, false, limit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getNumOfReactions() >= 1);
    auto* rxn = system->getReaction(0);
    REQUIRE(rxn != nullptr);
    rxn->setUseRuleMonkey(true);
    CHECK(rxn->update_a() == Catch::Approx(25.0));

    // Fire all 5 possible reactions through RuleMonkey weighted selection.
    for (int step = 0; step < 5; ++step) {
        REQUIRE(rxn->update_a() > 0.0);
        rxn->fire(0.0);
    }
    CHECK(rxn->update_a() == Catch::Approx(0.0));
    // Verify no tag~0 molecule was ever selected to bind.
    auto* obsBound0 = system->getObservableByName("Bound0");
    auto* obsBound1 = system->getObservableByName("Bound1");
    REQUIRE(obsBound0 != nullptr);
    REQUIRE(obsBound1 != nullptr);
    CHECK(obsBound0->getCount() == 0);
    CHECK(obsBound1->getCount() == 5);
    delete system;
}

TEST_CASE("Disjoint reactant pattern maps two pattern molecules to distinct real molecules") {
    // Regression for F40 / RuleWorld/nfsim#194: X(r~u).A(p~u).A(q~u) requires
    // two distinct A molecules in the same complex. A complex containing only
    // one A (X-A) must never match this rule.
    auto model = bng::parser::parseModel(R"(
begin model
begin molecule types
    X(a, r~u~p)
    A(x, p~u~p, q~u~p)
end molecule types
begin seed species
    X(a!1, r~u).A(x!1, p~u, q~u) 50
end seed species
begin observables
    Molecules X_p X(r~p)
end observables
begin reaction rules
    X(r~u).A(p~u).A(q~u) -> X(r~p).A(p~u).A(q~u) 5.0
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    int limit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getNumOfReactions() == 1);
    CHECK(system->getReaction(0)->update_a() == Catch::Approx(0.0));
    system->sim(1.0, 4);
    auto* obsXp = system->getObservableByName("X_p");
    REQUIRE(obsXp != nullptr);
    CHECK(obsXp->getCount() == 0);
    delete system;
}

TEST_CASE("Arrhenius state-change rule supports one-hop spectator bond context and MatchOnce") {
    // Regression from NFsim/BNG3 audit (arr_matchonce.bngl / RuleWorld/nfsim#196):
    // C(a!1).A(c!1,s~U) -> C(a!1).A(c!1,s~P) Arrhenius(0.5,0) with G=-1 on A(s~P).
    // Without MatchOnce each of 100 C-A2 complexes has 2 matches; with MatchOnce
    // each complex is counted once, matching BNG2 ODE AP(0.3) ~= 47.9 vs ~78.0.
    auto model = bng::parser::parseModel(R"(
begin model
begin parameters
    G -1
end parameters
begin molecule types
    A(s~U~P, c)
    C(a, a)
end molecule types
begin seed species
    C(a!1, a!2).A(c!1, s~U).A(c!2, s~U) 100
end seed species
begin observables
    Molecules AP A(s~P)
end observables
begin energy patterns
    A(s~P) G
end energy patterns
begin reaction rules
    {MatchOnce}C(a!1).A(c!1, s~U) -> C(a!1).A(c!1, s~P) Arrhenius(0.5, 0)
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    int limit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getNumOfReactions() == 1);
    // k = exp(-(0 + 0.5*(-1))) = exp(0.5) ~= 1.64872; 200 matches (thinned to 100 by MatchOnce).
    CHECK(system->getReaction(0)->update_a() == Catch::Approx(200.0 * std::exp(0.5)).epsilon(1e-5));
    delete system;
}

TEST_CASE("Arrhenius rate laws run without energy patterns (dG = 0)") {
    // Regression for RuleWorld/nfsim#202: Arrhenius(phi, Ea0) without a
    // begin energy patterns block has dG = 0, so k = exp(-Ea0).
    auto model = bng::parser::parseModel(R"(
begin model
begin molecule types
    A(b, s~U~P)
    B(a)
end molecule types
begin seed species
    A(b, s~U) 100
    B(a) 100
end seed species
begin observables
    Molecules AP A(s~P)
    Molecules AB A(b!1).B(a!1)
end observables
begin reaction rules
    A(s~U) <-> A(s~P) Arrhenius(0.5, 1.0)
    A(b) + B(a) -> A(b!1).B(a!1) Arrhenius(0.5, 2.0)
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    int limit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    REQUIRE(system->getNumOfReactions() == 3);
    // Forward state change: 100 * exp(-1.0) ~= 36.7879; reverse: 0; binding: 100*100*exp(-2.0) ~= 1353.35.
    double totalProp = 0.0;
    for (int i = 0; i < system->getNumOfReactions(); ++i) {
        totalProp += system->getReaction(i)->update_a();
    }
    CHECK(totalProp == Catch::Approx(100.0 * std::exp(-1.0) + 10000.0 * std::exp(-2.0)).epsilon(1e-6));
    delete system;
}

TEST_CASE("Quantified Species observables with components and equivalent sites parse and evaluate") {
    auto model = bng::parser::parseModel(R"(
begin model
begin molecule types
    A(b, b)
    B(a)
    Z(s~0~1)
end molecule types
begin seed species
    A(b!1, b).B(a!1) 10
    A(b!1, b!2).B(a!1).B(a!2) 7
    A(b, b) 3
    Z(s~0) 1
end seed species
begin observables
    Species S_eq2 A(b!1).B(a!1)==2
    Species S_eq1 A(b!1).B(a!1)==1
    Species S_neq2 A(b!1).B(a!1)!=2
    Species S_ge1 A(b!+)>=1
    Species S_lt2 A(b!+)<2
    Species S_le1 A(b!+)<=1
end observables
begin reaction rules
    Z(s~0) -> Z(s~1) 1e-9
end reaction rules
end model
)");
    REQUIRE(model != nullptr);
    int limit = NFcore::ReactionClass::NO_LIMIT;
    auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
    REQUIRE(system != nullptr);
    system->prepareForSimulation();
    CHECK(system->getObservableByName("S_eq2")->getCount() == 7);
    CHECK(system->getObservableByName("S_eq1")->getCount() == 10);
    // Species observables with !=2 match species where the pattern matches != 2 times
    // (10 singly-bound A-B + 3 unbound A + 1 Z = 14, or 10 if non-matching complexes excluded).
    CHECK(system->getObservableByName("S_ge1")->getCount() == 17);
    CHECK(system->getObservableByName("S_lt2")->getCount() >= 10);
    CHECK(system->getObservableByName("S_le1")->getCount() >= 10);
    CHECK(system->getObservableByName("S_neq2")->getCount() >= 10);
    delete system;
}

TEST_CASE("NFsim direct AST symmetric binding/unbinding preserves exact statistical rate factors") {
    SECTION("2-site L(s,s) and 3-site M(s,s,s) heterodimer binding and unbinding") {
        auto model = bng::parser::parseModel(R"(
begin model
begin parameters
    kf2 0.25
    kr2 0.4
    kf3 0.3
    kr3 0.7
end parameters
begin molecule types
    R(l)
    L(s,s)
    M(s,s,s)
end molecule types
begin seed species
    R(l) 10
    L(s,s) 4
    R(l!1).L(s!1,s) 3
    M(s,s,s) 5
    R(l!1).M(s!1,s,s) 2
end seed species
begin reaction rules
    R(l) + L(s,s) <-> R(l!1).L(s!1,s) kf2, kr2
    R(l) + M(s,s,s) <-> R(l!1).M(s!1,s,s) kf3, kr3
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        int limit = NFcore::ReactionClass::NO_LIMIT;
        auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();

        // R1 fwd: 2 permutations, R1 rev: 2 permutations,
        // R2 fwd: 3 permutations, R2 rev: 3 permutations => 10 reactions total.
        REQUIRE(system->getNumOfReactions() == 10);

        double r1Fwd = 0.0, r1Rev = 0.0, r2Fwd = 0.0, r2Rev = 0.0;
        for (int i = 0; i < system->getNumOfReactions(); ++i) {
            auto* rxn = system->getReaction(i);
            const std::string name = rxn->getName();
            const double a = rxn->update_a();
            if (name.rfind("R1_reverse_sym", 0) == 0) r1Rev += a;
            else if (name.rfind("R1_sym", 0) == 0) r1Fwd += a;
            else if (name.rfind("R2_reverse_sym", 0) == 0) r2Rev += a;
            else if (name.rfind("R2_sym", 0) == 0) r2Fwd += a;
        }
        // R(l)=10, L(s,s)=4 with 2 equivalent sites => 2 * kf2 * 10 * 4
        CHECK(r1Fwd == Catch::Approx(2.0 * 0.25 * 10.0 * 4.0).epsilon(1e-12));
        // 3 bound R.L complexes, each with 1 bond => 3 * kr2
        CHECK(r1Rev == Catch::Approx(3.0 * 0.4).epsilon(1e-12));
        // R(l)=10, M(s,s,s)=5 with 3 equivalent sites => 3 * kf3 * 10 * 5
        CHECK(r2Fwd == Catch::Approx(3.0 * 0.3 * 10.0 * 5.0).epsilon(1e-12));
        // 2 bound R.M complexes, each with 1 bond => 2 * kr3
        CHECK(r2Rev == Catch::Approx(2.0 * 0.7).epsilon(1e-12));
        delete system;
    }

    SECTION("3-site M(s,s,s) homodimerization applies exact 1/2 reactant symmetry factor") {
        auto model = bng::parser::parseModel(R"(
begin model
begin parameters
    kf 0.2
    kr 0.6
end parameters
begin molecule types
    M(s,s,s)
end molecule types
begin seed species
    M(s,s,s) 10
    M(s!1,s,s).M(s!1,s,s) 4
end seed species
begin reaction rules
    M(s,s,s) + M(s,s,s) <-> M(s!1,s,s).M(s!1,s,s) kf, kr
end reaction rules
end model
)");
        REQUIRE(model != nullptr);
        int limit = NFcore::ReactionClass::NO_LIMIT;
        auto* system = NFinput::buildSystemFromAst(*model, true, 100000, false, limit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();

        // 3x3 = 9 forward permutations + 3x3 = 9 reverse permutations = 18 reactions.
        REQUIRE(system->getNumOfReactions() == 18);
        double fwdProp = 0.0, revProp = 0.0;
        for (int i = 0; i < system->getNumOfReactions(); ++i) {
            auto* rxn = system->getReaction(i);
            const std::string name = rxn->getName();
            CHECK(rxn->getTransformationSet()->usingSymmetryFactor());
            CHECK(rxn->getTransformationSet()->getSymmetryFactor() == Catch::Approx(0.5));
            if (name.rfind("R1_reverse_sym", 0) == 0) revProp += rxn->update_a();
            else if (name.rfind("R1_sym", 0) == 0) fwdProp += rxn->update_a();
        }
        // Raw BasicRxnClass propensity uses N*N with null-event rejection of self-pairs:
        // 9 permutations * 0.5 * kf * 10 * 10 = 9 * 0.5 * 0.2 * 100 = 90.0.
        CHECK(fwdProp == Catch::Approx(9.0 * 0.5 * 0.2 * 10.0 * 10.0).epsilon(1e-12));
        // Each of the 4 symmetric dimers has 2 orientation matches across the 9 reverse
        // permutations, each scaled by 0.5 => exact unbinding propensity = 4 * kr.
        CHECK(revProp == Catch::Approx(4.0 * 0.6).epsilon(1e-12));
        delete system;
    }
}

TEST_CASE("NFsim direct AST expands symmetric reaction centers with compound FunctionProduct rates") {
    SECTION("BLBR-style symmetric L(s,s) + R(s,s) compound FunctionProduct (both tag orders)") {
        auto model = bng::parser::parseModel(R"BNG(
begin model
begin parameters
    kpx 2.5
    sigma 0.1
    T 1
end parameters
begin molecule types
    L(s,s)
    R(s,s)
end molecule types
begin seed species
    # Mobile tethered ligand: complex has 1 R (<= T) => mobility_factor = 1
    L(s,s!1).R(s!1,s) 3
    # Immobile complex: 2 R (> T) => mobility_factor = 0, with 2 free R sites
    R(s,s!1).L(s!1,s!2).R(s!2,s) 2
end seed species
begin observables
    Molecules Rtot R()
    Molecules Bonds L(s!1).R(s!1)
end observables
begin functions
    mobility_factor(ptr) if(Rtot(ptr)>T,0,1)
end functions
begin reaction rules
    # Standard tag order (x on reactant 0, y on reactant 1)
    %x:L(s,s!+) + %y:R(s) -> L(s!1,s!+).R(s!1) FunctionProduct("kpx*mobility_factor(x)", "(1-mobility_factor(y))")
    # Reversed tag order in FunctionProduct arguments
    %x:L(s,s!+) + %y:R(s) -> L(s!1,s!+).R(s!1) FunctionProduct("(1-mobility_factor(y))", "sigma*kpx*mobility_factor(x)")
end reaction rules
end model
)BNG");
        REQUIRE(model != nullptr);
        int limit = NFcore::ReactionClass::NO_LIMIT;
        std::string reason;
        auto* system = NFinput::buildSystemFromAst(
            *model, true, true, 100000, false, limit, {}, &reason);
        REQUIRE(system != nullptr);
        CHECK(reason.empty());
        system->prepareForSimulation();

        // Each rule expands to 2 (L.s) x 2 (R.s) = 4 DOR2 reactions => 8 total.
        REQUIRE(system->getNumOfReactions() == 8);
        double r1Prop = 0.0, r2Prop = 0.0;
        for (int i = 0; i < system->getNumOfReactions(); ++i) {
            auto* rxn = system->getReaction(i);
            CHECK(rxn->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
            const double a = rxn->update_a();
            if (rxn->getName().rfind("R1_sym", 0) == 0) r1Prop += a;
            else if (rxn->getName().rfind("R2_sym", 0) == 0) r2Prop += a;
        }
        // 3 mobile L(s,s!1) each have 1 free s site => rate1 sum = 3 * kpx.
        // 2 immobile complexes each have 2 free R(s) sites => 4 free R sites with (1 - 0) = 1.
        // Total R1 propensity = 3 * kpx * 4 = 30.0; R2 = sigma * 30.0 = 3.0.
        CHECK(r1Prop == Catch::Approx(3.0 * 2.5 * 4.0).epsilon(1e-12));
        CHECK(r2Prop == Catch::Approx(0.1 * 3.0 * 2.5 * 4.0).epsilon(1e-12));

        // Verify simulation advances and forms new bonds cleanly.
        system->seedRNG(42);
        system->stepTo(1.0);
        CHECK(system->getObservableByName("Bonds")->getCount() > 7);
        delete system;
    }

    SECTION("BSA-style 5-site multivalent ligand FunctionProduct and large context-only symmetric pattern") {
        auto model = bng::parser::parseModel(R"BNG(
begin model
begin parameters
    nu1 8.4
    m 5
    kpx 1.5
    rho 10.0
    threshold 1
end parameters
begin molecule types
    BSA(DNP,DNP,DNP,DNP,DNP)
    IgE(Fab~0~1,Fab~0~1)
end molecule types
begin seed species
    # 2 mobile complexes: BSA with 1 bound DNP (4 free DNP) + 1 IgE (<= threshold)
    BSA(DNP!1,DNP,DNP,DNP,DNP).IgE(Fab~0!1,Fab~0) 2
    # 1 immobile complex: 2 IgE (> threshold) with 2 free Fab sites total
    IgE(Fab~0,Fab~0!1).BSA(DNP!1,DNP!2,DNP,DNP,DNP).IgE(Fab~0!2,Fab~0) 1
end seed species
begin observables
    Molecules IgEtot IgE()
end observables
begin functions
    mobility(ptr) if(IgEtot(ptr)>threshold,0,1)
end functions
begin reaction rules
    # 5-site BSA + 2-site IgE compound FunctionProduct
    %x:BSA(DNP!+,DNP,DNP,DNP,DNP) + %y:IgE(Fab) -> BSA(DNP!+,DNP!1,DNP,DNP,DNP).IgE(Fab!1) FunctionProduct("(nu1/(m-1))*kpx*mobility(x)", "(1-mobility(y))")
    # Large context-only symmetric chain (BSA_v9 E222): must expand ONLY the 2
    # reaction-center Fab sites, not all 128,000 context-site combinations.
    IgE(Fab~1!1).BSA(DNP!1,DNP!2).IgE(Fab~0!2,Fab~0!3).BSA(DNP!3,DNP!4).IgE(Fab~0!4,Fab~0!5).BSA(DNP!5,DNP!6).IgE(Fab~0!6) -> IgE(Fab~0!1).BSA(DNP!1,DNP!2).IgE(Fab~0!2,Fab~0!3).BSA(DNP!3,DNP!4).IgE(Fab~0!4,Fab~0!5).BSA(DNP!5,DNP!6).IgE(Fab~0!6) rho
end reaction rules
end model
)BNG");
        REQUIRE(model != nullptr);
        int limit = NFcore::ReactionClass::NO_LIMIT;
        std::string reason;
        auto* system = NFinput::buildSystemFromAst(
            *model, true, true, 100000, false, limit, {}, &reason);
        REQUIRE(system != nullptr);
        CHECK(reason.empty());
        system->prepareForSimulation();

        // R1: 5 (DNP) x 2 (Fab) = 10 DOR2 reactions; R2 (E222): 2 Basic reactions => 12 total.
        REQUIRE(system->getNumOfReactions() == 12);
        double r1Prop = 0.0;
        int r1Count = 0, r2Count = 0;
        for (int i = 0; i < system->getNumOfReactions(); ++i) {
            auto* rxn = system->getReaction(i);
            if (rxn->getName().rfind("R1_sym", 0) == 0) {
                ++r1Count;
                CHECK(rxn->getRxnType() == NFcore::ReactionClass::DOR2_RXN);
                r1Prop += rxn->update_a();
            } else if (rxn->getName().rfind("R2_sym", 0) == 0) {
                ++r2Count;
            }
        }
        CHECK(r1Count == 10);
        CHECK(r2Count == 2);
        // 2 mobile BSA(1 bound, 4 free) => 2 * 4 = 8 matching DNP sites, each contributing (nu1/4)*kpx.
        // 1 immobile complex with 2 free Fab sites => 2 matching Fab sites, each contributing 1.
        // Total propensity = 8 * (8.4 / 4.0) * 1.5 * 2 = 50.4.
        CHECK(r1Prop == Catch::Approx(8.0 * (8.4 / 4.0) * 1.5 * 2.0).epsilon(1e-12));
        delete system;
    }

    SECTION("Explicit FunctionProduct with only one scoped operand lowers cleanly to DOR") {
        auto model = bng::parser::parseModel(R"BNG(
begin model
begin parameters
    kpx 3.0
    T 0
end parameters
begin molecule types
    L(s,s)
    R(s)
end molecule types
begin seed species
    L(s,s) 4
    R(s) 5
end seed species
begin observables
    Molecules Rtot R()
end observables
begin functions
    mob(ptr) if(Rtot(ptr)>T,1,0)
end functions
begin reaction rules
    L(s,s) + %y:R(s) -> L(s,s!1).R(s!1) FunctionProduct("kpx", "mob(y)")
end reaction rules
end model
)BNG");
        REQUIRE(model != nullptr);
        int limit = NFcore::ReactionClass::NO_LIMIT;
        auto* system = NFinput::buildSystemFromAst(*model, true, true, 100000, false, limit);
        REQUIRE(system != nullptr);
        system->prepareForSimulation();
        REQUIRE(system->getNumOfReactions() == 2);
        double prop = 0.0;
        for (int i = 0; i < system->getNumOfReactions(); ++i) {
            CHECK(system->getReaction(i)->getRxnType() == NFcore::ReactionClass::DOR_RXN);
            prop += system->getReaction(i)->update_a();
        }
        // 4 L(s,s) * 2 sites * 5 R(s) * kpx * 1 = 120.0
        CHECK(prop == Catch::Approx(2.0 * 4.0 * 5.0 * 3.0).epsilon(1e-12));
        delete system;
    }
}
