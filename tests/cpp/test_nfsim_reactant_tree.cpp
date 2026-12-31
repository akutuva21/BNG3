#include <cmath>
#include <list>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "NFcore.hh"
#include "NFinput/NFinput_fromAst.hh"
#include "NFreactions/mappings/mappingSet.hh"
#include "NFreactions/reactantLists/reactantTree.hh"
#include "NFreactions/transformations/transformationSet.hh"
#include "parser/ParseBngl.hpp"

TEST_CASE("NFsim System rejects unsafe output names") {
    // Upstream NFsim checks System::validateOutputName where the System name
    // becomes a file name (e.g. default CLI output or propensity dump), while
    // allowing embedded hosts to construct a System with a path-derived name.
    struct ProbeSystem : NFcore::System {
        using NFcore::System::System;
        using NFcore::System::outputAllPropensities;
    };

    const std::vector<std::string> invalidNames {
        "../escape", "/absolute", "C:\\escape", "C:escape",
        "nested/name", "nested\\name", "contains..dots"
    };

    CHECK_NOTHROW(NFcore::System::validateOutputName("safe_model"));

    for (const auto& name : invalidNames) {
        CHECK_THROWS_WITH(NFcore::System::validateOutputName(name),
                          "Path traversal detected in System name.");
        for (int constructor = 0; constructor < 3; ++constructor) {
            const auto dumpWithUnsafeName = [&name, constructor]() {
                if (constructor == 0) {
                    ProbeSystem system(name);
                    system.outputAllPropensities(0.0, 0);
                } else if (constructor == 1) {
                    ProbeSystem system(name, true);
                    system.outputAllPropensities(0.0, 0);
                } else {
                    ProbeSystem system(name, true, 100);
                    system.outputAllPropensities(0.0, 0);
                }
            };
            CHECK_THROWS_WITH(dumpWithUnsafeName(),
                              "Path traversal detected in System name.");
        }
    }
}

TEST_CASE("NFsim stepTo preserves continuous simulation checkpoints") {
    // Source-derived from NFsim commit e3ef4a0 and
    // validate/basicModels/step_to_cache.xml.  A pending event that falls
    // after an output boundary must be retained, so chunked stepTo calls and
    // one continuous sim consume the same event stream.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 10
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 100
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    A() -> A() + B() k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int continuousTraversalLimit = 0;
    auto* continuous = NFinput::buildSystemFromAst(
        *model, false, 20000, false, continuousTraversalLimit);
    REQUIRE(continuous != nullptr);
    continuous->seedRNG(1);
    continuous->prepareForSimulation();
    continuous->getOutputFileStream().setUseFile(false);
    continuous->sim(10.0, 10, false);

    std::vector<double> continuousTimes;
    std::vector<double> continuousCounts;
    std::istringstream continuousOutput(continuous->getOutputFileStream().str());
    std::string outputLine;
    while (std::getline(continuousOutput, outputLine)) {
        if (outputLine.empty() || outputLine.front() == '#') continue;
        std::istringstream row(outputLine);
        double time = 0.0;
        double count = 0.0;
        if (row >> time >> count) {
            continuousTimes.push_back(time);
            continuousCounts.push_back(count);
        }
    }
    REQUIRE(continuousTimes.size() == 11);
    REQUIRE(continuousCounts.size() == 11);

    int chunkedTraversalLimit = 0;
    auto* chunked = NFinput::buildSystemFromAst(
        *model, false, 20000, false, chunkedTraversalLimit);
    REQUIRE(chunked != nullptr);
    chunked->seedRNG(1);
    chunked->prepareForSimulation();
    std::vector<int> chunkedCounts;
    for (int checkpoint = 1; checkpoint <= 10; ++checkpoint) {
        CHECK(chunked->stepTo(static_cast<double>(checkpoint)) ==
              Catch::Approx(static_cast<double>(checkpoint)));
        chunkedCounts.push_back(
            chunked->getObservableByName("B_total")->getCount());
    }

    CHECK(chunked->getCurrentTime() == Catch::Approx(10.0));
    REQUIRE(chunkedCounts.size() == 10);
    for (std::size_t index = 0; index < chunkedCounts.size(); ++index) {
        CHECK(continuousTimes[index + 1] ==
              Catch::Approx(static_cast<double>(index + 1)));
        CHECK(chunkedCounts[index] ==
              static_cast<int>(continuousCounts[index + 1]));
    }

    delete chunked;
    delete continuous;
}

TEST_CASE("NFsim stepTo advances zero-propensity checkpoints") {
    // Source-derived from NFsim commit e3ef4a0 and
    // validate/basicModels/step_to_zero_propensity.xml.  A system with no
    // available reactants must still advance each requested output boundary.
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 1
end parameters
begin molecule types
    A()
    B()
end molecule types
begin seed species
    A() 0
    B() 1
end seed species
begin observables
    Molecules B_total B()
end observables
begin reaction rules
    A() -> A() + B() k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int continuousTraversalLimit = 0;
    auto* continuous = NFinput::buildSystemFromAst(
        *model, false, 100, false, continuousTraversalLimit);
    REQUIRE(continuous != nullptr);
    continuous->prepareForSimulation();
    continuous->getOutputFileStream().setUseFile(false);
    continuous->sim(2.0, 2, false);

    int chunkedTraversalLimit = 0;
    auto* chunked = NFinput::buildSystemFromAst(
        *model, false, 100, false, chunkedTraversalLimit);
    REQUIRE(chunked != nullptr);
    chunked->prepareForSimulation();
    CHECK(chunked->stepTo(1.0) == Catch::Approx(1.0));
    CHECK(chunked->stepTo(2.0) == Catch::Approx(2.0));
    CHECK(chunked->getObservableByName("B_total")->getCount() == 1);

    std::vector<double> continuousTimes;
    std::vector<double> continuousCounts;
    std::istringstream continuousOutput(continuous->getOutputFileStream().str());
    std::string outputLine;
    while (std::getline(continuousOutput, outputLine)) {
        if (outputLine.empty() || outputLine.front() == '#') continue;
        std::istringstream row(outputLine);
        double time = 0.0;
        double count = 0.0;
        if (row >> time >> count) {
            continuousTimes.push_back(time);
            continuousCounts.push_back(count);
        }
    }
    REQUIRE(continuousTimes.size() == 3);
    REQUIRE(continuousCounts.size() == 3);
    CHECK(continuousTimes[1] == Catch::Approx(1.0));
    CHECK(continuousTimes[2] == Catch::Approx(2.0));
    CHECK(continuousCounts[0] == 1.0);
    CHECK(continuousCounts[1] == 1.0);
    CHECK(continuousCounts[2] == 1.0);

    delete chunked;
    delete continuous;
}

TEST_CASE("NFsim sim stops before an event beyond the final checkpoint") {
    auto model = bng::parser::parseModel(R"BNG(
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
    A(b!1).B(a!1,c!2).C(b!2) 100
    D() 1
end seed species
begin observables
    Molecules OA A()
    Molecules OB B()
    Molecules OC C()
    Molecules OD D()
end observables
begin reaction rules
    delete: A(b!1).B(a!1) -> 0 k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int continuousTraversalLimit = 0;
    auto* continuous = NFinput::buildSystemFromAst(
        *model, false, 20000, false, continuousTraversalLimit);
    REQUIRE(continuous != nullptr);
    continuous->seedRNG(7);
    continuous->prepareForSimulation();
    continuous->getOutputFileStream().setUseFile(false);
    continuous->sim(2.0, 20, false);

    int chunkedTraversalLimit = 0;
    auto* chunked = NFinput::buildSystemFromAst(
        *model, false, 20000, false, chunkedTraversalLimit);
    REQUIRE(chunked != nullptr);
    chunked->seedRNG(7);
    chunked->prepareForSimulation();
    for (int checkpoint = 1; checkpoint <= 20; ++checkpoint) {
        const double time = 2.0 * static_cast<double>(checkpoint) / 20.0;
        CHECK(chunked->stepTo(time) == Catch::Approx(time));
    }

    int continuedTraversalLimit = 0;
    auto* continued = NFinput::buildSystemFromAst(
        *model, false, 20000, false, continuedTraversalLimit);
    REQUIRE(continued != nullptr);
    continued->seedRNG(7);
    continued->prepareForSimulation();
    continued->sim(1.0, 10, false);
    CHECK(continued->getCurrentTime() == Catch::Approx(1.0));
    continued->sim(1.0, 10, false);

    CHECK(continuous->getCurrentTime() == Catch::Approx(2.0));
    CHECK(continuous->getGlobalEventCounter() == chunked->getGlobalEventCounter());
    CHECK(continuous->getObservableByName("OA")->getCount() ==
          chunked->getObservableByName("OA")->getCount());
    CHECK(continuous->getObservableByName("OB")->getCount() ==
          chunked->getObservableByName("OB")->getCount());
    CHECK(continued->getCurrentTime() == Catch::Approx(2.0));
    CHECK(continued->getGlobalEventCounter() == continuous->getGlobalEventCounter());
    CHECK(continued->getObservableByName("OA")->getCount() ==
          continuous->getObservableByName("OA")->getCount());
    CHECK(continued->getObservableByName("OB")->getCount() ==
          continuous->getObservableByName("OB")->getCount());

    delete continued;
    delete chunked;
    delete continuous;
}

TEST_CASE("NFsim sim defers an event exactly at its endpoint") {
    auto model = bng::parser::parseModel(R"BNG(
begin molecule types
    X()
end molecule types
begin observables
    Molecules X_total X()
end observables
begin reaction rules
    birth: 0 -> X() 1.0
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    NFcore::NfsimRNG referenceRng;
    referenceRng.seed(7);
    const double eventTime = -std::log(referenceRng.random_open());

    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    system->seedRNG(7);
    system->prepareForSimulation();
    system->sim(eventTime, 1, false);

    CHECK(system->getCurrentTime() == Catch::Approx(eventTime));
    CHECK(system->getGlobalEventCounter() == 0);
    CHECK(system->getObservableByName("X_total")->getCount() == 0);

    system->stepTo(eventTime + 0.1);
    CHECK(system->getGlobalEventCounter() == 1);
    CHECK(system->getObservableByName("X_total")->getCount() == 1);

    delete system;
}

TEST_CASE("NFsim ReactantTree preserves the compact one-leaf contract") {
    NFcore::System system("ReactantTree contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "TreeTest", componentNames, &system);
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    std::vector<NFcore::TemplateMolecule*> templates {templateMolecule};
    NFcore::TransformationSet transformations(templates);
    transformations.finalize();

    NFcore::ReactantTree tree(0, &transformations, 1);
    CHECK(tree.getDepthOfTree() == 0);

    auto* first = tree.pushNextAvailableMappingSet();
    REQUIRE(first != nullptr);
    const unsigned int firstId = first->getId();
    tree.confirmPush(firstId, 2.0);
    CHECK(tree.size() == 1);
    CHECK(tree.getRateFactorSum() == 2.0);
    CHECK(tree.getRateFactor(0) == 2.0);

    NFcore::MappingSet* picked = nullptr;
    tree.pickReactantFromValue(picked, 1.0, 1.0);
    CHECK(picked == first);

    CHECK(tree.updateValue(firstId, 3.0));
    CHECK_FALSE(tree.updateValue(firstId, 3.0));
    tree.pickReactantFromValue(picked, 2.0, 1.0);
    CHECK(tree.getRateFactorSum() == 3.0);
    CHECK(tree.getRateFactor(0) == 3.0);
    CHECK(picked == first);

    auto* second = tree.pushNextAvailableMappingSet();
    REQUIRE(second != nullptr);
    const unsigned int secondId = second->getId();
    tree.confirmPush(secondId, 5.0);
    tree.pickReactantFromValue(picked, 4.0, 1.0);
    CHECK(tree.size() == 2);
    CHECK(tree.getRateFactorSum() == 8.0);
    CHECK(picked == second);

    tree.removeMappingSet(secondId);
    tree.pickReactantFromValue(picked, 2.0, 1.0);
    CHECK(tree.size() == 1);
    CHECK(tree.getRateFactorSum() == 3.0);
    CHECK(tree.getRateFactor(0) == 3.0);
    CHECK(picked == first);

    tree.removeMappingSet(firstId);
    CHECK(tree.size() == 0);
    CHECK(tree.getRateFactorSum() == 0.0);
}

TEST_CASE("NFsim product collection preserves single-reactant output membership") {
    // Source-derived from NFsim commit 7d0f5bf: the common one-reactant,
    // no-addition path may skip its duplicate-membership set, while the
    // observable product list must remain unchanged.
    NFcore::System system("single reactant products");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "SingleReactant", componentNames, &system);
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    NFcore::TransformationSet transformations({templateMolecule});
    transformations.finalize();

    auto* molecule = moleculeType->genDefaultMolecule();
    REQUIRE(molecule != nullptr);
    auto* mapping = transformations.generateBlankMappingSet(0, 0);
    REQUIRE(mapping != nullptr);
    REQUIRE(mapping->set(0, molecule));
    NFcore::MappingSet* mappingSets[] = {mapping};

    std::list<NFcore::Molecule*> products;
    CHECK(transformations.getListOfProducts(mappingSets, products, 1));
    REQUIRE(products.size() == 1);
    CHECK(products.front() == molecule);

    delete mapping;
}

TEST_CASE("NFsim product collection reports complete component boundaries") {
    // Source-derived from NFsim commit 97f86d7: bounded product traversal must
    // report both the component sizes it collected and whether the traversal
    // stopped before reaching a bonded neighbor.
    NFcore::System system("product component boundaries");
    std::vector<std::string> componentNames {"left", "right"};
    auto* moleculeType = new NFcore::MoleculeType(
        "ComponentBoundary", componentNames, &system);
    auto* first = moleculeType->genDefaultMolecule();
    auto* second = moleculeType->genDefaultMolecule();
    REQUIRE(first != nullptr);
    REQUIRE(second != nullptr);
    NFcore::Molecule::bind(first, 1, second, 0);

    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    NFcore::TransformationSet transformations({templateMolecule});
    transformations.finalize();
    auto* mapping = transformations.generateBlankMappingSet(0, 0);
    REQUIRE(mapping != nullptr);
    REQUIRE(mapping->set(0, first));
    NFcore::MappingSet* mappingSets[] = {mapping};

    std::list<NFcore::Molecule*> products;
    std::vector<unsigned int> componentSizes;
    bool componentsTruncated = false;
    CHECK(transformations.getListOfProducts(
        mappingSets, products, NFcore::ReactionClass::NO_LIMIT,
        &componentSizes, &componentsTruncated));
    REQUIRE(products.size() == 2);
    REQUIRE(componentSizes.size() == 1);
    CHECK(componentSizes.front() == 2);
    CHECK_FALSE(componentsTruncated);

    products.clear();
    componentSizes.clear();
    componentsTruncated = false;
    CHECK(transformations.getListOfProducts(
        mappingSets, products, 1, &componentSizes, &componentsTruncated));
    REQUIRE(products.size() == 1);
    REQUIRE(componentSizes.size() == 1);
    CHECK(componentSizes.front() == 1);
    CHECK(componentsTruncated);

    std::list<NFcore::Molecule*> traversed;
    CHECK(first->traverseBondedNeighborhood(
        traversed, NFcore::ReactionClass::NO_LIMIT) == false);
    CHECK(traversed.size() == 2);

    delete mapping;
}

TEST_CASE("NFsim ReactantTree preserves weights across repeated expansion") {
    /* Source-derived from ReactantTree::expandTree: active MappingSets are
     * reinserted by stable id when the complete tree grows, then cleared
     * slots are reused without losing weighted selection state. */
    NFcore::System system("ReactantTree expansion contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "ExpansionTree", componentNames, &system);
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    std::vector<NFcore::TemplateMolecule*> templates {templateMolecule};
    NFcore::TransformationSet transformations(templates);
    transformations.finalize();

    NFcore::ReactantTree tree(0, &transformations, 1);
    const std::vector<double> rates {2.0, 5.0, 7.0, 11.0, 13.0};
    std::map<unsigned int, double> expected;

    for (const double rate : rates) {
        auto* mapping = tree.pushNextAvailableMappingSet();
        REQUIRE(mapping != nullptr);
        expected.emplace(mapping->getId(), rate);
        tree.confirmPush(mapping->getId(), rate);
    }

    CHECK(tree.getDepthOfTree() == 3);
    CHECK(tree.size() == static_cast<int>(rates.size()));
    CHECK(tree.getRateFactorSum() == 38.0);
    for (int index = 0; index < tree.size(); ++index) {
        auto* mapping = tree.getMappingSetByIndex(static_cast<unsigned int>(index));
        REQUIRE(mapping != nullptr);
        CHECK(tree.getRateFactor(index) == expected.at(mapping->getId()));
    }

    tree.removeMappingSet(1);
    expected.erase(1);
    CHECK(tree.size() == 4);
    CHECK(tree.getRateFactorSum() == 33.0);
    for (int index = 0; index < tree.size(); ++index) {
        auto* mapping = tree.getMappingSetByIndex(static_cast<unsigned int>(index));
        REQUIRE(mapping != nullptr);
        CHECK(tree.getRateFactor(index) == expected.at(mapping->getId()));
    }

    auto* recycled = tree.pushNextAvailableMappingSet();
    REQUIRE(recycled != nullptr);
    const unsigned int recycledId = recycled->getId();
    tree.confirmPush(recycledId, 17.0);
    expected[recycledId] = 17.0;
    CHECK(tree.size() == 5);
    CHECK(tree.getRateFactorSum() == 50.0);
    for (int index = 0; index < tree.size(); ++index) {
        auto* mapping = tree.getMappingSetByIndex(static_cast<unsigned int>(index));
        REQUIRE(mapping != nullptr);
        CHECK(tree.getRateFactor(index) == expected.at(mapping->getId()));
    }
}

TEST_CASE("NFsim CompactPartnerPool preserves source swap-removal indexing") {
    NFcore::System system("CompactPartnerPool contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "PoolMolecule", componentNames, &system);
    auto* first = moleculeType->genDefaultMolecule();
    auto* second = moleculeType->genDefaultMolecule();
    auto* third = moleculeType->genDefaultMolecule();

    NFcore::CompactPartnerPool pool;
    const auto firstId = static_cast<unsigned int>(first->getMolListId());
    const auto secondId = static_cast<unsigned int>(second->getMolListId());
    const auto thirdId = static_cast<unsigned int>(third->getMolListId());

    CHECK(pool.size() == 0);
    CHECK(pool.add(first, firstId));
    CHECK(pool.add(second, secondId));
    CHECK(pool.add(third, thirdId));
    CHECK_FALSE(pool.add(first, firstId));

    CHECK(pool.remove(first, firstId));
    CHECK_FALSE(pool.contains(first, firstId));
    CHECK(pool.contains(second, secondId));
    CHECK(pool.contains(third, thirdId));
    CHECK(pool.getByIndex(0) == third);
    CHECK(pool.size() == 2);
}

TEST_CASE("NFsim MoleculeType retains pooled molecules across bulk removal") {
    /* Source-derived from MoleculeList ownership: removeAllMolecules removes
     * live entries from the fixed-capacity list, while MoleculeList remains
     * responsible for deleting every preallocated object at destruction. */
    NFcore::System system("MoleculeType bulk removal contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "BulkRemoval", componentNames, &system);

    auto* first = moleculeType->genDefaultMolecule();
    auto* second = moleculeType->genDefaultMolecule();
    REQUIRE(first != nullptr);
    REQUIRE(second != nullptr);
    CHECK(moleculeType->getMoleculeCount() == 2);

    moleculeType->removeAllMolecules();
    CHECK(moleculeType->getMoleculeCount() == 0);

    auto* recycled = moleculeType->genDefaultMolecule();
    REQUIRE(recycled != nullptr);
    CHECK(moleculeType->getMoleculeCount() == 1);
    CHECK(recycled == first);
}

TEST_CASE("NFsim MoleculeType exposes one compact pool per component") {
    NFcore::System system("MoleculeType compact pool contract");
    std::vector<std::string> componentNames {"left", "right"};
    auto* moleculeType = new NFcore::MoleculeType(
        "PoolOwner", componentNames, &system);

    auto* left = moleculeType->getOrCreateCompactPartnerPool(0);
    auto* leftAgain = moleculeType->getOrCreateCompactPartnerPool(0);
    auto* right = moleculeType->getOrCreateCompactPartnerPool(1);

    REQUIRE(left != nullptr);
    CHECK(leftAgain == left);
    REQUIRE(right != nullptr);
    CHECK(right != left);
    CHECK(moleculeType->getOrCreateCompactPartnerPool(-1) == nullptr);
    CHECK(moleculeType->getOrCreateCompactPartnerPool(2) == nullptr);
}

TEST_CASE("NFsim ReactantTree never descends into an empty subtree under floating-point drift") {
    NFcore::System system("ReactantTree drift contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "DriftTest", componentNames, &system);
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    NFcore::TransformationSet transformations({templateMolecule});
    transformations.finalize();

    NFcore::ReactantTree tree(0, &transformations, 4);
    auto* first = tree.pushNextAvailableMappingSet();
    auto* second = tree.pushNextAvailableMappingSet();
    auto* third = tree.pushNextAvailableMappingSet();
    REQUIRE(first != nullptr);
    REQUIRE(second != nullptr);
    REQUIRE(third != nullptr);

    tree.confirmPush(first->getId(), 1.0);
    tree.confirmPush(second->getId(), 1e16);
    tree.confirmPush(third->getId(), 1.0);
    // Remove right-subtree entries so the right subtree becomes empty while
    // floating-point subtraction drift could leave total slightly above left sum.
    tree.removeMappingSet(second->getId());

    NFcore::MappingSet* picked = nullptr;
    REQUIRE_NOTHROW(tree.pickReactantFromValue(picked, tree.getRateFactorSum() * 1.0001, 1.0));
    REQUIRE(picked != nullptr);
    CHECK((picked == first || picked == third));

    // Also verify zero-left-subtree case never picks an unassigned leaf.
    tree.removeMappingSet(first->getId());
    REQUIRE_NOTHROW(tree.pickReactantFromValue(picked, 0.0, 1.0));
    REQUIRE(picked != nullptr);
    CHECK(picked == third);
}

TEST_CASE("NFsim System::sim handles sampleTimes==0 and rejects overflowing end_time") {
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 10
end seed species
begin observables
    Molecules A_tot A()
end observables
begin reaction rules
    A() -> 0 k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    system->seedRNG(42);
    system->prepareForSimulation();
    system->getOutputFileStream().setUseFile(false);

    REQUIRE_NOTHROW(system->sim(1.0, 0, false));
    CHECK(system->getCurrentTime() == Catch::Approx(1.0));
    CHECK_THROWS_AS(system->sim(1.0, -5, false), std::invalid_argument);
    REQUIRE_NOTHROW(system->sim(1e308, 1, false));
    CHECK_THROWS_AS(system->sim(1e308, 1, false), std::overflow_error);

    delete system;
}

TEST_CASE("NFsim ReactantTree rejects overflowing power-of-2 capacity") {
    NFcore::System system("ReactantTree overflow contract");
    std::vector<std::string> componentNames {"site"};
    auto* moleculeType = new NFcore::MoleculeType(
        "OverflowTest", componentNames, &system);
    auto* templateMolecule = new NFcore::TemplateMolecule(moleculeType);
    NFcore::TransformationSet transformations({templateMolecule});
    transformations.finalize();

    CHECK_THROWS_AS(
        NFcore::ReactantTree(0, &transformations, (1U << 30) + 1U),
        std::overflow_error);
}

TEST_CASE("NFsim DirectSelector and LogClassSelector reject non-finite propensities") {
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    k 1.0
end parameters
begin molecule types
    A()
end molecule types
begin seed species
    A() 5
end seed species
begin reaction rules
    A() -> 0 k
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    system->seedRNG(11);
    system->prepareForSimulation();

    auto rxns = system->getAllReactions();
    REQUIRE(rxns.size() == 1);
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    NFcore::DirectSelector direct(rxns, system);
    const double initialA = rxns[0]->get_a();
    REQUIRE(initialA > 0.0);
    direct.update(rxns[0], initialA, inf);
    NFcore::ReactionClass* picked = nullptr;
    CHECK_THROWS_AS(direct.getNextReactionClass(picked), std::runtime_error);
    // getCheckedAtot() resums from finite cached reaction propensities cleanly.
    CHECK(std::isfinite(direct.getCheckedAtot()));
    CHECK(direct.getCheckedAtot() == Catch::Approx(initialA));

    NFcore::LogClassSelector logSel(rxns, system);
    CHECK_THROWS_AS(logSel.update(rxns[0], initialA, inf), std::runtime_error);
    CHECK_THROWS_AS(logSel.update(rxns[0], initialA, nan), std::runtime_error);
    // Updating to <= 0 clamps Atot to 0 and keeps selector consistent.
    CHECK(logSel.update(rxns[0], initialA, -2.0) == 0.0);
    CHECK(logSel.getAtot() == 0.0);
    CHECK(logSel.getNextReactionClass(picked) == -1.0);
    CHECK(picked == nullptr);

    delete system;
}

TEST_CASE("NFsim MMRxnClass matches exact kcat*min(S,E) limit when Km == 0 and S <= E") {
    auto model = bng::parser::parseModel(R"BNG(
begin parameters
    kcat 2.0
    Km 0.0
end parameters
begin molecule types
    S()
    E()
    P()
end molecule types
begin seed species
    S() 5
    E() 10
end seed species
begin observables
    Molecules S_tot S()
    Molecules P_tot P()
end observables
begin reaction rules
    S() + E() -> P() + E() MM(kcat, Km)
end reaction rules
)BNG");
    REQUIRE(model != nullptr);

    int traversalLimit = 0;
    auto* system = NFinput::buildSystemFromAst(
        *model, false, 100, false, traversalLimit);
    REQUIRE(system != nullptr);
    system->seedRNG(7);
    system->prepareForSimulation();
    // Exact propensity at S=5, E=10, Km=0, kcat=2 is kcat * min(S, E) = 10.0
    // (previously 0.0 whenever S <= E, so zero products formed).
    system->sim(5.0, 5, false);
    CHECK(system->getObservableByName("P_tot")->getCount() == 5);
    CHECK(system->getObservableByName("S_tot")->getCount() == 0);

    delete system;
}
