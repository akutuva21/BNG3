#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

#include "../../cpp/ast/MacroBNGModel.hpp"
#include "../../cpp/engine/NetworkGenerator.hpp"
// Include implementation to exercise evaluateRateString in anonymous namespace.
#include "../../cpp/engine/NetworkGenerator.cpp"
#include "../../cpp/ast/SpeciesList.hpp"
#include "../../cpp/io/BnglWriter.hpp"
#include "../../cpp/io/LatexWriter.hpp"
#include "nfnext/generic_matcher.hpp"
#include "nfnext/hybrid_state.hpp"
#include "nfnext/rule_family.hpp"

#include <cmath>
#include <limits>

using namespace bng::engine;

TEST_CASE("parseBooleanLike behaves correctly", "[NetworkGenerator]") {
    // Source-derived from akutuva21/bionetgen commit f30898b6: preserve the
    // accepted boolean spellings while avoiding a temporary lowercased copy.
    // positive cases
    REQUIRE(parseBooleanLike("1") == true);
    REQUIRE(parseBooleanLike("true") == true);
    REQUIRE(parseBooleanLike("yes") == true);
    REQUIRE(parseBooleanLike("on") == true);

    // case insensitivity
    REQUIRE(parseBooleanLike("TRUE") == true);
    REQUIRE(parseBooleanLike("YeS") == true);
    REQUIRE(parseBooleanLike("ON") == true);

    // negative cases
    REQUIRE(parseBooleanLike("0") == false);
    REQUIRE(parseBooleanLike("false") == false);
    REQUIRE(parseBooleanLike("no") == false);
    REQUIRE(parseBooleanLike("off") == false);

    // empty string and invalid
    REQUIRE(parseBooleanLike("") == false);
    REQUIRE(parseBooleanLike("asdf") == false);
    REQUIRE(parseBooleanLike("2") == false);
}

TEST_CASE("SpeciesList preserves compartment-aware deduplication", "[SpeciesList]") {
    // Source-derived from akutuva21/bionetgen commit 5291159d: exact-key
    // fast paths must not merge per-molecule compartments under one species
    // compartment.
    BNGcore::EntityType moleculeType("M", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType componentType("site", BNGcore::COMPONENT_NODE_TYPE, BNGcore::NULL_STATE_TYPE);

    auto makeSpecies = [&](const std::string& moleculeCompartment) {
        BNGcore::PatternGraph graph;
        BNGcore::Node molecule(moleculeType);
        BNGcore::Node component(componentType);
        auto* moleculeNode = graph.add_node(molecule);
        auto* componentNode = graph.add_node(component);
        moleculeNode->set_compartment(moleculeCompartment);
        graph.add_edge(moleculeNode, componentNode);
        return bng::ast::Species(
            bng::ast::SpeciesGraph(std::move(graph), "NM"),
            0.0,
            false,
            "NM");
    };

    bng::ast::Species cytosolic = makeSpecies("CP");
    bng::ast::Species nuclear = makeSpecies("NU");
    bng::ast::SpeciesList list;

    const auto first = list.add(cytosolic);
    const auto second = list.add(nuclear);
    const auto duplicate = list.add(cytosolic);

    REQUIRE(first.second);
    REQUIRE(second.second);
    REQUIRE_FALSE(duplicate.second);
    REQUIRE(duplicate.first == first.first);

    const bng::ast::Species probe = makeSpecies("CP");
    const auto exact = list.findExact(probe);

    REQUIRE(exact.has_value());
    REQUIRE(exact.value() == first.first);
    REQUIRE_FALSE(probe.getSpeciesGraph().getGraph().is_canonical());
    REQUIRE_FALSE(list.findExact(makeSpecies("MITO")).has_value());

    // Source-derived from akutuva21/bionetgen commit 70acc9e2: the exact key
    // can be returned by lookup and reused by a subsequent keyed insertion.
    std::string exactKey;
    const auto missing = list.findExact(makeSpecies("MITO"), exactKey);
    REQUIRE_FALSE(missing.has_value());
    REQUIRE_FALSE(exactKey.empty());
    const auto keyed = list.addWithExactKey(makeSpecies("MITO"), std::move(exactKey));
    REQUIRE(keyed.second);
    REQUIRE(list.size() == 3);
}

TEST_CASE(
    "SpeciesList checks exact keys again after canonical labeling", "[SpeciesList]") {
    BNGcore::EntityType rootType(
        "Root", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType xType("X", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType yType("Y", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType aType(
        "a", BNGcore::COMPONENT_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType bType(
        "b", BNGcore::COMPONENT_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType xSiteType(
        "x", BNGcore::COMPONENT_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType ySiteType(
        "y", BNGcore::COMPONENT_NODE_TYPE, BNGcore::NULL_STATE_TYPE);

    auto makeSpecies = [&](bool reverseRoots) {
        BNGcore::PatternGraph graph;
        std::vector<BNGcore::Node*> roots(2);
        std::vector<BNGcore::Node*> rootA(2);
        std::vector<BNGcore::Node*> rootB(2);
        for (const auto index : reverseRoots ? std::vector<std::size_t>{1, 0}
                                             : std::vector<std::size_t>{0, 1}) {
            BNGcore::Node root(rootType);
            BNGcore::Node siteA(aType);
            BNGcore::Node siteB(bType);
            roots[index] = graph.add_node(root);
            rootA[index] = graph.add_node(siteA);
            rootB[index] = graph.add_node(siteB);
            roots[index]->set_compartment("C");
            graph.add_edge(roots[index], rootA[index]);
            graph.add_edge(roots[index], rootB[index]);
        }
        BNGcore::Node x(xType);
        BNGcore::Node y(yType);
        BNGcore::Node xSite(xSiteType);
        BNGcore::Node ySite(ySiteType);
        auto* xNode = graph.add_node(x);
        auto* yNode = graph.add_node(y);
        auto* xSiteNode = graph.add_node(xSite);
        auto* ySiteNode = graph.add_node(ySite);
        xNode->set_compartment("C");
        yNode->set_compartment("C");
        graph.add_edge(xNode, xSiteNode);
        graph.add_edge(yNode, ySiteNode);

        const auto addBond = [&](BNGcore::Node* lhs, BNGcore::Node* rhs) {
            BNGcore::Node bond(BNGcore::BOND_NODE_TYPE);
            bond.set_state(BNGcore::BOUND_STATE);
            auto* bondNode = graph.add_node(bond);
            graph.add_edge(lhs, bondNode);
            graph.add_edge(rhs, bondNode);
        };
        addBond(rootA[0], xSiteNode);
        addBond(rootB[0], ySiteNode);
        addBond(rootA[1], ySiteNode);
        addBond(rootB[1], xSiteNode);
        return bng::ast::Species(
            bng::ast::SpeciesGraph(std::move(graph), "C"), 0.0, false, "C");
    };

    auto first = makeSpecies(false);
    auto reordered = makeSpecies(true);
    REQUIRE(first.getSpeciesGraph().toStringForDedup() !=
            reordered.getSpeciesGraph().toStringForDedup());
    REQUIRE(first.getSpeciesGraph().canonicalLabel() ==
            reordered.getSpeciesGraph().canonicalLabel());
    REQUIRE(first.getSpeciesGraph().toStringForDedup() ==
            reordered.getSpeciesGraph().toStringForDedup());

    bng::ast::SpeciesList list;
    const auto firstResult = list.add(std::move(first));
    const auto duplicateResult = list.add(std::move(reordered));
    REQUIRE(firstResult.second);
    REQUIRE_FALSE(duplicateResult.second);
    REQUIRE(duplicateResult.first == firstResult.first);
}

TEST_CASE("MacroBNGModel num_site preserves Perl dependency semantics", "[MacroBNGModel]") {
    // Source-derived from legacy/perl/Perl2/MacroBNGModel.pm:num_site:
    // duplicate sites are numbered from the molecule-site inventory, while
    // the activated site and its remaining dependencies are returned in the
    // original order.
    bng::ast::MacroBNGModel macro;
    std::map<std::string, int> siteCounts{{"Lig:l", 2}};
    std::vector<std::string> dependencies;

    const auto active = macro.num_site("Lig(l,l)", "Lig(l!1,l)", siteCounts, dependencies);

    REQUIRE(active == "l");
    REQUIRE(dependencies == std::vector<std::string>{"l", "l:2"});

    dependencies.clear();
    REQUIRE(macro.num_site("Lig(l,l)", "Lig(l,l)", siteCounts, dependencies) == "%");
    REQUIRE(dependencies == std::vector<std::string>{"l"});
}

TEST_CASE("MacroBNGModel pre_macr runs the species and rule transforms", "[MacroBNGModel]") {
    // Source-derived from MacroBNGModel.pm::pre_macr: rule dependencies are
    // prepared before trans_rec/trans_specie write the combined macro BNGL.
    const auto workdir = std::filesystem::temp_directory_path() /
                          ("bng3_macro_model_" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(workdir);
    const auto original = std::filesystem::current_path();
    struct WorkingDirectoryGuard {
        std::filesystem::path original;
        std::filesystem::path temporary;
        ~WorkingDirectoryGuard() {
            std::error_code error;
            std::filesystem::current_path(original, error);
            std::filesystem::remove_all(temporary, error);
        }
    } guard{original, workdir};
    std::filesystem::current_path(workdir);

    std::ofstream input("macro_input.bngl");
    input << "begin parameters\n"
          << "  k 1\n"
          << "end parameters\n"
          << "begin species\n"
          << "  Lig(l,l) 10\n"
          << "end species\n"
          << "begin reaction_rules\n"
          << "  Lig(l,l) -> Lig(l!1,l) k\n"
          << "end reaction_rules\n"
          << "end model\n";
    input.close();

    bng::ast::MacroBNGModel macro;
    REQUIRE(macro.pre_macr("macro_input") == "");

    std::ifstream output("macr_macro_input.bngl");
    std::stringstream contents;
    contents << output.rdbuf();
    const auto generated = contents.str();

    REQUIRE(generated.find("begin species") != std::string::npos);
    REQUIRE(generated.find("Lig_l(l) 10") != std::string::npos);
    REQUIRE(generated.find("begin reaction_rules") != std::string::npos);
}

TEST_CASE("BnglWriter and LatexWriter parenthesize compound rates when scaled by factor", "[BnglWriter][LatexWriter]") {
    bng::ast::Model model;
    model.setModelName("scaled_compound_rate");
    model.addParameter(bng::ast::Parameter("k1", bng::ast::Expression::number(1.0)));
    model.addParameter(bng::ast::Parameter("k2", bng::ast::Expression::number(3.0)));
    model.getParameters().evaluateAll();

    BNGcore::EntityType typeA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType typeB("B", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    auto makeSpecies = [](const BNGcore::EntityType& type) {
        auto* node = new BNGcore::Node(type);
        BNGcore::PatternGraph graph;
        graph.add_node(node);
        return bng::ast::Species(bng::ast::SpeciesGraph(graph), 10.0, true);
    };

    GeneratedNetwork network;
    network.species.add(makeSpecies(typeA));
    network.species.add(makeSpecies(typeB));

    auto sumExpr = bng::ast::Expression::binary(
        "+",
        bng::ast::Expression::identifier("k1"),
        bng::ast::Expression::identifier("k2"));
    network.reactions.add(bng::ast::Rxn(
        "R1", {0, 1}, {1}, "k1 + k2", 0.5, "R1", sumExpr));
    network.reactions.add(bng::ast::Rxn(
        "R2", {0}, {1}, "1e-5", 0.5, "R2", std::nullopt));

    bng::io::BnglWriter::Options opts;
    opts.includeComments = false;
    opts.includeActions = false;
    opts.evaluateExpressions = false;
    const std::string bngl = bng::io::BnglWriter::write(model, &network, opts);
    REQUIRE(bngl.find("0.5*(k1 + k2)") != std::string::npos);
    REQUIRE(bngl.find("0.5*1e-5") != std::string::npos);
    REQUIRE(bngl.find("0.5*(1e-5)") == std::string::npos);

    const std::string latex = bng::io::LatexWriter::write(model, network);
    REQUIRE(latex.find("0.5 \\cdot (\\text{k1 + k2})") != std::string::npos);
}

TEST_CASE("nfnext stripTrailingIndex rejects uint64 wraparound", "[nfnext][math_audit]") {
    std::uint32_t idx = 99;
    // 2^64 + 1 must not wrap modulo 2^64 to 1 and falsely strip the suffix.
    REQUIRE(nfnext::stripTrailingIndex("R_18446744073709551617", &idx) ==
            "R_18446744073709551617");
    REQUIRE(idx == 0u);
    REQUIRE(nfnext::stripTrailingIndex("R_4294967296", &idx) == "R_4294967296");
    REQUIRE(idx == 0u);
    REQUIRE(nfnext::stripTrailingIndex("R_4294967295", &idx) == "R");
    REQUIRE(idx == 4294967295u);
}

TEST_CASE("nfnext HybridState and CompiledHybridRule guard overflow, duplicates, and binomial symmetry", "[nfnext][math_audit]") {
    nfnext::HybridSchema schema;
    const auto sp = schema.populationType("P");
    nfnext::HybridState state(schema);
    state.setPopulation(sp, 4);

    // Duplicate species in consumed_pop must aggregate before checking underflow.
    nfnext::HybridEvent dup_ev;
    dup_ev.consumed_pop = {{sp, 3}, {sp, 3}};
    REQUIRE_THROWS_AS(dup_ev.fire(state), nfnext::PopulationError);
    REQUIRE(state.population(sp) == 4u);

    // produced_pop overflow must throw instead of wrapping uint64_t.
    const auto near_max = std::numeric_limits<std::uint64_t>::max() - 1;
    state.setPopulation(sp, near_max);
    nfnext::HybridEvent ovf_ev;
    ovf_ev.produced_pop = {{sp, 5}};
    REQUIRE_THROWS_AS(ovf_ev.fire(state), nfnext::PopulationError);
    REQUIRE(state.population(sp) == near_max);

    // departicleizeEligible and totalCopies overflow must throw instead of wrapping uint64_t.
    nfnext::HybridSchema hschema;
    const auto htype = hschema.hybridizableType("H", {});
    nfnext::HybridState hstate(hschema);
    hstate.setPopulation(htype, std::numeric_limits<std::uint64_t>::max());
    hstate.create(htype);
    REQUIRE_THROWS_AS(hstate.totalCopies(htype), nfnext::PopulationError);
    REQUIRE_THROWS_AS(hstate.observableTotal(htype), nfnext::PopulationError);
    REQUIRE_THROWS_AS(hstate.departicleizeEligible(htype), nfnext::PopulationError);
    REQUIRE(hstate.population(htype) == std::numeric_limits<std::uint64_t>::max());

    // Binomial symmetry: C(2000, 1999) == 2000.0 without intermediate inf overflow.
    state.setPopulation(sp, 2000);
    nfnext::HybridRule r_sym;
    r_sym.rate = 1.0;
    r_sym.consumePopulation(sp, 1999);
    const auto c_sym = schema.compile(r_sym);
    REQUIRE(std::abs(c_sym.propensity(state) - 2000.0) < 1e-9);

    // Duplicate species entries in consumed_pop combine to C(5, 2) == 10.
    state.setPopulation(sp, 5);
    nfnext::HybridRule r_dup;
    r_dup.rate = 1.0;
    r_dup.consumePopulation(sp, 1);
    r_dup.consumePopulation(sp, 1);
    const auto c_dup = schema.compile(r_dup);
    REQUIRE(std::abs(c_dup.propensity(state) - 10.0) < 1e-12);

    // Zero rate with huge binomial returns 0.0 (not 0.0 * inf == NaN).
    state.setPopulation(sp, 2000);
    nfnext::HybridRule r_zero;
    r_zero.rate = 0.0;
    r_zero.consumePopulation(sp, 1000);
    const auto c_zero = schema.compile(r_zero);
    REQUIRE(c_zero.propensity(state) == 0.0);

    // Negative / NaN / inf rates must throw.
    nfnext::HybridRule r_neg;
    r_neg.rate = -1.0;
    REQUIRE_THROWS_AS(schema.compile(r_neg).propensity(state), nfnext::HybridValidationError);
    nfnext::HybridRule r_nan;
    r_nan.rate = std::numeric_limits<double>::quiet_NaN();
    REQUIRE_THROWS_AS(schema.compile(r_nan).propensity(state), nfnext::HybridValidationError);
}

TEST_CASE("nfnext GenericMatcher countAndSampleSimpleBond clamps non-unit and NaN u01", "[nfnext][math_audit]") {
    nfnext::ModelIR m;
    nfnext::MoleculeTypeIR a;
    a.id = 0;
    a.name = "A";
    a.sites = {{"b", {}}};
    nfnext::MoleculeTypeIR b;
    b.id = 1;
    b.name = "B";
    b.sites = {{"a", {}}};
    m.molecule_types = {a, b};

    nfnext::GenericGraphState state(m);
    const auto pA = state.create(0);
    const auto pB = state.create(1);
    state.bind(pA, 0, pB, 0);

    nfnext::PatternIR pat;
    nfnext::PatternIR::Node n0;
    n0.molecule_type = 0;
    nfnext::PatternIR::Node n1;
    n1.molecule_type = 1;
    pat.nodes = {n0, n1};
    pat.bonds = {{0, 0, 1, 0}};

    nfnext::GenericMatcher matcher(m);
    for (const double u : {
             std::numeric_limits<double>::quiet_NaN(),
             -1.0,
             0.0,
             0.5,
             1.0,
             2.0,
             std::numeric_limits<double>::infinity()}) {
        const auto sampled = matcher.countAndSampleSimpleBond(pat, state, u);
        REQUIRE(sampled.has_value());
        REQUIRE(sampled->first == 1u);
        REQUIRE(sampled->second.particles().size() == 2u);
    }
}

TEST_CASE("PatternGraph::release_nodes and RxnList::add fast-path dedup semantics", "[PatternGraph][RxnList]") {
    BNGcore::EntityType typeA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::PatternGraph src;
    auto* n1 = new BNGcore::Node(typeA);
    auto* n2 = new BNGcore::Node(typeA);
    src.add_node(n1);
    src.add_node(n2);
    REQUIRE(src.size() == 2);
    auto released = src.release_nodes();
    REQUIRE(src.empty());
    REQUIRE(released.size() == 2);
    BNGcore::PatternGraph dst;
    dst.reserve_nodes(released.size());
    for (auto* ptr : released) {
        dst.add_node(ptr);
    }
    REQUIRE(dst.size() == 2);

    bng::ast::RxnList rxns;
    // Null reaction (same reactant/product multiset) is dropped.
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn("null", {1, 0}, {0, 1}, "k", 1.0, "R0")));
    REQUIRE(rxns.size() == 0);
    // Order-independent reactant/product deduplication merges factors.
    REQUIRE(rxns.add(bng::ast::Rxn("r1", {0, 1}, {2}, "k", 1.0, "R1")));
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn("r1_dup", {1, 0}, {2}, "k", 2.0, "R2")));
    REQUIRE(rxns.size() == 1);
    REQUIRE(rxns.all()[0].getFactor() == 3.0);
    // Local rate contexts preserve distinct origin rules.
    REQUIRE(rxns.add(bng::ast::Rxn("loc1", {0}, {1}, "f|local:1", 1.0, "R_a")));
    REQUIRE(rxns.add(bng::ast::Rxn("loc2", {0}, {1}, "f|local:1", 1.0, "R_b")));
    REQUIRE(rxns.size() == 3);
    // Arrhenius function rates preserve distinct origin rules (case-insensitive).
    auto arrExpr = bng::ast::Expression::function("Arrhenius", {
        bng::ast::Expression::identifier("phi"),
        bng::ast::Expression::identifier("Ea")
    });
    REQUIRE(rxns.add(bng::ast::Rxn("arr1", {0}, {2}, "Arrhenius(phi,Ea)", 1.0, "R_arr1", arrExpr)));
    REQUIRE(rxns.add(bng::ast::Rxn("arr2", {0}, {2}, "Arrhenius(phi,Ea)", 1.0, "R_arr2", arrExpr)));
    REQUIRE(rxns.size() == 5);

    // >8 reactants/products exercises the RxnList heap-fallback sorting path.
    std::vector<std::size_t> manyR = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    std::vector<std::size_t> manyRSorted = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn("many_null", manyR, manyRSorted, "k", 1.0, "R_many_null")));
    std::vector<std::size_t> manyP = {10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    REQUIRE(rxns.add(bng::ast::Rxn("many_ok", manyR, manyP, "k", 1.0, "R_many1")));
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn("many_ok_dup", manyRSorted, manyP, "k", 2.0, "R_many2")));
    REQUIRE(rxns.size() == 6);
    REQUIRE(rxns.all().back().getFactor() == 3.0);

    // PatternGraph::get_label_ref, get_BNG2_string_with_compartments, and SpeciesList::addAfterExactMiss.
    BNGcore::EntityType typeB("B", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::PatternGraph pg1;
    auto* a1 = new BNGcore::Node(typeA);
    a1->set_compartment("CP");
    auto* b1 = new BNGcore::Node(typeB);
    b1->set_compartment("PM");
    pg1.add_node(a1);
    pg1.add_node(b1);
    REQUIRE(pg1.get_BNG2_string_with_compartments() == "A().B()||CP,PM");
    const std::string& lblRef = pg1.get_label_ref();
    REQUIRE(lblRef == pg1.get_label());

    bng::ast::SpeciesList spList;
    bng::ast::Species sp1(bng::ast::SpeciesGraph(BNGcore::PatternGraph(pg1), ""), 1.0, false, "");
    std::string exactKey;
    REQUIRE_FALSE(spList.findExact(sp1, exactKey).has_value());
    sp1.getSpeciesGraph().canonicalLabel();
    auto [idx1, inserted1] = spList.addAfterExactMiss(std::move(sp1), exactKey);
    REQUIRE(inserted1);
    REQUIRE(idx1 == 0);
    // Same graph with different molecule order misses exact-key if compartments differ, or hits label dedup.
    BNGcore::PatternGraph pg2;
    auto* b2 = new BNGcore::Node(typeB);
    b2->set_compartment("PM");
    auto* a2 = new BNGcore::Node(typeA);
    a2->set_compartment("CP");
    pg2.add_node(b2);
    pg2.add_node(a2);
    bng::ast::Species sp2(bng::ast::SpeciesGraph(std::move(pg2), ""), 0.0, false, "");
    std::string exactKey2;
    REQUIRE(spList.findExact(sp2, exactKey2).has_value());
    REQUIRE(*spList.findExact(sp2, exactKey2) == 0);

    // Nauty-complete label check and lazy fingerprint backfill on non-nauty-complete species.
    REQUIRE(pg1.has_nauty_complete_label());
    BNGcore::PatternGraph pgRaw;
    pgRaw.set_raw_string("A().B()");
    REQUIRE_FALSE(pgRaw.has_nauty_complete_label());

    // Graph with a directed edge between two nodes of the same NodeType is not Nauty-complete
    // (because BNGCORE_NAUTY_DIGRAPH == 0 treats Nauty edges as undirected), triggering lazy
    // fingerprint backfill cleanly.
    BNGcore::PatternGraph pgSameTypeEdge;
    auto* s1 = new BNGcore::Node(typeA);
    auto* s2 = new BNGcore::Node(typeA);
    pgSameTypeEdge.add_node(s1);
    pgSameTypeEdge.add_node(s2);
    pgSameTypeEdge.add_edge(s1, s2);
    REQUIRE_FALSE(pgSameTypeEdge.has_nauty_complete_label());

    bng::ast::Species spSame1(bng::ast::SpeciesGraph(BNGcore::PatternGraph(pgSameTypeEdge), ""), 0.0, false, "");
    bng::ast::Species spSame2(bng::ast::SpeciesGraph(std::move(pgSameTypeEdge), ""), 0.0, false, "");
    auto [sIdx1, sIns1] = spList.add(std::move(spSame1));
    auto [sIdx2, sIns2] = spList.add(std::move(spSame2));
    REQUIRE(sIns1);
    REQUIRE_FALSE(sIns2);
    REQUIRE(sIdx1 == sIdx2);
}

TEST_CASE("RxnList open-addressed fast table grows, deduplicates, and preserves flags") {
    bng::ast::RxnList rxns;

    // Insert 100 distinct <=2-reactant/<=2-product reactions to trigger multiple fast-table growths.
    for (std::size_t i = 0; i < 100; ++i) {
        REQUIRE(rxns.add(bng::ast::Rxn(
            "r" + std::to_string(i), {i, i + 1}, {i + 2}, "kf", 1.0, "RuleA")));
    }
    REQUIRE(rxns.size() == 100);

    // Reversed reactant order must merge into the existing reaction and sum factors.
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn(
        "r0_rev", {1, 0}, {2}, "kf", 2.5, "RuleB")));
    REQUIRE(rxns.size() == 100);
    REQUIRE(rxns.all()[0].getFactor() == 3.5);

    // Distinct totalRate / absoluteFlux flags must NOT merge with default flags.
    REQUIRE(rxns.add(bng::ast::Rxn(
        "r0_total", {0, 1}, {2}, "kf", 1.0, "RuleA",
        std::nullopt, std::nullopt, false, false, true)));
    REQUIRE(rxns.add(bng::ast::Rxn(
        "r0_abs", {0, 1}, {2}, "kf", 1.0, "RuleA",
        std::nullopt, std::nullopt, false, true, false)));
    REQUIRE(rxns.size() == 102);

    // Fallback (>2 reactants) and local-rate reactions coexist cleanly without collision.
    REQUIRE(rxns.add(bng::ast::Rxn(
        "r_tri", {0, 1, 2}, {3}, "kf", 1.0, "RuleTri")));
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn(
        "r_tri_dup", {2, 0, 1}, {3}, "kf", 1.5, "RuleTri")));
    REQUIRE(rxns.size() == 103);
    REQUIRE(rxns.all()[102].getFactor() == 2.5);

    // Pre-reserve, distinct rateLaw with identical stoichiometry, shared rateExpression,
    // and lazy originRuleNames_ population.
    rxns.reserve(256);
    auto sharedExpr = std::make_shared<const std::optional<bng::ast::Expression>>(
        bng::ast::Expression::identifier("kf_other"));
    REQUIRE(rxns.add(bng::ast::Rxn(
        "r0_diff_rate", {0, 1}, {2}, "kf_other", 1.0, "RuleC", sharedExpr)));
    REQUIRE(rxns.size() == 104);
    REQUIRE(rxns.all()[103].getRateExpression().has_value());
    REQUIRE(rxns.all()[103].getRateExpression()->name() == "kf_other");
    REQUIRE(rxns.all()[103].getOriginRuleComment() == "RuleC");
    REQUIRE(rxns.all()[103].getOriginRuleNames().size() == 1);
    REQUIRE(rxns.all()[103].getOriginRuleNames()[0] == "RuleC");
    // Merged reaction 0 accumulated both RuleA and RuleB lazily.
    REQUIRE(rxns.all()[0].getOriginRuleComment() == "RuleA,RuleB");
    REQUIRE(rxns.all()[0].getOriginRuleNames().size() == 2);

    // addCompiled must deduplicate seamlessly with reactions previously added via add(),
    // drop null reactions, and preserve distinct totalRate flags.
    const std::string kf = "kf";
    const std::uint64_t kfHash = bng::ast::RxnList::hashRateLaw(kf);
    REQUIRE_FALSE(rxns.addCompiled(
        {1, 0}, 2, {2, 0}, 1, "R_comp", kf, kfHash, 0.5, "RuleD", sharedExpr, false));
    REQUIRE(rxns.size() == 104);
    REQUIRE(rxns.all()[0].getFactor() == 4.0);
    REQUIRE(rxns.all()[0].getOriginRuleComment() == "RuleA,RuleB,RuleD");

    // Null reaction (identical reactant and product multiset) must be dropped.
    REQUIRE_FALSE(rxns.addCompiled(
        {5, 6}, 2, {6, 5}, 2, "R_null", kf, kfHash, 1.0, "RuleNull", sharedExpr, false));
    REQUIRE(rxns.size() == 104);

    // New compiled reaction inserts cleanly with exact label and shared expression.
    REQUIRE(rxns.addCompiled(
        {300, 200}, 2, {400, 0}, 1, "R_new", kf, kfHash, 2.0, "RuleNew", sharedExpr, true));
    REQUIRE(rxns.size() == 105);
    REQUIRE(rxns.all()[104].getLabel() == "R_new|200,300->400");
    REQUIRE(rxns.all()[104].isTotalRate());
    REQUIRE(rxns.all()[104].getFactor() == 2.0);
    REQUIRE_FALSE(rxns.all()[104].getDelayExpression().has_value());

    // addCompiledBatch exercises the prefetch ring (>8 entries), cross-path dedup,
    // null-reaction dropping, and lazy compiled label formatting.
    std::vector<bng::ast::RxnList::CompiledRxnSpec> batch;
    batch.push_back({{200, 300}, {400, 0}, 0.75, 2, 1});  // dup of idx 104
    batch.push_back({{7, 8}, {8, 7}, 1.0, 2, 2});         // null reaction -> dropped
    for (std::size_t i = 0; i < 12; ++i) {
        batch.push_back({{600 + i, 500 + i}, {700 + i, 750 + i}, 1.25, 2, 2});
    }
    const std::size_t addedBatch = rxns.addCompiledBatch(
        batch.data(), batch.size(), "R_batch", kf, kfHash, "RuleBatch", sharedExpr, true);
    REQUIRE(addedBatch == 12);
    REQUIRE(rxns.size() == 117);
    REQUIRE(rxns.all()[104].getFactor() == 2.75);
    REQUIRE(rxns.all()[104].getOriginRuleComment() == "RuleNew,RuleBatch");
    REQUIRE(rxns.all()[105].getLabel() == "R_batch|500,600->700,750");
    REQUIRE(rxns.all()[116].getLabel() == "R_batch|511,611->711,761");

    // Outlined delayExpression_ must preserve value across copy and move.
    bng::ast::Rxn delayed(
        "r_delay", {0}, {1}, "kf", 1.0, "RuleDelay",
        std::nullopt, bng::ast::Expression::number(2.5), true, false, false);
    bng::ast::Rxn delayedCopy = delayed;
    REQUIRE(delayedCopy.getDelayExpression().has_value());
    REQUIRE(delayedCopy.getDelayExpression()->numberValue() == 2.5);
    REQUIRE(delayedCopy.isNonConsuming());

    // Origin-rule boundary preservation inside fastTable_ (keepOriginRule=true):
    // same stoichiometry + local rate from distinct rules stay separate, while
    // same origin rule merges seamlessly across add() and addCompiled().
    const std::string localRate = "kf|local:nUp=1;";
    const std::uint64_t localHash = bng::ast::RxnList::hashRateLaw(localRate);
    REQUIRE(rxns.addCompiled(
        {800, 0}, 1, {801, 0}, 1, "R_loc1", localRate, localHash, 1.0,
        "RuleLocA", sharedExpr, false, /*keepOriginRule=*/true));
    REQUIRE(rxns.addCompiled(
        {800, 0}, 1, {801, 0}, 1, "R_loc2", localRate, localHash, 2.0,
        "RuleLocB", sharedExpr, false, /*keepOriginRule=*/true));
    REQUIRE(rxns.size() == 119);
    REQUIRE_FALSE(rxns.add(bng::ast::Rxn(
        "r_loc_merge", {800}, {801}, localRate, 0.5, "RuleLocA")));
    REQUIRE(rxns.size() == 119);
    REQUIRE(rxns.all()[117].getFactor() == 1.5);
    REQUIRE(rxns.all()[118].getFactor() == 2.0);
}

TEST_CASE("SpeciesList::addKnownUnique lazily backfills indices on lookup and dedup") {
    BNGcore::EntityType typeA("A", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    BNGcore::EntityType typeB("B", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);

    auto makeMonomer = [](const BNGcore::EntityType& t) {
        BNGcore::PatternGraph pg;
        pg.add_node(new BNGcore::Node(t));
        return bng::ast::Species(bng::ast::SpeciesGraph(std::move(pg), ""), 0.0, false, "");
    };

    bng::ast::SpeciesList list;
    const std::size_t idxA = list.addKnownUnique(makeMonomer(typeA));
    const std::size_t idxB = list.addKnownUnique(makeMonomer(typeB));
    REQUIRE(idxA == 0);
    REQUIRE(idxB == 1);
    REQUIRE(list.size() == 2);

    // Subsequent findExact, add, and label queries must transparently backfill and deduplicate.
    std::string exactA;
    const auto foundA = list.findExact(makeMonomer(typeA), exactA);
    REQUIRE(foundA.has_value());
    REQUIRE(*foundA == idxA);

    const auto [dupB, insertedB] = list.add(makeMonomer(typeB));
    REQUIRE_FALSE(insertedB);
    REQUIRE(dupB == idxB);

    const std::string labelA = list.get(idxA).getSpeciesGraph().canonicalLabel();
    REQUIRE(list.containsLabel(labelA));
    REQUIRE(list.indexOfLabel(labelA) == idxA);
}

TEST_CASE("RxnIndexList inline and overflow storage with ColdExtra copy/move") {
    using bng::ast::Rxn;
    using bng::ast::RxnIndexList;

    // Inline sizes 0, 1, 2
    RxnIndexList empty;
    REQUIRE(empty.empty());
    REQUIRE(empty.size() == 0);
    REQUIRE(empty == std::vector<std::size_t>{});

    const std::size_t oneArr[1] = {42};
    RxnIndexList one(oneArr, 1);
    REQUIRE(one.size() == 1);
    REQUIRE(one[0] == 42);
    REQUIRE(one.front() == 42);
    REQUIRE(one.back() == 42);

    RxnIndexList two(std::vector<std::size_t>{9, 3});
    REQUIRE(two.size() == 2);
    std::sort(two.begin(), two.end());
    REQUIRE(two == std::vector<std::size_t>({3, 9}));

    // Overflow size >= 3 (heap path), copy, move, and assignment across inline<->heap
    RxnIndexList many(std::vector<std::size_t>{10, 20, 30, 40});
    REQUIRE(many.size() == 4);
    REQUIRE(many.at(3) == 40);
    RxnIndexList manyCopy(many);
    REQUIRE(manyCopy == std::vector<std::size_t>({10, 20, 30, 40}));
    RxnIndexList manyMoved(std::move(manyCopy));
    REQUIRE(manyMoved.size() == 4);
    REQUIRE(manyCopy.empty());

    // Inline -> heap and heap -> inline assignments
    one = manyMoved;
    REQUIRE(one == std::vector<std::size_t>({10, 20, 30, 40}));
    one = two;
    REQUIRE(one == std::vector<std::size_t>({3, 9}));
    std::vector<std::size_t> converted = manyMoved;
    REQUIRE(converted == std::vector<std::size_t>({10, 20, 30, 40}));

    // Rxn ColdExtra (originRuleNames + delayExpression) copy and move independence
    Rxn rxn("r_multi", {1, 2, 3}, {4, 5, 6}, "k1", 1.0, "RuleA",
            std::nullopt, bng::ast::Expression::number(3.5), true, false, false);
    rxn.addOriginRuleName("RuleB");
    Rxn rxnCopy(rxn);
    rxnCopy.addOriginRuleName("RuleC");
    REQUIRE(rxn.getOriginRuleComment() == "RuleA,RuleB");
    REQUIRE(rxnCopy.getOriginRuleComment() == "RuleA,RuleB,RuleC");
    REQUIRE(rxnCopy.getDelayExpression().has_value());
    REQUIRE(rxnCopy.getDelayExpression()->numberValue() == 3.5);
    REQUIRE(rxnCopy.getReactants() == std::vector<std::size_t>({1, 2, 3}));
    REQUIRE(rxnCopy.getProducts() == std::vector<std::size_t>({4, 5, 6}));

    Rxn rxnAssigned("r_tmp", {0}, {1}, "k0", 1.0, "RuleTmp");
    rxnAssigned = rxnCopy;
    REQUIRE(rxnAssigned.getOriginRuleComment() == "RuleA,RuleB,RuleC");
    REQUIRE(rxnAssigned.getDelayExpression()->numberValue() == 3.5);
    Rxn rxnMoved(std::move(rxnAssigned));
    REQUIRE(rxnMoved.getOriginRuleComment() == "RuleA,RuleB,RuleC");
    REQUIRE(rxnMoved.getDelayExpression()->numberValue() == 3.5);
}

TEST_CASE("Two-watermark SpeciesList preserves exact and compartmented lazy dedup") {
    // Compartmented SpeciesList two-watermark lazy indexing: addKnownUnique + findExact + label lookup.
    BNGcore::EntityType typeM("M", BNGcore::ENTITY_NODE_TYPE, BNGcore::NULL_STATE_TYPE);
    auto makeCompMonomer = [&](const std::string& comp) {
        BNGcore::PatternGraph pg;
        auto* n = new BNGcore::Node(typeM);
        n->set_compartment(comp);
        pg.add_node(n);
        return bng::ast::Species(bng::ast::SpeciesGraph(std::move(pg), comp), 0.0, false, comp);
    };
    bng::ast::SpeciesList list;
    const std::size_t i0 = list.addKnownUnique(makeCompMonomer("EC"));
    const std::size_t i1 = list.addKnownUnique(makeCompMonomer("CP"));
    REQUIRE(i0 == 0);
    REQUIRE(i1 == 1);
    std::string exactKey;
    const auto hitEC = list.findExact(makeCompMonomer("EC"), exactKey);
    REQUIRE(hitEC.has_value());
    REQUIRE(*hitEC == i0);
    const auto [dupCP, insertedCP] = list.add(makeCompMonomer("CP"));
    REQUIRE_FALSE(insertedCP);
    REQUIRE(dupCP == i1);
}
