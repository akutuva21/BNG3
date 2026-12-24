#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomizer/archive.hpp"
#include "atomizer/atomizer.hpp"
#include "atomizer/comp_flattener.hpp"

namespace {

using namespace bng::atomizer;

void append_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

struct ZipEntryInput {
    std::string name;
    std::string content;
};

// Build a valid STORED (method 0) ZIP archive in pure C++20 for unit tests.
std::vector<uint8_t> make_stored_zip(const std::vector<ZipEntryInput>& entries) {
    std::vector<uint8_t> out;
    struct CentralRecord {
        std::string name;
        uint32_t crc = 0;
        uint32_t size = 0;
        uint32_t offset = 0;
    };
    std::vector<CentralRecord> records;

    for (const auto& e : entries) {
        uint32_t offset = static_cast<uint32_t>(out.size());
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(e.content.data());
        uint32_t crc = crc32(ptr, e.content.size());
        uint32_t sz = static_cast<uint32_t>(e.content.size());
        uint16_t nlen = static_cast<uint16_t>(e.name.size());

        // Local file header
        append_u32_le(out, 0x04034B50u);
        append_u16_le(out, 20);
        append_u16_le(out, 0);
        append_u16_le(out, 0); // STORED
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u32_le(out, crc);
        append_u32_le(out, sz);
        append_u32_le(out, sz);
        append_u16_le(out, nlen);
        append_u16_le(out, 0);
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), e.content.begin(), e.content.end());

        records.push_back({e.name, crc, sz, offset});
    }

    uint32_t cd_offset = static_cast<uint32_t>(out.size());
    for (const auto& r : records) {
        uint16_t nlen = static_cast<uint16_t>(r.name.size());
        append_u32_le(out, 0x02014B50u);
        append_u16_le(out, 20);
        append_u16_le(out, 20);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u32_le(out, r.crc);
        append_u32_le(out, r.size);
        append_u32_le(out, r.size);
        append_u16_le(out, nlen);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u16_le(out, 0);
        append_u32_le(out, 0);
        append_u32_le(out, r.offset);
        out.insert(out.end(), r.name.begin(), r.name.end());
    }
    uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;

    // End of central directory
    append_u32_le(out, 0x06054B50u);
    append_u16_le(out, 0);
    append_u16_le(out, 0);
    append_u16_le(out, static_cast<uint16_t>(records.size()));
    append_u16_le(out, static_cast<uint16_t>(records.size()));
    append_u32_le(out, cd_size);
    append_u32_le(out, cd_offset);
    append_u16_le(out, 0);
    return out;
}

} // namespace

TEST_CASE("Atomizer Stage 1: basic L3V2 core parsing and localParameter scoping", "[atomizer_stage1]") {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="simple_rxn" name="Simple Reaction">
    <listOfCompartments>
      <compartment id="cell" spatialDimensions="3" size="2" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="cell" initialConcentration="5" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="cell" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k1</ci><ci>A</ci><ci>k_loc</ci></apply>
          </math>
          <listOfLocalParameters>
            <localParameter id="k_loc" value="2.0"/>
          </listOfLocalParameters>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>)";

    SBMLModel m = parse_sbml_ir(xml);
    REQUIRE(m.id == "simple_rxn");
    REQUIRE(m.level == 3);
    REQUIRE(m.version == 2);
    REQUIRE(m.compartments.contains("cell"));
    REQUIRE(m.compartments.at("cell").size == Catch::Approx(2.0));
    REQUIRE(m.species.contains("A"));
    REQUIRE(m.species.at("A").initial_concentration == Catch::Approx(5.0));
    REQUIRE(m.parameters.contains("k1"));
    REQUIRE(m.reactions.contains("r1"));
    REQUIRE(m.reactions.at("r1").kinetic_law.has_value());
    REQUIRE(m.reactions.at("r1").kinetic_law->local_parameters.size() == 1);
    REQUIRE(m.reactions.at("r1").kinetic_law->local_parameters[0].id == "k_loc");
    REQUIRE(m.reactions.at("r1").kinetic_law->local_parameters[0].scope == "local");
    REQUIRE(m.reactions.at("r1").kinetic_law->math.find("k_loc") != std::string::npos);
}

TEST_CASE("Atomizer Stage 1: L3V2 optional math and static stoichiometry folding", "[atomizer_stage1]") {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="l3v2_optional_math">
    <listOfCompartments>
      <compartment id="c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialAmount="3" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfInitialAssignments>
      <initialAssignment symbol="X"/>
    </listOfInitialAssignments>
    <listOfRules>
      <assignmentRule variable="X"/>
    </listOfRules>
  </model>
</sbml>)";

    SBMLModel m = parse_sbml_ir(xml);
    REQUIRE(m.initial_assignments.empty());
    REQUIRE(m.rules.empty());
    bool saw_missing_math = false;
    for (const auto& w : m.import_warnings) {
        if (w.category == "missingMath") {
            saw_missing_math = true;
        }
    }
    REQUIRE(saw_missing_math);
}

TEST_CASE("Atomizer Stage 1: comp hierarchical flattening, deletion, and replacement", "[atomizer_stage1]") {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core"
      xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1"
      level="3" version="2" comp:required="true">
  <model id="main_model">
    <listOfCompartments>
      <compartment id="main_c" size="1" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="MainS" compartment="main_c" initialAmount="10" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false">
        <comp:listOfReplacedElements>
          <comp:replacedElement comp:idRef="SubS" comp:submodelRef="sub1"/>
        </comp:listOfReplacedElements>
      </species>
    </listOfSpecies>
    <comp:listOfSubmodels>
      <comp:submodel comp:id="sub1" comp:modelRef="SubDef">
        <comp:listOfDeletions>
          <comp:deletion comp:idRef="DeadS"/>
        </comp:listOfDeletions>
      </comp:submodel>
    </comp:listOfSubmodels>
  </model>
  <comp:listOfModelDefinitions>
    <comp:modelDefinition id="SubDef">
      <listOfCompartments>
        <compartment id="sub_c" size="1" constant="true"/>
      </listOfCompartments>
      <listOfSpecies>
        <species id="SubS" compartment="sub_c" initialAmount="2" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
        <species id="DeadS" compartment="sub_c" initialAmount="99" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      </listOfSpecies>
      <listOfReactions>
        <reaction id="r_sub" reversible="false">
          <listOfReactants>
            <speciesReference species="SubS" stoichiometry="1" constant="true"/>
          </listOfReactants>
          <kineticLaw>
            <math xmlns="http://www.w3.org/1998/Math/MathML">
              <apply><times/><cn>0.1</cn><ci>SubS</ci></apply>
            </math>
          </kineticLaw>
        </reaction>
      </listOfReactions>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>)";

    SBMLModel m = parse_sbml_ir(xml);
    REQUIRE(m.species.contains("MainS"));
    REQUIRE(!m.species.contains("sub1__SubS"));
    REQUIRE(!m.species.contains("sub1__DeadS"));
    REQUIRE(m.reactions.contains("sub1__r_sub"));
    REQUIRE(m.reactions.at("sub1__r_sub").reactants.size() == 1);
    REQUIRE(m.reactions.at("sub1__r_sub").reactants[0].species == "MainS");
    REQUIRE(m.reactions.at("sub1__r_sub").kinetic_law.has_value());
    REQUIRE(m.reactions.at("sub1__r_sub").kinetic_law->math.find("MainS") != std::string::npos);
}

TEST_CASE("Atomizer Stage 1: required unknown package warning and req changedMath refusal", "[atomizer_stage1]") {
    const std::string xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:spatial="http://www.sbml.org/sbml/level3/version1/spatial/version1"
      level="3" version="1" spatial:required="true">
  <model id="bad_pkg"/>
</sbml>)";
    SBMLModel m = parse_sbml_ir(xml);
    bool saw_spatial = false;
    for (const auto& w : m.import_warnings) {
        if (w.category == "package:spatial" && w.severity == "dropped") {
            saw_spatial = true;
        }
    }
    REQUIRE(saw_spatial);

    const std::string req_xml = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:req="http://www.sbml.org/sbml/level3/version1/req/version1"
      level="3" version="1" req:required="true">
  <model id="req_changed">
    <listOfRules>
      <assignmentRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math>
        <req:listOfChangedMaths>
          <req:changedMath req:changedBy="http://www.sbml.org/sbml/level3/version1/spatial/version1" req:viableWithoutChange="false"/>
        </req:listOfChangedMaths>
      </assignmentRule>
    </listOfRules>
  </model>
</sbml>)";
    REQUIRE_THROWS_AS(parse_sbml_ir(req_xml), std::runtime_error);
}

TEST_CASE("Atomizer Stage 1: MD5 digest and archive extraction", "[atomizer_stage1]") {
    REQUIRE(md5_hex("abc") == "900150983cd24fb0d6963f7d28e17f72");

    const std::string sbml_doc = R"(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="from_omex"/>
</sbml>)";
    const std::string manifest = R"(<?xml version="1.0" encoding="UTF-8"?>
<omexManifest xmlns="http://identifiers.org/combine.specifications/omex-manifest">
  <content location="." format="http://identifiers.org/combine.specifications/omex"/>
  <content location="./manifest.xml" format="http://identifiers.org/combine.specifications/omex-manifest"/>
  <content location="./model.xml" format="http://identifiers.org/combine.specifications/sbml" master="true"/>
</omexManifest>)";

    auto zip = make_stored_zip({
        {"manifest.xml", manifest},
        {"model.xml", sbml_doc},
    });

    auto res = extract_sbml_from_archive(std::span<const uint8_t>(zip.data(), zip.size()));
    REQUIRE(res.member == "model.xml");
    REQUIRE(res.sbml == sbml_doc);
    REQUIRE(res.manifest_member == std::optional<std::string>("manifest.xml"));

    auto bad_zip = make_stored_zip({{"../escape.xml", sbml_doc}});
    REQUIRE_THROWS_AS(
        extract_sbml_from_archive(std::span<const uint8_t>(bad_zip.data(), bad_zip.size())),
        std::runtime_error);
}

TEST_CASE("Atomizer Stage 1: declared_package_uris raw pre-scan preserves exact results",
          "[atomizer_stage1]") {
    const std::string core =
        R"(<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">)"
        R"(<model id="m"/></sbml>)";
    CHECK(declared_package_uris(core).empty());

    const std::string upper =
        R"(<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" )"
        R"(xmlns:comp="HTTP://WWW.SBML.ORG/SBML/LEVEL3/VERSION1/COMP/VERSION1" level="3" version="1">)"
        R"(<model id="m"/></sbml>)";
    auto upper_pkgs = declared_package_uris(upper);
    REQUIRE(upper_pkgs.contains("comp"));
    CHECK(upper_pkgs.at("comp") == "HTTP://WWW.SBML.ORG/SBML/LEVEL3/VERSION1/COMP/VERSION1");

    // Entity-encoded '/' characters are decoded by the XML parser, so the raw
    // text never contains the URI shape; the pre-scan must defer to the walk.
    const std::string entity =
        R"(<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" )"
        R"(xmlns:fbc="http://www.sbml.org/sbml/level3&#47;version1&#47;fbc&#47;version2" level="3" version="1">)"
        R"(<model id="m"/></sbml>)";
    auto entity_pkgs = declared_package_uris(entity);
    REQUIRE(entity_pkgs.contains("fbc"));
    CHECK(entity_pkgs.at("fbc") == "http://www.sbml.org/sbml/level3/version1/fbc/version2");

    // A URI shape inside a comment is not an attribute: the exact walk still
    // returns no packages.
    const std::string comment =
        R"(<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">)"
        R"(<!-- http://www.sbml.org/sbml/level3/version1/comp/version1 --><model id="m"/></sbml>)";
    CHECK(declared_package_uris(comment).empty());
}
