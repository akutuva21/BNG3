#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "host_abi.h"
#include "host_json.hpp"

namespace {

class InterchangeHostClient {
public:
    InterchangeHostClient() : ctx_(bng_host_open()) {
        REQUIRE(bng_host_abi() == BNG_HOST_ABI_VERSION);
        REQUIRE(ctx_ != 0);
    }
    ~InterchangeHostClient() {
        bng_host_close(ctx_);
    }

    struct CallResult {
        std::string json;
        std::vector<std::vector<uint8_t>> rawBuffers;
    };

    CallResult call(const std::string& reqJson) {
        uint32_t respHandle = 0;
        const int32_t rc = bng_host_call(
            ctx_,
            reinterpret_cast<const uint8_t*>(reqJson.data()),
            static_cast<uint32_t>(reqJson.size()),
            &respHandle);
        REQUIRE(rc == BNG_HOST_OK);
        REQUIRE(respHandle != 0);

        CallResult out;
        uint32_t sz0 = 0;
        REQUIRE(bng_host_buffer_size(ctx_, respHandle, 0, &sz0) == BNG_HOST_OK);
        out.json.resize(sz0);
        if (sz0 > 0) {
            REQUIRE(bng_host_copy(
                        ctx_, respHandle, 0, 0,
                        reinterpret_cast<uint8_t*>(out.json.data()), sz0) == BNG_HOST_OK);
        }

        for (uint32_t idx = 1; idx < 8; ++idx) {
            uint32_t sz = 0;
            if (bng_host_buffer_size(ctx_, respHandle, idx, &sz) != BNG_HOST_OK) {
                break;
            }
            std::vector<uint8_t> buf(sz);
            if (sz > 0) {
                REQUIRE(bng_host_copy(ctx_, respHandle, idx, 0, buf.data(), sz) == BNG_HOST_OK);
            }
            out.rawBuffers.push_back(std::move(buf));
        }

        REQUIRE(bng_host_release(ctx_, respHandle) == BNG_HOST_OK);
        return out;
    }

private:
    uint32_t ctx_ = 0;
};

constexpr const char* kSimpleDecayBngl = R"bngl(
begin model
begin parameters
  k1 0.25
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
begin reaction rules
  R1: A() -> B() k1
end reaction rules
end model
)bngl";

std::string jsonEscapeRaw(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

}  // namespace

TEST_CASE("bng3_interchange hello provenance and capabilities", "[host][interchange]") {
    InterchangeHostClient client;
    auto res = client.call(R"({"op":"hello"})");
    REQUIRE(res.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(res.json.find("\"module_kind\":\"bng3_interchange\"") != std::string::npos);
    REQUIRE(res.json.find("\"engine_core\":\"interchange\"") != std::string::npos);
    REQUIRE(res.json.find("\"sbml_to_bngl\"") != std::string::npos);
    REQUIRE(res.json.find("\"bngl_to_export\"") != std::string::npos);
    REQUIRE(res.json.find("\"analyze\"") != std::string::npos);
}

TEST_CASE("bng3_interchange bngl_to_export covers all 7 formats and round-trips sbml_to_bngl", "[host][interchange]") {
    InterchangeHostClient client;
    const std::string bnglEsc = jsonEscapeRaw(kSimpleDecayBngl);

    for (const char* fmt : {"bngl", "bngl_formatted", "net", "ode", "sbml", "sbml_multi", "sedml", "omex"}) {
        const std::string req =
            std::string(R"({"op":"bngl_to_export","bngl_source":)") + bnglEsc +
            R"(,"format":")" + fmt + R"("})";
        auto res = client.call(req);
        INFO("format=" << fmt << " json=" << res.json);
        REQUIRE(res.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(res.rawBuffers.size() == 1);
        REQUIRE(!res.rawBuffers[0].empty());

        if (std::string(fmt) == "omex") {
            REQUIRE(res.json.find("\"files\":[") != std::string::npos);
            REQUIRE(res.json.find("manifest.xml") != std::string::npos);
            REQUIRE(res.json.find("experiment.sedml") != std::string::npos);
        } else if (std::string(fmt) == "sbml") {
            const std::string sbmlXml(res.rawBuffers[0].begin(), res.rawBuffers[0].end());
            const std::string impReq =
                std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(sbmlXml) + "}";
            auto impRes = client.call(impReq);
            INFO("sbml_to_bngl json=" << impRes.json);
            REQUIRE(impRes.json.find("\"ok\":true") != std::string::npos);
            REQUIRE(impRes.json.find("begin model") != std::string::npos);
        }
    }
}

TEST_CASE("bng3_interchange sbml_to_bngl supports comp, linear algebraicRule, and events while failing closed on fbc", "[host][interchange]") {
    InterchangeHostClient client;
    const std::string compXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1"
      level="3" version="1" comp:required="true">
  <model id="comp_test">
    <comp:listOfSubmodels>
      <comp:submodel comp:id="sub1" comp:modelRef="sub_def"/>
    </comp:listOfSubmodels>
  </model>
  <comp:listOfModelDefinitions>
    <comp:modelDefinition id="sub_def">
      <listOfCompartments>
        <compartment id="c" spatialDimensions="3" size="1" constant="true"/>
      </listOfCompartments>
      <listOfSpecies>
        <species id="X" compartment="c" initialAmount="10" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      </listOfSpecies>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>)xml";

    auto compRes = client.call(
        std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(compXml) + "}");
    INFO("compRes=" << compRes.json);
    REQUIRE(compRes.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(compRes.json.find("\"status\":\"complete\"") != std::string::npos);
    REQUIRE(compRes.json.find("begin model") != std::string::npos);

    const std::string algXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="alg_linear">
    <listOfParameters><parameter id="a" value="1" constant="false"/></listOfParameters>
    <listOfRules>
      <algebraicRule><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>a</ci></math></algebraicRule>
    </listOfRules>
  </model>
</sbml>)xml";
    auto algRes = client.call(
        std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(algXml) + "}");
    INFO("algRes=" << algRes.json);
    REQUIRE(algRes.json.find("\"ok\":true") != std::string::npos);

    const std::string fbcXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core"
      xmlns:fbc="http://www.sbml.org/sbml/level3/version1/fbc/version2"
      level="3" version="1" fbc:required="false">
  <model id="fbc_test">
    <fbc:listOfObjectives fbc:activeObjective="obj">
      <fbc:objective fbc:id="obj" fbc:type="maximize"/>
    </fbc:listOfObjectives>
  </model>
</sbml>)xml";

    auto fbcRes = client.call(
        std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(fbcXml) + "}");
    INFO("fbcRes=" << fbcRes.json);
    REQUIRE(fbcRes.json.find("\"ok\":false") != std::string::npos);
    REQUIRE(fbcRes.json.find("\"status\":\"unsupported\"") != std::string::npos);
    REQUIRE(fbcRes.json.find("\"code\":\"UNSUPPORTED_SBML_PACKAGE\"") != std::string::npos);
    REQUIRE(fbcRes.json.find("\"unsupported_packages\":[\"fbc\"]") != std::string::npos);
    REQUIRE(fbcRes.json.find("\"native_route_hint\":\"bionetgen.from_sbml()\"") != std::string::npos);

    const std::string nlAlgXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="nl_alg">
    <listOfParameters><parameter id="a" value="1" constant="false"/></listOfParameters>
    <listOfRules>
      <algebraicRule><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><minus/><apply><power/><ci>a</ci><cn>2</cn></apply><cn>4</cn></apply>
      </math></algebraicRule>
    </listOfRules>
  </model>
</sbml>)xml";
    auto nlAlgRes = client.call(
        std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(nlAlgXml) + "}");
    INFO("nlAlgRes=" << nlAlgRes.json);
    REQUIRE(nlAlgRes.json.find("\"ok\":false") != std::string::npos);
    REQUIRE(nlAlgRes.json.find("\"status\":\"unsupported\"") != std::string::npos);
    REQUIRE(nlAlgRes.json.find("\"code\":\"UNSUPPORTED_SBML_FEATURE\"") != std::string::npos);
    REQUIRE(nlAlgRes.json.find("\"native_route_hint\":\"bionetgen.from_sbml()\"") != std::string::npos);
}

TEST_CASE("bng3_interchange sbml_to_bngl fails closed on nonlinear DAE even when allow_lossy is true", "[host][interchange][dae]") {
    InterchangeHostClient client;
    const std::string daeXml = R"xml(<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="dae_nl">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialConcentration="3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfRules>
      <algebraicRule>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><minus/><apply><times/><ci>A</ci><ci>B</ci></apply><cn>6</cn></apply>
        </math>
      </algebraicRule>
    </listOfRules>
  </model>
</sbml>)xml";

    auto daeLossyRes = client.call(
        std::string(R"({"op":"sbml_to_bngl","sbml_xml":)") + jsonEscapeRaw(daeXml) +
        R"(,"options":{"allow_lossy":true}})");
    INFO("daeLossyRes=" << daeLossyRes.json);
    REQUIRE(daeLossyRes.json.find("\"ok\":false") != std::string::npos);
    REQUIRE(daeLossyRes.json.find("\"status\":\"unsupported\"") != std::string::npos);
    REQUIRE(daeLossyRes.json.find("\"code\":\"UNSUPPORTED_SBML_FEATURE\"") != std::string::npos);
    REQUIRE(daeLossyRes.json.find("\"native_route_hint\":\"bionetgen.from_sbml()\"") != std::string::npos);
}

TEST_CASE("bng3_interchange analyze supports all 12 analysis kinds", "[host][interchange]") {
    InterchangeHostClient client;
    const std::string bnglEsc = jsonEscapeRaw(kSimpleDecayBngl);

    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"crnt","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"deficiency\"") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"fim","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"eigenvalues\"") != std::string::npos);

        bng::host::JsonValue root;
        std::string parseErr;
        REQUIRE(bng::host::JsonParser(r.json).parseRootObject(root, parseErr));
        const auto findMember = [](const bng::host::JsonValue& obj, const char* key) -> const bng::host::JsonValue* {
            for (const auto& m : obj.asObject()) {
                if (m.first == key) return &m.second;
            }
            return nullptr;
        };
        const auto* resultObj = findMember(root, "result");
        REQUIRE(resultObj != nullptr);
        REQUIRE(resultObj->isObject());

        const auto* paramNames = findMember(*resultObj, "parameterNames");
        REQUIRE(paramNames != nullptr);
        REQUIRE(paramNames->isArray());
        const std::size_t P = paramNames->asArray().size();
        REQUIRE(P >= 1);

        const auto* fisher = findMember(*resultObj, "fisherMatrix");
        const auto* corr = findMember(*resultObj, "correlationMatrix");
        const auto* cov = findMember(*resultObj, "covarianceMatrix");
        const auto* evecs = findMember(*resultObj, "eigenvectors");
        const auto* vif = findMember(*resultObj, "vif");
        const auto* normEigs = findMember(*resultObj, "normalizedEigenvalues");
        const auto* nullVecs = findMember(*resultObj, "nullspaceVectors");
        REQUIRE(fisher != nullptr);
        REQUIRE(corr != nullptr);
        REQUIRE(cov != nullptr);
        REQUIRE(evecs != nullptr);
        REQUIRE(vif != nullptr);
        REQUIRE(normEigs != nullptr);
        REQUIRE(nullVecs != nullptr);
        REQUIRE(vif->isArray());
        REQUIRE(vif->asArray().size() == P);
        REQUIRE(normEigs->isArray());
        REQUIRE(normEigs->asArray().size() == P);
        REQUIRE(nullVecs->isArray());

        for (const auto* mat : {fisher, corr, cov, evecs}) {
            REQUIRE(mat->isArray());
            REQUIRE(mat->asArray().size() == P);
            for (std::size_t i = 0; i < P; ++i) {
                REQUIRE(mat->asArray()[i].isArray());
                REQUIRE(mat->asArray()[i].asArray().size() == P);
            }
        }
        for (std::size_t i = 0; i < P; ++i) {
            CHECK(corr->asArray()[i].asArray()[i].asNumber() == Catch::Approx(1.0).margin(1e-9));
            for (std::size_t j = 0; j < P; ++j) {
                CHECK(fisher->asArray()[i].asArray()[j].asNumber() == Catch::Approx(fisher->asArray()[j].asArray()[i].asNumber()).margin(1e-9));
                CHECK(corr->asArray()[i].asArray()[j].asNumber() == Catch::Approx(corr->asArray()[j].asArray()[i].asNumber()).margin(1e-9));
            }
        }
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"flux","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"maxTrajectoryResidual\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"bifurcation_stability","bngl_source":)") +
            bnglEsc + R"(,"options":{"parameter_name":"k1","param_min":0.1,"param_max":0.5,"num_steps":5}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"forwardCount\"") != std::string::npos);
    }
    {
        // Issue #1217 regression: strictly monostable reversible binding (2 conservation laws)
        // must not emit spurious SADDLE_NODE bifurcations through host interchange.
        const std::string bindingBngl =
            "begin model\n"
            "begin parameters\n  kf 0.1\n  kr 0.5\nend parameters\n"
            "begin molecule types\n  A(b)\n  B(a)\nend molecule types\n"
            "begin seed species\n  A(b) 100\n  B(a) 80\nend seed species\n"
            "begin observables\n  Molecules C A(b!1).B(a!1)\nend observables\n"
            "begin reaction rules\n  A(b) + B(a) <-> A(b!1).B(a!1) kf, kr\nend reaction rules\n"
            "end model\n";
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"bifurcation_stability","bngl_source":)") +
            jsonEscapeRaw(bindingBngl) +
            R"(,"options":{"parameter_name":"kf","param_min":0.01,"param_max":1.0,"num_steps":40,"bidirectional":true}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"hasSaddleNode\": false") != std::string::npos);
        REQUIRE(r.json.find("\"hasBistability\": false") != std::string::npos);
        REQUIRE(r.json.find("SADDLE_NODE") == std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"network_metrics","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"numNodes\"") != std::string::npos);
        REQUIRE(r.json.find("\"centralityComputed\"") != std::string::npos);
        REQUIRE(r.json.find("\"betweenness\"") != std::string::npos);
        REQUIRE(r.json.find("\"closeness\"") != std::string::npos);
        REQUIRE(r.json.find("\"pagerank\"") != std::string::npos);
        REQUIRE(r.json.find("\"localClustering\"") != std::string::npos);
        REQUIRE(r.json.find("\"communityIds\"") != std::string::npos);
    }
    {
        auto r = client.call(
            R"({"op":"analyze","analysis":"bpsl","options":{"spec":"monotone_decreasing A\nbounds A 0 100\n","time":[0,1,2,3],"observables":{"A":[100,60,30,10]}}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"allSatisfied\": true") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"qssa_reduction","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"accepted\"") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"lna","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"variances\"") != std::string::npos);

        auto tc = client.call(
            std::string(R"({"op":"analyze","analysis":"lna","bngl_source":)") + bnglEsc +
            R"(,"options":{"time_course":true,"t_end":4.0,"n_steps":4}})");
        REQUIRE(tc.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(tc.json.find("\"timePoints\"") != std::string::npos);
        REQUIRE(tc.json.find("\"means\"") != std::string::npos);
        REQUIRE(tc.json.find("\"variances\"") != std::string::npos);
        REQUIRE(tc.json.find("\"fano\"") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"rule_blocker","bngl_source":)") + bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"totalRules\"") != std::string::npos);
        auto p = client.call(std::string(R"({"op":"analyze","analysis":"species_provenance","bngl_source":)") + bnglEsc + R"(,"options":{"species_index":0}})");
        REQUIRE(p.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(p.json.find("\"reachable\": true") != std::string::npos);
    }
    {
        auto r = client.call(
            R"({"op":"analyze","analysis":"nca","options":{"times":[0,1,2,4,6,8],"concentrations":[100,77.88,60.65,36.79,22.31,13.53],"dose":1000}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"cmax\"") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"first_passage_time","bngl_source":)") + bnglEsc + R"(,"options":{"observable_name":"A_obs","threshold":50,"comparison":"<=","t_max":20,"num_trajectories":20,"seed":7}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"absorbedFraction\"") != std::string::npos);
        auto r2 = client.call(std::string(R"({"op":"analyze","analysis":"reaction_information_theory","bngl_source":)") + bnglEsc + R"(,"options":{"t_end":10,"num_time_bins":16,"seed":7}})");
        REQUIRE(r2.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r2.json.find("\"infoTheory\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"fit_parameters","bngl_source":)") + bnglEsc +
            R"(,"options":{"parameter_names":["k1"],"observable_names":["A_obs"],"time_points":[0,1,2,4],"observed_values":[[100],[70.47],[49.66],[24.66]],"lower_bounds":[0.05],"upper_bounds":[1.0],"initial_guess":[0.5],"max_evaluations":80}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"bestParams\"") != std::string::npos);
    }
    {
        auto r = client.call(std::string(R"({"op":"analyze","analysis":"sobol_bngl","bngl_source":)") + bnglEsc + R"(,"options":{"parameter_names":["k1"],"lower_bounds":[0.1],"upper_bounds":[0.5],"observable_name":"A_obs","eval_time":2.0,"base_samples":16,"seed":42}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"s1\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"profile_likelihood","bngl_source":)") + bnglEsc +
            R"(,"options":{"parameter_names":["k1"],"observable_names":["A_obs"],"time_points":[0,1,2],"observed_values":[[100],[77.88],[60.65]],"lower_bounds":[0.1],"upper_bounds":[0.5],"mle_params":[0.25],"num_grid_points":5,"max_evaluations":30}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"profiles\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"abc_smc","bngl_source":)") + bnglEsc +
            R"(,"options":{"parameter_names":["k1"],"observable_names":["A_obs"],"time_points":[0,1,2],"observed_values":[[100],[77.88],[60.65]],"lower_bounds":[0.05],"upper_bounds":[0.8],"num_particles":20,"max_populations":2,"max_evaluations_per_pop":80}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"posteriorMean\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"sobol","bngl_source":)") + bnglEsc +
            R"(,"options":{"parameter_names":["k1"],"lower_bounds":[0.1],"upper_bounds":[0.5],"observable":"A_obs","t_end":2,"n_steps":5,"base_samples":8,"num_bootstrap":10}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"s1\"") != std::string::npos);
    }
    {
        auto r = client.call(
            R"({"op":"analyze","analysis":"temporal_it","options":{"series":[[1,0],[0.5,1],[0,0.5],[0.5,0],[1,0.5],[0.5,1]],"channel_names":["X","Y"],"num_time_bins":6}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"numChannels\": 2") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"conservation_laws","bngl_source":)") +
            bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"numLaws\": 1") != std::string::npos);
        REQUIRE(r.json.find("\"conservedTotal\"") != std::string::npos);
        REQUIRE(r.json.find("\"speciesNames\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"stiffness","bngl_source":)") +
            bnglEsc + "}");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"stiffnessRatio\"") != std::string::npos);
        REQUIRE(r.json.find("\"recommendedSolver\"") != std::string::npos);
        REQUIRE(r.json.find("\"category\"") != std::string::npos);
    }
    {
        auto r = client.call(
            R"({"op":"analyze","analysis":"residuals","options":{"sim_times":[0,1,4],"sim_observables":{"A_obs":[100,80,20]},"experimental_data":[{"time":0,"observables":{"A_obs":100}},{"time":2.5,"observables":{"A_obs":52}}]}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"by_observable\"") != std::string::npos);
        REQUIRE(r.json.find("\"normality_hint\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"posterior_predictive","bngl_source":)") + bnglEsc +
            R"(,"options":{"parameter_names":["k1"],"particles":[[0.2],[0.3],[0.4]],"weights":[0.2,0.6,0.2],"n_samples":8,"t_end":2,"n_steps":4,"credible_levels":[0.5,0.9],"method":"ode","seed":42}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"n_successful\":8") != std::string::npos);
        REQUIRE(r.json.find("\"bands\"") != std::string::npos);
    }
    {
        auto r = client.call(
            std::string(R"({"op":"analyze","analysis":"mass_balance","bngl_source":)") + bnglEsc +
            R"(,"options":{"check_expanded_reactions":true}})");
        REQUIRE(r.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(r.json.find("\"balanced\":false") != std::string::npos);
        REQUIRE(r.json.find("A: 1 -> 0 (-1)") != std::string::npos);
        REQUIRE(r.json.find("B: 0 -> 1 (+1)") != std::string::npos);
    }
}

TEST_CASE("Selected LNA endpoint: analytic limits and dense reference","[host][interchange][lna-selected]") {
    InterchangeHostClient client;
    const auto call = [&](const std::string& model, const std::string& analysis,
                          const std::string& options, bool ok=true) {
        const auto r = client.call("{\"op\":\"analyze\",\"analysis\":" + jsonEscapeRaw(analysis) +
            ",\"bngl_source\":" + jsonEscapeRaw(model) + ",\"options\":" + options + "}");
        INFO(r.json);
        bng::host::JsonValue root;
        std::string err;
        REQUIRE(bng::host::JsonParser(r.json).parseRootObject(root,err));
        REQUIRE(bng::host::getField(root,"ok")->asBool() == ok);
        if (!ok) return root;
        const auto* result = bng::host::getField(root,"result");
        REQUIRE(result);
        return *result;
    };
    const std::string selected = "lna_selected_endpoint";
    SECTION("Immigration from a clamped species and death from deterministic start") {
        const auto r = call(R"(begin model
begin parameters
 kb 0.3
 kd 0.5
end parameters
begin molecule types
 A()
 F()
end molecule types
begin seed species
 A() 4
 $F() 10
end seed species
begin observables
 Molecules X A()
 Molecules Fixed F()
end observables
begin reaction rules
 F() -> A() kb
 A() -> 0 kd
end reaction rules
end model)",selected,R"({"observable_names":["Fixed","X"],"t_end":2,"volume":2})");
        const double p=std::exp(-1.0);
        const auto& m=bng::host::getField(r,"means")->asArray();
        const auto& c=bng::host::getField(r,"covariance")->asArray();
        CHECK(m.at(0).asNumber() == Catch::Approx(10));
        CHECK(m.at(1).asNumber() == Catch::Approx(4*p+6*(1-p)).epsilon(1e-6));
        CHECK(c.at(0).asArray().at(0).asNumber() == 0);
        CHECK(c.at(0).asArray().at(1).asNumber() == 0);
        CHECK(c.at(1).asArray().at(1).asNumber() == Catch::Approx((4*p*(1-p)+6*(1-p))/2).epsilon(1e-5));
    }
    SECTION("Binomial conversion: weighted projections and conserved total") {
        std::string model = kSimpleDecayBngl;
        model.insert(model.find("end observables")," Molecules TwiceA A(),A()\n Molecules Total A(),B()\n");
        const auto r = call(model,selected,R"({"observable_names":["B_obs","TwiceA","Total"],"t_end":4})");
        const auto& c = bng::host::getField(r,"covariance")->asArray();
        const double p=std::exp(-1.), v=100*p*(1-p), w[]={-1,2,0};
        for (std::size_t a=0; a<3; ++a) for (std::size_t b=0; b<3; ++b)
            CHECK(c.at(a).asArray().at(b).asNumber() == Catch::Approx(v*w[a]*w[b]).margin(2e-4));
    }
    SECTION("Nonlinear catalyst ramp: time-varying coupled Jacobian and cross covariance") {
        const auto r = call(R"(begin model
begin parameters
 birth 2
 k 0.1
end parameters
begin molecule types
 A()
 B()
 C()
end molecule types
begin seed species
 A() 1
 B() 10
 C() 0
end seed species
begin observables
 Molecules Catalyst A()
 Molecules Product C()
end observables
begin reaction rules
 0 -> A() birth
 A() + B() -> A() + C() k
end reaction rules
end model)",selected,R"({"observable_names":["Product","Catalyst"],"t_end":2,"mean_steps":512})");
        const double t=2,k=.1,birth=2,b=10*std::exp(-k*(t+birth*t*t/2));
        const auto& c = bng::host::getField(r,"covariance")->asArray();
        // Cov(terminal A, integrated A)=birth*t^2/2; Var(integrated A)=birth*t^3/3.
        CHECK(c.at(1).asArray().at(1).asNumber() == Catch::Approx(birth*t).epsilon(2e-6));
        CHECK(c.at(0).asArray().at(1).asNumber() == Catch::Approx(k*b*birth*t*t/2).epsilon(2e-5));
        CHECK(c.at(0).asArray().at(0).asNumber() ==
              Catch::Approx(b*(1-b/10)+k*k*b*b*birth*t*t*t/3).epsilon(2e-5));
    }
    SECTION("Nonlinear repeated-reactant loss: analytic LNA and direct dense time course") {
        const std::string model = R"(begin model
begin parameters
 k 0.01
end parameters
begin molecule types
 A()
end molecule types
begin seed species
 A() 60
end seed species
begin observables
 Molecules X A()
end observables
begin reaction rules
 A() + A() -> 0 k
end reaction rules
end model)";
        const auto r = call(model,selected,R"({"observable_names":["X"],"t_end":2,"mean_steps":512})");
        const double x = bng::host::getField(r,"means")->asArray().at(0).asNumber();
        const double v = bng::host::getField(r,"covariance")->asArray().at(0).asArray().at(0).asNumber();
        CHECK(v == Catch::Approx((2./3)*x*(1-std::pow(x/60,3))).epsilon(2e-5));
        const auto ref = call(model,"lna",R"({"time_course":true,"t_end":2,"n_steps":512})");
        CHECK(v == Catch::Approx(bng::host::getField(ref,"variances")->asArray().back().asArray().at(0).asNumber()).epsilon(2e-6));
    }
    SECTION("Reject unknown ambiguous or unsupported requests") {
        for (const auto& options : {
            R"({"observable_names":["nope"],"t_end":1})",
            R"({"observable_names":["A_obs",false],"t_end":1})",
            R"({"observable_names":["A_obs","A_obs"],"t_end":1})",
            R"({"observable_names":["A_obs"],"t_end":1,"volume":0})",
            R"({"observable_names":["A_obs"],"t_end":1,"mean_steps":1.2})",
            R"({"observable_names":["A_obs"],"t_end":1,"initial_covariance":[1]})"})
            call(kSimpleDecayBngl,selected,options,false);
        std::string model=kSimpleDecayBngl;
        model.replace(model.find("k1 0.25"),7,"k1 time+0.25");
        call(model,selected,R"({"observable_names":["A_obs"],"t_end":1})",false);
    }
}

// Opt in to scale cases; run one SECTION in each process for RSS/wall measurements.
TEST_CASE("Selected LNA scaling at matched analytic accuracy","[.][lna-selected-scale]") {
    int n=0;
    bool dense=false;
    SECTION("selected-32") { n=32; }
    SECTION("dense-32") { n=32; dense=true; }
    SECTION("selected-128") { n=128; }
    SECTION("dense-128") { n=128; dense=true; }
    std::string s="begin model\nbegin parameters\n k 0.25\nend parameters\nbegin molecule types\n A(s";
    for (int i=0;i<n;++i) s+="~u"+std::to_string(i);
    s+=")\nend molecule types\nbegin seed species\n";
    for (int i=0;i<n;++i) s+=" A(s~u"+std::to_string(i)+") 10\n";
    s+="end seed species\nbegin observables\n Molecules Total A(s)\nend observables\n"
       "begin reaction rules\n A(s) -> 0 k\nend reaction rules\nend model\n";
    InterchangeHostClient client;
    std::string options = dense ? R"({"time_course":true,"sparse":true,"t_end":1,"n_steps":32})"
                                : R"({"observable_names":["Total"],"t_end":1,"mean_steps":32})";
    const auto r=client.call("{\"op\":\"analyze\",\"analysis\":"+jsonEscapeRaw(dense?"lna":"lna_selected_endpoint")
        +",\"bngl_source\":"+jsonEscapeRaw(s)+",\"options\":"+options+"}");
    bng::host::JsonValue root;
    std::string err;
    REQUIRE(bng::host::JsonParser(r.json).parseRootObject(root,err));
    REQUIRE(bng::host::getField(root,"ok")->asBool());
    const auto& result=*bng::host::getField(root,"result");
    double v=0;
    if (dense) {
        const auto& row=bng::host::getField(result,"variances")->asArray().back().asArray();
        REQUIRE(row.size()==static_cast<std::size_t>(n));
        for (const auto& x:row) v+=x.asNumber(); // independent channels
    } else {
        v=bng::host::getField(result,"covariance")->asArray().at(0).asArray().at(0).asNumber();
    }
    const double p=std::exp(-.25);
    CHECK(v==Catch::Approx(10*n*p*(1-p)).epsilon(1e-5));
}
