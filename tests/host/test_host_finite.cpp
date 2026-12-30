#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "host_abi.h"
#include "host_json.hpp"

namespace {

class HostTestClient {
public:
    HostTestClient() : ctx_(bng_host_open()) {
        REQUIRE(bng_host_abi() == BNG_HOST_ABI_VERSION);
        REQUIRE(ctx_ != 0);
    }
    ~HostTestClient() {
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

        for (uint32_t idx = 1; idx < 16; ++idx) {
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

    void releaseSession(uint32_t sessionHandle) {
        REQUIRE(bng_host_release(ctx_, sessionHandle) == BNG_HOST_OK);
    }

    static std::vector<double> asDoubles(const std::vector<uint8_t>& bytes) {
        REQUIRE(bytes.size() % sizeof(double) == 0);
        std::vector<double> out(bytes.size() / sizeof(double));
        if (!bytes.empty()) {
            std::memcpy(out.data(), bytes.data(), bytes.size());
        }
        return out;
    }

    static std::vector<uint32_t> asU32(const std::vector<uint8_t>& bytes) {
        REQUIRE(bytes.size() % sizeof(uint32_t) == 0);
        std::vector<uint32_t> out(bytes.size() / sizeof(uint32_t));
        if (!bytes.empty()) {
            std::memcpy(out.data(), bytes.data(), bytes.size());
        }
        return out;
    }

    static uint32_t extractSessionHandle(const std::string& json) {
        const auto pos = json.find("\"session_handle\":");
        REQUIRE(pos != std::string::npos);
        return static_cast<uint32_t>(std::stoul(json.substr(pos + 17)));
    }

private:
    uint32_t ctx_ = 0;
};

}  // namespace

TEST_CASE("Host JSON preserves duplicate keys and order across large objects", "[host][json]") {
    std::string request = R"({"first":false)";
    for (int i = 0; i < 160; ++i) {
        request += ",\"p" + std::to_string(i) + "\":" + std::to_string(i);
    }
    request += R"(,"\u0066irst":{"inner":1,"inner":2},"p100":"changed","p159":null})";

    bng::host::JsonValue root;
    std::string error;
    REQUIRE(bng::host::JsonParser(request).parseRootObject(root, error));
    const auto& members = root.asObject();
    REQUIRE(members.size() == 161);
    REQUIRE(members.front().first == "first");
    const auto& nested = members.front().second.asObject();
    REQUIRE(nested.size() == 1);
    REQUIRE(nested.front().second.asNumber() == 2);
    for (int i = 0; i < 160; ++i) {
        REQUIRE(members[i + 1].first == "p" + std::to_string(i));
    }
    REQUIRE(members[101].second.asString() == "changed");
    REQUIRE(members.back().second.isNull());
}

TEST_CASE("bng3_finite hello and ABI v1 contract", "[host][finite]") {
    HostTestClient client;
    auto res = client.call(R"({"op":"hello"})");
    REQUIRE(res.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(res.json.find("\"module_kind\":\"bng3_finite\"") != std::string::npos);
    REQUIRE(res.json.find("\"abi_version\":65536") != std::string::npos);
    REQUIRE(res.json.find("\"session_parameter_scan\"") != std::string::npos);
}

TEST_CASE("bng3_finite authored SSA->ODE continuation deduplicates boundary and emits firing_log", "[host][finite]") {
    HostTestClient client;
    auto opened = client.call(R"({
        "op": "session_open",
        "source_name": "ab_mixed.bngl",
        "bngl_source": "begin model\nbegin parameters\n  k 1.0\nend parameters\nbegin molecule types\n  A()\n  B()\nend molecule types\nbegin seed species\n  A() 100\n  B() 0\nend seed species\nbegin observables\n  Molecules A_obs A()\n  Molecules B_obs B()\nend observables\nbegin reaction rules\n  r1: A() -> B() k\nend reaction rules\nend model\nbegin actions\n  generate_network({overwrite=>1})\n  simulate({method=>\"ssa\",t_end=>1,n_steps=>10,seed=>7,suffix=>\"s1\"})\n  setParameter(\"k\", 2.0)\n  simulate({method=>\"ode\",t_start=>1,t_end=>2,n_steps=>10,continue=>1,suffix=>\"s1\"})\nend actions\n"
    })");
    REQUIRE(opened.json.find("\"ok\":true") != std::string::npos);
    const uint32_t sh = HostTestClient::extractSessionHandle(opened.json);

    auto run = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") +
        std::to_string(sh) + ",\"mode\":\"authored\",\"record_firings\":true}");
    REQUIRE(run.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(run.json.find("\"phases_executed\":2") != std::string::npos);
    REQUIRE(run.json.find("\"sample_count\":21") != std::string::npos);
    REQUIRE(run.json.find("\"suffix\":\"s1\"") != std::string::npos);
    REQUIRE(run.json.find("\"name\":\"firing_log\"") != std::string::npos);
    REQUIRE(run.json.find("\"dtype\":\"f64_u32_pairs\"") != std::string::npos);
    REQUIRE(run.rawBuffers.size() == 4);

    const auto times = HostTestClient::asDoubles(run.rawBuffers[0]);
    REQUIRE(times.size() == 21);
    REQUIRE(std::abs(times[10] - 1.0) < 1e-12);
    REQUIRE(std::abs(times[11] - 1.1) < 1e-12);
    REQUIRE(std::abs(times[20] - 2.0) < 1e-12);

    const auto& flBytes = run.rawBuffers[3];
    REQUIRE(!flBytes.empty());
    REQUIRE(flBytes.size() % BNG_HOST_FIRING_LOG_RECORD_BYTES == 0);
    uint32_t rxnIdx = 999;
    uint32_t ruleIdx = 999;
    std::memcpy(&rxnIdx, flBytes.data() + 8, sizeof(uint32_t));
    std::memcpy(&ruleIdx, flBytes.data() + 12, sizeof(uint32_t));
    REQUIRE(rxnIdx == 0);
    REQUIRE(ruleIdx == 0);

    client.releaseSession(sh);
}

TEST_CASE("bng3_finite PR #300 max_events truncation halts before Phase 2", "[host][finite]") {
    HostTestClient client;
    auto opened = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin parameters\n  k 1.0\nend parameters\nbegin molecule types\n  A()\n  B()\nend molecule types\nbegin seed species\n  A() 1000\n  B() 0\nend seed species\nbegin observables\n  Molecules A_obs A()\nend observables\nbegin reaction rules\n  A() -> B() k\nend reaction rules\nend model\nbegin actions\n  generate_network({overwrite=>1})\n  simulate({method=>\"ssa\",t_end=>1,n_steps=>10,seed=>11,max_events=>25})\n  simulate({method=>\"ode\",t_start=>1,t_end=>2,n_steps=>10,continue=>1})\nend actions\n"
    })");
    const uint32_t sh = HostTestClient::extractSessionHandle(opened.json);
    auto run = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") +
        std::to_string(sh) + ",\"mode\":\"authored\"}");
    REQUIRE(run.json.find("\"status\":\"limit\"") != std::string::npos);
    REQUIRE(run.json.find("\"truncated\":true") != std::string::npos);
    REQUIRE(run.json.find("\"truncation_reason\":\"maxEvents\"") != std::string::npos);
    REQUIRE(run.json.find("\"phases_executed\":1") != std::string::npos);
    client.releaseSession(sh);
}

TEST_CASE("bng3_finite parameter_scan 1D/2D, steady_state, eval_observable, and FS fail-closed", "[host][finite]") {
    HostTestClient client;
    auto opened = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin parameters\n  k 5.0\n  s 1.0\nend parameters\nbegin molecule types\n  A()\n  B()\nend molecule types\nbegin seed species\n  A() 100\n  B() 0\nend seed species\nbegin observables\n  Molecules A_obs A()\n  Molecules B_obs B()\nend observables\nbegin reaction rules\n  A() -> B() k*s\nend reaction rules\nend model\n"
    })");
    const uint32_t sh = HostTestClient::extractSessionHandle(opened.json);

    // Steady state
    auto ss = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") +
        std::to_string(sh) +
        ",\"mode\":\"one_phase\",\"phase_options\":{\"solver\":\"cvode\",\"t_end\":100,\"n_steps\":100,\"steady_state\":true,\"steady_state_tol\":1e-4}}");
    REQUIRE(ss.json.find("\"status\":\"stopped\"") != std::string::npos);
    REQUIRE(ss.json.find("\"truncation_reason\":\"steady_state\"") != std::string::npos);

    // 2D parameter scan
    auto scan = client.call(
        std::string("{\"op\":\"session_parameter_scan\",\"session_handle\":") +
        std::to_string(sh) +
        ",\"parameters\":[{\"name\":\"k\",\"values\":[1.0,2.0]},{\"name\":\"s\",\"values\":[1.0,2.0]}],\"mode\":\"one_phase\",\"phase_options\":{\"solver\":\"cvode\",\"t_end\":1.0,\"n_steps\":10}}");
    REQUIRE(scan.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(scan.json.find("\"dimensions\":2") != std::string::npos);
    REQUIRE(scan.json.find("\"point_count\":4") != std::string::npos);
    REQUIRE(scan.rawBuffers.size() == 3);
    REQUIRE(HostTestClient::asDoubles(scan.rawBuffers[0]).size() == 8);
    REQUIRE(HostTestClient::asDoubles(scan.rawBuffers[1]).size() == 8);
    REQUIRE(HostTestClient::asU32(scan.rawBuffers[2]).size() == 4);

    // Dynamic observable eval
    auto eval = client.call(
        std::string("{\"op\":\"session_eval_observable\",\"session_handle\":") +
        std::to_string(sh) + ",\"pattern\":\"A()\"}");
    REQUIRE(eval.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(eval.json.find("\"matching_species_count\":1") != std::string::npos);
    REQUIRE(eval.json.find("\"matching_species_indices\":[0]") != std::string::npos);

    // Text exports (.net + JSON graphs)
    auto netExp = client.call(
        std::string("{\"op\":\"session_export_text\",\"session_handle\":") +
        std::to_string(sh) + ",\"format\":\"net\"}");
    REQUIRE(netExp.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(netExp.json.find("begin reactions") != std::string::npos);

    for (const char* gfmt : {"contactmap", "regulatory", "rinf", "reaction_network", "process"}) {
        auto gExp = client.call(
            std::string("{\"op\":\"session_export_text\",\"session_handle\":") +
            std::to_string(sh) + ",\"format\":\"" + gfmt + "\",\"output_format\":\"json\"}");
        INFO("graph format=" << gfmt << " json=" << gExp.json);
        REQUIRE(gExp.json.find("\"ok\":true") != std::string::npos);
        REQUIRE(gExp.rawBuffers.size() == 1);
        const std::string gText(gExp.rawBuffers[0].begin(), gExp.rawBuffers[0].end());
        REQUIRE(!gText.empty());
        REQUIRE(gText.front() == '{');
    }

    client.releaseSession(sh);

    // Authored-mode parameter scan on a fresh session without prior generate_network
    auto authOpened = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin parameters\n  k 1.0\nend parameters\nbegin molecule types\n  A()\n  B()\nend molecule types\nbegin seed species\n  A() 50\n  B() 0\nend seed species\nbegin observables\n  Molecules A_obs A()\nend observables\nbegin reaction rules\n  A() -> B() k\nend reaction rules\nend model\nbegin actions\n  generate_network({overwrite=>1})\n  simulate({method=>\"ode\",t_end=>1,n_steps=>5})\nend actions\n"
    })");
    const uint32_t authSh = HostTestClient::extractSessionHandle(authOpened.json);
    auto authScan = client.call(
        std::string("{\"op\":\"session_parameter_scan\",\"session_handle\":") +
        std::to_string(authSh) +
        ",\"parameters\":[{\"name\":\"k\",\"values\":[0.5,2.0]}],\"mode\":\"authored\"}");
    REQUIRE(authScan.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(authScan.json.find("\"point_count\":2") != std::string::npos);
    client.releaseSession(authSh);

    // Fail-closed file-backed TFUN
    auto tfun = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin functions\n  f(x) = tfun('bad.tfun', x)\nend functions\nbegin molecule types\n  A()\nend molecule types\nbegin seed species\n  A() 10\nend seed species\nbegin reaction rules\n  A() -> 0 f(time)\nend reaction rules\nend model\n"
    })");
    REQUIRE(tfun.json.find("\"ok\":false") != std::string::npos);
    REQUIRE(tfun.json.find("\"HOST_FS_UNSUPPORTED\"") != std::string::npos);
}

TEST_CASE("bng3_finite session_update re-evaluates seed species after baseline reset and honors max_agg", "[host][finite]") {
    HostTestClient client;

    // B6: session_open (A0=100, A(b) A0) -> saveParameters/saveConcentrations -> run ->
    //     session_update({actions:[resetParameters, resetConcentrations], parameter_overrides:{A0:250}})
    auto opened = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin parameters\n  A0 100\n  k 1.0\nend parameters\nbegin molecule types\n  A(b)\n  B()\nend molecule types\nbegin seed species\n  A(b) A0\n  B() 0\nend seed species\nbegin observables\n  Molecules A_obs A(b)\nend observables\nbegin reaction rules\n  A(b) -> B() k\nend reaction rules\nend model\n"
    })");
    REQUIRE(opened.json.find("\"ok\":true") != std::string::npos);
    const uint32_t sh = HostTestClient::extractSessionHandle(opened.json);

    auto saved = client.call(
        std::string("{\"op\":\"session_update\",\"session_handle\":") + std::to_string(sh) +
        R"(,"actions":[{"op":"saveParameters","label":"__baseline__"},{"op":"saveConcentrations","label":"__baseline__"}]})");
    REQUIRE(saved.json.find("\"ok\":true") != std::string::npos);

    auto run1 = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") + std::to_string(sh) +
        R"(,"mode":"one_phase","phase_options":{"solver":"cvode","t_end":1.0,"n_steps":5}})");
    REQUIRE(run1.json.find("\"ok\":true") != std::string::npos);
    const auto obs1 = HostTestClient::asDoubles(run1.rawBuffers[2]);
    REQUIRE(obs1.front() == 100.0);

    auto updated = client.call(
        std::string("{\"op\":\"session_update\",\"session_handle\":") + std::to_string(sh) +
        R"(,"actions":[{"op":"resetParameters","label":"__baseline__"},{"op":"resetConcentrations","label":"__baseline__"}],"parameter_overrides":{"A0":250}})");
    REQUIRE(updated.json.find("\"ok\":true") != std::string::npos);

    auto run2 = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") + std::to_string(sh) +
        R"(,"mode":"one_phase","phase_options":{"solver":"cvode","t_end":1.0,"n_steps":5}})");
    REQUIRE(run2.json.find("\"ok\":true") != std::string::npos);
    const auto obs2 = HostTestClient::asDoubles(run2.rawBuffers[2]);
    REQUIRE(obs2.front() == 250.0);
    client.releaseSession(sh);

    // B13: session_run_actions honors max_agg
    auto polyOpened = client.call(R"({
        "op": "session_open",
        "bngl_source": "begin model\nbegin parameters\n  kp 0.01\nend parameters\nbegin molecule types\n  A(l,r)\nend molecule types\nbegin seed species\n  A(l,r) 10\nend seed species\nbegin observables\n  Molecules A_tot A()\nend observables\nbegin reaction rules\n  A(r) + A(l) -> A(r!1).A(l!1) kp\nend reaction rules\nend model\n"
    })");
    REQUIRE(polyOpened.json.find("\"ok\":true") != std::string::npos);
    const uint32_t polySh = HostTestClient::extractSessionHandle(polyOpened.json);

    auto polyRun = client.call(
        std::string("{\"op\":\"session_run_actions\",\"session_handle\":") + std::to_string(polySh) +
        R"(,"mode":"one_phase","max_agg":2,"phase_options":{"solver":"cvode","t_end":1.0,"n_steps":5}})");
    REQUIRE(polyRun.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(polyRun.json.find("\"species_count\":2") != std::string::npos);
    client.releaseSession(polySh);
}

TEST_CASE("session_validate emits AST-backed unused symbol diagnostics without false positives", "[host][finite][liveness]") {
    HostTestClient client;
    auto res = client.call(R"({
        "op": "session_validate",
        "bngl_source": "begin model\nbegin parameters\n  V_cell 2.0\n  k_base 0.1\n  k_live k_base * 2\n  p_dead_leaf 5.0\n  p_dead_mid p_dead_leaf + 1\nend parameters\nbegin compartments\n  Cell 3 V_cell\n  UnusedComp 3 1.0\nend compartments\nbegin molecule types\n  A(b)\n  Ghost()\nend molecule types\nbegin seed species\n  @Cell:A(b) 100\nend seed species\nbegin observables\n  Molecules A_tot A()\nend observables\nbegin functions\n  dead_fn() = p_dead_mid * 3\nend functions\nbegin reaction rules\n  A(b) -> 0 k_live\nend reaction rules\nend model\n"
    })");
    REQUIRE(res.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(res.json.find("\"valid\":true") != std::string::npos);
    // Transitive unused symbols detected
    REQUIRE(res.json.find("\"UNUSED_PARAMETER\"") != std::string::npos);
    REQUIRE(res.json.find("p_dead_leaf") != std::string::npos);
    REQUIRE(res.json.find("p_dead_mid") != std::string::npos);
    REQUIRE(res.json.find("\"UNUSED_FUNCTION\"") != std::string::npos);
    REQUIRE(res.json.find("dead_fn") != std::string::npos);
    REQUIRE(res.json.find("\"UNUSED_MOLECULE_TYPE\"") != std::string::npos);
    REQUIRE(res.json.find("Ghost") != std::string::npos);
    REQUIRE(res.json.find("\"UNUSED_COMPARTMENT\"") != std::string::npos);
    REQUIRE(res.json.find("UnusedComp") != std::string::npos);
    // Zero false positives on compartment volume param V_cell or derived chain k_base -> k_live
    REQUIRE(res.json.find("V_cell") == std::string::npos);
    REQUIRE(res.json.find("k_base") == std::string::npos);
    REQUIRE(res.json.find("k_live") == std::string::npos);
}

TEST_CASE("session_validate emits AST-backed mass-balance and static model diagnostics", "[host][finite][validate]") {
    HostTestClient client;

    // Model with: mass imbalance (degradation), unusual parameter magnitude, symmetric site, missing observables
    auto res = client.call(R"({
        "op": "session_validate",
        "bngl_source": "begin model\nbegin parameters\n  k_huge 1e9\nend parameters\nbegin molecule types\n  A(b,b)\nend molecule types\nbegin seed species\n  A(b,b) 100\nend seed species\nbegin reaction rules\n  Deg: A(b,b) -> 0 k_huge\nend reaction rules\nend model\n"
    })");
    REQUIRE(res.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(res.json.find("\"valid\":true") != std::string::npos);
    REQUIRE(res.json.find("\"MASS_BALANCE_IMBALANCE\"") != std::string::npos);
    REQUIRE(res.json.find("\"MISSING_OBSERVABLES\"") != std::string::npos);
    REQUIRE(res.json.find("\"UNUSUAL_PARAMETER_MAGNITUDE\"") != std::string::npos);
    REQUIRE(res.json.find("\"SYMMETRIC_SITE\"") != std::string::npos);
    REQUIRE(res.json.find("\"suggestion\":") != std::string::npos);

    // Clean mass-balanced reversible dimerization should NOT emit MASS_BALANCE_IMBALANCE or MISSING_OBSERVABLES
    auto clean = client.call(R"({
        "op": "session_validate",
        "bngl_source": "begin model\nbegin parameters\n  kf 0.1\n  kr 0.05\nend parameters\nbegin molecule types\n  A(b)\n  B(a)\nend molecule types\nbegin seed species\n  A(b) 100\n  B(a) 50\nend seed species\nbegin observables\n  Molecules Complex A(b!1).B(a!1)\nend observables\nbegin reaction rules\n  Bind: A(b) + B(a) <-> A(b!1).B(a!1) kf, kr\nend reaction rules\nend model\n"
    })");
    REQUIRE(clean.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(clean.json.find("\"valid\":true") != std::string::npos);
    REQUIRE(clean.json.find("\"MASS_BALANCE_IMBALANCE\"") == std::string::npos);
    REQUIRE(clean.json.find("\"MISSING_OBSERVABLES\"") == std::string::npos);

    // Reference to undeclared compartment even when no begin compartments block exists
    auto badComp = client.call(R"({
        "op": "session_validate",
        "bngl_source": "begin model\nbegin parameters\n  k 0.1\nend parameters\nbegin molecule types\n  A()\nend molecule types\nbegin seed species\n  @GHOST:A() 10\nend seed species\nbegin observables\n  Molecules A_obs A()\nend observables\nbegin reaction rules\n  R1: @GHOST:A() -> 0 k\nend reaction rules\nend model\n"
    })");
    REQUIRE(badComp.json.find("\"ok\":true") != std::string::npos);
    REQUIRE(badComp.json.find("\"UNDEFINED_COMPARTMENT\"") != std::string::npos);
}
